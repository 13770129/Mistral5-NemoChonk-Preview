# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for W10-15: CPU MoE AVX2 V2 + Suffix Early-Exit + Fused Suffix/Bridge."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.draft_bridge import apply_draft_bridge
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import (
    _merge_suffix_and_bridge_kernel,
    _merge_suffix_drafts_inplace_kernel,
)
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import (
    _suffix_local_scan_kernel,
)

CPU_MOE_MAX_M = 8
CPU_MOE_MAX_K = 768
CPU_MOE_MAX_MISS = 80


class _CpuMoeMailbox(ctypes.Structure):
    _fields_ = [
        ("doorbell", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32 * 15),
        ("done", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32 * 15),
        ("layer_idx", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("n_miss_experts", ctypes.c_int32),
        ("miss_row_mask", ctypes.c_uint32),
        ("miss_eids", ctypes.c_int32 * CPU_MOE_MAX_MISS),
        ("miss_ntoks", ctypes.c_int32 * CPU_MOE_MAX_MISS),
        ("miss_toks", (ctypes.c_int32 * CPU_MOE_MAX_M) * CPU_MOE_MAX_MISS),
        ("miss_weights", (ctypes.c_float * CPU_MOE_MAX_M) * CPU_MOE_MAX_MISS),
        ("_align_x", ctypes.c_uint8 * 48),
        ("x_bf16", ctypes.c_uint16 * (CPU_MOE_MAX_M * CPU_MOE_MAX_K)),
        ("y_f32", ctypes.c_float * (CPU_MOE_MAX_M * CPU_MOE_MAX_K)),
    ]


class _CpuMoeLayerDesc(ctypes.Structure):
    _fields_ = [
        ("w13", ctypes.c_void_p),
        ("s13", ctypes.c_void_p),
        ("w2", ctypes.c_void_p),
        ("s2", ctypes.c_void_p),
        ("N1", ctypes.c_int),
        ("K1", ctypes.c_int),
    ]


@pytest.fixture(scope="module")
def avx2_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    src_dir = (
        Path(__file__).resolve().parents[3]
        / "vllm"
        / "models"
        / "mistral"
        / "mistral5"
        / "nvidia"
    )
    cpp_src = src_dir / "humming_cpu_moe_avx2.cpp"
    out_dir = tmp_path_factory.mktemp("avx2_w10_15")
    so_path = out_dir / "libavx2_w10_15.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "-std=c++17",
            f"-I{src_dir}",
            str(cpp_src),
            "-lpthread",
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.cpu_moe_test_fused_chunk_v2.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cpu_moe_pool_start.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cpu_moe_pool_stop.argtypes = []
    return lib


@pytest.mark.parametrize("m_pad", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("sparse_m2", [0, 1])
@pytest.mark.parametrize("chunk", [(0, 3), (1, 17), (0, 16)])
def test_avx2_v2_fused_chunk_bit_exact(
    avx2_lib: ctypes.CDLL, m_pad: int, sparse_m2: int, chunk: tuple[int, int]
):
    """V2 2-row unroll + 256-bit LUT + prefetch is bit-exact vs V1."""
    n1, k1 = 1536, 256
    nt_beg, nt_end = chunk
    rng = np.random.default_rng(1000 + m_pad * 31 + sparse_m2 * 7 + nt_beg)
    x = rng.normal(0.0, 0.25, size=(m_pad, k1)).astype(np.float32)
    w13 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(k1 // 16, 2 * n1), dtype=np.int32
    )
    s13 = rng.integers(122, 129, size=(k1 // 32, n1), dtype=np.uint8)
    w2 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(n1 // 16, 2 * k1), dtype=np.int32
    )
    s2 = rng.integers(122, 129, size=(n1 // 32, k1), dtype=np.uint8)
    y_v1 = np.empty((m_pad, k1), dtype=np.float32)
    y_v2 = np.empty((m_pad, k1), dtype=np.float32)

    avx2_lib.cpu_moe_test_fused_chunk_v2(
        m_pad,
        sparse_m2,
        0,
        x.ctypes.data,
        w13.ctypes.data,
        s13.ctypes.data,
        w2.ctypes.data,
        s2.ctypes.data,
        y_v1.ctypes.data,
        n1,
        k1,
        nt_beg,
        nt_end,
    )
    avx2_lib.cpu_moe_test_fused_chunk_v2(
        m_pad,
        sparse_m2,
        1,
        x.ctypes.data,
        w13.ctypes.data,
        s13.ctypes.data,
        w2.ctypes.data,
        s2.ctypes.data,
        y_v2.ctypes.data,
        n1,
        k1,
        nt_beg,
        nt_end,
    )
    assert np.array_equal(y_v2.view(np.int32), y_v1.view(np.int32))


def test_avx2_v2_pool_bit_exact_and_active_row_mask(
    avx2_lib: ctypes.CDLL, monkeypatch: pytest.MonkeyPatch
):
    """Pool V2 matches V1 bit-for-bit under LPT=0, preserves inactive rows when
    miss_row_mask is set, zeros inactive rows when miss_row_mask==0, and is
    deterministic under wave-aligned LPT=1."""
    assert _CpuMoeMailbox.x_bf16.offset == 5952
    assert _CpuMoeMailbox.y_f32.offset == 18240
    assert ctypes.sizeof(_CpuMoeMailbox) == 42816

    n1, k1, num_e = 512, 256, 16
    rng = np.random.default_rng(2026)
    w13 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(num_e, k1 // 16, 2 * n1), dtype=np.int32
    )
    s13 = rng.integers(123, 128, size=(num_e, k1 // 32, n1), dtype=np.uint8)
    w2 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(num_e, n1 // 16, 2 * k1), dtype=np.int32
    )
    s2 = rng.integers(123, 128, size=(num_e, n1 // 32, k1), dtype=np.uint8)
    desc = _CpuMoeLayerDesc(
        w13.ctypes.data, s13.ctypes.data, w2.ctypes.data, s2.ctypes.data, n1, k1
    )

    x_f32 = rng.normal(0.0, 0.1, size=(8, k1)).astype(np.float32)
    x_bf16 = (x_f32.view(np.uint32) >> 16).astype(np.uint16).reshape(-1)

    # (M, [(eid, toks, weights)], set_mask, extra_high_bits)
    cases = [
        (4, [], False, 0),
        (4, [(0, [2], [0.5])], True, 0),
        (4, [(0, [0], [0.3]), (1, [3], [0.7])], True, 1 << 7),
        (4, [(0, [1, 2], [0.4, 0.6]), (2, [0, 3], [0.2, 0.8])], True, 0),
        (4, [(0, [0], [0.2]), (1, [1], [0.3]), (2, [2], [0.4])], False, 0),
        (
            8,
            [
                (0, [7, 0, 5], [0.1, 0.2, 0.3]),
                (1, [2, 3, 4], [0.4, 0.5, 0.6]),
                (2, [0], [0.7]),
                (3, [5], [0.8]),
            ],
            True,
            0,
        ),
        (8, [(i, [i % 8], [0.1 * (i + 1)]) for i in range(12)], True, 0),
    ]

    sentinel = np.float32(-777.25)

    def _run(v2_flag: str, lpt_flag: str):
        monkeypatch.setenv("VLLM_HUMMING_CPU_AVX2_V2", v2_flag)
        monkeypatch.setenv("VLLM_HUMMING_CPU_LPT", lpt_flag)
        monkeypatch.setenv("VLLM_HUMMING_CPU_SPIN_MS", "0")
        raw = np.zeros(ctypes.sizeof(_CpuMoeMailbox) + 64, dtype=np.uint8)
        off = (64 - (raw.ctypes.data % 64)) % 64
        mb = _CpuMoeMailbox.from_buffer(raw, off)
        avx2_lib.cpu_moe_pool_start(ctypes.byref(mb), ctypes.byref(desc), 1, 9)
        outs = []
        seq = 0
        try:
            for m, misses, set_mask, extra_bits in cases:
                mb.layer_idx = 0
                mb.M = m
                mb.n_miss_experts = len(misses)
                row_mask = 0
                for e, (eid, toks, weights) in enumerate(misses):
                    mb.miss_eids[e] = eid % num_e
                    mb.miss_ntoks[e] = len(toks)
                    for t, (tok, w) in enumerate(zip(toks, weights)):
                        mb.miss_toks[e][t] = tok
                        mb.miss_weights[e][t] = w
                        row_mask |= 1 << tok
                mb.miss_row_mask = (row_mask | extra_bits) if set_mask else 0
                for i in range(m * k1):
                    mb.x_bf16[i] = int(x_bf16[i])
                    mb.y_f32[i] = float(sentinel)
                seq += 1
                mb.doorbell = seq
                while mb.done != seq:
                    pass
                arr = np.ctypeslib.as_array(mb.y_f32)[: m * k1].reshape(m, k1)
                outs.append((arr.copy(), row_mask, set_mask))
        finally:
            avx2_lib.cpu_moe_pool_stop()
        return outs

    v1_nolpt = _run("0", "0")
    v2_nolpt = _run("1", "0")
    v2_lpt_a = _run("1", "1")
    v2_lpt_b = _run("1", "1")

    for idx, ((r, rmask, set_mask), (o, _, _), (la, _, _), (lb, _, _)) in enumerate(
        zip(v1_nolpt, v2_nolpt, v2_lpt_a, v2_lpt_b)
    ):
        assert np.array_equal(la.view(np.int32), lb.view(np.int32)), (
            f"LPT non-deterministic case {idx}"
        )
        m = r.shape[0]
        for row in range(m):
            if rmask & (1 << row):
                assert np.array_equal(
                    o[row].view(np.int32), r[row].view(np.int32)
                ), f"Bit-exact mismatch case {idx} row {row}"
                np.testing.assert_allclose(
                    la[row], r[row], rtol=1e-5, atol=1e-4
                )
            elif set_mask and rmask != 0:
                # Active-row masked V2 must NOT overwrite inactive pinned rows.
                assert np.all(o[row] == sentinel), (
                    f"Inactive row {row} clobbered in case {idx}"
                )
                assert np.all(la[row] == sentinel)
            else:
                # Unmasked legacy caller expects zeros on inactive rows.
                assert np.all(o[row] == 0.0)
                assert np.all(la[row] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seq_lens", [[0, 1, 2, 17], [255, 256, 4096, 65536]])
def test_suffix_local_scan_early_exit_bit_exact(seq_lens: list[int]):
    """Early-exit monotonic while loop matches full 24-iter scan bit-for-bit."""
    device = torch.device("cuda:0")
    torch.manual_seed(123)
    b = len(seq_lens)
    max_len = max(max(seq_lens), 64)
    stride = max_len + 16
    toks = torch.randint(0, 64, (b + 2, stride), dtype=torch.int32, device=device)
    # Inject deep matches (depth 1, 6, 24) and all-identical runs.
    if max_len >= 4096:
        toks[3, 100:124] = toks[3, seq_lens[2] - 24 : seq_lens[2]]
        toks[0, 500:524] = toks[0, seq_lens[3] - 24 : seq_lens[3]]
        toks[2, :256] = 7
    idx_map = torch.tensor([5, 2, 3, 0][:b], dtype=torch.int32, device=device)
    total_len = torch.zeros(b + 2, dtype=torch.int32, device=device)
    for i, sl in enumerate(seq_lens):
        total_len[idx_map[i]] = sl
    num_sampled = torch.tensor([1, 0, 1, 1][:b], dtype=torch.int32, device=device)
    block_l = 256
    nb = (max_len + block_l) // block_l
    s_ref = torch.full((b, nb), -99, dtype=torch.int64, device=device)
    s_opt = torch.full((b, nb), -99, dtype=torch.int64, device=device)

    _suffix_local_scan_kernel[(b, nb)](
        toks,
        toks.stride(0),
        idx_map,
        total_len,
        num_sampled,
        s_ref,
        s_ref.stride(0),
        max_len + 1,
        MAX_DEPTH=24,
        BLOCK=block_l,
        EARLY_EXIT=False,
        num_warps=4,
    )
    _suffix_local_scan_kernel[(b, nb)](
        toks,
        toks.stride(0),
        idx_map,
        total_len,
        num_sampled,
        s_opt,
        s_opt.stride(0),
        max_len + 1,
        MAX_DEPTH=24,
        BLOCK=block_l,
        EARLY_EXIT=True,
        num_warps=4,
    )
    assert torch.equal(s_opt, s_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_steps", [3, 7])
@pytest.mark.parametrize("with_optional_outs", [False, True])
def test_fused_merge_suffix_and_bridge_bit_exact(
    n_steps: int, with_optional_outs: bool
):
    """Fused suffix-merge + draft-bridge matches 2-kernel path bit-for-bit."""
    device = torch.device("cuda:0")
    torch.manual_seed(99)
    num_reqs = 4
    stride = 5000
    token_ids = torch.randint(0, 500, (6, stride), dtype=torch.int32, device=device)
    idx_map = torch.tensor([4, 1, 5, 0], dtype=torch.int32, device=device)
    total_len = torch.tensor(
        [4500, 1200, 5, 100, 3000, 4], dtype=torch.int32, device=device
    )

    # Initial MTP drafts:
    # row 0: suffix-matched (match_len=6 >= 4, num_valid=5)
    # row 1: not suffix-matched, pair (d0, d1) injected twice -> picks newest!
    # row 2: not suffix-matched, seq_len=4 < n_steps+2 -> no bridge
    # row 3: not suffix-matched, no pair match in last 4096 -> no bridge
    base_drafts = torch.randint(
        10, 400, (num_reqs, n_steps), dtype=torch.int64, device=device
    )
    # Inject pair (777, 888) for row 1 (req slot 1, seq_len=1200) at pos 200 and 950
    base_drafts[1, 0] = 777
    base_drafts[1, 1] = 888
    token_ids[1, 200 : 200 + n_steps] = torch.tensor(
        [777, 888] + [100 + k for k in range(2, n_steps)],
        dtype=torch.int32,
        device=device,
    )
    token_ids[1, 950 : 950 + n_steps] = torch.tensor(
        [777, 888] + [300 + k for k in range(2, n_steps)],
        dtype=torch.int32,
        device=device,
    )
    # Ensure row 3 (req slot 0, seq_len=4500) has no match for (999, 998)
    base_drafts[3, 0] = 999
    base_drafts[3, 1] = 998

    suffix_drafts = torch.randint(
        -2, 200, (num_reqs, n_steps), dtype=torch.int64, device=device
    )
    match_lens = torch.tensor([6, 2, 1, 3], dtype=torch.int32, device=device)
    num_valid = torch.tensor(
        [min(5, n_steps), 3, 2, 4], dtype=torch.int32, device=device
    )
    threshold = 4

    # Reference 2-kernel path
    d_ref = base_drafts.clone()
    use_ref = torch.zeros(num_reqs, dtype=torch.bool, device=device)
    vk_ref = (
        torch.full((num_reqs,), -1, dtype=torch.int32, device=device)
        if with_optional_outs
        else None
    )
    br_ref = (
        torch.full((num_reqs,), -1, dtype=torch.int32, device=device)
        if with_optional_outs
        else None
    )
    _merge_suffix_drafts_inplace_kernel[(num_reqs,)](
        d_ref,
        d_ref.stride(0),
        suffix_drafts,
        suffix_drafts.stride(0),
        match_lens,
        num_valid,
        use_ref,
        vk_ref,
        threshold,
        n_steps,
    )

    dummy_states = SimpleNamespace(
        all_token_ids=token_ids,
        total_len=total_len,
    )

    apply_draft_bridge(
        d_ref,
        use_ref,
        dummy_states,
        idx_map,
        num_reqs,
        n_steps,
        br_ref,
    )

    # Fused 1-kernel path
    d_opt = base_drafts.clone()
    use_opt = torch.zeros(num_reqs, dtype=torch.bool, device=device)
    vk_opt = (
        torch.full((num_reqs,), -1, dtype=torch.int32, device=device)
        if with_optional_outs
        else None
    )
    br_opt = (
        torch.full((num_reqs,), -1, dtype=torch.int32, device=device)
        if with_optional_outs
        else None
    )
    _merge_suffix_and_bridge_kernel[(num_reqs,)](
        d_opt,
        d_opt.stride(0),
        suffix_drafts,
        suffix_drafts.stride(0),
        match_lens,
        num_valid,
        use_opt,
        vk_opt,
        br_opt,
        idx_map,
        total_len,
        token_ids,
        token_ids.stride(0),
        threshold,
        NUM_STEPS=n_steps,
        BLOCK=256,
        num_warps=1,
    )

    assert torch.equal(d_opt, d_ref)
    assert torch.equal(use_opt, use_ref)
    if with_optional_outs:
        assert torch.equal(vk_opt, vk_ref)
        assert torch.equal(br_opt, br_ref)
    # Verify row 1 actually picked the NEWER pos 950 (300+k), not 200 (100+k)
    for k in range(2, n_steps):
        assert int(d_opt[1, k]) == 300 + k
