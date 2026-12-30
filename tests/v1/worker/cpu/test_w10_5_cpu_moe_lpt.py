# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for W10-5: AVX2 M=5..8 sparse w2 + weighted-chunk LPT scheduler."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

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
        ("_pad2", ctypes.c_int32),
        ("miss_eids", ctypes.c_int32 * CPU_MOE_MAX_MISS),
        ("miss_ntoks", ctypes.c_int32 * CPU_MOE_MAX_MISS),
        ("miss_toks", (ctypes.c_int32 * CPU_MOE_MAX_M) * CPU_MOE_MAX_MISS),
        ("miss_weights", (ctypes.c_float * CPU_MOE_MAX_M) * CPU_MOE_MAX_MISS),
        ("_pad3", ctypes.c_uint8 * 48),  # matches C++ alignas(64) on x_bf16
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


def _build_avx2_so(tmp_path: Path) -> ctypes.CDLL:
    repo = Path(__file__).resolve().parents[4]
    src_dir = repo / "vllm/models/mistral/mistral5/nvidia"
    cpp_src = src_dir / "humming_cpu_moe_avx2.cpp"
    so_path = tmp_path / "libhumming_avx2_w105.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{src_dir}",
            str(cpp_src),
            "-lpthread",
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.cpu_moe_test_fused_chunk.argtypes = [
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
    lib.cpu_moe_test_fused_chunk.restype = None
    lib.cpu_moe_pool_start.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cpu_moe_pool_start.restype = None
    lib.cpu_moe_pool_stop.argtypes = []
    lib.cpu_moe_pool_stop.restype = None
    return lib


@pytest.fixture(scope="module")
def avx2_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    return _build_avx2_so(tmp_path_factory.mktemp("avx2_w105"))


_MODE_SEEDS = {
    "all_zero": 11,
    "sparse": 12,
    "half": 13,
    "dense": 14,
    "mixed_zero_row": 15,
}


@pytest.mark.parametrize("m_pad", [5, 6, 7, 8])
@pytest.mark.parametrize(
    "mode", ["all_zero", "sparse", "half", "dense", "mixed_zero_row"]
)
@pytest.mark.parametrize("chunk", [(0, 16), (3, 11)])
def test_avx2_m5_to_m8_sparse_w2_bit_exact(
    avx2_lib: ctypes.CDLL, m_pad: int, mode: str, chunk: tuple[int, int]
):
    """Exact M=5..8 adaptive sparse Phase B must match dense Phase B bit-for-bit."""
    n1, k1 = 1024, 256
    rng = np.random.default_rng(2000 + m_pad * 19 + _MODE_SEEDS[mode] * 89)
    w13 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(k1 // 16, 2 * n1), dtype=np.int32
    )
    s13 = rng.integers(120, 130, size=(k1 // 32, n1), dtype=np.uint8)
    w2 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(n1 // 16, 2 * k1), dtype=np.int32
    )
    s2 = rng.integers(120, 130, size=(n1 // 32, k1), dtype=np.uint8)

    if mode == "all_zero":
        x = np.zeros((m_pad, k1), dtype=np.float32)
    elif mode == "sparse":
        w13 = (w13 & np.int32(0x77777777)).astype(np.int32)
        x = rng.normal(-0.025, 0.04, size=(m_pad, k1)).astype(np.float32)
    elif mode == "half":
        x = rng.normal(0.0, 0.06, size=(m_pad, k1)).astype(np.float32)
    elif mode == "dense":
        w13.fill(0x77777777)
        x = np.full((m_pad, k1), 0.15, dtype=np.float32)
    else:
        x = rng.normal(0.0, 0.06, size=(m_pad, k1)).astype(np.float32)
        x[1::2] = 0.0

    y_ref = np.full((m_pad, k1), -999.0, dtype=np.float32)
    y_opt = np.full((m_pad, k1), -999.0, dtype=np.float32)
    nt_beg, nt_end = chunk

    avx2_lib.cpu_moe_test_fused_chunk(
        m_pad,
        0,
        x.ctypes.data,
        w13.ctypes.data,
        s13.ctypes.data,
        w2.ctypes.data,
        s2.ctypes.data,
        y_ref.ctypes.data,
        n1,
        k1,
        nt_beg,
        nt_end,
    )
    avx2_lib.cpu_moe_test_fused_chunk(
        m_pad,
        1,
        x.ctypes.data,
        w13.ctypes.data,
        s13.ctypes.data,
        w2.ctypes.data,
        s2.ctypes.data,
        y_opt.ctypes.data,
        n1,
        k1,
        nt_beg,
        nt_end,
    )
    assert np.array_equal(y_opt.view(np.int32), y_ref.view(np.int32))


def test_lpt_pool_deterministic_and_matches_legacy(
    avx2_lib: ctypes.CDLL, monkeypatch: pytest.MonkeyPatch
):
    """Weighted-chunk LPT pool matches legacy GCD scheduler numerically across
    mixed M=4/M=8/max-miss cases and is 100% deterministic across repeated runs."""
    n1, k1, num_e = 512, 256, 32
    rng = np.random.default_rng(777)
    w13 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(num_e, k1 // 16, 2 * n1), dtype=np.int32
    )
    s13 = rng.integers(122, 128, size=(num_e, k1 // 32, n1), dtype=np.uint8)
    w2 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(num_e, n1 // 16, 2 * k1), dtype=np.int32
    )
    s2 = rng.integers(122, 128, size=(num_e, n1 // 32, k1), dtype=np.uint8)
    desc = _CpuMoeLayerDesc(
        w13.ctypes.data, s13.ctypes.data, w2.ctypes.data, s2.ctypes.data, n1, k1
    )

    # Fixed BF16 inputs
    x_f32 = rng.normal(0.0, 0.05, size=(8, k1)).astype(np.float32)
    x_bf16 = (x_f32.view(np.uint32) >> 16).astype(np.uint16).reshape(-1)

    cases = [
        (4, []),  # zero misses fast path
        (4, [4]),
        (4, [0, 4]),  # zero-token defensive guard
        (4, [1, 4]),
        (4, [1, 1, 4]),
        (4, [1, 1, 1, 1, 1, 1, 1, 1, 4]),
        (8, [1, 2, 3, 4, 5, 6, 7, 8, 1]),
        (8, [1] * 25 + [5, 6, 7, 8]),
        (8, [1] * 79 + [8]),  # hits CPU_MOE_MAX_MISS = 80 boundary
    ]

    def _run_all(lpt_flag: str) -> list[np.ndarray]:
        monkeypatch.setenv("VLLM_HUMMING_CPU_LPT", lpt_flag)
        monkeypatch.setenv("VLLM_HUMMING_CPU_SPIN_MS", "0")
        assert _CpuMoeMailbox.x_bf16.offset == 5952
        assert _CpuMoeMailbox.y_f32.offset == 18240
        assert ctypes.sizeof(_CpuMoeMailbox) == 42816
        raw = np.zeros(ctypes.sizeof(_CpuMoeMailbox) + 64, dtype=np.uint8)
        off = (64 - (raw.ctypes.data % 64)) % 64
        mb = _CpuMoeMailbox.from_buffer(raw, off)
        avx2_lib.cpu_moe_pool_start(ctypes.byref(mb), ctypes.byref(desc), 1, 6)
        outs: list[np.ndarray] = []
        seq = 0
        try:
            for m, ntoks in cases:
                mb.layer_idx = 0
                mb.M = m
                mb.n_miss_experts = len(ntoks)
                for i in range(m * k1):
                    mb.x_bf16[i] = int(x_bf16[i])
                for e, nt in enumerate(ntoks):
                    mb.miss_eids[e] = e % num_e
                    mb.miss_ntoks[e] = nt
                    for t in range(nt):
                        mb.miss_toks[e][t] = t
                        mb.miss_weights[e][t] = 0.05 * (t + 1)
                seq += 1
                mb.doorbell = seq
                while mb.done != seq:
                    pass
                arr = np.ctypeslib.as_array(mb.y_f32)[: m * k1].copy()
                outs.append(arr)
        finally:
            avx2_lib.cpu_moe_pool_stop()
        return outs

    ref_outs = _run_all("0")
    lpt_outs_1 = _run_all("1")
    lpt_outs_2 = _run_all("1")

    for idx, (r, a, b) in enumerate(zip(ref_outs, lpt_outs_1, lpt_outs_2)):
        # Bit-for-bit deterministic across repeated LPT runs!
        assert np.array_equal(a.view(np.int32), b.view(np.int32)), (
            f"Non-deterministic case {idx}"
        )
        # Numerically equivalent to legacy GCD scheduler (FP32 chunk associativity only)
        max_abs = float(np.max(np.abs(a - r)))
        assert max_abs < 1e-4, f"Mismatch case {idx}: max_abs={max_abs}"
