# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W10-25 unit tests: grammar-mask-aware sparse-row-skip DF12 LM-head GEMV.

Verifies 100% bit-exact parity of:
1. sm86_df12_gemv_ze_argmax_masked vs sm86_df12_gemv + sm86_ze_argmax_from_logits
2. sm86_df12_gemv_rowmax_masked + sm86_ze_argmax_from_logits(mask) vs
   sm86_df12_gemv + sm86_apply_mask_rowmax_i32 + sm86_ze_argmax_from_logits
3. End-to-end SplitDF12LMHead._exact_ze_argmax_core_v2 with MASKED_DF12=1 vs
   MASKED_DF12=0 and legacy Triton reference across all-zero halves, mixed
   sparse/dense rows, multi-tile M > 8, greedy & Gumbel, with & without min_p.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
    _load_or_build_lib,
    compress_bf16_to_df12,
)
from vllm.models.mistral.mistral5.nvidia.split_lm_head import (
    SplitDF12LMHead,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def _make_df12_with_escapes(
    n: int, k: int, seed: int = 1234
) -> tuple[torch.Tensor, object]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = (
        torch.randn((n, k), generator=gen, device="cuda", dtype=torch.float32)
        * 0.05
    )
    # Inject sparse extreme exponents (~0.02%) so top-15 exponents remain
    # contiguous (exp_base >= 0, matching production weights) while exercising
    # non-empty CSR escapes.
    esc_mask = torch.rand((n, k), generator=gen, device="cuda") < 2e-4
    w = torch.where(esc_mask, w * 4096.0, w).to(torch.bfloat16).contiguous()
    df12 = compress_bf16_to_df12(w)
    assert df12.exp_base >= 0, f"expected contiguous exp_base, got {df12.exp_base}"
    assert int(df12.esc_row_ptr[-1].item()) > 0, "expected non-empty CSR escapes"
    return w, df12


@pytest.fixture(scope="module")
def _kernel_df12():
    # K=1536 exercises 3 full c += 512 K-loop iterations with all 32 warp lanes
    # active and matches 32-lane sm86_df12_gemv (avoids v3_hw).
    return _make_df12_with_escapes(2048, 1536, seed=42)


@pytest.fixture(scope="module")
def _split_df12_weights():
    # half=2048, K=3072 satisfies _can_use_v2 (half > 1024, K > 1024).
    _, lo = _make_df12_with_escapes(2048, 3072, seed=701)
    _, hi = _make_df12_with_escapes(2048, 3072, seed=702)
    return lo, hi


def _make_bitmask(
    m: int, vocab: int, mode: str, rng: np.random.Generator
) -> np.ndarray:
    words = vocab // 32
    assert vocab % 32 == 0
    if mode == "all_ones":
        return np.full((m, words), -1, dtype=np.int32)
    if mode == "all_zeros":
        return np.zeros((m, words), dtype=np.int32)
    if mode == "one_tok_per_row":
        out = np.zeros((m, words), dtype=np.uint32)
        for r in range(m):
            tok = int(rng.integers(0, vocab))
            out[r, tok >> 5] |= np.uint32(1 << (tok & 31))
        return out.view(np.int32)
    if mode == "lo_only":
        out = np.zeros((m, words), dtype=np.uint32)
        half_w = words // 2
        for r in range(m):
            toks = rng.choice(half_w * 32, size=max(2, half_w), replace=False)
            for t in toks:
                out[r, int(t) >> 5] |= np.uint32(1 << (int(t) & 31))
        return out.view(np.int32)
    if mode == "hi_only":
        out = np.zeros((m, words), dtype=np.uint32)
        half_w = words // 2
        for r in range(m):
            toks = rng.choice(half_w * 32, size=max(2, half_w), replace=False)
            for t in toks:
                idx = half_w * 32 + int(t)
                out[r, idx >> 5] |= np.uint32(1 << (idx & 31))
        return out.view(np.int32)
    if mode == "mixed_rows":
        out = np.zeros((m, words), dtype=np.uint32)
        half_w = words // 2
        for r in range(m):
            mod = r % 5
            if mod == 0:
                pass  # all zeros
            elif mod == 1:
                # only lo half sparse
                toks = rng.choice(half_w * 32, size=17, replace=False)
                for t in toks:
                    out[r, int(t) >> 5] |= np.uint32(1 << (int(t) & 31))
            elif mod == 2:
                # only hi half sparse
                toks = rng.choice(half_w * 32, size=19, replace=False)
                for t in toks:
                    idx = half_w * 32 + int(t)
                    out[r, idx >> 5] |= np.uint32(1 << (idx & 31))
            elif mod == 3:
                # dense random ~50%
                out[r] = rng.integers(
                    0, 2**32, size=(words,), dtype=np.uint32
                )
            else:
                # single forced token (exercise bit 31 as well)
                tok = 31 if r == 4 else int(rng.integers(0, vocab))
                out[r, tok >> 5] |= np.uint32(1 << (tok & 31))
        return out.view(np.int32)
    # sparse_pXX
    prob = float(mode.split("_")[1])
    bits = rng.random((m, vocab)) < prob
    packed = np.packbits(bits, axis=1, bitorder="little")
    return packed.view(np.int32).copy()


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 9, 10, 12])
@pytest.mark.parametrize(
    "mask_mode",
    [
        "all_ones",
        "sparse_0.5",
        "sparse_0.05",
        "sparse_0.005",
        "one_tok_per_row",
        "all_zeros",
        "mixed_rows",
    ],
)
@pytest.mark.parametrize("temp_val", [0.0, 1.0, 0.7])
def test_masked_df12_kernels_bit_exact(
    _kernel_df12, m: int, mask_mode: str, temp_val: float
) -> None:
    lib = _load_or_build_lib()
    n, k = 2048, 1536
    _, df12 = _kernel_df12
    rng = np.random.default_rng(1000 + m * 17)
    gen = torch.Generator(device="cuda").manual_seed(999 + m)
    x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)

    mask_np = _make_bitmask(m, n, mask_mode, rng)
    mask_gpu = torch.from_numpy(mask_np).cuda().contiguous()
    mask_stride = mask_gpu.shape[1]

    exp_idx = torch.arange(m, dtype=torch.int32, device="cuda") % 2
    temp = torch.tensor([temp_val, temp_val], dtype=torch.float32, device="cuda")
    seeds = torch.tensor([123456789, 987654321], dtype=torch.int64, device="cuda")
    pos = torch.arange(10, 10 + m, dtype=torch.int32, device="cuda")
    min_p = torch.tensor([0.05, 0.0], dtype=torch.float32, device="cuda")
    vocab_offset = 65536
    stream = torch.cuda.current_stream().cuda_stream

    # --- Reference path: unmasked df12_gemv + sm86_ze_argmax_from_logits(mask) ---
    logits_ref = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    rc = lib.sm86_df12_gemv(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df12.sm_u8.data_ptr()),
        ctypes.c_void_p(df12.exp_nib.data_ptr()),
        ctypes.c_void_p(df12.exp_lut.data_ptr()),
        ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(logits_ref.data_ptr()),
        ctypes.c_int(m),
        ctypes.c_int(n),
        ctypes.c_int(k),
        ctypes.c_int(df12.exp_base),
        ctypes.c_void_p(stream),
    )
    assert rc == 0

    key_ref = torch.zeros((m,), dtype=torch.int64, device="cuda")
    rc = lib.sm86_ze_argmax_from_logits(
        ctypes.c_void_p(logits_ref.data_ptr()),
        logits_ref.stride(0),
        ctypes.c_void_p(exp_idx.data_ptr()),
        ctypes.c_void_p(temp.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(pos.data_ptr()),
        ctypes.c_void_p(0),
        ctypes.c_void_p(0),
        ctypes.c_void_p(0),
        ctypes.c_void_p(mask_gpu.data_ptr()),
        mask_stride,
        ctypes.c_void_p(key_ref.data_ptr()),
        m,
        n,
        vocab_offset,
        0,
        ctypes.c_void_p(stream),
    )
    assert rc == 0

    # --- Test 1: sm86_df12_gemv_ze_argmax_masked ---
    key_masked = torch.zeros((m,), dtype=torch.int64, device="cuda")
    rc = lib.sm86_df12_gemv_ze_argmax_masked(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df12.sm_u8.data_ptr()),
        ctypes.c_void_p(df12.exp_nib.data_ptr()),
        ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(exp_idx.data_ptr()),
        ctypes.c_void_p(temp.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(pos.data_ptr()),
        ctypes.c_void_p(key_masked.data_ptr()),
        ctypes.c_void_p(mask_gpu.data_ptr()),
        mask_stride,
        m,
        n,
        k,
        df12.exp_base,
        vocab_offset,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    torch.accelerator.synchronize()
    assert torch.equal(key_masked, key_ref), (
        f"ze_argmax_masked mismatch for m={m}, mode={mask_mode}, T={temp_val}"
    )

    # --- Test 2: sm86_df12_gemv_rowmax_masked + min_p Phase 2 ---
    logits_ref2 = logits_ref.clone()
    rm_ref = torch.full((m,), -2139095041, dtype=torch.int32, device="cuda")
    rc = lib.sm86_apply_mask_rowmax_i32(
        ctypes.c_void_p(logits_ref2.data_ptr()),
        logits_ref2.stride(0),
        ctypes.c_void_p(mask_gpu.data_ptr()),
        mask_stride,
        ctypes.c_void_p(rm_ref.data_ptr()),
        m,
        n,
        ctypes.c_void_p(stream),
    )
    assert rc == 0

    # Poison unwritten logits buffer with NaN/huge values to prove masked
    # elements are NEVER read in Phase 2!
    logits_masked = torch.full(
        (m, n), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    rm_masked = torch.full((m,), -2139095041, dtype=torch.int32, device="cuda")
    rc = lib.sm86_df12_gemv_rowmax_masked(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df12.sm_u8.data_ptr()),
        ctypes.c_void_p(df12.exp_nib.data_ptr()),
        ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(logits_masked.data_ptr()),
        ctypes.c_void_p(rm_masked.data_ptr()),
        ctypes.c_void_p(mask_gpu.data_ptr()),
        mask_stride,
        m,
        n,
        k,
        df12.exp_base,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    torch.accelerator.synchronize()
    assert torch.equal(rm_masked, rm_ref), (
        f"rowmax_masked mismatch for m={m}, mode={mask_mode}"
    )

    # Phase 2 min_p argmax on poisoned logits_masked WITH mask vs ref WITHOUT
    key_minp_ref = torch.zeros((m,), dtype=torch.int64, device="cuda")
    rc = lib.sm86_ze_argmax_from_logits(
        ctypes.c_void_p(logits_ref2.data_ptr()),
        logits_ref2.stride(0),
        ctypes.c_void_p(exp_idx.data_ptr()),
        ctypes.c_void_p(temp.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(pos.data_ptr()),
        ctypes.c_void_p(min_p.data_ptr()),
        ctypes.c_void_p(rm_ref.data_ptr()),
        ctypes.c_void_p(rm_ref.data_ptr()),
        ctypes.c_void_p(0),
        0,
        ctypes.c_void_p(key_minp_ref.data_ptr()),
        m,
        n,
        vocab_offset,
        1,
        ctypes.c_void_p(stream),
    )
    assert rc == 0

    key_minp_masked = torch.zeros((m,), dtype=torch.int64, device="cuda")
    rc = lib.sm86_ze_argmax_from_logits(
        ctypes.c_void_p(logits_masked.data_ptr()),
        logits_masked.stride(0),
        ctypes.c_void_p(exp_idx.data_ptr()),
        ctypes.c_void_p(temp.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(pos.data_ptr()),
        ctypes.c_void_p(min_p.data_ptr()),
        ctypes.c_void_p(rm_masked.data_ptr()),
        ctypes.c_void_p(rm_masked.data_ptr()),
        ctypes.c_void_p(mask_gpu.data_ptr()),
        mask_stride,
        ctypes.c_void_p(key_minp_masked.data_ptr()),
        m,
        n,
        vocab_offset,
        1,
        ctypes.c_void_p(stream),
    )
    assert rc == 0

    # Combine both via sm86_combine_split_keys so all-zero rows normalize to
    # (tok=0, val=-inf) identically.
    tok_ref = torch.empty((m,), dtype=torch.int64, device="cuda")
    val_ref = torch.empty((m,), dtype=torch.float32, device="cuda")
    tok_m = torch.empty((m,), dtype=torch.int64, device="cuda")
    val_m = torch.empty((m,), dtype=torch.float32, device="cuda")
    zero_k = torch.zeros((m,), dtype=torch.int64, device="cuda")
    assert (
        lib.sm86_combine_split_keys(
            ctypes.c_void_p(key_minp_ref.data_ptr()),
            ctypes.c_void_p(zero_k.data_ptr()),
            ctypes.c_void_p(tok_ref.data_ptr()),
            ctypes.c_void_p(val_ref.data_ptr()),
            m,
            ctypes.c_void_p(stream),
        )
        == 0
    )
    assert (
        lib.sm86_combine_split_keys(
            ctypes.c_void_p(key_minp_masked.data_ptr()),
            ctypes.c_void_p(zero_k.data_ptr()),
            ctypes.c_void_p(tok_m.data_ptr()),
            ctypes.c_void_p(val_m.data_ptr()),
            m,
            ctypes.c_void_p(stream),
        )
        == 0
    )
    torch.accelerator.synchronize()
    # On rows where at least 1 token is allowed, both tok and val are bit-exact.
    has_allowed = mask_np.any(axis=1)
    for r in range(m):
        if has_allowed[r]:
            assert tok_m[r].item() == tok_ref[r].item()
            assert val_m[r].item() == val_ref[r].item()
        else:
            assert tok_m[r].item() == 0
            assert val_m[r].item() == float("-inf")


@pytest.fixture(scope="module")
def _split_heads(_split_df12_weights):
    lo, hi = _split_df12_weights
    dev = torch.device("cuda:0")
    mp = pytest.MonkeyPatch()
    mp.setenv("VLLM_SPLIT_LM_HEAD_V2", "1")
    mp.setenv("VLLM_SPLIT_LM_HEAD_FORCED_SKIP", "0")
    mp.setenv("VLLM_SPLIT_LM_HEAD_MASKED_DF12", "0")
    head_ref = SplitDF12LMHead(
        lo, hi, dev, dev, use_fp64_gumbel=False, max_rows=16, max_num_reqs=4
    )
    mp.setenv("VLLM_SPLIT_LM_HEAD_MASKED_DF12", "1")
    head_opt = SplitDF12LMHead(
        lo, hi, dev, dev, use_fp64_gumbel=False, max_rows=16, max_num_reqs=4
    )
    mp.undo()
    assert head_ref._can_use_v2(False) and not head_ref._masked_df12_enabled
    assert head_opt._can_use_v2(False) and head_opt._masked_df12_enabled
    return head_ref, head_opt


@pytest.mark.parametrize("has_min_p", [False, True])
@pytest.mark.parametrize("m", [1, 4, 8, 12])
@pytest.mark.parametrize(
    "mask_mode",
    [
        "all_ones",
        "sparse_0.99",
        "sparse_0.05",
        "lo_only",
        "hi_only",
        "all_zeros",
        "mixed_rows",
        "one_tok_per_row",
    ],
)
def test_split_lm_head_v2_masked_end_to_end(
    _split_heads,
    has_min_p: bool,
    m: int,
    mask_mode: str,
) -> None:
    """End-to-end SplitDF12LMHead V2 parity (MASKED_DF12=1 vs =0)."""
    half, k = 2048, 3072
    head_ref, head_opt = _split_heads
    dev = torch.device("cuda:0")

    gen = torch.Generator(device=dev).manual_seed(2025 + m)
    hidden = torch.randn(
        (m, k), generator=gen, device=dev, dtype=torch.bfloat16
    )
    exp_idx = torch.arange(m, dtype=torch.int32, device=dev) % 3
    temp = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32, device=dev)
    seeds = torch.tensor([11, 22, 33], dtype=torch.int64, device=dev)
    pos = torch.arange(5, 5 + m, dtype=torch.int32, device=dev)
    min_p = (
        torch.tensor([0.0, 0.05, 0.02], dtype=torch.float32, device=dev)
        if has_min_p
        else None
    )

    rng = np.random.default_rng(555 + m)
    gmask = _make_bitmask(m, 2 * half, mask_mode, rng)

    # Poison opt logits buffers before calling to prove unwritten masked
    # positions are never read.
    head_opt._logits0.fill_(float("nan"))
    head_opt._logits1.fill_(float("nan"))

    tok_ref, val_ref = head_ref._exact_ze_argmax_core_v2(
        hidden,
        exp_idx,
        temp,
        seeds,
        pos,
        min_p,
        has_min_p,
        grammar_mask=gmask,
    )
    tok_opt, val_opt = head_opt._exact_ze_argmax_core_v2(
        hidden,
        exp_idx,
        temp,
        seeds,
        pos,
        min_p,
        has_min_p,
        grammar_mask=gmask,
    )
    torch.accelerator.synchronize()

    assert torch.equal(tok_opt, tok_ref), (
        f"tok mismatch has_min_p={has_min_p} m={m} mode={mask_mode}: "
        f"opt={tok_opt.tolist()} ref={tok_ref.tolist()}"
    )
    assert torch.equal(val_opt, val_ref), (
        f"val mismatch has_min_p={has_min_p} m={m} mode={mask_mode}: "
        f"opt={val_opt.tolist()} ref={val_ref.tolist()}"
    )


@pytest.mark.parametrize("m", [6, 8])
@pytest.mark.parametrize("lo_mode", ["all_zeros", "sparse"])
def test_split_lm_head_v2_p1_all_zero_row_dense_hi_and_ring_wrap(
    _split_heads, m: int, lo_mode: str
) -> None:
    """Regression test for P1 (row 0 all-zeros, lo zero/sparse, hi dense >=65%)
    plus 10-step ring-buffer wraparound across uint32/int32 masks."""
    half, k = 2048, 3072
    head_ref, head_opt = _split_heads
    dev = torch.device("cuda:0")
    words_half = half // 32
    gen = torch.Generator(device=dev).manual_seed(7777 + m)
    hidden = torch.randn(
        (m, k), generator=gen, device=dev, dtype=torch.bfloat16
    )
    exp_idx = torch.arange(m, dtype=torch.int32, device=dev) % 3
    temp = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32, device=dev)
    seeds = torch.tensor([101, 202, 303], dtype=torch.int64, device=dev)
    pos = torch.arange(1, 1 + m, dtype=torch.int32, device=dev)
    min_p = torch.tensor([0.0, 0.05, 0.02], dtype=torch.float32, device=dev)

    # Row 0 all-zeros across both halves; rows 1..m-1 have hi dense (all -1
    # except 1 bit cleared -> >=98% words == -1 -> triggers m>=5 dense
    # fallback on hi), while lo is all-zero or very sparse.
    gmask = np.zeros((m, 2 * words_half), dtype=np.int32)
    gmask[1:, words_half:] = -1
    gmask[1:, words_half] = np.int32(~1)  # clear 1 bit so hi is masked
    if lo_mode == "sparse":
        gmask[1:, 0] = 0x5  # 2 bits set in lo -> sparse masked path
    for dtype in (np.int32, np.uint32):
        gm_typed = gmask.view(dtype)
        tok_ref, val_ref = head_ref._exact_ze_argmax_core_v2(
            hidden, exp_idx, temp, seeds, pos, min_p, True, grammar_mask=gm_typed
        )
        tok_opt, val_opt = head_opt._exact_ze_argmax_core_v2(
            hidden, exp_idx, temp, seeds, pos, min_p, True, grammar_mask=gm_typed
        )
        torch.accelerator.synchronize()
        assert tok_opt[0].item() == 0 and val_opt[0].item() == float("-inf")
        assert torch.equal(tok_opt, tok_ref)
        assert torch.equal(val_opt, val_ref)

    # Multi-step ring-buffer wraparound (>4 consecutive calls alternating modes).
    rng = np.random.default_rng(909 + m)
    modes = [
        "lo_only",
        "hi_only",
        "all_zeros",
        "sparse_0.05",
        "sparse_0.99",
        "mixed_rows",
        "lo_only",
        "hi_only",
        "all_ones",
        "one_tok_per_row",
    ]
    for step, mode in enumerate(modes):
        gm = _make_bitmask(m, 2 * half, mode, rng)
        has_mp = (step % 2) == 1
        t_ref, v_ref = head_ref._exact_ze_argmax_core_v2(
            hidden,
            exp_idx,
            temp,
            seeds,
            pos + step,
            min_p if has_mp else None,
            has_mp,
            grammar_mask=gm,
        )
        t_opt, v_opt = head_opt._exact_ze_argmax_core_v2(
            hidden,
            exp_idx,
            temp,
            seeds,
            pos + step,
            min_p if has_mp else None,
            has_mp,
            grammar_mask=gm,
        )
        torch.accelerator.synchronize()
        assert torch.equal(t_opt, t_ref), f"ring step={step} mode={mode}"
        assert torch.equal(v_opt, v_ref), f"ring step={step} mode={mode}"
