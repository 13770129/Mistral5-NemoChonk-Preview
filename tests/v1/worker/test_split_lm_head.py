# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact parity tests for the split-vocab DF12 lm_head."""

import numpy as np
import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
    compress_bf16_to_df12,
    df12_linear,
)
from vllm.models.mistral.mistral_large5.nvidia.split_lm_head import (
    SplitDF12LMHead,
    _combine_split_best_kernel,
    build_grammar_logit_mask,
    split_df12_weight,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _exact_ze_target_argmax_kernel,
)

pytest.importorskip("triton")
if not current_platform.is_cuda_alike() or torch.accelerator.device_count() < 2:
    pytest.skip("requires two CUDA GPUs", allow_module_level=True)

DEV0 = torch.device("cuda:0")
DEV1 = torch.device("cuda:1")


def _build_head(seed: int = 0):
    torch.manual_seed(seed)
    n, k = 32768, 64
    w = torch.randn(n, k, dtype=torch.bfloat16, device=DEV0) * 0.1
    lo, hi = split_df12_weight(w, DEV1)
    full = compress_bf16_to_df12(w)
    return w, full, lo, hi


def test_split_df12_forward_full_is_bit_exact():
    w, full, lo, hi = _build_head(0)
    head = SplitDF12LMHead(lo, hi, DEV0, DEV1, False, 16, 4)
    torch.manual_seed(1)
    for m in (1, 4, 8, 16):
        x = torch.randn(m, w.shape[1], dtype=torch.bfloat16, device=DEV0) * 0.1
        ref = df12_linear(x, full)
        got = head.forward_full(x)
        assert torch.equal(got, ref)


@pytest.mark.parametrize("use_fp64", [False, True])
@pytest.mark.parametrize("max_rows", [8, 16])
def test_split_df12_exact_ze_argmax_is_bit_exact(use_fp64: bool, max_rows: int):
    w, full, lo, hi = _build_head(3)
    head = SplitDF12LMHead(lo, hi, DEV0, DEV1, use_fp64, max_rows, 4)
    torch.manual_seed(2)
    n, k = w.shape
    m = max_rows
    x = torch.randn(m, k, dtype=torch.bfloat16, device=DEV0) * 0.1
    exp_idx = (torch.arange(m, dtype=torch.int32, device=DEV0) % 4).contiguous()
    temp = torch.tensor([0.0, 0.6, 1.0, 0.8], dtype=torch.float32, device=DEV0)
    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=DEV0)
    pos = torch.arange(m, dtype=torch.int32, device=DEV0) + 5
    minp = torch.tensor([0.0, 0.005, 0.0, 0.02], dtype=torch.float32, device=DEV0)

    for has_min_p in (False, True):
        min_p_t = minp if has_min_p else None
        got_tok, got_val = head.exact_ze_argmax(
            x, exp_idx, temp, seeds, pos, min_p_t, has_min_p, use_fp64
        )
        # Reference single-GPU full-vocab path.
        logits = df12_linear(x, full)
        val_dtype = torch.float64 if use_fp64 else torch.float32
        local_max = torch.empty((m, n // 8192), dtype=val_dtype, device=DEV0)
        local_arg = torch.empty((m, n // 8192), dtype=torch.int64, device=DEV0)
        row_max = logits.max(dim=-1).values.to(torch.float32) if has_min_p else None
        _exact_ze_target_argmax_kernel[(m, n // 8192)](
            local_arg, local_arg.stride(0),
            local_max, local_max.stride(0),
            logits, logits.stride(0),
            exp_idx, temp, seeds, pos,
            min_p_t, row_max, n, vocab_offset=0,
            BLOCK_SIZE=8192, USE_FP64=use_fp64,
            APPLY_TEMPERATURE=True, HAS_MIN_P=has_min_p,
        )
        padded = triton.next_power_of_2(n // 8192)
        # Reuse the split combine kernel to reduce/compare against -inf hi.
        best_val = torch.empty(m, dtype=val_dtype, device=DEV0)
        best_tok = torch.empty(m, dtype=torch.int64, device=DEV0)
        hi_val = torch.full((m,), float("-inf"), dtype=val_dtype, device=DEV0)
        hi_idx = torch.zeros(m, dtype=torch.int32, device=DEV0)
        _combine_split_best_kernel[(m,)](
            local_max, local_max.stride(0),
            local_arg, local_arg.stride(0),
            hi_val, hi_idx, best_val, best_tok,
            n // 8192, PADDED_BLOCKS=padded,
        )
        assert torch.equal(got_tok, best_tok)
        assert torch.equal(got_val, best_val)


def test_build_grammar_logit_mask_cpu():
    """CPU bitmask row mapping parity with structured_outputs_worker."""

    class FakeGrammarOutput:

        def __init__(self, ids, bitmask):
            self.structured_output_request_ids = ids
            self.grammar_bitmask = bitmask

    class FakeInputBatch:

        def __init__(self, req_ids, cu):
            self.req_ids = req_ids
            self.cu_num_logits_np = cu

    vocab_size = 64
    words = (vocab_size + 31) // 32
    bitmask = np.array([[1, 0], [0, 1]], dtype=np.int32)
    go = FakeGrammarOutput(["r1"], bitmask)
    ib = FakeInputBatch(["r0", "r1"], np.array([0, 2, 4]))
    out = build_grammar_logit_mask(go, ib, 4, vocab_size)
    assert out.dtype == np.int32
    assert out.shape == (4, words)
    assert np.array_equal(out[0], [-1, -1])
    assert np.array_equal(out[1], [-1, -1])
    assert np.array_equal(out[2], bitmask[0])
    assert np.array_equal(out[3], bitmask[1])

    # nlog < mask_stride: only the mapped row takes bitmask[0]; the
    # remaining r1 rows stay unmasked (-1).
    ib_short = FakeInputBatch(["r0", "r1"], np.array([0, 1, 2]))
    out_short = build_grammar_logit_mask(go, ib_short, 4, vocab_size)
    assert np.array_equal(out_short[0], [-1, -1])
    assert np.array_equal(out_short[1], bitmask[0])
    assert np.array_equal(out_short[2], [-1, -1])
    assert np.array_equal(out_short[3], [-1, -1])

    # Unsupported inputs fall back to None.
    assert build_grammar_logit_mask(
        FakeGrammarOutput(["r1"], np.zeros((2, 3), dtype=np.int32)),
        ib, 4, vocab_size) is None
    assert build_grammar_logit_mask(
        FakeGrammarOutput(["r1"], np.zeros((2, 3, 1), dtype=np.int32)),
        ib, 4, vocab_size) is None
    assert build_grammar_logit_mask(
        FakeGrammarOutput(["rx"], bitmask), ib, 4, vocab_size) is None


def test_adaptive_build_grammar_logit_mask_cpu():
    """Adaptive grammar masks use only the bitmask extent, not the stale
    host cu_num_logits_np upper bound."""

    class FakeGrammarOutput:

        def __init__(self, ids, bitmask):
            self.structured_output_request_ids = ids
            self.grammar_bitmask = bitmask

    class FakeInputBatch:

        def __init__(self, req_ids, cu):
            self.req_ids = req_ids
            self.cu_num_logits_np = cu

    vocab_size = 64
    words = (vocab_size + 31) // 32
    mask_stride = 6
    bitmask = np.arange(mask_stride * words, dtype=np.int32).reshape(
        mask_stride, words
    )

    # Single request: stale cu upper bound (6) exceeds m=3 and is
    # ignored; rows [0, m) come from the first m bitmask rows.
    go = FakeGrammarOutput(["r1"], bitmask)
    ib = FakeInputBatch(["r1"], np.array([0, 6]))
    out = build_grammar_logit_mask(go, ib, 3, vocab_size, adaptive=True)
    assert out.dtype == np.int32
    assert out.shape == (3, words)
    assert np.array_equal(out, bitmask[:3])

    # Multi-request adaptive falls back to None: full lossless path.
    ib_multi = FakeInputBatch(["r0", "r1"], np.array([0, 3, 6]))
    assert (
        build_grammar_logit_mask(go, ib_multi, 3, vocab_size, adaptive=True)
        is None
    )

    # Reviewer-specified safeguards: m > mask_stride, multiple ids, and a
    # mismatched request id all fall back to None.
    assert (
        build_grammar_logit_mask(go, ib, 7, vocab_size, adaptive=True)
        is None
    )
    go_multi_ids = FakeGrammarOutput(["r1", "r2"], bitmask)
    assert (
        build_grammar_logit_mask(go_multi_ids, ib, 3, vocab_size, adaptive=True)
        is None
    )
    go_bad_id = FakeGrammarOutput(["rx"], bitmask)
    assert (
        build_grammar_logit_mask(go_bad_id, ib, 3, vocab_size, adaptive=True)
        is None
    )


@pytest.mark.parametrize("use_fp64", [False, True])
@pytest.mark.parametrize("has_min_p", [False, True])
def test_split_df12_exact_ze_argmax_grammar_mask(use_fp64, has_min_p):
    w, full, lo, hi = _build_head(7)
    head = SplitDF12LMHead(lo, hi, DEV0, DEV1, use_fp64, 8, 4)
    n, k = w.shape
    half = head.half
    assert half == 16384 and half % 32 == 0
    words = head._mask_words_total
    assert words == (2 * half + 31) // 32

    m = 4
    torch.manual_seed(11)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=DEV0) * 0.1
    exp_idx = (torch.arange(m, dtype=torch.int32, device=DEV0) % 4).contiguous()
    temp = torch.tensor([0.0, 0.6, 1.0, 0.8],
                        dtype=torch.float32, device=DEV0)
    seeds = torch.tensor([11, 22, 33, 44],
                         dtype=torch.int64, device=DEV0)
    pos = torch.arange(m, dtype=torch.int32, device=DEV0) + 5
    minp = torch.tensor([0.0, 0.005, 0.0, 0.02],
                        dtype=torch.float32, device=DEV0)

    # Row 0 is all-allowed (-1); rows 1.. allow only every 512th token.
    allowed = np.zeros((m, n), dtype=bool)
    allowed[0, :] = True
    allowed[1:, ::512] = True
    b8 = np.packbits(allowed, bitorder="little").reshape(m, words, 4)
    b32 = b8.astype(np.uint32)
    mask = (
        b32[:, :, 0]
        | (b32[:, :, 1] << 8)
        | (b32[:, :, 2] << 16)
        | (b32[:, :, 3] << 24)
    ).astype(np.int32)

    min_p_t = minp if has_min_p else None
    got_tok, got_val = head.exact_ze_argmax(
        x, exp_idx, temp, seeds, pos, min_p_t, has_min_p, use_fp64,
        grammar_mask=mask,
    )

    # Reference: masked full-vocab df12 logits.
    logits = df12_linear(x, full)
    allowed_t = torch.from_numpy(allowed).to(DEV0)
    masked = logits.masked_fill(~allowed_t, float("-inf"))
    val_dtype = torch.float64 if use_fp64 else torch.float32
    local_max = torch.empty((m, n // 8192), dtype=val_dtype, device=DEV0)
    local_arg = torch.empty((m, n // 8192), dtype=torch.int64, device=DEV0)
    row_max = masked.max(dim=-1).values.to(torch.float32) if has_min_p else None
    _exact_ze_target_argmax_kernel[(m, n // 8192)](
        local_arg, local_arg.stride(0),
        local_max, local_max.stride(0),
        masked, masked.stride(0),
        exp_idx, temp, seeds, pos,
        min_p_t, row_max, n, vocab_offset=0,
        BLOCK_SIZE=8192, USE_FP64=use_fp64,
        APPLY_TEMPERATURE=True, HAS_MIN_P=has_min_p,
    )
    padded = triton.next_power_of_2(n // 8192)
    best_val = torch.empty(m, dtype=val_dtype, device=DEV0)
    best_tok = torch.empty(m, dtype=torch.int64, device=DEV0)
    hi_val = torch.full((m,), float("-inf"), dtype=val_dtype, device=DEV0)
    hi_idx = torch.zeros(m, dtype=torch.int32, device=DEV0)
    _combine_split_best_kernel[(m,)](
        local_max, local_max.stride(0),
        local_arg, local_arg.stride(0),
        hi_val, hi_idx, best_val, best_tok,
        n // 8192, PADDED_BLOCKS=padded,
    )
    assert torch.equal(got_tok, best_tok)
    assert torch.equal(got_val, best_val)
    # Sparse rows guarantee a winner from the allowed set.
    assert bool((got_tok[1:] % 512 == 0).all())

def _full_topk_ref(x, full, k):
    """Unscaled full-vocab df12 top-k (draft selection reference)."""
    return torch.topk(df12_linear(x, full).float(), k, dim=-1)


def test_top_k_tokens_matches_full_topk():
    """Split-head top-k ids/values equal the full-vocab df12 top-k."""
    w, full, lo, hi = _build_head(5)
    head = SplitDF12LMHead(lo, hi, DEV0, DEV1, False, 16, 4)
    torch.manual_seed(6)
    k = 32
    for m in (1, 16):
        x = torch.randn(
            m, w.shape[1], dtype=torch.bfloat16, device=DEV0
        ) * 0.1
        ref_vals, _ = _full_topk_ref(x, full, k)
        got_ids, got_vals = head.top_k_tokens(x, k)
        assert got_ids.dtype == torch.int64
        assert torch.equal(got_vals, ref_vals)
        logits = df12_linear(x, full)
        for r in range(m):
            assert got_ids[r].unique().numel() == k
            assert torch.equal(
                logits[r][got_ids[r]].float(), got_vals[r]
            )


def test_top_k_tokens_chunked_matches_full_topk():
    """Rows beyond max_rows chunk losslessly through the same pipeline."""
    w, full, lo, hi = _build_head(9)
    head = SplitDF12LMHead(lo, hi, DEV0, DEV1, False, 4, 4)
    torch.manual_seed(10)
    k = 32
    m = 6
    x = torch.randn(m, w.shape[1], dtype=torch.bfloat16, device=DEV0) * 0.1
    ref_vals, _ = _full_topk_ref(x, full, k)
    got_ids, got_vals = head.top_k_tokens(x, k)
    assert got_ids.dtype == torch.int64
    assert torch.equal(got_vals, ref_vals)
    logits = df12_linear(x, full)
    for r in range(m):
        assert got_ids[r].unique().numel() == k
        assert torch.equal(
            logits[r][got_ids[r]].float(), got_vals[r]
        )


def test_top_k_tokens_scale_soft_cap():
    """Scale and soft-cap apply like LogitsProcessor; ids stay unscaled."""
    w, full, lo, hi = _build_head(13)
    head = SplitDF12LMHead(lo, hi, DEV0, DEV1, False, 16, 4)
    torch.manual_seed(14)
    k = 32
    m = 8
    scale, soft_cap = 2.5, 30.0
    x = torch.randn(m, w.shape[1], dtype=torch.bfloat16, device=DEV0) * 0.1
    ref_vals, _ = _full_topk_ref(x, full, k)
    exp_vals = torch.tanh(ref_vals * scale / soft_cap) * soft_cap
    got_ids, got_vals = head.top_k_tokens(
        x, k, scale=scale, soft_cap=soft_cap
    )
    assert torch.equal(got_vals, exp_vals)
    logits = df12_linear(x, full)
    for r in range(m):
        assert got_ids[r].unique().numel() == k
        exp = (
            torch.tanh(logits[r][got_ids[r]].float() * scale / soft_cap)
            * soft_cap
        )
        assert torch.equal(exp, got_vals[r])
