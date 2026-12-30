# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit & GPU tests for W9-3: skipping 262K SplitDF12LMHead on single-token
grammar-forced rows + skipping unconstrained half-masks & bitmask scatter."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_analyze_grammar_logit_mask_all_cases():
    from vllm.models.mistral.mistral5.nvidia.split_lm_head import (
        _is_half_mask_unconstrained,
        analyze_grammar_logit_mask,
    )

    vocab_size = 262144
    words = vocab_size // 32
    mask = np.zeros((7, words), dtype=np.int32)
    # Row 0: unconstrained (all -1) -> NOT forced
    mask[0].fill(-1)
    # Row 1: all zeros (0 allowed bits) -> NOT forced
    # Row 2: single forced bit at tok=0 (low half)
    mask[2, 0] = np.int32(1 << 0)
    # Row 3: single forced bit at tok=31 (sign bit of int32!)
    mask[3, 0] = np.int32(-2147483648)  # 1 << 31
    # Row 4: single forced bit at tok=262143 (last token in high half!)
    mask[4, words - 1] = np.int32(-2147483648)
    # Row 5: two bits in same word -> NOT forced
    mask[5, 10] = np.int32(0b1010)
    # Row 6: two bits in different words -> NOT forced
    mask[6, 1] = np.int32(1)
    mask[6, 5000] = np.int32(1 << 7)

    forced, unforced = analyze_grammar_logit_mask(mask, vocab_size)
    assert forced.tolist() == [-1, -1, 0, 31, 262143, -1, -1]
    assert unforced == [0, 1, 5, 6]

    assert _is_half_mask_unconstrained(mask[0:1, : words // 2])
    assert not _is_half_mask_unconstrained(mask[2:3, : words // 2])
    assert not _is_half_mask_unconstrained(mask[0:2, : words // 2])


def test_analyze_grammar_logit_mask_non_multiple_32_vocab():
    from vllm.models.mistral.mistral5.nvidia.split_lm_head import (
        analyze_grammar_logit_mask,
    )

    vocab_size = 100  # 4 words, last word has 4 valid bits (0..3) and 28 padding bits
    mask = np.zeros((4, 4), dtype=np.int32)
    # Row 0: unconstrained valid bits (padding bits 0, as llguidance emits)
    mask[0, :3] = -1
    mask[0, 3] = np.int32(0b1111)
    # Row 1: 1 valid bit at tok=99 + stray padding bit at bit 5 (ignored!)
    mask[1, 3] = np.int32((1 << 3) | (1 << 5))
    # Row 2: 1 valid bit at tok=10 + stray padding bit in word 3 (ignored!)
    mask[2, 0] = np.int32(1 << 10)
    mask[2, 3] = np.int32(1 << 7)
    # Row 3: only stray padding bit in word 3 -> 0 valid bits -> NOT forced
    mask[3, 3] = np.int32(1 << 5)

    forced, unforced = analyze_grammar_logit_mask(mask, vocab_size)
    assert forced.tolist() == [-1, 99, 10, -1]
    assert unforced == [0, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_structured_outputs_unconstrained_row_skip_bit_exact():
    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

    device = torch.device("cuda:0")
    vocab_size = 4096
    words = vocab_size // 32
    worker = StructuredOutputsWorker(vocab_size=vocab_size, mask_stride=4)

    torch.manual_seed(7)
    logits = torch.randn(4, vocab_size, dtype=torch.bfloat16, device=device)
    ref = logits.clone()

    # All-unconstrained warmup call compiles the kernel (sets _kernel_compiled).
    all_open = np.full((4, words), -1, dtype=np.int32)
    batch = SimpleNamespace(
        req_ids=["r0"],
        cu_num_logits=torch.tensor([0, 4], dtype=torch.int32, device=device),
    )
    assert not worker._kernel_compiled
    worker.apply_grammar_bitmask(logits, batch, ["r0"], all_open)
    assert worker._kernel_compiled
    assert torch.equal(logits, ref)

    # Subsequent all-unconstrained call takes the fast skip path cleanly.
    worker.apply_grammar_bitmask(logits, batch, ["r0"], all_open)
    assert torch.equal(logits, ref)

    # Multi-request row filtering: req0 (rows 0..1) and req1 (rows 2..3),
    # mixing unconstrained and constrained rows across requests.
    worker2 = StructuredOutputsWorker(vocab_size=vocab_size, mask_stride=2)
    worker2._kernel_compiled = True
    batch2 = SimpleNamespace(
        req_ids=["r0", "r1"],
        cu_num_logits=torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
    )
    mixed = np.full((4, words), -1, dtype=np.int32)
    mixed[1].fill(0)
    mixed[1, 123 // 32] = np.int32(1 << (123 % 32))
    mixed[3].fill(0)
    mixed[3, 0] = np.int32(0b10101)
    worker2.apply_grammar_bitmask(logits, batch2, ["r0", "r1"], mixed)

    assert torch.equal(logits[0], ref[0])
    assert torch.equal(logits[2], ref[2])
    assert torch.isfinite(logits[1, 123])
    assert int(torch.isfinite(logits[1]).sum().item()) == 1
    assert torch.equal(logits[1, 123], ref[1, 123])
    assert int(torch.isfinite(logits[3]).sum().item()) == 3
    for t in (0, 2, 4):
        assert torch.equal(logits[3, t], ref[3, t])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_split_lm_head_forced_skip_and_half_mask_bypass_bit_exact():
    """Verify on GPU 0 (using dev0=dev1=cuda:0 so Safe Desktop GPU 1 is never
    touched!) that SplitDF12LMHead forced-row skip and per-half unconstrained
    bypass match the unskipped SplitDF12LMHead bit-for-bit."""
    from vllm.models.mistral.mistral5.nvidia.sm86_df12 import compress_bf16_to_df12
    from vllm.models.mistral.mistral5.nvidia.split_lm_head import SplitDF12LMHead

    dev = torch.device("cuda:0")
    torch.manual_seed(99)
    half, k_dim = 8192, 256
    w_full = torch.randn(2 * half, k_dim, dtype=torch.bfloat16, device=dev) * 0.2
    lo = compress_bf16_to_df12(w_full[:half])
    hi = compress_bf16_to_df12(w_full[half:])
    split = SplitDF12LMHead(
        lo, hi, dev, dev, use_fp64_gumbel=False, max_rows=8, max_num_reqs=4
    )

    m = 4
    x = torch.randn(m, k_dim, dtype=torch.bfloat16, device=dev)
    exp = torch.zeros(m, dtype=torch.int64, device=dev)
    temps = torch.tensor([0.7], dtype=torch.float32, device=dev)
    seeds = torch.tensor([12345], dtype=torch.int64, device=dev)
    pos = torch.tensor([10, 11, 12, 13], dtype=torch.int64, device=dev)
    min_p = torch.tensor([0.05], dtype=torch.float32, device=dev)
    words = (2 * half) // 32

    # Case 1: Partial forced (rows 0, 2 forced; row 1 low-half only constrained;
    # row 3 completely unconstrained).
    gm_partial = np.full((m, words), -1, dtype=np.int32)
    gm_partial[0].fill(0)
    gm_partial[0, 5] = np.int32(1 << 17)  # tok 177 (low half)
    gm_partial[1, : half // 32] = np.int32(0x55555555)  # hi half stays all -1!
    gm_partial[2].fill(0)
    gm_partial[2, half // 32 + 3] = np.int32(1 << 9)  # tok 8192 + 105 (hi half)

    # Case 2: Exactly 1 unforced row (rows 0, 2, 3 forced; row 1 unforced ->
    # triggers zero-alloc m=1 DF12 slice fast path!).
    gm_one_unforced = np.zeros((m, words), dtype=np.int32)
    gm_one_unforced[0, 5] = np.int32(1 << 17)  # tok 177 (low half)
    gm_one_unforced[1].fill(-1)
    gm_one_unforced[1, : half // 32] = np.int32(0x55555555)
    gm_one_unforced[2, half // 32 + 3] = np.int32(1 << 9)  # tok 8192 + 105
    gm_one_unforced[3, words - 1] = np.uint32(1 << 31).view(np.int32)

    # Case 3: All 4 rows forced (should skip 262K GEMV entirely).
    gm_all = np.zeros((m, words), dtype=np.int32)
    expected_all = [0, 31, half, 2 * half - 1]
    for r, tok in enumerate(expected_all):
        gm_all[r, tok // 32] = np.uint32(1 << (tok % 32)).view(np.int32)

    for use_fp64 in (False, True):
        split_h = SplitDF12LMHead(
            lo, hi, dev, dev, use_fp64_gumbel=use_fp64, max_rows=8, max_num_reqs=4
        )
        for temp_val in (0.0, 0.7):
            temps.fill_(temp_val)
            for mp_val in (None, 0.05, 1.0):
                has_min_p = mp_val is not None
                if has_min_p:
                    min_p.fill_(mp_val)
                for gm in (gm_partial, gm_one_unforced, gm_all):
                    split_h._forced_skip_enabled = False
                    ref_tok, _ = split_h.exact_ze_argmax(
                        x, exp, temps, seeds, pos, min_p if has_min_p else None,
                        has_min_p, use_fp64, grammar_mask=gm,
                    )
                    ref_tok = ref_tok.clone()

                    split_h._forced_skip_enabled = True
                    got_tok, _ = split_h.exact_ze_argmax(
                        x, exp, temps, seeds, pos, min_p if has_min_p else None,
                        has_min_p, use_fp64, grammar_mask=gm,
                    )
                    assert torch.equal(got_tok, ref_tok), (
                        f"Mismatch (fp64={use_fp64}, T={temp_val}, "
                        f"min_p={mp_val}): "
                        f"{got_tok.tolist()} vs {ref_tok.tolist()}"
                    )

    # Exercise >=6 alternating (need_lo, need_hi) calls to verify 4-slot mask
    # ring wrap-around with independent per-GPU event tracking.
    gm_lo_only = np.full((m, words), -1, dtype=np.int32)
    gm_lo_only[:, : half // 32] = np.int32(0x55555555)
    gm_hi_only = np.full((m, words), -1, dtype=np.int32)
    gm_hi_only[:, half // 32 :] = np.int32(0x33333333)
    gm_both = np.full((m, words), np.int32(0x55555555), dtype=np.int32)
    gm_none = np.full((m, words), -1, dtype=np.int32)
    temps.fill_(0.7)
    min_p.fill_(0.05)
    for gm in (gm_lo_only, gm_hi_only, gm_both, gm_none, gm_hi_only, gm_lo_only):
        split._forced_skip_enabled = False
        ref_t, _ = split.exact_ze_argmax(
            x, exp, temps, seeds, pos, min_p, True, False, grammar_mask=gm,
        )
        ref_t = ref_t.clone()
        split._forced_skip_enabled = True
        got_t, _ = split.exact_ze_argmax(
            x, exp, temps, seeds, pos, min_p, True, False, grammar_mask=gm,
        )
        assert torch.equal(got_t, ref_t)

    # Confirm all-forced path never invokes the 262K LM-head core at all,
    # and exercises >16 calls to verify pinned async ring wrap-around.
    called = []
    orig_core = split._exact_ze_argmax_core

    def _spy(*args, **kwargs):
        called.append(True)
        return orig_core(*args, **kwargs)

    split._exact_ze_argmax_core = _spy
    split._forced_skip_enabled = True
    for _ in range(20):
        got_all, _ = split.exact_ze_argmax(
            x, exp, temps, seeds, pos, min_p, True, False, grammar_mask=gm_all,
        )
        assert got_all.tolist() == expected_all
    assert called == []
