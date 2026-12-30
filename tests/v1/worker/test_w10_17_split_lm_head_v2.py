# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exactness & edge-case tests for W10-17 SplitDF12LMHead V2 kernels.

Runs exclusively on GPU 0 (never touches GPU 1 / live Vault) by placing both
lo and hi DF12 halves on cuda:0 and comparing V2 against the legacy Triton path
bit-for-bit across temperatures, min_p, grammar masks, dtypes, and odd sizes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import compress_bf16_to_df12
from vllm.models.mistral.mistral5.nvidia.split_lm_head import SplitDF12LMHead

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_split_head(
    half: int, k: int, *, seed: int = 0, add_escapes: bool = True
) -> SplitDF12LMHead:
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(seed)
    w_lo = torch.randn((half, k), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    w_hi = torch.randn((half, k), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    if add_escapes:
        # Inject sparse large/small outliers to exercise CSR escape path while
        # keeping exp_base >= 0 (contiguous top-15 exponent window).
        rows = torch.arange(0, half, 64, device="cuda:0")
        cols = (rows * 7) % k
        w_lo[rows, cols] = torch.tensor(2048.0, dtype=torch.bfloat16, device="cuda:0")
        w_hi[rows, cols] = torch.tensor(-1024.0, dtype=torch.bfloat16, device="cuda:0")
    lo = compress_bf16_to_df12(w_lo)
    hi = compress_bf16_to_df12(w_hi)
    assert lo.exp_base >= 0 and hi.exp_base >= 0
    return SplitDF12LMHead(
        lo=lo,
        hi=hi,
        device0=torch.device("cuda:0"),
        device1=torch.device("cuda:0"),
        use_fp64_gumbel=False,
        max_rows=16,
        max_num_reqs=8,
    )


def _run_pair(
    head: SplitDF12LMHead,
    hidden: torch.Tensor,
    exp_idx: torch.Tensor,
    temp: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    min_p: torch.Tensor | None,
    has_min_p: bool,
    grammar_mask: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    head._v2_enabled = False
    tok_ref, val_ref = head.exact_ze_argmax(
        hidden,
        exp_idx,
        temp,
        seeds,
        pos,
        min_p,
        has_min_p,
        use_fp64=False,
        grammar_mask=grammar_mask,
    )
    tok_ref, val_ref = tok_ref.clone(), val_ref.clone()

    head._v2_enabled = True
    tok_v2, val_v2 = head.exact_ze_argmax(
        hidden,
        exp_idx,
        temp,
        seeds,
        pos,
        min_p,
        has_min_p,
        use_fp64=False,
        grammar_mask=grammar_mask,
    )
    tok_v2, val_v2 = tok_v2.clone(), val_v2.clone()
    torch.accelerator.synchronize()
    return tok_ref, val_ref, tok_v2, val_v2


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("temp_val", [0.0, 0.6, 1.0, 1.35])
@pytest.mark.parametrize("has_min_p", [False, True])
def test_v2_unconstrained_bit_exact(m: int, temp_val: float, has_min_p: bool) -> None:
    half, k = 16384, 1536
    head = _make_split_head(half, k, seed=100 + m)
    assert head._can_use_v2(use_fp64=False)
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(200 + m)
    hidden = torch.randn((m, k), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    exp_idx = torch.arange(m, dtype=torch.int64, device="cuda:0") % 4
    temp = torch.full((4,), temp_val, dtype=torch.float32, device="cuda:0")
    seeds = torch.tensor(
        [42, 1337, -999999999999, 2**61 - 1], dtype=torch.int64, device="cuda:0"
    )
    pos = torch.arange(10, 10 + m, dtype=torch.int64, device="cuda:0")
    min_p = (
        torch.tensor([0.005, 0.05, 0.0, 0.25], dtype=torch.float32, device="cuda:0")
        if has_min_p
        else None
    )

    tok_ref, val_ref, tok_v2, val_v2 = _run_pair(
        head, hidden, exp_idx, temp, seeds, pos, min_p, has_min_p
    )
    assert torch.equal(tok_v2, tok_ref), f"tok mismatch: {tok_v2} vs {tok_ref}"
    assert torch.equal(val_v2, val_ref), f"val mismatch: {val_v2} vs {val_ref}"


def test_v2_mixed_temps_int32_and_invalid_req_idx() -> None:
    half, k, m = 16384, 1536, 6
    head = _make_split_head(half, k, seed=77)
    assert head._can_use_v2(use_fp64=False)
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(88)
    hidden = torch.randn((m, k), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    exp_idx = torch.tensor([0, 1, 2, -1, 3, 0], dtype=torch.int32, device="cuda:0")
    temp = torch.tensor([0.0, 1.0, 0.7, 1.5], dtype=torch.float32, device="cuda:0")
    seeds = torch.tensor([7, 8, 9, 10], dtype=torch.int64, device="cuda:0")
    pos = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device="cuda:0")
    min_p = torch.tensor([0.0, 0.005, 0.02, 0.1], dtype=torch.float32, device="cuda:0")

    for has_min_p in (False, True):
        tok_ref, val_ref, tok_v2, val_v2 = _run_pair(
            head,
            hidden,
            exp_idx,
            temp,
            seeds,
            pos,
            min_p if has_min_p else None,
            has_min_p,
        )
        assert torch.equal(tok_v2, tok_ref)
        assert torch.equal(val_v2, val_ref)


@pytest.mark.parametrize("has_min_p", [False, True])
@pytest.mark.parametrize("mask_mode", ["lo_only", "hi_only", "both", "all_blocked"])
def test_v2_grammar_masks_bit_exact(has_min_p: bool, mask_mode: str) -> None:
    half, k, m = 8192, 1536, 4
    head = _make_split_head(half, k, seed=301)
    assert head._can_use_v2(use_fp64=False)
    # Disable forced-skip so we explicitly test the masked V2 kernels on all rows.
    head._forced_skip_enabled = False
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(302)
    hidden = torch.randn((m, k), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    exp_idx = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device="cuda:0")
    temp = torch.tensor([0.0, 1.0], dtype=torch.float32, device="cuda:0")
    seeds = torch.tensor([11, 22], dtype=torch.int64, device="cuda:0")
    pos = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device="cuda:0")
    min_p = (
        torch.tensor([0.0, 0.01], dtype=torch.float32, device="cuda:0")
        if has_min_p
        else None
    )

    words_lo = half // 32
    words_tot = 2 * words_lo
    mask = np.full((m, words_tot), -1, dtype=np.int32)
    rng = np.random.default_rng(42)
    sparse = rng.integers(0, 2**31, size=(m, words_lo), dtype=np.int32)
    if mask_mode == "lo_only":
        mask[:, :words_lo] = sparse
    elif mask_mode == "hi_only":
        mask[:, words_lo:] = sparse
    elif mask_mode == "both":
        mask[:, :words_lo] = sparse
        mask[:, words_lo:] = sparse
    elif mask_mode == "all_blocked":
        mask[:] = 0

    tok_ref, val_ref, tok_v2, val_v2 = _run_pair(
        head, hidden, exp_idx, temp, seeds, pos, min_p, has_min_p, grammar_mask=mask
    )
    assert torch.equal(tok_v2, tok_ref)
    assert torch.equal(val_v2, val_ref)


def test_v2_tie_breaking_and_odd_half_size() -> None:
    # Odd half size (not divisible by 4) + zero x => all-0 exact tie must
    # break to token 0 (lowest token ID).
    half, k, m = 4099, 1536, 3
    w_lo = torch.zeros((half, k), dtype=torch.bfloat16, device="cuda:0")
    w_hi = torch.zeros((half, k), dtype=torch.bfloat16, device="cuda:0")
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(500)
    w_lo.normal_(generator=gen)
    w_hi.normal_(generator=gen)
    lo = compress_bf16_to_df12(w_lo)
    hi = compress_bf16_to_df12(w_hi)
    head = SplitDF12LMHead(
        lo=lo,
        hi=hi,
        device0=torch.device("cuda:0"),
        device1=torch.device("cuda:0"),
        use_fp64_gumbel=False,
        max_rows=8,
        max_num_reqs=4,
    )
    assert head._can_use_v2(use_fp64=False)
    hidden = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda:0")
    exp_idx = torch.zeros((m,), dtype=torch.int32, device="cuda:0")
    temp = torch.tensor([0.0], dtype=torch.float32, device="cuda:0")
    seeds = torch.tensor([0], dtype=torch.int64, device="cuda:0")
    pos = torch.arange(m, dtype=torch.int32, device="cuda:0")
    min_p = torch.tensor([0.01], dtype=torch.float32, device="cuda:0")

    for has_min_p in (False, True):
        tok_ref, val_ref, tok_v2, val_v2 = _run_pair(
            head,
            hidden,
            exp_idx,
            temp,
            seeds,
            pos,
            min_p if has_min_p else None,
            has_min_p,
        )
        assert torch.equal(tok_v2, tok_ref)
        expected_zero = torch.zeros((m,), dtype=torch.int64, device="cuda:0")
        assert torch.equal(tok_v2, expected_zero)
        assert torch.equal(val_v2, val_ref)


def test_v2_dtype_coercion_and_small_k_fallback() -> None:
    # Non-default dtypes for temp/seeds/min_p must coerce safely and stay
    # bit-exact vs legacy.
    half, k, m = 4096, 1536, 3
    head = _make_split_head(half, k, seed=901)
    assert head._can_use_v2(use_fp64=False)
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(902)
    hidden = torch.randn((m, k), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    exp_idx = torch.tensor([0, 1, 0], dtype=torch.int64, device="cuda:0")
    temp = torch.tensor([0.7, 1.0], dtype=torch.float64, device="cuda:0")
    seeds = torch.tensor([123, 456], dtype=torch.int32, device="cuda:0")
    pos = torch.tensor([1, 2, 3], dtype=torch.int64, device="cuda:0")
    min_p = torch.tensor([0.01, 0.05], dtype=torch.float64, device="cuda:0")

    tok_ref, val_ref, tok_v2, val_v2 = _run_pair(
        head, hidden, exp_idx, temp, seeds, pos, min_p, has_min_p=True
    )
    assert torch.equal(tok_v2, tok_ref)
    assert torch.equal(val_v2, val_ref)

    # Small K (K <= 1024, K % 256 == 0) cleanly falls back to legacy so
    # 16-lane v3_hw reduction order never diverges from 32-lane v3_rowmax.
    small_head = _make_split_head(4096, 512, seed=903)
    assert not small_head._can_use_v2(use_fp64=False)
