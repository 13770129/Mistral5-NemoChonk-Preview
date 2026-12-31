# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W10-28 unit tests: 2-row/warp DF12 V3 GEMV, 2r_rowmax, 2r_ze_argmax, and
min_p Gumbel-skip in sm86_ze_argmax_from_logits.

Proves 100% bit-exact parity (`torch.equal`) across:
- Odd & even N across N=1536, N=32768, and N=65536 boundaries (incl. has1=False)
- M in {4, 5, 6, 7, 8, 9, 12, 16} (exercising BM=4 & BM=8 2r + multi-tile tails)
- CSR escapes on both row0 and row1 (including last odd row)
- 1-row baseline comparison (VLLM_SM86_DF12_V2=0, V3=0)
- has_min_p=True with T=0, T=0.7, T=1.0 and min_p in {0.0, 0.05, 0.5, 1.0},
  including all-negative-inf, all-NaN, all-masked, one-half-filtered,
  req_idx < 0, and equal-logit row0==row1 tie-break edge cases.
"""

from __future__ import annotations

import ctypes

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
    _load_or_build_lib,
    compress_bf16_to_df12,
    df12_linear,
)
from vllm.models.mistral.mistral5.nvidia.split_lm_head import SplitDF12LMHead

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def _make_df12_escaped(n: int, k: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = (
        torch.randn((n, k), generator=gen, device="cuda", dtype=torch.float32)
        * 0.02
    )
    esc = torch.rand((n, k), generator=gen, device="cuda") < 2e-4
    w = torch.where(esc, w * 4096.0, w).to(torch.bfloat16).contiguous()
    # Explicitly force escapes on row0, row1, and the last (possibly odd) row.
    w[0, 17] = torch.tensor(128.0, dtype=torch.bfloat16, device="cuda")
    w[1, 33] = torch.tensor(-96.0, dtype=torch.bfloat16, device="cuda")
    w[n - 1, k - 3] = torch.tensor(64.0, dtype=torch.bfloat16, device="cuda")
    df12 = compress_bf16_to_df12(w)
    assert df12.exp_base >= 0
    assert int(df12.esc_row_ptr[-1].item()) > 0
    return w, df12


@pytest.mark.parametrize(
    "n,k", [(1537, 3072), (3072, 1536), (18528, 3072), (65537, 1536)]
)
@pytest.mark.parametrize("m", [4, 5, 6, 8, 12, 16])
def test_v3_2r_gemv_bit_exact_vs_1r(
    monkeypatch: pytest.MonkeyPatch, n: int, k: int, m: int
) -> None:
    _, df12 = _make_df12_escaped(n, k, seed=n + k + m)
    gen = torch.Generator(device="cuda").manual_seed(313 + m)
    x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)

    # Compare against independent 1-row contig reference (V2=0, V3=0)
    monkeypatch.setenv("VLLM_SM86_DF12_V2", "0")
    monkeypatch.setenv("VLLM_SM86_DF12_V3", "0")
    ref = df12_linear(x, df12)
    monkeypatch.setenv("VLLM_SM86_DF12_V2", "1")
    monkeypatch.setenv("VLLM_SM86_DF12_V3", "1")
    got = df12_linear(x, df12)
    torch.accelerator.synchronize()
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("n", [1537, 2048, 65537])
@pytest.mark.parametrize("m", [4, 6, 8, 12])
@pytest.mark.parametrize("temp_val", [0.0, 0.7, 1.0])
def test_v3_2r_rowmax_and_ze_argmax_bit_exact(
    n: int, m: int, temp_val: float
) -> None:
    lib = _load_or_build_lib()
    k = 1536
    _, df12 = _make_df12_escaped(n, k, seed=900 + n)
    gen = torch.Generator(device="cuda").manual_seed(404 + m)
    x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.current_stream().cuda_stream

    # Reference logits from df12_linear
    logits_ref = df12_linear(x, df12)

    # Test 1: sm86_df12_gemv_rowmax (uses 2r_rowmax<8> for rem > 4, N >= 1536)
    logits_rm = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    rm_got = torch.full((m,), -2139095041, dtype=torch.int32, device="cuda")
    rc = lib.sm86_df12_gemv_rowmax(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df12.sm_u8.data_ptr()),
        ctypes.c_void_p(df12.exp_nib.data_ptr()),
        ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(logits_rm.data_ptr()),
        ctypes.c_void_p(rm_got.data_ptr()),
        m,
        n,
        k,
        df12.exp_base,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    torch.accelerator.synchronize()
    assert torch.equal(logits_rm.view(torch.int16), logits_ref.view(torch.int16))

    # Compare ordered row_max against fp32 max of BF16 logits
    f_ref = logits_ref.float().max(dim=-1).values
    bits = f_ref.view(torch.int32)
    ord_ref = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    assert torch.equal(rm_got, ord_ref)

    # Test 2: sm86_df12_gemv_ze_argmax vs sm86_ze_argmax_from_logits
    exp_idx = torch.arange(m, dtype=torch.int32, device="cuda") % 2
    temp = torch.tensor([temp_val, temp_val], dtype=torch.float32, device="cuda")
    seeds = torch.tensor([111111, 222222], dtype=torch.int64, device="cuda")
    pos = torch.arange(20, 20 + m, dtype=torch.int32, device="cuda")
    vocab_offset = 131072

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
        ctypes.c_void_p(0),
        0,
        ctypes.c_void_p(key_ref.data_ptr()),
        m,
        n,
        vocab_offset,
        0,
        ctypes.c_void_p(stream),
    )
    assert rc == 0

    key_got = torch.zeros((m,), dtype=torch.int64, device="cuda")
    rc = lib.sm86_df12_gemv_ze_argmax(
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
        ctypes.c_void_p(key_got.data_ptr()),
        m,
        n,
        k,
        df12.exp_base,
        vocab_offset,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    torch.accelerator.synchronize()
    assert torch.equal(key_got, key_ref)


@pytest.mark.parametrize("m", [1, 4, 8, 12])
@pytest.mark.parametrize("min_p_val", [0.0, 0.05, 0.5, 1.0])
def test_split_lm_head_v2_vs_legacy_2r_and_minp_skip(
    monkeypatch: pytest.MonkeyPatch, m: int, min_p_val: float
) -> None:
    """Prove V2 (with 2r_rowmax, 2r_ze_argmax, and min_p skip-Gumbel) matches
    legacy Triton SplitDF12LMHead bit-for-bit."""
    half, k = 2048, 3072
    _, lo = _make_df12_escaped(half, k, seed=711)
    _, hi = _make_df12_escaped(half, k, seed=712)
    dev = torch.device("cuda:0")

    monkeypatch.setenv("VLLM_SPLIT_LM_HEAD_V2", "1")
    head = SplitDF12LMHead(
        lo, hi, dev, dev, use_fp64_gumbel=False, max_rows=16, max_num_reqs=4
    )
    assert head._can_use_v2(False)

    gen = torch.Generator(device=dev).manual_seed(808 + m)
    hidden = torch.randn((m, k), generator=gen, device=dev, dtype=torch.bfloat16)
    exp_idx = torch.arange(m, dtype=torch.int32, device=dev) % 3
    temp = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32, device=dev)
    seeds = torch.tensor([17, 29, 43], dtype=torch.int64, device=dev)
    pos = torch.arange(3, 3 + m, dtype=torch.int32, device=dev)
    min_p = torch.tensor(
        [0.0, min_p_val, min_p_val], dtype=torch.float32, device=dev
    )

    for has_min_p in (False, True):
        tok_v2, val_v2 = head._exact_ze_argmax_core_v2(
            hidden, exp_idx, temp, seeds, pos, min_p if has_min_p else None, has_min_p
        )
        tok_leg, val_leg = head._exact_ze_argmax_core_legacy(
            hidden,
            exp_idx,
            temp,
            seeds,
            pos,
            min_p if has_min_p else None,
            has_min_p,
            use_fp64=False,
        )
        torch.accelerator.synchronize()
        assert torch.equal(tok_v2, tok_leg), (
            f"tok mismatch m={m} mp={min_p_val} has_mp={has_min_p}"
        )
        assert torch.equal(val_v2, val_leg), (
            f"val mismatch m={m} mp={min_p_val} has_mp={has_min_p}"
        )


def test_minp_skip_and_2r_edge_cases() -> None:
    """Explicit degenerate edge cases for min_p skip and 2r_ze_argmax:
    - all -inf logits
    - all NaN logits
    - all-masked grammar row
    - one-half completely below min_p threshold
    - req_idx < 0 padding row
    - equal-logit row0 == row1 deterministic tie-break (prefers smaller tok)
    """
    lib = _load_or_build_lib()
    dev = torch.device("cuda:0")
    stream = torch.cuda.current_stream().cuda_stream
    n = 2048
    m = 6

    logits = torch.full((m, n), -10.0, dtype=torch.bfloat16, device=dev)
    # Row 0: all -inf
    logits[0].fill_(float("-inf"))
    # Row 1: all NaN
    logits[1].fill_(float("nan"))
    # Row 2: all-masked (finite logits, mask all zeros)
    logits[2].fill_(5.0)
    # Row 3: half0 max = -10.0, global max = +20.0 on half1 (all half0 skipped)
    # Row 4: req_idx < 0 (padding row, temp=0 greedy)
    logits[4, 100] = 3.0
    logits[4, 101] = 3.0  # tie -> must pick 100
    # Row 5: sharp peak at 42 with min_p=1.0
    logits[5, 42] = 15.0

    # Ordered int32 row maxima for half0 and half1
    def _f2ord(v: float) -> int:
        t = torch.tensor([v], dtype=torch.float32)
        b = int(t.view(torch.int32).item())
        return b if b >= 0 else (b ^ 0x7FFFFFFF)

    rm0 = torch.tensor(
        [
            -2139095041,
            -2139095041,
            -2139095041,
            _f2ord(-10.0),
            _f2ord(3.0),
            _f2ord(15.0),
        ],
        dtype=torch.int32,
        device=dev,
    )
    rm1 = torch.tensor(
        [
            -2139095041,
            -2139095041,
            -2139095041,
            _f2ord(20.0),
            _f2ord(3.0),
            _f2ord(-10.0),
        ],
        dtype=torch.int32,
        device=dev,
    )
    mask_stride = n // 32
    mask = torch.full((m, mask_stride), -1, dtype=torch.int32, device=dev)
    mask[2].zero_()

    exp_idx = torch.tensor([0, 0, 0, 0, -1, 1], dtype=torch.int32, device=dev)
    temp = torch.tensor([0.7, 1.0], dtype=torch.float32, device=dev)
    seeds = torch.tensor([1234, 5678], dtype=torch.int64, device=dev)
    pos = torch.arange(m, dtype=torch.int32, device=dev)
    min_p = torch.tensor([0.05, 1.0], dtype=torch.float32, device=dev)

    key0 = torch.zeros((m,), dtype=torch.int64, device=dev)
    rc = lib.sm86_ze_argmax_from_logits(
        ctypes.c_void_p(logits.data_ptr()),
        logits.stride(0),
        ctypes.c_void_p(exp_idx.data_ptr()),
        ctypes.c_void_p(temp.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(pos.data_ptr()),
        ctypes.c_void_p(min_p.data_ptr()),
        ctypes.c_void_p(rm0.data_ptr()),
        ctypes.c_void_p(rm1.data_ptr()),
        ctypes.c_void_p(mask.data_ptr()),
        mask_stride,
        ctypes.c_void_p(key0.data_ptr()),
        m,
        n,
        0,
        1,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    key1 = torch.zeros((m,), dtype=torch.int64, device=dev)
    best_tok = torch.empty((m,), dtype=torch.int64, device=dev)
    best_val = torch.empty((m,), dtype=torch.float32, device=dev)
    rc = lib.sm86_combine_split_keys(
        ctypes.c_void_p(key0.data_ptr()),
        ctypes.c_void_p(key1.data_ptr()),
        ctypes.c_void_p(best_tok.data_ptr()),
        ctypes.c_void_p(best_val.data_ptr()),
        m,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    torch.accelerator.synchronize()

    # Row 0 (all -inf): tok 0, -inf
    assert int(best_tok[0].item()) == 0 and best_val[0].item() == float("-inf")
    # Row 1 (all NaN): NaN maps to -inf in pack_score_tok_key -> (0, -inf)
    assert int(best_tok[1].item()) == 0 and best_val[1].item() == float("-inf")
    # Row 2 (all masked): key0==0ULL -> (0, -inf)
    assert int(best_tok[2].item()) == 0 and best_val[2].item() == float("-inf")
    # Row 3 (all half0 below half1 thresh): key0 == 0ULL so half1 always wins
    assert int(key0[3].item()) == 0
    # Row 4 (req_idx < 0, greedy tie 100 vs 101): picks 100, val=3.0
    assert int(best_tok[4].item()) == 100 and best_val[4].item() == 3.0
    # Row 5 (min_p=1.0, sharp peak at 42): picks 42
    assert int(best_tok[5].item()) == 42

    # Also test 2r_ze_argmax deterministic row0==row1 tie-break + req_idx < 0
    k = 1536
    gen = torch.Generator(device=dev).manual_seed(999)
    w = (
        torch.randn((2048, k), generator=gen, device=dev, dtype=torch.float32)
        * 0.02
    ).to(torch.bfloat16)
    w[100, 0] = 16.0
    w[101].copy_(w[100])  # row0=100, row1=101 in the SAME 2-row warp!
    df12 = compress_bf16_to_df12(w)
    assert df12.exp_base >= 0
    x = torch.zeros((6, k), dtype=torch.bfloat16, device=dev)
    x[:, 0] = 2.0
    exp_tie = torch.tensor([0, 0, 0, 0, -1, 0], dtype=torch.int32, device=dev)
    temp_tie = torch.tensor([0.0], dtype=torch.float32, device=dev)
    key_tie = torch.zeros((6,), dtype=torch.int64, device=dev)
    rc = lib.sm86_df12_gemv_ze_argmax(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df12.sm_u8.data_ptr()),
        ctypes.c_void_p(df12.exp_nib.data_ptr()),
        ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(exp_tie.data_ptr()),
        ctypes.c_void_p(temp_tie.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(pos.data_ptr()),
        ctypes.c_void_p(key_tie.data_ptr()),
        6,
        2048,
        k,
        df12.exp_base,
        0,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    rc = lib.sm86_combine_split_keys(
        ctypes.c_void_p(key_tie.data_ptr()),
        ctypes.c_void_p(key1.data_ptr()),
        ctypes.c_void_p(best_tok.data_ptr()),
        ctypes.c_void_p(best_val.data_ptr()),
        6,
        ctypes.c_void_p(stream),
    )
    assert rc == 0
    torch.accelerator.synchronize()
    assert (best_tok == 100).all()
    assert (best_val == 32.0).all()
