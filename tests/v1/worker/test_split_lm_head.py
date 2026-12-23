# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact parity tests for the split-vocab DF12 lm_head."""

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
    compress_bf16_to_df12,
    df12_linear,
)
from vllm.models.mistral.mistral_large5.nvidia.split_lm_head import (
    SplitDF12LMHead,
    _combine_split_best_kernel,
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
