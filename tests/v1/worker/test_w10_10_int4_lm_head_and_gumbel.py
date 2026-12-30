# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 correctness tests for W10-10:
1. sm86_int4_lm_head 128-bit ldcs_u4 GEMV & fused row_max (M=1..9, odd N).
2. gumbel_sample T=0 & min_p block early-exit bit-exactness (incl. vocab_id_map,
   mixed batch T=0/T>0, NaN logits, USE_FP64, CUDA-graph capture/replay)."""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
    decode_ordered_i32_to_f32,
    dequantize_int4_g128,
    int4_g128_linear,
    quantize_bf16_to_int4_g128,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_noised_argmax,
    gumbel_sample,
)


def _need_cuda0():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@triton.jit
def _ref_gumbel_kernel(
    out_val_ptr,
    out_idx_ptr,
    logits_ptr,
    logits_stride,
    vocab_id_map_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    min_p_ptr,
    row_max_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_MIN_P: tl.constexpr,
    HAS_VOCAB_ID_MAP: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(
        logits_ptr + token_idx * logits_stride + block,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    keys = (
        tl.load(vocab_id_map_ptr + block, mask=mask, other=0)
        if HAS_VOCAB_ID_MAP
        else block
    )
    temp = tl.load(temp_ptr + token_idx).to(tl.float32)
    seed = tl.load(seeds_ptr + token_idx)
    pos = tl.load(pos_ptr + token_idx)
    if HAS_MIN_P:
        mp = tl.load(min_p_ptr + token_idx).to(tl.float32)
        if temp != 0.0 and mp > 0.0:
            r_max = tl.load(row_max_ptr + token_idx).to(tl.float32)
            thresh = r_max + temp * tl.log(tl.minimum(mp, 1.0))
            logits = tl.where(logits < thresh, float("-inf"), logits)
    val, idx = gumbel_noised_argmax(
        logits,
        keys,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=True,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=True,
    )
    local_pos = block_idx * BLOCK_SIZE + idx
    tid = (
        tl.load(vocab_id_map_ptr + local_pos, mask=local_pos < vocab_size, other=0).to(
            tl.int64
        )
        if HAS_VOCAB_ID_MAP
        else local_pos
    )
    nb = tl.num_programs(1)
    tl.store(out_val_ptr + token_idx * nb + block_idx, val)
    tl.store(out_idx_ptr + token_idx * nb + block_idx, tid)


def _ref_gumbel_sample(
    logits: torch.Tensor,
    temp: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    *,
    min_p: torch.Tensor | None,
    row_max: torch.Tensor | None,
    vocab_id_map: torch.Tensor | None,
    use_fp64: bool = False,
) -> torch.Tensor:
    M, V = logits.shape
    block_size = 2048
    nb = (V + block_size - 1) // block_size
    vals = torch.empty(
        (M, nb),
        dtype=torch.float64 if use_fp64 else torch.float32,
        device=logits.device,
    )
    idxs = torch.empty((M, nb), dtype=torch.int64, device=logits.device)
    _ref_gumbel_kernel[(M, nb)](
        vals,
        idxs,
        logits,
        logits.stride(0),
        vocab_id_map if vocab_id_map is not None else idxs,
        seeds,
        pos,
        temp,
        min_p if min_p is not None else temp,
        row_max if row_max is not None else temp,
        V,
        BLOCK_SIZE=block_size,
        HAS_MIN_P=min_p is not None,
        HAS_VOCAB_ID_MAP=vocab_id_map is not None,
        USE_FP64=use_fp64,
    )
    best_blk = vals.argmax(dim=-1)
    return idxs.gather(1, best_blk.unsqueeze(1)).squeeze(1)


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("N", [128, 1025, 4096])
def test_int4_g128_ldcs_u4_accuracy_and_rowmax(M: int, N: int):
    _need_cuda0()
    torch.manual_seed(42 + M * 31 + N)
    dev = torch.device("cuda:0")
    K = 3072
    w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.05
    iw = quantize_bf16_to_int4_g128(w_bf16)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)

    w_deq = dequantize_int4_g128(iw)
    ref = (x.to(torch.float32) @ w_deq.T).to(torch.bfloat16)

    out = int4_g128_linear(x, iw)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (M, N)
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=1e-2)

    out2, rmax_ord = int4_g128_linear(x, iw, return_row_max_ordered=True)
    assert torch.equal(out2, out)
    rmax_f32 = decode_ordered_i32_to_f32(rmax_ord)
    assert torch.equal(rmax_f32, out2.float().max(dim=-1).values)


@pytest.mark.parametrize("has_map", [False, True])
@pytest.mark.parametrize("use_fp64", [False, True])
def test_gumbel_sample_early_exit_bit_exact(has_map: bool, use_fp64: bool):
    _need_cuda0()
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    M, V = 4, 32768
    # Realistic peaked logits: 99%+ of blocks below min_p threshold.
    logits = torch.randn(M, V, dtype=torch.bfloat16, device=dev) * 2.0
    logits[0, 513] = 24.0
    logits[1, 17000] = 22.0
    logits[2, 30001] = 23.0
    logits[3, 999] = 25.0
    # Mixed batch: T=0 greedy, T=0.7 min_p=0.05, T=1.0 min_p=0.01, T=1.0 min_p=0.0
    temp = torch.tensor([0.0, 0.7, 1.0, 1.0], dtype=torch.float32, device=dev)
    min_p = torch.tensor([0.05, 0.05, 0.01, 0.0], dtype=torch.float32, device=dev)
    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=dev)
    pos = torch.tensor([100, 200, 300, 400], dtype=torch.int64, device=dev)
    idx_map = torch.arange(M, dtype=torch.int32, device=dev)
    row_max = logits.float().max(dim=-1).values
    vmap = torch.arange(0, V * 2, 2, dtype=torch.int32, device=dev) if has_map else None

    got = gumbel_sample(
        logits,
        idx_map,
        temp,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        use_fp64=use_fp64,
        min_p=min_p,
        row_max=row_max,
        vocab_id_map=vmap,
    )
    ref = _ref_gumbel_sample(
        logits,
        temp,
        seeds,
        pos,
        min_p=min_p,
        row_max=row_max,
        vocab_id_map=vmap,
        use_fp64=use_fp64,
    )
    assert torch.equal(got, ref)


def test_gumbel_sample_cuda_graph_and_nan_safety():
    _need_cuda0()
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    M, V = 2, 16384
    logits = torch.randn(M, V, dtype=torch.bfloat16, device=dev)
    logits[0, 4000] = 20.0
    logits[1, 12000] = 20.0
    temp = torch.tensor([0.0, 0.8], dtype=torch.float32, device=dev)
    min_p = torch.tensor([0.05, 0.05], dtype=torch.float32, device=dev)
    seeds = torch.tensor([5, 6], dtype=torch.int64, device=dev)
    pos = torch.tensor([10, 20], dtype=torch.int64, device=dev)
    idx_map = torch.arange(M, dtype=torch.int32, device=dev)
    row_max = logits.float().max(dim=-1).values
    vmap = torch.arange(V, dtype=torch.int32, device=dev) + 100

    # Warmup + capture in CUDA graph
    out_eager = gumbel_sample(
        logits,
        idx_map,
        temp,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        min_p=min_p,
        row_max=row_max,
        vocab_id_map=vmap,
    )
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = gumbel_sample(
            logits,
            idx_map,
            temp,
            seeds,
            pos,
            apply_temperature=True,
            is_drafting=True,
            min_p=min_p,
            row_max=row_max,
            vocab_id_map=vmap,
        )
    out_graph.zero_()
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out_graph, out_eager)

    # Flip temperatures inside static buffers without recapturing!
    temp.copy_(torch.tensor([0.8, 0.0], dtype=torch.float32, device=dev))
    out_graph.zero_()
    g.replay()
    torch.accelerator.synchronize()
    ref2 = _ref_gumbel_sample(
        logits, temp, seeds, pos, min_p=min_p, row_max=row_max, vocab_id_map=vmap
    )
    assert torch.equal(out_graph, ref2)

    # NaN-safe check: a NaN logit inside an otherwise-masked block must match
    # reference behavior (not silently early-exit).
    logits_nan = logits.clone()
    logits_nan[0, 10000] = float("nan")
    got_nan = gumbel_sample(
        logits_nan,
        idx_map,
        temp,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        min_p=min_p,
        row_max=row_max,
        vocab_id_map=vmap,
    )
    ref_nan = _ref_gumbel_sample(
        logits_nan, temp, seeds, pos, min_p=min_p, row_max=row_max, vocab_id_map=vmap
    )
    assert torch.equal(got_nan, ref_nan)
