# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 tests for W10-7 packed multi-token FP8 paged MQA indexer logits."""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.bf16_indexer_triton import (
    triton_fp8_paged_mqa_logits,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for FP8 indexer tests"
)


def _make_fp8_kv(
    num_blocks: int, block_size: int, head_dim: int = 128, seed: int = 0
) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    kv_flat = torch.empty(
        (num_blocks, block_size * (head_dim + 4)), device="cuda", dtype=torch.uint8
    )
    # Valid non-NaN E4M3FN codes (avoid 0x7F and 0xFF)
    k_u8 = torch.randint(
        0,
        126,
        (num_blocks, block_size * head_dim),
        device="cuda",
        dtype=torch.uint8,
        generator=g,
    )
    signs = (
        torch.randint(
            0,
            2,
            (num_blocks, block_size * head_dim),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        << 7
    )
    kv_flat[:, : block_size * head_dim] = k_u8 | signs
    exps = torch.randint(-4, 2, (num_blocks, block_size), device="cuda", generator=g)
    scales_f32 = (2.0 ** exps.float()).contiguous()
    kv_flat[:, block_size * head_dim :] = scales_f32.view(torch.uint8).reshape(
        num_blocks, block_size * 4
    )
    return kv_flat.view(num_blocks, block_size, head_dim + 4)


@pytest.mark.parametrize("block_size", [64, 1600])
@pytest.mark.parametrize(
    "batch_size,next_n", [(1, 4), (1, 8), (2, 4), (1, 17), (1, 32), (3, 5)]
)
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("skip_tail_store", [False, True])
def test_packed_fp8_indexer_matches_legacy(
    monkeypatch: pytest.MonkeyPatch,
    block_size: int,
    batch_size: int,
    next_n: int,
    num_heads: int,
    skip_tail_store: bool,
):
    head_dim = 128
    # Cross at least 2 blocks even for block_size=1600
    max_active = block_size + 517 if block_size == 1600 else 2573
    blocks_per_seq = (max_active + block_size - 1) // block_size
    num_blocks = batch_size * blocks_per_seq + 2

    torch.manual_seed(10 + block_size + batch_size * 3 + next_n * 7 + num_heads)
    kv_3d = _make_fp8_kv(num_blocks, block_size, head_dim, seed=42 + next_n)
    # Non-identity shuffled block table to test paging indirection
    perm = torch.randperm(num_blocks, device="cuda", dtype=torch.int32)
    bt = (
        perm[: batch_size * blocks_per_seq]
        .reshape(batch_size, blocks_per_seq)
        .contiguous()
    )

    q = torch.randn(
        batch_size, next_n, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    w = torch.randn(batch_size, next_n, num_heads, device="cuda", dtype=torch.float32)

    # Distinct per-row causal lengths including short tails and exact boundary
    sl = torch.empty((batch_size, next_n), device="cuda", dtype=torch.int32)
    for b in range(batch_size):
        base_len = max(1, max_active - b * 311 - next_n + 1)
        sl[b] = torch.arange(
            base_len, base_len + next_n, device="cuda", dtype=torch.int32
        ).clamp(max=max_active)

    monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "0")
    ref = triton_fp8_paged_mqa_logits(
        q, kv_3d, w, bt, sl, max_active, skip_tail_store=skip_tail_store
    )
    monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "1")
    out = triton_fp8_paged_mqa_logits(
        q, kv_3d, w, bt, sl, max_active, skip_tail_store=skip_tail_store
    )

    assert out.shape == ref.shape == (batch_size * next_n, max_active)
    pos = torch.arange(max_active, device="cuda").unsqueeze(0)
    sl_flat = sl.reshape(-1, 1)
    valid = pos < sl_flat

    # Valid causal positions match to FP32 Tensor Core rounding (~1e-6 rel)
    torch.testing.assert_close(out[valid], ref[valid], rtol=1e-4, atol=2e-3)
    if not skip_tail_store:
        assert torch.all(out[~valid] == float("-inf"))
        assert torch.all(ref[~valid] == float("-inf"))


def test_packed_fp8_indexer_1d_seqlens_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
):
    """1D broadcast seq_lens and CUDA graph capture/replay with pre-zeroed buffers."""
    head_dim, num_heads, block_size = 128, 4, 1600
    max_active = 2200
    kv_3d = _make_fp8_kv(4, block_size, head_dim, seed=99)
    bt = torch.tensor([[2, 0], [3, 1]], device="cuda", dtype=torch.int32)
    sl_1d = torch.tensor([2100, 1750], device="cuda", dtype=torch.int32)

    for next_n in (4, 8):
        q = torch.randn(
            2, next_n, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
        )
        w = torch.randn(2, next_n, num_heads, device="cuda", dtype=torch.float32)

        monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "0")
        ref = triton_fp8_paged_mqa_logits(q, kv_3d, w, bt, sl_1d, max_active)
        monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "1")
        eager = triton_fp8_paged_mqa_logits(q, kv_3d, w, bt, sl_1d, max_active)
        torch.accelerator.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = triton_fp8_paged_mqa_logits(q, kv_3d, w, bt, sl_1d, max_active)
        cg_out.zero_()
        g.replay()
        torch.accelerator.synchronize()

        assert torch.equal(cg_out, eager)
        fin = torch.isfinite(ref)
        torch.testing.assert_close(cg_out[fin], ref[fin], rtol=1e-4, atol=2e-3)
        assert torch.all(cg_out[~fin] == float("-inf"))


@pytest.mark.parametrize("num_heads", [1, 4])
def test_packed_fp8_indexer_zero_and_mixed_seqlens(
    monkeypatch: pytest.MonkeyPatch, num_heads: int
):
    """Edge cases: all-zero seq_lens, mixed zero/non-zero rows, (B, 1) seq_lens,
    and num_heads=1 (min_bq=16)."""
    head_dim, block_size, max_active = 128, 64, 192
    kv_3d = _make_fp8_kv(4, block_size, head_dim, seed=7)
    bt = torch.tensor([[0, 1, 2], [3, 2, 1]], device="cuda", dtype=torch.int32)
    q = torch.randn(2, 4, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2, 4, num_heads, device="cuda", dtype=torch.float32)

    for sl in (
        torch.zeros((2, 4), device="cuda", dtype=torch.int32),
        torch.tensor(
            [[0, 0, 75, 192], [128, 0, 1, 64]], device="cuda", dtype=torch.int32
        ),
        torch.tensor([[130], [0]], device="cuda", dtype=torch.int32),
    ):
        monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "0")
        ref = triton_fp8_paged_mqa_logits(q, kv_3d, w, bt, sl, max_active)
        monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "1")
        out = triton_fp8_paged_mqa_logits(q, kv_3d, w, bt, sl, max_active)
        fin = torch.isfinite(ref)
        if fin.any():
            torch.testing.assert_close(out[fin], ref[fin], rtol=1e-4, atol=2e-3)
        assert torch.all(out[~fin] == float("-inf"))
