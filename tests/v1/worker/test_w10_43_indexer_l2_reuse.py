# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 unit tests for W10-43 preallocated FP8 indexer logits buffer reuse."""

from __future__ import annotations

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.models.mistral.mistral5.nvidia.bf16_indexer_triton import (
    triton_fp8_paged_mqa_logits,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_rows", [1, 15, 16, 33, 64])
@pytest.mark.parametrize("slen", [128, 4096, 8256])
def test_w10_43_fp8_paged_mqa_logits_out_buffer_bit_exact(
    n_rows: int, slen: int
) -> None:
    torch.manual_seed(42 + n_rows * 17 + slen)
    dev = torch.device("cuda:0")
    block_size, head_dim, num_heads = 64, 128, 4
    n_blks = (slen + block_size - 1) // block_size
    kv_3d = torch.randint(
        0, 127, (n_blks, block_size, head_dim + 4), dtype=torch.uint8, device=dev
    )
    kv_3d.view(torch.float32)[:, :, head_dim // 4 :].fill_(0.01)
    bt = torch.arange(n_blks, dtype=torch.int32, device=dev).unsqueeze(0)
    q = torch.randn((1, n_rows, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
    w = torch.rand((1, n_rows, num_heads), dtype=torch.float32, device=dev) + 0.1
    rl = torch.randint(1, slen + 1, (1, n_rows), dtype=torch.int32, device=dev)

    ref = triton_fp8_paged_mqa_logits(
        q, kv_3d, w, bt, rl, slen, skip_tail_store=False
    )

    # Preallocated reusable buffer filled with garbage NaNs/infs first.
    buf = torch.full((n_rows + 8, slen), float("nan"), dtype=torch.float32, device=dev)
    got = triton_fp8_paged_mqa_logits(
        q, kv_3d, w, bt, rl, slen, skip_tail_store=False, out=buf[:n_rows]
    )
    assert got.data_ptr() == buf.data_ptr()
    assert torch.equal(got, ref)
    # Untouched tail rows in the preallocated buffer stay untouched.
    assert torch.isnan(buf[n_rows:]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w10_43_multi_iteration_reuse_and_storage_release() -> None:
    torch.manual_seed(77)
    dev = torch.device("cuda:0")
    block_size, head_dim, num_heads = 64, 128, 4
    slen, k_eff = 4096, 2048
    n_blks = slen // block_size
    kv_3d = torch.randint(
        0, 127, (n_blks, block_size, head_dim + 4), dtype=torch.uint8, device=dev
    )
    kv_3d.view(torch.float32)[:, :, head_dim // 4 :].fill_(0.01)
    bt = torch.arange(n_blks, dtype=torch.int32, device=dev).unsqueeze(0)
    q = torch.randn((1, 48, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
    w = torch.rand((1, 48, num_heads), dtype=torch.float32, device=dev) + 0.1
    rl1 = torch.full((1, 32), slen, dtype=torch.int32, device=dev)
    rl2 = torch.randint(256, 2048, (1, 16), dtype=torch.int32, device=dev)

    # Verify fresh vs reused buffer matches across shrinking nr & rl with
    # skip_tail_store=True + top_k_per_row_prefill and skip_tail_store=False.
    ref1 = triton_fp8_paged_mqa_logits(
        q[:, :32], kv_3d, w[:, :32], bt, rl1, slen, skip_tail_store=False
    )
    ref2 = triton_fp8_paged_mqa_logits(
        q[:, 32:], kv_3d, w[:, 32:], bt, rl2, slen, skip_tail_store=False
    )
    rs1 = torch.zeros(32, dtype=torch.int32, device=dev)
    rs2 = torch.zeros(16, dtype=torch.int32, device=dev)
    out_ref2 = torch.empty((16, k_eff), dtype=torch.int32, device=dev)
    ops.top_k_per_row_prefill(ref2, rs2, rl2.squeeze(0), out_ref2, 16, slen, 1, k_eff)

    torch.accelerator.synchronize()
    alloc_before = torch.accelerator.memory_allocated(dev)
    logits_buf = torch.empty((32, slen), dtype=torch.float32, device=dev)
    assert torch.accelerator.memory_allocated(dev) > alloc_before

    # Iter 1: larger nr=32, full slen
    logits_sub = triton_fp8_paged_mqa_logits(
        q[:, :32],
        kv_3d,
        w[:, :32],
        bt,
        rl1,
        slen,
        skip_tail_store=True,
        out=logits_buf[:32],
    )
    out1 = torch.empty((32, k_eff), dtype=torch.int32, device=dev)
    ops.top_k_per_row_prefill(
        logits_sub, rs1, rl1.squeeze(0), out1, 32, slen, 1, k_eff
    )
    assert torch.equal(logits_sub, ref1)
    del logits_sub

    # Iter 2: smaller nr=16, shorter rl2 (tests stale tail safety)
    logits_sub = triton_fp8_paged_mqa_logits(
        q[:, 32:],
        kv_3d,
        w[:, 32:],
        bt,
        rl2,
        slen,
        skip_tail_store=True,
        out=logits_buf[:16],
    )
    out2 = torch.empty((16, k_eff), dtype=torch.int32, device=dev)
    ops.top_k_per_row_prefill(
        logits_sub, rs2, rl2.squeeze(0), out2, 16, slen, 1, k_eff
    )
    assert torch.equal(
        torch.sort(out2, dim=-1).values, torch.sort(out_ref2, dim=-1).values
    )
    del logits_sub

    # Iter 3: skip_tail_store=False overwrites stale tails with -inf
    logits_sub = triton_fp8_paged_mqa_logits(
        q[:, 32:],
        kv_3d,
        w[:, 32:],
        bt,
        rl2,
        slen,
        skip_tail_store=False,
        out=logits_buf[:16],
    )
    assert torch.equal(logits_sub, ref2)
    del logits_sub
    del logits_buf
    del out1, out2

    # Confirm buffer storage is actually released (no lingering view refs).
    assert torch.accelerator.memory_allocated(dev) <= alloc_before

    # Edge cases: empty inputs & invalid out shape/dtype assertions.
    empty_q = torch.empty((1, 0, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
    empty_w = torch.empty((1, 0, num_heads), dtype=torch.float32, device=dev)
    empty_rl = torch.empty((1, 0), dtype=torch.int32, device=dev)
    empty_out = torch.empty((0, slen), dtype=torch.float32, device=dev)
    res_empty = triton_fp8_paged_mqa_logits(
        empty_q, kv_3d, empty_w, bt, empty_rl, slen, out=empty_out
    )
    assert res_empty.shape == (0, slen)

    bad_out = torch.empty((16, slen), dtype=torch.bfloat16, device=dev)
    with pytest.raises(AssertionError):
        triton_fp8_paged_mqa_logits(
            q[:, :16], kv_3d, w[:, :16], bt, rl2, slen, out=bad_out
        )
