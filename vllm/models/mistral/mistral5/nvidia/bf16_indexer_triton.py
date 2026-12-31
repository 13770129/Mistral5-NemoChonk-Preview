# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton BF16 DSA indexer scoring kernels for SM80.

Drop-in compute for the BF16 PyTorch fallback in `sparse_attn_indexer`: each
kernel fuses per-head `relu(dot(q, k))` scoring, head weighting, and
valid-length masking into a single launch that reads lengths and block
tables from device memory only (no `.item()` syncs, CUDA-graph safe).

- `triton_bf16_paged_mqa_logits`: decode rows score the paged BF16 KV cache
  through `block_table` with no gathered `k_all` copy.
- `triton_bf16_prefill_mqa_logits`: dense rows score a contiguous K block
  causally without the `(M, H, L)` intermediate.
- `triton_bf16_indexer_decode_topk`: paged scoring + vLLM's decode top-k,
  writing int32 indices with the standard -1 fill convention.
"""

import os

import torch

from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.triton_utils import tl, triton

_BLOCK_L = 128


@triton.jit
def _bf16_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    max_l,
    next_n,
    num_heads,
    stride_q_row,
    stride_k_block,
    stride_k_token,
    stride_w_row,
    stride_bt_row,
    stride_sl_row,
    stride_sl_tok,
    stride_out_row,
    block_size,
    HEAD_DIM: tl.constexpr,
    HEAD_PAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
    PAGED: tl.constexpr,
    SKIP_TAIL_STORE: tl.constexpr,
):
    """One (row, L-tile) program computes

        logits[r, l] = sum_h w[r, h] * relu(dot(q[r, h], k[r, l]))

    for `l < seq_len(r)` and -inf elsewhere. The q row is loaded once as a
    (HEAD_PAD, HEAD_DIM) tile, zero padded past `num_heads` so the head axis
    can ride the tensor-core dot's N dimension; zero weights keep padded
    heads out of the sum."""
    row = tl.program_id(0)
    block_start = tl.program_id(1) * BLOCK_L
    offs_l = block_start + tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_h = tl.arange(0, HEAD_PAD)
    l_mask = offs_l < max_l

    if PAGED:
        b = row // next_n
        seq_len = tl.load(
            seq_lens_ptr + b * stride_sl_row + (row % next_n) * stride_sl_tok
        )
    else:
        seq_len = tl.load(seq_lens_ptr + row * stride_sl_row)

    if block_start >= seq_len:
        if not SKIP_TAIL_STORE:
            tl.store(
                out_ptr + row.to(tl.int64) * stride_out_row + offs_l,
                tl.full((BLOCK_L,), float("-inf"), dtype=tl.float32),
                mask=l_mask,
            )
        return

    active_mask = offs_l < tl.minimum(max_l, seq_len)
    if PAGED:
        block_ids = tl.load(
            block_table_ptr + b * stride_bt_row + offs_l // block_size,
            mask=active_mask,
            other=0,
        ).to(tl.int64)
        k_ptrs = (
            k_ptr
            + block_ids[:, None] * stride_k_block
            + (offs_l % block_size)[:, None] * stride_k_token
            + offs_d[None, :]
        )
    else:
        k_ptrs = k_ptr + offs_l[:, None].to(tl.int64) * stride_k_block + offs_d[None, :]

    q = tl.load(
        q_ptr + row * stride_q_row + offs_h[None, :] * HEAD_DIM + offs_d[:, None],
        mask=offs_h[None, :] < num_heads,
        other=0.0,
    )
    k = tl.load(
        k_ptrs,
        mask=active_mask[:, None],
        other=0.0,
        eviction_policy="evict_first" if PAGED else "",
    )
    scores = tl.maximum(tl.dot(k, q), 0.0)
    w = tl.load(w_ptr + row * stride_w_row + offs_h, mask=offs_h < num_heads, other=0.0)
    logits = tl.sum(scores * w[None, :].to(tl.float32), axis=1)
    logits = tl.where(offs_l < seq_len, logits, float("-inf"))
    tl.store(out_ptr + row.to(tl.int64) * stride_out_row + offs_l, logits, mask=l_mask)


def _contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _launch_bf16_mqa_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    block_table: torch.Tensor | None,
    seq_lens: torch.Tensor,
    max_l: int,
    next_n: int,
    sl_stride_tok: int,
    skip_tail_store: bool = False,
) -> torch.Tensor:
    """Shared launch for the paged (rows = B * next_n, k through
    `block_table`, k rows grouped in blocks of `block_size`) and dense
    (rows = M, next_n = 1, k row-contiguous, block_size = 1) layouts;
    q rows are (H, D), w rows are (H,), both contiguous."""
    num_rows, num_heads, head_dim = q.shape
    logits = torch.empty((num_rows, max_l), dtype=torch.float32, device=q.device)
    if num_rows == 0 or max_l == 0:
        return logits
    q, w, seq_lens = _contiguous(q), _contiguous(w), _contiguous(seq_lens)
    w = w.reshape(num_rows, w.shape[-1])
    _bf16_mqa_logits_kernel[(num_rows, triton.cdiv(max_l, _BLOCK_L))](
        q,
        k,
        w,
        q if block_table is None else _contiguous(block_table),
        seq_lens,
        logits,
        max_l,
        next_n,
        num_heads,
        q.stride(0),
        k.stride(0),
        0 if block_table is None else k.stride(1),
        w.stride(0),
        0 if block_table is None else block_table.stride(0),
        seq_lens.stride(0),
        sl_stride_tok,
        logits.stride(0),
        1 if block_table is None else k.shape[1],
        HEAD_DIM=head_dim,
        HEAD_PAD=max(16, triton.next_power_of_2(num_heads)),
        BLOCK_L=_BLOCK_L,
        PAGED=block_table is not None,
        SKIP_TAIL_STORE=skip_tail_store,
        num_warps=4,
    )
    return logits


def triton_bf16_paged_mqa_logits(
    q_dec: torch.Tensor,
    kv_3d: torch.Tensor,
    weights_dec: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_active: int,
    skip_tail_store: bool = False,
) -> torch.Tensor:
    """Decode DSA indexer logits against the paged BF16 KV cache.

    q_dec: (B, next_n, H, D) bf16; kv_3d: (num_blocks, block_size, D) bf16;
    weights_dec: (B, next_n, H) fp32/bf16; block_table: (B, max_blocks)
    int32; seq_lens: (B, next_n) or (B, 1) int32. Returns fp32
    (B * next_n, max_active) with -inf at positions past each row's
    sequence length. No host syncs; CUDA-graph capture safe.
    """
    batch_size, next_n, num_heads, head_dim = q_dec.shape
    assert q_dec.dtype == torch.bfloat16 and kv_3d.dtype == torch.bfloat16
    assert block_table.dtype == torch.int32 and seq_lens.dtype == torch.int32
    assert kv_3d.stride(-1) == 1
    assert max_active <= block_table.shape[1] * kv_3d.shape[1]
    q_dec = _contiguous(q_dec)
    return _launch_bf16_mqa_logits(
        q_dec.view(batch_size * next_n, num_heads, head_dim),
        kv_3d,
        weights_dec,
        block_table,
        seq_lens,
        max_active,
        next_n,
        seq_lens.stride(1) if seq_lens.shape[-1] == next_n else 0,
        skip_tail_store=skip_tail_store,
    )


def triton_bf16_prefill_mqa_logits(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    w_seq: torch.Tensor,
    row_lens: torch.Tensor,
) -> torch.Tensor:
    """Causal DSA indexer logits for a dense (single-sequence) K block.

    q_seq: (M, H, D) bf16; k_seq: (L, D) bf16; w_seq: (M, H) fp32/bf16;
    row_lens: (M,) int32. Returns fp32 (M, L) with -inf at positions >= each
    row's length. No host syncs; CUDA-graph capture safe.
    """
    assert q_seq.dtype == torch.bfloat16 and k_seq.dtype == torch.bfloat16
    assert k_seq.stride(-1) == 1 and row_lens.dtype == torch.int32
    return _launch_bf16_mqa_logits(
        q_seq, k_seq, w_seq, None, row_lens, k_seq.shape[0], next_n=1, sl_stride_tok=0
    )


def triton_bf16_indexer_decode_topk(
    q_dec: torch.Tensor,
    kv_3d: torch.Tensor,
    weights_dec: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_active: int,
    topk_indices_buffer: torch.Tensor,
    num_decode_tokens: int,
    topk_tokens: int,
) -> torch.Tensor:
    """Fused decode scoring + top-k: writes
    `topk_indices_buffer[:num_decode_tokens, :k_eff]` (int32, k_eff =
    min(topk_tokens, max_active), -1 past each row's length) and returns the
    buffer. Columns past k_eff are untouched; callers clear the buffer (e.g.
    to -1) as `sparse_attn_indexer` does. No host syncs; capture safe.
    """
    logits = triton_bf16_paged_mqa_logits(
        q_dec,
        kv_3d,
        weights_dec,
        block_table,
        seq_lens,
        max_active,
        skip_tail_store=True,
    )
    next_n = q_dec.shape[1]
    k_eff = min(topk_tokens, max_active)
    out = topk_indices_buffer[:num_decode_tokens, :k_eff]
    # The top-k kernels require a packed int32 destination.
    direct = out.is_contiguous()
    topk_indices = out
    if not direct:
        topk_indices = torch.empty(
            (num_decode_tokens, k_eff), dtype=torch.int32, device=logits.device
        )
    try:
        get_indexer_topk("auto")(
            logits, seq_lens, next_n, topk_indices, k_eff, max_active
        )
    except Exception:
        if torch.cuda.is_current_stream_capturing():
            raise
        # torch.topk fallback, matching the reference decode top-k math.
        row_ends = (
            seq_lens.reshape(-1)
            if seq_lens.numel() == num_decode_tokens
            else seq_lens[:, 0].repeat_interleave(next_n)
        )
        masked = logits.masked_fill(
            torch.arange(max_active, device=logits.device).unsqueeze(0)
            >= row_ends.unsqueeze(1),
            float("-inf"),
        )
        vals, idx = masked.topk(k_eff, dim=-1)
        topk_indices.copy_(
            idx.to(torch.int32).masked_fill_(torch.isinf(vals) & (vals < 0), -1)
        )
    if not direct:
        out.copy_(topk_indices)
    return topk_indices_buffer


from vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton import (
    _e4m3fn_u8_to_fp16,
)


@triton.jit
def _fp8_paged_mqa_logits_kernel(
    q_ptr,
    k_u8_ptr,
    k_scale_f32_ptr,
    w_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    max_l,
    next_n,
    num_heads,
    stride_q_row,
    stride_k_block,
    stride_w_row,
    stride_bt_row,
    stride_sl_row,
    stride_sl_tok,
    stride_out_row,
    block_size,
    HEAD_DIM: tl.constexpr,
    HEAD_PAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
    SKIP_TAIL_STORE: tl.constexpr,
):
    """Paged FP8 E4M3FN (132 B/row Hopper block layout) DSA indexer logits.

    Each block stores `block_size * HEAD_DIM` uint8 E4M3FN K bytes followed by
    `block_size` float32 power-of-two scales. K is unpacked via Basalt 3-op
    E4M3->FP16 (`K_e4m3 * 2^-8`), dotted against FP16 Q with FP32 accumulator,
    and multiplied by `scale * 256.0` in FP32. Zero host syncs; capture safe.
    """
    row = tl.program_id(0)
    block_start = tl.program_id(1) * BLOCK_L
    offs_l = block_start + tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_h = tl.arange(0, HEAD_PAD)
    l_mask = offs_l < max_l

    b = row // next_n
    seq_len = tl.load(
        seq_lens_ptr + b * stride_sl_row + (row % next_n) * stride_sl_tok
    )

    if block_start >= seq_len:
        if not SKIP_TAIL_STORE:
            tl.store(
                out_ptr + row.to(tl.int64) * stride_out_row + offs_l,
                tl.full((BLOCK_L,), float("-inf"), dtype=tl.float32),
                mask=l_mask,
            )
        return

    active_mask = offs_l < tl.minimum(max_l, seq_len)
    block_ids = tl.load(
        block_table_ptr + b * stride_bt_row + offs_l // block_size,
        mask=active_mask,
        other=0,
    ).to(tl.int64)
    tok_offs = (offs_l % block_size).to(tl.int64)
    block_base = block_ids * stride_k_block

    k_ptrs = k_u8_ptr + block_base[:, None] + tok_offs[:, None] * HEAD_DIM + offs_d[None, :]
    k_u8 = tl.load(
        k_ptrs,
        mask=active_mask[:, None],
        other=0,
        eviction_policy="evict_first",
    )
    k_fp16 = _e4m3fn_u8_to_fp16(k_u8)

    scale_idx = (block_base + block_size.to(tl.int64) * HEAD_DIM) // 4 + tok_offs
    scales = tl.load(
        k_scale_f32_ptr + scale_idx,
        mask=active_mask,
        other=0.0,
        eviction_policy="evict_first",
    )

    q = tl.load(
        q_ptr + row * stride_q_row + offs_h[None, :] * HEAD_DIM + offs_d[:, None],
        mask=offs_h[None, :] < num_heads,
        other=0.0,
    ).to(tl.float16)

    scores = tl.dot(k_fp16, q) * (scales[:, None] * 256.0)
    scores = tl.maximum(scores, 0.0)
    w = tl.load(w_ptr + row * stride_w_row + offs_h, mask=offs_h < num_heads, other=0.0)
    logits = tl.sum(scores * w[None, :].to(tl.float32), axis=1)
    logits = tl.where(offs_l < seq_len, logits, float("-inf"))
    tl.store(out_ptr + row.to(tl.int64) * stride_out_row + offs_l, logits, mask=l_mask)


@triton.jit
def _fp8_paged_mqa_logits_packed_kernel(
    q_ptr,
    k_u8_ptr,
    k_scale_f32_ptr,
    w_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    max_l,
    next_n,
    stride_q_row,
    stride_k_block,
    stride_w_row,
    stride_bt_row,
    stride_sl_row,
    stride_sl_tok,
    stride_out_row,
    block_size,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_L: tl.constexpr,
    SKIP_TAIL_STORE: tl.constexpr,
):
    """Multi-token packed paged FP8 E4M3FN DSA indexer logits (W10-7).

    Packs `BLOCK_Q` query tokens of the same sequence `b` into one
    `[BLOCK_L, HEAD_DIM] @ [HEAD_DIM, BLOCK_Q * NUM_HEADS]` Tensor Core dot,
    sharing the paged K-cache load, block-table gather, and E4M3FN->FP16 unpack
    across all `BLOCK_Q` tokens while eliminating zero-padded Tensor Core waste
    when `NUM_HEADS < 16` (e.g. NemoChonk `NUM_HEADS=4`). Capture safe.
    """
    pid_bq = tl.program_id(0)
    num_q_blks = tl.cdiv(next_n, BLOCK_Q)
    b = pid_bq // num_q_blks
    q_blk = pid_bq % num_q_blks
    q_start = q_blk * BLOCK_Q

    block_start = tl.program_id(1) * BLOCK_L
    offs_l = block_start + tl.arange(0, BLOCK_L)
    offs_q = q_start + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_qh = tl.arange(0, BLOCK_Q * NUM_HEADS)

    l_mask = offs_l < max_l
    q_mask = offs_q < next_n
    b64 = b.to(tl.int64)

    seq_lens_q = tl.load(
        seq_lens_ptr + b64 * stride_sl_row + offs_q.to(tl.int64) * stride_sl_tok,
        mask=q_mask,
        other=0,
    )
    max_sl = tl.max(seq_lens_q, axis=0)

    if block_start >= max_sl:
        if not SKIP_TAIL_STORE:
            rows = b64 * next_n + offs_q.to(tl.int64)
            tl.store(
                out_ptr + rows[:, None] * stride_out_row + offs_l[None, :].to(tl.int64),
                tl.full((BLOCK_Q, BLOCK_L), float("-inf"), dtype=tl.float32),
                mask=q_mask[:, None] & l_mask[None, :],
            )
        return

    active_mask = offs_l < tl.minimum(max_l, max_sl)
    block_ids = tl.load(
        block_table_ptr + b64 * stride_bt_row + (offs_l // block_size).to(tl.int64),
        mask=active_mask,
        other=0,
    ).to(tl.int64)
    tok_offs = (offs_l % block_size).to(tl.int64)
    block_base = block_ids * stride_k_block

    k_ptrs = (
        k_u8_ptr + block_base[:, None] + tok_offs[:, None] * HEAD_DIM + offs_d[None, :]
    )
    k_u8 = tl.load(
        k_ptrs,
        mask=active_mask[:, None],
        other=0,
        eviction_policy="evict_first",
    )
    k_fp16 = _e4m3fn_u8_to_fp16(k_u8)

    scale_idx = (block_base + block_size.to(tl.int64) * HEAD_DIM) // 4 + tok_offs
    scales = tl.load(
        k_scale_f32_ptr + scale_idx,
        mask=active_mask,
        other=0.0,
        eviction_policy="evict_first",
    )

    q_row_idx = q_start + (offs_qh // NUM_HEADS)
    q_head_idx = offs_qh % NUM_HEADS
    qh_mask = q_row_idx < next_n
    q_rows_global = b64 * next_n + q_row_idx.to(tl.int64)

    q_ptrs = (
        q_ptr
        + q_rows_global[None, :] * stride_q_row
        + q_head_idx[None, :].to(tl.int64) * HEAD_DIM
        + offs_d[:, None]
    )
    q_packed = tl.load(q_ptrs, mask=qh_mask[None, :], other=0.0).to(tl.float16)

    scores = tl.dot(k_fp16, q_packed) * (scales[:, None] * 256.0)
    scores = tl.maximum(scores, 0.0)

    w_ptrs = w_ptr + q_rows_global * stride_w_row + q_head_idx.to(tl.int64)
    w_packed = tl.load(w_ptrs, mask=qh_mask, other=0.0).to(tl.float32)

    weighted = scores * w_packed[None, :]
    logits_lq = tl.sum(tl.reshape(weighted, (BLOCK_L, BLOCK_Q, NUM_HEADS)), axis=2)
    logits_lq = tl.where(
        offs_l[:, None] < seq_lens_q[None, :], logits_lq, float("-inf")
    )

    rows = b64 * next_n + offs_q.to(tl.int64)
    tl.store(
        out_ptr + rows[:, None] * stride_out_row + offs_l[None, :].to(tl.int64),
        tl.trans(logits_lq),
        mask=q_mask[:, None] & l_mask[None, :],
    )


@triton.jit
def _fp8_paged_mqa_logits_packed_contig_kernel(
    q_ptr,
    k_u8_ptr,
    k_scale_f32_ptr,
    w_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    max_l,
    next_n,
    stride_q_row,
    stride_k_block,
    stride_w_row,
    stride_bt_row,
    stride_sl_row,
    stride_sl_tok,
    stride_out_row,
    BLOCK_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLKS_PER_CTA: tl.constexpr,
    SKIP_TAIL_STORE: tl.constexpr,
):
    """Contiguous-block multi-step packed paged FP8 DSA indexer logits (W10-31).

    Requires `BLOCK_SIZE % BLOCK_L == 0` (e.g. `BLOCK_SIZE=64` or `128`,
    `BLOCK_L=64`) so every `BLOCK_L` tile lies inside a single physical KV
    block: replaces 64/128 scattered `block_table` gathers and `div`/`rem` ops
    with 1 scalar `block_id` load + contiguous 2D K-tile & 1D scale loads,
    reuses `q_packed`/`w_packed` across `BLKS_PER_CTA` blocks, and cuts empty
    tail CTAs under 1M-cap CUDA graphs by `BLKS_PER_CTA`x. Bit-exact vs
    `_fp8_paged_mqa_logits_packed_kernel`. Zero host syncs; capture safe.
    """
    pid_bq = tl.program_id(0)
    num_q_blks = tl.cdiv(next_n, BLOCK_Q)
    b = pid_bq // num_q_blks
    q_blk = pid_bq % num_q_blks
    q_start = q_blk * BLOCK_Q
    b64 = b.to(tl.int64)

    offs_q = q_start + tl.arange(0, BLOCK_Q)
    q_mask = offs_q < next_n
    seq_lens_q = tl.load(
        seq_lens_ptr + b64 * stride_sl_row + offs_q.to(tl.int64) * stride_sl_tok,
        mask=q_mask,
        other=0,
    )
    max_sl = tl.max(seq_lens_q, axis=0)

    cta_l_start = tl.program_id(1) * (BLOCK_L * BLKS_PER_CTA)
    if cta_l_start >= max_sl:
        if not SKIP_TAIL_STORE:
            rows = b64 * next_n + offs_q.to(tl.int64)
            for s in tl.static_range(BLKS_PER_CTA):
                bs = cta_l_start + s * BLOCK_L
                ol = bs + tl.arange(0, BLOCK_L)
                tl.store(
                    out_ptr
                    + rows[:, None] * stride_out_row
                    + ol[None, :].to(tl.int64),
                    tl.full((BLOCK_Q, BLOCK_L), float("-inf"), dtype=tl.float32),
                    mask=q_mask[:, None] & (ol[None, :] < max_l),
                )
        return

    offs_d = tl.arange(0, HEAD_DIM)
    offs_qh = tl.arange(0, BLOCK_Q * NUM_HEADS)
    q_row_idx = q_start + (offs_qh // NUM_HEADS)
    q_head_idx = offs_qh % NUM_HEADS
    qh_mask = q_row_idx < next_n
    q_rows_global = b64 * next_n + q_row_idx.to(tl.int64)

    q_packed = tl.load(
        q_ptr
        + q_rows_global[None, :] * stride_q_row
        + q_head_idx[None, :].to(tl.int64) * HEAD_DIM
        + offs_d[:, None],
        mask=qh_mask[None, :],
        other=0.0,
    ).to(tl.float16)
    w_packed = tl.load(
        w_ptr + q_rows_global * stride_w_row + q_head_idx.to(tl.int64),
        mask=qh_mask,
        other=0.0,
    ).to(tl.float32)

    rows = b64 * next_n + offs_q.to(tl.int64)
    sub_l = tl.arange(0, BLOCK_L)
    limit_l = tl.minimum(max_l, max_sl)

    for s in range(BLKS_PER_CTA):
        block_start = cta_l_start + s * BLOCK_L
        offs_l = block_start + sub_l
        l_mask = offs_l < max_l
        if block_start < limit_l:
            active_mask = offs_l < limit_l
            blk_idx = block_start // BLOCK_SIZE
            in_blk = block_start % BLOCK_SIZE
            block_id = tl.load(
                block_table_ptr + b64 * stride_bt_row + blk_idx
            ).to(tl.int64)
            block_base = block_id * stride_k_block
            k_ptrs = (
                k_u8_ptr
                + block_base
                + (in_blk + sub_l)[:, None].to(tl.int64) * HEAD_DIM
                + offs_d[None, :]
            )
            k_u8 = tl.load(
                k_ptrs,
                mask=active_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k_fp16 = _e4m3fn_u8_to_fp16(k_u8)
            scale_base = (block_base + BLOCK_SIZE * HEAD_DIM) // 4 + in_blk
            scales = tl.load(
                k_scale_f32_ptr + scale_base + sub_l.to(tl.int64),
                mask=active_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(k_fp16, q_packed) * (scales[:, None] * 256.0)
            scores = tl.maximum(scores, 0.0)
            weighted = scores * w_packed[None, :]
            logits_lq = tl.sum(
                tl.reshape(weighted, (BLOCK_L, BLOCK_Q, NUM_HEADS)), axis=2
            )
            logits_lq = tl.where(
                offs_l[:, None] < seq_lens_q[None, :], logits_lq, float("-inf")
            )
            tl.store(
                out_ptr
                + rows[:, None] * stride_out_row
                + offs_l[None, :].to(tl.int64),
                tl.trans(logits_lq),
                mask=q_mask[:, None] & l_mask[None, :],
            )
        elif not SKIP_TAIL_STORE and block_start < max_l:
            tl.store(
                out_ptr
                + rows[:, None] * stride_out_row
                + offs_l[None, :].to(tl.int64),
                tl.full((BLOCK_Q, BLOCK_L), float("-inf"), dtype=tl.float32),
                mask=q_mask[:, None] & l_mask[None, :],
            )


def _use_packed_fp8_indexer() -> bool:
    return os.environ.get("VLLM_SM86_PACKED_INDEXER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _use_contig_fp8_indexer() -> bool:
    return os.environ.get("VLLM_SM86_INDEXER_CONTIG", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def triton_fp8_paged_mqa_logits(
    q_dec: torch.Tensor,
    kv_3d: torch.Tensor,
    weights_dec: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_active: int,
    skip_tail_store: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged FP8 DSA indexer logits against `[num_blocks, block_size, 132]` u8 cache."""
    batch_size, next_n, num_heads, head_dim = q_dec.shape
    num_rows = batch_size * next_n
    if out is not None:
        assert (
            out.shape == (num_rows, max_active)
            and out.dtype == torch.float32
            and out.device == q_dec.device
            and out.is_contiguous()
        )
        logits = out
    else:
        logits = torch.empty(
            (num_rows, max_active), dtype=torch.float32, device=q_dec.device
        )
    if num_rows == 0 or max_active == 0:
        return logits
    assert kv_3d.dtype == torch.uint8 and kv_3d.stride(-1) == 1
    assert kv_3d.shape[2] == head_dim + 4
    assert block_table.dtype == torch.int32 and seq_lens.dtype == torch.int32
    assert max_active <= block_table.shape[1] * kv_3d.shape[1]
    q_flat = _contiguous(q_dec).view(num_rows, num_heads, head_dim)
    w_flat = _contiguous(weights_dec).reshape(num_rows, num_heads)
    bt = _contiguous(block_table)
    sl = _contiguous(seq_lens)
    sl_stride_tok = sl.stride(1) if sl.ndim == 2 and sl.shape[1] == next_n else 0
    kv_u8 = kv_3d.view(torch.uint8)
    kv_f32 = kv_u8.view(torch.float32)

    if (
        _use_packed_fp8_indexer()
        and next_n > 1
        and num_heads in (1, 2, 4, 8, 16)
        and head_dim >= 16
        and (head_dim & (head_dim - 1)) == 0
    ):
        min_bq = max(2, 16 // num_heads)
        max_bq = 64 // num_heads
        block_q = min(max_bq, max(min_bq, triton.next_power_of_2(next_n)))
        num_q_blks = triton.cdiv(next_n, block_q)
        kv_block_size = kv_3d.shape[1]
        if (
            _use_contig_fp8_indexer()
            and kv_block_size >= 64
            and kv_block_size % 64 == 0
        ):
            block_l = 64
            blks_per_cta = 4
            _fp8_paged_mqa_logits_packed_contig_kernel[
                (
                    batch_size * num_q_blks,
                    triton.cdiv(max_active, block_l * blks_per_cta),
                )
            ](
                q_flat,
                kv_u8,
                kv_f32,
                w_flat,
                bt,
                sl,
                logits,
                max_active,
                next_n,
                q_flat.stride(0),
                kv_u8.stride(0),
                w_flat.stride(0),
                bt.stride(0),
                sl.stride(0),
                sl_stride_tok,
                logits.stride(0),
                BLOCK_SIZE=kv_block_size,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                BLOCK_Q=block_q,
                BLOCK_L=block_l,
                BLKS_PER_CTA=blks_per_cta,
                SKIP_TAIL_STORE=skip_tail_store,
                num_warps=4,
                num_stages=2,
            )
            return logits
        block_l = 128 if block_q * num_heads >= 64 else 64
        _fp8_paged_mqa_logits_packed_kernel[
            (batch_size * num_q_blks, triton.cdiv(max_active, block_l))
        ](
            q_flat,
            kv_u8,
            kv_f32,
            w_flat,
            bt,
            sl,
            logits,
            max_active,
            next_n,
            q_flat.stride(0),
            kv_u8.stride(0),
            w_flat.stride(0),
            bt.stride(0),
            sl.stride(0),
            sl_stride_tok,
            logits.stride(0),
            kv_3d.shape[1],
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            BLOCK_Q=block_q,
            BLOCK_L=block_l,
            SKIP_TAIL_STORE=skip_tail_store,
            num_warps=4,
        )
        return logits

    _fp8_paged_mqa_logits_kernel[(num_rows, triton.cdiv(max_active, _BLOCK_L))](
        q_flat,
        kv_u8,
        kv_f32,
        w_flat,
        bt,
        sl,
        logits,
        max_active,
        next_n,
        num_heads,
        q_flat.stride(0),
        kv_u8.stride(0),
        w_flat.stride(0),
        bt.stride(0),
        sl.stride(0),
        sl_stride_tok,
        logits.stride(0),
        kv_3d.shape[1],
        HEAD_DIM=head_dim,
        HEAD_PAD=max(16, triton.next_power_of_2(num_heads)),
        BLOCK_L=_BLOCK_L,
        SKIP_TAIL_STORE=skip_tail_store,
        num_warps=4,
    )
    return logits


def triton_fp8_indexer_decode_topk(
    q_dec: torch.Tensor,
    kv_3d: torch.Tensor,
    weights_dec: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_active: int,
    topk_indices_buffer: torch.Tensor,
    num_decode_tokens: int,
    topk_tokens: int,
) -> torch.Tensor:
    """Fused FP8 paged decode scoring + vLLM persistent top-k. Capture safe."""
    logits = triton_fp8_paged_mqa_logits(
        q_dec,
        kv_3d,
        weights_dec,
        block_table,
        seq_lens,
        max_active,
        skip_tail_store=True,
    )
    next_n = q_dec.shape[1]
    k_eff = min(topk_tokens, max_active)
    out = topk_indices_buffer[:num_decode_tokens, :k_eff]
    direct = out.is_contiguous()
    topk_indices = out
    if not direct:
        topk_indices = torch.empty(
            (num_decode_tokens, k_eff), dtype=torch.int32, device=logits.device
        )
    try:
        get_indexer_topk("auto")(
            logits, seq_lens, next_n, topk_indices, k_eff, max_active
        )
    except Exception:
        if torch.cuda.is_current_stream_capturing():
            raise
        row_ends = (
            seq_lens.reshape(-1)
            if seq_lens.numel() == num_decode_tokens
            else seq_lens[:, 0].repeat_interleave(next_n)
        )
        masked = logits.masked_fill(
            torch.arange(max_active, device=logits.device).unsqueeze(0)
            >= row_ends.unsqueeze(1),
            float("-inf"),
        )
        vals, idx = masked.topk(k_eff, dim=-1)
        topk_indices.copy_(
            idx.to(torch.int32).masked_fill_(torch.isinf(vals) & (vals < 0), -1)
        )
    if not direct:
        out.copy_(topk_indices)
    return topk_indices_buffer


def dsa_dense_bypass_enabled() -> bool:
    import os
    return os.environ.get("VLLM_DSA_DENSE_WINDOW_BYPASS", "1") == "1"
