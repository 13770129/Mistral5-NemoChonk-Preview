# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-vocab DF12 lm_head across two GPUs (opt-in, zero-slot-loss).

The lm_head weight is split in half along the vocab dimension. Each half is
compressed into DF12 and placed on a different GPU. The draft/hidden GEMV then
runs concurrently on both devices, and exact zero-entropy verification computes
the Gumbel-max argmax with each half on its own device, using token-id-indexed
noise keys so the result is bit-identical to the full single-GPU path.

Cross-device transfers stage through pinned host memory (events on both
streams) because direct peer-to-peer mappings are not assumed available.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
    DF12Weight,
    _load_or_build_lib,
    compress_bf16_to_df12,
    df12_linear,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _exact_ze_target_argmax_kernel,
)

_BLOCK_SIZE = 8192


def _as_int32(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.int32 else t.to(torch.int32)


class _CrossCopy:
    """Async GPU-to-GPU copy via pinned host staging (no P2P assumed).

    Each named stream (key) has its own pinned staging buffer and event, so
    concurrent transfers never share slots or ordering barriers.
    """

    def __init__(self) -> None:
        self._bufs: dict[str, torch.Tensor] = {}

    def _slot(self, key: str, src: torch.Tensor) -> torch.Tensor:
        buf = self._bufs.get(key)
        if buf is None or buf.numel() < src.numel():
            buf = torch.empty(
                max(src.numel(), 256), dtype=src.dtype, pin_memory=True
            )
            self._bufs[key] = buf
        return buf[: src.numel()].reshape(src.shape)

    def _event(self, key: str) -> torch.cuda.Event:
        return torch.cuda.Event()

    def g0_to_g1(
        self,
        key: str,
        src: torch.Tensor,
        dst: torch.Tensor,
        stream0: torch.cuda.Stream,
        stream1: torch.cuda.Stream,
    ) -> None:
        slot = self._slot(key, src)
        ev = self._event(key)
        with torch.accelerator.device_index(
            stream0.device_index
        ), torch.cuda.stream(stream0):
            slot.copy_(src, non_blocking=True)
            ev.record(stream0)
        stream1.wait_event(ev)
        with torch.accelerator.device_index(
            stream1.device_index
        ), torch.cuda.stream(stream1):
            dst.copy_(slot, non_blocking=True)

    def g1_to_g0(
        self,
        key: str,
        src: torch.Tensor,
        dst: torch.Tensor,
        stream1: torch.cuda.Stream,
        stream0: torch.cuda.Stream,
    ) -> None:
        slot = self._slot(key, src)
        ev = self._event(key)
        with torch.accelerator.device_index(
            stream1.device_index
        ), torch.cuda.stream(stream1):
            slot.copy_(src, non_blocking=True)
            ev.record(stream1)
        stream0.wait_event(ev)
        with torch.accelerator.device_index(
            stream0.device_index
        ), torch.cuda.stream(stream0):
            dst.copy_(slot, non_blocking=True)


def split_df12_weight(
    w_bf16: torch.Tensor, device1: torch.device
) -> tuple[DF12Weight, DF12Weight]:
    """Compress [N, K] BF16 weight into two DF12 halves for two GPUs.

    The hi half is staged through host memory: direct peer mappings between the
    devices are not assumed.
    """
    n, _ = w_bf16.shape
    assert n % 2 == 0
    half = n // 2
    w_bf16 = w_bf16.to(torch.bfloat16).contiguous()
    lo = compress_bf16_to_df12(w_bf16[:half])
    hi = compress_bf16_to_df12(w_bf16[half:])
    hi = DF12Weight(
        sm_u8=hi.sm_u8.cpu().to(device1),
        exp_nib=hi.exp_nib.cpu().to(device1),
        exp_lut=hi.exp_lut.cpu().to(device1),
        esc_row_ptr=hi.esc_row_ptr.cpu().to(device1),
        esc_col_idx=hi.esc_col_idx.cpu().to(device1),
        esc_exp_u8=hi.esc_exp_u8.cpu().to(device1),
        N=hi.N,
        K=hi.K,
        exp_base=hi.exp_base,
    )
    return lo, hi


@triton.jit(do_not_specialize=["num_blocks"])
def _reduce_half_best_kernel(
    local_max_ptr,
    local_max_stride,
    local_argmax_ptr,
    local_argmax_stride,
    best_val_ptr,
    best_idx_ptr,
    num_blocks,
    PADDED_BLOCKS: tl.constexpr,
):
    """Reduce per-block local maxima of one half to the best token (global id)."""
    row = tl.program_id(0)
    blocks = tl.arange(0, PADDED_BLOCKS)
    mask = blocks < num_blocks
    lm = tl.load(local_max_ptr + row * local_max_stride + blocks, mask=mask,
                 other=float("-inf"))
    # NaN breaks tl.argmax index bounds; map to -inf as in rejection kernels.
    lm = tl.where(lm != lm, float("-inf"), lm)
    max_block = tl.argmax(lm, axis=0)
    tl.store(best_val_ptr + row, tl.max(lm, axis=0))
    tl.store(best_idx_ptr + row,
             tl.load(local_argmax_ptr + row * local_argmax_stride + max_block).to(
                 tl.int32))


@triton.jit(do_not_specialize=["num_blocks"])
def _combine_split_best_kernel(
    lo_max_ptr,
    lo_max_stride,
    lo_argmax_ptr,
    lo_argmax_stride,
    hi_val_ptr,
    hi_idx_ptr,
    best_val_ptr,
    best_tok_ptr,
    num_blocks,
    PADDED_BLOCKS: tl.constexpr,
):
    """Pick the better half winner; ties stay on the low half (lower block)."""
    row = tl.program_id(0)
    blocks = tl.arange(0, PADDED_BLOCKS)
    mask = blocks < num_blocks
    lm = tl.load(lo_max_ptr + row * lo_max_stride + blocks, mask=mask,
                 other=float("-inf"))
    lm = tl.where(lm != lm, float("-inf"), lm)
    max_block = tl.argmax(lm, axis=0)
    lo_val = tl.max(lm, axis=0)
    lo_tok = tl.load(lo_argmax_ptr + row * lo_argmax_stride + max_block).to(
        tl.int64)
    hi_val = tl.load(hi_val_ptr + row)
    hi_tok = tl.load(hi_idx_ptr + row).to(tl.int64)
    is_hi = hi_val > lo_val
    tl.store(best_val_ptr + row, tl.where(is_hi, hi_val, lo_val))
    tl.store(best_tok_ptr + row, tl.where(is_hi, hi_tok, lo_tok))


@triton.jit
def _row_max_partial_kernel(
    x_ptr, x_stride, out_ptr, out_stride, ncols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    vals = tl.load(
        x_ptr + row * x_stride + offs, mask=offs < ncols,
        other=float("-inf"),
    ).to(tl.float32)
    tl.store(out_ptr + row * out_stride + blk, tl.max(vals, axis=0))


@triton.jit
def _row_max_reduce_kernel(
    part_ptr, part_stride, out_ptr, num_blocks,
    PADDED_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0)
    blocks = tl.arange(0, PADDED_BLOCKS)
    vals = tl.load(
        part_ptr + row * part_stride + blocks,
        mask=blocks < num_blocks, other=float("-inf"),
    )
    tl.store(out_ptr + row, tl.max(vals, axis=0))


@triton.jit
def _max_rows_kernel(a_ptr, b_ptr, out_ptr):
    row = tl.program_id(0)
    tl.store(
        out_ptr + row,
        tl.maximum(tl.load(a_ptr + row), tl.load(b_ptr + row)),
    )


@triton.jit
def _apply_half_mask_kernel(
    logits_ptr,
    logits_stride,
    mask_ptr,
    mask_stride,
    half_size,
    BLOCK_SIZE: tl.constexpr,
):
    """Mask one half-vocabulary logits buffer in place with int32 bitmask rows."""
    row = tl.program_id(0)
    block = tl.program_id(1)
    word_off = block * (BLOCK_SIZE // 32) + tl.arange(0, BLOCK_SIZE // 32)
    packed = tl.load(
        mask_ptr + row * mask_stride + word_off,
        mask=word_off < mask_stride,
        other=0,
    )
    bits = ((packed[:, None] >> tl.arange(0, 32)[None, :]) & 1) == 0
    bits = bits.reshape(BLOCK_SIZE)
    tok = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(
        logits_ptr + row * logits_stride + tok,
        -float("inf"),
        mask=bits & (tok < half_size),
    )


def analyze_grammar_logit_mask(
    grammar_mask: np.ndarray, vocab_size: int
) -> tuple[np.ndarray, list[int]]:
    """Classify per-row grammar bitmasks into single-token forced vs unforced.

    Returns `(forced_tokens, unforced_rows)`:
    - `forced_tokens`: `int64[m]` with `forced_tokens[r] = t` when row `r`
      permits exactly ONE valid token `t` in `[0, vocab_size)`, else `-1`.
    - `unforced_rows`: list of row indices `r` with `forced_tokens[r] < 0`
      (including unconstrained rows and degenerate 0-bit rows).

    100% strictly lossless: when only 1 token is unmasked (`!= -inf`), argmax
    under every temperature, seed, and `min_p` is deterministically that token.
    """
    if grammar_mask.dtype == np.uint32:
        grammar_mask = grammar_mask.view(np.int32)
    elif grammar_mask.dtype != np.int32:
        grammar_mask = np.asarray(grammar_mask, dtype=np.int32)
    m, words = grammar_mask.shape
    forced_tokens = np.full((m,), -1, dtype=np.int64)
    unforced_rows: list[int] = []
    if words == 0:
        return forced_tokens, list(range(m))
    rem = vocab_size & 31
    tail_mask = (1 << rem) - 1 if rem else 0xFFFFFFFF

    for r in range(m):
        row = grammar_mask[r]
        # O(1) multi-bit early reject (catches unconstrained rows and dense
        # JSON string masks in ~1-2 us without scanning all 8192 words).
        w0 = int(row[0]) & (tail_mask if (rem != 0 and words == 1) else 0xFFFFFFFF)
        if w0 != 0 and (w0 & (w0 - 1)) != 0:
            unforced_rows.append(r)
            continue
        if words >= 2:
            w1 = int(row[1]) & (
                tail_mask if (rem != 0 and words == 2) else 0xFFFFFFFF
            )
            if (w0 != 0 and w1 != 0) or (w1 != 0 and (w1 & (w1 - 1)) != 0):
                unforced_rows.append(r)
                continue

        # Zero-allocation sparse scan for forced-token candidates.
        if rem == 0:
            if int(np.count_nonzero(row)) == 1:
                word_idx = int(np.argmax(row != 0))
                w = int(row[word_idx]) & 0xFFFFFFFF
                if (w & (w - 1)) == 0:
                    tok = (word_idx << 5) + (w.bit_length() - 1)
                    if 0 <= tok < vocab_size:
                        forced_tokens[r] = tok
                        continue
        else:
            head_nz = int(np.count_nonzero(row[:-1])) if words > 1 else 0
            tail_w = int(row[-1]) & tail_mask
            if head_nz + (1 if tail_w != 0 else 0) == 1:
                if tail_w != 0:
                    word_idx, w = words - 1, tail_w
                else:
                    word_idx = int(np.argmax(row[:-1] != 0))
                    w = int(row[word_idx]) & 0xFFFFFFFF
                if (w & (w - 1)) == 0:
                    tok = (word_idx << 5) + (w.bit_length() - 1)
                    if 0 <= tok < vocab_size:
                        forced_tokens[r] = tok
                        continue
        unforced_rows.append(r)
    return forced_tokens, unforced_rows


def _is_half_mask_unconstrained(half_mask: np.ndarray) -> bool:
    """True iff every bit in `half_mask` is allowed (all int32 words == -1)."""
    if half_mask.size == 0:
        return True
    if half_mask.dtype == np.uint32:
        half_mask = half_mask.view(np.int32)
    elif half_mask.dtype != np.int32:
        half_mask = np.asarray(half_mask, dtype=np.int32)
    if half_mask.flat[0] != -1:
        return False
    return bool((half_mask == -1).all())


def build_grammar_logit_mask(
    grammar_output, input_batch, m: int, vocab_size: int, adaptive: bool = False
):
    """Build per-logits-row int32 grammar bitmask rows (1=allowed) on CPU."""
    ids = grammar_output.structured_output_request_ids
    words = (vocab_size + 31) // 32
    if not ids:
        return np.full((m, words), -1, dtype=np.int32)
    bitmask = np.asarray(grammar_output.grammar_bitmask, dtype=np.int32)
    if (
        bitmask.ndim != 2
        or bitmask.shape[1] != words
        or bitmask.shape[0] % len(ids) != 0
    ):
        return None
    mask_stride = bitmask.shape[0] // len(ids)
    req_to_batch = {rid: i for i, rid in enumerate(input_batch.req_ids)}
    cu = np.asarray(input_batch.cu_num_logits_np)
    if cu.shape[0] < len(input_batch.req_ids) + 1:
        return None
    rows = np.full((m, words), -1, dtype=np.int32)
    if adaptive:
        if len(input_batch.req_ids) != 1 or len(ids) != 1:
            return None
        if ids[0] != input_batch.req_ids[0] or m > mask_stride:
            return None
        rows[:m] = bitmask[:m]
        return rows
    for gi, rid in enumerate(ids):
        bi = req_to_batch.get(rid)
        if bi is None:
            return None
        start = int(cu[bi])
        nlog = int(cu[bi + 1]) - start
        if nlog < 0 or nlog > mask_stride:
            return None
        for pos in range(nlog):
            row = start + pos
            if row < 0 or row >= m:
                return None
            rows[row] = bitmask[gi * mask_stride + pos]
    return rows


class SplitDF12LMHead:
    """Bit-exact DF12 lm_head split across two GPUs (vocab split)."""

    def __init__(
        self,
        lo: DF12Weight,
        hi: DF12Weight,
        device0: torch.device,
        device1: torch.device,
        use_fp64_gumbel: bool,
        max_rows: int = 16,
        max_num_reqs: int = 4,
    ):
        self.lo = lo
        self.hi = hi
        self.half = lo.N
        self.K = lo.K
        self.dev0 = torch.device(device0)
        self.dev1 = torch.device(device1)
        self.use_fp64 = use_fp64_gumbel
        self.max_rows = max(1, min(int(max_rows), 64))
        self.max_num_reqs = max(int(max_num_reqs), 1)
        self.stream1 = torch.cuda.Stream(device=self.dev1)
        self._copier = _CrossCopy()
        self._val_dtype = torch.float64 if use_fp64_gumbel else torch.float32
        self._val_bytes = 8 if use_fp64_gumbel else 4
        self._num_blocks = triton.cdiv(self.half, _BLOCK_SIZE)
        self._padded_blocks = triton.next_power_of_2(self._num_blocks)

        # GEMV / argmax workspaces.
        self._logits0 = torch.empty(
            (self.max_rows, self.half), dtype=torch.bfloat16,
            device=self.dev0)
        self._logits0b = torch.empty(
            (self.max_rows, self.half), dtype=torch.bfloat16,
            device=self.dev0)
        self._hidden1 = torch.empty(
            (self.max_rows, self.K), dtype=torch.bfloat16,
            device=self.dev1)
        self._logits1 = torch.empty(
            (self.max_rows, self.half), dtype=torch.bfloat16,
            device=self.dev1)
        # Candidate-path buffers are allocated lazily on first top_k_tokens.
        self._k_cap = 0
        self._cand_prev_read_ev = None
        self._cand_done_ev = None
        self._local_max0 = torch.empty(
            (self.max_rows, self._padded_blocks), dtype=self._val_dtype,
            device=self.dev0)
        self._local_argmax0 = torch.empty(
            (self.max_rows, self._padded_blocks), dtype=torch.int64,
            device=self.dev0)
        self._local_max1 = torch.empty(
            (self.max_rows, self._padded_blocks), dtype=self._val_dtype,
            device=self.dev1)
        self._local_argmax1 = torch.empty(
            (self.max_rows, self._padded_blocks), dtype=torch.int64,
            device=self.dev1)
        self._row_max0 = torch.empty(
            (self.max_rows,), dtype=torch.float32, device=self.dev0)
        self._row_max0_dev1 = torch.empty(
            (self.max_rows,), dtype=torch.float32, device=self.dev1)
        self._row_max1_dev0 = torch.empty(
            (self.max_rows,), dtype=torch.float32, device=self.dev0)
        self._rm_host = torch.empty(
            (self.max_rows,), dtype=torch.float32, pin_memory=True)
        self._rm1_host = torch.empty(
            (self.max_rows,), dtype=torch.float32, pin_memory=True)
        self._best_val0 = torch.empty(
            (self.max_rows,), dtype=self._val_dtype, device=self.dev0)
        self._best_tok0 = torch.empty(
            (self.max_rows,), dtype=torch.int64, device=self.dev0)
        self._rowmax_partial0 = torch.empty(
            (self.max_rows, self._num_blocks), dtype=torch.float32,
            device=self.dev0)
        self._rowmax_partial1 = torch.empty(
            (self.max_rows, self._num_blocks), dtype=torch.float32,
            device=self.dev1)
        self._global_max0 = torch.empty(
            (self.max_rows,), dtype=torch.float32, device=self.dev0)
        self._global_max1 = torch.empty(
            (self.max_rows,), dtype=torch.float32, device=self.dev1)

        # Packed GPU0->GPU1 input staging layout (byte-aligned sections).
        def a8(x: int) -> int:
            return (x + 7) // 8 * 8

        def a16(x: int) -> int:
            return (x + 15) // 16 * 16

        mreq = max(self.max_num_reqs, self.max_rows)
        off = 0
        self._off_temp = off
        off += mreq * 4
        off = a8(off)
        self._off_seeds = off
        off += mreq * 8
        off = a8(off)
        self._off_minp = off
        off += mreq * 4
        off = a16(off)
        self._off_exp = off
        off += self.max_rows * 4
        off = a16(off)
        self._off_pos = off
        off += self.max_rows * 4
        off = a16(off)
        self._off_rm_init = off
        off += self.max_rows * 4
        off = a16(off)
        self._off_key_init = off
        off += self.max_rows * 8
        off = a16(off)
        self._off_hidden = off
        off += self.max_rows * self.K * 2
        self._in_bytes = off
        self._in_gpu0 = torch.empty(
            self._in_bytes, dtype=torch.uint8, device=self.dev0)
        self._in_gpu1 = torch.empty(
            self._in_bytes, dtype=torch.uint8, device=self.dev1)
        self._in_host = torch.empty(
            self._in_bytes, dtype=torch.uint8, pin_memory=True)

        # W10-17 V2 compact ordered-int32 row_max and uint64 argmax key staging.
        self._row_max0_i32 = torch.empty(
            (self.max_rows,), dtype=torch.int32, device=self.dev0)
        self._row_max0_dev1_i32 = torch.empty(
            (self.max_rows,), dtype=torch.int32, device=self.dev1)
        self._row_max1_dev0_i32 = torch.empty(
            (self.max_rows,), dtype=torch.int32, device=self.dev0)
        self._rm0_host_i32 = torch.empty(
            (self.max_rows,), dtype=torch.int32, pin_memory=True)
        self._rm1_host_i32 = torch.empty(
            (self.max_rows,), dtype=torch.int32, pin_memory=True)
        self._best_key0_u64 = torch.empty(
            (self.max_rows,), dtype=torch.int64, device=self.dev0)
        self._best_key1_dev0_u64 = torch.empty(
            (self.max_rows,), dtype=torch.int64, device=self.dev0)
        self._out_key_host_u64 = torch.empty(
            (self.max_rows,), dtype=torch.int64, pin_memory=True)
        self._v2_enabled = os.environ.get(
            "VLLM_SPLIT_LM_HEAD_V2", "1"
        ).strip().lower() not in ("0", "false", "no")

        # Packed GPU1->GPU0 output staging layout.
        off = self.max_rows * self._val_bytes
        off = a16(off)
        self._off_idx = off
        off += self.max_rows * 4
        off = a16(off)
        self._off_rm = off
        off += self.max_rows * 4
        self._out_bytes = a16(off)
        self._out_gpu1 = torch.empty(
            self._out_bytes, dtype=torch.uint8, device=self.dev1)
        self._out_gpu0 = torch.empty(
            self._out_bytes, dtype=torch.uint8, device=self.dev0)
        self._out_host = torch.empty(
            self._out_bytes, dtype=torch.uint8, pin_memory=True)

        # Grammar bitmask buffers (half-vocab words per row).
        self._mask_words_lo = self.half // 32
        self._mask_words_total = (2 * self.half + 31) // 32
        self._mask_words_hi = self._mask_words_total - self._mask_words_lo
        self._mask_ok = (
            self.half % 32 == 0
            and self._mask_words_lo > 0
            and self._mask_words_hi > 0
        )
        if self._mask_ok:
            self._mask_host0 = [
                torch.full(
                    (self.max_rows, self._mask_words_lo), -1,
                    dtype=torch.int32, pin_memory=True)
                for _ in range(4)
            ]
            self._mask_host1 = [
                torch.full(
                    (self.max_rows, self._mask_words_hi), -1,
                    dtype=torch.int32, pin_memory=True)
                for _ in range(4)
            ]
            self._mask_ev0 = [torch.cuda.Event() for _ in range(4)]
            self._mask_ev1 = [torch.cuda.Event() for _ in range(4)]
            self._mask_slot_used0 = [False] * 4
            self._mask_slot_used1 = [False] * 4
            self._mask_slot = 0
            self._mask0 = torch.empty(
                (self.max_rows, self._mask_words_lo),
                dtype=torch.int32, device=self.dev0)
            self._mask1 = torch.empty(
                (self.max_rows, self._mask_words_hi),
                dtype=torch.int32, device=self.dev1)
        self._forced_skip_enabled = os.environ.get(
            "VLLM_SPLIT_LM_HEAD_FORCED_SKIP", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._masked_df12_enabled = os.environ.get(
            "VLLM_SPLIT_LM_HEAD_MASKED_DF12", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        self._masked_df12_2r_enabled = os.environ.get(
            "VLLM_SM86_DF12_MASKED_2R", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        # Pre-allocated 4-slot CUDA event rings eliminate per-round
        # cudaEventCreate/Destroy driver overhead on every decode step (W10-40).
        self._v2_ev_ring = [
            (
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
            for _ in range(4)
        ]
        self._v2_ev_slot = 0
        self._fwd_ev_ring = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in range(4)
        ]
        self._fwd_ev_slot = 0
        self._forced_out_tok = torch.empty(
            (self.max_rows,), dtype=torch.int64, device=self.dev0
        )
        self._forced_out_val = torch.empty(
            (self.max_rows,), dtype=self._val_dtype, device=self.dev0
        )
        # Pinned async staging ring for forced tokens: NEVER do a synchronous
        # pageable H2D copy while GPU0 may still be running HummingRemoteVault
        # doorbells on cur0 (pageable cudaMemcpy can hold the CUDA driver lock
        # while draining cur0, deadlocking the Vault watcher's cudaGraphLaunch).
        self._forced_tok_ring = 16
        self._forced_tok_host = [
            torch.empty((self.max_rows,), dtype=torch.int64, pin_memory=True)
            for _ in range(self._forced_tok_ring)
        ]
        self._forced_tok_ev = [
            torch.cuda.Event() for _ in range(self._forced_tok_ring)
        ]
        self._forced_tok_used = [False] * self._forced_tok_ring
        self._forced_tok_slot = 0
        # Pre-load all Triton kernel modules on both dev0 and dev1 during init
        # (while GPU0/GPU1 are idle) so cuModuleLoadData never fires mid-decode
        # while HummingRemoteVault doorbells are in flight (prevents GPU1 CUDA
        # context lock deadlock).
        self._warmup_triton_kernels()

    def _warmup_triton_kernels(self) -> None:
        """Warm up all SplitDF12LMHead Triton kernels on dev0 and dev1."""
        use_fp64 = self._val_dtype == torch.float64
        cur0 = torch.cuda.current_stream(self.dev0)

        with torch.accelerator.device_index(self.dev0.index):
            self._in_gpu0.zero_()
            self._out_gpu0.zero_()
            self._logits0[:1].zero_()
            self._row_max0[:1].zero_()
            self._row_max1_dev0[:1].zero_()
            self._global_max0[:1].zero_()
            if self._mask_ok:
                self._mask0[:1].fill_(-1)
                _apply_half_mask_kernel[(1, self._num_blocks)](
                    self._logits0[:1], self._logits0.stride(0),
                    self._mask0[:1], self._mask_words_lo,
                    self.half, BLOCK_SIZE=_BLOCK_SIZE,
                )
            _row_max_partial_kernel[(1, self._num_blocks)](
                self._logits0[:1], self._logits0.stride(0),
                self._rowmax_partial0[:1], self._rowmax_partial0.stride(0),
                self.half, BLOCK_SIZE=_BLOCK_SIZE,
            )
            _row_max_reduce_kernel[(1,)](
                self._rowmax_partial0[:1], self._rowmax_partial0.stride(0),
                self._row_max0[:1], self._num_blocks,
                PADDED_BLOCKS=self._padded_blocks,
            )
            _max_rows_kernel[(1,)](
                self._row_max0[:1], self._row_max1_dev0[:1],
                self._global_max0[:1],
            )
            temp0, seeds0, minp0, exp0, pos0, _ = self._input_views(
                self._in_gpu0
            )
            _exact_ze_target_argmax_kernel[(1, self._num_blocks)](
                self._local_argmax0[:1], self._local_argmax0.stride(0),
                self._local_max0[:1], self._local_max0.stride(0),
                self._logits0[:1], self._logits0.stride(0),
                exp0[:1], temp0[:1], seeds0[:1], pos0[:1],
                None, None,
                self.half, vocab_offset=0,
                BLOCK_SIZE=_BLOCK_SIZE,
                USE_FP64=use_fp64,
                APPLY_TEMPERATURE=True,
                HAS_MIN_P=False,
            )
            _exact_ze_target_argmax_kernel[(1, self._num_blocks)](
                self._local_argmax0[:1], self._local_argmax0.stride(0),
                self._local_max0[:1], self._local_max0.stride(0),
                self._logits0[:1], self._logits0.stride(0),
                exp0[:1], temp0[:1], seeds0[:1], pos0[:1],
                minp0[:1], self._global_max0[:1],
                self.half, vocab_offset=0,
                BLOCK_SIZE=_BLOCK_SIZE,
                USE_FP64=use_fp64,
                APPLY_TEMPERATURE=True,
                HAS_MIN_P=True,
            )
            outv0_val, outv0_idx, _ = self._output_views(self._out_gpu0)
            _combine_split_best_kernel[(1,)](
                self._local_max0[:1], self._local_max0.stride(0),
                self._local_argmax0[:1], self._local_argmax0.stride(0),
                outv0_val[:1], outv0_idx[:1],
                self._best_val0[:1], self._best_tok0[:1],
                self._num_blocks,
                PADDED_BLOCKS=self._padded_blocks,
            )
            if self._can_use_v2(use_fp64):
                lib = _load_or_build_lib()
                st0 = cur0.cuda_stream
                _, _, _, _, _, hidden0 = self._input_views(self._in_gpu0)
                w_temp = torch.zeros((1,), dtype=torch.float32, device=self.dev0)
                w_seeds = torch.zeros((1,), dtype=torch.int64, device=self.dev0)
                w_minp = torch.zeros((1,), dtype=torch.float32, device=self.dev0)
                w_exp = torch.zeros((1,), dtype=torch.int32, device=self.dev0)
                w_pos = torch.zeros((1,), dtype=torch.int32, device=self.dev0)
                w_hid = torch.zeros(
                    (1, self.K), dtype=torch.bfloat16, device=self.dev0
                )
                lib.sm86_split_pack_inputs(
                    ctypes.c_void_p(w_temp.data_ptr()), 1,
                    ctypes.c_void_p(w_seeds.data_ptr()), 1,
                    ctypes.c_void_p(w_minp.data_ptr()), 1,
                    ctypes.c_void_p(w_exp.data_ptr()), 0,
                    ctypes.c_void_p(w_pos.data_ptr()), 0,
                    ctypes.c_void_p(w_hid.data_ptr()), 1, self.K,
                    ctypes.c_void_p(self._in_gpu0.data_ptr()),
                    self._off_temp, self._off_seeds, self._off_minp,
                    self._off_exp, self._off_pos, self._off_rm_init,
                    self._off_key_init, self._off_hidden,
                    ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                    ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                    ctypes.c_void_p(st0),
                )
                if self._mask_ok:
                    self._mask0[: min(5, self.max_rows)].fill_(-1)
                for wm in (1, 2, 3, 5):
                    if wm > self.max_rows:
                        continue
                    self._row_max0_i32[:wm].fill_(-2139095041)
                    self._best_key0_u64[:wm].zero_()
                    self._gemv_out(hidden0[:wm], self.lo, self._logits0[:wm])
                    self._gemv_rowmax_out(
                        hidden0[:wm],
                        self.lo,
                        self._logits0[:wm],
                        self._row_max0_i32,
                    )
                    self._gemv_ze_argmax_out(
                        hidden0[:wm],
                        self.lo,
                        exp0,
                        temp0,
                        seeds0,
                        pos0,
                        self._best_key0_u64,
                        0,
                    )
                    if self._mask_ok and self._masked_df12_enabled:
                        self._gemv_rowmax_out(
                            hidden0[:wm],
                            self.lo,
                            self._logits0[:wm],
                            self._row_max0_i32,
                            mask_words=self._mask0[:wm],
                            mask_stride=self._mask_words_lo,
                        )
                        self._gemv_ze_argmax_out(
                            hidden0[:wm],
                            self.lo,
                            exp0,
                            temp0,
                            seeds0,
                            pos0,
                            self._best_key0_u64,
                            0,
                            mask_words=self._mask0[:wm],
                            mask_stride=self._mask_words_lo,
                        )
                if self._mask_ok:
                    lib.sm86_apply_mask_rowmax_i32(
                        ctypes.c_void_p(self._logits0[:1].data_ptr()),
                        self._logits0.stride(0),
                        ctypes.c_void_p(self._mask0[:1].data_ptr()),
                        self._mask_words_lo,
                        ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                        1, self.half, ctypes.c_void_p(st0),
                    )
                self._row_max1_dev0_i32[:1].copy_(self._row_max0_i32[:1])
                lib.sm86_ze_argmax_from_logits(
                    ctypes.c_void_p(self._logits0[:1].data_ptr()),
                    self._logits0.stride(0),
                    ctypes.c_void_p(exp0.data_ptr()),
                    ctypes.c_void_p(temp0.data_ptr()),
                    ctypes.c_void_p(seeds0.data_ptr()),
                    ctypes.c_void_p(pos0.data_ptr()),
                    ctypes.c_void_p(minp0.data_ptr()),
                    ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                    ctypes.c_void_p(self._row_max1_dev0_i32.data_ptr()),
                    ctypes.c_void_p(0), 0,
                    ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                    1, self.half, 0, 1, ctypes.c_void_p(st0),
                )
                self._best_key1_dev0_u64[:1].zero_()
                lib.sm86_combine_split_keys(
                    ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                    ctypes.c_void_p(self._best_key1_dev0_u64.data_ptr()),
                    ctypes.c_void_p(self._best_tok0.data_ptr()),
                    ctypes.c_void_p(self._best_val0.data_ptr()),
                    1, ctypes.c_void_p(st0),
                )

        with torch.accelerator.device_index(self.dev1.index), torch.cuda.stream(
            self.stream1
        ):
            self._in_gpu1.zero_()
            self._out_gpu1.zero_()
            self._logits1[:1].zero_()
            self._row_max0_dev1[:1].zero_()
            self._global_max1[:1].zero_()
            if self._mask_ok:
                self._mask1[:1].fill_(-1)
                _apply_half_mask_kernel[(1, self._num_blocks)](
                    self._logits1[:1], self._logits1.stride(0),
                    self._mask1[:1], self._mask_words_hi,
                    self.half, BLOCK_SIZE=_BLOCK_SIZE,
                )
            outv1_val, outv1_idx, outv1_rm = self._output_views(self._out_gpu1)
            _row_max_partial_kernel[(1, self._num_blocks)](
                self._logits1[:1], self._logits1.stride(0),
                self._rowmax_partial1[:1], self._rowmax_partial1.stride(0),
                self.half, BLOCK_SIZE=_BLOCK_SIZE,
            )
            _row_max_reduce_kernel[(1,)](
                self._rowmax_partial1[:1], self._rowmax_partial1.stride(0),
                outv1_rm[:1], self._num_blocks,
                PADDED_BLOCKS=self._padded_blocks,
            )
            _max_rows_kernel[(1,)](
                outv1_rm[:1], self._row_max0_dev1[:1],
                self._global_max1[:1],
            )
            temp1, seeds1, minp1, exp1, pos1, _ = self._input_views(
                self._in_gpu1
            )
            _exact_ze_target_argmax_kernel[(1, self._num_blocks)](
                self._local_argmax1[:1], self._local_argmax1.stride(0),
                self._local_max1[:1], self._local_max1.stride(0),
                self._logits1[:1], self._logits1.stride(0),
                exp1[:1], temp1[:1], seeds1[:1], pos1[:1],
                None, None,
                self.half, vocab_offset=self.half,
                BLOCK_SIZE=_BLOCK_SIZE,
                USE_FP64=use_fp64,
                APPLY_TEMPERATURE=True,
                HAS_MIN_P=False,
            )
            _exact_ze_target_argmax_kernel[(1, self._num_blocks)](
                self._local_argmax1[:1], self._local_argmax1.stride(0),
                self._local_max1[:1], self._local_max1.stride(0),
                self._logits1[:1], self._logits1.stride(0),
                exp1[:1], temp1[:1], seeds1[:1], pos1[:1],
                minp1[:1], self._global_max1[:1],
                self.half, vocab_offset=self.half,
                BLOCK_SIZE=_BLOCK_SIZE,
                USE_FP64=use_fp64,
                APPLY_TEMPERATURE=True,
                HAS_MIN_P=True,
            )
            _reduce_half_best_kernel[(1,)](
                self._local_max1[:1], self._local_max1.stride(0),
                self._local_argmax1[:1], self._local_argmax1.stride(0),
                outv1_val[:1], outv1_idx[:1],
                self._num_blocks,
                PADDED_BLOCKS=self._padded_blocks,
            )
            if self._can_use_v2(use_fp64):
                lib = _load_or_build_lib()
                st1 = self.stream1.cuda_stream
                _, _, _, _, _, hidden1 = self._input_views(self._in_gpu1)
                rm1_i32, key1_u64 = self._v2_dev1_views(self._in_gpu1)
                self._row_max0_dev1_i32[:1].fill_(-2139095041)
                if self._mask_ok:
                    self._mask1[: min(5, self.max_rows)].fill_(-1)
                for wm in (1, 2, 3, 5):
                    if wm > self.max_rows:
                        continue
                    rm1_i32[:wm].fill_(-2139095041)
                    key1_u64[:wm].zero_()
                    self._gemv_out(hidden1[:wm], self.hi, self._logits1[:wm])
                    self._gemv_rowmax_out(
                        hidden1[:wm], self.hi, self._logits1[:wm], rm1_i32
                    )
                    self._gemv_ze_argmax_out(
                        hidden1[:wm],
                        self.hi,
                        exp1,
                        temp1,
                        seeds1,
                        pos1,
                        key1_u64,
                        self.half,
                    )
                    if self._mask_ok and self._masked_df12_enabled:
                        self._gemv_rowmax_out(
                            hidden1[:wm],
                            self.hi,
                            self._logits1[:wm],
                            rm1_i32,
                            mask_words=self._mask1[:wm],
                            mask_stride=self._mask_words_hi,
                        )
                        self._gemv_ze_argmax_out(
                            hidden1[:wm],
                            self.hi,
                            exp1,
                            temp1,
                            seeds1,
                            pos1,
                            key1_u64,
                            self.half,
                            mask_words=self._mask1[:wm],
                            mask_stride=self._mask_words_hi,
                        )
                if self._mask_ok:
                    lib.sm86_apply_mask_rowmax_i32(
                        ctypes.c_void_p(self._logits1[:1].data_ptr()),
                        self._logits1.stride(0),
                        ctypes.c_void_p(self._mask1[:1].data_ptr()),
                        self._mask_words_hi,
                        ctypes.c_void_p(rm1_i32.data_ptr()),
                        1, self.half, ctypes.c_void_p(st1),
                    )
                lib.sm86_ze_argmax_from_logits(
                    ctypes.c_void_p(self._logits1[:1].data_ptr()),
                    self._logits1.stride(0),
                    ctypes.c_void_p(exp1.data_ptr()),
                    ctypes.c_void_p(temp1.data_ptr()),
                    ctypes.c_void_p(seeds1.data_ptr()),
                    ctypes.c_void_p(pos1.data_ptr()),
                    ctypes.c_void_p(minp1.data_ptr()),
                    ctypes.c_void_p(rm1_i32.data_ptr()),
                    ctypes.c_void_p(self._row_max0_dev1_i32.data_ptr()),
                    ctypes.c_void_p(0), 0,
                    ctypes.c_void_p(key1_u64.data_ptr()),
                    1, self.half, self.half, 1, ctypes.c_void_p(st1),
                )
        torch.cuda.set_stream(cur0)
        cur0.synchronize()
        self.stream1.synchronize()

    def _input_views(self, buf: torch.Tensor):
        mreq = max(self.max_num_reqs, self.max_rows)
        temp = buf[
            self._off_temp:self._off_temp + mreq * 4].view(torch.float32)
        seeds = buf[
            self._off_seeds:self._off_seeds + mreq * 8].view(torch.int64)
        minp = buf[
            self._off_minp:self._off_minp + mreq * 4].view(torch.float32)
        exp = buf[
            self._off_exp:self._off_exp + self.max_rows * 4].view(torch.int32)
        pos = buf[
            self._off_pos:self._off_pos + self.max_rows * 4].view(torch.int32)
        hidden = buf[
            self._off_hidden:self._off_hidden + self.max_rows * self.K * 2
        ].view(torch.bfloat16).view(self.max_rows, self.K)
        return temp, seeds, minp, exp, pos, hidden

    def _v2_dev1_views(self, buf: torch.Tensor):
        rm = buf[
            self._off_rm_init:self._off_rm_init + self.max_rows * 4
        ].view(torch.int32)
        key = buf[
            self._off_key_init:self._off_key_init + self.max_rows * 8
        ].view(torch.int64)
        return rm, key

    def _output_views(self, buf: torch.Tensor):
        val = buf[:self.max_rows * self._val_bytes].view(self._val_dtype)
        idx = buf[
            self._off_idx:self._off_idx + self.max_rows * 4].view(torch.int32)
        rm = buf[self._off_rm:self._off_rm + self.max_rows * 4].view(
            torch.float32)
        return val, idx, rm

    def _gemv_out(self, x2d: torch.Tensor, df12: DF12Weight,
                  out: torch.Tensor) -> None:
        lib = _load_or_build_lib()
        m, n = x2d.shape[0], out.shape[1]
        assert df12.K % 16 == 0
        stream = torch.cuda.current_stream(x2d.device).cuda_stream
        lib.sm86_df12_gemv(
            ctypes.c_void_p(x2d.data_ptr()),
            ctypes.c_void_p(df12.sm_u8.data_ptr()),
            ctypes.c_void_p(df12.exp_nib.data_ptr()),
            ctypes.c_void_p(df12.exp_lut.data_ptr()),
            ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
            ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
            ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(m),
            ctypes.c_int(n),
            ctypes.c_int(df12.K),
            ctypes.c_int(df12.exp_base),
            ctypes.c_void_p(stream),
        )

    def _gemv_rowmax_out(
        self,
        x2d: torch.Tensor,
        df12: DF12Weight,
        out: torch.Tensor,
        row_max_i32: torch.Tensor,
        mask_words: torch.Tensor | None = None,
        mask_stride: int = 0,
    ) -> None:
        lib = _load_or_build_lib()
        m, n = x2d.shape[0], out.shape[1]
        assert df12.K % 16 == 0
        stream = torch.cuda.current_stream(x2d.device).cuda_stream
        if mask_words is not None:
            assert mask_words.is_contiguous() and mask_stride > 0
            rc = lib.sm86_df12_gemv_rowmax_masked(
                ctypes.c_void_p(x2d.data_ptr()),
                ctypes.c_void_p(df12.sm_u8.data_ptr()),
                ctypes.c_void_p(df12.exp_nib.data_ptr()),
                ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
                ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
                ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(row_max_i32.data_ptr()),
                ctypes.c_void_p(mask_words.data_ptr()),
                ctypes.c_int(mask_stride),
                ctypes.c_int(m),
                ctypes.c_int(n),
                ctypes.c_int(df12.K),
                ctypes.c_int(df12.exp_base),
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(
                    f"sm86_df12_gemv_rowmax_masked failed (rc={rc})"
                )
            return
        rc = lib.sm86_df12_gemv_rowmax(
            ctypes.c_void_p(x2d.data_ptr()),
            ctypes.c_void_p(df12.sm_u8.data_ptr()),
            ctypes.c_void_p(df12.exp_nib.data_ptr()),
            ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
            ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
            ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(row_max_i32.data_ptr()),
            ctypes.c_int(m),
            ctypes.c_int(n),
            ctypes.c_int(df12.K),
            ctypes.c_int(df12.exp_base),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"sm86_df12_gemv_rowmax failed (rc={rc})")

    def _gemv_ze_argmax_out(
        self,
        x2d: torch.Tensor,
        df12: DF12Weight,
        exp_idx: torch.Tensor,
        temp: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        best_key_u64: torch.Tensor,
        vocab_offset: int,
        mask_words: torch.Tensor | None = None,
        mask_stride: int = 0,
    ) -> None:
        lib = _load_or_build_lib()
        m = x2d.shape[0]
        assert df12.K % 16 == 0
        stream = torch.cuda.current_stream(x2d.device).cuda_stream
        if mask_words is not None:
            assert mask_words.is_contiguous() and mask_stride > 0
            rc = lib.sm86_df12_gemv_ze_argmax_masked(
                ctypes.c_void_p(x2d.data_ptr()),
                ctypes.c_void_p(df12.sm_u8.data_ptr()),
                ctypes.c_void_p(df12.exp_nib.data_ptr()),
                ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
                ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
                ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
                ctypes.c_void_p(exp_idx.data_ptr()),
                ctypes.c_void_p(temp.data_ptr()),
                ctypes.c_void_p(seeds.data_ptr()),
                ctypes.c_void_p(pos.data_ptr()),
                ctypes.c_void_p(best_key_u64.data_ptr()),
                ctypes.c_void_p(mask_words.data_ptr()),
                ctypes.c_int(mask_stride),
                ctypes.c_int(m),
                ctypes.c_int(df12.N),
                ctypes.c_int(df12.K),
                ctypes.c_int(df12.exp_base),
                ctypes.c_uint32(vocab_offset),
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(
                    f"sm86_df12_gemv_ze_argmax_masked failed (rc={rc})"
                )
            return
        rc = lib.sm86_df12_gemv_ze_argmax(
            ctypes.c_void_p(x2d.data_ptr()),
            ctypes.c_void_p(df12.sm_u8.data_ptr()),
            ctypes.c_void_p(df12.exp_nib.data_ptr()),
            ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
            ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
            ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
            ctypes.c_void_p(exp_idx.data_ptr()),
            ctypes.c_void_p(temp.data_ptr()),
            ctypes.c_void_p(seeds.data_ptr()),
            ctypes.c_void_p(pos.data_ptr()),
            ctypes.c_void_p(best_key_u64.data_ptr()),
            ctypes.c_int(m),
            ctypes.c_int(df12.N),
            ctypes.c_int(df12.K),
            ctypes.c_int(df12.exp_base),
            ctypes.c_uint32(vocab_offset),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"sm86_df12_gemv_ze_argmax failed (rc={rc})")

    def draft_linear(self, hidden_states: torch.Tensor,
                     n_rows: int | None = None) -> torch.Tensor:
        """Capped draft path: keep on GPU0 when the cap fits the low half."""
        if n_rows is None or n_rows <= self.half:
            return df12_linear(hidden_states, self.lo, n_rows=n_rows)
        return self.forward_full(hidden_states)[..., :n_rows]

    def forward_full(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Full-vocab BF16 logits on GPU0 from concurrent half GEMVs."""
        x2d = hidden_states.reshape(-1, self.K).contiguous()
        m = x2d.shape[0]
        if m == 0:
            return x2d.new_empty(*hidden_states.shape[:-1], 2 * self.half)
        cur0 = torch.cuda.current_stream(self.dev0)
        ev_hidden, ev_hi = self._fwd_ev_ring[self._fwd_ev_slot]
        self._fwd_ev_slot = (self._fwd_ev_slot + 1) & 3
        ev_hidden.record(cur0)
        with torch.accelerator.device_index(self.dev1.index), torch.cuda.stream(
            self.stream1
        ):
            self.stream1.wait_event(ev_hidden)
            if m <= self.max_rows:
                x1 = self._hidden1[:m]
                logits1 = self._logits1[:m]
            else:
                x1 = torch.empty((m, self.K), dtype=torch.bfloat16,
                                 device=self.dev1)
                logits1 = torch.empty((m, self.half), dtype=torch.bfloat16,
                                      device=self.dev1)
            self._copier.g0_to_g1(
                "full_hidden", x2d, x1, cur0, self.stream1
            )
            self._gemv_out(x1, self.hi, logits1)
            ev_hi.record(self.stream1)
        lo_out = df12_linear(x2d, self.lo)
        cur0.wait_event(ev_hi)
        if m <= self.max_rows:
            hi0 = self._logits0b[:m]
        else:
            hi0 = torch.empty((m, self.half), dtype=torch.bfloat16,
                              device=self.dev0)
        self._copier.g1_to_g0(
            "full_logits", logits1, hi0, self.stream1, cur0
        )
        torch.cuda.set_stream(cur0)
        return torch.cat([lo_out, hi0], dim=-1).reshape(
            *hidden_states.shape[:-1], 2 * self.half)

    def _top_k_split_chunk(
        self, x2d: torch.Tensor, k: int, n: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split-head top-k for n <= max_rows rows (shared per-chunk core)."""
        from vllm.model_executor.layers.logits_processor import _topk

        cur0 = torch.cuda.current_stream(self.dev0)
        if self._cand_done_ev is not None:
            cur0.wait_event(self._cand_done_ev)
        ev_in = torch.cuda.Event()
        ev_out = torch.cuda.Event()

        self._cand_hidden_host[:n].copy_(x2d[:n], non_blocking=True)
        ev_in.record(cur0)

        with torch.accelerator.device_index(self.dev1.index), torch.cuda.stream(
            self.stream1
        ):
            if self._cand_prev_read_ev is not None:
                self.stream1.wait_event(self._cand_prev_read_ev)
            self.stream1.wait_event(ev_in)
            self._cand_hidden1[:n].copy_(
                self._cand_hidden_host[:n], non_blocking=True
            )
            self._gemv_out(
                self._cand_hidden1[:n], self.hi, self._cand_logits1[:n]
            )
            hi_vals, hi_ids = _topk(self._cand_logits1[:n], k)
            self._cand_hi_vals_host[:n, :k].copy_(hi_vals, non_blocking=True)
            self._cand_hi_ids_host[:n, :k].copy_(
                hi_ids.to(torch.int64), non_blocking=True
            )
            ev_out.record(self.stream1)
            self._cand_done_ev = ev_out
        torch.cuda.set_stream(cur0)

        self._gemv_out(x2d[:n], self.lo, self._cand_logits0[:n])
        lo_vals, lo_ids = _topk(self._cand_logits0[:n], k)

        cur0.wait_event(ev_out)
        self._cand_hi_vals0[:n, :k].copy_(
            self._cand_hi_vals_host[:n, :k], non_blocking=True
        )
        self._cand_hi_ids0[:n, :k].copy_(
            self._cand_hi_ids_host[:n, :k], non_blocking=True
        )
        self._cand_prev_read_ev = torch.cuda.Event()
        self._cand_prev_read_ev.record(cur0)

        vals = torch.cat(
            [lo_vals.float(), self._cand_hi_vals0[:n, :k].float()], dim=-1
        )
        # flashinfer radix top-k returns INT32 indices; the hi staging
        # buffers are int64, so widen lo_ids before cat.
        ids = torch.cat(
            [
                lo_ids.to(torch.int64),
                self._cand_hi_ids0[:n, :k] + self.half,
            ],
            dim=-1,
        )
        sel_vals, sel = torch.topk(
            vals, k, dim=-1, largest=True, sorted=True
        )
        ids = ids.gather(-1, sel)
        return ids.contiguous(), sel_vals.contiguous()

    def _ensure_cand_buffers(self, k: int) -> None:
        """Lazily grow the split-head top-k candidate staging buffers."""
        if k <= self._k_cap:
            return
        if self._k_cap > 0:
            # Wait for in-flight async copies that still reference the current
            # staging tensors before replacing them with larger ones.
            cur0 = torch.cuda.current_stream(self.dev0)
            if self._cand_done_ev is not None:
                cur0.wait_event(self._cand_done_ev)
            if self._cand_prev_read_ev is not None:
                self.stream1.wait_event(self._cand_prev_read_ev)
            cur0.synchronize()
            self.stream1.synchronize()
        cap = max(64, 1 << (k - 1).bit_length())
        self._cand_hidden_host = torch.empty(
            (self.max_rows, self.K), dtype=torch.bfloat16,
            pin_memory=True)
        self._cand_hidden1 = torch.empty(
            (self.max_rows, self.K), dtype=torch.bfloat16,
            device=self.dev1)
        self._cand_logits0 = torch.empty(
            (self.max_rows, self.half), dtype=torch.bfloat16,
            device=self.dev0)
        self._cand_logits1 = torch.empty(
            (self.max_rows, self.half), dtype=torch.bfloat16,
            device=self.dev1)
        self._cand_hi_vals_host = torch.empty(
            (self.max_rows, cap), dtype=torch.bfloat16,
            pin_memory=True)
        self._cand_hi_ids_host = torch.empty(
            (self.max_rows, cap), dtype=torch.int64,
            pin_memory=True)
        self._cand_hi_vals0 = torch.empty(
            (self.max_rows, cap), dtype=torch.bfloat16,
            device=self.dev0)
        self._cand_hi_ids0 = torch.empty(
            (self.max_rows, cap), dtype=torch.int64,
            device=self.dev0)
        self._k_cap = cap

    def top_k_tokens(
        self,
        hidden_states: torch.Tensor,
        k: int,
        scale: float = 1.0,
        soft_cap: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Concurrent half-vocab top-k over the split DF12 head.

        The hi half runs on GPU1 while the lo half computes on GPU0, and
        the two k-best lists are merged on GPU0. Selection is on unscaled
        bf16 logits, matching LogitsProcessor.get_top_k_tokens.
        Rows beyond max_rows are chunked through the same pipeline; merging
        per-chunk top-ks (k each) is lossless for the final top-k.
        """
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if scale <= 0.0 and scale != 1.0:
            raise ValueError(
                "The split-head top-k reduction is not supported for "
                "non-positive logit scaling factors."
            )
        x2d = hidden_states.reshape(-1, self.K)
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        x2d = x2d.contiguous()
        m = x2d.shape[0]
        if m == 0:
            shape = (*hidden_states.shape[:-1], k)
            return (
                torch.empty(shape, dtype=torch.int64, device=self.dev0),
                torch.empty(shape, dtype=torch.float32, device=self.dev0),
            )
        self._ensure_cand_buffers(k)
        if m <= self.max_rows:
            ids, values = self._top_k_split_chunk(x2d, k, m)
        else:
            chunk_ids = []
            chunk_vals = []
            for start in range(0, m, self.max_rows):
                n = min(self.max_rows, m - start)
                c_ids, c_vals = self._top_k_split_chunk(
                    x2d[start:start + n], k, n
                )
                chunk_ids.append(c_ids)
                chunk_vals.append(c_vals)
            # Chunks partition rows, so each per-chunk result is final
            # for its rows; merge vertically.
            ids = torch.cat(chunk_ids, dim=0)
            values = torch.cat(chunk_vals, dim=0)
        if scale != 1.0:
            values = values * scale
        if soft_cap is not None:
            values = torch.tanh(values / soft_cap) * soft_cap
        return ids.contiguous(), values.contiguous()

    def _copy_forced_tokens_async(
        self, forced_tokens: np.ndarray, m: int
    ) -> None:
        """Copy forced token IDs onto GPU0 using pinned non_blocking H2D."""
        slot = self._forced_tok_slot
        self._forced_tok_slot = (slot + 1) % self._forced_tok_ring
        if self._forced_tok_used[slot] and not self._forced_tok_ev[slot].query():
            self._forced_tok_ev[slot].synchronize()
        self._forced_tok_used[slot] = True
        buf = self._forced_tok_host[slot][:m]
        buf.numpy()[:] = forced_tokens
        self._forced_out_tok[:m].copy_(buf, non_blocking=True)
        self._forced_tok_ev[slot].record(torch.cuda.current_stream(self.dev0))

    def exact_ze_argmax(
        self,
        hidden_states: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        min_p: torch.Tensor | None,
        has_min_p: bool,
        use_fp64: bool,
        grammar_mask: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gumbel-max argmax over the full vocab across two GPUs.

        Returns (best_tok [M] int64, best_val [M]) on GPU0. Packed staging
        keeps the steady-state cross-device exchange to one input transfer,
        one optional row_max transfer, and one output transfer.

        When `grammar_mask` is provided and `VLLM_SPLIT_LM_HEAD_FORCED_SKIP=1`,
        rows whose bitmask permits exactly one token bypass the 262K DF12
        LM-head GEMV and GPU1 PCIe transfer completely (100% bit-exact for
        `best_tok`; `best_val` is set to `0.0` on forced-skipped rows since
        `_exact_ze_verify_kernel` selects block 0 unconditionally), and
        unconstrained half-masks skip H2D upload and masking launches.
        """
        m = hidden_states.shape[0]
        assert 0 < m <= self.max_rows
        assert hidden_states.dtype == torch.bfloat16
        assert hidden_states.shape[1] == self.K

        if grammar_mask is not None:
            if (
                not self._mask_ok
                or grammar_mask.shape != (m, self._mask_words_total)
            ):
                raise ValueError("grammar_mask shape unsupported")
            if self._forced_skip_enabled:
                forced_tokens, unforced_rows = analyze_grammar_logit_mask(
                    grammar_mask, 2 * self.half
                )
                if len(unforced_rows) == 0:
                    # Every row is deterministically forced -> skip 262K LM-head!
                    self._copy_forced_tokens_async(forced_tokens, m)
                    self._forced_out_val[:m].zero_()
                    return self._forced_out_tok[:m], self._forced_out_val[:m]
                if len(unforced_rows) == 1 and m > 1:
                    # SM86 DF12 GEMV has a faster m=1 kernel (~1.64ms vs ~2.08ms
                    # for m=2..4). Slice the single unforced row with zero GPU
                    # allocations; for >=2 unforced rows, m=2..4 are bandwidth-
                    # tied so compacting adds dispatch overhead for zero gain.
                    r = unforced_rows[0]
                    tok_u, val_u = self._exact_ze_argmax_core(
                        hidden_states[r : r + 1],
                        expanded_idx_mapping[r : r + 1],
                        temperature,
                        seeds,
                        pos[r : r + 1],
                        min_p,
                        has_min_p,
                        use_fp64,
                        grammar_mask=grammar_mask[r : r + 1],
                    )
                    self._copy_forced_tokens_async(forced_tokens, m)
                    self._forced_out_val[:m].zero_()
                    self._forced_out_tok[r : r + 1].copy_(tok_u)
                    self._forced_out_val[r : r + 1].copy_(val_u)
                    return self._forced_out_tok[:m], self._forced_out_val[:m]

        return self._exact_ze_argmax_core(
            hidden_states,
            expanded_idx_mapping,
            temperature,
            seeds,
            pos,
            min_p,
            has_min_p,
            use_fp64,
            grammar_mask=grammar_mask,
        )

    def _can_use_v2(self, use_fp64: bool) -> bool:
        """True iff V2 fused CUDA kernels are enabled and bit-exact for this head."""
        if (
            not self._v2_enabled
            or use_fp64
            or self._val_dtype != torch.float32
            or self.lo.exp_base < 0
            or self.hi.exp_base < 0
            or self.K % 16 != 0
        ):
            return False
        # v3_rowmax / v3_ze_argmax use 32-lane/row reduction, matching
        # sm86_df12_gemv (v3_1r / 2r_cs) bit-for-bit on production shapes;
        # avoid 16-lane v3_hw and 64-lane v3_2wpr small-shape regimes.
        if self.half <= 1024 and self.K >= 2048:
            return False
        return not (self.K <= 1024 and (self.K & 255) == 0)

    def _exact_ze_argmax_core(
        self,
        hidden_states: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        min_p: torch.Tensor | None,
        has_min_p: bool,
        use_fp64: bool,
        grammar_mask: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._can_use_v2(use_fp64):
            return self._exact_ze_argmax_core_v2(
                hidden_states,
                expanded_idx_mapping,
                temperature,
                seeds,
                pos,
                min_p,
                has_min_p,
                grammar_mask=grammar_mask,
            )
        return self._exact_ze_argmax_core_legacy(
            hidden_states,
            expanded_idx_mapping,
            temperature,
            seeds,
            pos,
            min_p,
            has_min_p,
            use_fp64,
            grammar_mask=grammar_mask,
        )

    def _exact_ze_argmax_core_v2(
        self,
        hidden_states: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        min_p: torch.Tensor | None,
        has_min_p: bool,
        grammar_mask: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """W10-17 zero-waste fused pipeline (bit-exact to legacy Triton path):
        - 1-launch input packing + GPU0/GPU1 accumulator init
        - Early GPU1 stream1 dispatch ahead of GPU0 GEMV
        - Zero-logits-write fused DF12 GEMV + Murmur3 Gumbel argmax (non-min_p)
        - Fused DF12 GEMV + ordered-int32 row_max & 1-pass min_p argmax
        """
        lib = _load_or_build_lib()
        m = hidden_states.shape[0]
        x2d = hidden_states.contiguous().view(m, self.K)
        cur0 = torch.cuda.current_stream(self.dev0)
        st0 = cur0.cuda_stream
        st1 = self.stream1.cuda_stream

        ev_input, ev_output, ev_rowmax0, ev_rowmax1 = self._v2_ev_ring[
            self._v2_ev_slot
        ]
        self._v2_ev_slot = (self._v2_ev_slot + 1) & 3

        temp_c = (
            temperature
            if temperature.dtype == torch.float32
            else temperature.to(torch.float32)
        ).contiguous()
        seeds_c = (
            seeds if seeds.dtype == torch.int64 else seeds.to(torch.int64)
        ).contiguous()
        temp_len = temp_c.numel()
        seeds_len = seeds_c.numel()
        mreq = max(self.max_num_reqs, self.max_rows)
        minp_ptr = 0
        minp_len = 0
        if has_min_p:
            assert min_p is not None
            minp_c = (
                min_p if min_p.dtype == torch.float32 else min_p.to(torch.float32)
            ).contiguous()
            minp_ptr = minp_c.data_ptr()
            minp_len = minp_c.numel()
        if temp_len > mreq or seeds_len > mreq or minp_len > mreq:
            raise ValueError(
                f"sampling buffer length exceeds staging capacity {mreq}: "
                f"temp={temp_len}, seeds={seeds_len}, min_p={minp_len}"
            )
        exp_c = expanded_idx_mapping[:m].contiguous()
        pos_c = pos[:m].contiguous()
        exp_is_i64 = 1 if exp_c.dtype == torch.int64 else 0
        pos_is_i64 = 1 if pos_c.dtype == torch.int64 else 0
        if exp_c.dtype not in (torch.int32, torch.int64):
            exp_c = exp_c.to(torch.int32)
            exp_is_i64 = 0
        if pos_c.dtype not in (torch.int32, torch.int64):
            pos_c = pos_c.to(torch.int32)
            pos_is_i64 = 0

        rc = lib.sm86_split_pack_inputs(
            ctypes.c_void_p(temp_c.data_ptr()),
            temp_len,
            ctypes.c_void_p(seeds_c.data_ptr()),
            seeds_len,
            ctypes.c_void_p(minp_ptr),
            minp_len,
            ctypes.c_void_p(exp_c.data_ptr()),
            exp_is_i64,
            ctypes.c_void_p(pos_c.data_ptr()),
            pos_is_i64,
            ctypes.c_void_p(x2d.data_ptr()),
            m,
            self.K,
            ctypes.c_void_p(self._in_gpu0.data_ptr()),
            self._off_temp,
            self._off_seeds,
            self._off_minp,
            self._off_exp,
            self._off_pos,
            self._off_rm_init,
            self._off_key_init,
            self._off_hidden,
            ctypes.c_void_p(self._row_max0_i32.data_ptr()),
            ctypes.c_void_p(self._best_key0_u64.data_ptr()),
            ctypes.c_void_p(st0),
        )
        if rc != 0:
            raise RuntimeError(f"sm86_split_pack_inputs failed (rc={rc})")

        need_lo_mask = False
        need_hi_mask = False
        lo_all_zero = False
        hi_all_zero = False
        use_masked_lo = False
        use_masked_hi = False
        mask_slot = -1
        if grammar_mask is not None:
            lo_mask = grammar_mask[:, : self._mask_words_lo]
            hi_mask = grammar_mask[:, self._mask_words_lo :]
            if self._forced_skip_enabled:
                need_lo_mask = not _is_half_mask_unconstrained(lo_mask)
                need_hi_mask = not _is_half_mask_unconstrained(hi_mask)
            else:
                need_lo_mask = True
                need_hi_mask = True
            if self._masked_df12_enabled:
                # For each masked half, compute batch-union words in L1 cache:
                # - all-zero union -> skip the entire half + PCIe transfer.
                # - with W10-40 masked v3_2r enabled, always stay on the fused
                #   masked kernel (zero logits HBM write); when rolled back via
                #   VLLM_SM86_DF12_MASKED_2R=0, fall back to unfused 2r at
                #   m >= 5 when >=65% of 32-token blocks are fully open.
                if need_lo_mask:
                    lo_or = np.bitwise_or.reduce(lo_mask, axis=0)
                    lo_all_zero = not bool(lo_or.any())
                    if not lo_all_zero:
                        use_masked_lo = (
                            self._masked_df12_2r_enabled
                            or m < 5
                            or (
                                int(np.count_nonzero(~lo_or == 0)) * 100
                                < lo_or.size * 65
                            )
                        )
                if need_hi_mask:
                    hi_or = np.bitwise_or.reduce(hi_mask, axis=0)
                    hi_all_zero = not bool(hi_or.any())
                    if not hi_all_zero:
                        use_masked_hi = (
                            self._masked_df12_2r_enabled
                            or m < 5
                            or (
                                int(np.count_nonzero(~hi_or == 0)) * 100
                                < hi_or.size * 65
                            )
                        )
            upload_lo = need_lo_mask and not lo_all_zero
            upload_hi = need_hi_mask and not hi_all_zero
            if upload_lo or upload_hi:
                mask_slot = self._mask_slot
                self._mask_slot = (mask_slot + 1) % 4
                if upload_hi:
                    if self._mask_slot_used1[mask_slot]:
                        self._mask_ev1[mask_slot].synchronize()
                    self._mask_slot_used1[mask_slot] = True
                    self._mask_host1[mask_slot][:m].numpy()[:] = hi_mask
                if upload_lo:
                    if self._mask_slot_used0[mask_slot]:
                        self._mask_ev0[mask_slot].synchronize()
                    self._mask_slot_used0[mask_slot] = True
                    self._mask_host0[mask_slot][:m].numpy()[:] = lo_mask
                    self._mask0[:m].copy_(
                        self._mask_host0[mask_slot][:m], non_blocking=True
                    )
                    self._mask_ev0[mask_slot].record(cur0)

        tot_in = self._off_hidden + m * self.K * 2
        if not hi_all_zero:
            self._in_host[:tot_in].copy_(
                self._in_gpu0[:tot_in], non_blocking=True
            )
            ev_input.record(cur0)

        temp0, seeds0, minp0, exp0, pos0, _ = self._input_views(self._in_gpu0)
        temp1, seeds1, minp1, exp1, pos1, hidden1 = self._input_views(
            self._in_gpu1
        )
        rm1_i32, key1_u64 = self._v2_dev1_views(self._in_gpu1)

        if not has_min_p:
            # Dispatch GPU1 FIRST so PCIe x1 H2D + hi GEMV starts immediately.
            if not hi_all_zero:
                with torch.accelerator.device_index(
                    self.dev1.index
                ), torch.cuda.stream(self.stream1):
                    self.stream1.wait_event(ev_input)
                    self._in_gpu1[:tot_in].copy_(
                        self._in_host[:tot_in], non_blocking=True
                    )
                    if not need_hi_mask:
                        self._gemv_ze_argmax_out(
                            hidden1[:m],
                            self.hi,
                            exp1,
                            temp1,
                            seeds1,
                            pos1,
                            key1_u64,
                            self.half,
                        )
                    elif use_masked_hi:
                        self._mask1[:m].copy_(
                            self._mask_host1[mask_slot][:m], non_blocking=True
                        )
                        self._mask_ev1[mask_slot].record(self.stream1)
                        self._gemv_ze_argmax_out(
                            hidden1[:m],
                            self.hi,
                            exp1,
                            temp1,
                            seeds1,
                            pos1,
                            key1_u64,
                            self.half,
                            mask_words=self._mask1[:m],
                            mask_stride=self._mask_words_hi,
                        )
                    else:
                        self._mask1[:m].copy_(
                            self._mask_host1[mask_slot][:m], non_blocking=True
                        )
                        self._mask_ev1[mask_slot].record(self.stream1)
                        self._gemv_out(hidden1[:m], self.hi, self._logits1[:m])
                        rc = lib.sm86_ze_argmax_from_logits(
                            ctypes.c_void_p(self._logits1[:m].data_ptr()),
                            self._logits1.stride(0),
                            ctypes.c_void_p(exp1.data_ptr()),
                            ctypes.c_void_p(temp1.data_ptr()),
                            ctypes.c_void_p(seeds1.data_ptr()),
                            ctypes.c_void_p(pos1.data_ptr()),
                            ctypes.c_void_p(0),
                            ctypes.c_void_p(0),
                            ctypes.c_void_p(0),
                            ctypes.c_void_p(self._mask1[:m].data_ptr()),
                            self._mask_words_hi,
                            ctypes.c_void_p(key1_u64.data_ptr()),
                            m,
                            self.half,
                            self.half,
                            0,
                            ctypes.c_void_p(st1),
                        )
                        if rc != 0:
                            raise RuntimeError(
                                "sm86_ze_argmax_from_logits(hi) failed "
                                f"(rc={rc})"
                            )
                    self._out_key_host_u64[:m].copy_(
                        key1_u64[:m], non_blocking=True
                    )
                    ev_output.record(self.stream1)
                torch.cuda.set_stream(cur0)

            if not lo_all_zero:
                if not need_lo_mask:
                    self._gemv_ze_argmax_out(
                        x2d,
                        self.lo,
                        exp0,
                        temp0,
                        seeds0,
                        pos0,
                        self._best_key0_u64,
                        0,
                    )
                elif use_masked_lo:
                    self._gemv_ze_argmax_out(
                        x2d,
                        self.lo,
                        exp0,
                        temp0,
                        seeds0,
                        pos0,
                        self._best_key0_u64,
                        0,
                        mask_words=self._mask0[:m],
                        mask_stride=self._mask_words_lo,
                    )
                else:
                    self._gemv_out(x2d, self.lo, self._logits0[:m])
                    rc = lib.sm86_ze_argmax_from_logits(
                        ctypes.c_void_p(self._logits0[:m].data_ptr()),
                        self._logits0.stride(0),
                        ctypes.c_void_p(exp0.data_ptr()),
                        ctypes.c_void_p(temp0.data_ptr()),
                        ctypes.c_void_p(seeds0.data_ptr()),
                        ctypes.c_void_p(pos0.data_ptr()),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(self._mask0[:m].data_ptr()),
                        self._mask_words_lo,
                        ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                        m,
                        self.half,
                        0,
                        0,
                        ctypes.c_void_p(st0),
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"sm86_ze_argmax_from_logits(lo) failed (rc={rc})"
                        )
        elif hi_all_zero and lo_all_zero:
            # All tokens masked across both halves: _best_key0_u64 is 0ULL.
            pass
        elif hi_all_zero:
            # GPU1 half is completely masked out -> run Phase 1 + Phase 2
            # purely on GPU0 with zero cross-GPU round-trip.
            if not need_lo_mask:
                self._gemv_rowmax_out(
                    x2d, self.lo, self._logits0[:m], self._row_max0_i32
                )
            elif use_masked_lo:
                self._gemv_rowmax_out(
                    x2d,
                    self.lo,
                    self._logits0[:m],
                    self._row_max0_i32,
                    mask_words=self._mask0[:m],
                    mask_stride=self._mask_words_lo,
                )
            else:
                self._gemv_out(x2d, self.lo, self._logits0[:m])
                rc = lib.sm86_apply_mask_rowmax_i32(
                    ctypes.c_void_p(self._logits0[:m].data_ptr()),
                    self._logits0.stride(0),
                    ctypes.c_void_p(self._mask0[:m].data_ptr()),
                    self._mask_words_lo,
                    ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                    m,
                    self.half,
                    ctypes.c_void_p(st0),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"sm86_apply_mask_rowmax_i32(lo,hi0) failed (rc={rc})"
                    )
            lo_mw_ptr = self._mask0[:m].data_ptr() if need_lo_mask else 0
            lo_mw_stride = self._mask_words_lo if need_lo_mask else 0
            rc = lib.sm86_ze_argmax_from_logits(
                ctypes.c_void_p(self._logits0[:m].data_ptr()),
                self._logits0.stride(0),
                ctypes.c_void_p(exp0.data_ptr()),
                ctypes.c_void_p(temp0.data_ptr()),
                ctypes.c_void_p(seeds0.data_ptr()),
                ctypes.c_void_p(pos0.data_ptr()),
                ctypes.c_void_p(minp0.data_ptr()),
                ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                ctypes.c_void_p(lo_mw_ptr),
                lo_mw_stride,
                ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                m,
                self.half,
                0,
                1,
                ctypes.c_void_p(st0),
            )
            if rc != 0:
                raise RuntimeError(
                    f"sm86_ze_argmax_from_logits(lo,minp,hi0) failed (rc={rc})"
                )
        elif lo_all_zero:
            # GPU0 half is completely masked out -> run Phase 1 + Phase 2
            # back-to-back on GPU1 with zero cross-GPU row_max round-trip.
            with torch.accelerator.device_index(
                self.dev1.index
            ), torch.cuda.stream(self.stream1):
                self.stream1.wait_event(ev_input)
                self._in_gpu1[:tot_in].copy_(
                    self._in_host[:tot_in], non_blocking=True
                )
                if not need_hi_mask:
                    self._gemv_rowmax_out(
                        hidden1[:m], self.hi, self._logits1[:m], rm1_i32
                    )
                elif use_masked_hi:
                    self._mask1[:m].copy_(
                        self._mask_host1[mask_slot][:m], non_blocking=True
                    )
                    self._mask_ev1[mask_slot].record(self.stream1)
                    self._gemv_rowmax_out(
                        hidden1[:m],
                        self.hi,
                        self._logits1[:m],
                        rm1_i32,
                        mask_words=self._mask1[:m],
                        mask_stride=self._mask_words_hi,
                    )
                else:
                    self._mask1[:m].copy_(
                        self._mask_host1[mask_slot][:m], non_blocking=True
                    )
                    self._mask_ev1[mask_slot].record(self.stream1)
                    self._gemv_out(hidden1[:m], self.hi, self._logits1[:m])
                    rc = lib.sm86_apply_mask_rowmax_i32(
                        ctypes.c_void_p(self._logits1[:m].data_ptr()),
                        self._logits1.stride(0),
                        ctypes.c_void_p(self._mask1[:m].data_ptr()),
                        self._mask_words_hi,
                        ctypes.c_void_p(rm1_i32.data_ptr()),
                        m,
                        self.half,
                        ctypes.c_void_p(st1),
                    )
                    if rc != 0:
                        raise RuntimeError(
                            "sm86_apply_mask_rowmax_i32(hi,lo0) failed "
                            f"(rc={rc})"
                        )
                hi_mw_ptr = self._mask1[:m].data_ptr() if need_hi_mask else 0
                hi_mw_stride = self._mask_words_hi if need_hi_mask else 0
                rc = lib.sm86_ze_argmax_from_logits(
                    ctypes.c_void_p(self._logits1[:m].data_ptr()),
                    self._logits1.stride(0),
                    ctypes.c_void_p(exp1.data_ptr()),
                    ctypes.c_void_p(temp1.data_ptr()),
                    ctypes.c_void_p(seeds1.data_ptr()),
                    ctypes.c_void_p(pos1.data_ptr()),
                    ctypes.c_void_p(minp1.data_ptr()),
                    ctypes.c_void_p(rm1_i32.data_ptr()),
                    ctypes.c_void_p(rm1_i32.data_ptr()),
                    ctypes.c_void_p(hi_mw_ptr),
                    hi_mw_stride,
                    ctypes.c_void_p(key1_u64.data_ptr()),
                    m,
                    self.half,
                    self.half,
                    1,
                    ctypes.c_void_p(st1),
                )
                if rc != 0:
                    raise RuntimeError(
                        "sm86_ze_argmax_from_logits(hi,minp,lo0) failed "
                        f"(rc={rc})"
                    )
                self._out_key_host_u64[:m].copy_(
                    key1_u64[:m], non_blocking=True
                )
                ev_output.record(self.stream1)
            torch.cuda.set_stream(cur0)
        else:
            # Phase 1 on GPU1 FIRST: H2D + hi GEMV (+ fused row_max) + D2H rm1.
            with torch.accelerator.device_index(
                self.dev1.index
            ), torch.cuda.stream(self.stream1):
                self.stream1.wait_event(ev_input)
                self._in_gpu1[:tot_in].copy_(
                    self._in_host[:tot_in], non_blocking=True
                )
                if not need_hi_mask:
                    self._gemv_rowmax_out(
                        hidden1[:m], self.hi, self._logits1[:m], rm1_i32
                    )
                elif use_masked_hi:
                    self._mask1[:m].copy_(
                        self._mask_host1[mask_slot][:m], non_blocking=True
                    )
                    self._mask_ev1[mask_slot].record(self.stream1)
                    self._gemv_rowmax_out(
                        hidden1[:m],
                        self.hi,
                        self._logits1[:m],
                        rm1_i32,
                        mask_words=self._mask1[:m],
                        mask_stride=self._mask_words_hi,
                    )
                else:
                    self._mask1[:m].copy_(
                        self._mask_host1[mask_slot][:m], non_blocking=True
                    )
                    self._mask_ev1[mask_slot].record(self.stream1)
                    self._gemv_out(hidden1[:m], self.hi, self._logits1[:m])
                    rc = lib.sm86_apply_mask_rowmax_i32(
                        ctypes.c_void_p(self._logits1[:m].data_ptr()),
                        self._logits1.stride(0),
                        ctypes.c_void_p(self._mask1[:m].data_ptr()),
                        self._mask_words_hi,
                        ctypes.c_void_p(rm1_i32.data_ptr()),
                        m,
                        self.half,
                        ctypes.c_void_p(st1),
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"sm86_apply_mask_rowmax_i32(hi) failed (rc={rc})"
                        )
                self._rm1_host_i32[:m].copy_(rm1_i32[:m], non_blocking=True)
                ev_rowmax1.record(self.stream1)
            torch.cuda.set_stream(cur0)

            # Phase 1 on GPU0: lo GEMV (+ fused row_max) + D2H rm0.
            if not need_lo_mask:
                self._gemv_rowmax_out(
                    x2d, self.lo, self._logits0[:m], self._row_max0_i32
                )
            elif use_masked_lo:
                self._gemv_rowmax_out(
                    x2d,
                    self.lo,
                    self._logits0[:m],
                    self._row_max0_i32,
                    mask_words=self._mask0[:m],
                    mask_stride=self._mask_words_lo,
                )
            else:
                self._gemv_out(x2d, self.lo, self._logits0[:m])
                rc = lib.sm86_apply_mask_rowmax_i32(
                    ctypes.c_void_p(self._logits0[:m].data_ptr()),
                    self._logits0.stride(0),
                    ctypes.c_void_p(self._mask0[:m].data_ptr()),
                    self._mask_words_lo,
                    ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                    m,
                    self.half,
                    ctypes.c_void_p(st0),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"sm86_apply_mask_rowmax_i32(lo) failed (rc={rc})"
                    )
            self._rm0_host_i32[:m].copy_(
                self._row_max0_i32[:m], non_blocking=True
            )
            ev_rowmax0.record(cur0)

            # Phase 2 on GPU1 FIRST: H2D rm0 + fused min_p argmax + D2H key1.
            hi_mw_ptr = self._mask1[:m].data_ptr() if need_hi_mask else 0
            hi_mw_stride = self._mask_words_hi if need_hi_mask else 0
            with torch.accelerator.device_index(
                self.dev1.index
            ), torch.cuda.stream(self.stream1):
                self.stream1.wait_event(ev_rowmax0)
                self._row_max0_dev1_i32[:m].copy_(
                    self._rm0_host_i32[:m], non_blocking=True
                )
                rc = lib.sm86_ze_argmax_from_logits(
                    ctypes.c_void_p(self._logits1[:m].data_ptr()),
                    self._logits1.stride(0),
                    ctypes.c_void_p(exp1.data_ptr()),
                    ctypes.c_void_p(temp1.data_ptr()),
                    ctypes.c_void_p(seeds1.data_ptr()),
                    ctypes.c_void_p(pos1.data_ptr()),
                    ctypes.c_void_p(minp1.data_ptr()),
                    ctypes.c_void_p(rm1_i32.data_ptr()),
                    ctypes.c_void_p(self._row_max0_dev1_i32.data_ptr()),
                    ctypes.c_void_p(hi_mw_ptr),
                    hi_mw_stride,
                    ctypes.c_void_p(key1_u64.data_ptr()),
                    m,
                    self.half,
                    self.half,
                    1,
                    ctypes.c_void_p(st1),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"sm86_ze_argmax_from_logits(hi,minp) failed (rc={rc})"
                    )
                self._out_key_host_u64[:m].copy_(
                    key1_u64[:m], non_blocking=True
                )
                ev_output.record(self.stream1)
            torch.cuda.set_stream(cur0)

            # Phase 2 on GPU0: H2D rm1 + fused min_p argmax.
            lo_mw_ptr = self._mask0[:m].data_ptr() if need_lo_mask else 0
            lo_mw_stride = self._mask_words_lo if need_lo_mask else 0
            cur0.wait_event(ev_rowmax1)
            self._row_max1_dev0_i32[:m].copy_(
                self._rm1_host_i32[:m], non_blocking=True
            )
            rc = lib.sm86_ze_argmax_from_logits(
                ctypes.c_void_p(self._logits0[:m].data_ptr()),
                self._logits0.stride(0),
                ctypes.c_void_p(exp0.data_ptr()),
                ctypes.c_void_p(temp0.data_ptr()),
                ctypes.c_void_p(seeds0.data_ptr()),
                ctypes.c_void_p(pos0.data_ptr()),
                ctypes.c_void_p(minp0.data_ptr()),
                ctypes.c_void_p(self._row_max0_i32.data_ptr()),
                ctypes.c_void_p(self._row_max1_dev0_i32.data_ptr()),
                ctypes.c_void_p(lo_mw_ptr),
                lo_mw_stride,
                ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                m,
                self.half,
                0,
                1,
                ctypes.c_void_p(st0),
            )
            if rc != 0:
                raise RuntimeError(
                    f"sm86_ze_argmax_from_logits(lo,minp) failed (rc={rc})"
                )

        if hi_all_zero:
            rc = lib.sm86_combine_split_keys(
                ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                ctypes.c_void_p(self._best_tok0.data_ptr()),
                ctypes.c_void_p(self._best_val0.data_ptr()),
                m,
                ctypes.c_void_p(st0),
            )
        else:
            cur0.wait_event(ev_output)
            self._best_key1_dev0_u64[:m].copy_(
                self._out_key_host_u64[:m], non_blocking=True
            )
            rc = lib.sm86_combine_split_keys(
                ctypes.c_void_p(self._best_key0_u64.data_ptr()),
                ctypes.c_void_p(self._best_key1_dev0_u64.data_ptr()),
                ctypes.c_void_p(self._best_tok0.data_ptr()),
                ctypes.c_void_p(self._best_val0.data_ptr()),
                m,
                ctypes.c_void_p(st0),
            )
        if rc != 0:
            raise RuntimeError(f"sm86_combine_split_keys failed (rc={rc})")
        return self._best_tok0[:m], self._best_val0[:m]

    def _exact_ze_argmax_core_legacy(
        self,
        hidden_states: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        min_p: torch.Tensor | None,
        has_min_p: bool,
        use_fp64: bool,
        grammar_mask: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = hidden_states.shape[0]
        x2d = hidden_states.contiguous().view(m, self.K)
        cur0 = torch.cuda.current_stream(self.dev0)
        ev_input = torch.cuda.Event()
        ev_rowmax0 = torch.cuda.Event()
        ev_rowmax1 = torch.cuda.Event()
        ev_output = torch.cuda.Event()

        temp0, seeds0, minp0, exp0, pos0, hidden0 = self._input_views(
            self._in_gpu0
        )
        temp_len = temperature.numel()
        seeds_len = seeds.numel()
        temp0[:temp_len].copy_(temperature, non_blocking=True)
        seeds0[:seeds_len].copy_(seeds, non_blocking=True)
        minp_len = 0
        if has_min_p:
            assert min_p is not None
            minp_len = min_p.numel()
            minp0[:minp_len].copy_(min_p, non_blocking=True)
        exp0[:m].copy_(
            _as_int32(expanded_idx_mapping[:m]), non_blocking=True
        )
        pos0[:m].copy_(_as_int32(pos[:m]), non_blocking=True)
        hidden0[:m].copy_(x2d, non_blocking=True)
        tot_in = self._off_hidden + m * self.K * 2
        self._in_host[:tot_in].copy_(
            self._in_gpu0[:tot_in], non_blocking=True
        )
        ev_input.record(cur0)

        need_lo_mask = False
        need_hi_mask = False
        mask_slot = -1
        if grammar_mask is not None:
            lo_mask = grammar_mask[:, : self._mask_words_lo]
            hi_mask = grammar_mask[:, self._mask_words_lo :]
            if self._forced_skip_enabled:
                need_lo_mask = not _is_half_mask_unconstrained(lo_mask)
                need_hi_mask = not _is_half_mask_unconstrained(hi_mask)
            else:
                need_lo_mask = True
                need_hi_mask = True
            if need_lo_mask or need_hi_mask:
                mask_slot = self._mask_slot
                self._mask_slot = (mask_slot + 1) % 4
                if need_lo_mask:
                    if self._mask_slot_used0[mask_slot]:
                        self._mask_ev0[mask_slot].synchronize()
                    self._mask_slot_used0[mask_slot] = True
                    self._mask_host0[mask_slot][:m].numpy()[:] = lo_mask
                    self._mask0[:m].copy_(
                        self._mask_host0[mask_slot][:m], non_blocking=True
                    )
                    self._mask_ev0[mask_slot].record(cur0)
                if need_hi_mask:
                    if self._mask_slot_used1[mask_slot]:
                        self._mask_ev1[mask_slot].synchronize()
                    self._mask_slot_used1[mask_slot] = True
                    self._mask_host1[mask_slot][:m].numpy()[:] = hi_mask

        self._gemv_out(x2d, self.lo, self._logits0[:m])
        if need_lo_mask:
            _apply_half_mask_kernel[(m, self._num_blocks)](
                self._logits0[:m], self._logits0.stride(0),
                self._mask0[:m], self._mask_words_lo,
                self.half, BLOCK_SIZE=_BLOCK_SIZE,
            )
        if has_min_p:
            _row_max_partial_kernel[(m, self._num_blocks)](
                self._logits0[:m], self._logits0.stride(0),
                self._rowmax_partial0[:m], self._rowmax_partial0.stride(0),
                self.half, BLOCK_SIZE=_BLOCK_SIZE,
            )
            _row_max_reduce_kernel[(m,)](
                self._rowmax_partial0[:m], self._rowmax_partial0.stride(0),
                self._row_max0[:m], self._num_blocks,
                PADDED_BLOCKS=self._padded_blocks,
            )
            self._rm_host[:m].copy_(self._row_max0[:m], non_blocking=True)
            ev_rowmax0.record(cur0)

        with torch.accelerator.device_index(self.dev1.index), torch.cuda.stream(
            self.stream1
        ):
            self.stream1.wait_event(ev_input)
            self._in_gpu1[:tot_in].copy_(
                self._in_host[:tot_in], non_blocking=True
            )
            temp1, seeds1, minp1, exp1, pos1, hidden1 = self._input_views(
                self._in_gpu1
            )
            if need_hi_mask:
                self._mask1[:m].copy_(
                    self._mask_host1[mask_slot][:m], non_blocking=True
                )
                self._mask_ev1[mask_slot].record(self.stream1)
            self._gemv_out(hidden1[:m], self.hi, self._logits1[:m])
            if need_hi_mask:
                _apply_half_mask_kernel[(m, self._num_blocks)](
                    self._logits1[:m], self._logits1.stride(0),
                    self._mask1[:m], self._mask_words_hi,
                    self.half, BLOCK_SIZE=_BLOCK_SIZE,
                )
            outv1_val, outv1_idx, outv1_rm = self._output_views(
                self._out_gpu1
            )
            if has_min_p:
                _row_max_partial_kernel[(m, self._num_blocks)](
                    self._logits1[:m], self._logits1.stride(0),
                    self._rowmax_partial1[:m],
                    self._rowmax_partial1.stride(0),
                    self.half, BLOCK_SIZE=_BLOCK_SIZE,
                )
                _row_max_reduce_kernel[(m,)](
                    self._rowmax_partial1[:m],
                    self._rowmax_partial1.stride(0),
                    outv1_rm[:m], self._num_blocks,
                    PADDED_BLOCKS=self._padded_blocks,
                )
                self._rm1_host[:m].copy_(outv1_rm[:m], non_blocking=True)
                ev_rowmax1.record(self.stream1)
                self.stream1.wait_event(ev_rowmax0)
                self._row_max0_dev1[:m].copy_(
                    self._rm_host[:m], non_blocking=True
                )
                _max_rows_kernel[(m,)](
                    outv1_rm[:m], self._row_max0_dev1[:m],
                    self._global_max1[:m],
                )
                global_max1 = self._global_max1[:m]
            else:
                global_max1 = None
            _exact_ze_target_argmax_kernel[(m, self._num_blocks)](
                self._local_argmax1[:m], self._local_argmax1.stride(0),
                self._local_max1[:m], self._local_max1.stride(0),
                self._logits1[:m], self._logits1.stride(0),
                exp1[:m], temp1[:temp_len], seeds1[:seeds_len], pos1[:m],
                minp1[:minp_len] if has_min_p else None,
                global_max1,
                self.half, vocab_offset=self.half,
                BLOCK_SIZE=_BLOCK_SIZE,
                USE_FP64=use_fp64,
                APPLY_TEMPERATURE=True,
                HAS_MIN_P=has_min_p,
            )
            _reduce_half_best_kernel[(m,)](
                self._local_max1[:m], self._local_max1.stride(0),
                self._local_argmax1[:m], self._local_argmax1.stride(0),
                outv1_val[:m], outv1_idx[:m],
                self._num_blocks,
                PADDED_BLOCKS=self._padded_blocks,
            )
            self._out_host[:self._out_bytes].copy_(
                self._out_gpu1[:self._out_bytes], non_blocking=True
            )
            ev_output.record(self.stream1)
        # torch.cuda.stream() bypasses vLLM's patched set_stream on exit.
        torch.cuda.set_stream(cur0)

        if has_min_p:
            cur0.wait_event(ev_rowmax1)
            self._row_max1_dev0[:m].copy_(
                self._rm1_host[:m], non_blocking=True
            )
            _max_rows_kernel[(m,)](
                self._row_max0[:m],
                self._row_max1_dev0[:m],
                self._global_max0[:m],
            )
            global_max0 = self._global_max0[:m]
            _exact_ze_target_argmax_kernel[(m, self._num_blocks)](
                self._local_argmax0[:m], self._local_argmax0.stride(0),
                self._local_max0[:m], self._local_max0.stride(0),
                self._logits0[:m], self._logits0.stride(0),
                exp0[:m], temp0[:temp_len], seeds0[:seeds_len], pos0[:m],
                minp0[:minp_len], global_max0,
                self.half, vocab_offset=0,
                BLOCK_SIZE=_BLOCK_SIZE,
                USE_FP64=use_fp64,
                APPLY_TEMPERATURE=True,
                HAS_MIN_P=True,
            )
        else:
            _exact_ze_target_argmax_kernel[(m, self._num_blocks)](
                self._local_argmax0[:m], self._local_argmax0.stride(0),
                self._local_max0[:m], self._local_max0.stride(0),
                self._logits0[:m], self._logits0.stride(0),
                exp0[:m], temp0[:temp_len], seeds0[:seeds_len], pos0[:m],
                None, None,
                self.half, vocab_offset=0,
                BLOCK_SIZE=_BLOCK_SIZE,
                USE_FP64=use_fp64,
                APPLY_TEMPERATURE=True,
                HAS_MIN_P=False,
            )
        cur0.wait_event(ev_output)
        self._out_gpu0[:self._out_bytes].copy_(
            self._out_host[:self._out_bytes], non_blocking=True
        )
        outv0_val, outv0_idx, _ = self._output_views(self._out_gpu0)
        _combine_split_best_kernel[(m,)](
            self._local_max0[:m], self._local_max0.stride(0),
            self._local_argmax0[:m], self._local_argmax0.stride(0),
            outv0_val[:m], outv0_idx[:m],
            self._best_val0[:m], self._best_tok0[:m],
            self._num_blocks,
            PADDED_BLOCKS=self._padded_blocks,
        )
        return self._best_tok0[:m], self._best_val0[:m]
