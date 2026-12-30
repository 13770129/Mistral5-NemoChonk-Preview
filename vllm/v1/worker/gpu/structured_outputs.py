# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch


class StructuredOutputsWorker:
    def __init__(self, vocab_size: int, mask_stride: int):
        # The kernel reads each bitmask word once, so it reads them over UVA.
        # Start at one row: the pools grow to the largest batch actually seen.
        self.logits_indices = UvaBufferPool(1, torch.int32)
        self.grammar_bitmask = UvaBufferPool((1, cdiv(vocab_size, 32)), torch.int32)
        self.forced_req_indices = UvaBufferPool(1, torch.int32)
        self._forced_tokens_pool: UvaBufferPool | None = None
        self._forced_tokens_width: int = 0
        self.mask_stride = mask_stride
        # Always execute the Triton kernel at least once (during warmup) so
        # JIT compilation never gets deferred to the first real request.
        self._kernel_compiled = False

    def apply_grammar_bitmask(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        grammar_req_ids: list[str],
        grammar_bitmask: np.ndarray,
    ) -> None:
        if not grammar_req_ids:
            return

        # Each grammar request owns `mask_stride` bitmask rows. Key them by
        # (request, position); the kernel skips positions beyond the device
        # cu_num_logits, which adaptive verification may trim.
        req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        mapping = [
            req_id_to_idx[req_id] * self.mask_stride + position
            for req_id in grammar_req_ids
            for position in range(self.mask_stride)
        ]
        num_masks = grammar_bitmask.shape[0]
        assert num_masks == len(mapping)

        # Skip completely unconstrained bitmask rows (all valid bits == 1)
        # once the Triton kernel has been compiled, avoiding unnecessary UVA
        # copy and 262K-vocab `-inf` scatter launches.
        vocab_size = logits.shape[-1]
        if getattr(grammar_bitmask, "dtype", None) == np.uint32:
            bitmask_np = grammar_bitmask.view(np.int32)
        else:
            bitmask_np = np.asarray(grammar_bitmask, dtype=np.int32)
        words = bitmask_np.shape[1]
        need_words = cdiv(vocab_size, 32)
        if self._kernel_compiled and need_words > 0 and words >= need_words:
            rem = vocab_size & 31
            tail_mask = (1 << rem) - 1 if rem else 0xFFFFFFFF
            active_indices: list[int] = []
            for idx in range(num_masks):
                row = bitmask_np[idx, :need_words]
                if need_words == 1:
                    if (int(row[0]) & tail_mask) == tail_mask:
                        continue
                elif row[0] == -1 and (
                    (rem == 0 and row[-1] == -1 and bool((row == -1).all()))
                    or (
                        rem != 0
                        and (int(row[-1]) & tail_mask) == tail_mask
                        and bool((row[:-1] == -1).all())
                    )
                ):
                    continue
                active_indices.append(idx)
            if not active_indices:
                return
            if len(active_indices) < num_masks:
                mapping = [mapping[i] for i in active_indices]
                bitmask_np = np.ascontiguousarray(bitmask_np[active_indices])
                num_masks = len(active_indices)

        logits_indices = self.logits_indices.copy_to_uva(mapping)
        bitmask = self.grammar_bitmask.copy_to_uva(bitmask_np)

        grid = lambda meta: (num_masks, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
        _apply_grammar_bitmask_kernel[grid](
            logits,
            logits.stride(0),
            logits_indices,
            input_batch.cu_num_logits,
            bitmask,
            bitmask.stride(0),
            vocab_size,
            MASK_STRIDE=self.mask_stride,
        )
        self._kernel_compiled = True

    def apply_grammar_forced_drafts(
        self,
        draft_tokens: torch.Tensor,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        grammar_req_ids: list[str],
        next_forced_tokens: np.ndarray,
        num_spec_tokens: int,
        draft_logits_onehot: torch.Tensor | None = None,
        draft_confidence_probs: torch.Tensor | None = None,
    ) -> None:
        """Override proposed draft tokens with grammar-forced tokens for the
        actual GPU-verified `num_sampled` outcome (zero CPU-GPU sync)."""
        if not grammar_req_ids or num_spec_tokens <= 0:
            return
        req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        num_g, mask_stride, max_k = next_forced_tokens.shape
        if num_g != len(grammar_req_ids) or max_k <= 0 or mask_stride <= 0:
            return
        active_k = min(num_spec_tokens, max_k, draft_tokens.shape[1])
        if active_k <= 0:
            return
        req_indices = [req_id_to_idx.get(req_id, -1) for req_id in grammar_req_ids]
        req_indices_uva = self.forced_req_indices.copy_to_uva(req_indices)
        flat_width = mask_stride * max_k
        if (
            self._forced_tokens_pool is None
            or self._forced_tokens_width != flat_width
        ):
            self._forced_tokens_pool = UvaBufferPool((1, flat_width), torch.int32)
            self._forced_tokens_width = flat_width
        flat_forced = np.ascontiguousarray(
            next_forced_tokens.reshape(num_g, flat_width), dtype=np.int32
        )
        forced_uva = self._forced_tokens_pool.copy_to_uva(flat_forced)
        _apply_grammar_forced_drafts_kernel[(num_g,)](
            draft_tokens,
            draft_tokens.stride(0),
            input_batch.idx_mapping,
            num_sampled,
            req_indices_uva,
            forced_uva,
            forced_uva.stride(0),
            draft_logits_onehot,
            draft_logits_onehot.stride(0) if draft_logits_onehot is not None else 0,
            draft_confidence_probs,
            draft_confidence_probs.stride(0)
            if draft_confidence_probs is not None
            else 0,
            mask_stride,
            max_k,
            active_k,
        )


# Adapted from
# https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/kernels/apply_token_bitmask_inplace_triton.py
@triton.heuristics({"BLOCK_SIZE": lambda args: 8192})
@triton.jit
def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    bitmask_idx = tl.program_id(0)
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
    logits_idx += position_idx
    position_is_active = position_idx < num_req_logits

    # Load the bitmask.
    block_id = tl.program_id(1)
    bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
    packed_bitmask = tl.load(
        bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
        mask=bitmask_offset < bitmask_stride,
    )
    # Unpack the bitmask.
    bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
    bitmask = bitmask.reshape(BLOCK_SIZE)

    # Apply the bitmask to the logits.
    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(
        logits_ptr + logits_idx * logits_stride + block_offset,
        -float("inf"),
        mask=position_is_active & bitmask & (block_offset < vocab_size),
    )


@triton.jit
def _apply_grammar_forced_drafts_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    idx_mapping_ptr,
    num_sampled_ptr,
    req_indices_ptr,
    forced_ptr,
    forced_stride,
    onehot_ptr,
    onehot_stride,
    conf_ptr,
    conf_stride,
    mask_stride,
    forced_k_stride,
    active_k,
):
    g_idx = tl.program_id(0)
    req_idx = tl.load(req_indices_ptr + g_idx)
    if req_idx < 0:
        return
    outcome_i = tl.load(num_sampled_ptr + req_idx) - 1
    if outcome_i < 0 or outcome_i >= mask_stride:
        return
    req_state = -1
    if onehot_ptr is not None:
        req_state = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    base_off = g_idx * forced_stride + outcome_i * forced_k_stride
    d_row = req_idx * draft_tokens_stride
    k = 0
    while k < active_k:
        tok = tl.load(forced_ptr + base_off + k)
        if tok >= 0:
            tl.store(
                draft_tokens_ptr + d_row + k,
                tok.to(draft_tokens_ptr.dtype.element_ty),
            )
            if onehot_ptr is not None and req_state >= 0:
                tl.store(onehot_ptr + req_state * onehot_stride + k, 1)
            if conf_ptr is not None:
                tl.store(conf_ptr + req_idx * conf_stride + k, 1.0)
        k += 1
