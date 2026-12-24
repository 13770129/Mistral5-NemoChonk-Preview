# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.draft_bridge import apply_draft_bridge
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

logger = init_logger(__name__)


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_EXACT_ZE: tl.constexpr = False,
    USE_VITERBI: tl.constexpr = False,
    RHEO_ALPHA: tl.constexpr = 1.0,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    # Backward Viterbi DP: best continuation value from each candidate at each
    # step (greedy requests only), so the walk can pick globally better paths.
    if USE_VITERBI and (not SAMPLE_PROBABILISTIC) and (num_steps > 1):
        if valid and (temperature == 0.0):
            future = tl.zeros((BLOCK_K,), dtype=tl.float32)
            p_offs = tl.arange(0, BLOCK_K)
            p_mask = p_offs < top_k
            for rev in tl.static_range(num_steps - 1):
                s_step = num_steps - 1 - rev
                s_flat = row * num_steps + s_step
                mat = tl.load(
                    scores_ptr + (s_flat * top_k + p_offs[:, None]) * top_k
                    + offsets[None, :],
                    mask=p_mask[:, None] & mask[None, :],
                    other=float("-inf"),
                ).to(tl.float32)
                v_prev = tl.max(mat + future[None, :], axis=1)
                tl.store(
                    realized_scores_ptr + s_flat * top_k + p_offs,
                    v_prev,
                    mask=p_mask,
                )
                future = v_prev
            tl.debug_barrier()
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        walk_scores = scores
        if USE_VITERBI and (not SAMPLE_PROBABILISTIC) and (num_steps > 1):
            if valid and (temperature == 0.0) and (step < num_steps - 1):
                fut = tl.load(
                    realized_scores_ptr + (flat + 1) * top_k + offsets,
                    mask=mask,
                    other=0.0,
                ).to(scores.dtype)
                walk_scores = scores + fut
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        eff_temp = (
            tl.where(temperature > 0.0, temperature * RHEO_ALPHA, 0.0)
            if USE_EXACT_ZE
            else (temperature if SAMPLE_PROBABILISTIC else 0.0)
        )
        _, index = gumbel_noised_argmax(
            walk_scores,
            candidates,
            mask & valid,
            seed if USE_EXACT_ZE else spec_step_seed(seed, step),
            sample_pos,
            eff_temp,
            IS_DRAFTING=not USE_EXACT_ZE,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)
    mask = (row >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (row * num_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


@triton.jit
def _override_suffix_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    suffix_tokens_ptr,
    use_suffix_ptr,
    idx_mapping_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    suffix_stride_0,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_idx = flat // num_steps
    step = flat % num_steps
    if tl.load(use_suffix_ptr + req_idx) == 0:
        return
    req_state = tl.load(idx_mapping_ptr + req_idx)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)
    if row < 0:
        return
    offsets = tl.arange(0, BLOCK_K)
    k_mask = offsets < top_k
    cache_base = (row * num_steps + step) * top_k
    old_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=k_mask)
    logits_base = (
        draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_ids, -float("inf"), mask=k_mask)
    tok = tl.load(suffix_tokens_ptr + req_idx * suffix_stride_0 + step)
    tl.store(logits_base + tok, 0.0)
    tl.store(cached_candidate_ptr + cache_base + offsets, tok, mask=k_mask)


class CandidateSampler:
    """The shared DFlash2/LiLiCorr candidate walk and realized proposal cache."""

    def __init__(
        self, max_num_reqs: int, num_steps: int, top_k: int, device: torch.device
    ):
        self.num_steps = num_steps
        self.top_k = top_k
        self.scores = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.cached_candidate_ids = torch.zeros(
            self.scores.shape, dtype=torch.int64, device=device
        )

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
        use_exact_ze: bool = False,
        use_viterbi: bool = False,
        rheo_alpha: float = 1.0,
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            USE_EXACT_ZE=use_exact_ze,
            USE_VITERBI=use_viterbi,
            RHEO_ALPHA=rheo_alpha,
            num_warps=1,
        )

        if draft_logits is not None and not use_exact_ze:
            self._cache_draft_logits(
                candidate_ids,
                num_reqs * self.num_steps,
                idx_mapping,
                draft_logits,
            )

    def _cache_draft_logits(
        self,
        candidate_ids: torch.Tensor,
        num_sample: int,
        idx_mapping: torch.Tensor,
        draft_logits: DraftLogitsCache,
    ) -> None:
        block_k = triton.next_power_of_2(self.top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits.values,
            self.cached_candidate_ids,
            candidate_ids,
            self.scores,
            idx_mapping,
            draft_logits.row_mapping,
            draft_logits.values.stride(0),
            draft_logits.values.stride(1),
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )


class DFlash2Speculator(DFlashSpeculator):
    _speculator_name = "DFlash2"
    _candidate_top_k_key = "selector_top_k"

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, req_states=None
    ):
        super().__init__(vllm_config, device)
        self._req_states = req_states
        self._draft_bridge_enabled = os.environ.get(
            "VLLM_DRAFT_BRIDGE", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._use_viterbi = os.environ.get(
            "VLLM_DFLASH2_TREE", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._rheo_alpha = float(
            os.environ.get("VLLM_DFLASH2_RHEO_ALPHA", "0.85")
        )
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.top_k = int(draft_config[self._candidate_top_k_key])
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_speculative_steps, self.top_k, device
        )
        if (
            os.environ.get("VLLM_DFLASH_SUFFIX_HYBRID") == "1"
            or os.environ.get("VLLM_MTP_SUFFIX_HYBRID") == "1"
        ) and req_states is not None:
            self.suffix_speculator = SuffixSpeculator(vllm_config, device, req_states)
            self.suffix_match_threshold = int(
                os.environ.get(
                    "VLLM_DFLASH_SUFFIX_MIN_MATCH",
                    os.environ.get("VLLM_MTP_SUFFIX_MIN_MATCH", "4"),
                )
            )
        else:
            self.suffix_speculator = None

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if (
            getattr(getattr(self.model, "lm_head", None), "_df12_split", None)
            is not None
        ):
            logger.info_once(
                "split DF12 lm_head active; running the draft query eagerly "
                "(the cross-device candidate head cannot be captured in the "
                "GPU0 draft graph)."
            )
            super().init_cudagraph_manager(CUDAGraphMode.NONE)
        else:
            super().init_cudagraph_manager(cudagraph_mode)

    def on_requests_finished(self, finished_req_ids):
        if self.suffix_speculator is not None:
            self.suffix_speculator.on_requests_finished(finished_req_ids)

    def add_request(self, req_index, new_req_data):
        if self.suffix_speculator is not None:
            self.suffix_speculator.add_request(req_index, new_req_data)

    def reset_state(self):
        if self.suffix_speculator is not None:
            self.suffix_speculator.reset_state()

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        suffix = self.suffix_speculator
        if suffix is not None and not dummy_run and not is_profile:
            suffix.propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile,
                num_speculative_tokens,
            )
        draft_tokens = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state,
            dummy_run,
            skip_attn_for_dummy_run,
            mm_inputs,
            is_profile,
            num_speculative_tokens,
        )
        if suffix is not None and not dummy_run and not is_profile:
            n = (
                num_speculative_tokens
                if num_speculative_tokens is not None
                else self.num_speculative_steps
            )
            num_reqs = input_batch.num_reqs
            if n > 0 and num_reqs > 0:
                use_suffix = (
                    suffix.match_lens[:num_reqs] >= self.suffix_match_threshold
                )
                suffix_toks = suffix.drafts[:num_reqs, :n].clamp(min=0).contiguous()
                draft_tokens[:num_reqs, :n] = torch.where(
                    use_suffix.unsqueeze(1),
                    suffix_toks,
                    draft_tokens[:num_reqs, :n],
                )
                if (
                    self._draft_bridge_enabled
                    and self._req_states is not None
                    and n >= 3
                    and (self.draft_logits is None or self.use_exact_ze)
                ):
                    apply_draft_bridge(
                        draft_tokens,
                        use_suffix,
                        self._req_states,
                        input_batch.idx_mapping[:num_reqs],
                        num_reqs,
                        n,
                    )
                if self.draft_logits is not None and not self.use_exact_ze:
                    _override_suffix_draft_logits_kernel[(num_reqs * n,)](
                        self.draft_logits.values,
                        self.candidate_sampler.cached_candidate_ids,
                        suffix_toks,
                        use_suffix.to(torch.int32),
                        input_batch.idx_mapping[:num_reqs].contiguous(),
                        self.draft_logits.row_mapping,
                        self.draft_logits.values.stride(0),
                        self.draft_logits.values.stride(1),
                        suffix_toks.stride(0),
                        num_steps=self.num_speculative_steps,
                        top_k=self.top_k,
                        BLOCK_K=triton.next_power_of_2(self.top_k),
                        num_warps=1,
                    )
        return draft_tokens

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # fp32 so the walk and the rejection that checks it read the same
        # distribution; -inf because the cache kernel writes only the K
        # candidates.
        return torch.float32, -float("inf")

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        model_output = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
            use_exact_ze=self.use_exact_ze,
            use_viterbi=self._use_viterbi,
            rheo_alpha=self._rheo_alpha,
        )
        if self.enable_adaptive_verification:
            num_sample = num_reqs * self.num_speculative_steps
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )

    def _prepare_candidates(self, model_output, num_reqs):
        num_sample = num_reqs * self.num_speculative_steps
        hidden_states = model_output[self.sample_indices[:num_sample]].view(
            num_reqs, self.num_speculative_steps, -1
        )
        candidate_ids, unary_logits = self.model.compute_candidates(
            self.to_head_dtype(hidden_states.flatten(0, 1))
        )
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, self.top_k
        )
        scores = self._score_candidates(
            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states
        )
        return candidate_ids, scores

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs = candidate_ids.shape[0]
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
