# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.model_executor.offloader.base import get_offloader
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.cudagraph_utils import (
    capture_if_body,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.utils import AttentionGroup, get_uniform_decode_token_count


class TargetDependentARSpeculator(AutoRegressiveSpeculator):
    """Autoregressive (AR) drafting that depends on target model state.

    Base for Eagle, MTP, and Gemma4 drafters, which consume the target's
    hidden states (and, for Gemma4, its KV cache) at each draft step.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        cudagraph_max = getattr(
            self.vllm_config.compilation_config,
            "max_cudagraph_capture_size",
            0,
        )
        if cudagraph_max <= 0:
            cudagraph_max = self.max_num_tokens
        self.hidden_states = torch.zeros(
            self._hidden_states_rows(cudagraph_max),
            self.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        self.sample_src_positions = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        # Persistent base seq_lens (= target_seq_len - num_rejected) written by
        # _prepare_prefill_inputs_kernel so 1-graph fused MTP decode setup reads
        # only static device buffers.
        self.decode_base_seq_lens = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self._unified_mtp_graph_enabled = (
            os.environ.get("VLLM_MTP_UNIFIED_GRAPH", "1")
            .strip()
            .lower()
            not in ("0", "false", "no")
        )
        self._unified_mtp_max_reqs = max(
            1, int(os.environ.get("VLLM_MTP_UNIFIED_GRAPH_MAX_REQS", "16"))
        )
        # Conditional CUDA-graph IF-nodes allocate per-node capture streams in
        # CUDA 13; restrict them to small batch sizes (default BS=1, where
        # single-request suffix & grammar bypasses fire) to avoid multi-batch
        # graph-pool VRAM bloat.
        self._unified_mtp_conditional_max_reqs = max(
            1, int(os.environ.get("VLLM_MTP_CONDITIONAL_MAX_REQS", "1"))
        )

        self.inputs_embeds: torch.Tensor | None = None

        # Static prefill padding mask (True = padded row) written by
        # _prepare_prefill_inputs_kernel and bound into the CUDA graph.
        self._prefill_is_padding = torch.zeros(
            self.max_num_tokens, dtype=torch.bool, device=device
        )
        self._mtp_prefill_row_bypass = (
            os.environ.get("VLLM_MTP_PREFILL_ROW_BYPASS", "1")
            .strip()
            .lower()
            not in ("0", "false", "no")
        )
        self._mtp_prefill_row_bypass_graph = (
            os.environ.get("VLLM_MTP_PREFILL_ROW_BYPASS_GRAPH", "1")
            .strip()
            .lower()
            not in ("0", "false", "no")
        )
        # Conditional CUDA-graph predicates for dual-branch unified MTP graphs
        # (full Step-0 + Steps 1..K-1 vs KV-only Step-0 bypass).
        self._unified_run_full = torch.ones((), dtype=torch.bool, device=device)
        self._unified_run_kv_only = torch.zeros(
            (), dtype=torch.bool, device=device
        )
        self._unified_mtp_conditional_enabled = False
        self._unified_conditional_keys: set[tuple[int, int]] = set()

    def _wants_unified_conditional_kv_only(self) -> bool:
        return os.getenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", "1").strip().lower() in (
            "1",
            "true",
            "yes",
        )

    def on_kv_only_prefill_end(self, num_reqs: int) -> None:
        del num_reqs

    def _prepare_unified_graph_predicates(
        self, num_reqs: int, num_speculative_tokens: int
    ) -> None:
        del num_reqs
        if not self._unified_mtp_conditional_enabled:
            return
        _set_unified_const_preds_kernel[(1,)](
            self._unified_run_full,
            self._unified_run_kv_only,
            RUN_FULL=(num_speculative_tokens != 0),
            num_warps=1,
        )

    def _hidden_states_rows(self, cudagraph_max: int) -> int:
        # Decode writes one row per request, so the fixed buffer must span at
        # least max_num_reqs rows even when that exceeds the capture size.
        return min(max(cudagraph_max, self.max_num_reqs), self.max_num_tokens)

    @staticmethod
    def _select_hidden_states_input(
        buffer: torch.Tensor,
        num_tokens_padded: int,
        hidden_states: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if hidden_states is None:
            return None
        if num_tokens_padded > buffer.shape[0]:
            return hidden_states
        buffer[:num_tokens_padded].copy_(hidden_states)
        return None

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            self.vllm_config.get_decode_cudagraph_query_lens(
                self.vllm_config.uniform_decode_query_len
            ),
            # Draft prefill shares the target's padded attention metadata.
            varlen_decode=self.enable_adaptive_verification,
        )
        super().init_cudagraph_manager(cudagraph_mode)

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        if not self.supports_mm_inputs:
            return

        self.inputs_embeds = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=self.device
        )

    def _prefill_capture_inputs(
        self,
    ) -> tuple[InputBuffers, list[list[AttentionGroup]]]:
        attn_groups = (
            self.target_attn_groups
            if self.can_reuse_target_attn_metadata
            else self.attn_groups
        )
        return self.target_input_buffers, attn_groups

    def _prepare_decode_inputs(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: Any,
    ) -> None:
        _prepare_decode_inputs_kernel[(num_reqs + 1,)](
            self.draft_tokens[:num_reqs, 0],
            self.draft_tokens.stride(0),
            input_batch.seq_lens,
            num_rejected,
            self.input_buffers.input_ids,
            self.input_buffers.positions,
            self.sample_src_positions,
            self.input_buffers.query_start_loc,
            self.input_buffers.seq_lens,
            self.max_model_len,
            self.max_num_reqs,
            BLOCK_SIZE=1024,
            ADVANCE_DRAFT_POSITIONS=self.advance_draft_positions,
        )

    def _prepare_decode_inputs_from_base(self, num_reqs: int) -> None:
        """Prepare initial decode inputs from persistent `decode_base_seq_lens`
        (CUDA-graph safe for 1-graph fused MTP)."""
        _prepare_decode_inputs_from_base_kernel[(num_reqs + 1,)](
            self.draft_tokens[:num_reqs, 0],
            self.draft_tokens.stride(0),
            self.decode_base_seq_lens,
            self.idx_mapping,
            self.input_buffers.input_ids,
            self.input_buffers.positions,
            self.sample_src_positions,
            self.input_buffers.query_start_loc,
            self.input_buffers.seq_lens,
            self.max_model_len_gpu,
            self.max_num_reqs,
            BLOCK_SIZE=1024,
            ADVANCE_DRAFT_POSITIONS=self.advance_draft_positions,
        )

    def capture(self) -> None:
        super().capture()
        if (
            not self._unified_mtp_graph_enabled
            or not self.can_reuse_target_attn_metadata
            or not self.supports_decode_metadata_update
            or self.early_exit is not None
            or self.dp_size != 1
            or self.pcp_manager is not None
            or self.eplb_state is not None
            or self.vllm_config.num_spec_tokens_for_verification <= 1
            or self.speculative_config.uses_dynamic_speculative_decoding()
            or self.prefill_cudagraph_manager is None
            or self.decode_cudagraph_manager is None
        ):
            return

        k_steps = self.get_decode_capture_steps()
        if k_steps <= 1:
            return
        prefill_full_keys = {
            (desc.num_reqs, desc.uniform_token_count)
            for desc in self.prefill_cudagraph_manager.graphs
            if desc.cg_mode == CUDAGraphMode.FULL
            and desc.num_reqs is not None
            and desc.uniform_token_count is not None
            and desc.uniform_token_count >= 2
            and desc.num_active_loras == 0
            and desc.num_ubatches == 1
        }
        decode_full_reqs = {
            desc.num_reqs
            for desc in self.decode_cudagraph_manager.graphs
            if desc.cg_mode == CUDAGraphMode.FULL
            and desc.num_reqs is not None
            and desc.uniform_token_count == 1
            and desc.num_active_loras == 0
            and desc.num_ubatches == 1
        }
        common_keys = sorted(
            (
                (r, q)
                for r, q in prefill_full_keys
                if r in decode_full_reqs and r <= self._unified_mtp_max_reqs
            ),
            reverse=True,
        )
        if not common_keys:
            return

        prefill_input_buffers, prefill_attn_groups = (
            self._prefill_capture_inputs()
        )
        prefill_slot_buf = self._prefill_capture_slot_mappings()

        parallel_config = getattr(
            getattr(self, "vllm_config", None), "parallel_config", None
        )
        conditional_enabled = (
            self._wants_unified_conditional_kv_only()
            and getattr(parallel_config, "tensor_parallel_size", 1) == 1
            and getattr(self, "dcp_size", 1) == 1
            and not getattr(get_offloader(), "module_offloaders", None)
            and getattr(self, "_mtp_prefill_row_bypass", False)
            and getattr(self, "_mtp_prefill_row_bypass_graph", False)
            and hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node")
            and getattr(
                getattr(self, "model", None),
                "set_kv_only_last_token_indices",
                None,
            )
            is not None
            and getattr(
                getattr(getattr(self, "model", None), "model", None),
                "do_not_compile",
                True,
            )
            and getattr(
                getattr(getattr(self, "model", None), "config", None),
                "num_hidden_layers",
                None,
            )
            == 1
        )
        self._unified_mtp_conditional_enabled = conditional_enabled
        conditional_max_reqs = getattr(
            self, "_unified_mtp_conditional_max_reqs", 1
        )
        conditional_keys = (
            {k for k in common_keys if k[0] <= conditional_max_reqs}
            if conditional_enabled
            else set()
        )
        self._unified_conditional_keys = conditional_keys

        def reset_state() -> None:
            self.last_token_indices.zero_()
            self.idx_mapping.fill_(-1)
            self.decode_base_seq_lens.zero_()
            self.current_draft_step.zero_()

        def create_unified_fn(key: tuple[int, int]):
            num_reqs, uniform_token_count = key
            key_is_conditional = key in conditional_keys
            num_prefill_tokens = num_reqs * uniform_token_count
            prefill_attn_metadata, prefill_slot_mappings = (
                prepare_inputs_to_capture(
                    num_reqs,
                    num_prefill_tokens,
                    self.model_state,
                    prefill_input_buffers,
                    self.block_tables,
                    prefill_attn_groups,
                    self.kv_cache_config,
                    full_cudagraph=True,
                    max_query_len=uniform_token_count,
                    slot_mappings_buffer=prefill_slot_buf,
                )
            )
            decode_attn_metadata, decode_slot_mappings = (
                prepare_inputs_to_capture(
                    num_reqs,
                    num_reqs,
                    self.model_state,
                    self.input_buffers,
                    self.block_tables,
                    self.attn_groups,
                    self.kv_cache_config,
                    full_cudagraph=True,
                    max_query_len=1,
                )
            )

            def full_branch(cg_mode: CUDAGraphMode) -> None:
                self.on_prefill_begin(num_reqs)
                try:
                    self._prefill(
                        num_reqs,
                        num_prefill_tokens,
                        prefill_attn_metadata,
                        prefill_slot_mappings,
                        num_tokens_across_dp=None,
                        cudagraph_runtime_mode=cg_mode,
                        allow_kv_only_bypass=self._mtp_prefill_row_bypass_graph,
                    )
                    self.on_prefill_end(num_reqs)
                    self._prepare_decode_inputs_from_base(num_reqs)
                    self._map_kernel_block_tables()
                    self.on_multi_step_decode_begin(num_reqs)
                    self._fused_multi_step_decode(
                        num_reqs,
                        num_reqs,
                        decode_attn_metadata,
                        decode_slot_mappings,
                        num_tokens_across_dp=None,
                        cudagraph_runtime_mode=cg_mode,
                        num_speculative_steps=k_steps,
                    )
                finally:
                    self.on_multi_step_decode_end(num_reqs)

            def kv_only_branch(cg_mode: CUDAGraphMode) -> None:
                self.on_prefill_begin(num_reqs)
                try:
                    self._prefill(
                        num_reqs,
                        num_prefill_tokens,
                        prefill_attn_metadata,
                        prefill_slot_mappings,
                        num_tokens_across_dp=None,
                        cudagraph_runtime_mode=cg_mode,
                        skip_sample=True,
                        allow_kv_only_bypass=True,
                    )
                    self.draft_tokens[:num_reqs, :k_steps].zero_()
                finally:
                    self.on_kv_only_prefill_end(num_reqs)

            def unified_step(cg_mode: CUDAGraphMode) -> None:
                if not key_is_conditional:
                    full_branch(cg_mode)
                    return
                if cg_mode != CUDAGraphMode.FULL:
                    # Warm KV-only first (does not mutate input_buffers), then
                    # full branch so every kernel is JIT-compiled pre-capture.
                    kv_only_branch(cg_mode)
                    full_branch(cg_mode)
                    return
                with capture_if_body(self._unified_run_full):
                    full_branch(cg_mode)
                with capture_if_body(self._unified_run_kv_only):
                    kv_only_branch(cg_mode)

            return unified_step

        self.prefill_cudagraph_manager.capture_unified(
            common_keys, create_unified_fn, reset_state
        )
        captured_keys = set(self.prefill_cudagraph_manager.unified_graphs.keys())
        self._unified_conditional_keys &= captured_keys
        if not self._unified_conditional_keys:
            self._unified_mtp_conditional_enabled = False

    def supports_batch_sharded_draft_logits(self) -> bool:
        # Every draft logits write goes through sample_draft.
        return True

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        # [num_tokens, hidden_size]
        last_hidden_states: torch.Tensor,
        # num_layers x [num_tokens, hidden_size]
        aux_hidden_states: list[torch.Tensor] | None,
        # [num_reqs]
        num_sampled: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
        # [max_num_reqs]
        last_sampled: torch.Tensor,
        # [max_num_reqs]
        next_prefill_tokens: torch.Tensor,
        # [max_num_reqs]
        temperature: torch.Tensor,
        # [max_num_reqs]
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if num_speculative_tokens is None:
            num_speculative_tokens = self.num_speculative_steps
        num_tokens = input_batch.num_tokens
        num_tokens_padded = input_batch.num_tokens_after_padding
        max_query_len = input_batch.num_scheduled_tokens.max()
        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(
            max_seq_len + num_speculative_tokens, self.max_model_len
        )

        # NOTE(woosuk): To avoid CPU-GPU synchronization without CPU knowing the
        # number of rejected tokens, we maintain the size of input_ids and
        # hidden_states the same as the target model's. This means, we pad each
        # request's query length to include any rejected positions. By doing so,
        # we can also reuse the attention metadata (e.g., query_start_loc,
        # seq_lens) of the target model.
        if getattr(self, "method", None) == "eagle3":
            assert aux_hidden_states
            hidden_states = self.model.combine_hidden_states(
                torch.cat(aux_hidden_states, dim=-1)
            )
        else:
            hidden_states = last_hidden_states
        # Fuse _copy_request_inputs (temperature, seeds, idx_mapping) and
        # decode_base_seq_lens directly into _prepare_prefill_inputs_kernel.
        prepare_prefill_inputs(
            self.last_token_indices,
            self.current_draft_step,
            self.input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self.max_num_reqs,
            getattr(self, "_prefill_is_padding", None),
            getattr(self, "max_num_tokens", 0),
            getattr(
                getattr(getattr(self, "model", None), "config", None),
                "num_hidden_layers",
                None,
            )
            == 1,
            dst_idx_mapping=self.idx_mapping,
            dst_temperature=self.temperature,
            dst_seeds=self.seeds,
            src_temperature=temperature,
            src_seeds=seeds,
            decode_base_seq_lens=self.decode_base_seq_lens,
            dummy_run=dummy_run,
        )

        if self.pcp_manager is not None:
            self.pcp_manager.prepare_draft_prefill(
                input_batch, self.input_buffers.input_ids[:num_tokens_padded]
            )
            prefill = self.pcp_manager.draft_prefill_batch
            if prefill is not None:
                num_tokens = prefill.num_tokens
                num_tokens_padded = prefill.num_tokens_after_padding
        input_hidden_states = self._select_hidden_states_input(
            self.hidden_states, num_tokens_padded, hidden_states
        )

        # When all requests are decoding (no true prefills), each has
        # num_speculative_steps + 1 tokens, enabling FULL graph replay.
        uniform_token_count = get_uniform_decode_token_count(
            num_reqs,
            # Use the actual number of tokens without padding added by
            # the target model during FULL cudagraph.
            num_tokens,
            max_query_len,
            input_batch.decode_graph_eligible,
        )
        prefill_batch_desc, prefill_batch_sync = dispatch_cg_and_sync_dp(
            self.prefill_cudagraph_manager,
            num_reqs,
            num_tokens_padded,
            uniform_token_count,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            max_query_len=(
                int(max_query_len) if input_batch.decode_graph_eligible else None
            ),
            need_eager=is_profile,
            dp_sync_state=dp_sync_state,
            parallel_config=self.vllm_config.parallel_config,
        )
        num_tokens_across_dp = (
            prefill_batch_sync.num_tokens_across_dp
            if prefill_batch_sync is not None
            else None
        )

        self._prepare_eplb_forward(num_tokens)

        # 1-Graph Fused MTP fast path: replays Step-0 _prefill + compact +
        # decode prep + block-table map + Steps 1..K-1 in a single CUDA graph
        # (or the KV-only conditional branch on suffix/grammar-bypass steps).
        unified_k_steps = self.get_decode_capture_steps()
        unified_key = (
            (num_reqs, prefill_batch_desc.uniform_token_count)
            if prefill_batch_desc.uniform_token_count is not None
            else None
        )
        key_is_conditional = (
            unified_key is not None
            and unified_key in self._unified_conditional_keys
        )
        use_unified_kv_only = num_speculative_tokens == 0 and key_is_conditional
        if (
            self._unified_mtp_graph_enabled
            and self.can_reuse_target_attn_metadata
            and self.early_exit is None
            and not dummy_run
            and not is_profile
            and not skip_attn_for_dummy_run
            and input_hidden_states is None
            and mm_inputs is None
            and self.pcp_manager is None
            and self.dp_size == 1
            and self.eplb_state is None
            and self.supports_decode_metadata_update
            and (
                (
                    num_speculative_tokens == unified_k_steps
                    and num_speculative_tokens > 1
                )
                or use_unified_kv_only
            )
            and prefill_batch_desc.cg_mode == CUDAGraphMode.FULL
            and prefill_batch_desc.num_reqs == num_reqs
            and unified_key is not None
            and prefill_batch_desc.num_active_loras == 0
            and prefill_batch_desc.num_ubatches == 1
            and self.prefill_cudagraph_manager is not None
            and (
                unified_graph := self.prefill_cudagraph_manager.unified_graphs.get(
                    unified_key
                )
            )
            is not None
        ):
            if key_is_conditional:
                self._prepare_unified_graph_predicates(
                    num_reqs, num_speculative_tokens
                )
            unified_graph.replay()
            if num_speculative_tokens == 0:
                self.draft_tokens[:num_reqs].fill_(-1)
            return self.draft_tokens[:num_reqs]

        if not skip_attn_for_dummy_run:
            attn_metadata, slot_mappings = self._build_drafter_attn_metadata(
                input_batch,
                attn_metadata,
                slot_mappings,
                prefill_batch_desc.cg_mode,
                for_capture=dummy_run
                and prefill_batch_desc.cg_mode == CUDAGraphMode.FULL,
            )

        self.on_prefill_begin(num_reqs)
        if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Replay the full graph for draft prefill.
            assert self.prefill_cudagraph_manager is not None
            self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)
        else:
            # The target model's attention metadata and slot mappings
            # can directly be used for draft prefill, because of the
            # identical batch shape and KV cache layout.
            self._prefill(
                num_reqs,
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                mm_inputs=mm_inputs,
                input_hidden_states=input_hidden_states,
                skip_sample=num_speculative_tokens == 0,
                allow_kv_only_bypass=True,
            )
        self.on_prefill_end(num_reqs)

        if num_speculative_tokens <= 1:
            if num_speculative_tokens == 0:
                self.draft_tokens[:num_reqs].fill_(-1)
            return self.draft_tokens[:num_reqs]

        if self.pcp_manager is not None and not dummy_run:
            self.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=num_reqs
            )

        self._run_multi_step_decode(
            input_batch,
            num_rejected,
            num_reqs,
            dummy_run and skip_attn_for_dummy_run,
            dp_sync_state,
            input_batch.seq_lens_cpu_upper_bound,
            is_profile,
            num_speculative_tokens,
        )

        return self.draft_tokens[:num_reqs]

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        input_hidden_states: torch.Tensor | None = None,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_buffers: InputBatch | InputBuffers = self.input_buffers
        if self.pcp_manager is not None:
            input_buffers, is_padding = self.pcp_manager.get_draft_input_buffers(
                self.input_buffers, num_tokens
            )
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
            is_padding=is_padding,
        ):
            inputs_embeds = None
            if self.supports_mm_inputs:
                assert self.inputs_embeds is not None
                # Merge multimodal embeddings with input ids.
                mm_embeds, is_mm_embed = mm_inputs or (None, None)
                num_input_tokens = (
                    is_mm_embed.shape[0] if is_mm_embed is not None else num_tokens
                )
                self.inputs_embeds[:num_input_tokens] = self.model.embed_input_ids(
                    input_buffers.input_ids[:num_input_tokens],
                    multimodal_embeddings=mm_embeds,
                    is_multimodal=is_mm_embed,
                )
                inputs_embeds = self.inputs_embeds[:num_tokens]

            if input_hidden_states is None:
                input_hidden_states = self.hidden_states[:num_tokens]
            model_inputs = dict(
                input_ids=input_buffers.input_ids[:num_tokens],
                positions=input_buffers.positions[:num_tokens],
                hidden_states=input_hidden_states[:num_tokens],
                inputs_embeds=inputs_embeds,
            )
            if cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
                # Draft prefill with PIECEWISE cudagraph (compiled PW or breakable),
                # chosen inside run_pw_graph.
                assert self.prefill_cudagraph_manager is not None
                ret_hidden_states = self.prefill_cudagraph_manager.run_pw_graph(
                    self.model, model_inputs
                )
            else:
                # Eager (NONE): call the raw model directly.
                ret_hidden_states = self.model(**model_inputs)
        # Some MTP models declare a single-tensor contract but return
        # (logits_hidden, feedback_hidden) for final-norm correctness.
        if isinstance(ret_hidden_states, tuple):
            last_hidden_states, hidden_states = ret_hidden_states
        else:
            last_hidden_states = ret_hidden_states
            hidden_states = ret_hidden_states
        return last_hidden_states, hidden_states

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        input_hidden_states: torch.Tensor | None = None,
        skip_sample: bool = False,
        allow_kv_only_bypass: bool = False,
    ) -> None:
        last_token_indices = self.last_token_indices[:num_reqs]
        setter = getattr(
            getattr(self, "model", None),
            "set_kv_only_last_token_indices",
            None,
        )
        kv_only_bypass = (
            allow_kv_only_bypass
            and getattr(self, "_mtp_prefill_row_bypass", False)
            and (
                cudagraph_runtime_mode == CUDAGraphMode.NONE
                or (
                    cudagraph_runtime_mode == CUDAGraphMode.FULL
                    and getattr(self, "_mtp_prefill_row_bypass_graph", True)
                )
            )
            and self.pcp_manager is None
            and setter is not None
            and getattr(
                getattr(getattr(self, "model", None), "model", None),
                "do_not_compile",
                True,
            )
            and getattr(
                getattr(getattr(self, "model", None), "config", None),
                "num_hidden_layers",
                None,
            )
            == 1
        )
        if kv_only_bypass:
            prefill_is_padding = getattr(self, "_prefill_is_padding", None)
            is_padding = (
                None
                if skip_sample
                else prefill_is_padding[last_token_indices]
                if prefill_is_padding is not None
                else None
            )
        else:
            is_padding = (
                getattr(self, "_prefill_is_padding", None)[:num_tokens]
                if self.pcp_manager is None
                and getattr(self, "_prefill_is_padding", None) is not None
                else None
            )

        try:
            if kv_only_bypass:
                setter(
                    last_token_indices
                    if not skip_sample
                    else last_token_indices[:0]
                )
            last_hidden_states, hidden_states = self._run_model(
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                mm_inputs=mm_inputs,
                input_hidden_states=input_hidden_states,
                is_padding=is_padding,
            )
        finally:
            if kv_only_bypass:
                setter(None)
        if self.pcp_manager is not None:
            last_hidden_states, hidden_states = self.pcp_manager.restore_draft_prefill(
                last_hidden_states, hidden_states
            )
        if skip_sample:
            # No drafts are needed; this pass only keeps the drafter KV in sync.
            return

        positions = self.input_buffers.positions[last_token_indices]
        # The output hidden state at position P (= positions) and the token id
        # at P+1 are used to draft the token at P+2. Sampling keys a draw by the
        # position before the sampled token, so the net adjustment is +1.
        sample_src_positions = positions + 1
        idx_mapping = self.idx_mapping[:num_reqs]
        if kv_only_bypass:
            sample_hidden_states = last_hidden_states
        else:
            sample_hidden_states = last_hidden_states[last_token_indices]
        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
            sample_hidden_states,
            sample_src_positions,
            idx_mapping,
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )
        if kv_only_bypass:
            if last_hidden_states is hidden_states:
                self.hidden_states[:num_reqs] = sample_hidden_states
            else:
                self.hidden_states[:num_reqs] = hidden_states
        elif last_hidden_states is hidden_states:
            self.hidden_states[:num_reqs] = sample_hidden_states
        else:
            self.hidden_states[:num_reqs] = hidden_states[last_token_indices]
        self.input_buffers.positions[:num_reqs] = positions
        self.sample_src_positions[:num_reqs] = sample_src_positions

    def _decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        self._prepare_eplb_forward(num_reqs)

        idx_mapping = self.idx_mapping[:num_reqs]
        # Run the draft model forward pass.
        last_hidden_states, hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )

        # Sample the draft tokens.
        sample_hidden_states = last_hidden_states[:num_reqs]
        sample_src_positions = self.sample_src_positions[:num_reqs]
        draft_tokens = self.sample_draft(
            sample_hidden_states,
            sample_src_positions,
            idx_mapping,
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )

        # Update the inputs for the next step.
        update_draft_inputs(
            draft_tokens,
            self.current_draft_step,
            hidden_states,
            self.draft_tokens,
            self.hidden_states,
            self.input_buffers,
            self.sample_src_positions,
            num_reqs,
            self.max_model_len_gpu,
            num_speculative_steps,
            advance_draft_positions=self.advance_draft_positions,
        )


@triton.jit
def _set_unified_const_preds_kernel(
    run_full_ptr,
    run_kv_only_ptr,
    RUN_FULL: tl.constexpr,
):
    tl.store(run_full_ptr, tl.full((), RUN_FULL, tl.int1))
    tl.store(run_kv_only_ptr, tl.full((), not RUN_FULL, tl.int1))


@triton.jit
def _prepare_prefill_inputs_kernel(
    last_token_indices_ptr,
    draft_current_step_ptr,
    draft_input_ids_ptr,
    draft_positions_ptr,
    draft_query_start_loc_ptr,
    draft_seq_lens_ptr,
    target_input_ids_ptr,
    target_positions_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    is_padding_ptr,
    dst_idx_mapping_ptr,
    dst_temp_ptr,
    dst_seeds_ptr,
    src_temp_ptr,
    src_seeds_ptr,
    decode_base_seq_lens_ptr,
    is_dummy_run,
    num_tokens_padded,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
    MASK_NON_FINAL: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0)
    if req_idx == 0 and dst_idx_mapping_ptr is not None:
        neg_one = tl.full((BLOCK_SIZE,), -1, dtype=tl.int64)
        for i in range(0, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            t_val = tl.load(src_temp_ptr + block, mask=mask, other=0.0)
            s_val = tl.load(src_seeds_ptr + block, mask=mask, other=0)
            tl.store(dst_temp_ptr + block, t_val, mask=mask)
            tl.store(dst_seeds_ptr + block, s_val, mask=mask)
            if is_dummy_run != 0:
                tl.store(dst_idx_mapping_ptr + block, neg_one, mask=mask)
            else:
                in_req = block < num_reqs
                idx_val = tl.load(
                    idx_mapping_ptr + block, mask=in_req, other=-1
                ).to(tl.int64)
                tl.store(
                    dst_idx_mapping_ptr + block,
                    tl.where(in_req, idx_val, neg_one),
                    mask=mask,
                )
    # -1 marks rows the drafter must not act on (e.g. dummy runs); clamp so
    # the request-state reads below stay in bounds.
    req_state_idx = tl.maximum(tl.load(idx_mapping_ptr + req_idx), 0)

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + req_idx)

    # Get the true query length and next token after accounting for rejected tokens.
    num_rejected = tl.load(num_rejected_ptr + req_idx)
    query_len -= num_rejected
    if decode_base_seq_lens_ptr is not None:
        tl.store(decode_base_seq_lens_ptr + req_idx, seq_len - num_rejected)

    # Mark real query rows as non-padding and rejected-tail rows as padding.
    if is_padding_ptr is not None:
        if MASK_NON_FINAL:
            # 1-layer MTP drafter: only the final row of each request is
            # ever sampled; mark intermediate rows (incl. chunked-prefill
            # chunks with no sampled token) as padding.
            ns = tl.load(num_sampled_ptr + req_idx)
            for i in range(query_start, query_end, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < query_end
                tl.store(
                    is_padding_ptr + block,
                    (
                        (block >= query_start + query_len)
                        | (block != (query_start + query_len - 1))
                        | (ns == 0)
                    ),
                    mask=mask,
                )
        else:
            for i in range(query_start, query_end, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < query_end
                is_pad = block >= query_start + query_len
                tl.store(is_padding_ptr + block, is_pad, mask=mask)
        if req_idx == (num_reqs - 1):
            # Pad the remaining rows of the CUDA-graph batch. These rows are
            # graph-padding and must never reach the MoE router as non-padding.
            true_val = tl.full((BLOCK_SIZE,), True, dtype=tl.int1)
            for i in range(query_end, num_tokens_padded, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < num_tokens_padded
                tl.store(is_padding_ptr + block, true_val, mask=mask)

    num_sampled = tl.load(num_sampled_ptr + req_idx)
    if num_sampled > 0:
        next_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
    else:
        # Chunked prefilling.
        # Get the next prefill token.
        next_token = tl.load(next_prefill_tokens_ptr + req_state_idx)

    # Shift target_input_ids by one.
    for i in range(1, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        input_ids = tl.load(target_input_ids_ptr + query_start + block, mask=mask)
        tl.store(draft_input_ids_ptr + query_start + block - 1, input_ids, mask=mask)

    last_token_index = query_start + query_len - 1
    tl.store(last_token_indices_ptr + req_idx, last_token_index)
    tl.store(draft_input_ids_ptr + last_token_index, next_token)

    # Copy positions.
    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        target_pos = tl.load(target_positions_ptr + query_start + block, mask=mask)
        tl.store(draft_positions_ptr + query_start + block, target_pos, mask=mask)

    # Copy query start locations.
    tl.store(draft_query_start_loc_ptr + req_idx, query_start)
    # Copy sequence lengths.
    tl.store(draft_seq_lens_ptr + req_idx, seq_len)
    if req_idx == (num_reqs - 1):
        # Reset the current draft step to 0.
        tl.store(draft_current_step_ptr, 0)
        # Pad query_start_loc for CUDA graphs.
        for i in range(num_reqs, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs + 1
            tl.store(draft_query_start_loc_ptr + block, query_end, mask=mask)
        # Pad seq_lens for CUDA graphs.
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(draft_seq_lens_ptr + block, 0, mask=mask)
        # Pad last_token_indices for CUDA graphs.
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(last_token_indices_ptr + block, 0, mask=mask)
        if decode_base_seq_lens_ptr is not None:
            for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs
                tl.store(decode_base_seq_lens_ptr + block, 0, mask=mask)


def prepare_prefill_inputs(
    # [num_reqs]
    last_token_indices: torch.Tensor,
    current_draft_step: torch.Tensor,
    input_buffers: InputBuffers,
    input_batch: InputBatch,
    # [num_reqs]
    num_sampled: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    # [max_num_reqs]
    last_sampled: torch.Tensor,
    # [max_num_reqs]
    next_prefill_tokens: torch.Tensor,
    max_num_reqs,
    is_padding: torch.Tensor | None = None,
    num_tokens_padded: int = 0,
    mask_non_final: bool = False,
    dst_idx_mapping: torch.Tensor | None = None,
    dst_temperature: torch.Tensor | None = None,
    dst_seeds: torch.Tensor | None = None,
    src_temperature: torch.Tensor | None = None,
    src_seeds: torch.Tensor | None = None,
    decode_base_seq_lens: torch.Tensor | None = None,
    dummy_run: bool = False,
) -> torch.Tensor:
    num_reqs = input_batch.num_reqs
    _prepare_prefill_inputs_kernel[(num_reqs,)](
        last_token_indices,
        current_draft_step,
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        input_batch.input_ids,
        input_batch.positions,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        is_padding,
        dst_idx_mapping,
        dst_temperature,
        dst_seeds,
        src_temperature,
        src_seeds,
        decode_base_seq_lens,
        1 if dummy_run else 0,
        num_tokens_padded,
        input_batch.query_start_loc,
        input_batch.seq_lens,
        max_num_reqs,
        BLOCK_SIZE=1024,
        MASK_NON_FINAL=mask_non_final,
    )
    return last_token_indices


@triton.jit
def _prepare_decode_inputs_from_base_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    base_seq_lens_ptr,
    idx_mapping_ptr,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_model_len_ptr,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
    ADVANCE_DRAFT_POSITIONS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_idx == num_reqs:
        for i in range(0, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            q = tl.where(block < num_reqs, block, num_reqs)
            mask = block < max_num_reqs + 1
            tl.store(query_start_loc_ptr + block, q, mask=mask)
        for i in range(req_idx, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    draft_token = tl.load(draft_tokens_ptr + req_idx * draft_tokens_stride)
    tl.store(input_ids_ptr + req_idx, draft_token)

    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)

    is_valid = tl.load(idx_mapping_ptr + req_idx) >= 0
    if not is_valid:
        tl.store(seq_lens_ptr + req_idx, 0)
        return

    seq_len = tl.load(base_seq_lens_ptr + req_idx)
    if ADVANCE_DRAFT_POSITIONS:
        max_model_len = tl.load(max_model_len_ptr)
        position = tl.load(positions_ptr + req_idx)
        position = tl.minimum(position + 1, max_model_len - 1)
        tl.store(positions_ptr + req_idx, position)
        seq_len = tl.minimum(seq_len + 1, max_model_len)
    tl.store(seq_lens_ptr + req_idx, seq_len)


@triton.jit
def _prepare_decode_inputs_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    target_seq_lens_ptr,
    num_rejected_ptr,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_model_len,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
    ADVANCE_DRAFT_POSITIONS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_idx == num_reqs:
        # Compute query_start_loc. Pad it with the last query_start_loc
        # for CUDA graphs.
        for i in range(0, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            q = tl.where(block < num_reqs, block, num_reqs)
            mask = block < max_num_reqs + 1
            tl.store(query_start_loc_ptr + block, q, mask=mask)
        # Pad seq_lens for CUDA graphs.
        for i in range(req_idx, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    # draft token -> input id.
    draft_token = tl.load(draft_tokens_ptr + req_idx * draft_tokens_stride)
    tl.store(input_ids_ptr + req_idx, draft_token)

    # Advance the draft sampling key.
    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)

    target_seq_len = tl.load(target_seq_lens_ptr + req_idx)
    num_rejected = tl.load(num_rejected_ptr + req_idx)
    seq_len = target_seq_len - num_rejected
    if ADVANCE_DRAFT_POSITIONS:
        # Compute position and seq_lens.
        # NOTE(woosuk): To prevent out-of-range access, we clamp these values
        # if they reach the max model length.
        position = tl.load(positions_ptr + req_idx)
        position = tl.minimum(position + 1, max_model_len - 1)
        tl.store(positions_ptr + req_idx, position)
        seq_len = tl.minimum(seq_len + 1, max_model_len)
    tl.store(seq_lens_ptr + req_idx, seq_len)


@triton.jit
def _update_draft_inputs_kernel(
    output_draft_tokens_ptr,
    output_draft_tokens_stride,
    next_input_hidden_states_ptr,
    next_input_hidden_states_stride,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    current_draft_step_ptr,
    hidden_states_ptr,
    hidden_states_stride,
    hidden_size,
    max_model_len_ptr,  # scalar
    num_speculative_steps,
    BLOCK_SIZE: tl.constexpr,
    ADVANCE_DRAFT_POSITIONS: tl.constexpr,
):
    req_idx = tl.program_id(0)

    # Write the sampled draft token into self.draft_tokens[req_idx, step].
    draft_token = tl.load(draft_tokens_ptr + req_idx)
    step = tl.load(current_draft_step_ptr)
    tl.store(
        output_draft_tokens_ptr + req_idx * output_draft_tokens_stride + step,
        draft_token,
    )

    if step >= num_speculative_steps - 1:
        # This is the final step. Skip updating draft forward inputs.
        return

    # Advance the draft sampling key.
    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)

    # Write the sampled draft token into the input ids tensor for the next
    # forward pass.
    tl.store(input_ids_ptr + req_idx, draft_token)

    # Copy hidden states into the input hidden states tensor for the next
    # forward pass.
    for i in range(0, hidden_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < hidden_size
        hidden_states = tl.load(
            hidden_states_ptr + req_idx * hidden_states_stride + block,
            mask=mask,
        )
        tl.store(
            next_input_hidden_states_ptr
            + req_idx * next_input_hidden_states_stride
            + block,
            hidden_states,
            mask=mask,
        )

    if ADVANCE_DRAFT_POSITIONS:
        # Increment position and seq_lens.
        # NOTE(woosuk): To prevent out-of-range access, we clamp these values
        # if they reach the max model length.
        max_model_len = tl.load(max_model_len_ptr)
        position = tl.load(positions_ptr + req_idx)
        position = tl.minimum(position + 1, max_model_len - 1)
        tl.store(positions_ptr + req_idx, position)

        seq_len = tl.load(seq_lens_ptr + req_idx)
        seq_len = tl.minimum(seq_len + 1, max_model_len)
        tl.store(seq_lens_ptr + req_idx, seq_len)


def update_draft_inputs(
    draft_tokens: torch.Tensor,
    current_draft_step: torch.Tensor,
    hidden_states: torch.Tensor,
    output_draft_tokens: torch.Tensor,
    next_input_hidden_states: torch.Tensor,
    input_buffers: InputBuffers,
    sample_src_positions: torch.Tensor,
    num_reqs: int,
    max_model_len: torch.Tensor,  # scalar device tensor, loaded inside the kernel
    num_speculative_steps: int,
    advance_draft_positions: bool = True,
):
    _, hidden_size = hidden_states.shape
    _update_draft_inputs_kernel[(num_reqs,)](
        output_draft_tokens,
        output_draft_tokens.stride(0),
        next_input_hidden_states,
        next_input_hidden_states.stride(0),
        input_buffers.input_ids,
        input_buffers.positions,
        sample_src_positions,
        input_buffers.seq_lens,
        draft_tokens,
        current_draft_step,
        hidden_states,
        hidden_states.stride(0),
        hidden_size,
        max_model_len,
        num_speculative_steps,
        BLOCK_SIZE=1024,
        ADVANCE_DRAFT_POSITIONS=advance_draft_positions,
    )
