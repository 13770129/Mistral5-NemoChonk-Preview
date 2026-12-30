# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm.compilation.counter import compilation_counter
from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import build_dynamic_sd_schedule_lookup
from vllm.distributed.parallel_state import graph_capture
from vllm.model_executor.offloader.base import get_offloader
from vllm.utils.torch_utils import current_stream
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.utils import AttentionGroup


@dataclass(frozen=True)
class SpeculatorBatchDescriptor(BatchExecutionDescriptor):
    num_speculative_tokens: int = 0


class SpeculatorCudaGraphManager(CudaGraphManager):
    """CudaGraphManager for draft prefill and decode.

    Builds fresh dummy inputs and attention metadata for every warmup and
    capture pass so that the contents of the shared persistent buffers
    (e.g. query_start_loc, seq_lens, FA3 scheduler metadata) always match
    the batch descriptor being captured. Reusing metadata built during an
    earlier capture would execute kernels with stale buffer contents.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unified_graphs: dict[Any, torch.cuda.CUDAGraph] = {}
        self._captured_spec_steps: int | None = None

    def release_graphs(self) -> None:
        self.unified_graphs.clear()
        self._captured_spec_steps = None
        super().release_graphs()

    def specialize_spec_tokens(
        self, desc: BatchExecutionDescriptor, num_speculative_tokens: int
    ) -> BatchExecutionDescriptor:
        if desc.cg_mode != CUDAGraphMode.FULL:
            return desc
        if desc in self.graphs:
            if (
                self._captured_spec_steps is None
                or num_speculative_tokens == self._captured_spec_steps
            ):
                return desc
            return replace(desc, cg_mode=CUDAGraphMode.NONE)
        desc = SpeculatorBatchDescriptor(
            **vars(desc), num_speculative_tokens=num_speculative_tokens
        )
        return (
            desc if desc in self.graphs else replace(desc, cg_mode=CUDAGraphMode.NONE)
        )

    def capture(
        self,
        forward_fn: Callable,
        model_state: ModelState,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        progress_bar_desc: str = "Capturing CUDA graphs",
        specialize_spec_tokens: bool = False,
        slot_mappings_buffer: torch.Tensor | None = None,
        default_num_speculative_steps: int | None = None,
    ) -> None:
        default_k = (
            default_num_speculative_steps
            if default_num_speculative_steps is not None
            else self.vllm_config.num_speculative_tokens
        )
        self._captured_spec_steps = None if specialize_spec_tokens else default_k
        if specialize_spec_tokens:
            speculative_config = self.vllm_config.speculative_config
            assert speculative_config is not None
            dense_schedule = build_dynamic_sd_schedule_lookup(
                speculative_config.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=self.max_num_reqs,
                vllm_num_speculative_tokens=self.vllm_config.num_speculative_tokens,
            )
            # K follows the unpadded scheduled request count, so one graph
            # size can need several widths.
            reachable = {
                (desc, k)
                for table in self._decode_descs.values()
                for desc, k in zip(table, dense_schedule)
                if k > 1
            }
            widths = sorted(set(dense_schedule), reverse=True)
            self._capture_descs = {
                mode: [
                    SpeculatorBatchDescriptor(**vars(desc), num_speculative_tokens=k)
                    for desc in descs
                    for k in widths
                    if (desc, k) in reachable
                ]
                for mode, descs in self._capture_descs.items()
            }

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.dummy_num_reqs(self.max_num_reqs)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                if self.dp_size > 1
                else None
            )
            attn_metadata, slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,
                max_query_len=desc.max_query_len or desc.uniform_token_count,
                slot_mappings_buffer=slot_mappings_buffer,
            )

            forward_kwargs = {}
            # Only draft decode takes num_speculative_steps. Draft prefill can also
            # have query length 1 when verification is disabled.
            if (
                self.decode_query_len == 1
                and self.vllm_config.num_spec_tokens_for_verification > 0
            ):
                forward_kwargs["num_speculative_steps"] = (
                    desc.num_speculative_tokens
                    if isinstance(desc, SpeculatorBatchDescriptor)
                    else default_k
                )
            return lambda cg_mode: forward_fn(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cg_mode,
                **forward_kwargs,
            )

        super().capture(create_forward_fn, progress_bar_desc)

    @torch.inference_mode()
    def capture_unified(
        self,
        graph_keys: list[Any],
        create_unified_fn: Callable[[Any], Callable[[CUDAGraphMode], None]],
        reset_fn: Callable[[], None],
    ) -> None:
        """Capture 1-graph fused MTP (prefill + compact + decode steps) per
        exact graph key (`(num_reqs, uniform_token_count)` or `num_reqs`)
        into the shared CUDA graph pool."""
        if not graph_keys or self.cudagraph_mode == CUDAGraphMode.NONE:
            return
        try:
            with graph_capture(self.device) as context:
                self.capture_stream = context.stream
                for key in graph_keys:
                    # Warmup eagerly with CUDAGraphMode.NONE (matching
                    # CudaGraphManager._warmup_for_capture) before capturing.
                    reset_fn()
                    warm_fn = create_unified_fn(key)
                    warm_fn(CUDAGraphMode.NONE)
                    # Prepare fresh metadata & reset draft step for capture.
                    reset_fn()
                    cap_fn = create_unified_fn(key)
                    graph = torch.cuda.CUDAGraph()
                    get_offloader().sync_prev_onload()
                    with (
                        capture_pool(self.pool, self.vllm_config) as pool,
                        torch.cuda.graph(graph, pool, stream=current_stream()),
                    ):
                        cap_fn(CUDAGraphMode.FULL)
                        get_offloader().join_after_forward()
                    self.unified_graphs[key] = graph
                    compilation_counter.num_cudagraph_captured += 1
        finally:
            reset_fn()
