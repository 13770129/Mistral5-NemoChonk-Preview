# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadataBuilder
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadataBuilder,
    ShortConvAttentionMetadataBuilder,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.attn_utils import (
    _MD_REUSE,
    MDReuse,
    build_attn_metadata,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    get_mamba_groups,
    preprocess_mamba_align_fused_kernel,
    validate_mamba_state_copy_funcs,
)
from vllm.v1.worker.replayssm_utils import assign_replayssm_decode_planners
from vllm.v1.worker.utils import AttentionGroup


@dataclass
class MambaHybridAttnMetadata(ModelSpecificAttnMetadata):
    is_prefilling: torch.Tensor
    num_accepted_tokens: torch.Tensor | None = None
    num_decode_draft_tokens_cpu: torch.Tensor | None = None
    mamba_prefill_checkpoints: Mapping[int, dict[int, tuple[int, int]]] | None = None

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"is_prefilling": self.is_prefilling[:num_reqs]}
        if (
            self.mamba_prefill_checkpoints is not None
            and (ckpts := self.mamba_prefill_checkpoints.get(kv_cache_group_id))
            is not None
        ):
            kwargs["mamba_prefill_checkpoints"] = ckpts
        return kwargs

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if not isinstance(
            attn_metadata_builder,
            (
                Mamba2AttentionMetadataBuilder,
                GDNAttentionMetadataBuilder,
                ShortConvAttentionMetadataBuilder,
                PleShortConvAttentionMetadataBuilder,
            ),
        ):
            return {}
        return {
            "num_accepted_tokens": None
            if self.num_accepted_tokens is None
            else self.num_accepted_tokens[:num_reqs],
            "num_decode_draft_tokens_cpu": None
            if self.num_decode_draft_tokens_cpu is None
            else self.num_decode_draft_tokens_cpu[:num_reqs],
        }


class MambaHybridModelState(DefaultModelState):
    """Model state for hybrid attention + Mamba / linear-attention models."""

    supports_fused_num_accepted_scatter: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.cache_config = vllm_config.cache_config
        self.num_accepted_tokens_gpu = torch.ones(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._replayssm_query_start_loc: torch.Tensor | None = None
        # Pre-copy prefix-cache state (V2). The migration of each request's
        # mamba state across block boundaries runs as a fused GPU kernel reusing
        # the postprocess copy machinery, so the per-step src columns and the
        # running state_idx are kept GPU-resident.
        self.prefix_caching = self.cache_config.enable_prefix_caching
        self.num_speculative_tokens = vllm_config.num_spec_tokens_for_verification
        self._mamba_num_accepted_tokens_batch = (
            torch.ones(self.max_num_reqs, dtype=torch.int32, device=self.device)
            if self.prefix_caching and self.num_speculative_tokens > 0
            else None
        )
        self._use_replayssm_trackers = vllm_config.use_replayssm_trackers
        if self._use_replayssm_trackers:
            self._is_prefilling_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.bool, device=self.device
            )
        self.recoverssm = (
            RecoverSSMState() if self.cache_config.use_kda_recoverssm else None
        )
        self._md_block_tables: BlockTables | None = None
        self._md_mamba_groups: tuple[int, ...] = ()
        self._md_reuse = (
            MDReuse()
            if _MD_REUSE != "0"
            and not self.cache_config.use_replayssm
            and not self._use_replayssm_trackers
            and self.recoverssm is None
            and not (
                vllm_config.speculative_config is not None
                and vllm_config.speculative_config.enable_adaptive_verification
            )
            else None
        )
        self._mamba_align_fast_skip = (
            self.prefix_caching
            and not self._use_replayssm_trackers
            and self.recoverssm is None
            and not self.cache_config.use_replayssm
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and not (
                vllm_config.speculative_config is not None
                and vllm_config.speculative_config.enable_adaptive_verification
            )
            and os.environ.get("VLLM_MAMBA_ALIGN_FAST_SKIP", "1")
            .strip()
            .lower()
            not in ("0", "false", "no", "off")
        )
        self._mamba_confirmed_block_idx = np.full(
            self.max_num_reqs, -1, dtype=np.int32
        )
        self._aligned_indices_cache_key: tuple[Any, ...] | None = None
        self._postprocess_skip_align_idx: torch.Tensor | None = None
        self._postprocess_skip_align_n: int = 0
        if self.prefix_caching or self._use_replayssm_trackers:
            self._mamba_ctx: MambaSpecDecodeGPUContext | None = None
            self._mamba_state_copy_funcs: MambaStateCopyFuncsByType | None = None
        if self.prefix_caching:
            self._mamba_state_idx_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            self._mamba_src_col_gpu = torch.full(
                (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
            )
            self._mamba_src_off_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        # Must reset the speculative acceptance count in this idx which could be stale.
        self.num_accepted_tokens_gpu[req_index].fill_(1)
        self._mamba_confirmed_block_idx[req_index] = -1
        self._aligned_indices_cache_key = None
        if self.prefix_caching:
            # Seed the running state block from the resumed/prefilled position.
            # The column is in mamba blocks. cache_config.block_size is the
            # min over prefix-cacheable groups, so a drafter group with its own
            # smaller block (e.g. DFlash) pulls it below mamba_block_size.
            mamba_block_size = self.cache_config.mamba_block_size
            assert mamba_block_size is not None
            self._mamba_state_idx_gpu[req_index].fill_(
                (new_req_data.num_computed_tokens - 1) // mamba_block_size
            )

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        self._md_block_tables = block_tables
        self._md_mamba_groups = tuple(
            i
            for i, group in enumerate(kv_cache_config.kv_cache_groups)
            if any(
                isinstance(spec, MambaSpec) for spec in group.kv_cache_specs.values()
            )
        )
        self._mamba_confirmed_block_idx.fill(-1)
        self._aligned_indices_cache_key = None
        self._postprocess_skip_align_idx = None
        self._postprocess_skip_align_n = 0
        if self._md_reuse is not None:
            self._md_reuse.clear()
        if self.cache_config.use_replayssm:
            assign_replayssm_decode_planners(
                kv_cache_config,
                self.vllm_config.compilation_config.static_forward_context,
            )
        if not (self.prefix_caching or self._use_replayssm_trackers):
            return
        if self._mamba_state_copy_funcs is None:
            mamba_groups = get_mamba_groups(kv_cache_config)
            mamba_types = {spec.mamba_type for spec in mamba_groups}
            copy_funcs = self.model.get_mamba_state_copy_funcs(mamba_types)
            validate_mamba_state_copy_funcs(mamba_groups, copy_funcs)
            self._mamba_state_copy_funcs = copy_funcs
        # Both SD and DS conv layouts support a >0 spec-decode shift: the
        # fused pre-copy kernel (``_copy_mamba_state_block``) applies the
        # ``token_bias = num_accepted - 1`` window shift per conv layout
        # (SD: contiguous slice; DS: per-dim-row strided slice), matching
        # the V1 ``get_conv_copy_spec`` semantics.
        self._mamba_ctx = MambaSpecDecodeGPUContext.create(
            max_num_reqs=self.max_num_reqs,
            kv_cache_config=kv_cache_config,
            copy_funcs=self._mamba_state_copy_funcs,
            forward_context=self.vllm_config.compilation_config.static_forward_context,
            device=self.device,
        )
        mamba_group_ids = self._mamba_ctx.mamba_group_ids
        # Under PP a step's postprocess runs after later steps re-gathered the
        # batch-ordered input tables, so state copies read the per-request-slot
        # tables. Aligned state indices are for the current batch only.
        self._mamba_ctx.initialize_from_forward_context(
            kv_cache_config,
            self.vllm_config.compilation_config.static_forward_context,
            self._mamba_state_copy_funcs,
            [block_tables.block_tables[gid].gpu for gid in mamba_group_ids],
            [block_tables.input_block_tables[gid] for gid in mamba_group_ids],
        )

    def _mamba_async_lag(self) -> int:
        if not self.vllm_config.scheduler_config.async_scheduling:
            return 0
        depth = max(
            getattr(self.vllm_config.scheduler_config, "async_scheduling_depth", 2),
            2,
        )
        return (
            max(self.num_speculative_tokens, 1) * depth
            + self.num_speculative_tokens
            + 2
        )

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Prepare each request's Mamba slot before the forward.

        Copy from the worker's previous live column to its actual new column.
        Dummy runs skip this.
        """
        self._postprocess_skip_align_idx = None
        self._postprocess_skip_align_n = 0
        if not self.prefix_caching:
            return
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return
        ctx = self._mamba_ctx
        assert ctx is not None

        replayssm = ctx.replayssm
        if self._mamba_align_fast_skip and replayssm is None:
            idx_np = input_batch.idx_mapping_np
            confirmed = self._mamba_confirmed_block_idx
            if (
                input_batch.has_prefill
                or getattr(input_batch, "pcp", None) is not None
                or getattr(input_batch, "num_admitted_draft_tokens", None) is not None
            ):
                for b in range(num_reqs):
                    req_idx = int(idx_np[b])
                    if req_idx >= 0:
                        confirmed[req_idx] = -1
            else:
                block_size = ctx.block_size
                lag = self._mamba_async_lag()
                computed_np = input_batch.num_computed_tokens_np
                qsl_np = input_batch.query_start_loc_np
                can_skip_pre = True
                can_skip_post = True
                next_confirmed: list[tuple[int, int]] = []
                for b in range(num_reqs):
                    req_idx = int(idx_np[b])
                    qlen = int(qsl_np[b + 1] - qsl_np[b])
                    if req_idx < 0 or qlen <= 0:
                        can_skip_pre = False
                        can_skip_post = False
                        if req_idx >= 0:
                            next_confirmed.append((req_idx, -1))
                        continue
                    c_cpu = int(computed_np[b])
                    lo_idx = (c_cpu - lag + qlen - 1) // block_size
                    hi_idx = (c_cpu + qlen - 1) // block_size
                    pre_ok = c_cpu > lag and lo_idx == hi_idx
                    if not (pre_ok and confirmed[req_idx] == lo_idx):
                        can_skip_pre = False
                    post_lo = c_cpu - lag - qlen
                    if not (
                        post_lo >= 1
                        and (post_lo - 1) // block_size
                        == (c_cpu + qlen) // block_size
                    ):
                        can_skip_post = False
                    next_confirmed.append((req_idx, lo_idx if pre_ok else -1))
                if can_skip_post:
                    self._postprocess_skip_align_idx = input_batch.idx_mapping
                    self._postprocess_skip_align_n = num_reqs
                if can_skip_pre:
                    return
                for req_idx, blk_idx in next_confirmed:
                    confirmed[req_idx] = blk_idx

        # This decision kernel fast-exits per request when no block boundary is
        # crossed. Avoiding the launch would require a CPU sync under async
        # scheduling.
        block = 256
        grid = (triton.cdiv(num_reqs, block),)
        preprocess_mamba_align_fused_kernel[grid](
            input_batch.idx_mapping,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            input_batch.query_start_loc,
            self.num_accepted_tokens_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            num_reqs,
            BLOCK_SIZE=block,
            MAMBA_BLOCK_SIZE=ctx.block_size,
        )

        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            input_batch.idx_mapping,
        )
        if replayssm is not None:
            # After the pre-copy, which also reads the null block for a missing
            # source: resetting fresh slots last wins.
            replayssm.reset_new_slots(
                idx_mapping=input_batch.idx_mapping,
                src_cols=self._mamba_src_col_gpu,
                dst_cols=self._mamba_state_idx_gpu,
                num_reqs=num_reqs,
            )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        assert ubatch_idx == 0, "DBO is not supported"
        assert model_specific_attn_metadata is None
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        # Prefer the promised bound: a capture dummy's measured max is its even
        # split, not the length the graph must replay.
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            # Capture with worst-case max_seq_len so the graph is valid at any replay.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

        is_prefilling_np = input_batch.is_prefilling_np
        if input_batch.prefill_runs_as_decode_np is not None:
            # A prompt tail the scheduler padded with placeholder drafts must run
            # as a spec-decode row: the prefill kernels can't roll them back.
            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)
        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
        # compute them during actual (non-capture) forward execution.
        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        num_decode_draft_tokens_np = None
        if not for_capture and self.num_speculative_tokens > 0:
            accepted_batch = self._mamba_num_accepted_tokens_batch
            if accepted_batch is None:
                num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
            else:
                num_accepted_tokens = accepted_batch[:num_reqs]
                if num_reqs > input_batch.num_reqs:
                    num_accepted_tokens[input_batch.num_reqs :].fill_(1)
            torch.index_select(
                self.num_accepted_tokens_gpu,
                0,
                input_batch.idx_mapping,
                out=num_accepted_tokens[: input_batch.num_reqs],
            )

            # GDN uses >= 0 to select spec-decode rows, so non-decode rows
            # need the -1 sentinel. Decode rows without drafts stay spec rows:
            # only that path applies the previous step's accepted offset.
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
            # Test request state, not num_scheduled_tokens == draft_count+1:
            # adaptive rewrites num_scheduled_tokens to an even split, so that
            # equality rarely holds and would demote every verify row to decode.
            is_decode = (
                ~is_prefilling_np
                & (input_batch.num_scheduled_tokens > 0)
                & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
            )
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                is_decode, num_draft_tokens_per_req, -1
            )
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)

        if self.prefix_caching:
            ctx = self._mamba_ctx
            assert ctx is not None
            aligned_index_builders = []
            for group_idx, group_id in enumerate(ctx.mamba_group_ids):
                for group in attn_groups[group_id]:
                    builder = group.get_metadata_builder(0)
                    if hasattr(builder, "mamba_aligned_state_indices"):
                        aligned_index_builders.append((group_idx, builder))
            if aligned_index_builders:
                assert ctx.aligned_state_indices is not None
                aligned_key: tuple[Any, ...] | None = None
                if (
                    self._mamba_align_fast_skip
                    and not for_capture
                    and self._md_block_tables is not None
                    and not getattr(
                        self._md_block_tables, "_input_tables_are_dummy", False
                    )
                    and not input_batch.has_prefill
                    and input_batch.pcp is None
                    and getattr(input_batch, "num_admitted_draft_tokens", None)
                    is None
                    and input_batch.num_reqs > 0
                ):
                    block_size = ctx.block_size
                    lag = self._mamba_async_lag()
                    idx_np = input_batch.idx_mapping_np
                    computed_np = input_batch.num_computed_tokens_np
                    qsl_np = input_batch.query_start_loc_np
                    slot_idxs: list[int] = []
                    all_det = True
                    for b in range(input_batch.num_reqs):
                        req_idx = int(idx_np[b])
                        qlen = int(qsl_np[b + 1] - qsl_np[b])
                        if req_idx < 0 or qlen <= 0:
                            all_det = False
                            break
                        c_cpu = int(computed_np[b])
                        lo_idx = (c_cpu - lag + qlen - 1) // block_size
                        hi_idx = (c_cpu + qlen - 1) // block_size
                        if not (c_cpu > lag and lo_idx == hi_idx):
                            all_det = False
                            break
                        slot_idxs.append(lo_idx)
                    if all_det and not getattr(
                        self._md_block_tables, "_num_blocks_dirty", False
                    ):
                        bt = self._md_block_tables
                        versions = bt.md_group_versions
                        aligned_key = (
                            id(ctx),
                            tuple(versions[g] for g in ctx.mamba_group_ids),
                            getattr(bt, "_dummy_gen", 0),
                            idx_np.dtype.str,
                            idx_np.tobytes(),
                            num_reqs,
                            input_batch.num_reqs,
                            tuple(slot_idxs),
                        )
                if (
                    aligned_key is not None
                    and aligned_key == self._aligned_indices_cache_key
                ):
                    all_group_indices = ctx.aligned_state_indices[:, :num_reqs]
                else:
                    all_group_indices = ctx.compute_aligned_state_indices(
                        input_batch.seq_lens, num_reqs
                    )
                    self._aligned_indices_cache_key = aligned_key
                for group_idx, builder in aligned_index_builders:
                    aligned = all_group_indices[group_idx]
                    builder.mamba_aligned_state_indices = aligned
                    if isinstance(builder, Mamba2AttentionMetadataBuilder):
                        graph_size = builder.decode_cudagraph_max_bs
                        accepted = self._mamba_num_accepted_tokens_batch
                        builder.bind_mrv2_graph_inputs(
                            ctx.aligned_state_indices[group_idx, :graph_size],
                            None if accepted is None else accepted[:graph_size],
                        )

        mamba_attn_metadata = MambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            mamba_prefill_checkpoints=input_batch.mamba_prefill_checkpoints,
        )
        md_reuse_key = None
        n = input_batch.num_reqs
        if (
            self._md_reuse is not None
            and self._md_block_tables is not None
            and cudagraph_mode == CUDAGraphMode.FULL
            and not for_capture
            and n > 0
            and input_batch.pcp is None
            and not input_batch.has_prefill
            and int(seq_lens_cpu_upper_bound[:n].min()) > 1
            and (
                (max_query_len == 1 and input_batch.num_tokens == n)
                if num_decode_draft_tokens_np is None
                else bool((num_decode_draft_tokens_np[:n] >= 0).all())
            )
            and getattr(input_batch, "num_admitted_draft_tokens", None) is None
        ):
            versions = self._md_block_tables.md_group_versions
            key_parts: list[Any] = [
                id(attn_groups),
                num_reqs,
                num_tokens,
                n,
                input_batch.idx_mapping_np.tobytes(),
                input_batch.query_start_loc_np[: n + 1].tobytes(),
                tuple(versions[g] for g in self._md_mamba_groups),
                None
                if num_decode_draft_tokens_np is None
                else (
                    input_batch.num_scheduled_tokens.tobytes(),
                    num_decode_draft_tokens_np.tobytes(),
                ),
            ]
            if self.prefix_caching:
                ctx = self._mamba_ctx
                assert ctx is not None
                qsl = input_batch.query_start_loc_np
                computed = input_batch.num_computed_tokens_np
                lag = (
                    self.num_speculative_tokens
                    * max(
                        getattr(
                            self.vllm_config.scheduler_config,
                            "async_scheduling_depth",
                            2,
                        )
                        - 1,
                        1,
                    )
                    if self.num_speculative_tokens > 0
                    and self.vllm_config.scheduler_config.async_scheduling
                    else 0
                )
                slots = []
                for i in range(n):
                    qlen = qsl[i + 1] - qsl[i]
                    hi = (computed[i] + qlen - 1) // ctx.block_size
                    lo = max(computed[i] - lag + qlen - 1, 0) // ctx.block_size
                    if lo != hi:
                        break
                    slots.append(hi)
                else:
                    key_parts.extend([id(ctx), tuple(slots)])
                    md_reuse_key = tuple(key_parts)
            else:
                md_reuse_key = tuple(key_parts)
        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            positions=input_batch.positions,
            model_specific_attn_metadata=mamba_attn_metadata,
            for_cudagraph_capture=for_capture,
            rswa_prefix_lens=input_batch.prompt_lens,
            pcp_partitioned=input_batch.pcp is not None,
            md_reuse=self._md_reuse,
            md_reuse_key=md_reuse_key,
        )
        if self._use_replayssm_trackers:
            self._replayssm_query_start_loc = None
            ctx = self._mamba_ctx
            replayssm = None if ctx is None else ctx.replayssm
            # Autotune dummy runs and draft capture can omit Mamba metadata.
            replayssm_prefilling = (
                None
                if replayssm is None
                else replayssm.prefilling_rows(attn_metadata, num_reqs)
            )
            if replayssm_prefilling is not None:
                self._replayssm_query_start_loc = input_batch.query_start_loc
                async_tensor_h2d(
                    replayssm_prefilling, out=self._is_prefilling_gpu[:num_reqs]
                )
        if self.recoverssm is not None:
            self.recoverssm.record_step(
                attn_metadata, attn_groups, for_capture=for_capture
            )
        return attn_metadata

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
        *,
        num_accepted_already_scattered: bool = False,
    ) -> None:
        skip_align_idx = self._postprocess_skip_align_idx
        skip_align_n = self._postprocess_skip_align_n
        self._postprocess_skip_align_idx = None
        self._postprocess_skip_align_n = 0

        # Chunked prefill does not sample a token, so num_sampled can be 0.
        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.
        num_reqs = idx_mapping.shape[0]
        if num_reqs:
            if not isinstance(num_sampled, int):
                if not num_accepted_already_scattered:
                    # idx_mapping may contain -1 sentinels (filtered rows) under PP;
                    # the kernel skips them rather than scattering with a host-side
                    # gather.
                    _scatter_num_accepted_kernel[(num_reqs,)](
                        idx_mapping,
                        num_sampled,
                        self.num_accepted_tokens_gpu,
                    )
            else:
                # Fill with single value.
                _fill_num_accepted_kernel[(num_reqs,)](
                    idx_mapping,
                    self.num_accepted_tokens_gpu,
                    max(num_sampled, 1),
                )

        if self.recoverssm is not None:
            self.recoverssm.commit_step(
                num_sampled,
                idx_mapping,
                state_indices=(
                    self._mamba_state_idx_gpu if self.prefix_caching else None
                ),
                num_accepted_tokens=self.num_accepted_tokens_gpu,
            )

        if not num_reqs:
            return

        # Save the running state at a crossed block boundary when spec-decode
        # acceptance leaves the sequence non-block-aligned. num_computed_tokens
        # already holds the post-step advanced count.
        skip_postprocess_align = (
            self._mamba_align_fast_skip
            and skip_align_idx is idx_mapping
            and skip_align_n == num_reqs
        )
        if (
            self.prefix_caching
            and num_computed_tokens is not None
            and self._mamba_ctx is not None
            and not skip_postprocess_align
        ):
            self._mamba_ctx.run_fused_postprocess_align(
                num_reqs,
                self.num_accepted_tokens_gpu,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                idx_mapping,
            )

        self._publish_replayssm_trackers(
            idx_mapping,
            num_computed_tokens,
        )

    def _publish_replayssm_trackers(
        self,
        idx_mapping: torch.Tensor,
        num_computed_tokens: torch.Tensor | None,
    ) -> None:
        """Commit the accepted target transition to ReplaySSM trackers."""
        num_reqs = idx_mapping.shape[0]
        if not self._use_replayssm_trackers:
            return

        assert num_computed_tokens is not None
        query_start_loc, self._replayssm_query_start_loc = (
            self._replayssm_query_start_loc,
            None,
        )
        assert query_start_loc is not None, (
            "ReplaySSM postprocess requires the query_start_loc from "
            "the forward that produced this acceptance"
        )
        ctx = self._mamba_ctx
        assert ctx is not None and ctx.is_initialized
        replayssm = ctx.replayssm
        assert replayssm is not None
        replayssm.postprocess(
            idx_mapping=idx_mapping,
            query_metadata=query_start_loc,
            query_metadata_is_cumulative=True,
            num_computed_tokens=num_computed_tokens,
            num_computed_is_post_step=True,
            # Prefix migration can reset the live buffer to one for the
            # next step; use its snapshot in that case. Mode none never
            # runs the migration kernel, so the acceptance buffer is exact.
            num_accepted_tokens=(
                ctx.num_accepted_tokens_snapshot
                if self.prefix_caching
                else self.num_accepted_tokens_gpu
            ),
            is_prefilling=self._is_prefilling_gpu[:num_reqs],
            live_cols=(self._mamba_state_idx_gpu if self.prefix_caching else None),
            num_reqs=num_reqs,
        )


@triton.jit
def _scatter_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_sampled_ptr,  # [num_reqs]
    num_accepted_ptr,  # [max_num_reqs]
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    num_sampled = tl.load(num_sampled_ptr + row)
    tl.store(num_accepted_ptr + req_state_idx, tl.maximum(num_sampled, 1))


@triton.jit
def _fill_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_accepted_ptr,  # [max_num_reqs]
    num_sampled,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    tl.store(num_accepted_ptr + req_state_idx, num_sampled)
