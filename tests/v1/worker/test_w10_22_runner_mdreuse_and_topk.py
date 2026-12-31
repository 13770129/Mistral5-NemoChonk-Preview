# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for W10-22 lossless runner & SM86 reliability optimizations:
1. SparseIndexerTopk._resolve_auto SM < 90 per_row default + env fallback.
2. SparseMQAMetadataBuilder MDReuse eligibility & all-group version invalidation.
3. Fused num_accepted_tokens scatter inside _post_update_kernel + MambaHybrid skip.
4. CPU-proven non-boundary Mamba align fast-skip (preprocess + postprocess).
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.model_executor.layers import indexer_topk as indexer_topk_mod
from vllm.model_executor.layers import sparse_attn_indexer as sai_mod
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridModelState,
    _scatter_num_accepted_kernel,
)


def _make_fake_mamba_state(
    *,
    prefix_caching: bool = True,
    async_scheduling: bool = True,
    async_depth: int = 2,
    num_spec_tokens: int = 7,
    block_size: int = 1600,
    pp_size: int = 1,
    fast_skip_env: str = "1",
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MambaHybridModelState, MagicMock]:
    monkeypatch.setenv("VLLM_MAMBA_ALIGN_FAST_SKIP", fast_skip_env)
    state = object.__new__(MambaHybridModelState)
    state.max_num_reqs = 16
    state.device = torch.device("cpu")
    state.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            async_scheduling=async_scheduling,
            async_scheduling_depth=async_depth,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    state.cache_config = SimpleNamespace(
        enable_prefix_caching=prefix_caching,
        use_replayssm=False,
        mamba_block_size=block_size,
    )
    state.prefix_caching = prefix_caching
    state.num_speculative_tokens = num_spec_tokens
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state._mamba_align_fast_skip = (
        prefix_caching
        and pp_size == 1
        and fast_skip_env.strip().lower() not in ("0", "false", "no", "off")
    )
    state._mamba_confirmed_block_idx = np.full(16, -1, dtype=np.int32)
    state._postprocess_skip_align_idx = None
    state._postprocess_skip_align_n = 0
    state.num_accepted_tokens_gpu = torch.ones(16, dtype=torch.int32)
    state._mamba_state_idx_gpu = torch.zeros(16, dtype=torch.int32)
    state._mamba_src_col_gpu = torch.full((16,), -1, dtype=torch.int32)
    state._mamba_src_off_gpu = torch.zeros(16, dtype=torch.int32)

    ctx = MagicMock()
    ctx.block_size = block_size
    ctx.replayssm = None
    ctx.is_initialized = True
    state._mamba_ctx = ctx
    return state, ctx


def _make_batch(
    idx_list: list[int],
    computed_list: list[int],
    qlens: list[int],
    *,
    has_prefill: bool = False,
) -> SimpleNamespace:
    idx_np = np.array(idx_list, dtype=np.intp)
    computed_np = np.array(computed_list, dtype=np.int32)
    qsl_np = np.zeros(len(qlens) + 1, dtype=np.int32)
    qsl_np[1:] = np.cumsum(qlens, dtype=np.int32)
    return SimpleNamespace(
        num_reqs=len(idx_list),
        idx_mapping=torch.tensor(idx_list, dtype=torch.int32),
        idx_mapping_np=idx_np,
        num_computed_tokens_np=computed_np,
        query_start_loc=torch.from_numpy(qsl_np),
        query_start_loc_np=qsl_np,
        has_prefill=has_prefill,
    )


class TestIndexerTopkSM86Default:
    def test_sm86_prefers_per_row_by_default(self, monkeypatch):
        monkeypatch.delenv("VLLM_SM86_INDEXER_TOPK_PER_ROW", raising=False)
        monkeypatch.setattr(
            indexer_topk_mod.current_platform, "is_cuda", lambda: True
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform,
            "has_device_capability",
            lambda cap: False,  # SM86 < SM90
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform,
            "is_device_capability_family",
            lambda fam: False,
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform, "is_rocm", lambda: False
        )
        topk = indexer_topk_mod.SparseIndexerTopk(backend="auto")
        assert topk._prefer_sm86_per_row is True
        logits = torch.empty((4, 4096), dtype=torch.float32)
        assert topk._resolve_auto(logits, 2048, 4) == "per_row"
        assert topk._resolve_auto(logits, 2048, 512) == "per_row"
        assert topk._resolve_auto(logits, 128, 4) == "per_row"

    def test_sm86_env_zero_restores_persistent(self, monkeypatch):
        monkeypatch.setenv("VLLM_SM86_INDEXER_TOPK_PER_ROW", "0")
        monkeypatch.setattr(
            indexer_topk_mod.current_platform, "is_cuda", lambda: True
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform,
            "has_device_capability",
            lambda cap: False,
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform,
            "is_device_capability_family",
            lambda fam: False,
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform, "is_rocm", lambda: False
        )
        topk = indexer_topk_mod.SparseIndexerTopk(backend="auto")
        assert topk._prefer_sm86_per_row is False
        logits = torch.empty((4, 4096), dtype=torch.float32)
        assert topk._resolve_auto(logits, 2048, 4) == "persistent"
        assert topk._resolve_auto(logits, 128, 4) == "per_row"

    def test_sm90_keeps_persistent_by_default(self, monkeypatch):
        monkeypatch.delenv("VLLM_SM86_INDEXER_TOPK_PER_ROW", raising=False)
        monkeypatch.setattr(
            indexer_topk_mod.current_platform, "is_cuda", lambda: True
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform,
            "has_device_capability",
            lambda cap: cap <= 90,
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform,
            "is_device_capability_family",
            lambda fam: False,
        )
        monkeypatch.setattr(
            indexer_topk_mod.current_platform, "is_rocm", lambda: False
        )
        topk = indexer_topk_mod.SparseIndexerTopk(backend="auto")
        assert topk._prefer_sm86_per_row is False
        logits = torch.empty((512, 4096), dtype=torch.float32)
        # Small rows on SM90 take cooperative; large rows fall through to persistent.
        assert topk._resolve_auto(logits[:4], 2048, 4) == "cooperative"
        assert topk._resolve_auto(logits, 2048, 512) == "persistent"


def test_dead_arange_removed_from_sparse_attn_indexer():
    src = inspect.getsource(sai_mod._sparse_attn_indexer_bf16)
    assert "torch.arange(max_active" not in src


class TestSparseMQAMDReuse:
    def test_md_reuse_caches_sparse_mqa_group(self):
        build_calls = 0

        class FakeSparseBuilder:
            supports_decode_md_reuse = True
            supports_update_block_table = False

            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                nonlocal build_calls
                build_calls += 1
                return SimpleNamespace(tag="sparse_mqa", calls=build_calls)

        builder = FakeSparseBuilder()
        attn_group = SimpleNamespace(
            kv_cache_spec=object(),  # non-MambaSpec
            layer_names=["layer.sparse_mqa"],
            get_metadata_builder=lambda ubatch_idx=0: builder,
            build_metadata=lambda cam, ubatch_idx=0, **kw: builder.build(0, cam),
            create_metadata_builders=None,
        )
        # Ensure groups_with_metadata_builders recognizes our fake group
        kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace()])
        md_reuse = attn_utils.MDReuse()
        common_kwargs = dict(
            attn_groups=[[attn_group]],
            num_reqs=1,
            num_tokens=4,
            query_start_loc_gpu=torch.tensor([0, 4], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
            max_query_len=4,
            seq_lens=torch.tensor([128], dtype=torch.int32),
            max_seq_len=128,
            block_tables=[torch.zeros((1, 8), dtype=torch.int32)],
            slot_mappings=torch.zeros((1, 4), dtype=torch.int64),
            kv_cache_config=kv_cache_config,
            md_reuse=md_reuse,
        )
        # Patch groups_with_metadata_builders locally via real attribute on group
        orig_fn = attn_utils.groups_with_metadata_builders
        attn_utils.groups_with_metadata_builders = lambda gs: gs
        try:
            md1 = attn_utils.build_attn_metadata(**common_kwargs, md_reuse_key=("k", 1))
            assert build_calls == 1
            assert md1["layer.sparse_mqa"].calls == 1
            # Same key -> cache hit, builder.build NOT called again
            md2 = attn_utils.build_attn_metadata(**common_kwargs, md_reuse_key=("k", 1))
            assert build_calls == 1
            assert md2["layer.sparse_mqa"] is md1["layer.sparse_mqa"]
            # Bumped group version -> cache miss, rebuilds
            md3 = attn_utils.build_attn_metadata(**common_kwargs, md_reuse_key=("k", 2))
            assert build_calls == 2
            assert md3["layer.sparse_mqa"].calls == 2
        finally:
            attn_utils.groups_with_metadata_builders = orig_fn

    def test_md_reuse_skips_builder_without_flag(self):
        build_calls = 0

        class UnsupportedBuilder:
            supports_decode_md_reuse = False
            supports_update_block_table = False

            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                nonlocal build_calls
                build_calls += 1
                return SimpleNamespace(calls=build_calls)

        builder = UnsupportedBuilder()
        attn_group = SimpleNamespace(
            kv_cache_spec=object(),
            layer_names=["layer.other"],
            get_metadata_builder=lambda ubatch_idx=0: builder,
            build_metadata=lambda cam, ubatch_idx=0, **kw: builder.build(0, cam),
        )
        kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace()])
        md_reuse = attn_utils.MDReuse()
        orig_fn = attn_utils.groups_with_metadata_builders
        attn_utils.groups_with_metadata_builders = lambda gs: gs
        try:
            common_kwargs = dict(
                attn_groups=[[attn_group]],
                num_reqs=1,
                num_tokens=4,
                query_start_loc_gpu=torch.tensor([0, 4], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
                max_query_len=4,
                seq_lens=torch.tensor([128], dtype=torch.int32),
                max_seq_len=128,
                block_tables=[torch.zeros((1, 8), dtype=torch.int32)],
                slot_mappings=torch.zeros((1, 4), dtype=torch.int64),
                kv_cache_config=kv_cache_config,
                md_reuse=md_reuse,
                md_reuse_key=("k", 1),
            )
            attn_utils.build_attn_metadata(**common_kwargs)
            attn_utils.build_attn_metadata(**common_kwargs)
            assert build_calls == 2
        finally:
            attn_utils.groups_with_metadata_builders = orig_fn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestFusedNumAcceptedScatterCUDA:
    @pytest.mark.parametrize(
        "idx_list,num_sampled_list",
        [
            ([0], [0]),
            ([3], [1]),
            ([5], [4]),
            ([7, 2, -1, 11], [0, 1, 5, 8]),
        ],
    )
    def test_post_update_matches_scatter_kernel_bit_exact(
        self, idx_list, num_sampled_list
    ):
        device = torch.device("cuda:0")
        max_reqs = 16
        max_model_len = 32
        num_reqs = len(idx_list)

        idx_mapping = torch.tensor(idx_list, dtype=torch.int32, device=device)
        num_sampled = torch.tensor(num_sampled_list, dtype=torch.int32, device=device)
        num_rejected = torch.zeros(num_reqs, dtype=torch.int32, device=device)
        sampled_tokens = torch.arange(
            num_reqs * 8, dtype=torch.int32, device=device
        ).view(num_reqs, 8)
        query_start_loc = torch.arange(
            0, (num_reqs + 1) * 8, 8, dtype=torch.int32, device=device
        )

        # Reference: standalone _scatter_num_accepted_kernel
        ref_accepted = torch.full((max_reqs,), 99, dtype=torch.int32, device=device)
        _scatter_num_accepted_kernel[(num_reqs,)](
            idx_mapping, num_sampled, ref_accepted
        )

        # Fused: post_update with num_accepted_tokens_out
        fused_accepted = torch.full((max_reqs,), 99, dtype=torch.int32, device=device)
        num_computed = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        last_sampled = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        all_token_ids = torch.zeros(
            (max_reqs, max_model_len), dtype=torch.int32, device=device
        )
        total_len = torch.zeros(max_reqs, dtype=torch.int32, device=device)

        post_update(
            idx_mapping,
            num_computed,
            last_sampled,
            None,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
            num_accepted_tokens_out=fused_accepted,
        )
        torch.accelerator.synchronize()
        assert torch.equal(fused_accepted, ref_accepted)


class TestMambaAlignFastSkip:
    def test_first_step_confirms_then_skips_deep_inside_block(self, monkeypatch):
        state, ctx = _make_fake_mamba_state(monkeypatch=monkeypatch)
        pre_kernel_calls = 0

        class FakeKernel:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    nonlocal pre_kernel_calls
                    pre_kernel_calls += 1

                return _call

        monkeypatch.setattr(
            "vllm.v1.worker.gpu.model_states.mamba_hybrid.preprocess_mamba_align_fused_kernel",
            FakeKernel(),
        )
        # lag = 7 * 2 + 7 + 2 = 23. c_cpu = 200, qlen = 4 -> deep inside block 0.
        b1 = _make_batch([3], [200], [4])
        state.preprocess_state(b1, (), MagicMock(), torch.zeros(16, dtype=torch.int32))
        # First step must run preprocess + precopy to confirm block 0,
        # while postprocess is already proven safe to skip.
        assert pre_kernel_calls == 1
        assert ctx.run_fused_precopy.call_count == 1
        assert state._mamba_confirmed_block_idx[3] == 0
        assert state._postprocess_skip_align_idx is b1.idx_mapping

        # Postprocess skips both scatter (already scattered) and align kernel!
        state.postprocess_state(
            b1.idx_mapping,
            torch.tensor([2], dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            num_accepted_already_scattered=True,
        )
        assert ctx.run_fused_postprocess_align.call_count == 0
        # 1-shot token must be cleared!
        assert state._postprocess_skip_align_idx is None

        # Second step still deep inside block 0 -> skips BOTH preprocess and
        # postprocess!
        b2 = _make_batch([3], [204], [4])
        state.preprocess_state(b2, (), MagicMock(), torch.zeros(16, dtype=torch.int32))
        assert pre_kernel_calls == 1
        assert ctx.run_fused_precopy.call_count == 1
        state.postprocess_state(
            b2.idx_mapping,
            torch.tensor([3], dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            num_accepted_already_scattered=True,
        )
        assert ctx.run_fused_postprocess_align.call_count == 0

    @pytest.mark.parametrize(
        "c_cpu,qlen,expect_pre_skip,expect_post_skip",
        [
            # Near start (c_cpu <= lag=23): never skip either
            (10, 4, False, False),
            (23, 4, False, False),
            # c_cpu=26, qlen=4: pre_lo=6 (blk 0), post_lo=-1 (<1 -> no post skip)
            (26, 4, True, False),
            # Right before boundary 1600: c_cpu + qlen == 1600 crosses 1600!
            (1596, 4, True, False),
            # Crossing boundary 1600: hi_idx = 1 != lo_idx = 0 -> neither skips
            (1597, 4, False, False),
            (1600, 4, False, False),
            # Within lag after 1600: c_cpu=1619 -> pre_lo=1599 (blk 0 != blk 1)
            (1619, 4, False, False),
            # Exact transition: c_cpu=1620 -> pre_lo=1600 (blk 1), post_lo=1593 (blk 0)
            (1620, 4, True, False),
            # Past lag+qlen after 1600: c_cpu=1628 -> post_lo=1601 (blk 1)
            (1628, 4, True, True),
            # Exact boundary 3200
            (3196, 4, True, False),
            (3197, 4, False, False),
        ],
    )
    def test_boundary_conditions_conservative(
        self, monkeypatch, c_cpu, qlen, expect_pre_skip, expect_post_skip
    ):
        state, ctx = _make_fake_mamba_state(monkeypatch=monkeypatch)
        pre_kernel_calls = 0

        class FakeKernel:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    nonlocal pre_kernel_calls
                    pre_kernel_calls += 1

                return _call

        monkeypatch.setattr(
            "vllm.v1.worker.gpu.model_states.mamba_hybrid.preprocess_mamba_align_fused_kernel",
            FakeKernel(),
        )
        # Pre-seed confirmed block to match current expected block
        blk = max(c_cpu + qlen - 1, 0) // 1600
        state._mamba_confirmed_block_idx[2] = blk

        batch = _make_batch([2], [c_cpu], [qlen])
        state.preprocess_state(
            batch, (), MagicMock(), torch.zeros(16, dtype=torch.int32)
        )
        did_pre_skip = pre_kernel_calls == 0 and ctx.run_fused_precopy.call_count == 0
        assert did_pre_skip is expect_pre_skip

        state.postprocess_state(
            batch.idx_mapping,
            torch.tensor([1], dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            num_accepted_already_scattered=True,
        )
        did_post_skip = ctx.run_fused_postprocess_align.call_count == 0
        assert did_post_skip is expect_post_skip

    def test_prefill_and_env_zero_and_mismatched_idx_never_skip(self, monkeypatch):
        state, ctx = _make_fake_mamba_state(monkeypatch=monkeypatch)
        pre_kernel_calls = 0

        class FakeKernel:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    nonlocal pre_kernel_calls
                    pre_kernel_calls += 1

                return _call

        monkeypatch.setattr(
            "vllm.v1.worker.gpu.model_states.mamba_hybrid.preprocess_mamba_align_fused_kernel",
            FakeKernel(),
        )
        state._mamba_confirmed_block_idx[1] = 0
        # Prefill invalidates confirmation and runs kernels
        b_pf = _make_batch([1], [500], [16], has_prefill=True)
        state.preprocess_state(
            b_pf, (), MagicMock(), torch.zeros(16, dtype=torch.int32)
        )
        assert pre_kernel_calls == 1
        assert state._mamba_confirmed_block_idx[1] == -1
        assert state._postprocess_skip_align_idx is None

        # Mismatched idx_mapping tensor in postprocess must NOT skip
        b_dec = _make_batch([1], [520], [4], has_prefill=False)
        state.preprocess_state(
            b_dec, (), MagicMock(), torch.zeros(16, dtype=torch.int32)
        )
        assert state._postprocess_skip_align_idx is b_dec.idx_mapping
        other_idx = torch.tensor([1], dtype=torch.int32)
        state.postprocess_state(
            other_idx,
            torch.tensor([1], dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            num_accepted_already_scattered=True,
        )
        assert ctx.run_fused_postprocess_align.call_count == 1

        # Env=0 disables fast-skip completely
        state_off, ctx_off = _make_fake_mamba_state(
            fast_skip_env="0", monkeypatch=monkeypatch
        )
        state_off._mamba_confirmed_block_idx[1] = 0
        b_off = _make_batch([1], [520], [4], has_prefill=False)
        state_off.preprocess_state(
            b_off, (), MagicMock(), torch.zeros(16, dtype=torch.int32)
        )
        assert ctx_off.run_fused_precopy.call_count == 1
        state_off.postprocess_state(
            b_off.idx_mapping,
            torch.tensor([1], dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            num_accepted_already_scattered=True,
        )
        assert ctx_off.run_fused_postprocess_align.call_count == 1

    @pytest.mark.parametrize(
        "adaptive,pp_size,pcp_size,env_val,expected",
        [
            (False, 1, 1, "1", True),
            (True, 1, 1, "1", False),
            (False, 2, 1, "1", False),
            (False, 1, 2, "1", False),
            (False, 1, 1, "0", False),
        ],
    )
    def test_init_fast_skip_gating(
        self, monkeypatch, adaptive, pp_size, pcp_size, env_val, expected
    ):
        monkeypatch.setenv("VLLM_MAMBA_ALIGN_FAST_SKIP", env_val)
        vllm_cfg = SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=8,
                max_num_batched_tokens=64,
                async_scheduling=True,
                async_scheduling_depth=2,
            ),
            model_config=SimpleNamespace(
                max_model_len=2048,
                dtype=torch.bfloat16,
                get_inputs_embeds_size=lambda: 64,
                enable_prompt_embeds=False,
                supports_multimodal_inputs=False,
                is_mm_prefix_lm=False,
                is_encoder_decoder=False,
                uses_mrope=False,
                uses_xdrope_dim=0,
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=True,
                use_replayssm=False,
                use_kda_recoverssm=False,
                mamba_block_size=1600,
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp_size,
                prefill_context_parallel_size=pcp_size,
            ),
            speculative_config=SimpleNamespace(
                enable_adaptive_verification=adaptive,
            ),
            num_spec_tokens_for_verification=7,
            use_replayssm_trackers=False,
        )
        state = MambaHybridModelState(
            vllm_cfg, MagicMock(), None, torch.device("cpu")
        )
        assert state._mamba_align_fast_skip is expected

    def test_sparse_mqa_builder_supports_decode_md_reuse_flag(self):
        from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
            SparseMQAMetadataBuilder,
        )

        spec = SimpleNamespace(dtype=torch.bfloat16)
        for dcp_size, expected in ((1, True), (2, False)):
            vllm_cfg = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    decode_context_parallel_size=dcp_size
                ),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
                speculative_config=None,
                model_config=SimpleNamespace(),
            )
            builder = SparseMQAMetadataBuilder(
                spec, ["layer.0"], vllm_cfg, torch.device("cpu")
            )
            assert builder.supports_decode_md_reuse is expected
