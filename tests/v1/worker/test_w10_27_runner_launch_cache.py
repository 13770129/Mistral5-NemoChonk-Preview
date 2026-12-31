# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W10-27 unit tests: eager inter-round runner launch elimination.

Covers:
1. BlockTables.gather_block_tables version-cached skip (hits, misses on
   append_block_ids / apply_staged_writes / idx_mapping / padding /
   get_dummy_block_tables / sliding window / env=0 fallback).
2. InputBuffers._is_padding_state skip + invalidation on dummy batch.
3. MambaHybridModelState aligned_state_indices cache hit/miss + zero-alloc
   index_select for num_accepted_tokens.
4. SamplingStates.min_p_version + Speculator.prepare_propose min_p copy skip.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def test_block_tables_gather_cache_hit_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_BLOCK_TABLE_GATHER_CACHE", "1")
    dev = torch.device("cuda:0")
    bt = BlockTables(
        block_sizes=[64, 1600],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[16, 4],
        device=dev,
    )
    bt.append_block_ids(0, ([1, 2, 3], [5]), overwrite=True)
    bt.append_block_ids(1, ([4, 5], [6]), overwrite=True)
    bt.apply_staged_writes()

    idx0_np = np.array([0], dtype=np.int32)
    idx0_gpu = torch.tensor([0], dtype=torch.int64, device=dev)

    call_count = 0
    orig_kernel = __import__(
        "vllm.v1.worker.gpu.block_table", fromlist=["_gather_block_tables_kernel"]
    )._gather_block_tables_kernel

    class _SpyKernel:
        def __getitem__(self, grid):
            nonlocal call_count
            call_count += 1
            return orig_kernel[grid]

    with patch(
        "vllm.v1.worker.gpu.block_table._gather_block_tables_kernel",
        _SpyKernel(),
    ):
        # Step 1: cold miss -> runs kernel
        out1 = bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        assert call_count == 1
        assert out1[0][0, :3].tolist() == [1, 2, 3]
        assert out1[1][0, :1].tolist() == [5]

        # Step 2: identical batch & versions -> cache HIT (0 launches)
        out2 = bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        assert call_count == 1
        assert torch.equal(out2[0], out1[0]) and torch.equal(out2[1], out1[1])

        # Step 3: padded num_reqs_padded changes 1 -> 2 -> MISS, zeros row 1
        out3 = bt.gather_block_tables(idx0_gpu, 2, idx_mapping_np=idx0_np)
        assert call_count == 2
        assert out3[0][1].sum().item() == 0

        # Step 4: same padded batch -> HIT
        bt.gather_block_tables(idx0_gpu, 2, idx_mapping_np=idx0_np)
        assert call_count == 2

        # Step 5: new block appended & staged -> MISS, reflects new block ID
        bt.append_block_ids(0, ([9], []), overwrite=False)
        bt.apply_staged_writes()
        out5 = bt.gather_block_tables(idx0_gpu, 2, idx_mapping_np=idx0_np)
        assert call_count == 3
        assert out5[0][0, :4].tolist() == [1, 2, 3, 9]

        # Step 6: get_dummy_block_tables invalidates cache -> MISS
        bt.get_dummy_block_tables(2)
        out6 = bt.gather_block_tables(idx0_gpu, 2, idx_mapping_np=idx0_np)
        assert call_count == 4
        assert out6[0][0, :4].tolist() == [1, 2, 3, 9]

        # Step 7: switching batch size 2 -> 1 clears dirty row 1 -> MISS
        idx01_np = np.array([0, 1], dtype=np.int32)
        idx01_gpu = torch.tensor([0, 1], dtype=torch.int64, device=dev)
        out7 = bt.gather_block_tables(idx01_gpu, 2, idx_mapping_np=idx01_np)
        assert call_count == 5
        assert out7[0][1, :2].tolist() == [4, 5]

        out8 = bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        assert call_count == 6
        assert bt.input_block_tables[0][1].sum().item() == 0
        assert out8[0][0, :4].tolist() == [1, 2, 3, 9]

        # Step 8: steady-state hit after shrink
        bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        assert call_count == 6

        # Step 9: call without idx_mapping_np -> MISS & invalidates
        bt.gather_block_tables(idx0_gpu, 1)
        assert call_count == 7
        bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        assert call_count == 8


def test_block_tables_gather_cache_disabled_by_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_BLOCK_TABLE_GATHER_CACHE", "0")
    dev = torch.device("cuda:0")
    bt = BlockTables(
        block_sizes=[64],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[8],
        device=dev,
    )
    assert not bt._gather_cache_enabled
    bt.append_block_ids(0, ([1],), overwrite=True)
    bt.apply_staged_writes()
    idx0_np = np.array([0], dtype=np.int32)
    idx0_gpu = torch.tensor([0], dtype=torch.int64, device=dev)

    call_count = 0
    orig_kernel = __import__(
        "vllm.v1.worker.gpu.block_table", fromlist=["_gather_block_tables_kernel"]
    )._gather_block_tables_kernel

    class _SpyKernel:
        def __getitem__(self, grid):
            nonlocal call_count
            call_count += 1
            return orig_kernel[grid]

    with patch(
        "vllm.v1.worker.gpu.block_table._gather_block_tables_kernel",
        _SpyKernel(),
    ):
        bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        assert call_count == 2


def test_input_buffers_is_padding_invalidation() -> None:
    dev = torch.device("cuda:0")
    bufs = InputBuffers(max_num_reqs=4, max_num_tokens=16, device=dev)
    assert bufs._is_padding_state is None
    bufs._is_padding_state = (4, 4)
    # Dummy batch resets _is_padding_state to None so next prepare_inputs refills.
    InputBatch.make_dummy(
        num_reqs=1,
        num_tokens=4,
        input_buffers=bufs,
        is_padding=True,
    )
    assert bufs._is_padding_state is None
    assert bufs.is_padding[:4].all().item()


def test_sampling_states_min_p_version_and_speculator_skip() -> None:
    dev = torch.device("cuda:0")
    ss = SamplingStates(max_num_reqs=4, vocab_size=1024)
    assert ss.min_p_version == 0
    ss.apply_staged_writes()
    assert ss.min_p_version == 1
    # Repeated apply_staged_writes without new add_request keeps version steady.
    ss.apply_staged_writes()
    assert ss.min_p_version == 1

    class _ConcreteSpec(DraftModelSpeculator):
        def load_draft_model(self):
            pass

        def init_cudagraph_manager(self):
            pass

        def capture(self, *args, **kwargs):
            pass

        def propose(self, *args, **kwargs):
            pass

    spec = object.__new__(_ConcreteSpec)
    spec.use_draft_min_p = True
    spec.min_p = torch.zeros(4, dtype=torch.float32, device=dev)
    spec._synced_min_p_version = -1
    spec.early_exit = None
    spec.acceptance_estimator = None
    spec.draft_watermarker = None
    spec.draft_logits = None

    sampler = SimpleNamespace(sampling_states=ss)
    ib = SimpleNamespace(
        num_draft_tokens=0,
        idx_mapping=torch.tensor([0], dtype=torch.int64, device=dev),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )

    copy_calls = 0
    orig_copy = spec.min_p.copy_

    def _spy_copy(src):
        nonlocal copy_calls
        copy_calls += 1
        return orig_copy(src)

    with patch.object(spec, "min_p") as mock_min_p:
        mock_min_p.copy_.side_effect = _spy_copy
        # Step 1: initial sync copies
        spec.prepare_propose(ib, None, None, sampler)
        assert copy_calls == 1
        # Step 2: unchanged min_p_version -> skipped!
        spec.prepare_propose(ib, None, None, sampler)
        assert copy_calls == 1
        # Step 3: new request added & staged -> version bumps -> copies again
        ss.add_request(0, SamplingParams(temperature=0.7, min_p=0.05))
        ss.apply_staged_writes()
        assert ss.min_p_version == 2
        spec.prepare_propose(ib, None, None, sampler)
        assert copy_calls == 2
        # Step 4: steady again -> skipped!
        spec.prepare_propose(ib, None, None, sampler)
        assert copy_calls == 2


def test_mamba_hybrid_aligned_indices_cache_hit_and_invalidation() -> None:
    dev = torch.device("cuda:0")
    bt = BlockTables(
        block_sizes=[64, 1600],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[16, 4],
        device=dev,
    )
    bt.append_block_ids(0, ([1, 2], [7, 8]), overwrite=True)
    bt.apply_staged_writes()

    # Build a minimal MambaHybridModelState stub exercising prepare_attn_metadata
    # aligned_state_indices caching + index_select path.
    st = object.__new__(MambaHybridModelState)
    st.device = dev
    st.max_num_reqs = 4
    st.prefix_caching = True
    st.num_speculative_tokens = 3
    st.num_accepted_tokens_gpu = torch.tensor(
        [2, 3, 1, 1], dtype=torch.int32, device=dev
    )
    st._mamba_num_accepted_tokens_batch = torch.ones(
        4, dtype=torch.int32, device=dev
    )
    st._use_replayssm_trackers = False
    st.recoverssm = None
    st._md_block_tables = bt
    st._md_mamba_groups = (1,)
    st._md_reuse = None
    st._mamba_align_fast_skip = True
    st._mamba_confirmed_block_idx = np.full(4, -1, dtype=np.int32)
    st._aligned_indices_cache_key = None
    st.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1048576),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, async_scheduling_depth=2
        ),
    )

    aligned_buf = torch.zeros((1, 4, 2), dtype=torch.int32, device=dev)
    compute_calls = 0

    def _fake_compute(seq_lens: torch.Tensor, num_reqs: int) -> torch.Tensor:
        nonlocal compute_calls
        compute_calls += 1
        aligned_buf[:, :num_reqs, 0] = 7
        aligned_buf[:, :num_reqs, 1] = 8
        return aligned_buf[:, :num_reqs]

    st._mamba_ctx = SimpleNamespace(
        mamba_group_ids=(1,),
        block_size=1600,
        aligned_state_indices=aligned_buf,
        compute_aligned_state_indices=_fake_compute,
    )

    builder = SimpleNamespace(mamba_aligned_state_indices=None)
    grp_mamba = SimpleNamespace(get_metadata_builder=lambda _: builder)
    attn_groups = [[], [grp_mamba]]

    def _make_ib(computed: int, qlen: int = 4, has_prefill: bool = False):
        return SimpleNamespace(
            num_reqs=1,
            num_reqs_after_padding=1,
            num_tokens=qlen,
            num_tokens_after_padding=qlen,
            idx_mapping=torch.tensor([0], dtype=torch.int64, device=dev),
            idx_mapping_np=np.array([0], dtype=np.int32),
            query_start_loc=torch.tensor([0, qlen], dtype=torch.int32, device=dev),
            query_start_loc_np=np.array([0, qlen], dtype=np.int32),
            seq_lens=torch.tensor([computed + qlen], dtype=torch.int32, device=dev),
            seq_lens_cpu_upper_bound=torch.tensor(
                [computed + qlen], dtype=torch.int32
            ),
            num_computed_tokens_np=np.array([computed], dtype=np.int32),
            num_scheduled_tokens=np.array([qlen], dtype=np.int32),
            num_draft_tokens_per_req=np.array([qlen - 1], dtype=np.int32),
            is_prefilling_np=np.array([has_prefill], dtype=np.bool_),
            prefill_runs_as_decode_np=None,
            has_prefill=has_prefill,
            pcp=None,
            num_admitted_draft_tokens=None,
            max_query_len=qlen,
            mamba_prefill_checkpoints=None,
            dcp_local_seq_lens=None,
            positions=torch.zeros(qlen, dtype=torch.int64, device=dev),
            prompt_lens=None,
        )

    with patch(
        "vllm.v1.worker.gpu.model_states.mamba_hybrid.build_attn_metadata",
        MagicMock(return_value={}),
    ):
        from vllm.config.compilation import CUDAGraphMode

        sm = torch.empty((2, 4), dtype=torch.int64, device=dev)

        # Step 1: deterministic inside block 0 (computed=200 > lag=11) -> MISS
        st.prepare_attn(
            _make_ib(200), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 1
        assert st._mamba_num_accepted_tokens_batch[0].item() == 2

        # Step 2: still inside block 0 (computed=204) -> HIT (0 Triton launches!)
        st.prepare_attn(
            _make_ib(204), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 1
        assert builder.mamba_aligned_state_indices[0, 0].item() == 7

        # Step 3: attention-only block append (group 0, NOT mamba group 1) -> STILL HIT!
        bt.append_block_ids(0, ([3], []), overwrite=False)
        bt.apply_staged_writes()
        st.prepare_attn(
            _make_ib(208), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 1

        # Step 4: near 1600-token Mamba boundary (computed=1602, lo=0 != hi=1) -> MISS
        st.prepare_attn(
            _make_ib(1602), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 2
        assert st._aligned_indices_cache_key is None

        # Step 5: Mamba block version bump (group 1) invalidates cache -> MISS
        st.prepare_attn(
            _make_ib(1700), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 3
        bt.append_block_ids(0, ([], [9]), overwrite=False)
        bt.apply_staged_writes()
        st.prepare_attn(
            _make_ib(1704), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 4

        # Step 6: get_dummy_block_tables + non-capture dummy run (context_len > lag)
        # must NEVER poison _aligned_indices_cache_key for the next real step!
        bt.get_dummy_block_tables(1)
        assert bt._input_tables_are_dummy
        st.prepare_attn(
            _make_ib(1708), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 5
        assert st._aligned_indices_cache_key is None

        # Real gather clears _input_tables_are_dummy; next real prepare_attn
        # MUST recompute (not hit dummy data!), then cache cleanly.
        idx0_np = np.array([0], dtype=np.int32)
        idx0_gpu = torch.tensor([0], dtype=torch.int64, device=dev)
        bt.gather_block_tables(idx0_gpu, 1, idx_mapping_np=idx0_np)
        assert not bt._input_tables_are_dummy
        st.prepare_attn(
            _make_ib(1708), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 6
        assert st._aligned_indices_cache_key is not None
        st.prepare_attn(
            _make_ib(1712), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 6

        # Step 7: replacing _mamba_ctx (as in initialize_kv_cache) invalidates key
        st._mamba_ctx = SimpleNamespace(
            mamba_group_ids=(1,),
            block_size=1600,
            aligned_state_indices=torch.zeros((1, 4, 2), dtype=torch.int32, device=dev),
            compute_aligned_state_indices=_fake_compute,
        )
        st.prepare_attn(
            _make_ib(1712), CUDAGraphMode.FULL, (), sm, attn_groups, None
        )
        assert compute_calls == 7
