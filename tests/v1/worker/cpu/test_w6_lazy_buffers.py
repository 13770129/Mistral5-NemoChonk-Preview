# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression tests for W6-1 lazy buffers.

Covers:
- `dummy_inputs_embeds` serving from the pre-allocated `inputs_embeds`
  buffer (never `None`) on both the MM and non-MM paths.
- `TargetDependentARSpeculator` keeping its `hidden_states` buffer fixed at
  the capture/max_num_reqs-aware allocation, passing larger eager-prefill
  hidden states straight through instead of reallocating (which would
  invalidate captured-graph pointers).
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    _bounded_verify_curve,
)
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class _FakeEncoderRunner:
    def __init__(self, buffer: torch.Tensor | None):
        self.inputs_embeds = buffer


class _FakeEmbedder:
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(input_ids.shape[0], 4, dtype=torch.float32)


def _make_state(mm: bool, buffer: torch.Tensor | None) -> DefaultModelState:
    state = object.__new__(DefaultModelState)
    state.supports_mm_inputs = mm
    state.encoder_runner = _FakeEncoderRunner(buffer)
    state.inputs_embeds = buffer
    state.model = _FakeEmbedder()
    return state


def test_dummy_inputs_embeds_mm_preallocated():
    state = _make_state(mm=True, buffer=torch.zeros(64, 4))
    out = state.dummy_inputs_embeds(8)
    assert out.shape == (8, 4)
    out2 = state.dummy_inputs_embeds(8, torch.arange(5))
    assert out2.shape == (8, 4)
    assert torch.equal(out2[:5], torch.zeros(5, 4))


def test_dummy_inputs_embeds_non_mm_preallocated():
    state = _make_state(mm=False, buffer=torch.zeros(64, 4))
    out = state.dummy_inputs_embeds(8)
    assert out.shape == (8, 4)
    assert state.inputs_embeds.shape == (64, 4)


def test_dummy_inputs_embeds_buffer_present():
    state = _make_state(mm=True, buffer=torch.zeros(64, 4))
    out = state.dummy_inputs_embeds(8)
    assert out.shape == (8, 4)
    out2 = state.dummy_inputs_embeds(8, torch.arange(5))
    assert out2.shape == (8, 4)
    assert torch.equal(out2[:5], torch.zeros(5, 4))


class _ConcreteSpeculator(TargetDependentARSpeculator):

    def load_draft_model(self, *args, **kwargs):
        return None


class _ConcreteDraftSpeculator(DraftModelSpeculator):

    def capture(self, *args, **kwargs):
        raise NotImplementedError

    def init_cudagraph_manager(self, *args, **kwargs):
        raise NotImplementedError

    def propose(self, *args, **kwargs):
        raise NotImplementedError

    def load_draft_model(self, *args, **kwargs):
        raise NotImplementedError


def test_mtp_per_slot_suffix_merge():
    # Calls the production merge in mtp/speculator.py directly.
    # valid_slots = use_suffix & (k < num_valid). Sub-threshold matches
    # (use_suffix=False) must never overwrite MTP drafts, even when
    # num_valid > 0.
    num_reqs, n = 2, 4
    threshold = 2
    draft = torch.full((num_reqs, n), 7)
    suffix = SimpleNamespace(
        match_lens=torch.tensor([3, 1]),
        num_valid=torch.tensor([1, 3]),
        drafts=torch.tensor([[9, 9, 9, 9], [8, 8, 8, 8]]),
    )
    use_suffix = suffix.match_lens[:num_reqs] >= threshold
    merged, valid_slots = MTPSpeculator._merge_suffix_drafts(
        draft, suffix, num_reqs, n, use_suffix
    )
    # req0 (suffix active, num_valid=1): only slot 0 overwritten.
    assert merged[0].tolist() == [9, 7, 7, 7]
    # req1 (sub-threshold even though num_valid=3): nothing overwritten.
    assert merged[1].tolist() == [7, 7, 7, 7]
    # The confidence mask returned by production matches the spec.
    expected_mask = use_suffix.unsqueeze(1) & (
        torch.arange(n)[None, :]
        < suffix.num_valid[:num_reqs].unsqueeze(1)
    )
    assert torch.equal(valid_slots, expected_mask)


def test_effective_draft_temperature_buffer_reuse():
    # Exercises the production RHEO gate in _maybe_predict_acceptance:
    # scaling only when 0 < alpha < 1, use_exact_ze is set, and no
    # watermarker is present; the preallocated _eff_temperature buffer is
    # reused and passed down.
    dtype = torch.float32
    computed = []

    class _FakeEstimator:

        def predict(self, logits, idx_mapping, draft_step, probs, eff_temp):
            computed.append(eff_temp)

    spec = object.__new__(_ConcreteDraftSpeculator)
    spec.acceptance_estimator = _FakeEstimator()
    spec.draft_token_confidence_probs = torch.zeros(2, 4)
    spec._eff_temperature = torch.empty((), dtype=dtype)
    spec.temperature = torch.ones((), dtype=dtype)
    spec.draft_rheo_alpha = 0.8
    spec.use_exact_ze = True
    spec.draft_watermarker = None

    logits = torch.zeros(2, 100, dtype=dtype)
    idx_mapping = torch.zeros(2, dtype=torch.long)
    draft_step = torch.zeros(2, dtype=torch.long)

    spec._maybe_predict_acceptance(logits, idx_mapping, draft_step)
    eff = computed[-1]
    assert eff is spec._eff_temperature
    assert eff.item() == pytest.approx(0.8)

    # use_exact_ze=False disables scaling.
    spec.use_exact_ze = False
    spec._maybe_predict_acceptance(logits, idx_mapping, draft_step)
    assert computed[-1] is spec.temperature

    # Watermarker present disables scaling.
    spec.use_exact_ze = True
    spec.draft_watermarker = object()
    spec._maybe_predict_acceptance(logits, idx_mapping, draft_step)
    assert computed[-1] is spec.temperature

    # Alpha >= 1 disables scaling.
    spec.draft_watermarker = None
    spec.draft_rheo_alpha = 1.0
    spec._maybe_predict_acceptance(logits, idx_mapping, draft_step)
    assert computed[-1] is spec.temperature


def test_speculator_hidden_states_fixed_buffer():
    spec = object.__new__(_ConcreteSpeculator)
    spec.hidden_size = 4
    spec.dtype = torch.float32
    spec.device = torch.device("cpu")
    spec.hidden_states = torch.zeros(32, 4)

    # Within the fixed capture-sized buffer: copies in and signals using the
    # internal buffer (None) for the forward pass.
    src = torch.ones(16, 4)
    assert spec._select_hidden_states_input(
        spec.hidden_states, 16, src
    ) is None
    assert torch.equal(spec.hidden_states[:16], torch.ones(16, 4))
    assert spec.hidden_states.shape == (32, 4)

    # Eager prefills beyond the capture-sized buffer pass the target model's
    # tensor straight through; the fixed buffer is never reallocated.
    big = torch.full((64, 4), 2.0)
    out = spec._select_hidden_states_input(spec.hidden_states, 64, big)
    assert out is big
    assert spec.hidden_states.shape == (32, 4)


def test_bounded_verify_curve():
    # Cold-start profiling inflates large widths: cap at 3x cheapest and
    # enforce monotonicity so argmax(E[accept]/cost) sees warm costs.
    bounded = _bounded_verify_curve([(1, 10.0), (2, 12.0), (4, 40.0)])
    assert [c for _, c in bounded] == [10.0, 12.0, 30.0]
    # Non-monotonic input is monotonized.
    up = _bounded_verify_curve([(1, 20.0), (2, 10.0)])
    assert [c for _, c in up] == [20.0, 20.0]
    # Degenerate zero baseline stays untouched.
    zero = _bounded_verify_curve([(1, 0.0), (2, 5.0)])
    assert zero == [(1, 0.0), (2, 5.0)]
    assert _bounded_verify_curve([]) == []


def test_speculator_hidden_states_rows_covers_max_num_reqs():
    # When max_num_seqs exceeds the cudagraph-capture size, the fixed buffer
    # must still span max_num_reqs rows: the decode path writes one row per
    # request, so an undersized buffer would be OOB in the Triton kernels.
    spec = object.__new__(_ConcreteSpeculator)
    spec.max_num_reqs = 64
    spec.max_num_tokens = 4096
    assert spec._hidden_states_rows(cudagraph_max=16) == 64
    assert spec._hidden_states_rows(cudagraph_max=4096) == 4096
    # Capture sizes above the token cap are clamped by max_num_tokens.
    assert spec._hidden_states_rows(cudagraph_max=8192) == 4096
    spec.max_num_reqs = 4
    assert spec._hidden_states_rows(cudagraph_max=32) == 32
