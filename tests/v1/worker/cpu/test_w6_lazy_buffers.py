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

import torch

from vllm.v1.worker.gpu.model_states.default import DefaultModelState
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
