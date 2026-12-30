# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for W10-9:
1. Step-0 kv_only_final_rows bypass inside FULL CUDA graphs (unified MTP).
2. Tuple-keyed (num_reqs, uniform_token_count) unified_graphs supporting K=7.
3. MTP Layer 40 BF16 router weight exact-representability conversion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.config.compilation import CUDAGraphMode
from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTP
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class _ConcreteSpeculator(TargetDependentARSpeculator):
    def load_draft_model(self, *args, **kwargs):
        raise NotImplementedError


class _FakeMTPModel:
    def __init__(self):
        self.config = type("C", (), {"num_hidden_layers": 1})()
        self.model = SimpleNamespace(do_not_compile=True)
        self.setter_calls: list[torch.Tensor | None] = []

    def set_kv_only_last_token_indices(self, indices: torch.Tensor | None):
        self.setter_calls.append(indices)


def _make_spec(last_idx: torch.Tensor, padding: torch.Tensor, *, graph_bypass: bool):
    r = last_idx.numel()
    spec = object.__new__(_ConcreteSpeculator)
    spec._mtp_prefill_row_bypass = True
    spec._mtp_prefill_row_bypass_graph = graph_bypass
    spec.model = _FakeMTPModel()
    spec.pcp_manager = None
    spec.last_token_indices = last_idx
    spec.input_buffers = SimpleNamespace(
        positions=torch.zeros(int(last_idx.max().item()) + 1, dtype=torch.int64)
    )
    spec.idx_mapping = torch.arange(r, dtype=torch.int64)
    spec.sample_src_positions = torch.zeros(r, dtype=torch.int64)
    spec._prefill_is_padding = padding
    spec.draft_tokens = torch.zeros((r, 4), dtype=torch.int64)
    spec.temperature = 1.0
    spec.seeds = 0
    spec.current_draft_step = 0
    spec.draft_logits = None
    spec.hidden_states = torch.zeros((r, 16))
    seen: dict[str, object] = {}

    def _run_model(
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp=None,
        cudagraph_runtime_mode=None,
        mm_inputs=None,
        input_hidden_states=None,
        is_padding=None,
    ):
        seen["is_padding"] = is_padding
        seen["mode"] = cudagraph_runtime_mode
        n = is_padding.shape[0] if is_padding is not None else num_tokens
        z = torch.zeros((n, 16))
        return z, z

    spec._run_model = _run_model
    spec.sample_draft = lambda hidden, *a, **kw: torch.full((r,), 9, dtype=torch.int64)
    spec._seen = seen
    return spec


def test_prefill_kv_only_bypass_active_in_full_cudagraph_mode():
    last_idx = torch.tensor([3, 7], dtype=torch.int64)
    padding = torch.zeros(16, dtype=torch.bool)
    padding[7] = True
    spec = _make_spec(last_idx, padding, graph_bypass=True)

    spec._prefill(
        2,
        16,
        None,
        None,
        None,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        skip_sample=False,
        allow_kv_only_bypass=True,
    )
    assert spec._seen["mode"] == CUDAGraphMode.FULL
    assert spec._seen["is_padding"] is not None
    assert torch.equal(spec._seen["is_padding"], padding[last_idx])
    assert len(spec.model.setter_calls) == 2
    assert torch.equal(spec.model.setter_calls[0], last_idx)
    assert spec.model.setter_calls[1] is None


def test_prefill_kv_only_bypass_disabled_in_full_graph_when_env_off():
    last_idx = torch.tensor([3, 7], dtype=torch.int64)
    padding = torch.zeros(16, dtype=torch.bool)
    spec = _make_spec(last_idx, padding, graph_bypass=False)

    spec._prefill(
        2,
        16,
        None,
        None,
        None,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        skip_sample=False,
        allow_kv_only_bypass=True,
    )
    assert spec._seen["is_padding"] is not None
    assert spec._seen["is_padding"].shape == (16,)
    assert spec.model.setter_calls == []


def test_prefill_kv_only_bypass_blocked_when_compiled():
    last_idx = torch.tensor([3], dtype=torch.int64)
    padding = torch.zeros(8, dtype=torch.bool)
    spec = _make_spec(last_idx, padding, graph_bypass=True)
    spec.model.model.do_not_compile = False

    spec._prefill(
        1,
        8,
        None,
        None,
        None,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        skip_sample=False,
        allow_kv_only_bypass=True,
    )
    assert spec._seen["is_padding"].shape == (8,)
    assert spec.model.setter_calls == []


def test_mtp_bf16_router_weight_exact_conversion_and_inexact_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_DFLOAT11_LATENT", "0")
    monkeypatch.setenv("VLLM_BF16_ROUTER_WEIGHT", "1")

    exact_w = torch.randn(512, 64, dtype=torch.bfloat16).to(torch.float32)
    inexact_w = exact_w.clone()
    inexact_w[0, 0] = 1.0001234  # Not exactly representable in BF16

    layer_ok = SimpleNamespace(
        mlp=SimpleNamespace(gate=SimpleNamespace(weight=nn.Parameter(exact_w.clone())))
    )
    layer_keep = SimpleNamespace(
        mlp=SimpleNamespace(
            gate=SimpleNamespace(weight=nn.Parameter(inexact_w.clone()))
        )
    )

    mtp = object.__new__(Mistral5MTP)
    mtp.model = SimpleNamespace(layers={"40": layer_ok, "41": layer_keep})
    mtp._apply_mtp_latent_df12_and_bf16_router()

    assert layer_ok.mlp.gate.weight.dtype == torch.bfloat16
    assert torch.equal(layer_ok.mlp.gate.weight.to(torch.float32), exact_w)
    assert layer_keep.mlp.gate.weight.dtype == torch.float32
    assert torch.equal(layer_keep.mlp.gate.weight, inexact_w)


def test_tuple_keyed_unified_graphs_support_both_k3_and_k7():
    """Verify capture() selects both (num_reqs, 4) and (num_reqs, 8) keys."""
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    prefill_graphs = {
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=4,
            num_reqs=1,
            uniform_token_count=4,
            num_active_loras=0,
            num_ubatches=1,
        ): object(),
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=8,
            num_reqs=1,
            uniform_token_count=8,
            num_active_loras=0,
            num_ubatches=1,
        ): object(),
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=16,
            num_reqs=4,
            uniform_token_count=4,
            num_active_loras=0,
            num_ubatches=1,
        ): object(),
    }
    decode_graphs = {
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=1,
            num_reqs=1,
            uniform_token_count=1,
            num_active_loras=0,
            num_ubatches=1,
        ): object(),
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=4,
            num_reqs=4,
            uniform_token_count=1,
            num_active_loras=0,
            num_ubatches=1,
        ): object(),
    }

    captured_keys: list[tuple[int, int]] = []
    prefill_mgr = SimpleNamespace(
        graphs=prefill_graphs,
        unified_graphs={},
        capture_unified=lambda keys, create_fn, reset_fn: captured_keys.extend(keys),
    )
    decode_mgr = SimpleNamespace(graphs=decode_graphs)

    spec = object.__new__(_ConcreteSpeculator)
    spec._unified_mtp_graph_enabled = True
    spec._unified_mtp_max_reqs = 16
    spec._mtp_prefill_row_bypass_graph = True
    spec.can_reuse_target_attn_metadata = True
    spec.supports_decode_metadata_update = True
    spec.early_exit = None
    spec.dp_size = 1
    spec.pcp_manager = None
    spec.eplb_state = None
    spec.vllm_config = SimpleNamespace(num_spec_tokens_for_verification=7)
    spec.speculative_config = SimpleNamespace(
        uses_dynamic_speculative_decoding=lambda: False
    )
    spec.prefill_cudagraph_manager = prefill_mgr
    spec.decode_cudagraph_manager = decode_mgr
    spec.get_decode_capture_steps = lambda: 3
    spec._prefill_capture_inputs = lambda: (None, None)
    spec._prefill_capture_slot_mappings = lambda: None

    # Bypass super().capture() by calling the unified capture selection directly
    # via the same TargetDependentARSpeculator.capture with super stubbed.
    import vllm.v1.worker.gpu.spec_decode.autoregressive.speculator as ar_mod

    orig_capture = ar_mod.AutoRegressiveSpeculator.capture
    ar_mod.AutoRegressiveSpeculator.capture = lambda self: None
    try:
        TargetDependentARSpeculator.capture(spec)
    finally:
        ar_mod.AutoRegressiveSpeculator.capture = orig_capture

    assert captured_keys == [(4, 4), (1, 8), (1, 4)]
