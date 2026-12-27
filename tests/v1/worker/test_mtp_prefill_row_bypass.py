from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.config.compilation import CUDAGraphMode
from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa
from vllm.models.mistral.mistral_large5.nvidia.mtp import (
    MistralLarge5MTPDecoderLayer,
    MistralLarge5MTPModel,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class _ConcreteSpeculator(TargetDependentARSpeculator):

    def load_draft_model(self, *args, **kwargs):
        raise NotImplementedError

H = 16
T = 8


class _RMSNorm(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(H))

    def forward(self, x):
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        return x * norm * self.weight


class _RMSNormAdd(nn.Module):
    """Two-arg norm matching the MTP post-attention/final norm contract.

    The real MTP norms return a (normed, residual) pair; the second
    element is passed on as the new residual.
    """

    def __init__(self):
        super().__init__()
        self.norm = _RMSNorm()

    def forward(self, x, residual):
        return self.norm(x + residual), residual


class _Scale(nn.Module):
    """Elementwise deterministic stand-in for a linear layer: the same
    per-feature scaling applies row-independently, so any row subset
    computes bit-identical values."""

    def __init__(self, factor=2.0):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x * self.factor


class _RecordScale(_Scale):

    def __init__(self, factor=2.0):
        super().__init__(factor)
        self.num_calls = 0
        self.rows_seen = 0

    def forward(self, x):
        self.num_calls += 1
        self.rows_seen = x.shape[0]
        return super().forward(x)


class _TupleScale(_RecordScale):
    """qkv_proj stand-in: vLLM parallel linear returns (out, weight).

    The real attention forward splits qkv into [q_size, kv_size, v_size]
    (each H), so the fake projection must emit 3*H features.
    """

    def forward(self, x):
        out = super().forward(x)
        return torch.cat([out, out, out], dim=-1), None


class _EagleLinear(nn.Module):
    """Deterministic two-input projection (inputs_embeds, hidden_states)."""

    def forward(self, inputs_embeds, hidden_states):
        return (inputs_embeds[..., :H] + hidden_states) * 0.5


class _RecordAttn:
    """KV-write stand-in: records that it saw all T rows and returns a
    deterministic per-row function of q/k/v."""

    def __init__(self):
        self.num_calls = 0
        self.rows_seen = 0

    def __call__(self, q, k, v):
        self.num_calls += 1
        self.rows_seen = k.shape[0]
        return q + k + v


def _make_attention():
    attn = object.__new__(MistralSparseMQAAttention)
    nn.Module.__init__(attn)
    attn.qkv_proj = _TupleScale(1.5)
    attn.o_proj = _RecordScale(2.0)
    attn.q_size = H
    attn.kv_size = H
    attn.v_size = H
    attn.indexer = None
    attn.skip_topk = False
    attn._kv_only_final_rows = None
    attn.attn = _RecordAttn()
    return attn


def _make_layer():
    layer = object.__new__(MistralLarge5MTPDecoderLayer)
    nn.Module.__init__(layer)
    layer.input_layernorm = _RMSNorm()
    layer.self_attn = _make_attention()
    layer.post_attention_layernorm = _RMSNormAdd()
    layer.mlp = _Scale(3.0)
    layer.has_shortcut = True
    layer._kv_only_final_rows = None
    return layer


def _make_model():
    model = object.__new__(MistralLarge5MTPModel)
    nn.Module.__init__(model)
    model.config = type("C", (), {"num_hidden_layers": 1})()
    model.layer_offset = 0
    model.layers = {"0": _make_layer()}
    model.norm = _RMSNormAdd()
    model.eagle_linear = _EagleLinear()
    model.norm_e = None
    model.norm_h = None
    model._kv_only_last_token_indices = None
    model._layer_sliced = False
    return model


@pytest.fixture
def _patch_call_row_parallel(monkeypatch):
    monkeypatch.setattr(
        sparse_mqa, "call_row_parallel",
        lambda module, x: (module(x), None),
    )


def test_bypass_bit_exact_final_rows(_patch_call_row_parallel):
    model = _make_model()
    inputs_embeds = torch.randn(T, 2 * H)
    hidden = torch.randn(T, H)

    full = model.forward(None, None, hidden, inputs_embeds)
    assert full.shape == (T, H)

    final_idx = torch.tensor([2, 5, 7], dtype=torch.int64)
    model.set_kv_only_last_token_indices(final_idx)
    bypass = model.forward(None, None, hidden, inputs_embeds)
    assert bypass.shape == (3, H)
    # Torch.equal: bit-exact, not close().
    assert torch.equal(bypass, full[final_idx])

    # State-carrying KV path saw all T rows; the per-row tail ran only on
    # the 3 final rows.
    attn = model.layers["0"].self_attn
    assert attn.attn.rows_seen == T
    assert attn.o_proj.rows_seen == 3


def test_bypass_zero_final_rows_skips_tail(_patch_call_row_parallel):
    model = _make_model()
    inputs_embeds = torch.randn(T, 2 * H)
    hidden = torch.randn(T, H)

    model.set_kv_only_last_token_indices(
        torch.empty(0, dtype=torch.int64)
    )
    out = model.forward(None, None, hidden, inputs_embeds)
    assert out.shape == (0, H)
    attn = model.layers["0"].self_attn
    assert attn.attn.rows_seen == T
    assert attn.o_proj.rows_seen == 0


def test_bypass_inactive_full_width(_patch_call_row_parallel):
    model = _make_model()
    inputs_embeds = torch.randn(T, 2 * H)
    hidden = torch.randn(T, H)

    model.set_kv_only_last_token_indices(None)
    out = model.forward(None, None, hidden, inputs_embeds)
    assert out.shape == (T, H)
    attn = model.layers["0"].self_attn
    assert attn.o_proj.rows_seen == T


def test_setter_clears_stale_indices(_patch_call_row_parallel):
    model = _make_model()
    model.set_kv_only_last_token_indices(
        torch.tensor([1], dtype=torch.int64)
    )
    attn = model.layers["0"].self_attn
    assert attn._kv_only_final_rows is not None
    model.set_kv_only_last_token_indices(None)
    assert attn._kv_only_final_rows is None


class _FakeMTPModel:
    """Minimal inner-model stand-in for the speculator bypass wiring."""

    def __init__(self):
        self.config = type("C", (), {"num_hidden_layers": 1})()
        self.setter_calls = []

    def set_kv_only_last_token_indices(self, indices):
        self.setter_calls.append(indices)


def _make_bypass_spec(last_idx, padding, hidden=H):
    r = last_idx.numel()
    spec = object.__new__(_ConcreteSpeculator)
    spec._mtp_prefill_row_bypass = True
    spec.model = _FakeMTPModel()
    spec.pcp_manager = None
    spec.last_token_indices = last_idx
    spec.input_buffers = SimpleNamespace(
        positions=torch.zeros(
            last_idx.max().item() + 1, dtype=torch.int64
        )
    )
    spec.idx_mapping = torch.arange(r, dtype=torch.int64)
    spec.sample_src_positions = torch.zeros(r, dtype=torch.int64)
    spec._prefill_is_padding = padding
    spec.draft_tokens = torch.zeros((r, 4), dtype=torch.int64)
    spec.temperature = 1.0
    spec.seeds = 0
    spec.current_draft_step = 0
    spec.draft_logits = None
    spec.hidden_states = torch.zeros((r, hidden))
    seen = {}

    def _run_model(num_tokens, attn_metadata, slot_mappings,
                   num_tokens_across_dp=None, cudagraph_runtime_mode=None,
                   mm_inputs=None, input_hidden_states=None,
                   is_padding=None):
        seen["is_padding"] = is_padding
        # Bypass-active: the model already sliced to the final rows, so
        # is_padding (aligned to those rows) determines the returned row
        # count. Bypass-inactive: full-width rows, sliced downstream.
        n = is_padding.shape[0] if is_padding is not None else num_tokens
        z = torch.zeros((n, hidden))
        return z, z

    def _sample_draft(hidden, *args, **kwargs):
        return torch.full((r,), 7, dtype=torch.int64)

    spec._run_model = _run_model
    spec.sample_draft = _sample_draft
    spec._seen = seen
    return spec


def test_prefill_bypass_slices_is_padding_to_final_rows():
    r = 4
    last_idx = torch.tensor([2, 5, 7, 9], dtype=torch.int64)
    padding = torch.zeros(16, dtype=torch.bool)
    padding[5] = True  # a sampled row that is padding-marked
    spec = _make_bypass_spec(last_idx, padding)

    spec._prefill(
        r, 16, None, None, None,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        skip_sample=False,
        allow_kv_only_bypass=True,
    )
    assert spec._seen["is_padding"] is not None
    assert torch.equal(spec._seen["is_padding"], padding[last_idx])
    assert spec._seen["is_padding"].shape == (r,)
    assert spec._seen["is_padding"][1].item() is True
    assert spec._seen["is_padding"][0].item() is False
    # finally-cleared setter state after the call.
    assert spec.model.setter_calls[-1] is None


def test_prefill_bypass_intermediate_chunk_passes_no_padding():
    r = 4
    last_idx = torch.tensor([2, 5, 7, 9], dtype=torch.int64)
    padding = torch.zeros(16, dtype=torch.bool)
    spec = _make_bypass_spec(last_idx, padding)

    spec._prefill(
        r, 16, None, None, None,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        skip_sample=True,
        allow_kv_only_bypass=True,
    )
    assert spec._seen["is_padding"] is None
    assert spec.model.setter_calls[-1] is None


def test_prefill_full_width_without_bypass_uses_prefix_padding():
    r = 4
    last_idx = torch.tensor([2, 5, 7, 9], dtype=torch.int64)
    padding = torch.zeros(16, dtype=torch.bool)
    padding[3] = True
    spec = _make_bypass_spec(last_idx, padding)

    spec._prefill(
        r, 16, None, None, None,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        skip_sample=False,
        allow_kv_only_bypass=False,
    )
    assert spec._seen["is_padding"] is not None
    assert torch.equal(spec._seen["is_padding"], padding[:16])
