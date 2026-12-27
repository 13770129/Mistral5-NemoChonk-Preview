from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)

H = 16
T = 2048


class _Scale(nn.Module):

    def __init__(self, factor=1.5):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x * self.factor


class _TupleScale(_Scale):
    """qkv_proj stand-in: vLLM parallel linear returns (out, weight).

    The real attention forward splits qkv into [q_size, kv_size, v_size]
    (each H), so the fake projection must emit 3*H features.
    """

    def forward(self, x):
        out = super().forward(x)
        return torch.cat([out, out, out], dim=-1), None


class _RecordIndexer:

    def __init__(self):
        self.calls = 0
        self.knorm_calls = 0
        self.inputs = []

    def __call__(self, x):
        self.calls += 1
        self.inputs.append(x.clone())

    def write_k_norm_cache_only(self, x):
        self.knorm_calls += 1
        self.inputs.append(x.clone())


class _RecordAttn:

    def __init__(self):
        self.calls = 0
        self.shape = None
        self.layer_name = "sparse-attn"
        self.attn_backend = SimpleNamespace(
            forward_includes_kv_cache_update=False
        )
        self.kv_sharing_target_layer_name = None
        self.num_kv_heads = 1
        self.head_size = H
        self.head_size_v = H

    def __call__(self, q, k, v):
        self.calls += 1
        self.shape = q.shape
        return q + k + v


class _RecordKVUpdate:

    def __init__(self):
        self.calls = 0
        self.keys = []
        self.values = []
        self.layer_names = []

    def __call__(self, key, value, layer_name):
        self.calls += 1
        self.keys.append(key.clone())
        self.values.append(value.clone())
        self.layer_names.append(layer_name)
        return key.new_empty(0)


@pytest.fixture
def _patch_attn_machinery(monkeypatch):
    imported = sparse_mqa.unified_kv_cache_update
    rec = _RecordKVUpdate()
    monkeypatch.setattr(
        "vllm.models.mistral.mistral_large5.nvidia.sparse_mqa"
        ".unified_kv_cache_update", rec,
    )
    yield rec
    monkeypatch.setattr(
        "vllm.models.mistral.mistral_large5.nvidia.sparse_mqa"
        ".unified_kv_cache_update", imported,
    )


@pytest.fixture
def _patch_call_row_parallel(monkeypatch):
    monkeypatch.setattr(
        sparse_mqa, "call_row_parallel",
        lambda module, x: (module(x), None),
    )


def _make_attn(enable_skip=True):
    attn = object.__new__(MistralSparseMQAAttention)
    nn.Module.__init__(attn)
    attn.qkv_proj = _TupleScale(1.5)
    attn.o_proj = _Scale(2.0)
    attn.q_size = H
    attn.kv_size = H
    attn.v_size = H
    attn.indexer = _RecordIndexer()
    attn.skip_topk = False
    attn._kv_only_final_rows = None
    attn._kv_only_dsa_skip_enabled = enable_skip
    attn.attn = _RecordAttn()
    attn.attn.layer_name = "sparse-attn"
    return attn


def test_kv_only_skip_writes_kv_and_knorm_only(
        _patch_attn_machinery, _patch_call_row_parallel):
    attn = _make_attn()
    hidden = torch.randn(T, H)
    attn.set_kv_only_final_rows(torch.empty(0, dtype=torch.int64))

    out = attn.forward(hidden)

    assert out.shape == (0, H)
    # Attention scoring fully skipped; only the KV write ran.
    assert attn.attn.calls == 0
    assert _patch_attn_machinery.calls == 1
    assert _patch_attn_machinery.layer_names == ["sparse-attn"]
    assert _patch_attn_machinery.keys[0].shape == (T, 1, H)
    # Indexer: only the k-norm cache write ran, never the DSA op.
    assert attn.indexer.knorm_calls == 1
    assert attn.indexer.calls == 0
    # The indexer consumed the same hidden states the full path would.
    qkv, _ = attn.qkv_proj(hidden)
    _, key, value = qkv.split([H, H, H], dim=-1)
    assert torch.equal(_patch_attn_machinery.keys[0],
                      key.view(-1, 1, H))
    assert torch.equal(_patch_attn_machinery.values[0],
                      value.view(-1, 1, H))


def test_skip_disabled_runs_full_attention(
        _patch_attn_machinery, _patch_call_row_parallel):
    attn = _make_attn(enable_skip=False)
    hidden = torch.randn(T, H)
    attn.set_kv_only_final_rows(torch.empty(0, dtype=torch.int64))

    out = attn.forward(hidden)

    assert out.shape == (0, H)
    assert attn.attn.calls == 1
    assert attn.indexer.calls == 1
    assert attn.indexer.knorm_calls == 0


def test_no_skip_with_nonzero_final_rows(
        _patch_attn_machinery, _patch_call_row_parallel):
    attn = _make_attn()
    hidden = torch.randn(T, H)
    attn.set_kv_only_final_rows(torch.tensor([1, 100], dtype=torch.int64))

    out = attn.forward(hidden)

    assert out.shape == (2, H)
    assert attn.attn.calls == 1
    assert attn.indexer.calls == 1
    assert _patch_attn_machinery.calls == 0
