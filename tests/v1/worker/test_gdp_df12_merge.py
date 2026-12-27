# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for fused GDP wqkv_gate + w_decay_beta DF12 compression."""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.model import (
    compress_gdp_trunk_df12,
)
from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
    df12_dequant,
    df12_linear,
)


class _DummyLinear(nn.Module):
    def __init__(
        self,
        out_features: int,
        in_features: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        tp_size: int = 1,
        unquantized: bool = True,
        with_bias: bool = False,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.quant_method = UnquantizedLinearMethod() if unquantized else object()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=dtype, device=device)
            * 0.02,
            requires_grad=False,
        )
        self.bias = (
            nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device))
            if with_bias
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.nn.functional.linear(x, self.weight, self.bias), None


def _make_stub_gdp_layer(
    *,
    device: torch.device | str = "cpu",
    hidden_size: int = 128,
    num_heads: int = 4,
    head_k_dim: int = 16,
    head_v_dim: int = 16,
    num_householder: int = 3,
    ll_bf16_decay_beta: bool = False,
    cake_windows: set[int] | None = None,
    unquantized_wqkv: bool = True,
    with_bias: bool = False,
) -> nn.Module:
    attn = object.__new__(MistralGDPAttention)
    nn.Module.__init__(attn)
    attn.prefix = "model.layers.0.self_attn"
    attn.tp_size = 1
    attn.local_k_heads = num_heads
    attn.local_v_heads = num_heads
    attn.head_k_dim = head_k_dim
    attn.head_v_dim = head_v_dim
    attn.num_householder = num_householder
    attn.q_dim = num_heads * head_k_dim
    attn.k_dim = num_heads * num_householder * head_k_dim
    attn.v_dim = num_heads * num_householder * head_v_dim
    attn.output_dim = num_heads * head_v_dim
    attn.ll_bf16_decay_beta = ll_bf16_decay_beta
    attn.cake_windows = set() if cake_windows is None else set(cake_windows)

    qkv_gate_rows = attn.q_dim + attn.k_dim + attn.v_dim + attn.output_dim
    db_rows = num_heads * (1 + num_householder)
    attn.wqkv_gate = _DummyLinear(
        qkv_gate_rows,
        hidden_size,
        device=device,
        unquantized=unquantized_wqkv,
        with_bias=with_bias,
    )
    attn.w_decay_beta = _DummyLinear(
        db_rows,
        hidden_size,
        device=device,
        unquantized=True,
    )
    attn.o_proj = _DummyLinear(
        hidden_size,
        attn.output_dim,
        device=device,
        unquantized=True,
    )
    return types.SimpleNamespace(self_attn=attn)


def test_compress_gdp_trunk_df12_merges_and_respects_toggle() -> None:
    torch.manual_seed(0)
    layer = _make_stub_gdp_layer(device="cpu")
    w_qkv_orig = layer.self_attn.wqkv_gate.weight.detach().clone()
    w_db_orig = layer.self_attn.w_decay_beta.weight.detach().clone()
    w_o_orig = layer.self_attn.o_proj.weight.detach().clone()

    n_comp, n_fused = compress_gdp_trunk_df12([layer], "1", fuse_decay_beta=True)
    assert (n_comp, n_fused) == (2, 1)
    fused = getattr(layer.self_attn, "_df12_wqkv_gate_decay_beta", None)
    assert fused is not None
    assert w_qkv_orig.shape[0] + w_db_orig.shape[0] == fused.N
    assert w_qkv_orig.shape[1] == fused.K
    assert layer.self_attn.wqkv_gate.weight.shape == (0, w_qkv_orig.shape[1])
    assert layer.self_attn.w_decay_beta.weight.shape == (0, w_db_orig.shape[1])
    assert getattr(layer.self_attn.o_proj, "_df12_weight", None) is not None
    assert layer.self_attn.o_proj.weight.shape == (0, w_o_orig.shape[1])

    # Toggle OFF preserves unfused wqkv_gate._df12_weight + BF16 w_decay_beta.
    layer_off = _make_stub_gdp_layer(device="cpu")
    n_comp_off, n_fused_off = compress_gdp_trunk_df12(
        [layer_off], "1", fuse_decay_beta=False
    )
    assert (n_comp_off, n_fused_off) == (2, 0)
    assert getattr(layer_off.self_attn, "_df12_wqkv_gate_decay_beta", None) is None
    assert getattr(layer_off.self_attn.wqkv_gate, "_df12_weight", None) is not None
    assert layer_off.self_attn.w_decay_beta.weight.shape[0] > 0


def test_compress_gdp_trunk_df12_skips_ineligible_configs() -> None:
    for kwargs in (
        {"ll_bf16_decay_beta": True},
        {"cake_windows": {1, 4}},
        {"unquantized_wqkv": False},
        {"with_bias": True},
    ):
        layer = _make_stub_gdp_layer(device="cpu", **kwargs)
        _, n_fused = compress_gdp_trunk_df12([layer], "1", fuse_decay_beta=True)
        assert n_fused == 0
        assert getattr(layer.self_attn, "_df12_wqkv_gate_decay_beta", None) is None
        assert layer.self_attn.w_decay_beta.weight.shape[0] > 0


def test_gdp_forward_fused_split_and_fallback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    layer = _make_stub_gdp_layer(device="cpu")
    attn = layer.self_attn
    w_qkv = attn.wqkv_gate.weight.detach().clone()
    w_db = attn.w_decay_beta.weight.detach().clone()
    w_cat = torch.cat((w_qkv, w_db), dim=0)
    compress_gdp_trunk_df12([layer], "wqkv", fuse_decay_beta=True)

    # Monkeypatch df12_linear to exact BF16 matmul so CPU test verifies split
    # indexing, non-contiguous stride(-1)==1, and skip of _decay_beta().
    import vllm.models.mistral.mistral_large5.nvidia.sm86_df12 as df12_mod

    calls: list[int] = []

    def _fake_df12_linear(x: torch.Tensor, df12) -> torch.Tensor:
        calls.append(df12.N)
        assert w_cat.shape[0] == df12.N
        return torch.nn.functional.linear(x, w_cat)

    monkeypatch.setattr(df12_mod, "df12_linear", _fake_df12_linear)
    monkeypatch.setattr(attn, "_use_fused_decode_prep", lambda: False)
    monkeypatch.setattr(
        attn,
        "_decay_beta",
        lambda _h: (_ for _ in ()).throw(AssertionError("_decay_beta called")),
    )

    captured: dict[str, torch.Tensor] = {}

    def _fake_gdp_attn(
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
    ) -> None:
        captured["mixed_qkv"] = mixed_qkv.clone()
        captured["decay"] = decay.clone()
        captured["beta"] = beta.clone()
        output.zero_()

    monkeypatch.setattr(
        torch.ops.vllm, "mistral_large5_gdp_attention", _fake_gdp_attn
    )
    def _fake_o_norm(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        captured["gate"] = gate.clone()
        return out

    attn.o_norm = _fake_o_norm

    x = torch.randn(4, 128, dtype=torch.bfloat16)
    out = attn.forward(torch.arange(4), x, x)
    assert calls == [w_cat.shape[0]]
    assert out.shape == (4, 128)

    ref_qkv_gate = torch.nn.functional.linear(x, w_qkv)
    ref_db = torch.nn.functional.linear(x, w_db)
    ref_qkv, ref_gate = ref_qkv_gate.split(
        [attn.q_dim + attn.k_dim + attn.v_dim, attn.output_dim], dim=-1
    )
    ref_decay, ref_beta = ref_db.split(
        [attn.local_v_heads, attn.local_v_heads * attn.num_householder], dim=-1
    )
    assert torch.equal(captured["mixed_qkv"], ref_qkv)
    assert torch.equal(captured["gate"], ref_gate)
    assert torch.equal(captured["decay"], ref_decay)
    assert torch.equal(captured["beta"], ref_beta)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdp_df12_merge_cuda_bit_exact_and_linear_equiv() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    layer = _make_stub_gdp_layer(
        device=device,
        hidden_size=3072,
        num_heads=24,
        head_k_dim=128,
        head_v_dim=64,
        num_householder=3,
    )
    attn = layer.self_attn
    w_qkv_orig = attn.wqkv_gate.weight.detach().clone()
    w_db_orig = attn.w_decay_beta.weight.detach().clone()
    w_cat_orig = torch.cat((w_qkv_orig, w_db_orig), dim=0)

    n_comp, n_fused = compress_gdp_trunk_df12([layer], "wqkv", fuse_decay_beta=True)
    assert (n_comp, n_fused) == (1, 1)
    fused = attn._df12_wqkv_gate_decay_beta
    assert fused.exp_base >= 0

    # Bit-exact BF16 weight roundtrip.
    deq = df12_dequant(fused)
    assert torch.equal(deq.view(torch.int16), w_cat_orig.view(torch.int16))

    # Decode (GEMV M=1,4,8) and prefill (tiled M=32) equivalence vs separate.
    for m in (1, 4, 8, 32):
        x = torch.randn(m, 3072, dtype=torch.bfloat16, device=device)
        y_fused = df12_linear(x, fused)
        qkv_f, gate_f, dec_f, beta_f = y_fused.split(
            [
                attn.q_dim + attn.k_dim + attn.v_dim,
                attn.output_dim,
                attn.local_v_heads,
                attn.local_v_heads * attn.num_householder,
            ],
            dim=-1,
        )
        ref_qkv_gate = torch.nn.functional.linear(x, w_qkv_orig)
        ref_db = torch.nn.functional.linear(x, w_db_orig)
        qkv_r, gate_r = ref_qkv_gate.split(
            [attn.q_dim + attn.k_dim + attn.v_dim, attn.output_dim], dim=-1
        )
        dec_r, beta_r = ref_db.split(
            [attn.local_v_heads, attn.local_v_heads * attn.num_householder],
            dim=-1,
        )
        assert dec_f.stride(-1) == 1
        assert beta_f.unflatten(-1, (24, 3)).stride(-2) == 3
        for got, ref in (
            (qkv_f, qkv_r),
            (gate_f, gate_r),
            (dec_f, dec_r),
            (beta_f, beta_r),
        ):
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
    torch.accelerator.synchronize()
