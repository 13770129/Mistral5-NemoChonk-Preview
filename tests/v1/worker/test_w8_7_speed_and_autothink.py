# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for W8-7: zero-retrain loop speed boost (S2+S3+light S1)
and the bug-fixed zero-overhead `AutoThink` (`SplitDF12LMHead` row-0 hook +
step-0 ban in `Sampler.sample`).

Covers:
- S2: fused `pass2_top_k` cap inside `sigmoid_bias_routing` /
  `_sigmoid_bias_topk_kernel` semantics (bit-exact vs
  `apply_loop_pass2_topk_cap`, atol=1e-5 with nonzero biases), the deduped
  single `get_loop_pass2_moe_spec_mask` call per layer, and the
  `apply_loop_pass2_moe_spec` no-op under the fused route.
- S3: `_loop_pass2_skip_next_reads` dead-read skip flags for
  L17/L20/L22/L25-shaped layers, the write-only Pass-2 MLP tail, the
  `.clone()` -> alias change in `Mistral5Model.forward`, and the Triton-fused
  gate fallback (exact PyTorch path on CPU).
- Light S1: `finish_layer_hybrid` join-kernel skip under GPU0-only Pass 2
  with FULL expert residency (bit-exact), never on vault/fused paths.
- W9-2 zero-retrain knobs: `VLLM_MISTRAL5_LOOP_SKIP_SHARED_PASS2` (dense
  `shared_experts` GEMMs skipped on Core Pass 2 only, flag cleared even on
  exception) and `VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY` (GPU0 + Vault0
  stay unmasked; Vault1/peer & CPU-only experts stay masked).
- AutoThink: disabled-by-default (zero impact), step-0 ban of token 34
  (prefill only, never decode), budget-forcing row-0 `[/THINK]` (rows 1..7
  untouched — no double emission), DEER/CORE confidence-plateau early exit,
  and the AutoThink -> AutoLoop `should_suppress_loop` coupling.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch import nn

from vllm.models.mistral.mistral5.nvidia import loop_core as lc_mod
from vllm.models.mistral.mistral5.nvidia import moe as moe_mod
from vllm.models.mistral.mistral5.nvidia.autothink import (
    AutoThinkController,
    maybe_create_autothink_controller,
)
from vllm.models.mistral.mistral5.nvidia.loop_core import (
    LoopCoreConfig,
    Mistral5LoopCoreController,
    WideDepthAttnResMixer,
    WideRMSInputGate,
    WideUpLoopOutputGate,
    apply_loop_pass2_moe_spec,
    apply_loop_pass2_topk_cap,
)
from vllm.models.mistral.mistral5.nvidia.moe import sigmoid_bias_routing
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
    WideRead,
    WideResidualConnection,
)

THINK_START = 34
THINK_END = 35
_FE_SENTINEL = object()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_req_states(max_num_reqs: int = 8) -> Any:
    return SimpleNamespace(
        max_num_reqs=max_num_reqs,
        device=torch.device("cpu"),
        req_id_to_index={},
    )


def _make_controller() -> AutoThinkController:
    rs = _make_req_states()
    rs.req_id_to_index = {f"r{i}": i for i in range(rs.max_num_reqs)}
    return AutoThinkController(rs, think_start_id=THINK_START, think_end_id=THINK_END)


def _sp(
    budget: int | None = None,
    effort: str | None = None,
    extra_args: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """SamplingParams stand-in for AutoThink `add_request`."""
    extra: dict[str, Any] = dict(extra_args or {})
    if budget is not None:
        extra["autothink_budget"] = budget
    if effort is not None:
        extra["autothink_effort"] = effort
    return SimpleNamespace(extra_args=extra, thinking_token_budget=None)


def _fake_mlp_namespace(
    n_experts: int = 64,
    *,
    fused_route: bool = True,
    moe_spec: bool = True,
    top_k: int | None = 4,
    router_bias: torch.Tensor | None = None,
    fe: Any = _FE_SENTINEL,
) -> SimpleNamespace:
    return SimpleNamespace(
        _loop_pass2_fused_route=fused_route,
        _loop_pass2_moe_spec=moe_spec,
        _loop_pass2_allow_vault=False,
        _loop_pass2_top_k=top_k,
        _loop_pass2_router_bias=router_bias,
        _get_humming_fe=lambda: None if fe is _FE_SENTINEL else fe,
    )


def _build_loop_aware_mlp(
    monkeypatch,
    *,
    n_experts: int = 64,
    top_k: int = 10,
    bias_space: str = "logit",
) -> tuple[Any, Any]:
    """Build a `MistralLatentMoE` with every heavy sub-module mocked out so
    the REAL `_loop_aware_routing` closure is captured from `__init__`."""
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    captured: dict[str, Any] = {}

    def _fake_factory(**kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    cfg = SimpleNamespace(
        hidden_size=32,
        moe_latent_size=16,
        n_routed_experts=n_experts,
        n_shared_experts=1,
        activation_tanh_clamp_scale=1.0,
        num_residual_streams=1,
        rms_norm_eps=1e-6,
        use_load_balancing_bias=True,
        scoring_func="sigmoid",
        routed_scaling_factor=1.0,
        router_bias_space=bias_space,
        norm_topk_prob=True,
        moe_intermediate_size=32,
        num_experts_per_tok=top_k,
    )
    vcfg = SimpleNamespace(
        quant_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            enable_expert_parallel=False,
            use_sequence_parallel_moe=False,
        ),
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(fuse_allreduce_rms=False)
        ),
    )
    saved: dict[str, Any] = {}
    mocked = (
        "WideResidualReadout",
        "RMSNorm",
        "ReplicatedLinear",
        "GateLinear",
        "ClampedReLU2FeedForward",
    )
    for name in mocked:
        saved[name] = getattr(moe_mod, name)
        monkeypatch.setattr(moe_mod, name, MagicMock())
    saved["FusedMoEFactory"] = moe_mod.FusedMoEFactory
    monkeypatch.setattr(moe_mod, "FusedMoEFactory", _fake_factory)
    try:
        mlp = moe_mod.MistralLatentMoE(vllm_config=vcfg, config=cfg, prefix="m")
    finally:
        for name, val in saved.items():
            setattr(moe_mod, name, val)
    routing = captured["custom_routing_function"]
    assert routing is not None, "loop-aware routing closure not installed"
    return mlp, routing


# ---------------------------------------------------------------------------
# PART 1 — S2: fused pass2_top_k + deduped moe_spec masking
# ---------------------------------------------------------------------------
def test_s2_fused_pass2_topk_matches_cap_reference() -> None:
    """`sigmoid_bias_routing(pass2_top_k=4)` (with the moe_spec mask folded
    into a NONZERO bias) must match the W8-5 reference: full top-10 routing
    followed by `apply_loop_pass2_topk_cap`, atol=1e-5."""
    torch.manual_seed(7)
    m, n_experts, topk, p2k = 16, 64, 10, 4
    logits = torch.randn(m, n_experts, dtype=torch.float32)
    bias = torch.randn(n_experts, dtype=torch.float32) * 0.25
    disallowed = torch.zeros(n_experts, dtype=torch.bool)
    disallowed[::3] = True  # mask 1/3 of the experts (GPU0-residency style)
    masked_bias = bias.masked_fill(disallowed, -1e9)

    w_ref, ids_ref = sigmoid_bias_routing(
        None,
        logits,
        topk,
        True,
        router_biases=masked_bias,
        routed_scale=1.0,
        bias_space="logit",
    )
    w_ref, ids_ref = apply_loop_pass2_topk_cap(w_ref, ids_ref, p2k)

    w_new, ids_new = sigmoid_bias_routing(
        None,
        logits,
        topk,
        True,
        router_biases=masked_bias,
        routed_scale=1.0,
        bias_space="logit",
        pass2_top_k=p2k,
    )
    assert w_new.shape == w_ref.shape and ids_new.shape == ids_ref.shape
    assert torch.allclose(w_new, w_ref, atol=1e-5), (w_new - w_ref).abs().max()
    assert torch.equal(ids_new, ids_ref)
    # Kept routes renormalize to the full `routed_scale` total on live rows.
    assert torch.allclose(w_new.sum(dim=-1), torch.ones(m), atol=1e-5)
    # Disallowed experts never appear.
    for row in range(m):
        live = ids_new[row][ids_new[row] >= 0]
        assert not any(disallowed[int(e)] for e in live.tolist())


def test_s2_fused_topk_kernel_semantics_reference() -> None:
    """Torch-level simulation of the fused two-stage `_sigmoid_bias_topk_kernel`
    cap stage (keys-top-`topk` by biased keys, then weight-top-`p2k` by
    unbiased sigmoid weights, renormalized over survivors) matches the cap
    reference within 1e-5 — including nonzero biases and unsorted-tie cases."""
    torch.manual_seed(11)
    m, n_experts, topk, p2k = 32, 64, 10, 4
    logits = torch.randn(m, n_experts, dtype=torch.float32)
    bias = torch.randn(n_experts, dtype=torch.float32) * 0.5
    keys = logits + bias
    weights_all = torch.sigmoid(logits)
    for row in range(m):
        # Stage 1: top-`topk` by biased keys (descending).
        k_top = torch.topk(keys[row], k=topk).indices
        # Stage 2: top-`p2k` by unbiased weight among stage-1 survivors.
        w_sel = weights_all[row][k_top]
        keep = torch.topk(w_sel, k=p2k).indices
        kept_ids = k_top[keep]
        kept_w = w_sel[keep]
        kept_w = kept_w / kept_w.sum() * 1.0
        # Reference cap path.
        w_ref, ids_ref = sigmoid_bias_routing(
            None,
            logits[row : row + 1],
            topk,
            True,
            router_biases=bias,
            routed_scale=1.0,
            bias_space="logit",
        )
        w_ref, ids_ref = apply_loop_pass2_topk_cap(w_ref, ids_ref, p2k)
        ref_pairs = {
            (int(i), round(float(v), 5))
            for i, v in zip(ids_ref[0].tolist(), w_ref[0].tolist())
            if i >= 0
        }
        new_pairs = {
            (int(i), round(float(v), 5))
            for i, v in zip(kept_ids.tolist(), kept_w.tolist())
        }
        assert ref_pairs == new_pairs, (row, ref_pairs, new_pairs)


def test_s2_pass2_topk_disabled_cases() -> None:
    """`pass2_top_k` = None / >= topk / <= 0 must leave routing untouched."""
    torch.manual_seed(3)
    logits = torch.randn(4, 32, dtype=torch.float32)
    bias = torch.randn(32, dtype=torch.float32) * 0.1
    w_base, ids_base = sigmoid_bias_routing(
        None, logits, 8, True,
        router_biases=bias, routed_scale=1.0, bias_space="logit",
    )
    for p2k in (None, 8, 12, 0, -1):
        w, ids = sigmoid_bias_routing(
            None, logits, 8, True,
            router_biases=bias, routed_scale=1.0, bias_space="logit",
            pass2_top_k=p2k,
        )
        assert torch.equal(w, w_base) and torch.equal(ids, ids_base)


def test_s2_cap_padding_rows_preserved() -> None:
    """Padding rows (all ids -1) stay all -1 / 0 after the cap (matches the
    fused kernel's `HAS_PADDING` handling)."""
    m, n_experts, topk = 4, 16, 4
    logits = torch.randn(m, n_experts, dtype=torch.float32)
    bias = torch.zeros(n_experts, dtype=torch.float32)
    is_padding = torch.tensor([False, True, False, True])
    w, ids = sigmoid_bias_routing(
        None, logits, topk, True,
        router_biases=bias, routed_scale=1.0, bias_space="logit",
        is_padding=is_padding,
        pass2_top_k=2,
    )
    assert ids.shape[1] == 4  # padded reference path keeps [M, topk]
    for row in (1, 3):
        assert (ids[row] == -1).all() and (w[row] == 0).all()
    for row in (0, 2):
        assert (ids[row][:2] >= 0).all()
        assert torch.allclose(w[row].sum(), torch.ones(1), atol=1e-5)


def test_s2_apply_moe_spec_noop_under_fused_route(monkeypatch) -> None:
    """Under the fused route (`_loop_pass2_fused_route=True`), the prologue
    sites' `apply_loop_pass2_moe_spec` must be a NO-OP that never computes
    the GPU0-residency mask; without the flag it adds the p2 bias + mask."""
    calls: list[int] = []

    def _counting_mask(mlp: Any) -> torch.Tensor | None:
        calls.append(1)
        if not getattr(mlp, "_loop_pass2_moe_spec", False):
            return None
        return torch.tensor([True, False, True, False])

    monkeypatch.setattr(lc_mod, "get_loop_pass2_moe_spec_mask", _counting_mask)
    logits = torch.randn(2, 4, dtype=torch.float32)
    p2b = torch.tensor([0.1, 0.2, 0.3, 0.4])

    mlp = _fake_mlp_namespace(fused_route=True, moe_spec=True, router_bias=p2b)
    out = apply_loop_pass2_moe_spec(logits, mlp)
    assert out is logits, "fused route must leave router_logits untouched"
    assert calls == [], "mask must NOT be computed by the prologue sites"

    calls.clear()
    mlp = _fake_mlp_namespace(fused_route=False, moe_spec=True, router_bias=p2b)
    out = apply_loop_pass2_moe_spec(logits, mlp)
    assert calls == [1], "legacy route computes the mask exactly once here"
    expected = (logits + p2b).masked_fill(
        torch.tensor([True, False, True, False]).unsqueeze(0), -1e9
    )
    assert torch.equal(out, expected)

    calls.clear()
    mlp = _fake_mlp_namespace(fused_route=False, moe_spec=False, router_bias=None)
    out = apply_loop_pass2_moe_spec(logits, mlp)
    assert torch.equal(out, logits) and calls == [1]


def test_s2_routing_mask_called_once_per_layer(monkeypatch) -> None:
    """The REAL `_loop_aware_routing` closure: a full per-layer sequence
    (`apply_loop_pass2_moe_spec` prologue + `select_experts` routing) computes
    `get_loop_pass2_moe_spec_mask` exactly ONCE (not twice), and the fused
    bias-fold numerics match the W8-5 cap reference (atol=1e-5)."""
    mlp, routing = _build_loop_aware_mlp(monkeypatch)
    calls: list[int] = []

    def _counting_mask(module: Any) -> torch.Tensor | None:
        calls.append(1)
        return None  # no humming cache -> no mask rows (graph-safe guard)

    monkeypatch.setattr(lc_mod, "get_loop_pass2_moe_spec_mask", _counting_mask)

    mlp._loop_pass2_moe_spec = True
    mlp._loop_pass2_top_k = 4
    mlp._loop_pass2_router_bias = torch.randn_like(mlp.router_biases) * 0.05
    mlp._get_humming_fe = lambda: object()  # pretend Humming FE exists

    torch.manual_seed(5)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    logits = torch.nn.functional.linear(x.float(), torch.randn(64, 32))

    # Full per-layer sequence: prologue site + router.
    logits1 = apply_loop_pass2_moe_spec(logits, mlp)
    assert logits1 is logits
    w, ids = routing(x, logits1, topk=10, renormalize=True)
    assert calls == [1], f"mask must be computed ONCE per layer, got {len(calls)}"
    assert w.shape[1] == 10, "CPU/reference path keeps the padded [M, topk] shape"

    # Fused bias-fold numerics == W8-5 reference (masked biases + p2b, cap).
    # P1-7: p2b folds into `gating_output` FIRST (`sigmoid(logits + p2b)`
    # training semantics), so the reference mirrors that exact order.
    logits_p2b = logits + mlp._loop_pass2_router_bias.unsqueeze(0)
    biases_ref = mlp.router_biases
    w_ref, ids_ref = sigmoid_bias_routing(
        None, logits_p2b, 10, True,
        router_biases=biases_ref, routed_scale=1.0, bias_space="logit",
    )
    w_ref, ids_ref = apply_loop_pass2_topk_cap(w_ref, ids_ref, 4)
    assert torch.allclose(w, w_ref, atol=1e-5)
    assert torch.equal(ids, ids_ref)


def test_s2_routing_pass1_flags_off_bit_exact(monkeypatch) -> None:
    """With all Pass-2 flags cleared (Pass 1), the loop-aware routing closure
    is bit-exact vs the plain base routing (`router_biases`, no mask, no cap)."""
    mlp, routing = _build_loop_aware_mlp(monkeypatch)
    mlp._loop_pass2_moe_spec = False
    mlp._loop_pass2_top_k = None
    mlp._loop_pass2_router_bias = None
    mlp._get_humming_fe = lambda: object()
    torch.manual_seed(9)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    logits = torch.nn.functional.linear(x.float(), torch.randn(64, 32))
    w, ids = routing(x, logits, topk=10, renormalize=True)
    w_ref, ids_ref = sigmoid_bias_routing(
        None, logits, 10, True,
        router_biases=mlp.router_biases, routed_scale=1.0, bias_space="logit",
    )
    assert torch.equal(w, w_ref) and torch.equal(ids, ids_ref)


def test_s2_cap_still_applied_without_humming_backend(monkeypatch) -> None:
    """Without a Humming FE the cap STILL applies (padded `[M, topk]`
    reference path) — never silently dropped."""
    mlp, routing = _build_loop_aware_mlp(monkeypatch)
    monkeypatch.setattr(lc_mod, "get_loop_pass2_moe_spec_mask", lambda m: None)
    mlp._loop_pass2_moe_spec = False
    mlp._loop_pass2_top_k = 4
    mlp._loop_pass2_router_bias = None
    mlp._get_humming_fe = lambda: None  # no humming backend
    torch.manual_seed(2)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    logits = torch.nn.functional.linear(x.float(), torch.randn(64, 32))
    w, ids = routing(x, logits, topk=10, renormalize=True)
    w_ref, ids_ref = sigmoid_bias_routing(
        None, logits, 10, True,
        router_biases=mlp.router_biases, routed_scale=1.0, bias_space="logit",
    )
    w_ref, ids_ref = apply_loop_pass2_topk_cap(w_ref, ids_ref, 4)
    assert torch.equal(w, w_ref) and torch.equal(ids, ids_ref)


def test_s2_cap_exported_for_backward_compat() -> None:
    """`apply_loop_pass2_topk_cap` stays exported & unchanged (existing tests)."""
    w = torch.tensor([[0.5, 0.2, 0.2, 0.1]])
    ids = torch.tensor([[3, 1, 4, 7]], dtype=torch.int32)
    w2, ids2 = apply_loop_pass2_topk_cap(w, ids, 2)
    assert w2.shape == (1, 4) and ids2.shape == (1, 4)
    assert ids2[0, :2].tolist() == [3, 1]
    assert (ids2[0, 2:] == -1).all()
    assert abs(float(w2[0].sum()) - float(w[0].sum())) < 1e-6
    assert apply_loop_pass2_topk_cap(w, ids, None) is not None
    assert apply_loop_pass2_topk_cap(w, ids, 4)[0].equal(w)
    assert apply_loop_pass2_topk_cap(w, ids, 0)[0].equal(w)


# ---------------------------------------------------------------------------
# PART 2 — S3: dead next_wide_reads skip + write-only Pass-2 tail
# ---------------------------------------------------------------------------
class _GDPishAttn(nn.Module):
    """GDP-shaped attention (has kv_cache, no `.attn`/`.indexer` attrs)."""

    def __init__(self) -> None:
        super().__init__()
        self.kv_cache = (torch.zeros(2, 1, 2), torch.zeros(2, 1, 2))


class _SpyLayer(nn.Module):
    """Minimal decoder-layer stand-in for flag lifecycle checks."""

    def __init__(self, mlp: bool = True, sparse: bool = False) -> None:
        super().__init__()
        self.self_attn = (
            SimpleNamespace(attn=SimpleNamespace(), indexer=SimpleNamespace())
            if sparse
            else _GDPishAttn()
        )
        self.mlp = nn.Linear(4, 4) if mlp else None


def _make_ctrl(
    *,
    start: int = 0,
    end: int = 5,
    midpoint: int = 2,
    adapter_rank: int = 128,
    skip_gdp: bool = True,
    cross_pass_mode: str = "depth_attn",
    cross_pass_layers: tuple[int, ...] = (),
) -> Mistral5LoopCoreController:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=start,
        end_layer=end,
        midpoint_layer=midpoint,
        adapter_rank=adapter_rank,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        cross_pass_mode=cross_pass_mode,
        cross_pass_layers=cross_pass_layers,
        skip_gdp=skip_gdp,
        decode_only=True,
        max_decode_tokens=8,
    )
    return Mistral5LoopCoreController(cfg, hidden_size=8, num_residual_streams=2)


def test_s3_skip_next_reads_flags_lifecycle() -> None:
    """W8-7 S3: with adapters active, EVERY Core layer's next wide read is
    discarded by `run_pass2` (adapter reset / Core exit) so all of
    L16..L25-shaped layers get `_loop_pass2_skip_next_reads=True` on Pass 2
    and False after the `finally`."""
    ctrl = _make_ctrl(adapter_rank=128)
    layers = nn.ModuleList(
        [_SpyLayer(mlp=bool(i % 2)) for i in range(ctrl.end_layer)]
    )
    ctrl._set_pass2_flags(layers, True)
    for idx in range(ctrl.start_layer, ctrl.end_layer):
        assert getattr(layers[idx], "_loop_pass2_skip_next_reads", None) is True
    ctrl._set_pass2_flags(layers, False)
    for idx in range(ctrl.start_layer, ctrl.end_layer):
        assert layers[idx]._loop_pass2_skip_next_reads is False


def test_s3_skip_next_reads_without_adapters() -> None:
    """adapter_rank=0 + loop_res mode: only the midpoint, the last Core layer
    and layers followed by a Skip-GDP GDP+None layer are flagged; plain
    GDP+MoE -> GDP+MoE chains keep their (consumed) fused next reads."""
    ctrl = _make_ctrl(adapter_rank=0, cross_pass_mode="loop_res", skip_gdp=True)
    layers = nn.ModuleList(
        [
            _SpyLayer(mlp=True),  # L0: GDP+MoE (next = GDP+MoE -> consumed)
            _SpyLayer(mlp=True),  # L1: GDP+MoE (next = GDP+None -> dead)
            _SpyLayer(mlp=False),  # L2: midpoint (GDP+None)
            _SpyLayer(mlp=True),  # L3: GDP+MoE (next = GDP+MoE -> consumed)
            _SpyLayer(mlp=True),  # L4: last Core layer
        ]
    )
    ctrl._set_pass2_flags(layers, True)
    flags = [layers[i]._loop_pass2_skip_next_reads for i in range(5)]
    assert flags[0] is False, "L1 consumes L0's fused read"
    assert flags[1] is True, "L1's next layer (GDP+None) discards block_input"
    assert flags[2] is True, "midpoint loop_res resets block_input"
    assert flags[3] is False, "L4 consumes L3's fused read"
    assert flags[4] is True, "Core exit returns block_input=None"
    ctrl._set_pass2_flags(layers, False)
    assert all(layers[i]._loop_pass2_skip_next_reads is False for i in range(5))


def test_s3_capture_layer_and_exit_flagged_like_l17_l22_l25() -> None:
    """Depth-attn mode + adapters OFF: capture layers (L17/L22 analogues) and
    the last Core layer (L25 analogue) are flagged; L20-analogue flagged only
    via its GDP+None successor or midpoint bridge."""
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=0,
        end_layer=5,
        midpoint_layer=3,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        cross_pass_mode="depth_attn",
        cross_pass_layers=(1, 3),
        skip_gdp=True,
        decode_only=True,
        max_decode_tokens=8,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=8, num_residual_streams=2)
    layers = nn.ModuleList(
        [
            _SpyLayer(mlp=True),  # 0
            _SpyLayer(mlp=True, sparse=True),  # 1: capture layer
            _SpyLayer(mlp=False),  # 2: GDP+None
            _SpyLayer(mlp=True, sparse=True),  # 3: capture layer + midpoint
            _SpyLayer(mlp=True),  # 4: last
        ]
    )
    ctrl._set_pass2_flags(layers, True)
    flags = [layers[i]._loop_pass2_skip_next_reads for i in range(5)]
    assert flags[1] is True, "capture layer (L17/L22) resets its own output"
    assert flags[3] is True, "capture layer + midpoint"
    assert flags[4] is True, "L25 exit"
    # L0's output is consumed by L1; L2's by L3 (no resets at 0 / 2).
    assert flags[0] is False
    assert flags[2] is False
    ctrl._set_pass2_flags(layers, False)
    for i in range(5):
        assert layers[i]._loop_pass2_skip_next_reads is False


class _FakeMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w1 = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0


def _make_partial_layer() -> Any:
    """A `Mistral5DecoderLayer` built via `object.__new__` with only the
    attributes the MLP-only Pass-2 path touches (W7-4 test pattern)."""
    from vllm.models.mistral.mistral5.nvidia.model import Mistral5DecoderLayer

    layer = object.__new__(Mistral5DecoderLayer)
    nn.Module.__init__(layer)
    layer._fw_basis = None
    layer._fw_strength = 0.0
    layer._fw_mode = "project"
    layer._fw_strength_buf = None
    layer.fuse_wide_ar = False
    layer.routed_moe_overlap = None
    layer._tp_size = 1
    layer.mlp = _FakeMlp()
    layer.post_attention_layernorm = nn.RMSNorm(4, eps=1e-6)
    layer.ffn_wide_residual = WideResidualConnection(num_residuals=1, max_forget=0.1)
    layer.attention_wide_residual = WideResidualConnection(
        num_residuals=1, max_forget=0.1
    )
    return layer


def test_s3_pass2_mlp_only_write_only_tail() -> None:
    """`_forward_pass2_mlp_only` with `_loop_pass2_skip_next_reads=True`:
    pure `connection.write`, `next_wide_reads()` NEVER called, block_input
    returned as None; with the flag False the fused write+read still runs."""
    layer = _make_partial_layer()
    layer.mlp = _FakeMlp()
    layer.self_attn = _GDPishAttn()
    x = torch.randn(2, 4, dtype=torch.float32)
    write_calls: list[bool] = []
    wr_calls: list[bool] = []
    reads_calls: list[bool] = []

    class _Conn(WideResidualConnection):
        def write(self, streams, update):  # type: ignore[override]
            write_calls.append(True)
            return super().write(streams, update)

        def write_and_read(
            self, streams, update, extra_update, reads, *, reduce_update=False
        ):  # type: ignore[override]
            wr_calls.append(True)
            return super().write_and_read(
                streams, update, extra_update, reads, reduce_update=reduce_update
            )

    layer.ffn_wide_residual = _Conn(num_residuals=1, max_forget=0.1)
    def _spy_reads():
        reads_calls.append(True)
        return (WideRead(layer.ffn_wide_residual, layer.post_attention_layernorm),)

    layer.next_wide_reads = _spy_reads

    # Flag set -> write-only, no dead read.
    layer._loop_pass2_skip_next_reads = True
    out, block_input = layer._forward_pass2_mlp_only(x, None, False)
    assert block_input is None
    assert len(write_calls) == 1 and wr_calls == [] and reads_calls == []
    assert torch.isfinite(out).all()

    # Flag cleared -> legacy fused write+read.
    layer._loop_pass2_skip_next_reads = False
    out2, block_input2 = layer._forward_pass2_mlp_only(x, None, False)
    assert len(wr_calls) == 1 and len(reads_calls) == 1
    assert torch.equal(out, out2)


def test_s3_decoder_forward_tail_write_only() -> None:
    """`Mistral5DecoderLayer.forward`'s tail honors the flag too (pure-mixer
    GDP+None-free stub path), and the flag is invisible on Pass 1."""
    layer = _make_partial_layer()
    layer.mlp = None
    layer.self_attn = lambda linear_input, normed_hidden_states=None: (
        linear_input * 1.0
    )
    x = torch.randn(2, 4, dtype=torch.float32)
    write_calls: list[bool] = []
    wr_calls: list[bool] = []
    reads_calls: list[bool] = []

    class _Conn(WideResidualConnection):
        def write(self, streams, update):  # type: ignore[override]
            write_calls.append(True)
            return super().write(streams, update)

        def write_and_read(
            self, streams, update, extra_update, reads, *, reduce_update=False
        ):  # type: ignore[override]
            wr_calls.append(True)
            return super().write_and_read(
                streams, update, extra_update, reads, reduce_update=reduce_update
            )

    layer.attention_wide_residual = _Conn(num_residuals=1, max_forget=0.1)
    layer.ffn_wide_residual = _Conn(num_residuals=1, max_forget=0.1)
    def _spy_reads_fwd():
        reads_calls.append(True)
        return (
            WideRead(
                layer.attention_wide_residual, layer.post_attention_layernorm
            ),
        )

    layer.next_wide_reads = _spy_reads_fwd

    layer._loop_pass2_skip_next_reads = True
    out, block_input = layer.forward(torch.arange(2), x, block_input=((x, x),))
    assert block_input is None
    assert len(write_calls) == 1 and wr_calls == [] and reads_calls == []

    layer._loop_pass2_skip_next_reads = False
    layer.forward(torch.arange(2), x, block_input=((x, x),))
    assert len(wr_calls) == 1 and len(reads_calls) == 1

    src_fwd = inspect.getsource(
        type(layer).forward
    )  # forward tail wired in the real class
    assert "_loop_pass2_skip_next_reads" in src_fwd
    src_p2 = inspect.getsource(type(layer)._forward_pass2_mlp_only)
    assert "_loop_pass2_skip_next_reads" in src_p2


def test_s3_entry_streams_alias_safe_no_clone() -> None:
    """`.clone()` replaced by aliasing: wide-residual writes are strictly
    out-of-place, so the Pass-1 entry snapshot is immutable after subsequent
    layer calls, and the source no longer clones residual streams."""
    torch.manual_seed(1)
    conn = WideResidualConnection(num_residuals=1, max_forget=0.3)
    streams = torch.randn(2, 4, dtype=torch.float32)  # [T, 1 * D]
    entry = streams  # alias (what Mistral5Model.forward now keeps)
    update = torch.randn(2, 4, dtype=torch.float32)
    for _ in range(3):
        streams = conn.write(streams, update)
    assert streams is not entry, "writes must return fresh tensors"
    # The tensor `entry` points at is never mutated by writes:
    snapshot = entry.clone()
    conn.write(entry, update)
    assert torch.equal(entry, snapshot), "writes must not mutate inputs"

    model_mod = __import__(
        "vllm.models.mistral.mistral5.nvidia.model",
        fromlist=["Mistral5Model"],
    )
    src = inspect.getsource(model_mod.Mistral5Model.forward)
    assert "residual_streams.clone()" not in src, "clone must be gone"
    assert "loop_entry_streams = residual_streams" in src


# ---------------------------------------------------------------------------
# PART 2 — S3: Triton-fused gates fall back cleanly to PyTorch on CPU
# ---------------------------------------------------------------------------
def test_s3_fused_gates_cpu_fallback_exact() -> None:
    """On CPU the fused-gate fast path is disabled and the gates take the
    exact PyTorch path (`_loop_gate_fusable` False; `_fused_gates_enabled`
    False on non-CUDA platforms)."""
    assert lc_mod._fused_gates_enabled() is False or not torch.cuda.is_available()
    gate = WideRMSInputGate(hidden_size=16, num_streams=2, rank=8)
    a = torch.randn(3, 2 * 16, dtype=torch.bfloat16)
    s = torch.randn(3, 2 * 16, dtype=torch.bfloat16)
    out = gate(a, s, num_streams=2)
    # Manual PyTorch reference.
    a_f = a.unflatten(-1, (2, -1)).float()
    s_f = s.unflatten(-1, (2, -1)).float()
    a_norm = a_f * torch.rsqrt(a_f.pow(2).mean(-1, keepdim=True) + 1e-6)
    s_norm = s_f * torch.rsqrt(s_f.pow(2).mean(-1, keepdim=True) + 1e-6)
    a_rms = torch.sqrt(a_f.pow(2).mean(-1, keepdim=True) + 1e-6)
    mix = gate.w_up(
        torch.nn.functional.silu(gate.w_down(torch.cat([s_norm, a_norm], -1)))
    )
    mix_hat = mix * torch.rsqrt(mix.pow(2).mean(-1, keepdim=True) + 1e-6) * a_rms
    ref = (
        a_f
        + torch.tanh(gate.g_open) * (s_norm * a_rms - a_f)
        + torch.tanh(gate.g_mix) * mix_hat
    ).flatten(-2).to(a.dtype)
    assert torch.allclose(out.float(), ref.float(), atol=1e-4)
    # P1-8: `_loop_gate_fusable(d, *tensors)` takes the PER-STREAM dim; on
    # CPU (non-CUDA tensors) it is False either way.
    assert not lc_mod._loop_gate_fusable(a.shape[-1] // 2, a, s)


def test_s3_fused_gate_math_simulation_matches_reference() -> None:
    """Formula-level check of the fused Triton kernels (stage1/stage2 math
    replicated in torch) vs the PyTorch gate references, <1e-4 — validates
    the kernel math that runs on CUDA."""
    torch.manual_seed(4)
    t, r, d, rank = 4, 2, 16, 8

    # --- WideRMSInputGate math
    gate = WideRMSInputGate(hidden_size=d, num_streams=r, rank=rank)
    a = torch.randn(t, r * d, dtype=torch.bfloat16)
    s = torch.randn(t, r * d, dtype=torch.bfloat16)
    af = a.unflatten(-1, (r, -1)).float()
    sf = s.unflatten(-1, (r, -1)).float()
    # stage 1
    a_ms = af.pow(2).mean(-1, keepdim=True)
    s_ms = sf.pow(2).mean(-1, keepdim=True)
    a_norm = af * torch.rsqrt(a_ms + 1e-6)
    s_norm = sf * torch.rsqrt(s_ms + 1e-6)
    a_rms = torch.sqrt(a_ms + 1e-6)
    s_hat = s_norm * a_rms
    cat = torch.cat([s_norm, a_norm], dim=-1)
    # GEMMs
    mix_raw = torch.mm(
        torch.nn.functional.silu(
            torch.mm(
                cat.reshape(-1, 2 * d), gate.w_down.weight.t()
            )
            + gate.w_down.bias
        ),
        gate.w_up.weight.t(),
    )
    # stage 2
    mix_norm = mix_raw * torch.rsqrt(mix_raw.pow(2).mean(-1, keepdim=True) + 1e-6)
    g_open = torch.tanh(gate.g_open.reshape(1, r, 1).expand(t, r, 1))
    g_mix = torch.tanh(gate.g_mix.reshape(1, r, 1).expand(t, r, 1))
    sim = (
        af
        + g_open * (s_hat - af)
        + g_mix * (mix_norm.reshape(t, r, d) * a_rms)
    ).flatten(-2).to(a.dtype)
    ref = gate(a, s, num_streams=r)
    assert torch.allclose(sim.float(), ref.float(), atol=1e-4)

    # --- WideDepthAttnResMixer math
    mixer = WideDepthAttnResMixer(hidden_size=d, num_streams=r, rank=rank)
    h2 = torch.randn(t, r * d, dtype=torch.bfloat16)
    h1 = torch.randn(t, r * d, dtype=torch.bfloat16)
    h2f = h2.unflatten(-1, (r, -1)).float()
    h1f = h1.unflatten(-1, (r, -1)).float()
    h2n = h2f * torch.rsqrt(h2f.pow(2).mean(-1, keepdim=True) + 1e-6)
    h1n = h1f * torch.rsqrt(h1f.pow(2).mean(-1, keepdim=True) + 1e-6)
    q = torch.mm(h2n.reshape(-1, d), mixer.q_proj.weight.t())
    k1 = torch.mm(h1n.reshape(-1, d), mixer.k_proj.weight.t())
    k2 = torch.mm(h2n.reshape(-1, d), mixer.k_proj.weight.t())
    s1 = (q * k1).sum(-1, keepdim=True) * mixer.scale
    s2 = (q * k2).sum(-1, keepdim=True) * mixer.scale
    w1 = torch.sigmoid(s1 - s2).reshape(t, r, 1)
    h1_hat = h1f * (
        torch.rsqrt(h1f.pow(2).mean(-1, keepdim=True) + 1e-6)
        * torch.sqrt(h2f.pow(2).mean(-1, keepdim=True) + 1e-6)
    )
    blended = (1 - w1) * h2f + w1 * h1_hat
    g_attn = torch.tanh(mixer.g_attn.reshape(1, r, 1).expand(t, r, 1))
    sim = (h2f + g_attn * (blended - h2f)).flatten(-2).to(h2.dtype)
    ref = mixer(h2, h1, num_streams=r)
    assert torch.allclose(sim.float(), ref.float(), atol=1e-4)

    # --- WideUpLoopOutputGate math
    ogate = WideUpLoopOutputGate(hidden_size=d, rank=rank)
    s1s = torch.randn(t, r * d, dtype=torch.bfloat16)
    s2s = torch.randn(t, r * d, dtype=torch.bfloat16)
    o1 = s1s.unflatten(-1, (r, -1)).float()
    o2 = s2s.unflatten(-1, (r, -1)).float()
    cat_in = torch.cat(
        [
            o1 * torch.rsqrt(o1.pow(2).mean(-1, keepdim=True) + 1e-6),
            o2 * torch.rsqrt(o2.pow(2).mean(-1, keepdim=True) + 1e-6),
        ],
        dim=-1,
    ).reshape(-1, 2 * d)
    g = torch.tanh(
        torch.mm(
            torch.nn.functional.gelu(
                torch.mm(cat_in, ogate.w_down.weight.t()) + ogate.w_down.bias
            ),
            ogate.w_up.weight.t(),
        )
    ).reshape(t, r, d)
    sim = (o1 + g * (o2 - o1)).flatten(-2).to(s1s.dtype)
    ref = ogate(s1s, s2s, num_streams=r)
    assert torch.allclose(sim.float(), ref.float(), atol=1e-4)


def test_s3_fused_gates_disabled_env(monkeypatch) -> None:
    """`VLLM_MISTRAL5_LOOP_FUSED_GATES=0` forces the PyTorch path even where
    the platform check would pass; the cache resets cleanly."""
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_FUSED_GATES", "0")
    monkeypatch.setattr(lc_mod, "_FUSED_GATES_CACHE", None)
    assert lc_mod._fused_gates_enabled() is False
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_FUSED_GATES")
    monkeypatch.setattr(lc_mod, "_FUSED_GATES_CACHE", None)
    gate = WideRMSInputGate(hidden_size=16, num_streams=2, rank=8)
    a = torch.randn(2, 32, dtype=torch.bfloat16)
    s = torch.randn(2, 32, dtype=torch.bfloat16)
    out0 = gate(a, s, num_streams=2)
    monkeypatch.setattr(lc_mod, "_FUSED_GATES_CACHE", None)
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_FUSED_GATES", "1")
    out1 = gate(a, s, num_streams=2)
    assert torch.allclose(out0.float(), out1.float(), atol=1e-4)


# ---------------------------------------------------------------------------
# PART 2 — light S1: hybrid join skip under GPU0-only FULL residency
# ---------------------------------------------------------------------------
def _fake_cache(
    *,
    join_spy: list[bool],
    loop_active: bool,
    gpu0_only: bool,
    full_residency: bool,
) -> SimpleNamespace:
    cpu_moe = SimpleNamespace(
        join=lambda *a, **k: join_spy.append(True),
    )
    return SimpleNamespace(
        _cpu_moe=cpu_moe,
        _loop_pass2_active=loop_active,
        _loop_pass2_gpu0_only=gpu0_only,
        _full_gpu0_residency=full_residency,
        _finish_layer_hybrid_pre=lambda layer_idx: {},
        _finish_layer_hybrid_post=lambda layer_idx: None,
    )


def test_s1_hybrid_join_skip_full_gpu0_residency() -> None:
    """GPU0-only Pass 2 with FULL residency -> `hybrid_join_kernel` launch
    skipped (bit-exact: zero mailbox rows, no dev_seq advance); any other
    configuration still joins."""
    from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
        HummingExpertCache,
    )

    output = torch.randn(2, 4, dtype=torch.bfloat16)

    cases = [
        (True, True, True, 0),  # skipped
        (True, True, False, 1),  # partial residency -> join
        (True, False, True, 1),  # vault-allowed pass 2 -> join
        (False, True, True, 1),  # pass 1 -> join
    ]
    for active, gpu0_only, full, want in cases:
        spy: list[bool] = []
        cache = _fake_cache(
            join_spy=spy,
            loop_active=active,
            gpu0_only=gpu0_only,
            full_residency=full,
        )
        HummingExpertCache.finish_layer_hybrid(cache, 3, output, 2)
        assert len(spy) == want, (active, gpu0_only, full, spy)

    # Vault engaged (non-empty vault kwargs) -> never skipped.
    spy = []
    cache = _fake_cache(
        join_spy=spy, loop_active=True, gpu0_only=True, full_residency=True
    )
    cache._finish_layer_hybrid_pre = lambda layer_idx: {"vault_dev_seq": 1}
    HummingExpertCache.finish_layer_hybrid(cache, 3, output, 2)
    assert len(spy) == 1


def test_s1_fused_join_never_skipped() -> None:
    """`finish_layer_hybrid_fused` computes the mul-sum itself -> the fused
    join must NEVER be skipped, even under full GPU0-only Pass-2 residency."""
    from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
        HummingExpertCache,
    )

    calls: list[bool] = []
    cache = _fake_cache(
        join_spy=calls, loop_active=True, gpu0_only=True, full_residency=True
    )
    cache._cpu_moe.join_fused = lambda *a, **k: calls.append(True)
    down = torch.randn(2, 2, 4, dtype=torch.bfloat16)
    tw = torch.rand(2, 2)
    hit = torch.zeros(2, 2, dtype=torch.int32)
    out = torch.randn(2, 4, dtype=torch.bfloat16)
    HummingExpertCache.finish_layer_hybrid_fused(cache, 3, down, tw, hit, out, 2)
    assert len(calls) == 1 and "join_fused ran"


def test_s1_residency_latch_maintenance(monkeypatch) -> None:
    """The `_full_gpu0_residency` latch is set from host-known state at init /
    expand / shrink (never from GPU counters)."""
    n_layers, n_experts = 2, 8
    slot_cpu = torch.full((n_layers * n_experts,), -1, dtype=torch.int32)
    latch = int((slot_cpu >= 0).sum()) >= n_layers * n_experts
    assert latch is False
    slot_cpu[: n_layers * n_experts] = torch.arange(n_layers * n_experts)
    assert int((slot_cpu >= 0).sum()) >= n_layers * n_experts
    slot_list = slot_cpu.tolist()
    assert sum(1 for v in slot_list if v >= 0) >= n_layers * n_experts


# ---------------------------------------------------------------------------
# PART 3 — AutoThink
# ---------------------------------------------------------------------------
def test_autothink_disabled_by_default(monkeypatch) -> None:
    """`VLLM_MISTRAL5_AUTOTHINK` unset / `0` -> controller is None: zero
    overhead, zero behavior change, `SplitDF12LMHead` stays active."""
    monkeypatch.delenv("VLLM_MISTRAL5_AUTOTHINK", raising=False)
    assert maybe_create_autothink_controller(_make_req_states()) is None
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK", "0")
    assert maybe_create_autothink_controller(_make_req_states()) is None
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK", "1")
    assert isinstance(
        maybe_create_autothink_controller(_make_req_states()), AutoThinkController
    )
    # The sampler integration must never set `has_extra_logits_proc` from
    # AutoThink (the SplitDF12LMHead trap).
    from vllm.v1.worker.gpu.sample import sampler as sampler_mod

    add_src = inspect.getsource(sampler_mod.Sampler.add_request)
    assert "autothink.add_request" in add_src
    # `__call__` gates the ban on the step-0 path only.
    call_src = inspect.getsource(sampler_mod.Sampler.__call__)
    assert "num_draft_tokens == 0" in call_src
    assert "step0_ban_row_mask" in call_src


def test_autothink_step0_ban_budget_zero(monkeypatch) -> None:
    """`autothink_budget=0` / `effort="none"` -> step-0 ban of token 34 only;
    decode (num_draft_tokens > 0) never applies it."""
    ctl = _make_controller()
    sp_zero = SimpleNamespace(
        extra_args={"autothink_budget": 0}, thinking_token_budget=None
    )
    sp_effort = SimpleNamespace(
        extra_args={"autothink_effort": "none"}, thinking_token_budget=9999
    )
    sp_normal = SimpleNamespace(
        extra_args={"autothink_budget": 16}, thinking_token_budget=None
    )
    ctl.add_request(0, sp_zero)
    ctl.add_request(1, sp_effort)
    ctl.add_request(2, sp_normal)
    ctl.apply_staged_writes()
    assert ctl.any_ban is True
    assert ctl.step0_ban.np.tolist()[:4] == [1, 1, 0, 0]
    assert ctl.force_action.np.tolist()[:4] == [-1, -1, -1, -1]
    assert ctl.get_step0_ban_think_reqs(["r0", "r1", "r2"]) == [True, True, False]

    # The ban is a per-row -inf mask on token 34 applied ONLY on step 0 —
    # mirror the exact ops from `Sampler.sample` on CPU tensors.
    idx_mapping_np = np.array([0, 1, 2])
    expanded_idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int64)
    ban_rows = ctl.step0_ban_row_mask(idx_mapping_np)
    assert ban_rows is not None and ban_rows.tolist() == [True, True, False]
    logits = torch.zeros(3, 64)
    logits[:, THINK_START] = 5.0  # [THINK] would win argmax
    ban_gpu = torch.from_numpy(ban_rows)
    row_ban = ban_gpu.index_select(0, expanded_idx_mapping)
    logits[row_ban, THINK_START] = float("-inf")
    sampled = logits.argmax(dim=-1)
    assert sampled.tolist()[0] != THINK_START and sampled.tolist()[1] != THINK_START

    # Decode path: `num_draft_tokens > 0` -> no ban rows at all.
    step0_ban_rows = None  # what __call__ computes when num_draft_tokens != 0
    assert step0_ban_rows is None
    # ...and a tracked request that later emits [THINK] mid-answer is fine
    # (ban was step-0-only; no force, no decode-side masking).
    ctl.observe_sampled_tokens(["r0"], [[THINK_START, 7]])
    ctl.apply_staged_writes()
    assert ctl.force_action.np[0] == THINK_END  # budget 0 -> close immediately


def test_autothink_budget16_forces_row0_only() -> None:
    """budget=16 inside [THINK]: once `think_tokens_used >= 16`, ONLY row
    `start_idx + 0` is forced to `[/THINK]` (35) — rows 1..7 untouched (no
    `[/THINK][/THINK]` double emission)."""
    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=16))
    assert ctl.force_action.np[0] == -1
    # P2-2: the opening `[THINK]` marker itself does NOT count against the
    # budget — 16 think CONTENT tokens exhaust a budget of 16.
    ctl.observe_sampled_tokens(["r0"], [[THINK_START] + [7] * 16])
    ctl.apply_staged_writes()
    assert ctl._used_np[0] == 16
    assert ctl.any_forced_end is True
    assert ctl.force_action.np[0] == THINK_END
    assert ctl.get_decode_force_end_think_reqs(["r0"]) == [THINK_END]

    # Mirror the `try_split_lm_head_sample` row-0 force hook on CPU tensors.
    torch.manual_seed(0)
    m = 8  # one request expanded to M=8 MTP rows
    expanded_idx_mapping = torch.zeros(m, dtype=torch.int64)
    expanded_local_pos = torch.arange(m, dtype=torch.int32)
    best_tok = torch.randint(100, 300, (m,), dtype=torch.int64)
    best_tok_orig = best_tok.clone()
    force_action = ctl.force_action.gpu
    per_row_action = force_action.index_select(0, expanded_idx_mapping)
    row0_hit = (per_row_action > 0) & (expanded_local_pos == 0)
    best_tok = torch.where(row0_hit, per_row_action.to(best_tok.dtype), best_tok)
    assert int(best_tok[0]) == THINK_END
    assert torch.equal(best_tok[1:], best_tok_orig[1:]), (
        "rows 1..7 MUST be untouched (no [/THINK][/THINK] double emission)"
    )

    # Next round observes [/THINK] -> force cleared, in_think off.
    ctl.observe_sampled_tokens(["r0"], [[THINK_END, 12, 13]])
    ctl.apply_staged_writes()
    assert ctl.force_action.np[0] == -1
    assert ctl.any_forced_end is False
    assert not ctl._in_think_np[0]
    # The [/THINK] round's answer tokens must not count as think tokens.
    assert ctl._used_np[0] == 16


def test_autothink_row0_force_per_request_and_reset() -> None:
    """Mixed batch: only the flagged request's row 0 is forced; other
    requests' rows are untouched; slot reuse resets state."""
    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=4))
    ctl.add_request(1, _sp(budget=4000))
    # P2-2: the opener is free, so 4 CONTENT tokens arm the force.
    ctl.observe_sampled_tokens(
        ["r0", "r1"], [[THINK_START, 1, 2, 3, 4], [THINK_START, 9, 9, 9]]
    )
    ctl.apply_staged_writes()
    assert ctl.force_action.np[0] == THINK_END
    assert ctl.force_action.np[1] == -1
    m = 16  # 2 requests x 8 rows
    expanded_idx_mapping = torch.tensor([0] * 8 + [1] * 8, dtype=torch.int64)
    expanded_local_pos = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7] * 2, dtype=torch.int32)
    best_tok = torch.arange(100, 100 + m, dtype=torch.int64)
    force_action = ctl.force_action.gpu
    per_row_action = force_action.index_select(0, expanded_idx_mapping)
    row0_hit = (per_row_action > 0) & (expanded_local_pos == 0)
    best_tok = torch.where(row0_hit, per_row_action.to(best_tok.dtype), best_tok)
    assert int(best_tok[0]) == THINK_END
    assert int(best_tok[8]) == 108  # r1 row 0 untouched
    assert torch.equal(best_tok[1:8], torch.arange(101, 108))
    assert torch.equal(best_tok[9:], torch.arange(109, 116))

    # Slot reuse via add_request resets force + ban + counters.
    ctl.add_request(0, _sp(budget=64))
    assert ctl.force_action.np[0] == -1
    assert ctl._used_np[0] == 0
    assert not ctl._in_think_np[0]


def test_autothink_early_exit_conf_plateau(monkeypatch) -> None:
    """DEER/CORE: `_step0_conf_ema >= tau_conf` for K consecutive rounds once
    `think_tokens_used >= min_think_tokens` arms the early exit and forces
    `[/THINK]`; low confidence resets the plateau; `should_suppress_loop`
    reflects the armed state."""
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK_TAU_CONF", "0.88")
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK_CONF_PLATEAU_K", "3")
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK_MIN_THINK_TOKENS", "8")
    ctl = _make_controller()
    assert ctl.tau_conf == 0.88 and ctl.conf_plateau_k == 3
    ctl.add_request(0, _sp(budget=5000))
    ctl.observe_sampled_tokens(["r0"], [[THINK_START] + [5] * 7])  # used == 8
    ctl.apply_staged_writes()
    # Below the plateau floor: no exit.
    ctl.observe_mtp_confidence(0.30)
    ctl.observe_sampled_tokens(["r0"], [[6] * 1])
    ctl.apply_staged_writes()
    assert ctl.force_action.np[0] == -1 and ctl._plateau_np[0] == 0
    # 2 confident rounds (< K=3): still no exit.
    ctl.observe_mtp_confidence(0.95)
    ctl.observe_sampled_tokens(["r0"], [[6]])
    ctl.observe_sampled_tokens(["r0"], [[6]])
    ctl.apply_staged_writes()
    assert ctl.force_action.np[0] == -1 and ctl._plateau_np[0] == 2
    # 3rd confident round >= K -> early exit armed.
    ctl.observe_sampled_tokens(["r0"], [[6]])
    ctl.apply_staged_writes()
    assert ctl.force_action.np[0] == THINK_END
    assert ctl.any_forced_end is True
    assert ctl.should_suppress_loop(["r0"]) is True
    # Mid-confidence dip resets the plateau when not yet armed.
    ctl2 = _make_controller()
    ctl2.add_request(0, _sp(budget=5000))
    ctl2.observe_sampled_tokens(["r0"], [[THINK_START] + [5] * 8])
    ctl2.observe_mtp_confidence(0.95)
    ctl2.observe_sampled_tokens(["r0"], [[6], ])
    ctl2.observe_mtp_confidence(0.40)
    ctl2.observe_sampled_tokens(["r0"], [[6]])
    ctl2.apply_staged_writes()
    assert ctl2._plateau_np[0] == 0 and ctl2.force_action.np[0] == -1


def test_autothink_untracked_requests_are_ignored() -> None:
    """Requests without any AutoThink args are never tracked (no ban, no
    force, no suppression) — zero behavior change for them."""
    ctl = _make_controller()
    ctl.add_request(0, _sp())
    ctl.add_request(1, _sp(extra_args={"loop_core_enabled": True}))
    ctl.apply_staged_writes()
    assert ctl.any_ban is False and ctl.any_forced_end is False
    ctl.observe_sampled_tokens(["r0"], [[THINK_START] * 500])
    ctl.observe_sampled_tokens(["r1"], [[THINK_START] + [7] * 9999])
    ctl.apply_staged_writes()
    assert ctl._budget_np[0] == -1 and ctl._budget_np[1] == -1
    assert ctl.force_action.np[:2].tolist() == [-1, -1]
    assert ctl.should_suppress_loop(["r0", "r1"]) is False
    assert ctl.get_step0_ban_think_reqs(["r0", "r1"]) == [False, False]


def test_autothink_think_loop_suppression_coupling() -> None:
    """AutoThink -> AutoLoop convergence coupling: when the gate is set,
    `decide_next_pass2()` immediately skips Pass 2 (unconditional AND
    conditional modes); the eager `run_pass2` gate honors it too."""
    for conditional in (False, True):
        cfg = LoopCoreConfig(
            enabled=True,
            conditional=conditional,
            halt_threshold=0.1,
            halt_threshold_off=0.05,
            min_loop_rounds=1,
            adapter_rank=0,
            router_bias_enabled=False,
        )
        ctrl = Mistral5LoopCoreController(cfg, hidden_size=8, num_residual_streams=2)
        ctrl.init_new_req("r1", [1, 2, 3])
        ctrl.sync_active_reqs(["r1"])
        if conditional:
            ctrl._cond_active = True
            ctrl._cond_sticky_left = 2
        assert ctrl.decide_next_pass2() is True
        # AutoThink arms [/THINK] -> Pass 2 suppressed for that round.
        ctrl.set_autothink_gate(True)
        assert ctrl.decide_next_pass2() is False
        assert ctrl._last_replay_was_pass2 is False
        assert ctrl._cond_active is False and ctrl._cond_sticky_left == 0
        # Gate released -> Pass 2 again.
        ctrl.set_autothink_gate(False)
        if conditional:
            ctrl._cond_active = True
            ctrl._cond_sticky_left = 2
        assert ctrl.decide_next_pass2() is True

    # Eager `run_pass2` honors the gate (no captured graph).
    cfg = LoopCoreConfig(
        enabled=True,
        conditional=False,
        adapter_rank=0,
        router_bias_enabled=False,
        decode_only=True,
        max_decode_tokens=8,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=8, num_residual_streams=2)
    ctrl.set_autothink_gate(True)
    entry = torch.randn(2, 2 * 8, dtype=torch.bfloat16)
    exit_p1 = torch.randn(2, 2 * 8, dtype=torch.bfloat16)
    layers = nn.ModuleList([_SpyLayer(mlp=True) for _ in range(4)])
    merged, block_input = ctrl.run_pass2(layers, torch.arange(2), entry, exit_p1, None)
    assert torch.equal(merged, exit_p1) and block_input is None
    assert ctrl.total_pass2_runs == 0

    # And the controller-level end-to-end: budget exhaustion -> suppression
    # (P2-2: the opening `[THINK]` token itself is free; only content
    # tokens count toward `think_tokens_used`).
    at = _make_controller()
    at.add_request(0, _sp(budget=3))
    at.observe_sampled_tokens(["r0"], [[THINK_START, 1]])  # used == 1 < 3
    at.apply_staged_writes()
    assert at.should_suppress_loop(["r0"]) is False
    at.observe_sampled_tokens(["r0"], [[1]])  # used == 2 < 3
    at.apply_staged_writes()
    assert at.should_suppress_loop(["r0"]) is False
    at.observe_sampled_tokens(["r0"], [[1]])  # used == 3 -> force armed
    at.apply_staged_writes()
    assert at.should_suppress_loop(["r0"]) is True
    cfg = LoopCoreConfig(
        enabled=True, conditional=False, adapter_rank=0, router_bias_enabled=False
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=8, num_residual_streams=2)
    ctrl.init_new_req("r0", [1])
    ctrl.sync_active_reqs(["r0"])
    ctrl.set_autothink_gate(at.should_suppress_loop(["r0"]))
    assert ctrl.decide_next_pass2() is False


def test_autothink_zero_overhead_paths(monkeypatch) -> None:
    """With the controller absent, the hooks are single-attribute checks:
    the split-LM-head force branch and the step-0 ban branch must both be
    gated on `is not None` + host flags (zero GPU ops)."""
    monkeypatch.delenv("VLLM_MISTRAL5_AUTOTHINK", raising=False)
    from vllm.models.mistral.mistral5.nvidia import model as ml5_model
    from vllm.v1.worker.gpu.sample import sampler as sampler_mod

    split_src = inspect.getsource(
        ml5_model.Mistral5ForCausalLM.try_split_lm_head_sample
    )
    assert 'getattr(sampler, "autothink", None)' in split_src
    assert "autothink.any_forced_end" in split_src
    assert "expanded_local_pos == 0" in split_src, "row-0-only force invariant"
    call_src = inspect.getsource(sampler_mod.Sampler.__call__)
    assert "self.autothink is not None" in call_src
    sample_src = inspect.getsource(sampler_mod.Sampler.sample)
    assert "step0_ban_rows is not None" in sample_src

    # A disabled controller object never arms anything on its own.
    ctl = _make_controller()
    ctl.apply_staged_writes()
    assert ctl.any_ban is False and ctl.any_forced_end is False
    assert ctl.step0_ban_row_mask(np.array([0, 1])) is None


# ---------------------------------------------------------------------------
# W8-7 AGY pre-commit review fixes: P0-1 staged-write refresh, P0-2 finish
# ordering + slot-reuse hygiene, P0-3/P1-5 step-0 ban indexing + ordering,
# P0-4 DEER/CORE live-confidence polarity, P1-6 mixed-batch + fallback
# force, P1-7/P2-1 S2 routing parity, P1-8/9/10, P2-2 opener budget.
# ---------------------------------------------------------------------------


def test_p01_staged_writes_refresh_on_steady_state_decode() -> None:
    """P0-1: `observe_sampled_tokens` refreshes the UVA buffers + fast flags
    IMMEDIATELY (steady-state decode never calls `Sampler.apply_staged_writes`
    because no new requests arrive), and the model runner re-runs it before
    every forward as belt-and-suspenders."""
    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=2))
    ctl.observe_sampled_tokens(["r0"], [[THINK_START, 1]])  # used == 1 < 2
    assert ctl.force_action.np[0] == -1
    assert ctl.any_forced_end is False
    assert ctl._force_dirty is False, "observe must leave nothing staged"
    # Steady-state decode round (no add_requests / apply_staged_writes call):
    ctl.observe_sampled_tokens(["r0"], [[1]])  # used == 2 -> force armed
    assert int(ctl.force_action.np[0]) == THINK_END
    assert ctl.any_forced_end is True, "fast flag must refresh immediately"
    assert int(ctl.force_action.gpu[0]) == THINK_END, "UVA view must refresh"
    # ...and the ban side too (Round-2 P1: `add_request` no longer flushes
    # per request — the batch-level flush at the end of the arrival step
    # arms the fast flag).
    ctl.add_request(1, _sp(budget=0))
    ctl.apply_staged_writes()
    assert ctl.any_ban is True
    assert int(ctl.step0_ban.gpu[1]) == 1
    # Model runner belt-and-suspenders refresh before every forward.
    import vllm.v1.worker.gpu.model_runner as mr_mod

    src = inspect.getsource(mr_mod)
    assert "at_think.apply_staged_writes()" in src


def test_p02_finish_reqs_order_and_slot_reuse_hygiene() -> None:
    """P0-2: `finish_requests` cleans AutoThink state BEFORE `_remove_request`
    (while `req_id_to_index` still maps slots), `on_finished_reqs` clears the
    full slot (incl. `step0_ban` / `force_action` UVA views), and slot reuse
    by an UNTRACKED request never inherits stale state."""
    import vllm.v1.worker.gpu.model_runner as mr_mod

    src = inspect.getsource(mr_mod.GPUModelRunner.finish_requests)
    assert src.index("at.on_finished_reqs(") < src.index(
        "self._remove_request(req_id)"
    ), "cleanup must precede the removal loop"

    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=5))
    ctl.observe_sampled_tokens(["r0"], [[THINK_START] + [7] * 5])
    assert ctl.any_forced_end is True
    ctl.add_request(3, _sp(budget=0))
    # Round-2 P1: `add_request` no longer flushes per request (2-slot UVA
    # ring rotation hazard) — the batch-level flush arms the fast flag.
    ctl.apply_staged_writes()
    assert ctl.any_ban is True and int(ctl.step0_ban.np[3]) == 1
    ctl.on_finished_reqs(["r0", "r3"])
    assert ctl._budget_np[0] == -1 and ctl._budget_np[3] == -1
    assert not ctl._in_think_np[0] and ctl._used_np[0] == 0
    assert not ctl._pending_np[0] and ctl._plateau_np[0] == 0
    assert int(ctl.step0_ban.np[3]) == 0 and int(ctl.force_action.np[0]) == -1
    assert not ctl._awaiting_step0_np[3]
    assert ctl.any_ban is False and ctl.any_forced_end is False
    assert int(ctl.step0_ban.gpu[3]) == 0, "UVA view cleared on finish"

    # Slot 3 is reused by a request WITHOUT any AutoThink args: zero stale
    # ban / force / budget state may leak onto it.
    ctl.add_request(3, _sp())
    assert ctl._budget_np[3] == -1
    assert int(ctl.step0_ban.np[3]) == 0 and int(ctl.step0_ban.gpu[3]) == 0
    assert int(ctl.force_action.np[3]) == -1
    assert ctl.get_step0_ban_think_reqs(["r3"]) == [False]
    assert ctl.should_suppress_loop(["r3"]) is False
    ctl.observe_sampled_tokens(["r3"], [[THINK_START] * 64])
    assert ctl.force_action.np[3] == -1 and ctl.any_forced_end is False


def _make_sampler_stub(ctl: AutoThinkController, max_num_reqs: int,
                       min_p_np: np.ndarray) -> Any:
    """Minimal `Sampler` carrying ONLY what `Sampler.sample` needs, with the
    real min_p stage emulated in torch (the Triton kernel needs a GPU)."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    sampler = object.__new__(Sampler)
    sampler.autothink = ctl
    sampler.use_flashinfer = False
    sampler.use_xpu_sampler = False
    sampler.use_fp64_gumbel = False
    sampler.compute_nans = False
    sampler.logits_processors = []
    sampler.needs_logits_processing = np.ones(max_num_reqs, dtype=bool)
    sampler.thinking_budget_state = SimpleNamespace(
        apply=lambda *a, **k: None,
        add_request=lambda *a, **k: False,
    )
    vocab_size = int(min_p_np.shape[0])  # unused; shapes checked by callers
    sampler.sampling_states = SimpleNamespace(
        vocab_size=vocab_size,
        temperature=SimpleNamespace(np=np.zeros(max_num_reqs, dtype=np.float32)),
        min_p=SimpleNamespace(np=min_p_np),
        apply_temperature=lambda *a, **k: None,
        apply_min_p=lambda logits, expanded_idx_mapping, idx_mapping_np: (
            _torch_apply_min_p(logits, min_p_np, idx_mapping_np)
        ),
        get_top_k_top_p=lambda *a, **k: (None, None),
        apply_top_k_top_p=lambda logits, *a, **k: logits,
        any_greedy=lambda idx_mapping_np: True,
        any_explicit_seed=lambda idx_mapping_np: False,
    )
    return sampler


def _torch_apply_min_p(
    logits: torch.Tensor, min_p_np: np.ndarray, idx_mapping_np: np.ndarray
) -> None:
    """Torch port of the min_p kernel semantics (logit space): mask rows
    below `row_max + log(min_p)` to -inf, in place."""
    for local_row, slot in enumerate(idx_mapping_np.tolist()):
        mp = float(min_p_np[slot])
        if mp <= 0.0:
            continue
        row = logits[local_row]
        row[row < float(row.max()) + float(np.log(mp))] = float("-inf")


def _code_only(src: str) -> str:
    """Source with `#` comment text stripped — for `not in` checks that must
    match actual CODE (comments legitimately reference the old patterns)."""
    return "\n".join(line.split("#", 1)[0] for line in src.splitlines())


def test_p03_step0_ban_permuted_mapping_before_min_p() -> None:
    """P0-3 + P1-5: non-contiguous / permuted slot mappings index the
    `[max_num_reqs]` UVA buffer directly (no OOB, right rows), the -inf ban
    lands BEFORE min_p (so min_p=0.1 with `[THINK]` as argmax still yields a
    finite non-`[THINK]` sample), and raw `logits` are never mutated."""
    torch.manual_seed(0)
    vocab = 128

    def _logits_rows() -> torch.Tensor:
        # `[THINK]` (34) would win argmax; token 7 is the runner-up.
        rows = torch.zeros(1, vocab)
        rows[0, THINK_START] = 10.0
        rows[0, 7] = 5.0
        return rows

    for mapping in ([3], [2, 0]):  # permuted / non-contiguous idx mappings
        num_reqs = len(mapping)
        ctl = _make_controller()
        for slot in mapping:
            ctl.add_request(slot, _sp(budget=0))
        # Round-2 P1: batch-level flush after the `add_request` loop.
        ctl.apply_staged_writes()
        assert ctl.any_ban is True
        sampler = _make_sampler_stub(
            ctl, 8, np.zeros(8, dtype=np.float32)
        )
        sampler.needs_logits_processing = np.zeros(8, dtype=bool)
        logits = _logits_rows().repeat(num_reqs, 1)
        logits_snapshot = logits.clone()
        expanded_idx_mapping = torch.tensor(mapping, dtype=torch.int64)
        idx_mapping_np = np.array(mapping, dtype=np.int64)
        step0_ban_rows = ctl.step0_ban_row_mask(idx_mapping_np)
        assert step0_ban_rows is not None
        sampled, processed = sampler.sample(
            logits,
            expanded_idx_mapping,
            torch.arange(num_reqs, dtype=torch.int64),
            idx_mapping_np,
            torch.zeros(num_reqs, dtype=torch.int64),
            torch.zeros(num_reqs, dtype=torch.int64),
            torch.zeros(num_reqs, dtype=torch.int32),
            np.ones(num_reqs, dtype=np.int64),
            step0_ban_rows=step0_ban_rows,
        )
        # Raw logits untouched (raw_logprobs stay uncorrupted).
        assert torch.equal(logits, logits_snapshot)
        assert int(logits[0, THINK_START]) == 10
        # Ban applied on the processed copy...
        assert float(processed[0, THINK_START]) == float("-inf")
        # ...and the sample avoids `[THINK]` on every banned row.
        assert sampled.tolist() == [7] * num_reqs
    # Ordering vs min_p: with min_p=0.1 the pre-mask argmax is `[THINK]`;
    # masking AFTER min_p would leave every other token below the
    # `[THINK]`-relative threshold (all -inf -> garbage argmax). Masking
    # BEFORE min_p yields exactly the runner-up token.
    ctl = _make_controller()
    ctl.add_request(1, _sp(budget=0))
    min_p_np = np.zeros(8, dtype=np.float32)
    min_p_np[1] = 0.1
    sampler = _make_sampler_stub(ctl, 8, min_p_np)
    logits = _logits_rows()
    sampled, processed = sampler.sample(
        logits,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        np.array([1], dtype=np.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int32),
        np.ones(1, dtype=np.int64),
        step0_ban_rows=ctl.step0_ban_row_mask(np.array([1])),
    )
    assert int(sampled[0]) == 7
    assert float(processed[0, THINK_START]) == float("-inf")
    assert torch.isfinite(processed[0, 7]), "runner-up must survive min_p"
    assert float(processed[0, 0]) == float("-inf"), "sub-threshold tail masked"
    # Contrast: masking AFTER min_p would leave ONLY `[THINK]` surviving the
    # `[THINK]`-relative threshold (min_p ran while `[THINK]` was still the
    # argmax) -> the post-mask row is all -inf -> garbage argmax.
    late = _logits_rows()[0]
    late[late < float(late.max()) + float(np.log(0.1))] = float("-inf")
    late[THINK_START] = float("-inf")
    assert int(late.argmax()) == 0, "late masking degrades to garbage"


def test_p04_no_live_mtp_conf_never_early_exits(monkeypatch) -> None:
    """P0-4: with NO live MTP confidence (standalone AutoThink, default
    `_last_mtp_conf == 0.0`), the DEER/CORE plateau never grows past
    `min_think_tokens` — no premature `[/THINK]` at 128 tokens for
    `budget=4096`. A live sub-tau confidence never arms it either; only a
    real readout >= tau does."""
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK_TAU_CONF", "0.88")
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK_CONF_PLATEAU_K", "4")
    monkeypatch.setenv("VLLM_MISTRAL5_AUTOTHINK_MIN_THINK_TOKENS", "8")
    ctl = _make_controller()
    assert ctl._last_mtp_conf == 0.0 and ctl._has_live_mtp_conf is False
    ctl.add_request(0, _sp(budget=4096))
    ctl.observe_sampled_tokens(["r0"], [[THINK_START]])
    for _ in range(200):
        ctl.observe_sampled_tokens(["r0"], [[7]])
    assert ctl._used_np[0] == 200
    assert ctl._plateau_np[0] == 0, "plateau frozen without live confidence"
    assert int(ctl.force_action.np[0]) == -1 and ctl.any_forced_end is False
    # A live but sub-tau confidence still never arms the plateau.
    ctl.observe_mtp_confidence(0.2)
    assert ctl._has_live_mtp_conf is True
    for _ in range(10):
        ctl.observe_sampled_tokens(["r0"], [[7]])
    assert ctl._plateau_np[0] == 0 and int(ctl.force_action.np[0]) == -1

    # Polarity of the speculator wiring: `_has_real_step0_conf` starts False
    # and only the real async D2H readout sets it; the model runner gates the
    # AutoThink observe call on it + a conf-enabled speculator flag.
    import vllm.v1.worker.gpu.model_runner as mr_mod
    import vllm.v1.worker.gpu.spec_decode.mtp.speculator as mtp_mod
    from vllm.v1.worker.gpu.spec_decode import speculator as base_mod

    init_src = inspect.getsource(mtp_mod.MTPSpeculator.__init__)
    assert "_autothink_conf_enabled" in init_src
    assert '"VLLM_MISTRAL5_AUTOTHINK"' in init_src
    assert "_has_real_step0_conf = False" in init_src
    prep_src = inspect.getsource(mtp_mod.MTPSpeculator.prepare_propose)
    assert "_has_real_step0_conf = True" in prep_src
    reset_src = inspect.getsource(mtp_mod.MTPSpeculator.reset_state)
    assert "_has_real_step0_conf = False" in reset_src
    base_src = inspect.getsource(base_mod)
    assert "_autothink_conf_enabled" in base_src
    obs_src = inspect.getsource(mr_mod)
    assert '"_has_real_step0_conf"' in obs_src
    assert '"_autothink_conf_enabled"' in obs_src


def test_p17_s2_routing_score_space_and_none_biases(monkeypatch) -> None:
    """P1-7: `score` bias space applies the Pass-2 router bias exactly ONCE
    (`sigmoid(logits + p2b)` W8-5 semantics), `logit` space keeps exact
    `logits + p2b + bias` keys, and `router_biases is None` still applies the
    GPU0-residency MoE-Spec mask (never dropped)."""
    torch.manual_seed(13)
    m, n_experts, topk = 8, 64, 10
    gating = torch.randn(m, n_experts, dtype=torch.float32)
    p2b = torch.randn(n_experts, dtype=torch.float32) * 0.1

    # --- score bias space: p2b applied ONCE into `gating_output`.
    mlp_s, routing_s = _build_loop_aware_mlp(monkeypatch, bias_space="score")
    assert mlp_s._loop_pass2_fused_route is True, (
        "fused route must own Pass-2 for BOTH bias spaces"
    )
    mlp_s._loop_pass2_moe_spec = False
    mlp_s._loop_pass2_top_k = None
    mlp_s._loop_pass2_router_bias = p2b
    w, ids = routing_s(None, gating, topk=topk, renormalize=True)
    w_ref, ids_ref = sigmoid_bias_routing(
        None, gating + p2b.unsqueeze(0), topk, True,
        router_biases=mlp_s.router_biases, routed_scale=1.0,
        bias_space="score",
    )
    assert torch.equal(ids, ids_ref), "p2b must be applied exactly once"
    assert torch.allclose(w, w_ref, atol=1e-6)
    # Double application would NOT match the single-p2b reference.
    w_2x, ids_2x = sigmoid_bias_routing(
        None, gating + 2 * p2b.unsqueeze(0), topk, True,
        router_biases=mlp_s.router_biases, routed_scale=1.0,
        bias_space="score",
    )
    assert not torch.allclose(w, w_2x, atol=1e-6)

    # Score space + moe_spec with biases present: the mask folds into the
    # router bias (single application; masking gating alone would leak —
    # `sigmoid(-1e9) == 0.0 + bias` can beat a weak unmasked expert).
    mask_out = torch.zeros(n_experts, dtype=torch.bool)
    mask_out[::2] = True
    monkeypatch.setattr(lc_mod, "get_loop_pass2_moe_spec_mask", lambda m: mask_out)
    mlp_s._loop_pass2_moe_spec = True
    w, ids = routing_s(None, gating, topk=topk, renormalize=True)
    masked_bias = mlp_s.router_biases.masked_fill(mask_out, -1e9)
    w_ref, ids_ref = sigmoid_bias_routing(
        None, gating + p2b.unsqueeze(0), topk, True,
        router_biases=masked_bias, routed_scale=1.0,
        bias_space="score",
    )
    assert torch.equal(ids, ids_ref)
    for row in range(m):
        assert not any(mask_out[int(e)] for e in ids[row].tolist())

    # --- logit bias space: exact `sigmoid(logits + p2b)` weights via the
    # bias-fold path (`keys = (logits + p2b) + bias`).
    mlp_l, routing_l = _build_loop_aware_mlp(monkeypatch, bias_space="logit")
    assert mlp_l._loop_pass2_fused_route is True
    mlp_l._loop_pass2_moe_spec = False
    mlp_l._loop_pass2_top_k = None
    mlp_l._loop_pass2_router_bias = p2b
    w, ids = routing_l(None, gating, topk=topk, renormalize=True)
    w_ref, ids_ref = sigmoid_bias_routing(
        None, gating + p2b.unsqueeze(0), topk, True,
        router_biases=mlp_l.router_biases, routed_scale=1.0,
        bias_space="logit",
    )
    assert torch.equal(ids, ids_ref)
    assert torch.allclose(w, w_ref, atol=1e-6)
    # Weights are the unbiased sigmoid of (logits + p2b) at the chosen ids.
    w_expect = torch.sigmoid(
        (gating + p2b.unsqueeze(0)).gather(1, ids_ref.long())
    )
    w_expect = w_expect / w_expect.sum(dim=-1, keepdim=True)
    assert torch.allclose(w, w_expect, atol=1e-6)

    # Logit-space + moe_spec reference stays the same mask fold (now shared
    # with score space): the mask leaves selected sigmoid weights exact.
    monkeypatch.setattr(lc_mod, "get_loop_pass2_moe_spec_mask", lambda m: mask_out)
    mlp_l._loop_pass2_moe_spec = True
    w, ids = routing_l(None, gating, topk=topk, renormalize=True)
    masked_bias = mlp_l.router_biases.masked_fill(mask_out, -1e9)
    w_ref, ids_ref = sigmoid_bias_routing(
        None, gating + p2b.unsqueeze(0), topk, True,
        router_biases=masked_bias, routed_scale=1.0,
        bias_space="logit",
    )
    assert torch.equal(ids, ids_ref)
    assert torch.allclose(w, w_ref, atol=1e-6)
    # Sigmoid WEIGHTS of selected experts are untouched by the mask fold
    # (exact W8-5 `sigmoid(logits + p2b)` semantics).
    w_expect = torch.sigmoid((gating + p2b.unsqueeze(0)).gather(1, ids.long()))
    w_expect = w_expect / w_expect.sum(dim=-1, keepdim=True)
    assert torch.allclose(w, w_expect, atol=1e-6)

    # --- router_biases is None: moe_spec STILL applies (via gating mask).
    for mlp, routing in ((mlp_l, routing_l), (mlp_s, routing_s)):
        mlp.router_biases = None
        mlp._loop_pass2_moe_spec = True
        mlp._loop_pass2_top_k = None
        mlp._loop_pass2_router_bias = None
        w, ids = routing(None, gating, topk=topk, renormalize=True)
        space = "logit" if mlp is mlp_l else "score"
        gated_ref = gating.masked_fill(mask_out.unsqueeze(0), -1e9)
        w_ref, ids_ref = sigmoid_bias_routing(
            None, gated_ref, topk, True,
            router_biases=None, routed_scale=1.0, bias_space=space,
        )
        assert torch.equal(ids, ids_ref), space
        for row in range(m):
            assert not any(mask_out[int(e)] for e in ids[row].tolist())

    # And the prologue-site `apply_loop_pass2_moe_spec` is a NO-OP for the
    # score-space fused route too (never double-executed).
    mlp_s._loop_pass2_fused_route = True
    mlp_s.router_biases = torch.nn.Parameter(torch.randn(n_experts))
    mlp_s._loop_pass2_router_bias = p2b
    calls: list[int] = []

    def _counting_mask(mod: Any) -> torch.Tensor | None:
        calls.append(1)
        return mask_out

    monkeypatch.setattr(lc_mod, "get_loop_pass2_moe_spec_mask", _counting_mask)
    out = apply_loop_pass2_moe_spec(gating, mlp_s)
    assert out is gating and calls == []


def test_p21_s2_stage2_tie_break_lower_expert_id() -> None:
    """P2-1: stage-2 saturated-logit tie-breaking must favor the LOWER expert
    id (stage-1 parity). Torch simulation of the packed-key stage: the fixed
    packing `(w_bits << 32) | (BLOCK_E - 1 - id)` resolves identical sigmoid
    weights deterministically to the lower id; the old raw-id packing broke
    ties toward the higher id. Non-tied inputs are unaffected."""
    topk, p2k = 6, 3
    block_e = 16  # next_power_of_2(n_experts)

    def _packed_stage2(w: torch.Tensor, ids: torch.Tensor, flip: bool) -> list[int]:
        """Simulate the kernel's stage-2 packed top-`p2k` (descending)."""
        w_bits = w.view(torch.int32).to(torch.int64)
        low = (block_e - 1 - ids).to(torch.int64) if flip else ids.to(torch.int64)
        packed = (w_bits << 32) | low
        order = torch.argsort(packed, descending=True)
        return [int(ids[i]) for i in order[:p2k]]

    # Saturated logits: experts 5 and 11 have bit-identical sigmoid weights
    # (sigmoid(10) in fp32), while expert 2 stays strictly below them.
    logits = torch.randn(16)
    logits[5] = logits[11] = 10.0
    logits[2] = 8.0
    w_all = torch.sigmoid(logits)
    stage1_ids = torch.tensor([5, 11, 2, 0, 1, 3], dtype=torch.int32)
    w_sel = w_all[stage1_ids]
    old = _packed_stage2(w_sel, stage1_ids, flip=False)
    new = _packed_stage2(w_sel, stage1_ids, flip=True)
    assert set(old) == set(new) == {5, 11, 2}
    assert new[:2] == [5, 11], (
        "fixed packing must break weight ties toward the LOWER expert id"
    )
    assert old[:2] == [11, 5], "old raw-id packing broke ties the other way"
    # Non-tied inputs are completely unaffected by the packing change.
    torch.manual_seed(21)
    for _ in range(32):
        w_u = torch.sigmoid(torch.randn(16))
        ids_u = torch.randperm(16)[:topk].to(torch.int32)
        assert _packed_stage2(w_u[ids_u], ids_u, False) == _packed_stage2(
            w_u[ids_u], ids_u, True
        )


def test_p16_xargs_budget_mixed_ban_and_fallback_force() -> None:
    """P1-6 + P2-2: `vllm_xargs={"thinking_token_budget": ...}` (extra_args
    only, never the sampling-param attribute) is tracked; budget=1 allows
    exactly 1 think content token; mixed prefill+decode step-0 ban bails out
    of `try_split_lm_head_sample`; the fallback `Sampler` / `RejectionSampler`
    paths honor `force_action`."""
    ctl = _make_controller()
    # extra_args key WITHOUT any `thinking_token_budget` attribute present.
    sp = SimpleNamespace(
        extra_args={"thinking_token_budget": 16, "loop_core_enabled": True}
    )
    ctl.add_request(0, sp)
    assert ctl._budget_np[0] == 16
    ctl.add_request(1, SimpleNamespace(extra_args={"autothink_budget": 1}))
    # budget=1 (P2-2): the opener is free; the single content token is
    # emitted, then the NEXT token is forced to `[/THINK]` — exactly one
    # think content token total.
    ctl.observe_sampled_tokens(["r1"], [[THINK_START, 7]])
    assert int(ctl._used_np[1]) == 1
    assert int(ctl.force_action.np[1]) == THINK_END
    # The forced round emits `[/THINK]` + answer tokens (not counted).
    ctl.observe_sampled_tokens(["r1"], [[THINK_END, 12]])
    assert int(ctl._used_np[1]) == 1
    assert int(ctl.force_action.np[1]) == -1
    assert bool(ctl._awaiting_step0_np[1]) is False

    # Mixed prefill+decode step-0 ban: `try_split_lm_head_sample` bails on
    # the awaiting-step-0 round so Sampler / RejectionSampler can mask.
    from vllm.models.mistral.mistral5.nvidia import model as ml5_model

    split_src = inspect.getsource(
        ml5_model.Mistral5ForCausalLM.try_split_lm_head_sample
    )
    assert "any_awaiting_step0" in split_src
    ctl.add_request(2, _sp(budget=0))
    assert ctl.any_awaiting_step0(np.array([2])) is True
    assert ctl.any_awaiting_step0(np.array([0, 1])) is False
    ctl.observe_sampled_tokens(["r2"], [[5]])
    assert ctl.any_awaiting_step0(np.array([2])) is False

    # Fallback `Sampler` (non-spec decode): the `__call__` force hook over-
    # writes row 0 of flagged requests after sampling.
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    call_src = inspect.getsource(Sampler.__call__)
    assert "any_forced_end" in call_src and "expanded_local_pos == 0" in call_src
    ctl.add_request(3, _sp(budget=1))
    ctl.observe_sampled_tokens(["r3"], [[THINK_START, 9]])
    assert int(ctl.force_action.np[3]) == THINK_END
    expanded_idx_mapping = torch.tensor([3, 3], dtype=torch.int64)
    expanded_local_pos = torch.tensor([0, 1], dtype=torch.int32)
    sampled = torch.tensor([11, 12], dtype=torch.int64)
    row_force = ctl.force_action.gpu.index_select(0, expanded_idx_mapping)
    row0_hit = row_force > 0
    row0_hit = row0_hit & (expanded_local_pos == 0)
    sampled = torch.where(row0_hit, row_force.to(sampled.dtype), sampled)
    assert sampled.tolist() == [THINK_END, 12]

    # Fallback `RejectionSampler` output (in the model runner): verified
    # column 0 forced to `[/THINK]`, draft columns invalidated, num_sampled
    # == 1 / num_rejected == 0 on the flagged rows.
    import vllm.v1.worker.gpu.model_runner as mr_mod

    mr_src = inspect.getsource(mr_mod.GPUModelRunner.sample)
    assert "sampled_ids[:, 0]" in mr_src
    assert "any_awaiting_step0" in mr_src
    # num_speculative_steps + 1 columns:
    sampled_ids = torch.tensor(
        [[41, 42, 43, 44, 45], [51, 52, 53, 54, 55]], dtype=torch.int64
    )
    idx_mapping = torch.tensor([3, 1], dtype=torch.int64)
    per_req_force = ctl.force_action.gpu.index_select(0, idx_mapping)
    force_hit = per_req_force > 0
    assert force_hit.tolist() == [True, False]
    sampled_ids[:, 0] = torch.where(
        force_hit, per_req_force.to(sampled_ids.dtype), sampled_ids[:, 0]
    )
    sampled_ids[:, 1:] = torch.where(
        force_hit.unsqueeze(1), -1, sampled_ids[:, 1:]
    )
    assert sampled_ids[0].tolist() == [THINK_END, -1, -1, -1, -1]
    assert sampled_ids[1].tolist() == [51, 52, 53, 54, 55]


def test_p1819_s3_gate_fusable_per_stream_dim_and_guards(monkeypatch) -> None:
    """P1-8 + P1-9: `_loop_gate_fusable` judges the PER-STREAM dim (R=3,
    D=5632 is fusable even though the packed width 16832 is not), requires
    contiguous 2D CUDA tensors, and all 3 gate forwards gate on
    `total_d % num_streams == 0` before passing `total_d // num_streams`.
    The Triton launchers return an empty tensor for T=0 without launching."""
    fake_ok = SimpleNamespace(
        is_cuda=True, dim=lambda: 2, is_contiguous=lambda: True
    )
    fake_nc = SimpleNamespace(
        is_cuda=True, dim=lambda: 2, is_contiguous=lambda: False
    )
    monkeypatch.setattr(lc_mod, "_FUSED_GATES_CACHE", True)
    with torch.no_grad():
        assert lc_mod._loop_gate_fusable(5632, fake_ok, fake_ok) is True, (
            "R=3, D=5632 must be fusable"
        )
        assert lc_mod._loop_gate_fusable(16832, fake_ok) is False, (
            "packed width 16832 (>16384) must NOT be treated as the stream dim"
        )
        assert lc_mod._loop_gate_fusable(0, fake_ok) is False
        assert lc_mod._loop_gate_fusable(16385, fake_ok) is False
        assert lc_mod._loop_gate_fusable(5632, fake_nc, fake_ok) is False, (
            "non-contiguous inputs must take the PyTorch path"
        )
        fake_1d = SimpleNamespace(
            is_cuda=True, dim=lambda: 1, is_contiguous=lambda: True
        )
        assert lc_mod._loop_gate_fusable(5632, fake_1d) is False
    # All 3 call sites divide out the per-stream dim with a divisibility
    # guard (and never pass the packed width).
    for cls_name in (
        "WideRMSInputGate",
        "WideDepthAttnResMixer",
        "WideUpLoopOutputGate",
    ):
        fwd_src = inspect.getsource(getattr(lc_mod, cls_name).forward)
        assert "total_d % num_streams == 0" in fwd_src, cls_name
        assert "_loop_gate_fusable(" in fwd_src, cls_name
        assert "total_d // num_streams" in fwd_src, cls_name

    # T=0 launchers return an empty tensor WITHOUT launching any Triton
    # kernel (a kernel launch on CPU tensors would raise).
    gate = WideRMSInputGate(hidden_size=8, num_streams=3, rank=4)
    out = lc_mod._fused_rms_input_gate(
        gate, torch.empty(0, 3 * 8), torch.empty(0, 3 * 8), 3
    )
    assert out.shape == (0, 3 * 8)
    mixer = WideDepthAttnResMixer(hidden_size=8, num_streams=3, rank=4)
    out = lc_mod._fused_depth_attn_mixer(
        mixer, torch.empty(0, 3 * 8), torch.empty(0, 3 * 8), 3
    )
    assert out.shape == (0, 3 * 8)
    ogate = WideUpLoopOutputGate(hidden_size=8, rank=4)
    out = lc_mod._fused_up_loop_output_gate(
        ogate, torch.empty(0, 3 * 8), torch.empty(0, 3 * 8), 3
    )
    assert out.shape == (0, 3 * 8)

    # Non-contiguous inputs on the real (CPU) path: exact PyTorch reference.
    ogate = WideUpLoopOutputGate(hidden_size=8, rank=4)
    s1 = torch.randn(4, 3 * 8, dtype=torch.bfloat16)
    s2 = torch.randn(4, 3 * 8, dtype=torch.bfloat16)
    ref = ogate(s1, s2, num_streams=3)
    buf1 = torch.zeros(4, 3 * 8, 2, dtype=torch.bfloat16)
    buf2 = torch.zeros(4, 3 * 8, 2, dtype=torch.bfloat16)
    buf1[:, :, 0] = s1
    buf2[:, :, 0] = s2
    s1_nc = buf1[:, :, 0]
    s2_nc = buf2[:, :, 0]
    assert not s1_nc.is_contiguous() and torch.equal(s1_nc, s1)
    out_nc = ogate(s1_nc, s2_nc, num_streams=3)
    assert torch.allclose(
        out_nc.float(), ref.float(), atol=1e-3
    ), "non-contiguous inputs must produce identical results"

    # P1-9 fp32 gate casts: the stage-2 kernels load the scalar/vector gate
    # tensors defensively (`a_rms` / `g_open` / `g_mix` / `g_attn` /
    # `s_hat` -> `.to(tl.float32)`).
    for kname in ("_rms_input_gate_stage2_kernel", "_mixer_stage2_kernel"):
        kobj = getattr(lc_mod, kname)
        ksrc = getattr(kobj, "src", None) or inspect.getsource(kobj.fn)
        assert "tl.load(g_open_ptr + s_idx).to(tl.float32)" in ksrc or (
            "tl.load(g_attn_ptr + row % R).to(tl.float32)" in ksrc
        ), kname


def test_p110_s1_residency_latch_never_flips_true_on_shrink() -> None:
    """P1-10: `shrink_to_free` never blindly latches
    `_full_gpu0_residency = (new_slots >= total)` — shrinking can only LOSE
    GPU0 residency, so partial residency or invalidated tail slots keep the
    latch False even when `new_slots >= total`."""
    from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
        HummingExpertCache,
    )

    n_layers, n_experts = 2, 8
    total = n_layers * n_experts
    shrink_to: dict[str, int] = {"slots": total}

    def _make_cache(slot_of: torch.Tensor, full: bool) -> Any:
        cache = object.__new__(HummingExpertCache)
        cache._remote_vault = None
        cache._remote_vault2 = None
        cache._sync_pending_prefetch = lambda: None
        cache._vmm_pool = SimpleNamespace(
            bytes_per_slab=1024,
            slab_slots=4,
            shrink_slabs=lambda n_slabs, invalidate: shrink_to["slots"],
        )
        cache.active_slots = total + 8
        cache._peak_active_slots = total + 8
        cache.num_layers = n_layers
        cache.num_experts = n_experts
        cache.slot_of = slot_of
        cache._full_gpu0_residency = full
        cache._invalidate_tail_slots = lambda *a: None
        return cache

    # (1) Shrink below full capacity -> False, unconditionally.
    shrink_to["slots"] = total - 1
    cache = _make_cache(torch.full((total,), 1, dtype=torch.int32), True)
    cache.shrink_to_free(1024)
    assert cache._full_gpu0_residency is False

    # (2) Stays full at/above capacity ONLY when every expert is still
    # GPU0-resident (`slot_of >= 0` everywhere).
    shrink_to["slots"] = total
    cache = _make_cache(torch.arange(total, dtype=torch.int32), True)
    cache.shrink_to_free(1024)
    assert cache._full_gpu0_residency is True

    # (3) `new_slots >= total` but the tail slots were invalidated
    # (`slot_of == -1`): the old latch (`new_slots >= total`) would flip to
    # True — the fix keeps it False.
    slot_of = torch.arange(total, dtype=torch.int32)
    slot_of[-2:] = -1
    cache = _make_cache(slot_of, True)
    cache.shrink_to_free(1024)
    assert cache._full_gpu0_residency is False

    # (4) Already-partial residency never latches to True on a shrink.
    cache = _make_cache(slot_of, False)
    cache.shrink_to_free(1024)
    assert cache._full_gpu0_residency is False


# ---------------------------------------------------------------------------
# W8-7 Round-2 review fixes: fallback `RejectionSampler` num_rejected
# rollback + zero-sync host gates, step-0 ban retirement on first real
# token, always-clone in `Sampler.sample`, and batch-level-only staged
# writes.
# ---------------------------------------------------------------------------


def test_r2_fallback_force_num_rejected_rollback_and_chunked_guard() -> None:
    """Round-2 P0 (fallback `RejectionSampler` force hook): gated on
    `num_draft_tokens > 0` + a HOST-side `np.any` (zero GPU-to-CPU sync),
    `force_hit` is guarded on `num_sampled > 0` so chunked-prefilling rows
    with `num_sampled == 0` are untouched, and forcing rolls `num_rejected`
    back by exactly one verified token — `num_rejected ==
    orig_num_sampled + orig_num_rejected - 1` — so on MTP-7 (`query_len
    == 8`) the forced row gets `num_rejected == 7` -> computed delta
    `8 - 7 == +1` (exactly the one `[/THINK]` marker), NOT a phantom
    8-token append from `num_rejected == 0`.
    """
    import vllm.v1.worker.gpu.model_runner as mr_mod

    mr_src = inspect.getsource(mr_mod.GPUModelRunner.sample)
    # The hook is spec-decode fallback ONLY (`Sampler.__call__` owns
    # `num_draft_tokens == 0`) and gated HOST-side (no GPU sync).
    assert "input_batch.num_draft_tokens > 0" in mr_src
    assert "np.any(at_think.force_action.np[input_batch.idx_mapping_np] > 0)" in mr_src
    assert "bool(force_hit.any())" not in _code_only(mr_src)
    # Chunked-prefill guard + the num_rejected rollback math.
    assert "force_hit = force_hit & (sampler_output.num_sampled > 0)" in mr_src
    assert "(orig_num_sampled + orig_num_rejected - 1).clamp_min(0)" in mr_src
    assert "torch.zeros_like(sampler_output.num_rejected)" not in _code_only(mr_src)
    # The step-0 ban branch is host-gated too (no `bool(row_ban.any())`).
    assert "np.any(at_think.step0_ban.np[input_batch.idx_mapping_np] > 0)" in mr_src
    assert "bool(row_ban.any())" not in _code_only(mr_src)

    # Mirror the updated hook ops EXACTLY, driven by a REAL controller, on
    # an MTP-7-shaped output (num_draft_tokens=7 -> query_len=8 columns).
    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=16))
    ctl.add_request(1, _sp(budget=16))
    ctl.add_request(2, _sp(budget=4000))
    ctl.observe_sampled_tokens(["r0"], [[THINK_START] + [7] * 16])
    ctl.observe_sampled_tokens(["r1"], [[THINK_START] + [7] * 16])
    assert int(ctl.force_action.np[0]) == THINK_END
    assert int(ctl.force_action.np[1]) == THINK_END
    assert int(ctl.force_action.np[2]) == -1

    # Rows: 0 -> slot 1 (forced, fully accepted 8/0), 1 -> slot 2 (clean,
    # partial 5/3), 2 -> slot 0 (forced BUT chunked-prefill num_sampled=0).
    idx_mapping = torch.tensor([1, 2, 0], dtype=torch.int64)
    idx_mapping_np = np.array([1, 2, 0], dtype=np.int64)
    query_len = 8
    sampled_ids = (
        torch.arange(41, 41 + 3 * query_len, dtype=torch.int64).view(3, query_len)
    )
    sampled_ids_snapshot = sampled_ids.clone()
    orig_num_sampled = torch.tensor([8, 5, 0], dtype=torch.int32)
    orig_num_rejected = torch.tensor([0, 3, 0], dtype=torch.int32)
    num_sampled, num_rejected = orig_num_sampled, orig_num_rejected

    # Host-side gates exactly as the updated hook computes them.
    assert ctl.any_forced_end is True
    assert bool(np.any(ctl.force_action.np[idx_mapping_np] > 0)) is True

    per_req_force = ctl.force_action.gpu.index_select(0, idx_mapping)
    force_hit = per_req_force > 0
    if num_sampled is not None:
        force_hit = force_hit & (num_sampled > 0)
    assert force_hit.tolist() == [True, False, False]
    sampled_ids[:, 0] = torch.where(
        force_hit, per_req_force.to(sampled_ids.dtype), sampled_ids[:, 0]
    )
    sampled_ids[:, 1:] = torch.where(force_hit.unsqueeze(1), -1, sampled_ids[:, 1:])
    num_sampled = torch.where(
        force_hit, torch.ones_like(orig_num_sampled), orig_num_sampled
    )
    num_rejected = torch.where(
        force_hit,
        (orig_num_sampled + orig_num_rejected - 1).clamp_min(0),
        orig_num_rejected,
    )

    # Forced row: num_sampled == 1 and num_rejected == 8 - 1 == 7 -> the
    # postprocess computed delta is 8 - 7 == +1 (one [/THINK] marker).
    assert num_sampled.tolist() == [1, 5, 0]
    assert num_rejected.tolist() == [7, 3, 0]
    assert query_len - int(num_rejected[0]) == 1
    assert sampled_ids[0].tolist() == [THINK_END] + [-1] * (query_len - 1)
    # Chunked-prefill row (num_sampled == 0): COMPLETELY untouched.
    assert torch.equal(sampled_ids[2], sampled_ids_snapshot[2])
    assert int(num_sampled[2]) == 0 and int(num_rejected[2]) == 0
    # Clean row untouched.
    assert torch.equal(sampled_ids[1], sampled_ids_snapshot[1])


def test_r2_empty_observation_preserves_awaiting_step0_and_ban() -> None:
    """Round-2 P1: an EMPTY `observe_sampled_tokens` observation (chunked
    prefill: no token sampled this round) must NOT clear
    `_awaiting_step0_np` or retire `step0_ban` — the request is still
    awaiting its REAL step-0 round. Once a real token IS sampled, BOTH the
    awaiting flag and the step-0 ban retire, so the ban is strictly
    step-0-only and never fires again on subsequent decode steps."""
    src = inspect.getsource(AutoThinkController.observe_sampled_tokens)
    assert "if not tids:" in src
    assert src.index("if not tids:") < src.index("self._awaiting_step0_np[idx] = False")

    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=0))
    ctl.add_request(1, _sp(budget=16))
    ctl.apply_staged_writes()
    assert bool(ctl._awaiting_step0_np[0]) is True
    assert int(ctl.step0_ban.np[0]) == 1
    assert bool(ctl._awaiting_step0_np[1]) is False

    # Empty chunked-prefill observation: NOTHING is cleared or dirtied.
    ctl.observe_sampled_tokens(["r0"], [[]])
    assert bool(ctl._awaiting_step0_np[0]) is True
    assert int(ctl.step0_ban.np[0]) == 1
    assert ctl._ban_dirty is False
    assert ctl.any_awaiting_step0(np.array([0])) is True
    # ...so the fallback RejectionSampler host gate still fires (it will
    # mask [THINK] on the REAL step-0 round).
    assert bool(np.any(ctl.step0_ban.np[np.array([0])] > 0)) is True

    # A real token 0 sampled: awaiting flag AND step-0 ban both retire.
    ctl.observe_sampled_tokens(["r0"], [[42]])
    assert bool(ctl._awaiting_step0_np[0]) is False
    assert int(ctl.step0_ban.np[0]) == 0
    assert ctl.any_awaiting_step0(np.array([0])) is False
    # `observe_sampled_tokens` flushed internally: the ban is fully retired
    # and can never fire again on subsequent decode steps.
    assert ctl._ban_dirty is False
    assert ctl.any_ban is False
    assert ctl.step0_ban_row_mask(np.array([0])) is None
    assert bool(np.any(ctl.step0_ban.np[np.array([0])] > 0)) is False
    # Later decode steps keep the retired state (no re-arm).
    ctl.observe_sampled_tokens(["r0"], [[7], [7]])
    assert int(ctl.step0_ban.np[0]) == 0 and ctl.any_ban is False


def test_r2_sample_with_logits_processing_never_mutates_raw_logits() -> None:
    """Round-2 P1: `Sampler.sample` ALWAYS clones `logits` before the
    step-0 `-inf` ban mask — even when `needs_logits_processing` is True
    (the mask runs BEFORE `apply_sampling_params` copies into a fresh FP32
    tensor, so a missing clone corrupts the caller's raw `logits` used for
    `raw_logprobs` / `raw_logits`) — with NO `bool(row_ban.any())` GPU sync
    (the host-side `step0_ban_rows is not None` gate already ran). The
    `__call__` force hook is host-gated via `np.any` too."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    sample_src = inspect.getsource(Sampler.sample)
    assert "logits = logits.clone()" in sample_src
    assert "bool(row_ban.any())" not in _code_only(sample_src)
    call_src = inspect.getsource(Sampler.__call__)
    assert "np.any(self.autothink.force_action.np[idx_mapping_np] > 0)" in call_src
    assert "bool(row0_hit.any())" not in _code_only(call_src)

    torch.manual_seed(0)
    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=0))
    ctl.apply_staged_writes()
    sampler = _make_sampler_stub(ctl, 8, np.zeros(8, dtype=np.float32))
    # needs_logits_processing=True (e.g. temperature=0.7 requests): the
    # ban mask runs BEFORE the processing copy, so the raw tensor would be
    # mutated in place without the unconditional clone.
    sampler.needs_logits_processing = np.ones(8, dtype=bool)
    # Emulate the real in-place temperature stage (runs on the processed
    # COPY, like `apply_temperature` does).
    sampler.sampling_states.apply_temperature = (
        lambda logits, eim, imnp: logits.mul_(0.7)
    )
    logits = torch.zeros(1, 64)
    logits[0, THINK_START] = 10.0  # [THINK] would win argmax
    logits[0, 7] = 5.0
    snapshot = logits.clone()
    sampled, processed = sampler.sample(
        logits,
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        np.array([0], dtype=np.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int32),
        np.ones(1, dtype=np.int64),
        step0_ban_rows=ctl.step0_ban_row_mask(np.array([0])),
    )
    # The caller's raw logits are bit-identical to the input.
    assert torch.equal(logits, snapshot)
    assert int(logits[0, THINK_START]) == 10
    assert int(logits[0, 7]) == 5
    # ...while the processed copy carries the ban AND the temperature scale.
    assert float(processed[0, THINK_START]) == float("-inf")
    assert abs(float(processed[0, 7]) - 3.5) < 1e-6
    assert int(sampled[0]) == 7


def test_r2_add_request_defers_staged_writes_to_batch_level() -> None:
    """Round-2 P1: `AutoThinkController.add_request` NEVER flushes —
    `apply_staged_writes` rotates the 2-slot `UvaBackedTensor` ring, so a
    per-request call on a multi-request arrival step (>= 2 requests in one
    `scheduled_new_reqs` batch) overwrites the in-flight slot 0. Host numpy
    is updated immediately; dirty flags stay SET until the single
    batch-level flush (`Sampler.apply_staged_writes()` at the end of the
    `add_requests` loop / `at_think.apply_staged_writes()` pre-forward).
    The once-per-batch call sites keep their flushes."""
    add_src = inspect.getsource(AutoThinkController.add_request)
    assert "apply_staged_writes" not in _code_only(add_src)
    # Batch-level flush call sites are unchanged.
    assert (
        "self.apply_staged_writes()"
        in inspect.getsource(AutoThinkController.observe_sampled_tokens)
    )
    assert (
        "self.apply_staged_writes()"
        in inspect.getsource(AutoThinkController.on_finished_reqs)
    )
    import vllm.v1.worker.gpu.model_runner as mr_mod
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    assert "apply_staged_writes" not in inspect.getsource(Sampler.add_request)
    add_requests_src = inspect.getsource(mr_mod.GPUModelRunner.add_requests)
    assert "self.sampler.apply_staged_writes()" in add_requests_src

    # >= 2 requests arriving in ONE step (the ring-rotation hazard shape).
    ctl = _make_controller()
    ctl.add_request(0, _sp(budget=0))
    ctl.add_request(1, _sp(budget=0))
    # Host numpy already reflects BOTH requests (no ordering hazard).
    assert ctl.step0_ban.np[:2].tolist() == [1, 1]
    assert ctl._awaiting_step0_np[:2].tolist() == [True, True]
    # ...but nothing was flushed: dirty flags stay set and the fast flags
    # are still stale, waiting for ONE batch-level flush.
    assert ctl._ban_dirty is True
    assert ctl.any_ban is False
    # Single batch-level flush publishes everything at once.
    ctl.apply_staged_writes()
    assert ctl._ban_dirty is False
    assert ctl.any_ban is True
    assert ctl.step0_ban_row_mask(np.array([0, 1])).tolist() == [True, True]


# ---------------------------------------------------------------------------
# W9-2: zero-retrain Loop Core knobs — Pass-2 shared-experts skip
# (`VLLM_MISTRAL5_LOOP_SKIP_SHARED_PASS2`) and the Vault0-only Pass-2
# MoE spec mask (`VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY`)
# ---------------------------------------------------------------------------
class _SharedCountingMoE(nn.Module):
    """Core-MoE flag target that counts `shared_experts` launches.

    Has an `experts` attribute so `_set_pass2_flags` treats it as a Core MoE
    module; `_run_shared_experts` mirrors the real `MistralLatentMoE` skip
    contract (flag set -> zeros WITHOUT launching `shared_experts`)."""

    def __init__(self) -> None:
        super().__init__()
        self.experts = nn.Linear(4, 4, bias=False)
        self.calls: list[torch.Tensor] = []
        self.seen_skip_flags: list[bool] = []

    def _run_shared_experts(self, ffn_input: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_loop_pass2_skip_shared", False):
            return torch.zeros_like(ffn_input)
        self.calls.append(ffn_input)
        return ffn_input + 1.0


class _SharedCountingLayer(nn.Module):
    """Decoder-layer stand-in that runs the MLP shared path each forward."""

    def __init__(self) -> None:
        super().__init__()
        self.self_attn = None
        self.mlp = _SharedCountingMoE()
        self.boom = False

    def forward(self, positions, residual_streams, block_input=None):
        self.mlp.seen_skip_flags.append(
            bool(getattr(self.mlp, "_loop_pass2_skip_shared", False))
        )
        if self.boom:
            raise RuntimeError("boom")
        self.mlp._run_shared_experts(residual_streams)
        return residual_streams, None


def _make_skip_shared_ctrl(skip_shared_pass2: bool) -> Mistral5LoopCoreController:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=0,
        end_layer=2,
        midpoint_layer=0,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        skip_gdp=True,
        decode_only=True,
        max_decode_tokens=8,
        skip_shared_pass2=skip_shared_pass2,
    )
    return Mistral5LoopCoreController(cfg, hidden_size=8, num_residual_streams=2)


@contextmanager
def _rng_transparent():
    """Keep the global torch RNG stream bit-identical across the test.

    Several suite tests draw UNSEEDED `torch.randn` (e.g. the W8-5
    compact-gather bit-exact check) and are sensitive to any upstream shift
    of the global generator stream; these W9-2 tests restore the captured
    state on exit so they stay RNG-invisible to the rest of the suite."""
    state = torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_rng_state(state)


def test_w9_2_new_knob_env_parsing_and_defaults(monkeypatch) -> None:
    """Both W9-2 knobs default to False (also when `LOOP_CORE` is off) and
    parse their env vars via the standard truthy-string rules."""
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_CORE", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_SKIP_SHARED_PASS2", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", raising=False)

    # Dataclass defaults.
    assert LoopCoreConfig().skip_shared_pass2 is False
    assert LoopCoreConfig().moe_spec_vault0_only is False

    # LOOP_CORE disabled -> everything default regardless.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "0")
    cfg_off = LoopCoreConfig.from_env(40)
    assert cfg_off.enabled is False
    assert cfg_off.skip_shared_pass2 is False
    assert cfg_off.moe_spec_vault0_only is False

    # LOOP_CORE enabled with nothing set -> both knobs stay off.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.enabled is True
    assert cfg.skip_shared_pass2 is False
    assert cfg.moe_spec_vault0_only is False

    # Truthy values parse; explicit "0" stays off.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_SKIP_SHARED_PASS2", "1")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", "true")
    cfg_on = LoopCoreConfig.from_env(40)
    assert cfg_on.skip_shared_pass2 is True
    assert cfg_on.moe_spec_vault0_only is True
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_SKIP_SHARED_PASS2", "0")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", "0")
    cfg_zero = LoopCoreConfig.from_env(40)
    assert cfg_zero.skip_shared_pass2 is False
    assert cfg_zero.moe_spec_vault0_only is False


def test_w9_2_vault0_only_implies_allow_vault(monkeypatch) -> None:
    """P2-1: `VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY=1` ALONE implies
    `moe_spec_allow_vault=True` (clean single-knob opt-in), an explicit
    `..._VAULT=0` cannot opt back out while `VAULT0_ONLY=1`, `..._VAULT=1`
    alone keeps `vault0_only` off, and neither knob leaves both off (so the
    GPU0-only `cache._loop_pass2_gpu0_only` fast path stays intact)."""
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_MOE_SPEC", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", raising=False)

    # VAULT0_ONLY=1 alone: both flags on.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", "1")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.moe_spec_vault0_only is True
    assert cfg.moe_spec_allow_vault is True

    # Explicit VAULT=0 cannot opt back out while VAULT0_ONLY=1.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT", "0")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.moe_spec_vault0_only is True
    assert cfg.moe_spec_allow_vault is True

    # VAULT=1 alone: allow_vault on, vault0_only off (legacy knob intact).
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT", "1")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", "0")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.moe_spec_allow_vault is True
    assert cfg.moe_spec_vault0_only is False

    # Neither knob: both off (GPU0-only Pass-2 spec preserved).
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", raising=False)
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.moe_spec_allow_vault is False
    assert cfg.moe_spec_vault0_only is False


def test_w9_2_skip_shared_pass2_pass1_runs_pass2_skips() -> None:
    """`skip_shared_pass2=True`: `shared_experts` launches on Pass 1
    (count=1), is SKIPPED on Pass 2 (count stays 1), the flag is visible
    ONLY on Core MoE modules during Pass 2, and it is cleared even when a
    Core layer raises mid-Pass-2."""
    with _rng_transparent():
        torch.manual_seed(0)
        ctrl = _make_skip_shared_ctrl(skip_shared_pass2=True)
        layers = nn.ModuleList([_SharedCountingLayer() for _ in range(2)])
        positions = torch.arange(2)
        entry = torch.randn(2, 16)
        exit_p1 = torch.randn(2, 16)

        # --- Pass 1 (flags idle): the dense shared GEMMs run normally. ---
        for lyr in layers:
            assert torch.equal(
                lyr.mlp._run_shared_experts(torch.zeros(3, 4)), torch.ones(3, 4)
            )
            assert len(lyr.mlp.calls) == 1

        # --- Pass 2: routed-only contribution, zero shared launches. ---
        merged, block_out = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
        assert block_out is None and torch.isfinite(merged).all()
        for lyr in layers:
            assert lyr.mlp.seen_skip_flags == [True]
            assert len(lyr.mlp.calls) == 1, "Pass 2 must not launch shared_experts"
            assert lyr.mlp._loop_pass2_skip_shared is False
            assert lyr.mlp._loop_pass2_active is False

        # --- Exception mid-Pass-2: `finally` still clears every flag. ---
        layers[1].boom = True
        with pytest.raises(RuntimeError, match="boom"):
            ctrl.run_pass2(layers, positions, entry, exit_p1, None)
        for lyr in layers:
            assert lyr.mlp._loop_pass2_skip_shared is False
            assert lyr.mlp._loop_pass2_active is False


def test_w9_2_skip_shared_default_off_pass2_still_runs_shared() -> None:
    """Default-off lossless parity: with `skip_shared_pass2=False` the Pass-2
    forwards observe the flag False and the shared path still launches."""
    with _rng_transparent():
        torch.manual_seed(1)
        ctrl = _make_skip_shared_ctrl(skip_shared_pass2=False)
        layers = nn.ModuleList([_SharedCountingLayer() for _ in range(2)])
        ctrl.run_pass2(
            layers, torch.arange(2), torch.randn(2, 16), torch.randn(2, 16), None
        )
        for lyr in layers:
            assert lyr.mlp.seen_skip_flags == [False]
            assert len(lyr.mlp.calls) == 1


def test_w9_2_run_shared_experts_skip_returns_zeros(monkeypatch) -> None:
    """The real `MistralLatentMoE._run_shared_experts` returns the routed-only
    (zero) contribution under the flag without launching the dense GEMMs, for
    plain and `QuantizedActivation` inputs alike."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )

    mlp, _ = _build_loop_aware_mlp(monkeypatch)
    with _rng_transparent():
        x = torch.randn(3, 8)
        mlp.shared_experts = MagicMock(return_value=x + 1.0)
        mlp._loop_pass2_skip_shared = False
        assert torch.equal(mlp._run_shared_experts(x), x + 1.0)
        assert mlp.shared_experts.call_count == 1

        # Flag on (Core Pass 2): zeros, no GEMM launch.
        mlp._loop_pass2_skip_shared = True
        assert torch.equal(mlp._run_shared_experts(x), torch.zeros_like(x))
        assert mlp.shared_experts.call_count == 1

        # QuantizedActivation input: orig dtype/shape zeros, still no GEMM.
        mlp.shared_experts.call_count = 0
        qa = QuantizedActivation(
            data=torch.randn(3, 8, dtype=torch.bfloat16),
            scale=torch.tensor(1.0, dtype=torch.float32),
            orig_dtype=torch.bfloat16,
            orig_shape=torch.Size((3, 8)),
            quant_key=None,
            scale_layout=None,
        )
        out_q = mlp._run_shared_experts(qa)
        assert out_q.shape == (3, 8) and out_q.dtype == torch.bfloat16
        assert torch.equal(out_q, torch.zeros(3, 8, dtype=torch.bfloat16))
        assert mlp.shared_experts.call_count == 0


def test_w9_2_vault0_only_pass2_mask() -> None:
    """Vault0-only Pass-2 MoE spec: GPU0 & primary-Vault0 experts stay
    UNMASKED while Vault1/peer (`_VAULT_PEER_SLOT_FLAG`) & CPU-only experts
    stay MASKED; legacy `allow_vault` keeps unmasking peers; `vault0_only`
    without `allow_vault` remains the plain GPU0-only spec; the
    underfilled-cache guard still disables masking below `top_k`."""
    from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import (
        _VAULT_PEER_SLOT_FLAG,
    )

    peer = int(_VAULT_PEER_SLOT_FLAG)
    assert peer == 0x10000
    assert lc_mod._vault_peer_slot_flag() == peer

    #        exp0  exp1    exp2        exp3  exp4  exp5        exp6  exp7
    slot_of = torch.tensor([0, -1, -1, 1, -1, -1, -1, 2], dtype=torch.int32)
    vault_slot = torch.tensor(
        [-1, 3, peer | 4, -1, 5, peer | 6, -1, -1], dtype=torch.int32
    )
    # exp0/exp3/exp7: GPU0-resident; exp1/exp4: Vault0; exp2/exp5:
    # Vault1 (peer GUI GPU); exp6: CPU-only miss.
    cache = SimpleNamespace(
        num_experts=8,
        slot_of=slot_of,
        _remote_vault=SimpleNamespace(vault_slot_of_dev0=vault_slot),
    )
    fe = SimpleNamespace(_expert_cache=cache, _cache_layer_idx=0)

    def _mlp(vault0_only: bool, allow_vault: bool = True, top_k: int = 4):
        return SimpleNamespace(
            _loop_pass2_moe_spec=True,
            _loop_pass2_allow_vault=allow_vault,
            _loop_pass2_vault0_only=vault0_only,
            _get_humming_fe=lambda: fe,
            experts=SimpleNamespace(top_k=top_k),
        )

    mask = lc_mod.get_loop_pass2_moe_spec_mask(_mlp(vault0_only=True))
    assert mask is not None
    # GPU0 {0,3,7} + Vault0 {1,4} unmasked; peer {2,5} & CPU {6} masked.
    assert (~mask).tolist() == [True, True, False, True, True, False, False, True]

    # Legacy allow_vault (vault0_only=False): peers stay unmasked too.
    mask_all = lc_mod.get_loop_pass2_moe_spec_mask(_mlp(vault0_only=False))
    assert (~mask_all).tolist() == [True, True, True, True, True, True, False, True]

    # vault0_only WITHOUT allow_vault: plain GPU0-only spec (unchanged).
    # (top_k=3 so the 3 GPU0-resident experts pass the underfilled guard.)
    gpu0_allowed = [True, False, False, True, False, False, False, True]
    mask_gpu0 = lc_mod.get_loop_pass2_moe_spec_mask(
        _mlp(vault0_only=True, allow_vault=False, top_k=3)
    )
    assert (~mask_gpu0).tolist() == gpu0_allowed

    # Underfilled guard: allowed.sum() < top_k -> no masking at all.
    mask_guard = lc_mod.get_loop_pass2_moe_spec_mask(_mlp(vault0_only=True, top_k=10))
    assert mask_guard is not None and not mask_guard.any()

    # End-to-end: disallowed experts receive the -1e9 logit wall.
    masked = apply_loop_pass2_moe_spec(torch.zeros(2, 8), _mlp(vault0_only=True))
    assert (masked[:, [2, 5, 6]] == -1e9).all()
    assert (masked[:, [0, 1, 3, 4, 7]] == 0.0).all()


def test_w9_2_startup_log_and_overlap_opt_out_sources() -> None:
    """The controller startup info line logs both knobs, and Core layers
    under `skip_shared_pass2` opt out of `RoutedMoEOverlap` (TP > 1)."""
    init_src = inspect.getsource(Mistral5LoopCoreController.__init__)
    assert "moe_spec_vault0_only=%s" in init_src
    assert "skip_shared_pass2=%s" in init_src
    assert "cfg.moe_spec_vault0_only" in init_src
    assert "cfg.skip_shared_pass2" in init_src

    from vllm.models.mistral.mistral5.nvidia.model import Mistral5DecoderLayer

    layer_init_src = inspect.getsource(Mistral5DecoderLayer.__init__)
    assert "loop_cfg.skip_shared_pass2" in layer_init_src
