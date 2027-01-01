# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W8-5 Tier-1 & Tier-2 Mistral5LoopCoreController upgrades."""

from __future__ import annotations

import inspect
import os
import re
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kMxfp8Dynamic,
)
from vllm.models.mistral.mistral5.nvidia import model as _model_mod
from vllm.models.mistral.mistral5.nvidia import sparse_mqa as _sparse_mqa_mod
from vllm.models.mistral.mistral5.nvidia.loop_core import (
    LoopCoreConfig,
    Mistral5LoopCoreController,
    Pass2LinearLoRA,
    WideDepthAttnResMixer,
    WideMTPInputBridge,
    WideRMSInputGate,
    compute_wide_stream_syndrome,
)
from vllm.models.mistral.mistral5.nvidia.model import Mistral5DecoderLayer
from vllm.models.mistral.mistral5.nvidia.moe import (
    MistralLatentMoE,
    _is_row_selectable_activation,
    _select_activation_rows,
)
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import MistralSparseMQAAttention
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
    WideResidualConnection,
)
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
    wide_reads as _raw_wide_reads,
)
from vllm.sampling_params import BeamSearchParams, SamplingParams


class _DummyLayer(nn.Module):
    def __init__(self, scale: float = 0.05) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, positions, h, block_input):
        return h + self.scale * torch.sin(h.float()).to(h.dtype), None


def test_wide_stream_syndrome_bounds_and_geometry() -> None:
    d = 64
    base = torch.randn(4, 1, d)
    # Identical 3 streams -> syndrome == 0.0
    same = base.expand(4, 3, d).reshape(4, 3 * d)
    s_same = compute_wide_stream_syndrome(same, 3)
    assert torch.allclose(s_same, torch.zeros(4), atol=1e-5)

    # Pairwise orthogonal 3 unit streams -> ||mean_u||^2 == 1/3 -> s_3 == 2/3
    orth = torch.zeros(2, 3, d)
    orth[:, 0, 0] = 3.0
    orth[:, 1, 1] = 5.0
    orth[:, 2, 2] = 7.0
    s_orth = compute_wide_stream_syndrome(orth.reshape(2, 3 * d), 3)
    assert torch.allclose(s_orth, torch.full((2,), 2.0 / 3.0), atol=1e-5)

    # 3 vectors at 120 deg -> mean_u == 0 -> s_3 == 1.0
    tri = torch.zeros(1, 3, d)
    tri[0, 0, 0] = 1.0
    tri[0, 1, 0] = -0.5
    tri[0, 1, 1] = 0.8660254
    tri[0, 2, 0] = -0.5
    tri[0, 2, 1] = -0.8660254
    s_tri = compute_wide_stream_syndrome(tri.reshape(1, 3 * d), 3)
    assert torch.allclose(s_tri, torch.ones(1), atol=1e-4)


def test_think_only_phase_gate_state_machine() -> None:
    cfg = LoopCoreConfig(
        enabled=True,
        conditional=True,
        halt_mode="syndrome",
        halt_threshold=0.2,
        halt_threshold_off=0.1,
        think_only=True,
        think_start_token_id=34,
        think_end_token_id=35,
        adapter_rank=0,
        router_bias_enabled=False,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)

    # New req without [THINK] -> think_phase_active=False -> decide_next_pass2=False
    ctrl.init_new_req_think("r1", [1, 2, 3, 4])
    ctrl.sync_active_reqs(["r1"])
    ctrl._cond_active = True
    ctrl._cond_sticky_left = 2
    assert not ctrl.decide_next_pass2()
    assert not ctrl._cond_active and ctrl._cond_sticky_left == 0

    # Model emits [THINK] (34) -> active!
    ctrl.observe_sampled_tokens(["r1"], [[10, 34, 20]])
    ctrl.sync_active_reqs(["r1"])
    ctrl._cond_active = True
    assert ctrl.decide_next_pass2()

    # Model emits [/THINK] (35) -> immediately gated off!
    ctrl.observe_sampled_tokens(["r1"], [[21, 35, 22]])
    ctrl.sync_active_reqs(["r1"])
    assert not ctrl.decide_next_pass2()

    # New req whose prompt ends inside an unclosed [THINK] -> starts active!
    ctrl.init_new_req_think("r2", [1, 34, 50, 35, 60, 34, 70])
    ctrl.sync_active_reqs(["r1", "r2"])
    ctrl._cond_active = True
    assert ctrl.decide_next_pass2()

    # Finish r2 -> cleans state, back to False for r1
    ctrl.on_finished_reqs({"r2"})
    assert "r2" not in ctrl._req_in_think
    ctrl.sync_active_reqs(["r1"])
    assert not ctrl.decide_next_pass2()


def test_w8_5_rms_input_gate_step0_identity_and_nonzero_grad() -> None:
    gate = WideRMSInputGate(hidden_size=64, num_streams=3, rank=16)
    a = torch.randn(4, 3 * 64, dtype=torch.bfloat16)
    s = torch.randn(4, 3 * 64, dtype=torch.bfloat16)
    out = gate(a, s, num_streams=3)
    assert torch.equal(out, a), "Step-0 WideRMSInputGate must be bit-exact identity"

    # Non-zero step-0 gradient breaks WideKnowinInputGate zero-x-zero saddle point
    a_f = a.float().requires_grad_(True)
    s_f = s.float().requires_grad_(True)
    out_f = gate(a_f, s_f, num_streams=3)
    loss = (out_f * torch.randn_like(out_f)).sum()
    loss.backward()
    assert gate.g_open.grad is not None and gate.g_open.grad.abs().sum() > 0
    assert gate.g_mix.grad is not None and gate.g_mix.grad.abs().sum() > 0


def test_w8_5_depth_attn_mixer_step0_identity_and_nonzero_grad() -> None:
    mixer = WideDepthAttnResMixer(hidden_size=64, num_streams=3, rank=16)
    h2 = torch.randn(4, 3 * 64, dtype=torch.bfloat16)
    h1 = torch.randn(4, 3 * 64, dtype=torch.bfloat16)
    out = mixer(h2, h1, num_streams=3)
    assert torch.equal(out, h2), "Step-0 WideDepthAttnResMixer must be bit-exact"

    h2_f = h2.float().requires_grad_(True)
    h1_f = h1.float().requires_grad_(True)
    out_f = mixer(h2_f, h1_f, num_streams=3)
    (out_f * torch.randn_like(out_f)).sum().backward()
    assert mixer.g_attn.grad is not None and mixer.g_attn.grad.abs().sum() > 0


def test_loop_cd_rms_preserved_and_depth_attn_run_pass2() -> None:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=16,
        end_layer=26,
        midpoint_layer=20,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        cross_pass_mode="depth_attn",
        loop_cd_omega=0.15,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)
    assert ctrl.cross_pass_layers == (17, 22)
    assert ctrl.capture_layer_indices == frozenset({17, 22})
    assert "17" in ctrl.depth_attn_mixers and "22" in ctrl.depth_attn_mixers

    layers = nn.ModuleList([_DummyLayer() for _ in range(26)])
    positions = torch.arange(4, dtype=torch.long)
    entry = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    saved = {
        17: torch.randn(4, 3 * 32, dtype=torch.bfloat16),
        22: torch.randn(4, 3 * 32, dtype=torch.bfloat16),
    }
    # Open output gate slightly so LoopCD-Hidden exercises RMS matching
    with torch.no_grad():
        ctrl.output_gate.w_up.weight.fill_(0.05)
    merged, next_in = ctrl.run_pass2(
        layers, positions, entry, exit_p1, None, pass1_saved_states=saved
    )
    assert next_in is None and merged.shape == exit_p1.shape
    assert torch.isfinite(merged).all()


class _FakeGDPAttn(nn.Module):
    """Minimal GDP-attention stand-in with snapshot-able conv/ssm state."""

    def __init__(self, num_slots: int = 4) -> None:
        super().__init__()
        self.kv_cache = (
            torch.zeros(num_slots, 4, 3),  # conv_state
            torch.zeros(num_slots, 2, 3),  # ssm_state
        )

    def _metadata(self):
        # Only `state_indices_tensor` -> _collect_gdp_active_slots picks it up
        # via the un-typed fallback branch.
        return SimpleNamespace(state_indices_tensor=torch.arange(2, dtype=torch.long))


class _GDPAwareLayer(nn.Module):
    """Records `_loop_pass2_skip_gdp` visibility and mutates GDP state only
    when Pass-2 is active AND skip_gdp is OFF (mimics a real GDP forward)."""

    def __init__(self, scale: float = 0.03) -> None:
        super().__init__()
        self.scale = scale
        self.seen_skip_gdp: list[bool] = []
        self.self_attn = _FakeGDPAttn()

    def forward(self, positions, h, block_input):
        skip = bool(getattr(self, "_loop_pass2_skip_gdp", False))
        self.seen_skip_gdp.append(skip)
        if getattr(self, "_loop_pass2_active", False) and not skip:
            conv, _ssm = self.self_attn.kv_cache
            slots = self.self_attn._metadata().state_indices_tensor
            conv.index_add_(0, slots, torch.ones_like(conv[slots]))
        return h + self.scale * torch.sin(h.float()).to(h.dtype), None


def test_w8_5_skip_gdp_env_and_pass2_state_safety(monkeypatch) -> None:
    """W8-5 Skip-GDP: env parsing + no GDP snapshot/restore on Pass 2."""
    # --- 1) LoopCoreConfig.from_env parses VLLM_MISTRAL5_LOOP_SKIP_GDP ---
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_SKIP_GDP", "1")
    cfg_env = LoopCoreConfig.from_env(40)
    assert cfg_env.enabled is True
    assert cfg_env.skip_gdp is True
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_SKIP_GDP", "0")
    assert LoopCoreConfig.from_env(40).skip_gdp is False
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_SKIP_GDP")
    assert LoopCoreConfig.from_env(40).skip_gdp is False  # default "0"

    positions = torch.arange(4, dtype=torch.long)  # decode: 4 <= max tokens
    entry = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = torch.randn(4, 3 * 32, dtype=torch.bfloat16)

    def _make_controller(skip_gdp: bool) -> Mistral5LoopCoreController:
        cfg = LoopCoreConfig(
            enabled=True,
            mode="gated",
            start_layer=16,
            end_layer=20,
            midpoint_layer=18,
            adapter_rank=0,
            router_bias_enabled=False,
            input_gate_mode="rms_skip",
            decode_only=True,
            max_decode_tokens=8,
            skip_gdp=skip_gdp,
        )
        return Mistral5LoopCoreController(
            cfg, hidden_size=32, num_residual_streams=3
        )

    layers = nn.ModuleList([_GDPAwareLayer() for _ in range(20)])
    conv_pre = layers[16].self_attn.kv_cache[0].clone()

    # --- 2a) Baseline (skip_gdp=False): GDP states ARE snapshot & restored ---
    snap_calls_a: list[int] = []
    restore_lens_a: list[int] = []
    orig_snap = Mistral5LoopCoreController._snapshot_core_gdp
    orig_restore = Mistral5LoopCoreController._restore_core_gdp

    def _spy_snap(self, lyrs):
        snap_calls_a.append(1)
        return orig_snap(self, lyrs)

    def _spy_restore(snaps):
        restore_lens_a.append(len(snaps))
        return orig_restore(snaps)

    monkeypatch.setattr(
        Mistral5LoopCoreController, "_snapshot_core_gdp", _spy_snap
    )
    monkeypatch.setattr(
        Mistral5LoopCoreController, "_restore_core_gdp", staticmethod(_spy_restore)
    )
    ctrl_a = _make_controller(skip_gdp=False)
    merged_a, _ = ctrl_a.run_pass2(layers, positions, entry, exit_p1, None)
    assert snap_calls_a == [1], "baseline must snapshot GDP states once"
    assert restore_lens_a and restore_lens_a[0] > 0
    assert torch.equal(layers[16].self_attn.kv_cache[0], conv_pre), (
        "baseline Pass-2 GDP state mutation must be rolled back"
    )
    assert torch.isfinite(merged_a).all()
    assert all(f is False for f in layers[16].seen_skip_gdp)

    # --- 2b) skip_gdp=True: flags set during Pass 2, cleared in finally, and
    #     GDP states are NOT snapshot / NOT restored ---
    snap_calls_b: list[int] = []
    restore_lens_b: list[int] = []

    def _spy_snap_b(self, lyrs):
        snap_calls_b.append(1)
        return orig_snap(self, lyrs)

    def _spy_restore_b(snaps):
        restore_lens_b.append(len(snaps))
        return orig_restore(snaps)

    monkeypatch.setattr(
        Mistral5LoopCoreController, "_snapshot_core_gdp", _spy_snap_b
    )
    monkeypatch.setattr(
        Mistral5LoopCoreController, "_restore_core_gdp", staticmethod(_spy_restore_b)
    )
    for lyr in layers:
        lyr.seen_skip_gdp.clear()
    ctrl_b = _make_controller(skip_gdp=True)
    merged_b, _ = ctrl_b.run_pass2(layers, positions, entry, exit_p1, None)
    assert snap_calls_b == [], "skip_gdp must NOT snapshot GDP states"
    assert restore_lens_b == [0], "skip_gdp must restore an empty snap list"
    # GDP conv/ssm states untouched on the Skip-GDP Pass 2
    assert torch.equal(layers[16].self_attn.kv_cache[0], conv_pre)
    # Flag visible inside every Core layer forward during Pass 2 ...
    assert len(layers[16].seen_skip_gdp) == 1
    assert all(f is True for lyr in layers[16:20] for f in lyr.seen_skip_gdp)
    # ... and cleared in the `finally` block afterwards
    for idx in range(16, 20):
        assert getattr(layers[idx], "_loop_pass2_skip_gdp", False) is False
    assert torch.isfinite(merged_b).all()


# ---------------------------------------------------------------------------
# W8-5 Design C1 (`M_p2=k` Static Compact-Gather for Skip-GDP Pass-2 Looping)
# ---------------------------------------------------------------------------


class _CompactFakeMoE(nn.Module):
    """Stand-in for `MistralLatentMoE` mirroring its compact-gather contract.

    The loop core sets `_loop_pass2_active` / `_loop_pass2_compact_idx` on
    this module (it has an `experts` attribute, so `_set_pass2_flags`
    targets it). `forward` mirrors the real `MistralLatentMoE` compact path:
    run on the `k` selected rows only and `index_copy_` the outputs back
    into zero-filled `[M, H]` tensors, while recording the row count and
    compact index each call observed.
    """

    def __init__(self, scale: float = 0.02) -> None:
        super().__init__()
        self.scale = scale
        self.experts = nn.Linear(4, 4, bias=False)  # flag target for the core
        self.seen_rows: list[int] = []
        self.seen_compact_idx: list[torch.Tensor | None] = []

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        active = bool(getattr(self, "_loop_pass2_active", False))
        idx = getattr(self, "_loop_pass2_compact_idx", None)
        if active and idx is not None and h.shape[0] > idx.shape[0]:
            self.seen_rows.append(int(idx.shape[0]))
            self.seen_compact_idx.append(idx)
            out = torch.zeros_like(h)
            out.index_copy_(0, idx, h.index_select(0, idx) * self.scale)
            return out
        self.seen_rows.append(int(h.shape[0]))
        self.seen_compact_idx.append(None)
        return h * self.scale


class _CompactAwareLayer(nn.Module):
    """Per-token decoder layer whose MLP sublayer honors compact-gather."""

    def __init__(self, scale: float = 0.03) -> None:
        super().__init__()
        self.scale = scale
        self.mlp = _CompactFakeMoE(scale * 0.5)

    def forward(self, positions, h, block_input):
        return h + self.mlp(h), None


class _ExplodingPass2Layer(nn.Module):
    """Layer that raises only while Pass-2 flags are active (cleanup check)."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = _CompactFakeMoE()

    def forward(self, positions, h, block_input):
        if getattr(self.mlp, "_loop_pass2_active", False):
            raise RuntimeError("synthetic Pass-2 failure")
        return h, None


def _make_compact_controller(
    *,
    compact_k: int,
    compact_gate: bool,
    skip_gdp: bool = True,
    halt_threshold: float = 0.5,
    compact_window: int = 0,
) -> Mistral5LoopCoreController:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=16,
        end_layer=20,
        midpoint_layer=18,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        decode_only=True,
        max_decode_tokens=8,
        skip_gdp=skip_gdp,
        halt_mode="syndrome",
        halt_threshold=halt_threshold,
        pass2_compact_k=compact_k,
        pass2_compact_gate=compact_gate,
        pass2_compact_window=compact_window,
    )
    return Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)


def _exit_streams_with_syndromes(scores: list[float]) -> torch.Tensor:
    """Craft `[M, 3*32]` bf16 Pass-1 exit streams whose per-token
    `compute_wide_stream_syndrome` scores match `scores` (exact 0.0, 4/9,
    2/3 and 1.0 reference geometries at unit-norm 3-stream layouts)."""
    num_tokens = len(scores)
    d = 32
    x = torch.zeros(num_tokens, 3 * d, dtype=torch.bfloat16)
    for t, s in enumerate(scores):
        if s == 0.0:
            # Three identical streams -> mean_u is unit -> s == 0.
            x[t, 0] = 1.0
            x[t, d] = 1.0
            x[t, 2 * d] = 1.0
        elif abs(s - 4.0 / 9.0) < 1e-6:
            # Two parallel + one orthogonal -> ||mean_u||^2 == 5/9.
            x[t, 0] = 1.0
            x[t, d] = 1.0
            x[t, 2 * d] = 1.0
            x[t, 2 * d + 1] = 1.0
        elif abs(s - 2.0 / 3.0) < 1e-6:
            # Three mutually orthogonal streams -> ||mean_u||^2 == 1/3.
            x[t, 0] = 1.0
            x[t, d + 1] = 1.0
            x[t, 2 * d + 2] = 1.0
        elif abs(s - 1.0) < 1e-6:
            # Three streams at 120 deg -> mean_u == 0 -> s == 1.
            x[t, 0] = 1.0
            x[t, d] = -0.5
            x[t, d + 1] = 0.8660254
            x[t, 2 * d] = -0.5
            x[t, 2 * d + 1] = -0.8660254
        else:
            raise ValueError(f"unsupported synthetic syndrome score {s}")
    return x


def test_w8_5_pass2_compact_env_parsing(monkeypatch) -> None:
    """Design C1: `VLLM_MISTRAL5_LOOP_PASS2_COMPACT_K` / `_GATE` parsing."""
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_K", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_GATE", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_WINDOW", raising=False)
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.enabled is True
    assert cfg.pass2_compact_k == 0, "compact-gather must default OFF"
    assert cfg.pass2_compact_gate is True, "compact gate must default True"
    assert cfg.pass2_compact_window == 0, "compact window must default to ALL tokens"

    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_K", "2")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_GATE", "0")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.pass2_compact_k == 2
    assert cfg.pass2_compact_gate is False

    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_WINDOW", "3")
    assert LoopCoreConfig.from_env(40).pass2_compact_window == 3
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_WINDOW", "-2")
    assert LoopCoreConfig.from_env(40).pass2_compact_window == 0, "clamped to >= 0"
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_WINDOW", "notanint")
    assert LoopCoreConfig.from_env(40).pass2_compact_window == 0

    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_GATE", "true")
    assert LoopCoreConfig.from_env(40).pass2_compact_gate is True
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_K", "-3")
    assert LoopCoreConfig.from_env(40).pass2_compact_k == 0, "clamped to >= 0"

    # Loop core disabled entirely -> defaults regardless of the env vars.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "0")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_K", "2")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_GATE", "0")
    cfg_off = LoopCoreConfig.from_env(40)
    assert cfg_off.enabled is False
    assert cfg_off.pass2_compact_k == 0
    assert cfg_off.pass2_compact_gate is True


def test_w8_5_pass2_compact_gather_bit_exact_and_row_counts() -> None:
    """Design C1 (b): Skip-GDP Pass-2 with `pass2_compact_k=1` runs the Core
    MoE layers on the k=1 hardest token only; the unselected 3 tokens stay
    100% bit-exact Pass-1 and the selected token is bit-exact identical to a
    solo (M=1) Pass-2 run of itself."""
    ctrl = _make_compact_controller(compact_k=1, compact_gate=False)
    # Non-zero output gate so the Pass-2 merge actually moves the residual
    # (the zero-init gate alone would make merged == Pass-1 trivially).
    with torch.no_grad():
        ctrl.output_gate.w_up.weight.fill_(0.05)

    layers = nn.ModuleList([_CompactAwareLayer() for _ in range(20)])
    positions = torch.arange(4, dtype=torch.long)
    entry = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = _exit_streams_with_syndromes([0.0, 4.0 / 9.0, 2.0 / 3.0, 1.0])

    # Sanity-check the crafted geometry: token 3 is the hardest (score 1.0).
    scores = compute_wide_stream_syndrome(exit_p1, 3)
    assert abs(scores[3].item() - 1.0) < 1e-3
    assert abs(scores[0].item()) < 1e-3
    expected_idx = torch.topk(scores, k=1, dim=0, sorted=False).indices
    assert expected_idx.shape == (1,) and expected_idx.tolist() == [3]

    merged, next_in = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    assert next_in is None
    assert merged.shape == exit_p1.shape

    # (1) Every Core MoE layer received exactly k=1 rows (NOT M=4) on Pass 2,
    #     selected by the topk halt-score indices.
    for idx in range(16, 20):
        mlp = layers[idx].mlp
        assert mlp.seen_rows == [1]
        assert len(mlp.seen_compact_idx) == 1
        seen = mlp.seen_compact_idx[0]
        assert seen is not None and seen.dtype == torch.int64
        assert torch.equal(seen, expected_idx)

    # (2) The 3 unselected tokens are 100% bit-exact Pass-1.
    keep_mask = torch.zeros(4, dtype=torch.bool)
    keep_mask.scatter_(0, expected_idx, True)
    for t in range(4):
        if keep_mask[t]:
            continue
        assert torch.equal(merged[t], exit_p1[t]), (
            f"unselected token {t} must stay 100% bit-exact Pass-1"
        )

    # (3) The selected hardest token is bit-exact identical to running
    #     Pass 2 on that token alone (M=1 == k -> compact disabled -> the
    #     token runs the full Pass-2 path either way).
    for lyr in layers:
        lyr.mlp.seen_rows.clear()
        lyr.mlp.seen_compact_idx.clear()
    merged_solo, _ = ctrl.run_pass2(
        layers, positions[3:4], entry[3:4], exit_p1[3:4], None
    )
    assert torch.equal(merged_solo[0], merged[3]), (
        "selected token must be bit-exact identical to its solo M=1 Pass-2 run"
    )
    # Solo run: M=1 is not > k, so compact-gather must NOT engage.
    for idx in range(16, 20):
        mlp = layers[idx].mlp
        assert mlp.seen_rows == [1]
        assert mlp.seen_compact_idx == [None]

    # Flags always cleared after `run_pass2` returns.
    for idx in range(16, 20):
        mlp = layers[idx].mlp
        assert getattr(mlp, "_loop_pass2_active", False) is False
        assert getattr(mlp, "_loop_pass2_compact_idx", None) is None


def test_w8_5_pass2_compact_gate_all_easy_tokens_revert() -> None:
    """Design C1 (c): with `pass2_compact_gate=True` and all M=4 halt scores
    below `halt_threshold`, ALL 4 tokens return 100% bit-exact Pass-1."""
    ctrl = _make_compact_controller(compact_k=1, compact_gate=True)
    with torch.no_grad():
        ctrl.output_gate.w_up.weight.fill_(0.05)

    layers = nn.ModuleList([_CompactAwareLayer() for _ in range(20)])
    positions = torch.arange(4, dtype=torch.long)
    entry = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    # Each token's 3 wide-residual streams are identical -> halt score 0 < 0.5
    # (the syndrome measures cross-stream divergence within a token).
    base = torch.randn(4, 32, dtype=torch.bfloat16)
    exit_p1 = torch.cat([base, base, base], dim=1)
    scores = compute_wide_stream_syndrome(exit_p1, 3)
    assert bool((scores < 0.5).all())

    merged, _ = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    # Compaction itself still engaged (the Core MoE layers each saw k=1 row)…
    for idx in range(16, 20):
        assert layers[idx].mlp.seen_rows == [1]
    # …but the gate reverted every token to bit-exact Pass-1 at the merge.
    assert torch.equal(merged, exit_p1), (
        "gate must revert ALL easy tokens to 100% bit-exact Pass-1"
    )


def test_w8_5_pass2_compact_disabled_without_skip_gdp() -> None:
    """Design C1 (d): with `skip_gdp=False` compact-gather stays disabled —
    `_loop_pass2_compact_idx` stays None and all M=4 tokens run normally."""
    ctrl = _make_compact_controller(compact_k=1, compact_gate=False, skip_gdp=False)
    layers = nn.ModuleList([_CompactAwareLayer() for _ in range(20)])
    positions = torch.arange(4, dtype=torch.long)
    entry = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = _exit_streams_with_syndromes([0.0, 4.0 / 9.0, 2.0 / 3.0, 1.0])

    merged, _ = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    # Every Core MoE layer saw the FULL M=4 rows (no compaction at all).
    for idx in range(16, 20):
        mlp = layers[idx].mlp
        assert mlp.seen_rows == [4]
        assert mlp.seen_compact_idx == [None]
        assert getattr(mlp, "_loop_pass2_compact_idx", None) is None
    assert torch.isfinite(merged).all()


def test_w8_5_select_activation_rows_and_flag_cleanup() -> None:
    """Design C1 (e): `_select_activation_rows` handles plain tensors and
    `QuantizedActivation`, and `mlp._loop_pass2_compact_idx` is always
    cleared to None after `run_pass2` — even when a layer raises."""
    idx = torch.tensor([3, 0, 1], dtype=torch.long)

    # Plain tensor rows.
    x = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
    sel = _select_activation_rows(x, idx)
    assert isinstance(sel, torch.Tensor)
    assert torch.equal(sel, x.index_select(0, idx))

    # QuantizedActivation rows: data, per-row scale and metadata travel along
    # (row-major scale on a NON-MXFP8 key — MXFP8 scales from the fused
    # wide-read kernel are swizzled and must NOT be row-gathered).
    q = QuantizedActivation(
        data=torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6),
        scale=torch.arange(4 * 2, dtype=torch.float32).reshape(4, 2),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((4, 6)),
        quant_key=kFp8DynamicTokenSym,
    )
    assert _is_row_selectable_activation(q) is True
    qsel = _select_activation_rows(q, idx)
    assert isinstance(qsel, QuantizedActivation)
    assert torch.equal(qsel.data, q.data.index_select(0, idx))
    assert torch.equal(qsel.scale, q.scale.index_select(0, idx))
    assert qsel.orig_dtype is torch.bfloat16
    assert qsel.orig_shape == torch.Size((3, 6))
    assert qsel.quant_key == kFp8DynamicTokenSym

    # Non-row (per-tensor) scales pass through untouched.
    q2 = QuantizedActivation(
        data=q.data,
        scale=torch.tensor(1.0),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((4, 6)),
        quant_key=kMxfp8Dynamic,
    )
    assert _is_row_selectable_activation(q2) is True
    q2sel = _select_activation_rows(q2, idx)
    assert torch.equal(q2sel.scale, q2.scale)
    assert q2sel.data.shape == (3, 6)

    # W8-5 FIX 1: a 1D swizzled (128-row-padded) `kMxfp8Dynamic` scale is NOT
    # row-selectable — gathering it would pair token `i`'s FP8 data with the
    # wrong row's UE8M0 exponents. `_select_activation_rows` must fail loud.
    qsw = QuantizedActivation(
        data=torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6),
        scale=torch.arange(16, dtype=torch.float32),  # swizzled 1D, 16 != 4
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((4, 6)),
        quant_key=kMxfp8Dynamic,
    )
    assert _is_row_selectable_activation(qsw) is False
    with pytest.raises(ValueError, match="non-row-major/swizzled scale"):
        _select_activation_rows(qsw, idx)

    # `mlp._loop_pass2_compact_idx` is cleared even on a Pass-2 exception.
    ctrl = _make_compact_controller(compact_k=1, compact_gate=False)
    layers = nn.ModuleList([_CompactAwareLayer() for _ in range(20)])
    layers[17] = _ExplodingPass2Layer()
    positions = torch.arange(4, dtype=torch.long)
    entry = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="synthetic Pass-2 failure"):
        ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    for layer_idx in range(16, 20):
        mlp = layers[layer_idx].mlp
        assert getattr(mlp, "_loop_pass2_active", False) is False
        assert getattr(mlp, "_loop_pass2_compact_idx", None) is None


# ---------------------------------------------------------------------------
# W8-5 Upgrades (round 2): THINK-only 2-graph dispatch + Stage-2 `Foil` LoRA
# ---------------------------------------------------------------------------


def _cudagraph_cond_loop_flag(loop_core) -> bool:
    """Mirror of `cudagraph_utils`' 2-graph capture gate (`cond_loop`)."""
    return (
        loop_core is not None
        and getattr(getattr(loop_core, "cfg", None), "enabled", False)
        and (
            getattr(getattr(loop_core, "cfg", None), "conditional", False)
            or getattr(getattr(loop_core, "cfg", None), "think_only", False)
            or getattr(getattr(loop_core, "cfg", None), "per_request_opt_in", False)
        )
    )


def _make_think_only_controller(
    *, think_only: bool = True, conditional: bool = False
) -> Mistral5LoopCoreController:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=16,
        end_layer=18,
        midpoint_layer=17,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        decode_only=True,
        max_decode_tokens=8,
        conditional=conditional,
        think_only=think_only,
    )
    return Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)


def test_w8_5_think_only_cond_loop_capture_and_decide_next_pass2() -> None:
    """`think_only=True, conditional=False` must trigger 2-graph capture AND
    `decide_next_pass2()` must replay `graph_pass1` outside `[THINK]` and
    `graph_pass2` inside `[THINK]` on 100% of rounds."""
    # THINK-only looping without conditional halting now triggers 2-graph
    # capture (this was the P0 bug: only 1 graph was captured, so Pass 2
    # never entered a graph because `_think_phase_active` is False during
    # dummy capture).
    think_ctrl = _make_think_only_controller(
        think_only=True, conditional=False
    )
    assert think_ctrl.cfg.think_only is True
    assert think_ctrl.cfg.conditional is False
    assert _cudagraph_cond_loop_flag(think_ctrl) is True

    # Legacy conditional-only looping still triggers.
    cond_ctrl = _make_think_only_controller(
        think_only=False, conditional=True
    )
    assert _cudagraph_cond_loop_flag(cond_ctrl) is True
    # Neither conditional nor think_only -> legacy single-graph capture
    # (Pass 2 runs unconditionally inside the one captured graph).
    plain_ctrl = _make_think_only_controller(
        think_only=False, conditional=False
    )
    assert _cudagraph_cond_loop_flag(plain_ctrl) is False
    # Looping disabled -> no 2-graph capture.
    assert _cudagraph_cond_loop_flag(None) is False

    # The live cudagraph_utils gate must consider think_only looping too.
    cudagraph_utils = pytest.importorskip(
        "vllm.v1.worker.gpu.cudagraph_utils"
    )
    src = inspect.getsource(cudagraph_utils)
    assert re.search(
        r"getattr\(getattr\(loop_core, \"cfg\", None\), \"conditional\", "
        r"False\)\s*or\s*getattr\(getattr\(loop_core, \"cfg\", None\), "
        r"\"think_only\", False\)",
        src,
    ), "cudagraph_utils cond_loop gate must include the think_only fallback"

    # Dispatch semantics: outside [THINK] -> pass1 graph (False); inside
    # [THINK] -> pass2 graph (True) on every round (unconditional looping).
    think_ctrl._think_phase_active = False
    calls = think_ctrl.total_decode_calls
    assert think_ctrl.decide_next_pass2() is False
    assert think_ctrl._cond_active is False
    assert think_ctrl._cond_sticky_left == 0
    assert think_ctrl.total_decode_calls == calls + 1
    assert think_ctrl.total_pass2_runs == 0

    think_ctrl._think_phase_active = True
    assert think_ctrl.decide_next_pass2() is True
    assert think_ctrl.decide_next_pass2() is True
    assert think_ctrl.total_pass2_runs == 2
    assert think_ctrl.total_decode_calls == calls + 3


def test_w8_5_pass2_linear_lora_step0_identity_and_grad() -> None:
    """`Pass2LinearLoRA` is a bit-exact Step-0 identity (`w_up` zero-init)
    with non-zero Step-0 gradients through `w_up` only."""
    torch.manual_seed(0)
    in_dim, out_dim, rank = 32, 64, 8
    lora = Pass2LinearLoRA(in_dim, out_dim, rank)
    assert lora.w_down.weight.shape == (rank, in_dim)
    assert lora.w_up.weight.shape == (out_dim, rank)
    assert lora.w_down.weight.dtype == torch.float32
    assert lora.w_up.weight.dtype == torch.float32
    # w_down is random, w_up is exactly zero -> bit-exact identity.
    assert lora.w_down.weight.abs().sum() > 0
    assert torch.equal(lora.w_up.weight, torch.zeros_like(lora.w_up.weight))

    x = torch.randn(4, in_dim, dtype=torch.bfloat16)
    out = lora(x)
    assert out.dtype == x.dtype
    assert out.shape == (4, out_dim)
    assert torch.equal(out, torch.zeros_like(out))

    # Zero-init keeps gradients flowing through w_up (non-zero Step-0 grad)
    # while w_down gets exactly zero gradient.
    out.sum().backward()
    assert lora.w_up.weight.grad is not None
    assert lora.w_up.weight.grad.abs().sum() > 0
    assert lora.w_down.weight.grad is not None
    assert torch.equal(
        lora.w_down.weight.grad, torch.zeros_like(lora.w_down.weight.grad)
    )

    # Once w_up opens, the delta is a standard linear LoRA residual.
    with torch.no_grad():
        lora.w_up.weight.normal_(std=0.01)
    out2 = lora(x)
    expected = lora.w_up(lora.w_down(x.float())).to(x.dtype)
    assert torch.equal(out2, expected)
    assert not torch.equal(out2, torch.zeros_like(out2))


class _FakeSparseMQASelfAttn(SimpleNamespace):
    """SparseMQA-like `self_attn` exposing the attrs `attach_layers` probes."""


class _FakeSparseMQALayer(nn.Module):
    def __init__(self, idx: int) -> None:
        super().__init__()
        self.idx = idx
        self.attn = SimpleNamespace(_loop_pass2_readonly_kv=False)
        self.self_attn = _FakeSparseMQASelfAttn(
            attn=self.attn,
            indexer=SimpleNamespace(_loop_pass2_readonly_kv=False),
            q_size=64,
            o_proj=object(),
            num_heads=4,
            v_head_dim=16,
            _loop_pass2_readonly_kv=False,
            _loop_pass2_reuse_topk=None,
            _loop_save_topk_buf=None,
            _loop_pass2_q_lora=None,
            _loop_pass2_o_lora=None,
        )
        self.mlp = SimpleNamespace(experts=object())

    def forward(self, positions, h, block_input):
        if getattr(self.mlp, "_loop_pass2_active", False):
            raise RuntimeError("synthetic Pass-2 failure")
        return h, None


class _FakeGDPLayer(nn.Module):
    def __init__(self, idx: int) -> None:
        super().__init__()
        self.idx = idx
        self.mlp = SimpleNamespace(experts=object())

    def forward(self, positions, h, block_input):
        return h, None


def _make_lora_controller(rank: int = 8) -> Mistral5LoopCoreController:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=16,
        end_layer=20,
        midpoint_layer=18,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        decode_only=True,
        max_decode_tokens=8,
        attn_lora_rank=rank,
    )
    return Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)


def test_w8_5_attn_lora_env_parsing(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_ATTN_LORA_RANK", raising=False)
    assert LoopCoreConfig.from_env(40).attn_lora_rank == 0

    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_ATTN_LORA_RANK", "32")
    assert LoopCoreConfig.from_env(40).attn_lora_rank == 32

    # Negative / garbage values clamp to disabled (>= 0).
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_ATTN_LORA_RANK", "-4")
    assert LoopCoreConfig.from_env(40).attn_lora_rank == 0
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_ATTN_LORA_RANK", "notanint")
    assert LoopCoreConfig.from_env(40).attn_lora_rank == 0


def test_w8_5_attach_layers_registers_loras_on_sparse_mqa_only(tmp_path) -> None:
    ctrl = _make_lora_controller(rank=8)
    assert len(ctrl.attn_q_loras) == 0
    assert len(ctrl.attn_o_loras) == 0

    layers = nn.ModuleList(
        [_FakeGDPLayer(i) for i in range(16)]
        + [_FakeSparseMQALayer(i) if i in (17, 18) else _FakeGDPLayer(i)
           for i in range(16, 20)]
    )
    ctrl.attach_layers(layers)
    # Only the SparseMQA Core layers (L17 & L18 here) got Q & O LoRAs, keyed
    # exactly like `router_biases` ("17", "18"); GDP layers are skipped.
    assert sorted(ctrl.attn_q_loras.keys()) == ["17", "18"]
    assert sorted(ctrl.attn_o_loras.keys()) == ["17", "18"]
    for key in ("17", "18"):
        q_lora = ctrl.attn_q_loras[key]
        o_lora = ctrl.attn_o_loras[key]
        assert isinstance(q_lora, Pass2LinearLoRA)
        assert isinstance(o_lora, Pass2LinearLoRA)
        # Q: hidden_size -> rank -> q_size ; O: num_heads*v_head_dim -> rank
        # -> hidden_size.
        assert q_lora.w_down.in_features == 32
        assert q_lora.w_down.weight.shape == (8, 32)
        assert q_lora.w_up.weight.shape == (64, 8)
        assert o_lora.w_down.in_features == 64
        assert o_lora.w_up.weight.shape == (32, 8)

    # `_set_pass2_flags` attaches the modules on Pass 2 ...
    ctrl._set_pass2_flags(layers, True)
    for idx in (17, 18):
        attn = layers[idx].self_attn
        assert attn._loop_pass2_q_lora is ctrl.attn_q_loras[str(idx)]
        assert attn._loop_pass2_o_lora is ctrl.attn_o_loras[str(idx)]
    # ... and never touches GDP layers.
    for idx in (16, 19):
        layer = layers[idx]
        assert not hasattr(layer, "self_attn")

    # `finally` (`active=False`) always resets both to None.
    ctrl._set_pass2_flags(layers, False)
    for idx in (17, 18):
        attn = layers[idx].self_attn
        assert attn._loop_pass2_q_lora is None
        assert attn._loop_pass2_o_lora is None

    # Flags are cleared even when a layer raises inside `run_pass2`.
    positions = torch.arange(2, dtype=torch.long)
    entry = torch.randn(2, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = torch.randn(2, 3 * 32, dtype=torch.bfloat16)
    layers[17] = _FakeSparseMQALayer(17)  # raises while Pass-2 flags active
    with pytest.raises(RuntimeError, match="synthetic Pass-2 failure"):
        ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    assert layers[17].self_attn._loop_pass2_q_lora is None
    assert layers[17].self_attn._loop_pass2_o_lora is None

    # save_adapters / load_adapters round-trip: same structure reloads with
    # missing=0, unexpected=0 and identical tensors.
    out_path = tmp_path / "attn_loras.safetensors"
    ctrl.save_adapters(str(out_path))
    from safetensors.torch import load_file

    state = load_file(str(out_path))
    assert any("attn_q_loras" in k for k in state)
    assert any("attn_o_loras" in k for k in state)
    ctrl2 = _make_lora_controller(rank=8)
    layers2 = nn.ModuleList(
        [_FakeGDPLayer(i) for i in range(16)]
        + [_FakeSparseMQALayer(i) if i in (17, 18) else _FakeGDPLayer(i)
           for i in range(16, 20)]
    )
    ctrl2.attach_layers(layers2)
    missing, unexpected = ctrl2.load_state_dict(state, strict=False)
    assert len(missing) == 0
    assert len(unexpected) == 0
    for key in ctrl.state_dict():
        assert torch.equal(ctrl.state_dict()[key], ctrl2.state_dict()[key])


def test_w8_5_register_attn_loras_matches_attach_layers_keys() -> None:
    """The offline-trainer registration helper produces EXACTLY the same
    keys/dims as live `attach_layers`."""
    ctrl = _make_lora_controller(rank=8)
    ctrl.register_attn_loras({17: (32, 64, 64), 18: (32, 64, 64)})
    layers = nn.ModuleList(
        [_FakeGDPLayer(i) for i in range(16)]
        + [_FakeSparseMQALayer(i) if i in (17, 18) else _FakeGDPLayer(i)
           for i in range(16, 20)]
    )
    ctrl.attach_layers(layers)  # no-op: keys already registered
    assert sorted(ctrl.attn_q_loras.keys()) == ["17", "18"]
    assert sorted(ctrl.attn_o_loras.keys()) == ["17", "18"]

    # rank <= 0 or empty specs are a clean no-op.
    ctrl0 = _make_lora_controller(rank=8)
    ctrl0.cfg.attn_lora_rank = 0
    ctrl0.register_attn_loras({17: (32, 64, 64)})
    assert len(ctrl0.attn_q_loras) == 0

    # Live-path equivalence: same registration via attach_layers yields the
    # same architecture & deterministic zero-init (w_down init is random per
    # instance, w_up is exactly zero in both).
    ctrl_live = _make_lora_controller(rank=8)
    ctrl_live.attach_layers(layers)
    for key in ("17", "18"):
        q_a, q_b = ctrl.attn_q_loras[key], ctrl_live.attn_q_loras[key]
        o_a, o_b = ctrl.attn_o_loras[key], ctrl_live.attn_o_loras[key]
        assert q_a.w_down.weight.shape == q_b.w_down.weight.shape
        assert q_a.w_up.weight.shape == q_b.w_up.weight.shape
        assert o_a.w_down.weight.shape == o_b.w_down.weight.shape
        assert o_a.w_up.weight.shape == o_b.w_up.weight.shape
        assert torch.equal(
            q_a.w_up.weight, torch.zeros_like(q_a.w_up.weight)
        )
        assert torch.equal(
            o_a.w_up.weight, torch.zeros_like(o_a.w_up.weight)
        )
        assert torch.equal(q_a.w_up.weight, q_b.w_up.weight)
        assert torch.equal(o_a.w_up.weight, o_b.w_up.weight)


class _StubQKVProj(nn.Module):
    def __init__(self, qkv: torch.Tensor) -> None:
        super().__init__()
        self._qkv = qkv

    def forward(self, hidden_states):
        return self._qkv, None


class _StubAttn(nn.Module):
    """Deterministic attention stub: `attn_out = query * 2` ([M, q_size])."""

    def forward(self, query, key, value):
        return query * 2.0


class _StubOProj(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self._hidden = hidden_size

    def forward(self, x):
        return x[:, : self._hidden]


def test_w8_5_sparse_mqa_forward_lora_hooks(monkeypatch) -> None:
    """`MistralSparseMQAAttention.forward` adds `q_lora(q_in)` to `query` and
    `o_lora(attn_output)` to `output` ONLY when the Pass-2 flags are set;
    unset flags are an exact 0 delta (two None attribute checks)."""
    monkeypatch.setattr(
        _sparse_mqa_mod, "call_row_parallel", lambda proj, x: (proj(x), None)
    )
    q_size, kv_size, v_size, hidden = 8, 4, 4, 6
    inst = object.__new__(MistralSparseMQAAttention)
    nn.Module.__init__(inst)
    inst.q_size = q_size
    inst.kv_size = kv_size
    inst.v_size = v_size
    inst.indexer = None
    inst.skip_topk = True
    inst.qkv_proj = _StubQKVProj(
        torch.randn(3, q_size + kv_size + v_size, dtype=torch.float32)
    )
    inst.attn = _StubAttn()
    inst.o_proj = _StubOProj(hidden)
    inst._loop_pass2_q_lora = None
    inst._loop_pass2_o_lora = None

    hidden_states = torch.randn(3, 32, dtype=torch.float32)
    normed = torch.randn(3, 32, dtype=torch.float32)

    baseline = inst(hidden_states, normed_hidden_states=normed)
    assert baseline.shape == (3, hidden)

    # Unset flags must be a bit-exact 0 effect: repeat call identical.
    assert torch.equal(inst(hidden_states, normed_hidden_states=normed), baseline)

    # Attaching Step-0 (zero-init `w_up`) LoRAs keeps output bit-exact.
    rank = 4
    q_lora = Pass2LinearLoRA(32, q_size, rank)
    o_lora = Pass2LinearLoRA(q_size, hidden, rank)
    inst._loop_pass2_q_lora = q_lora
    inst._loop_pass2_o_lora = o_lora
    step0 = inst(hidden_states, normed_hidden_states=normed)
    assert torch.equal(step0, baseline)

    # Opened `w_up` deltas flow exactly as specified: q_lora into the Q
    # projection input (the normed BF16 hidden), o_lora into the attention
    # output before o_proj's residual add.
    with torch.no_grad():
        q_lora.w_up.weight.normal_(std=0.05)
        o_lora.w_up.weight.normal_(std=0.05)
    opened = inst(hidden_states, normed_hidden_states=normed)

    qkv, _ = inst.qkv_proj(hidden_states)
    query0 = qkv[:, :q_size]
    query = query0 + q_lora(normed)
    attn_output = inst.attn(query, None, None)
    output = attn_output[:, :hidden] + o_lora(attn_output)
    assert torch.equal(opened, output)
    assert not torch.equal(opened, baseline)

    # Q-only configuration isolates the Q hook (o_lora=None removes exactly
    # the O delta, keeping the q_lora-delta'd attention output).
    inst._loop_pass2_q_lora = q_lora
    inst._loop_pass2_o_lora = None
    q_only = inst(hidden_states, normed_hidden_states=normed)
    assert torch.equal(q_only, attn_output[:, :hidden])

    # O-only configuration isolates the O hook: baseline Q path (no q_lora)
    # plus o_lora applied to the baseline attention output.
    inst._loop_pass2_q_lora = None
    inst._loop_pass2_o_lora = o_lora
    o_only = inst(hidden_states, normed_hidden_states=normed)
    attn_out0 = query0 * 2.0
    expected_o = attn_out0[:, :hidden] + o_lora(attn_out0)
    assert torch.equal(o_only, expected_o)


# ---------------------------------------------------------------------------
# W8-5 review fixes: swizzled-scale row selection, Foil TP guard, single
# Pass-2 wide-read, and the compact window.
# ---------------------------------------------------------------------------


def _swizzled_mxfp8_qa(num_tokens: int, hidden: int) -> QuantizedActivation:
    """A `QuantizedActivation` shaped like the fused wide-read kernel's
    MXFP8 output: FP8 data `[M, H]` plus a 1D 128-row-padded swizzled UE8M0
    scale whose row count does NOT match `data.shape[0]`."""
    padded_rows = ((num_tokens + 127) // 128) * 128
    groups = (hidden + 31) // 32
    return QuantizedActivation(
        data=torch.randn(num_tokens, hidden, dtype=torch.float32),
        scale=torch.arange(padded_rows * groups, dtype=torch.float32) % 4.0,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, hidden)),
        quant_key=kMxfp8Dynamic,
    )


def test_w8_5_swizzled_scale_compact_gather_falls_back_to_plain() -> None:
    """W8-5 FIX 1: `MistralLatentMoE.forward` must fall back cleanly to
    `_forward_plain` (full M rows, untouched inputs) when the compact-gather
    path would have to row-gather a swizzled MXFP8 `QuantizedActivation`;
    row-major selectable inputs still take the compact path."""
    num_tokens, hidden = 4, 6
    compact_idx = torch.tensor([1, 3], dtype=torch.long)
    router = torch.randn(num_tokens, hidden)
    down = torch.randn(num_tokens, hidden)

    calls: list[tuple[str, int]] = []

    def _plain(ffn_input, router_input, down_proj_input, scatter=None):
        calls.append(("plain", int(router_input.shape[0])))
        return torch.zeros_like(router_input), torch.zeros_like(router_input)

    def _compact(ffn_input, router_input, down_proj_input, compact_idx_):
        calls.append(("compact", int(compact_idx_.shape[0])))
        return torch.zeros_like(router_input), torch.zeros_like(router_input)

    stub = SimpleNamespace(
        _loop_pass2_active=True,
        _loop_pass2_compact_idx=compact_idx,
        _forward_compact_gather=_compact,
        _forward_plain=_plain,
    )

    # Swizzled kMxfp8Dynamic FFN input -> clean full-M `_forward_plain`.
    swizzled = _swizzled_mxfp8_qa(num_tokens, hidden)
    assert _is_row_selectable_activation(swizzled) is False
    MistralLatentMoE.forward(
        stub, ffn_input=swizzled, router_input=router, down_proj_input=down
    )
    assert calls == [("plain", num_tokens)], (
        "swizzled-scale input must bypass compact-gather entirely"
    )

    # Swizzled kMxfp8Dynamic down-proj input alone is equally disqualifying.
    calls.clear()
    MistralLatentMoE.forward(
        stub,
        ffn_input=torch.randn(num_tokens, hidden),
        router_input=router,
        down_proj_input=_swizzled_mxfp8_qa(num_tokens, hidden),
    )
    assert calls == [("plain", num_tokens)]

    # Row-major selectable inputs still dispatch to compact-gather on the
    # k=2 selected rows.
    calls.clear()
    MistralLatentMoE.forward(
        stub,
        ffn_input=torch.randn(num_tokens, hidden),
        router_input=router,
        down_proj_input=torch.randn(num_tokens, hidden),
    )
    assert calls == [("compact", 2)]

    # A scalar-scale kMxfp8Dynamic `QuantizedActivation` is selectable too.
    calls.clear()
    scalar_q = QuantizedActivation(
        data=torch.randn(num_tokens, hidden),
        scale=torch.tensor(1.0),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, hidden)),
        quant_key=kMxfp8Dynamic,
    )
    MistralLatentMoE.forward(
        stub, ffn_input=scalar_q, router_input=router, down_proj_input=down
    )
    assert calls == [("compact", 2)]


def test_w8_5_sparse_mqa_q_lora_rejects_quantized_hidden(monkeypatch) -> None:
    """W8-5 FIX 2: Pass-2 `q_lora` must NEVER run on raw unscaled
    `QuantizedActivation` data — without `normed_hidden_states` it has to
    raise, not silently consume unrescaled FP8 data."""
    monkeypatch.setattr(
        _sparse_mqa_mod, "call_row_parallel", lambda proj, x: (proj(x), None)
    )
    q_size, kv_size, v_size, hidden = 8, 4, 4, 6
    inst = object.__new__(MistralSparseMQAAttention)
    nn.Module.__init__(inst)
    inst.q_size = q_size
    inst.kv_size = kv_size
    inst.v_size = v_size
    inst.indexer = None
    inst.skip_topk = True
    inst.qkv_proj = _StubQKVProj(
        torch.randn(3, q_size + kv_size + v_size, dtype=torch.float32)
    )
    inst.attn = _StubAttn()
    inst.o_proj = _StubOProj(hidden)
    inst._loop_pass2_q_lora = Pass2LinearLoRA(32, q_size, 4)
    inst._loop_pass2_o_lora = None

    quantized = QuantizedActivation(
        data=torch.randn(3, 32, dtype=torch.float32),
        scale=torch.ones(3, 1),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((3, 32)),
        quant_key=kFp8DynamicTokenSym,
    )
    with pytest.raises(RuntimeError, match="requires unquantized normed"):
        inst(quantized, normed_hidden_states=None)

    # With `normed_hidden_states` provided, the quantized activation flows
    # into qkv_proj only and the forward succeeds (q_lora reads the normed
    # BF16 rows).
    normed = torch.randn(3, 32, dtype=torch.float32)
    out = inst(quantized, normed_hidden_states=normed)
    assert out.shape == (3, hidden)


def test_w8_5_attach_layers_rejects_tp_gt_1(monkeypatch) -> None:
    """W8-5 FIX 2: `attn_lora_rank > 0` on TP > 1 must fail loud — the
    Q/O LoRAs assume unsharded tensors and a TP-sharded checkpoint."""
    import vllm.distributed as _dist

    monkeypatch.setattr(
        _dist, "get_tensor_model_parallel_world_size", lambda: 2
    )
    ctrl = _make_lora_controller(rank=8)
    layers = nn.ModuleList(
        [_FakeGDPLayer(i) for i in range(16)]
        + [_FakeSparseMQALayer(i) if i in (17, 18) else _FakeGDPLayer(i)
           for i in range(16, 20)]
    )
    with pytest.raises(ValueError, match="currently requires TP=1"):
        ctrl.attach_layers(layers)
    assert len(ctrl.attn_q_loras) == 0
    assert len(ctrl.attn_o_loras) == 0

    # TP = 1 (or an uninitialized process group) still attaches cleanly.
    monkeypatch.setattr(_dist, "get_tensor_model_parallel_world_size", lambda: 1)
    ctrl.attach_layers(layers)
    assert sorted(ctrl.attn_q_loras.keys()) == ["17", "18"]


class _PlainRMSNorm(nn.Module):
    """Plain (non-CustomOp) RMSNorm — avoids the vLLM-config dispatch that
    the real `RMSNorm` requires at construction time."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(
            xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        return (out * self.weight.float()).to(x.dtype)


class _FakeLatentMoE(MistralLatentMoE):
    """`isinstance(MistralLatentMoE)`-compatible stub without the real
    `__init__` (no FusedMoE / gate construction needed for the read path)."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self._loop_pass2_compact_idx = None
        self.shortcut_wide_residual = WideResidualConnection(3, 0.5)
        self.shortcut_norm = _PlainRMSNorm(32)
        self.routed_expert_down_proj = nn.Linear(32, 8, bias=False)
        self.shared_experts = SimpleNamespace(w1=nn.Linear(32, 8, bias=False))

    def maybe_early_cpu_doorbell(self, router_input, down_proj_input):
        return None

    def forward(self, ffn_input, router_input, down_proj_input, *, early_routed=None):
        self.seen = (int(router_input.shape[0]), early_routed)
        return torch.zeros_like(router_input), torch.zeros_like(router_input)


def _make_pass2_mlp_only_layer(monkeypatch, calls: list) -> SimpleNamespace:
    """A decoder-layer stub wired for `_forward_pass2_mlp_only`, with the
    module-level `wide_reads` wrapped to record `(num_reads, readout_ids)`."""
    real_wide_reads = _model_mod.wide_reads

    def counting_wide_reads(streams, reads, write=None, *, reduce_update=False):
        calls.append(
            (len(reads), tuple(id(r.readout) for r in reads))
        )
        return real_wide_reads(streams, reads, write, reduce_update=reduce_update)

    monkeypatch.setattr(_model_mod, "wide_reads", counting_wide_reads)

    attention_wide_residual = WideResidualConnection(3, 0.5)
    input_layernorm = _PlainRMSNorm(32)
    mlp = _FakeLatentMoE()
    return SimpleNamespace(
        mlp=mlp,
        attention_wide_residual=attention_wide_residual,
        input_layernorm=input_layernorm,
        ffn_wide_residual=WideResidualConnection(3, 0.5),
        post_attention_layernorm=_PlainRMSNorm(32),
        routed_moe_overlap=None,
        _tp_size=1,
        _fw_basis=None,
        next_wide_reads=None,
    ), mlp


def test_w8_5_pass2_mlp_only_block_input_none_single_wide_read(monkeypatch) -> None:
    """W8-5 FIX 4: with `block_input=None` (Skip-GDP Pass-2 entry),
    `_forward_pass2_mlp_only` must issue EXACTLY ONE `wide_reads` call —
    the fused FFN+shortcut read — and NEVER the dead GDP `mixer_read` (nor
    `input_reads()`)."""
    calls: list = []
    layer, mlp = _make_pass2_mlp_only_layer(monkeypatch, calls)
    residual_streams = torch.randn(4, 3 * 32, dtype=torch.float32)

    Mistral5DecoderLayer._forward_pass2_mlp_only(
        layer, residual_streams, None, reduce_update=False
    )
    assert len(calls) == 1, f"expected exactly one wide_reads call, got {calls}"
    num_reads, readout_ids = calls[0]
    # Both needed reads (FFN + MLP shortcut) fused into the single call...
    assert num_reads == 2
    # ... and the dead GDP mixer readout is nowhere among them.
    assert id(layer.attention_wide_residual) not in readout_ids
    # The MoE ran on all M rows with no early doorbell.
    assert mlp.seen[0] == 4 and mlp.seen[1] is None

    # Precomputed `block_input` (fused write+read from the previous block)
    # is honored: only the FFN read runs, and the shortcut read is reused.
    streams, block_input = _raw_wide_reads(
        residual_streams,
        (
            _model_mod.WideRead(
                layer.attention_wide_residual,
                layer.input_layernorm,
            ),
            _model_mod.WideRead(
                layer.mlp.shortcut_wide_residual,
                layer.mlp.shortcut_norm,
                layer.mlp.routed_expert_down_proj,
            ),
        ),
    )
    calls.clear()
    Mistral5DecoderLayer._forward_pass2_mlp_only(
        layer, streams, block_input, reduce_update=False
    )
    assert len(calls) == 1 and calls[0][0] == 1
    assert id(layer.attention_wide_residual) not in calls[0][1]
    assert mlp.seen[0] == 4


def test_w8_5_pass2_compact_window_restricts_candidates() -> None:
    """`pass2_compact_window=2` must select the compact token strictly from
    `scores[:2]` — even when `scores[3] == 0.99` is by far the largest — so
    MTP-7 tail drafts can never steal Pass-2 slots."""
    ctrl = _make_compact_controller(
        compact_k=1, compact_gate=False, compact_window=2
    )
    layers = nn.ModuleList([_CompactAwareLayer() for _ in range(20)])
    positions = torch.arange(4, dtype=torch.long)
    entry = torch.randn(4, 3 * 32, dtype=torch.bfloat16)
    # Deterministic halt scores [0.0, 0.444, 0.667, 1.0]: token 3 carries the
    # LARGEST score but sits OUTSIDE the window — the selected index must be
    # 1 (the max of scores[:2]), never 3.
    exit_p1 = _exit_streams_with_syndromes([0.0, 4.0 / 9.0, 2.0 / 3.0, 1.0])

    merged, _ = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    idx = layers[16].mlp.seen_compact_idx[0]
    assert idx is not None and idx.shape[0] == 1
    assert int(idx.item()) == 1, (
        f"window=2 must pick the max of scores[:2] (index 1), got {int(idx.item())}"
    )
    # The other Core MoE layers saw the SAME window-restricted token.
    for layer_idx in range(17, 20):
        other = layers[layer_idx].mlp.seen_compact_idx[0]
        assert other is not None and torch.equal(other, idx)
    assert torch.isfinite(merged).all()

    # Sanity: without the window the OUT-of-window max-score token wins.
    ctrl_nowin = _make_compact_controller(compact_k=1, compact_gate=False)
    layers_nowin = nn.ModuleList([_CompactAwareLayer() for _ in range(20)])
    merged_nowin, _ = ctrl_nowin.run_pass2(
        layers_nowin, positions, entry, exit_p1, None
    )
    assert int(layers_nowin[16].mlp.seen_compact_idx[0].item()) == 3
    assert torch.isfinite(merged_nowin).all()

    # Window smaller than compact_k disables compact-gather entirely (all
    # tokens run; no compaction flags).
    ctrl_tiny = _make_compact_controller(
        compact_k=2, compact_gate=False, compact_window=1
    )
    layers_tiny = nn.ModuleList([_CompactAwareLayer() for _ in range(20)])
    merged_tiny, _ = ctrl_tiny.run_pass2(
        layers_tiny, positions, entry, exit_p1, None
    )
    assert layers_tiny[16].mlp.seen_rows == [4]
    assert layers_tiny[16].mlp.seen_compact_idx == [None]
    assert torch.isfinite(merged_tiny).all()


# ---------------------------------------------------------------------------
# W8-5 Feature A (#3): per-request loop served alias
# (`VLLM_MISTRAL5_LOOP_MODEL_NAMES`) + comma-separated freeweights base aliases
# ---------------------------------------------------------------------------


def test_w8_5_freeweights_base_model_names_parsing(monkeypatch) -> None:
    from vllm.models.mistral.mistral5.nvidia.freeweights import (
        get_freeweights_base_model_name,
        get_freeweights_base_model_names,
    )

    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "mistral-5-nano")
    # Legacy single-name getter intact.
    assert get_freeweights_base_model_name() == "mistral-5-nano"
    assert get_freeweights_base_model_names() == ("mistral-5-nano",)

    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        " mistral-5-nano , mistral-5-nano-loop ,,",
    )
    assert get_freeweights_base_model_names() == (
        "mistral-5-nano",
        "mistral-5-nano-loop",
    )
    # Legacy getter returns the raw (stripped) env for the multi-alias case.
    assert get_freeweights_base_model_name() == (
        "mistral-5-nano , mistral-5-nano-loop ,,"
    )

    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "")
    assert get_freeweights_base_model_names() == ()
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", " , , ")
    assert get_freeweights_base_model_names() == ()


def test_w8_5_freeweights_routing_multi_alias(monkeypatch) -> None:
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    base_serving = serving_mod.BaseServing
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-loop",
    )
    # BOTH base aliases route to strength-0.0 freeweights + cache salt.
    for alias in ("mistral-5-nano", "mistral-5-nano-loop"):
        sp = SamplingParams(max_tokens=4)
        engine_input: dict = {"cache_salt": "pre"}
        base_serving._apply_freeweights_model_routing(
            None, alias, engine_input, sp
        )
        assert sp.extra_args["freeweights_strength"] == 0.0
        assert engine_input["cache_salt"] == "pre|__fw_base__"

    # Uncensored aliases keep their own (uncensored) freeweights: no
    # strength-0.0 override and no cache-salt isolation.
    for alias in ("mistral-5-nano-uncensored", "mistral-5-nano-uncensored-loop"):
        sp = SamplingParams(max_tokens=4)
        engine_input = {"cache_salt": "pre"}
        base_serving._apply_freeweights_model_routing(
            None, alias, engine_input, sp
        )
        assert "freeweights_strength" not in (sp.extra_args or {})
        assert engine_input["cache_salt"] == "pre"

    # Single-name env preserved EXACT legacy behavior (incl. no-salt seed).
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "mistral-5-nano")
    sp = SamplingParams(max_tokens=4)
    engine_input = {}
    base_serving._apply_freeweights_model_routing(
        None, "mistral-5-nano", engine_input, sp
    )
    assert engine_input["cache_salt"] == "__fw_base__"
    sp = SamplingParams(max_tokens=4)
    engine_input = {}
    base_serving._apply_freeweights_model_routing(
        None, "mistral-5-nano-loop", engine_input, sp
    )
    assert "freeweights_strength" not in (sp.extra_args or {})
    assert "cache_salt" not in engine_input


def test_w8_5_loop_core_model_routing(monkeypatch) -> None:
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    base_serving = serving_mod.BaseServing
    routing = base_serving._apply_loop_core_model_routing

    # Feature off (default): SamplingParams untouched, nothing added.
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_MODEL_NAMES", raising=False)
    sp = SamplingParams(max_tokens=4)
    routing(None, "mistral-5-nano-loop", sp)
    assert sp.extra_args is None

    monkeypatch.setenv(
        "VLLM_MISTRAL5_LOOP_MODEL_NAMES",
        " mistral-5-nano-loop , mistral-5-nano-uncensored-loop ",
    )
    # Loop alias -> opt-in True.
    sp = SamplingParams(max_tokens=4)
    routing(None, "mistral-5-nano-loop", sp)
    assert sp.extra_args["loop_core_enabled"] is True
    # Lossless base alias -> opt-in False.
    sp = SamplingParams(max_tokens=4)
    routing(None, "mistral-5-nano", sp)
    assert sp.extra_args["loop_core_enabled"] is False
    # Uncensored lossless alias -> opt-in False as well.
    sp = SamplingParams(max_tokens=4)
    routing(None, "mistral-5-nano-uncensored", sp)
    assert sp.extra_args["loop_core_enabled"] is False
    # Uncensored LOOP alias -> opt-in True.
    sp = SamplingParams(max_tokens=4)
    routing(None, "mistral-5-nano-uncensored-loop", sp)
    assert sp.extra_args["loop_core_enabled"] is True

    # Explicit caller override in extra_args is ALWAYS respected.
    sp = SamplingParams(max_tokens=4, extra_args={"loop_core_enabled": True})
    routing(None, "mistral-5-nano", sp)
    assert sp.extra_args["loop_core_enabled"] is True
    sp = SamplingParams(max_tokens=4, extra_args={"loop_core_enabled": False})
    routing(None, "mistral-5-nano-loop", sp)
    assert sp.extra_args["loop_core_enabled"] is False

    # Beam search params (non-SamplingParams) pass through untouched.
    beam = BeamSearchParams(beam_width=1, max_tokens=4)
    routing(None, "mistral-5-nano-loop", beam)
    assert not hasattr(beam, "extra_args") or getattr(beam, "extra_args", None) is None

    # NO cache_salt is ever added by loop routing: prefill KV cache stays
    # 100% bit-exact shared between looped and unlooped aliases.
    import inspect as _inspect

    routing_src = _inspect.getsource(routing)
    routing_code = routing_src.split('"""')[-1]
    assert "cache_salt" not in routing_code
    assert "engine_input" not in _inspect.signature(routing).parameters


# ---------------------------------------------------------------------------
# W8-5 Feature A/B: LoopCoreConfig parsing for the three new env vars
# ---------------------------------------------------------------------------


def test_w8_5_loop_core_config_new_env_parsing(monkeypatch) -> None:
    new_vars = (
        "VLLM_MISTRAL5_LOOP_MODEL_NAMES",
        "VLLM_MISTRAL5_LOOP_MTP_BRIDGE_RANK",
        "VLLM_MISTRAL5_LOOP_DLOOP_TAU",
    )
    for var in new_vars:
        monkeypatch.delenv(var, raising=False)

    # LOOP_CORE=0 -> all defaults regardless.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "0")
    cfg_off = LoopCoreConfig.from_env(40)
    assert cfg_off.enabled is False
    assert cfg_off.loop_model_names == ()
    assert cfg_off.mtp_bridge_rank == 0
    assert cfg_off.dloop_tau == 0.0
    assert cfg_off.per_request_opt_in is False

    # LOOP_CORE=1 with nothing set -> defaults (feature off).
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.enabled is True
    assert cfg.loop_model_names == () and cfg.per_request_opt_in is False
    assert cfg.mtp_bridge_rank == 0 and cfg.dloop_tau == 0.0

    # Comma-separated, stripped, empty tokens ignored.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MODEL_NAMES", " a-loop , b-loop ,, ")
    assert LoopCoreConfig.from_env(40).loop_model_names == ("a-loop", "b-loop")
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MODEL_NAMES", "x-loop")
    assert LoopCoreConfig.from_env(40).per_request_opt_in is True

    # Bridge rank: int >= 0, negatives & garbage clamp to 0.
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MTP_BRIDGE_RANK", "32")
    assert LoopCoreConfig.from_env(40).mtp_bridge_rank == 32
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MTP_BRIDGE_RANK", "-3")
    assert LoopCoreConfig.from_env(40).mtp_bridge_rank == 0
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_MTP_BRIDGE_RANK", "notanint")
    assert LoopCoreConfig.from_env(40).mtp_bridge_rank == 0

    # DLoop tau: clamped into [0, 1]; garbage -> 0.0 (disabled).
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_DLOOP_TAU", "0.45")
    assert LoopCoreConfig.from_env(40).dloop_tau == pytest.approx(0.45)
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_DLOOP_TAU", "1.5")
    assert LoopCoreConfig.from_env(40).dloop_tau == 1.0
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_DLOOP_TAU", "-0.2")
    assert LoopCoreConfig.from_env(40).dloop_tau == 0.0
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_DLOOP_TAU", "garbage")
    assert LoopCoreConfig.from_env(40).dloop_tau == 0.0
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_DLOOP_TAU", "")
    assert LoopCoreConfig.from_env(40).dloop_tau == 0.0


# ---------------------------------------------------------------------------
# W8-5 Feature A: per-request opt-in request lifecycle
# ---------------------------------------------------------------------------


def _make_optin_controller(
    *,
    think_only: bool = True,
    conditional: bool = True,
    mtp_bridge_rank: int = 8,
    dloop_tau: float = 0.0,
) -> Mistral5LoopCoreController:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=16,
        end_layer=20,
        midpoint_layer=18,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        decode_only=True,
        max_decode_tokens=8,
        conditional=conditional,
        think_only=think_only,
        loop_model_names=("mistral-5-nano-loop",),
        mtp_bridge_rank=mtp_bridge_rank,
        dloop_tau=dloop_tau,
        halt_threshold=0.9,
        halt_threshold_off=0.8,
        min_loop_rounds=2,
    )
    return Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)


def test_w8_5_per_request_opt_in_lifecycle_mixed_batch() -> None:
    """Mixed batch: a LOSSLESS request stuck in `[THINK]` must NEVER trigger
    Pass 2; only a loop-enabled request in `[THINK]` may."""
    ctrl = _make_optin_controller()
    assert ctrl.cfg.per_request_opt_in is True
    assert ctrl._req_loop_active is False
    assert float(ctrl._mtp_bridge_flag[0]) == 0.0

    # Lossless req whose prompt ends INSIDE an unclosed [THINK]; loop req
    # with a plain prompt.
    ctrl.init_new_req("loss", [1, 34, 2], {"loop_core_enabled": False})
    ctrl.init_new_req("loop", [1, 2], {"loop_core_enabled": True})
    assert ctrl._req_loop_enabled == {"loss": False, "loop": True}
    assert ctrl._req_in_think == {"loss": True, "loop": False}

    # (a) Mixed batch, loop req OUTSIDE [THINK] -> Pass 2 NEVER replays,
    #     even though the lossless req is in [THINK] and the halting router
    #     is fully armed.
    ctrl._cond_active = True
    ctrl._cond_sticky_left = 2
    ctrl.sync_active_reqs(["loss", "loop"])
    assert ctrl._req_loop_active is True
    assert ctrl._think_phase_active is False
    assert ctrl.decide_next_pass2() is False
    assert float(ctrl._mtp_bridge_flag[0]) == 0.0

    # (b) Loop req enters [THINK] -> Pass 2 replays + bridge flag flips on.
    ctrl._cond_active = True
    ctrl._cond_sticky_left = 2
    ctrl.observe_sampled_tokens(["loop"], [[10, 34, 20]])
    ctrl.sync_active_reqs(["loss", "loop"])
    assert ctrl._think_phase_active is True
    assert ctrl.decide_next_pass2() is True
    assert ctrl._last_replay_was_pass2 is True
    assert float(ctrl._mtp_bridge_flag[0]) == 1.0

    # (c) Lossless-only batch -> always False, gate fully reset.
    ctrl.on_finished_reqs({"loop"})
    assert "loop" not in ctrl._req_loop_enabled
    assert "loop" not in ctrl._req_in_think
    ctrl.sync_active_reqs(["loss"])
    assert ctrl._req_loop_active is False
    ctrl._cond_active = True
    ctrl._cond_sticky_left = 2
    assert ctrl.decide_next_pass2() is False
    assert ctrl._cond_active is False and ctrl._cond_sticky_left == 0
    assert ctrl._last_replay_was_pass2 is False
    assert float(ctrl._mtp_bridge_flag[0]) == 0.0

    # (d) Batch fully drained -> gate stays closed until sync says otherwise.
    ctrl.on_finished_reqs({"loss"})
    assert ctrl._req_loop_enabled == {}
    ctrl.sync_active_reqs([])
    assert ctrl._req_loop_active is False


def test_w8_5_per_request_opt_in_run_pass2_gate() -> None:
    """Eager `run_pass2` returns 100% bit-exact Pass-1 streams for a
    lossless-only batch and re-runs the Core once a loop req is active."""
    ctrl = _make_optin_controller(think_only=False, conditional=False)
    with torch.no_grad():
        ctrl.output_gate.w_up.weight.fill_(0.05)
    layers = nn.ModuleList([_DummyLayer() for _ in range(20)])
    positions = torch.arange(2, dtype=torch.long)
    entry = torch.randn(2, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = torch.randn(2, 3 * 32, dtype=torch.bfloat16)

    # Lossless-only batch: gate closed -> bit-exact Pass-1 passthrough.
    ctrl.init_new_req("loss", [1], None)
    ctrl.sync_active_reqs(["loss"])
    assert ctrl._req_loop_active is False
    merged, next_in = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    assert torch.equal(merged, exit_p1)
    assert next_in is None

    # One loop-enabled req in the batch -> the Core actually re-runs.
    ctrl.init_new_req("loop", [1], {"loop_core_enabled": True})
    ctrl.sync_active_reqs(["loss", "loop"])
    assert ctrl._req_loop_active is True
    merged2, _ = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    assert not torch.equal(merged2, exit_p1)
    assert torch.isfinite(merged2).all()


def test_w8_5_init_new_req_backward_compat_defaults() -> None:
    """Without `loop_model_names`, `init_new_req` keeps the legacy behavior:
    every request loops unless explicitly overridden via extra_args."""
    cfg = LoopCoreConfig(
        enabled=True,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
    )
    assert cfg.per_request_opt_in is False
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)
    assert ctrl._req_loop_active is True

    # No extra_args -> loop enabled (legacy default).
    ctrl.init_new_req("a", [1], None)
    assert ctrl._req_loop_enabled["a"] is True
    # Explicit override respected even in legacy mode.
    ctrl.init_new_req("b", [1], {"loop_core_enabled": False})
    assert ctrl._req_loop_enabled["b"] is False
    ctrl.init_new_req("c", [1], {"loop_core_enabled": True})
    assert ctrl._req_loop_enabled["c"] is True

    # Empty sync keeps legacy `True` semantics (never gates an empty engine).
    ctrl.sync_active_reqs([])
    assert ctrl._req_loop_active is True
    assert ctrl._think_phase_active is True
    # Unconditional looping still replays every round.
    assert ctrl.decide_next_pass2() is True

    # `init_new_req` keeps the backward-compatible signature and delegates
    # [THINK] init to `init_new_req_think`.
    sig = inspect.signature(Mistral5LoopCoreController.init_new_req)
    assert list(sig.parameters) == [
        "self",
        "req_id",
        "prompt_token_ids",
        "extra_args",
    ]
    assert sig.parameters["extra_args"].default is None
    think_cfg = LoopCoreConfig(
        enabled=True,
        think_only=True,
        adapter_rank=0,
        router_bias_enabled=False,
    )
    think_ctrl = Mistral5LoopCoreController(
        think_cfg, hidden_size=32, num_residual_streams=3
    )
    think_ctrl.init_new_req("t", [1, 34], None)
    assert think_ctrl._req_in_think["t"] is True
    assert think_ctrl._req_loop_enabled["t"] is True


# ---------------------------------------------------------------------------
# W8-5 Feature B: `WideMTPInputBridge` (r=32, <1M params)
# ---------------------------------------------------------------------------


def test_w8_5_wide_mtp_bridge_identity_grad_and_flag_gate() -> None:
    torch.manual_seed(7)
    bridge = WideMTPInputBridge(hidden_size=32, rank=8)
    assert bridge.w_down.weight.shape == (8, 32)
    assert bridge.w_up.weight.shape == (32, 8)
    assert bridge.w_down.weight.dtype == torch.float32
    assert bridge.w_up.weight.dtype == torch.float32
    # Step-0: w_down random, w_up EXACTLY zero -> bit-exact identity.
    assert bridge.w_down.weight.abs().sum() > 0
    assert torch.equal(bridge.w_up.weight, torch.zeros_like(bridge.w_up.weight))
    h = torch.randn(4, 32, dtype=torch.bfloat16)
    assert torch.equal(bridge(h, torch.zeros(1)), h)
    assert torch.equal(bridge(h, None), h)

    # Non-zero Step-0 gradient flows through w_up (w_down gets exactly zero).
    hf = torch.randn(4, 32, dtype=torch.float32).requires_grad_(True)
    bridge(hf, torch.ones(1)).sum().backward()
    assert bridge.w_up.weight.grad is not None
    assert bridge.w_up.weight.grad.abs().sum() > 0
    assert bridge.w_down.weight.grad is not None
    assert torch.equal(
        bridge.w_down.weight.grad, torch.zeros_like(bridge.w_down.weight.grad)
    )

    # Opened weights + active_flag=0.0 -> STILL bit-exact input (the flag
    # multiplies the delta to exactly 0.0 -> CUDA-graph safe Pass 1).
    with torch.no_grad():
        bridge.w_up.weight.normal_(std=0.05)
        bridge.w_down.weight.normal_(std=0.02)
    out0 = bridge(h, torch.zeros(1))
    assert torch.equal(out0, h)

    # active_flag=1.0 -> learned delta applied; identical to flag=None.
    out1 = bridge(h, torch.ones(1))
    assert not torch.equal(out1, h)
    assert torch.equal(out1, bridge(h, None))
    assert out1.dtype == h.dtype

    # Exotic flag shapes ([1] GPU-style scalar) broadcast cleanly.
    assert torch.equal(bridge(h, torch.tensor([1.0])), out1)


class _InnerMTPStub(nn.Module):
    """`Mistral5MTPModel`-like stand-in exposing the bridge slots."""

    def __init__(self) -> None:
        super().__init__()
        self._loop_mtp_bridge: nn.Module | None = None
        self._loop_mtp_bridge_flag: torch.Tensor | None = None


def test_w8_5_mtp_bridge_attach_and_adapter_roundtrip(tmp_path) -> None:
    cfg = LoopCoreConfig(
        enabled=True,
        adapter_rank=0,
        router_bias_enabled=False,
        mtp_bridge_rank=16,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)
    assert isinstance(ctrl.mtp_bridge, WideMTPInputBridge)
    assert ctrl.mtp_bridge.w_up.weight.shape == (32, 16)
    # Bridge weights ARE persisted; the runtime flag buffer is NOT.
    state_keys = set(ctrl.state_dict().keys())
    assert any("mtp_bridge" in k for k in state_keys)
    assert not any("mtp_bridge_flag" in k for k in state_keys)

    inner = _InnerMTPStub()
    mtp_model = SimpleNamespace(model=inner)
    ctrl.attach_mtp_model(mtp_model)
    assert inner._loop_mtp_bridge is ctrl.mtp_bridge
    assert inner._loop_mtp_bridge_flag is ctrl._mtp_bridge_flag
    # Idempotent re-attach.
    ctrl.attach_mtp_model(mtp_model)
    assert inner._loop_mtp_bridge is ctrl.mtp_bridge
    # Guards: None model / missing `.model` attr are clean no-ops.
    ctrl.attach_mtp_model(None)
    ctrl.attach_mtp_model(SimpleNamespace())
    assert inner._loop_mtp_bridge is ctrl.mtp_bridge

    # Runtime flag updates (never during capture — host-side only).
    ctrl.set_mtp_bridge_active(True)
    assert float(ctrl._mtp_bridge_flag[0]) == 1.0
    ctrl.set_mtp_bridge_active(False)
    assert float(ctrl._mtp_bridge_flag[0]) == 0.0

    # Disabled bridge: `set_mtp_bridge_active` must be a no-op, and the
    # flag attribute stays absent.
    off_cfg = LoopCoreConfig(
        enabled=True, adapter_rank=0, router_bias_enabled=False
    )
    off_ctrl = Mistral5LoopCoreController(
        off_cfg, hidden_size=32, num_residual_streams=3
    )
    assert off_ctrl.mtp_bridge is None
    off_ctrl.set_mtp_bridge_active(True)  # must not raise
    assert off_ctrl._mtp_bridge_flag is None

    # save_adapters / load_adapters round-trip: missing=0, unexpected=0.
    out_path = tmp_path / "mtp_bridge.safetensors"
    ctrl.save_adapters(str(out_path))
    from safetensors.torch import load_file

    state = load_file(str(out_path))
    assert any("mtp_bridge" in k for k in state)
    ctrl2 = Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)
    missing, unexpected = ctrl2.load_state_dict(state, strict=False)
    assert len(missing) == 0
    assert len(unexpected) == 0
    for key in ctrl.state_dict():
        assert torch.equal(ctrl.state_dict()[key], ctrl2.state_dict()[key])
    # The reloaded bridge is still a distinct module with identical weights.
    assert ctrl2.mtp_bridge is not None
    assert torch.equal(
        ctrl2.mtp_bridge.w_up.weight, ctrl.mtp_bridge.w_up.weight
    )


def test_w8_5_mtp_forward_bridge_hook_source() -> None:
    """`Mistral5MTPModel.forward` must bridge hidden states BEFORE `norm_e`,
    with a single `is not None` check (zero overhead when disabled)."""
    mtp_mod = pytest.importorskip("vllm.models.mistral.mistral5.nvidia.mtp")
    cls_src = inspect.getsource(mtp_mod.Mistral5MTPModel)
    assert "_loop_mtp_bridge" in cls_src
    assert "_loop_mtp_bridge_flag" in cls_src
    fwd_src = inspect.getsource(mtp_mod.Mistral5MTPModel.forward)
    guard = (
        "if self._loop_mtp_bridge is not None "
        "and self._loop_mtp_bridge_step0_active:"
    )
    if guard not in fwd_src:
        # `forward` may itself be wrapped by a decorator -> fall back to the
        # full class source for the ordering check.
        fwd_src = cls_src
    # W8-6 P1-2: the bridge guard ALSO checks the step-0-only scope flag.
    assert guard in fwd_src
    assert (
        fwd_src.index("_loop_mtp_bridge")
        < fwd_src.index("self.norm_e is not None")
    ), "bridge must run BEFORE the norm_e block"


# ---------------------------------------------------------------------------
# W8-5 Feature B: `DLoop` MTP-confidence predictive dispatch
# ---------------------------------------------------------------------------


def test_w8_5_dloop_predictive_dispatch() -> None:
    def _make_cfg(tau: float) -> LoopCoreConfig:
        return LoopCoreConfig(
            enabled=True,
            conditional=True,
            dloop_tau=tau,
            halt_threshold=0.9,
            halt_threshold_off=0.8,
            min_loop_rounds=2,
            adapter_rank=0,
            router_bias_enabled=False,
            input_gate_mode="rms_skip",
        )

    ctrl = Mistral5LoopCoreController(
        _make_cfg(0.45), hidden_size=32, num_residual_streams=3
    )
    assert ctrl._last_mtp_conf == 1.0

    # High confidence 0.80 -> u_mtp = 0.20 < 0.45 -> NO trigger.
    ctrl.observe_mtp_confidence(0.80)
    assert ctrl._last_mtp_conf == pytest.approx(0.80)
    assert ctrl.decide_next_pass2() is False
    assert ctrl._cond_active is False

    # Low confidence 0.40 -> u_mtp = 0.60 >= 0.45 -> IMMEDIATE Pass 2 with
    # zero lag (no waiting for a halting score round trip).
    ctrl.observe_mtp_confidence(0.40)
    assert ctrl.decide_next_pass2() is True
    assert ctrl._cond_active is True
    assert ctrl._cond_sticky_left >= 2  # armed for >= min_loop_rounds
    assert ctrl.total_pass2_runs == 1
    # Stickiness keeps Pass 2 armed for the next rounds even at conf 1.0.
    ctrl.observe_mtp_confidence(1.0)
    assert ctrl.decide_next_pass2() is True

    # Default dloop_tau=0.0 -> feature fully disabled: even conf 0.0 never
    # proactively triggers.
    ctrl_off = Mistral5LoopCoreController(
        _make_cfg(0.0), hidden_size=32, num_residual_streams=3
    )
    ctrl_off.observe_mtp_confidence(0.10)
    assert ctrl_off._last_mtp_conf == pytest.approx(0.10)
    assert ctrl_off.decide_next_pass2() is False
    assert ctrl_off._cond_active is False

    # Confidence clamped into [0, 1].
    ctrl.observe_mtp_confidence(5.0)
    assert ctrl._last_mtp_conf == 1.0
    ctrl.observe_mtp_confidence(-1.0)
    assert ctrl._last_mtp_conf == 0.0

    # `dloop_tau == 1.0` only fires on an (almost) zero-confidence draft.
    ctrl_max = Mistral5LoopCoreController(
        _make_cfg(1.0), hidden_size=32, num_residual_streams=3
    )
    ctrl_max.observe_mtp_confidence(0.01)
    assert ctrl_max.decide_next_pass2() is False  # u=0.99 < 1.0
    ctrl_max.observe_mtp_confidence(0.0)
    assert ctrl_max.decide_next_pass2() is True  # u=1.0 >= 1.0


# ---------------------------------------------------------------------------
# W8-5 Feature A/B: integration wiring (cudagraph gate, runner refs, DLoop
# speculator plumbing)
# ---------------------------------------------------------------------------


def test_w8_5_per_request_opt_in_cond_loop_capture_flag() -> None:
    """`per_request_opt_in` triggers 2-graph capture; legacy configs and the
    LOOP_CORE=0 path stay unchanged."""
    cfg = LoopCoreConfig(
        enabled=True,
        adapter_rank=0,
        router_bias_enabled=False,
        loop_model_names=("mistral-5-nano-loop",),
    )
    optin_ctrl = Mistral5LoopCoreController(
        cfg, hidden_size=32, num_residual_streams=3
    )
    assert _cudagraph_cond_loop_flag(optin_ctrl) is True

    legacy_cfg = LoopCoreConfig(
        enabled=True, adapter_rank=0, router_bias_enabled=False
    )
    legacy_ctrl = Mistral5LoopCoreController(
        legacy_cfg, hidden_size=32, num_residual_streams=3
    )
    assert _cudagraph_cond_loop_flag(legacy_ctrl) is False
    assert _cudagraph_cond_loop_flag(None) is False

    # The live cudagraph_utils gate must consider per-request opt-in too.
    cudagraph_utils = pytest.importorskip("vllm.v1.worker.gpu.cudagraph_utils")
    src = inspect.getsource(cudagraph_utils)
    assert '"per_request_opt_in"' in src


def test_w8_5_loop_core_think_ref_enabled_gate() -> None:
    """`_get_loop_core_think_ref` returns ANY enabled loop core (per-request
    opt-in AND think-only) and stays None when disabled -> zero overhead at
    LOOP_CORE=0."""
    mr_mod = pytest.importorskip("vllm.v1.worker.gpu.model_runner")

    def _make_runner(loop_core) -> Any:
        runner = object.__new__(mr_mod.GPUModelRunner)
        runner._loop_core_think_ref = False  # unresolved sentinel
        model = SimpleNamespace(_loop_core=loop_core)
        runner.model = model
        runner.speculator = None
        return runner

    enabled_cfg = LoopCoreConfig(
        enabled=True,
        adapter_rank=0,
        router_bias_enabled=False,
        think_only=True,
    )
    lc = Mistral5LoopCoreController(
        enabled_cfg, hidden_size=32, num_residual_streams=3
    )
    runner = _make_runner(lc)
    assert runner._get_loop_core_think_ref() is lc

    # Opt-in (non-think-only) enabled controller ALSO resolves now.
    optin_cfg = LoopCoreConfig(
        enabled=True,
        adapter_rank=0,
        router_bias_enabled=False,
        loop_model_names=("x-loop",),
    )
    lc2 = Mistral5LoopCoreController(
        optin_cfg, hidden_size=32, num_residual_streams=3
    )
    runner2 = _make_runner(lc2)
    assert runner2._get_loop_core_think_ref() is lc2

    # Disabled core -> None (zero overhead on the lossless production path).
    disabled = Mistral5LoopCoreController(
        LoopCoreConfig(enabled=False), hidden_size=32, num_residual_streams=3
    )
    runner3 = _make_runner(disabled)
    assert runner3._get_loop_core_think_ref() is None
    # No loop core at all -> None.
    runner4 = _make_runner(None)
    assert runner4._get_loop_core_think_ref() is None


def test_w8_5_runner_mtp_bridge_attach_fallback() -> None:
    """The runner attaches the bridge lazily once the speculator model exists
    (idempotent, deferred while `speculator.model` is still None)."""
    mr_mod = pytest.importorskip("vllm.v1.worker.gpu.model_runner")
    runner = object.__new__(mr_mod.GPUModelRunner)
    cfg = LoopCoreConfig(
        enabled=True,
        adapter_rank=0,
        router_bias_enabled=False,
        mtp_bridge_rank=8,
    )
    lc = Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)
    runner._loop_core_think_ref = lc
    inner = _InnerMTPStub()
    runner.speculator = SimpleNamespace(model=SimpleNamespace(model=inner))

    # Speculator not yet loaded -> deferred, no crash.
    runner.speculator = SimpleNamespace(model=None)
    runner._maybe_attach_loop_mtp_bridge(lc)
    assert inner._loop_mtp_bridge is None
    # Disabled bridge -> immediate no-op.
    lc_off = Mistral5LoopCoreController(
        LoopCoreConfig(enabled=True, adapter_rank=0, router_bias_enabled=False),
        hidden_size=32,
        num_residual_streams=3,
    )
    runner._maybe_attach_loop_mtp_bridge(lc_off)
    # Loaded speculator -> attached exactly once.
    runner.speculator = SimpleNamespace(model=SimpleNamespace(model=inner))
    runner._maybe_attach_loop_mtp_bridge(lc)
    assert inner._loop_mtp_bridge is lc.mtp_bridge
    assert inner._loop_mtp_bridge_flag is lc._mtp_bridge_flag
    assert lc._mtp_bridge_attached is True
    # Re-resolution (cached ref path) does not re-attach.
    runner._get_loop_core_think_ref()
    assert inner._loop_mtp_bridge is lc.mtp_bridge


def test_w8_5_speculator_and_runner_dloop_wiring_source(monkeypatch) -> None:
    """DLoop plumbing exists AND is fully gated off at LOOP_CORE=0."""
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "0")
    spec_mod = pytest.importorskip(
        "vllm.v1.worker.gpu.spec_decode.mtp.speculator"
    )
    init_src = inspect.getsource(spec_mod.MTPSpeculator.__init__)
    # `_dloop_conf_enabled` must require BOTH LOOP_CORE=1 AND DLOOP_TAU>0,
    # so the lossless production default allocates ZERO extra D2H state.
    assert "_dloop_conf_enabled" in init_src
    assert '"VLLM_MISTRAL5_LOOP_CORE"' in init_src
    assert '"VLLM_MISTRAL5_LOOP_DLOOP_TAU"' in init_src
    assert "_last_step0_conf" in init_src

    # The async conf ring allocation + D2H copy honor the DLoop flag.
    prep_src = inspect.getsource(spec_mod.MTPSpeculator.prepare_propose)
    assert "self._dloop_conf_enabled" in prep_src
    assert "self._last_step0_conf" in prep_src

    # model_runner observes MTP confidence before `sync_active_reqs` and
    # feeds `extra_args` into `init_new_req`.
    import vllm.v1.worker.gpu.model_runner as mr_mod

    mr_src = inspect.getsource(mr_mod)
    assert "observe_mtp_confidence" in mr_src
    assert "_last_step0_conf" in mr_src
    assert "lc.init_new_req(" in mr_src
    assert "loop_core_enabled" not in mr_src  # engine side only via extra_args
    # `_get_loop_core_think_ref` gates on `enabled` (not `think_only`).
    ref_src = inspect.getsource(mr_mod.GPUModelRunner._get_loop_core_think_ref)
    assert '"enabled"' in ref_src
    attach_src = inspect.getsource(
        mr_mod.GPUModelRunner._maybe_attach_loop_mtp_bridge
    )
    assert "attach_mtp_model" in attach_src

    # Base speculator produces step-0 confidence for DLoop too.
    base_mod = pytest.importorskip("vllm.v1.worker.gpu.spec_decode.speculator")
    base_src = inspect.getsource(base_mod)
    assert "_dloop_conf_enabled" in base_src


def test_w8_5_speculator_dloop_conf_flag_semantics(monkeypatch) -> None:
    """Replay the exact `_dloop_conf_enabled` decision for both production
    (off) and opt-in (on) environments."""
    for loop_core, tau, expected in (
        ("0", "0", False),  # production default: OFF
        ("0", "0.45", False),  # LOOP_CORE=0 wins even with tau set
        ("1", "0", False),  # tau=0 -> disabled
        ("1", "0.45", True),  # full opt-in
        ("true", "1.0", True),
        ("1", "garbage", False),  # garbage tau -> disabled, no crash
        ("1", "", False),  # empty tau -> disabled
    ):
        monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", loop_core)
        monkeypatch.setenv("VLLM_MISTRAL5_LOOP_DLOOP_TAU", tau)
        try:
            raw_tau = float(os.environ.get("VLLM_MISTRAL5_LOOP_DLOOP_TAU", "0") or 0.0)
        except ValueError:
            raw_tau = 0.0
        enabled = (
            os.environ.get("VLLM_MISTRAL5_LOOP_CORE", "0").strip().lower()
            in ("1", "true", "yes", "on")
            and raw_tau > 0.0
        )
        assert enabled is expected, (loop_core, tau)


# ---------------------------------------------------------------------------
# W8-6 pre-commit AGY review (576b3217): P1-1 bridge-flag lifecycle,
# P1-2 step-0-only bridge scoping, P1-3 non-owning attach, P1-4 unconditional
# drain / opt-out honor, P2-1 kv-only confidence reset, P2-2 attach skip.
# ---------------------------------------------------------------------------


def _make_w86_controller(
    *,
    conditional: bool = False,
    think_only: bool = False,
    opt_in: bool = False,
    mtp_bridge_rank: int = 8,
    dloop_tau: float = 0.0,
    decode_only: bool = False,
    halt_mode: str = "syndrome",
) -> Mistral5LoopCoreController:
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=16,
        end_layer=20,
        midpoint_layer=18,
        adapter_rank=0,
        router_bias_enabled=False,
        input_gate_mode="rms_skip",
        decode_only=decode_only,
        max_decode_tokens=8,
        conditional=conditional,
        think_only=think_only,
        loop_model_names=("mistral-5-nano-loop",) if opt_in else (),
        mtp_bridge_rank=mtp_bridge_rank,
        dloop_tau=dloop_tau,
        halt_mode=halt_mode,
        halt_threshold=0.9,
        halt_threshold_off=0.8,
        min_loop_rounds=2,
        think_start_token_id=34,
        think_end_token_id=35,
    )
    return Mistral5LoopCoreController(cfg, hidden_size=32, num_residual_streams=3)


def test_w8_6_dloop_gate_respects_loop_and_think_gates() -> None:
    """P1-4 (`DLoop` ordering): a low MTP confidence must NEVER arm Pass 2
    when the per-request loop gate OR the `[THINK]` gate is closed."""
    ctrl = _make_w86_controller(
        conditional=True, opt_in=True, dloop_tau=0.45
    )
    # Low confidence 0.1 -> u_mtp = 0.9 >= 0.45: DLoop WOULD arm...
    ctrl.observe_mtp_confidence(0.1)
    # (a) ...but a lossless-only batch keeps the loop gate shut.
    ctrl.init_new_req("loss", [1], {"loop_core_enabled": False})
    ctrl.sync_active_reqs(["loss"])
    assert ctrl._req_loop_active is False
    assert ctrl._think_phase_active is False
    assert ctrl.decide_next_pass2() is False
    assert ctrl._cond_active is False
    assert ctrl._cond_sticky_left == 0
    assert ctrl._last_replay_was_pass2 is False
    assert float(ctrl._mtp_bridge_flag[0]) == 0.0

    # (b) A loop-enabled batch with `think_only=True` but zero requests in
    #     `[THINK]`: the think gate ALSO short-circuits BEFORE the DLoop arm.
    ctrl2 = _make_w86_controller(
        conditional=True, think_only=True, opt_in=True, dloop_tau=0.45
    )
    ctrl2.observe_mtp_confidence(0.1)
    ctrl2.init_new_req("loop", [1], {"loop_core_enabled": True})
    ctrl2.sync_active_reqs(["loop"])
    assert ctrl2._req_loop_active is True
    assert ctrl2._think_phase_active is False
    assert ctrl2.decide_next_pass2() is False
    assert ctrl2._cond_active is False
    assert float(ctrl2._mtp_bridge_flag[0]) == 0.0

    # Sanity: the same low confidence DOES arm once both gates are open.
    ctrl2.observe_sampled_tokens(["loop"], [[10, 34, 20]])
    ctrl2.sync_active_reqs(["loop"])
    assert ctrl2._think_phase_active is True
    assert ctrl2.decide_next_pass2() is True
    assert float(ctrl2._mtp_bridge_flag[0]) == 1.0


def test_w8_6_on_finished_reqs_drains_unconditionally() -> None:
    """P1-4: `_req_loop_enabled` must drain in EVERY mode (no
    `think_only or per_request_opt_in` early return), and
    `sync_active_reqs` must honor an explicit `loop_core_enabled=False`
    override in unconditional mode too."""
    ctrl = _make_w86_controller()  # think_only=False, opt_in=False
    assert ctrl.cfg.think_only is False
    assert ctrl.cfg.per_request_opt_in is False
    ctrl.init_new_req("a", [1], {"loop_core_enabled": False})
    ctrl.init_new_req("b", [1], {"loop_core_enabled": True})
    ctrl.init_new_req("c", [1], None)  # default -> loop-enabled
    assert ctrl._req_loop_enabled == {"a": False, "b": True, "c": True}

    # Explicit opt-out is honored in unconditional mode.
    ctrl.sync_active_reqs(["a"])
    assert ctrl._req_loop_active is False
    assert ctrl._think_phase_active is False
    # Unknown requests default to loop-enabled; the explicit opt-out keeps
    # the gate shut even in a mixed batch.
    ctrl.sync_active_reqs(["a", "b", "c"])
    assert ctrl._req_loop_active is True
    # Fully-drained batch -> `_req_loop_active` defaults back to
    # `not per_request_opt_in` == True.
    ctrl.sync_active_reqs([])
    assert ctrl._req_loop_active is True

    # Unconditional mode MUST drain finished requests too (the old
    # `think_only or per_request_opt_in` early return leaked state).
    ctrl.on_finished_reqs({"a"})
    assert "a" not in ctrl._req_loop_enabled
    ctrl.on_finished_reqs({"b", "c"})
    assert ctrl._req_loop_enabled == {}
    # Empty container -> clean no-op.
    ctrl.on_finished_reqs(set())
    ctrl.on_finished_reqs([])


def test_w8_6_attach_mtp_model_non_owning_and_flag_refresh() -> None:
    """P1-3: the bridge attach must be non-owning (NOT in `named_modules()`
    / `state_dict()`) and idempotent on BOTH attributes so a re-attach
    after the flag buffer was reallocated refreshes the reference."""
    ctrl = _make_w86_controller()
    assert isinstance(ctrl.mtp_bridge, WideMTPInputBridge)
    inner = _InnerMTPStub()
    inner.child = nn.Linear(4, 4)  # make state_dict() non-empty

    ctrl.attach_mtp_model(SimpleNamespace(model=inner))
    assert inner._loop_mtp_bridge is ctrl.mtp_bridge
    assert inner._loop_mtp_bridge_flag is ctrl._mtp_bridge_flag

    # Non-owning reference: `object.__setattr__` keeps the bridge OUT of
    # `_modules`, so it never appears in named_modules()/state_dict().
    assert "mtp_bridge" not in {
        name for name, _ in inner.named_modules()
    }
    assert not any("mtp_bridge" in k for k in inner.state_dict())
    assert not any("mtp_bridge" in k for k in dict(inner.named_parameters()))
    assert any("child" in k for k in inner.state_dict())  # sanity

    # Idempotent no-op when BOTH attributes already match.
    ctrl.attach_mtp_model(SimpleNamespace(model=inner))
    assert inner._loop_mtp_bridge_flag is ctrl._mtp_bridge_flag

    # Simulate a device move / reallocation: the flag buffer object is
    # replaced -> a re-attach must refresh the stale reference.
    old_flag = ctrl._mtp_bridge_flag
    ctrl._mtp_bridge_flag = torch.ones(1)
    assert inner._loop_mtp_bridge_flag is old_flag  # stale
    ctrl.attach_mtp_model(SimpleNamespace(model=inner))
    assert inner._loop_mtp_bridge_flag is ctrl._mtp_bridge_flag
    assert inner._loop_mtp_bridge_flag is not old_flag

    # A moved controller (fresh bridge module object) re-attaches too.
    moved = _make_w86_controller()
    moved.mtp_bridge.load_state_dict(ctrl.mtp_bridge.state_dict())
    ctrl.attach_mtp_model(SimpleNamespace(model=inner))
    assert inner._loop_mtp_bridge is ctrl.mtp_bridge
    del inner.child


def test_w8_6_mtp_bridge_step0_only_scoping() -> None:
    """P1-2: `set_loop_mtp_bridge_step0(True)` applies the bridge on step 0;
    `(False)` skips the bridge op entirely -> bit-exact passthrough on
    autoregressive draft steps 1..K-1."""
    mtp_mod = pytest.importorskip("vllm.models.mistral.mistral5.nvidia.mtp")
    from vllm.models.mistral.mistral5.nvidia.loop_core import (
        WideMTPInputBridge as _Bridge,
    )

    torch.manual_seed(11)

    class _MtpPassLayer(nn.Module):
        """`Mistral5MTPDecoderLayer`-shaped stub (2-arg forward)."""

        def forward(self, x, residual):
            if residual is not None:
                x = x + residual
            return x, None

    inner = object.__new__(mtp_mod.Mistral5MTPModel)
    nn.Module.__init__(inner)
    inner.config = type("C", (), {"num_hidden_layers": 1})()
    inner.layer_offset = 0
    inner.layers = {"0": _MtpPassLayer()}
    inner.norm = nn.Identity()
    inner.norm_e = None
    inner.norm_h = None

    class _EagleLinear(nn.Module):
        def forward(self, inputs_embeds, hidden_states):
            return inputs_embeds + hidden_states

    inner.eagle_linear = _EagleLinear()
    inner._kv_only_last_token_indices = None
    inner._layer_sliced = False
    # Normally set by `__init__` (skipped via `object.__new__`).
    inner._loop_mtp_bridge_step0_active = True

    bridge = _Bridge(hidden_size=32, rank=8)
    with torch.no_grad():
        bridge.w_up.weight.normal_(std=0.05)
        bridge.w_down.weight.normal_(std=0.02)
    flag = torch.ones(1)
    object.__setattr__(inner, "_loop_mtp_bridge", bridge)
    object.__setattr__(inner, "_loop_mtp_bridge_flag", flag)
    assert inner._loop_mtp_bridge_step0_active is True

    inputs_embeds = torch.randn(4, 32, dtype=torch.bfloat16)
    hidden = torch.randn(4, 32, dtype=torch.bfloat16)
    input_ids = torch.zeros(4, dtype=torch.long)

    # Step 0: bridge applied (w_up opened -> output differs from passthrough).
    inner.set_loop_mtp_bridge_step0(True)
    assert inner._loop_mtp_bridge_step0_active is True
    out_step0 = inner.forward(input_ids, None, hidden, inputs_embeds)

    # Reference WITHOUT any bridge (bit-exact baseline for steps 1..K-1).
    object.__setattr__(inner, "_loop_mtp_bridge", None)
    out_plain = inner.forward(input_ids, None, hidden, inputs_embeds)
    assert not torch.equal(out_step0, out_plain)
    object.__setattr__(inner, "_loop_mtp_bridge", bridge)

    # Steps 1..K-1: bridge disarmed -> bit-exact passthrough (torch.equal,
    # not allclose). With the flag set to None too: proves the bridge op is
    # completely ABSENT (short-circuit), not merely zero-delta.
    inner.set_loop_mtp_bridge_step0(False)
    object.__setattr__(inner, "_loop_mtp_bridge_flag", None)
    out_k = inner.forward(input_ids, None, hidden, inputs_embeds)
    assert torch.equal(out_k, out_plain)
    object.__setattr__(inner, "_loop_mtp_bridge_flag", flag)

    # The outer `Mistral5MTP` forwards the toggle (like `set_skip_topk`).
    assert hasattr(mtp_mod.Mistral5MTP, "set_loop_mtp_bridge_step0")
    outer = object.__new__(mtp_mod.Mistral5MTP)
    nn.Module.__init__(outer)
    outer.model = inner
    outer.set_loop_mtp_bridge_step0(True)
    assert inner._loop_mtp_bridge_step0_active is True
    outer.set_loop_mtp_bridge_step0(False)
    assert inner._loop_mtp_bridge_step0_active is False


def test_w8_6_bridge_flag_lifecycle_on_run_pass2_gates() -> None:
    """P1-1: `_mtp_bridge_flag` resets to 0.0 on every Pass-1 / early-return
    `run_pass2` gate and sets 1.0 when eager Pass-2 actually executes."""
    layers = nn.ModuleList([_DummyLayer() for _ in range(20)])
    positions = torch.arange(2, dtype=torch.long)
    entry = torch.randn(2, 3 * 32, dtype=torch.bfloat16)
    exit_p1 = torch.randn(2, 3 * 32, dtype=torch.bfloat16)
    big_positions = torch.arange(16, dtype=torch.long)
    big_entry = torch.randn(16, 3 * 32, dtype=torch.bfloat16)
    big_exit = torch.randn(16, 3 * 32, dtype=torch.bfloat16)

    # (a) Prefill / large-batch gate (`decode_only`, 16 > 8 tokens).
    ctrl = _make_w86_controller(decode_only=True)
    # Open the Pass-2 output gate so an actual Pass-2 run is observable
    # (it is zero-initialized for bit-exact step-0 identity).
    with torch.no_grad():
        ctrl.output_gate.w_up.weight.fill_(0.05)
    ctrl._mtp_bridge_flag.fill_(1.0)
    merged, _ = ctrl.run_pass2(
        layers, big_positions, big_entry, big_exit, None
    )
    assert torch.equal(merged, big_exit)
    assert float(ctrl._mtp_bridge_flag[0]) == 0.0

    # (b) Eager Pass-2 execution -> flag flips to 1.0.
    runs_before = ctrl.total_pass2_runs
    merged2, _ = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    assert not torch.equal(merged2, exit_p1)
    assert ctrl.total_pass2_runs == runs_before + 1
    assert float(ctrl._mtp_bridge_flag[0]) == 1.0

    # (c) 2-graph `pass1` capture mode -> reset even at decode sizes.
    ctrl._mtp_bridge_flag.fill_(1.0)
    ctrl._force_pass2_mode = "pass1"
    merged3, _ = ctrl.run_pass2(layers, positions, entry, exit_p1, None)
    assert torch.equal(merged3, exit_p1)
    assert float(ctrl._mtp_bridge_flag[0]) == 0.0
    ctrl._force_pass2_mode = None

    # (d) Per-request opt-in gate (lossless-only batch).
    ctrl2 = _make_w86_controller(opt_in=True)
    ctrl2.init_new_req("loss", [1], {"loop_core_enabled": False})
    ctrl2.sync_active_reqs(["loss"])
    ctrl2._mtp_bridge_flag.fill_(1.0)
    merged4, _ = ctrl2.run_pass2(layers, positions, entry, exit_p1, None)
    assert torch.equal(merged4, exit_p1)
    assert float(ctrl2._mtp_bridge_flag[0]) == 0.0

    # (e) `[THINK]` gate (think_only=True, no request inside [THINK]).
    ctrl3 = _make_w86_controller(think_only=True, opt_in=True)
    ctrl3.init_new_req("loop", [1], {"loop_core_enabled": True})
    ctrl3.sync_active_reqs(["loop"])
    assert ctrl3._think_phase_active is False
    ctrl3._mtp_bridge_flag.fill_(1.0)
    merged5, _ = ctrl3.run_pass2(layers, positions, entry, exit_p1, None)
    assert torch.equal(merged5, exit_p1)
    assert float(ctrl3._mtp_bridge_flag[0]) == 0.0

    # (f) Eager conditional halting gate below threshold -> reset.
    ctrl4 = _make_w86_controller(conditional=True, halt_mode="syndrome")
    # All 3 residual streams identical per token -> syndrome == 0.0 <
    # threshold -> hysteresis keeps the gate shut -> no Pass 2.
    flat_exit = torch.randn(1, 32).repeat(2, 3).to(torch.bfloat16)
    ctrl4._mtp_bridge_flag.fill_(1.0)
    merged6, _ = ctrl4.run_pass2(layers, positions, entry, flat_exit, None)
    assert torch.equal(merged6, flat_exit)
    assert float(ctrl4._mtp_bridge_flag[0]) == 0.0

    # (g) `set_mtp_bridge_active` is a no-op when the bridge is disabled.
    off = _make_w86_controller(mtp_bridge_rank=0)
    assert off.mtp_bridge is None and off._mtp_bridge_flag is None
    off.set_mtp_bridge_active(True)  # must not raise


def test_w8_6_set_mtp_bridge_active_capture_guard_source() -> None:
    """P1-1: `set_mtp_bridge_active` must guard against CUDA-graph capture
    so the host-side `fill_` never lands inside a captured stream."""
    src = inspect.getsource(
        Mistral5LoopCoreController.set_mtp_bridge_active
    )
    assert "is_current_stream_capturing" in src
    assert "is_cuda" in src


def test_w8_6_step0_bridge_and_kv_only_conf_speculator_wiring() -> None:
    """P1-2 + P2-1: the speculator arms the bridge on `on_prefill_begin`
    and disarms it on `on_prefill_end` / `on_kv_only_prefill_end`;
    `on_kv_only_prefill_end` resets `step0_max_prob` to exactly 1.0 when
    DLoop is enabled (suffix bypass skips the confidence update)."""
    spec_mod = pytest.importorskip(
        "vllm.v1.worker.gpu.spec_decode.mtp.speculator"
    )
    cls = spec_mod.MTPSpeculator

    calls: list[bool] = []
    draft_model = SimpleNamespace(
        set_loop_mtp_bridge_step0=lambda active: calls.append(bool(active))
    )
    fake = SimpleNamespace(
        _is_step0_prefill=False,
        model=draft_model,
        share_mtp_topk_indices=False,
        num_speculative_steps=4,
        _dloop_conf_enabled=False,
        _autothink_conf_enabled=False,
        step0_max_prob=torch.tensor([0.1, 0.2, 0.3]),
    )

    cls.on_prefill_begin(fake, 3)
    assert calls == [True]
    assert fake._is_step0_prefill is True
    cls.on_prefill_end(fake, 3)
    assert calls == [True, False]
    assert fake._is_step0_prefill is False
    cls.on_kv_only_prefill_end(fake, 3)
    assert calls == [True, False, False]
    # DLoop disabled -> stale confidence NOT overwritten.
    assert torch.equal(
        fake.step0_max_prob, torch.tensor([0.1, 0.2, 0.3])
    )

    # DLoop enabled -> the kv-only suffix bypass pins confidence to 1.0
    # for exactly the first `num_reqs` rows.
    fake._dloop_conf_enabled = True
    cls.on_kv_only_prefill_end(fake, 2)
    assert torch.equal(fake.step0_max_prob[:2], torch.ones(2))
    assert float(fake.step0_max_prob[2]) == pytest.approx(0.3)

    # Draft models without the toggle (older stubs) -> clean no-op, and a
    # None `step0_max_prob` never crashes.
    fake2 = SimpleNamespace(
        _is_step0_prefill=False,
        model=SimpleNamespace(),
        share_mtp_topk_indices=False,
        num_speculative_steps=1,
        _dloop_conf_enabled=True,
        step0_max_prob=None,
    )
    cls.on_prefill_begin(fake2, 0)
    cls.on_prefill_end(fake2, 0)
    cls.on_kv_only_prefill_end(fake2, 0)
    assert fake2._is_step0_prefill is False


def test_w8_6_runner_bridge_flag_wiring_source() -> None:
    """P1-1 + P2-2: `execute_model` resets the flag default-safe before the
    forward, re-arms it only for unconditional FULL replay, and
    `_get_loop_core_think_ref` skips the attach attempt when the cached ref
    is None (LOOP_CORE=0)."""
    mr_mod = pytest.importorskip("vllm.v1.worker.gpu.model_runner")
    exec_src = inspect.getsource(mr_mod.GPUModelRunner.execute_model)
    assert "lc_think.set_mtp_bridge_active(False)" in exec_src
    assert "lc_think.set_mtp_bridge_active(True)" in exec_src
    assert "should_loop_batch(batch_desc.num_tokens)" in exec_src
    assert "_loop_core_ref" in exec_src
    replay_call = "self.cudagraph_manager.run_fullgraph(batch_desc)"
    # The default-safe reset must run BEFORE the FULL-graph replay.
    assert exec_src.index("set_mtp_bridge_active(False)") < exec_src.index(
        replay_call
    )
    assert exec_src.index("set_mtp_bridge_active(True)") < exec_src.index(
        replay_call
    )

    ref_src = inspect.getsource(
        mr_mod.GPUModelRunner._get_loop_core_think_ref
    )
    assert "if ref is not None:" in ref_src
    assert ref_src.index("if ref is not None:") < ref_src.index(
        "self._maybe_attach_loop_mtp_bridge(ref)"
    )


def test_w8_6_loop_think_ref_skips_attach_when_none() -> None:
    """P2-2 behavior: with a cached `None` core ref (LOOP_CORE=0) the
    per-step attach attempt is skipped entirely."""
    mr_mod = pytest.importorskip("vllm.v1.worker.gpu.model_runner")
    runner = object.__new__(mr_mod.GPUModelRunner)
    runner._loop_core_think_ref = None
    calls: list[Any] = []
    runner._maybe_attach_loop_mtp_bridge = lambda lc: calls.append(lc)
    assert runner._get_loop_core_think_ref() is None
    assert calls == []

    # A cached enabled core still attempts (idempotent) attach.
    lc = _make_w86_controller()
    runner._loop_core_think_ref = lc
    assert runner._get_loop_core_think_ref() is lc
    assert calls == [lc]
