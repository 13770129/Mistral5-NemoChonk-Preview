# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W8-5 Tier-1 & Tier-2 Mistral5LoopCoreController upgrades."""

from __future__ import annotations

import inspect
import re
from types import SimpleNamespace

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
