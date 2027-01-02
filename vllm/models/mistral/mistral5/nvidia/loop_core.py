# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in Cycle-Aligned v2 SOTA Looping Core for Mistral-5-Nano (W8-1).

Default OFF (`VLLM_MISTRAL5_LOOP_CORE=0`), adding zero overhead and zero VRAM
to the production lossless path. When enabled (`VLLM_MISTRAL5_LOOP_CORE=1`),
re-executes an exact cycle-aligned middle Core (`L16..L25`, 2 intact
`[GDP+None, SparseMQA+MoE, 3x(GDP+MoE)]` cycles on the 40-layer model) with:

- Wide-Residual bounded `tanh` `KnowinInputGate` + `LoopResBridge (W=1)` at
  the cycle midpoint (`L20->L21`) + `UpLoopOutputGate` (exact 0.0 step-0
  identity so Pass 2 starts bit-exact with Pass 1).
- Active-slot `conv_state`/`ssm_state` snapshot & restore on Core GDP layers
  (leaves `gdn_pass1` bit-for-bit untouched in `try/finally`, zero host syncs).
- Read-only KV cache + Pass-1 top-k index reuse on Core SparseMQA layers
  (`L17`, `L22`: zero extra KV VRAM, zero KV or indexer K-cache mutation).
- `MoE-Spec` GPU-resident routing mask (`GPU0_resident` or `GPU0|Vault`) plus
  optional `pass2_top_k` route reduction on Core MoE layers (zero CPU stalls).
- `<0.2M`-param FP32 `LearnedHaltingRouter` for conditional decode looping and
  zero-cut speculative Pass-2 verification compatibility with MTP-3.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if torch.isfinite(torch.tensor(val)) else default
    except ValueError:
        return default


@dataclass
class LoopCoreConfig:
    """Configuration for opt-in Mistral-5-Nano cycle-aligned looping."""

    enabled: bool = False
    mode: str = "gated"  # "gated" | "rys"
    start_layer: int = 16
    end_layer: int = 26  # exclusive -> L16..L25 (2x 5-layer cycles)
    midpoint_layer: int = 20  # boundary between Cycle 1 (16..20) & Cycle 2 (21..25)
    num_passes: int = 2
    decode_only: bool = True
    max_decode_tokens: int = 8
    rys_alpha: float = 0.0  # 0.0 = exact Pass-1 identity; 1.0 = full RYS
    input_gate_rank: int = 136
    input_gate_eta: float = 0.40
    output_gate_rank: int = 64
    loop_res_rank: int = 64
    adapter_rank: int = 128
    router_bias_enabled: bool = True
    halting_hidden: int = 64
    conditional: bool = False
    halt_threshold: float = 0.5
    halt_threshold_off: float = 0.35
    min_loop_rounds: int = 2
    reuse_topk: bool = True
    moe_spec_gpu_only: bool = True
    moe_spec_allow_vault: bool = False
    # W9-2: with `moe_spec_allow_vault`, unmask ONLY the primary-vault
    # (Vault0) experts besides GPU0 — Vault1/peer experts (`vault_slot_of_dev0`
    # values carrying `_VAULT_PEER_SLOT_FLAG`) and CPU-only experts stay
    # masked, so the GUI vault GPU serves 0% of Pass-2 traffic.
    # P2-1: `from_env` implies `moe_spec_allow_vault=True` whenever this is
    # set, so `VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY=1` works alone and
    # `cache._loop_pass2_gpu0_only` stays self-consistent.
    moe_spec_vault0_only: bool = False
    pass2_top_k: int | None = None
    weights_path: str = ""
    # W8-5 Tier-1 & Tier-2 upgrades (all opt-in, default backward-compatible)
    think_only: bool = False
    think_start_token_id: int = 34  # Mistral Tekken [THINK]
    think_end_token_id: int = 35  # Mistral Tekken [/THINK]
    halt_mode: str = "learned"  # "learned" | "syndrome" | "hybrid"
    loop_cd_omega: float = 0.0  # 0.0 = disabled; 0.10..0.15 for LoopCD-Hidden
    input_gate_mode: str = "knowin"  # "knowin" | "rms_skip"
    cross_pass_mode: str = "loop_res"  # "loop_res" | "depth_attn"
    cross_pass_layers: tuple[int, ...] = ()
    # W8-5 Skip-GDP: GDP sublayers never re-run on Pass 2 (skip the whole
    # GDP attention sublayer + its conv/ssm snapshot & restore entirely).
    skip_gdp: bool = False
    # W9-2 Pass-2 dense shared-experts skip: Core MoE layers return the
    # routed-only contribution on Pass 2 without launching the dense
    # `shared_experts` GEMMs (never on Pass 1 or the Coda layers).
    skip_shared_pass2: bool = False
    # W8-5 Design C1 (`M_p2=k` Static Compact-Gather): on Skip-GDP Pass 2 all
    # M decode tokens are mutually independent (GDP skipped, SparseMQA KV
    # read-only), so only the top-`k` hardest tokens (by halt score) re-run
    # the Core MoE layers while every other token keeps its 100% bit-exact
    # Pass-1 streams. `0` = disabled (default).
    pass2_compact_k: int = 0
    # Restrict compact-gather candidate pool to the FIRST `win` tokens of the
    # decode batch (`0` = all `num_tokens`, default). MTP draft tails (e.g.
    # tokens `t3..t7` of an MTP-7 batch) can never steal Pass-2 slots when
    # `window` is small, even if their halt scores are the largest.
    pass2_compact_window: int = 0
    # When True, even the selected `compact_k` token(s) revert to bit-exact
    # Pass-1 at the Pass-2 exit if their halt score is `< halt_threshold`.
    pass2_compact_gate: bool = True
    # W8-5 Stage-2 `Foil` surgical untying (arXiv:2609.35751): Pass-2-only
    # SparseMQA `Q` & `O` linear LoRA rank on Core SparseMQA layers. `0` =
    # disabled (default); 0.0 ms on Pass 1, `<0.05 ms/rd` on Pass 2,
    # bit-exact Step-0 identity (`w_up` zero-initialized).
    attn_lora_rank: int = 0
    # W8-5 Feature A (#3): per-request loop served-alias opt-in. Comma-separated
    # request-model aliases (`VLLM_MISTRAL5_LOOP_MODEL_NAMES`) that opt in to
    # Pass-2 looping via `extra_args["loop_core_enabled"]`. Empty tuple = the
    # legacy unconditional behavior (every request loops when the core runs).
    loop_model_names: tuple[str, ...] = ()
    # W8-5 Feature B (#2): `WideMTPInputBridge` rank (`r=32`, `<1M` FP32
    # params, bit-exact Step-0 identity). `0` = disabled (default).
    mtp_bridge_rank: int = 0
    # W8-5 Feature B (#2): `DLoop` (arXiv:2610.07659) MTP-confidence predictive
    # dispatch threshold in `[0.0, 1.0]`; `0.0` = disabled (default).
    dloop_tau: float = 0.0

    @property
    def per_request_opt_in(self) -> bool:
        """True when per-request loop served aliases are configured."""
        return bool(self.loop_model_names)

    @classmethod
    def from_env(cls, num_layers: int) -> LoopCoreConfig:
        enabled = _env_flag("VLLM_MISTRAL5_LOOP_CORE", "0")
        if not enabled:
            return cls(enabled=False)
        mode = os.getenv("VLLM_MISTRAL5_LOOP_MODE", "gated").strip().lower()
        if mode not in ("gated", "rys"):
            mode = "gated"
        default_start = 16 if num_layers >= 40 else max(0, num_layers // 3)
        default_end = 26 if num_layers >= 40 else min(num_layers, default_start + 2)
        start = max(
            0, min(num_layers - 1, _env_int("VLLM_MISTRAL5_LOOP_START", default_start))
        )
        end = max(
            start + 1, min(num_layers, _env_int("VLLM_MISTRAL5_LOOP_END", default_end))
        )
        mid = start + (end - start) // 2 - 1
        p2_topk_raw = _env_int("VLLM_MISTRAL5_LOOP_PASS2_TOPK", 0)
        rys_alpha = max(0.0, min(1.0, _env_float("VLLM_MISTRAL5_LOOP_RYS_ALPHA", 0.0)))
        halt_thresh = max(
            0.0, min(1.0, _env_float("VLLM_MISTRAL5_LOOP_HALT_THRESH", 0.5))
        )
        halt_thresh_off = max(
            0.0,
            min(
                halt_thresh,
                _env_float(
                    "VLLM_MISTRAL5_LOOP_HALT_THRESH_OFF",
                    max(0.0, halt_thresh - 0.15),
                ),
            ),
        )
        halt_mode = os.getenv("VLLM_MISTRAL5_LOOP_HALT_MODE", "learned").strip().lower()
        if halt_mode not in ("learned", "syndrome", "hybrid"):
            halt_mode = "learned"
        input_gate_mode = (
            os.getenv("VLLM_MISTRAL5_LOOP_INPUT_GATE", "knowin").strip().lower()
        )
        if input_gate_mode not in ("knowin", "rms_skip"):
            input_gate_mode = "knowin"
        cross_pass_mode = (
            os.getenv("VLLM_MISTRAL5_LOOP_CROSS_PASS", "loop_res").strip().lower()
        )
        if cross_pass_mode not in ("loop_res", "depth_attn"):
            cross_pass_mode = "loop_res"
        raw_cp_layers = os.getenv("VLLM_MISTRAL5_LOOP_CROSS_PASS_LAYERS", "").strip()
        cp_layers: tuple[int, ...]
        if raw_cp_layers:
            parsed = []
            for tok in raw_cp_layers.split(","):
                tok = tok.strip()
                if tok:
                    try:
                        li = int(tok)
                        if start <= li < end:
                            parsed.append(li)
                    except ValueError:
                        pass
            cp_layers = tuple(sorted(set(parsed)))
        elif cross_pass_mode == "depth_attn":
            # Default SparseMQA layers inside L16..L25 on 40L Mistral-5-Nano
            # are L17 and L22 (4:1 pattern, SparseMQA at idx % 5 == 2).
            cp_layers = tuple(i for i in range(start, end) if i % 5 == 2) or (mid,)
        else:
            cp_layers = (mid,)
        loop_cd_omega = max(
            0.0, min(1.0, _env_float("VLLM_MISTRAL5_LOOP_CD_OMEGA", 0.0))
        )
        raw_loop_names = os.getenv("VLLM_MISTRAL5_LOOP_MODEL_NAMES", "").strip()
        loop_model_names = tuple(
            name.strip() for name in raw_loop_names.split(",") if name.strip()
        )
        mtp_bridge_rank = max(0, _env_int("VLLM_MISTRAL5_LOOP_MTP_BRIDGE_RANK", 0))
        dloop_tau = max(0.0, min(1.0, _env_float("VLLM_MISTRAL5_LOOP_DLOOP_TAU", 0.0)))
        # P2-1: `VAULT0_ONLY=1` implies `allow_vault` so the narrow knob
        # works alone; `cache._loop_pass2_gpu0_only` (computed from
        # `not moe_spec_allow_vault` at arm time) then consistently drops
        # the GPU0-only residency guarantee, since Vault0 traffic is now
        # part of the Pass-2 spec.
        moe_spec_vault0_only = _env_flag("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT0_ONLY", "0")
        moe_spec_allow_vault = (
            _env_flag("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT", "0") or moe_spec_vault0_only
        )
        return cls(
            enabled=True,
            mode=mode,
            start_layer=start,
            end_layer=end,
            midpoint_layer=mid,
            num_passes=max(2, _env_int("VLLM_MISTRAL5_LOOP_PASSES", 2)),
            decode_only=_env_flag("VLLM_MISTRAL5_LOOP_DECODE_ONLY", "1"),
            max_decode_tokens=max(1, _env_int("VLLM_MISTRAL5_LOOP_MAX_TOKENS", 8)),
            rys_alpha=rys_alpha,
            input_gate_rank=max(8, _env_int("VLLM_MISTRAL5_LOOP_GATE_RANK", 136)),
            adapter_rank=max(0, _env_int("VLLM_MISTRAL5_LOOP_ADAPTER_RANK", 128)),
            router_bias_enabled=_env_flag("VLLM_MISTRAL5_LOOP_ROUTER_BIAS", "1"),
            conditional=_env_flag("VLLM_MISTRAL5_LOOP_CONDITIONAL", "0"),
            halt_threshold=halt_thresh,
            halt_threshold_off=halt_thresh_off,
            min_loop_rounds=max(0, _env_int("VLLM_MISTRAL5_LOOP_MIN_ROUNDS", 2)),
            reuse_topk=_env_flag("VLLM_MISTRAL5_LOOP_REUSE_TOPK", "1"),
            moe_spec_gpu_only=_env_flag("VLLM_MISTRAL5_LOOP_MOE_SPEC", "1"),
            moe_spec_allow_vault=moe_spec_allow_vault,
            moe_spec_vault0_only=moe_spec_vault0_only,
            pass2_top_k=p2_topk_raw if p2_topk_raw > 0 else None,
            weights_path=os.getenv("VLLM_MISTRAL5_LOOP_WEIGHTS", "").strip(),
            think_only=_env_flag("VLLM_MISTRAL5_LOOP_THINK_ONLY", "0"),
            think_start_token_id=_env_int("VLLM_MISTRAL5_LOOP_THINK_START_ID", 34),
            think_end_token_id=_env_int("VLLM_MISTRAL5_LOOP_THINK_END_ID", 35),
            halt_mode=halt_mode,
            loop_cd_omega=loop_cd_omega,
            input_gate_mode=input_gate_mode,
            cross_pass_mode=cross_pass_mode,
            cross_pass_layers=cp_layers,
            skip_gdp=_env_flag("VLLM_MISTRAL5_LOOP_SKIP_GDP", "0"),
            skip_shared_pass2=_env_flag("VLLM_MISTRAL5_LOOP_SKIP_SHARED_PASS2", "0"),
            pass2_compact_k=max(0, _env_int("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_K", 0)),
            pass2_compact_window=max(
                0, _env_int("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_WINDOW", 0)
            ),
            pass2_compact_gate=_env_flag("VLLM_MISTRAL5_LOOP_PASS2_COMPACT_GATE", "1"),
            attn_lora_rank=max(0, _env_int("VLLM_MISTRAL5_LOOP_ATTN_LORA_RANK", 0)),
            loop_model_names=loop_model_names,
            mtp_bridge_rank=mtp_bridge_rank,
            dloop_tau=dloop_tau,
        )


def _tp_world_size() -> int:
    """Lazily-resolved TP world size; `1` when vLLM distributed is not
    initialized (e.g. CPU unit tests without a process group)."""
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
        return int(tp) if tp else 1
    except (ImportError, AssertionError):
        return 1


def _rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _rms_match_f32(
    x: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Scale `x` per-token/per-stream so its RMS matches `ref`."""
    xf = x.float()
    rf = ref.float()
    ref_rms = torch.sqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * (x_inv_rms * ref_rms)


# ---------------------------------------------------------------------------
# W8-7 S3: Triton-fused loop gate / mixer epilogues.
#
# The FP32 `WideRMSInputGate` / `WideDepthAttnResMixer` /
# `WideUpLoopOutputGate` chains launch ~102 tiny elementwise CUDA kernels
# per Pass-2 round on top of their 2 small GEMMs. The kernels below fuse the
# elementwise RMS-norm + RMS-matched interpolation + `tanh(g)` blend stages
# into 2 Triton launches per gate (the `w_down`/`w_up` GEMMs stay standard
# `F.linear`), cutting ~102 graph nodes down to ~15. They are FP32-accurate
# (<1e-4 vs the PyTorch reference), shape-static, host-sync-free (CUDA-graph
# capture safe), and strictly opt-out-able: `VLLM_MISTRAL5_LOOP_FUSED_GATES=0`
# (default ON on CUDA only), grad-enabled tracing (training) and
# `torch.compiler` traces always take the exact PyTorch path.
# ---------------------------------------------------------------------------

_FUSED_GATES_CACHE: bool | None = None


def _fused_gates_enabled() -> bool:
    """Cached check of `VLLM_MISTRAL5_LOOP_FUSED_GATES` (default ON on CUDA)."""
    global _FUSED_GATES_CACHE
    if _FUSED_GATES_CACHE is None:
        from vllm.platforms import current_platform

        on = os.getenv("VLLM_MISTRAL5_LOOP_FUSED_GATES", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        _FUSED_GATES_CACHE = bool(on and current_platform.is_cuda())
    return _FUSED_GATES_CACHE


def _loop_gate_fusable(d: int, *tensors: torch.Tensor) -> bool:
    """Runtime guards for the fused-gate fast path (inference decode only).

    `d` is the PER-STREAM hidden dim (total width // num_streams) — the
    dimension the Triton kernels actually see. All tensors must be
    contiguous 2D: the kernels address rows as `ptr + row * d`.
    """
    return (
        0 < d <= 16384
        and _fused_gates_enabled()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and all(
            t.is_cuda and t.dim() == 2 and t.is_contiguous() for t in tensors
        )
    )


@triton.jit
def _rms_input_gate_stage1_kernel(
    a_ptr: tl.tensor,
    s_ptr: tl.tensor,
    cat_ptr: tl.tensor,
    a_rms_ptr: tl.tensor,
    s_hat_ptr: tl.tensor,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    """Per (token, stream) row: `s_norm`, `a_norm` (packed `cat` layout),
    `a_rms` scalar and `s_hat = s_norm * a_rms`."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = row * D
    a = tl.load(a_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    a_ms = tl.sum(a * a, axis=0) / D
    s_ms = tl.sum(s * s, axis=0) / D
    a_norm = a * tl.rsqrt(a_ms + EPS)
    s_norm = s * tl.rsqrt(s_ms + EPS)
    tl.store(cat_ptr + row * (2 * D) + cols, s_norm, mask=mask)
    tl.store(cat_ptr + row * (2 * D) + D + cols, a_norm, mask=mask)
    a_rms = tl.sqrt(a_ms + EPS)
    tl.store(a_rms_ptr + row, a_rms)
    tl.store(s_hat_ptr + base + cols, s_norm * a_rms, mask=mask)


@triton.jit
def _rms_input_gate_stage2_kernel(
    a_ptr: tl.tensor,
    s_hat_ptr: tl.tensor,
    mix_ptr: tl.tensor,
    a_rms_ptr: tl.tensor,
    g_open_ptr: tl.tensor,
    g_mix_ptr: tl.tensor,
    out_ptr: tl.tensor,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    """`out = a + tanh(g_open) * (s_hat - a) + tanh(g_mix) * rmsnorm(mix) * a_rms`."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = row * D
    mix = tl.load(mix_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    mix_norm = mix * tl.rsqrt(tl.sum(mix * mix, axis=0) / D + EPS)
    a_rms = tl.load(a_rms_ptr + row).to(tl.float32)
    a = tl.load(a_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    s_hat = tl.load(s_hat_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    s_idx = row % R
    g_open = tl.load(g_open_ptr + s_idx).to(tl.float32)
    g_mix = tl.load(g_mix_ptr + s_idx).to(tl.float32)
    out = (
        a
        + (2.0 * tl.sigmoid(2.0 * g_open) - 1.0) * (s_hat - a)
        + (2.0 * tl.sigmoid(2.0 * g_mix) - 1.0) * (mix_norm * a_rms)
    )
    tl.store(out_ptr + base + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _mixer_stage1_kernel(
    h2_ptr: tl.tensor,
    h1_ptr: tl.tensor,
    h2n_ptr: tl.tensor,
    h1n_ptr: tl.tensor,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    """Per-row fp32 RMS norms of the Pass-2 / Pass-1 streams (GEMM inputs)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = row * D
    h2 = tl.load(h2_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    h1 = tl.load(h1_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    h2_n = h2 * tl.rsqrt(tl.sum(h2 * h2, axis=0) / D + EPS)
    h1_n = h1 * tl.rsqrt(tl.sum(h1 * h1, axis=0) / D + EPS)
    tl.store(h2n_ptr + base + cols, h2_n, mask=mask)
    tl.store(h1n_ptr + base + cols, h1_n, mask=mask)


@triton.jit
def _mixer_stage2_kernel(
    h2_ptr: tl.tensor,
    h1_ptr: tl.tensor,
    q_ptr: tl.tensor,
    k1_ptr: tl.tensor,
    k2_ptr: tl.tensor,
    g_attn_ptr: tl.tensor,
    out_ptr: tl.tensor,
    D: tl.constexpr,
    RANK: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_RK: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    """Convex depth-attention blend: `h2 + tanh(g_attn) * (blended - h2)` with
    `blended = (1 - w1) * h2 + w1 * rms_match(h1, h2)`,
    `w1 = sigmoid((q·k1 - q·k2) * scale)`."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    rcols = tl.arange(0, BLOCK_RK)
    rmask = rcols < RANK
    rbase = row * RANK
    q = tl.load(q_ptr + rbase + rcols, mask=rmask, other=0.0).to(tl.float32)
    k1 = tl.load(k1_ptr + rbase + rcols, mask=rmask, other=0.0).to(tl.float32)
    k2 = tl.load(k2_ptr + rbase + rcols, mask=rmask, other=0.0).to(tl.float32)
    s1 = tl.sum(q * k1, axis=0) * SCALE
    s2 = tl.sum(q * k2, axis=0) * SCALE
    w1 = tl.sigmoid(s1 - s2)
    base = row * D
    h2 = tl.load(h2_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    h1 = tl.load(h1_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    h2_ms = tl.sum(h2 * h2, axis=0) / D
    h1_inv = tl.rsqrt(tl.sum(h1 * h1, axis=0) / D + EPS)
    h1_hat = h1 * (h1_inv * tl.sqrt(h2_ms + EPS))
    blended = (1.0 - w1) * h2 + w1 * h1_hat
    g_attn = tl.load(g_attn_ptr + row % R).to(tl.float32)
    out = h2 + (2.0 * tl.sigmoid(2.0 * g_attn) - 1.0) * (blended - h2)
    tl.store(out_ptr + base + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _out_gate_stage1_kernel(
    s1_ptr: tl.tensor,
    s2_ptr: tl.tensor,
    cat_ptr: tl.tensor,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    """Per-row RMS norms packed `[rms(s1), rms(s2)]` for the `w_down` GEMM."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = row * D
    s1 = tl.load(s1_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s2_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        cat_ptr + row * (2 * D) + cols,
        s1 * tl.rsqrt(tl.sum(s1 * s1, axis=0) / D + EPS),
        mask=mask,
    )
    tl.store(
        cat_ptr + row * (2 * D) + D + cols,
        s2 * tl.rsqrt(tl.sum(s2 * s2, axis=0) / D + EPS),
        mask=mask,
    )


@triton.jit
def _out_gate_stage2_kernel(
    s1_ptr: tl.tensor,
    s2_ptr: tl.tensor,
    g_ptr: tl.tensor,
    out_ptr: tl.tensor,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """`out = s1 + tanh(g) * (s2 - s1)` where `g` is the `w_up` GEMM output."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = row * D
    s1 = tl.load(s1_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s2_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    out = s1 + (2.0 * tl.sigmoid(2.0 * g) - 1.0) * (s2 - s1)
    tl.store(out_ptr + base + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def _gate_launch_dims(total_rows: int, block: int) -> tuple[int, int]:
    num_warps = min(max(block // 256, 4), 16)
    return num_warps, max(total_rows, 1)


def _fused_rms_input_gate(
    gate: WideRMSInputGate,
    a_streams: torch.Tensor,
    s_streams: torch.Tensor,
    num_streams: int,
) -> torch.Tensor:
    t = a_streams.shape[0]
    if t == 0:
        # Never launch a grid on empty 0-row buffers.
        return torch.empty_like(a_streams)
    d = a_streams.shape[-1] // num_streams
    rows = t * num_streams
    block_d = triton.next_power_of_2(d)
    num_warps, grid = _gate_launch_dims(rows, block_d)
    dev = a_streams.device
    cat_buf = torch.empty(rows, 2 * d, dtype=torch.float32, device=dev)
    a_rms_buf = torch.empty(rows, dtype=torch.float32, device=dev)
    s_hat_buf = torch.empty(rows, d, dtype=torch.float32, device=dev)
    _rms_input_gate_stage1_kernel[(grid,)](
        a_streams,
        s_streams,
        cat_buf,
        a_rms_buf,
        s_hat_buf,
        D=d,
        R=num_streams,
        BLOCK_D=block_d,
        EPS=1e-6,
        num_warps=num_warps,
    )
    mix_raw = F.silu(F.linear(cat_buf, gate.w_down.weight, gate.w_down.bias))
    mix_raw = torch.mm(mix_raw, gate.w_up.weight.t())
    out = torch.empty_like(a_streams)
    _rms_input_gate_stage2_kernel[(grid,)](
        a_streams,
        s_hat_buf,
        mix_raw,
        a_rms_buf,
        gate.g_open,
        gate.g_mix,
        out,
        D=d,
        R=num_streams,
        BLOCK_D=block_d,
        EPS=1e-6,
        num_warps=num_warps,
    )
    return out


def _fused_depth_attn_mixer(
    mixer: WideDepthAttnResMixer,
    h_pass2_streams: torch.Tensor,
    h_pass1_streams: torch.Tensor,
    num_streams: int,
) -> torch.Tensor:
    t = h_pass2_streams.shape[0]
    if t == 0:
        return torch.empty_like(h_pass2_streams)
    d = h_pass2_streams.shape[-1] // num_streams
    rank = mixer.q_proj.out_features
    rows = t * num_streams
    block_d = triton.next_power_of_2(d)
    block_rk = triton.next_power_of_2(rank)
    num_warps, grid = _gate_launch_dims(rows, block_d)
    dev = h_pass2_streams.device
    h2n = torch.empty(rows, d, dtype=torch.float32, device=dev)
    h1n = torch.empty(rows, d, dtype=torch.float32, device=dev)
    _mixer_stage1_kernel[(grid,)](
        h_pass2_streams,
        h_pass1_streams,
        h2n,
        h1n,
        D=d,
        BLOCK_D=block_d,
        EPS=1e-6,
        num_warps=num_warps,
    )
    q = torch.mm(h2n, mixer.q_proj.weight.t())
    k1 = torch.mm(h1n, mixer.k_proj.weight.t())
    k2 = torch.mm(h2n, mixer.k_proj.weight.t())
    out = torch.empty_like(h_pass2_streams)
    _mixer_stage2_kernel[(grid,)](
        h_pass2_streams,
        h_pass1_streams,
        q,
        k1,
        k2,
        mixer.g_attn,
        out,
        D=d,
        RANK=rank,
        R=num_streams,
        BLOCK_D=block_d,
        BLOCK_RK=block_rk,
        SCALE=mixer.scale,
        EPS=1e-6,
        num_warps=num_warps,
    )
    return out


def _fused_up_loop_output_gate(
    gate: WideUpLoopOutputGate,
    s1_streams: torch.Tensor,
    s2_streams: torch.Tensor,
    num_streams: int,
) -> torch.Tensor:
    t = s1_streams.shape[0]
    if t == 0:
        return torch.empty_like(s1_streams)
    d = s1_streams.shape[-1] // num_streams
    rows = t * num_streams
    block_d = triton.next_power_of_2(d)
    num_warps, grid = _gate_launch_dims(rows, block_d)
    dev = s1_streams.device
    cat_buf = torch.empty(rows, 2 * d, dtype=torch.float32, device=dev)
    _out_gate_stage1_kernel[(grid,)](
        s1_streams,
        s2_streams,
        cat_buf,
        D=d,
        BLOCK_D=block_d,
        EPS=1e-6,
        num_warps=num_warps,
    )
    g = F.gelu(torch.mm(cat_buf, gate.w_down.weight.t()) + gate.w_down.bias)
    g = torch.mm(g, gate.w_up.weight.t())
    out = torch.empty_like(s1_streams)
    _out_gate_stage2_kernel[(grid,)](
        s1_streams,
        s2_streams,
        g,
        out,
        D=d,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


def compute_wide_stream_syndrome(
    exit_streams: torch.Tensor, num_streams: int, eps: float = 1e-8
) -> torch.Tensor:
    """Zero-parameter 3-stream Wide-Residual unit-vector divergence syndrome.

    Adapted from `rapid-mlx` (4-stream HC syndrome) to Mistral-5-Nano's 3-stream
    WideResidualConnection: returns per-token `s_3 in [0, 1]` where `0.0` is
    perfect consensus across all residual streams and `1.0` is maximal conflict
    (`3 * s_3` matches the `[0, 3]` scale). CUDA-graph safe, zero host sync.
    """
    xf = exit_streams.unflatten(-1, (num_streams, -1)).float()
    u = xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)
    mean_u = u.mean(dim=-2)
    return (1.0 - mean_u.pow(2).sum(dim=-1)).clamp(0.0, 1.0)


class WideMTPInputBridge(nn.Module):
    """W8-5 Feature B: low-rank FP32 `WideMTPInputBridge` (`r=32`, `<1M` params).

    Learns a residual delta on the MTP draft model's input hidden states,
    active only on Pass-2 rounds via a GPU scalar `active_flag`:

    - `w_up` is zero-initialized -> bit-exact Step-0 identity.
    - `active_flag` (shape `[1]`, GPU tensor) multiplies the delta so a
      SINGLE captured MTP CUDA graph stays 100% graph-safe on Pass 1
      (exact `0.0` delta) and Pass 2 (active) with NO second MTP graph.
    """

    def __init__(self, hidden_size: int, rank: int = 32) -> None:
        super().__init__()
        self.w_down = nn.Linear(hidden_size, rank, bias=True, dtype=torch.float32)
        self.w_up = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_down.bias)
        nn.init.zeros_(self.w_up.weight)

    def forward(
        self, hidden_states: torch.Tensor, active_flag: torch.Tensor | None = None
    ) -> torch.Tensor:
        delta = self.w_up(F.silu(self.w_down(_rms_norm_f32(hidden_states))))
        if active_flag is not None:
            delta = delta * active_flag.to(delta.dtype)
        return (hidden_states.float() + delta).to(hidden_states.dtype)


class WideRMSInputGate(nn.Module):
    """W8-5 full-rank per-stream RMS-matched skip-interpolation InputGate.

    Fixes `WideKnowinInputGate`'s bottleneck and zero-x-zero step-0 saddle point
    (`Loop4-HC v3.0` + `sliderforthewin`): `w_up` is initialized non-zero while
    ONLY scalar per-stream gates `g_open` and `g_mix` start at `0.0`, giving
    bit-exact step-0 identity (`out == a`) AND non-zero step-0 gradients.
    """

    def __init__(
        self, hidden_size: int, num_streams: int = 3, rank: int = 136
    ) -> None:
        super().__init__()
        self.w_down = nn.Linear(2 * hidden_size, rank, bias=True, dtype=torch.float32)
        self.w_up = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_down.bias)
        nn.init.normal_(self.w_up.weight, std=1.0 / (rank**0.5))
        self.g_open = nn.Parameter(torch.zeros(1, num_streams, 1, dtype=torch.float32))
        self.g_mix = nn.Parameter(torch.zeros(1, num_streams, 1, dtype=torch.float32))

    def forward(
        self, a_streams: torch.Tensor, s_streams: torch.Tensor, num_streams: int
    ) -> torch.Tensor:
        total_d = a_streams.shape[-1]
        if (
            total_d % num_streams == 0
            # W8-7 P1-8: fusable check uses the PER-STREAM dim (e.g. R=3,
            # D=5632 is fusable even when the packed width 16832 is not).
            and _loop_gate_fusable(total_d // num_streams, a_streams, s_streams)
        ):
            # W8-7 S3: fused Triton epilogues (2 kernels + the 2 GEMMs).
            return _fused_rms_input_gate(self, a_streams, s_streams, num_streams)
        orig_dtype = a_streams.dtype
        a = a_streams.unflatten(-1, (num_streams, -1)).float()
        s = s_streams.unflatten(-1, (num_streams, -1)).float()
        a_norm = _rms_norm_f32(a)
        s_norm = _rms_norm_f32(s)
        a_rms = torch.sqrt(a.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        s_hat = s_norm * a_rms
        mix_raw = self.w_up(F.silu(self.w_down(torch.cat([s_norm, a_norm], dim=-1))))
        mix_hat = _rms_norm_f32(mix_raw) * a_rms
        out = (
            a
            + torch.tanh(self.g_open) * (s_hat - a)
            + torch.tanh(self.g_mix) * mix_hat
        )
        return out.flatten(-2).to(orig_dtype)


class WideDepthAttnResMixer(nn.Module):
    """W8-5 convex per-stream Depth-AttnRes cross-pass mixer (`Loop4-HC v3.0`).

    Combines Pass-2 and Pass-1 wide residual streams at SparseMQA layers
    (`L17`, `L22`) using convex attention weights + RMS-matched residual
    interpolation gated by zero-initialized `g_attn` (bit-exact step-0 identity,
    non-zero step-0 gradient, zero norm blowup).
    """

    def __init__(
        self, hidden_size: int, num_streams: int = 3, rank: int = 64
    ) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
        nn.init.normal_(self.q_proj.weight, std=1.0 / (hidden_size**0.5))
        nn.init.normal_(self.k_proj.weight, std=1.0 / (hidden_size**0.5))
        self.scale = 1.0 / (rank**0.5)
        self.g_attn = nn.Parameter(torch.zeros(1, num_streams, 1, dtype=torch.float32))

    def forward(
        self,
        h_pass2_streams: torch.Tensor,
        h_pass1_streams: torch.Tensor,
        num_streams: int,
    ) -> torch.Tensor:
        total_d = h_pass2_streams.shape[-1]
        if (
            total_d % num_streams == 0
            and _loop_gate_fusable(
                total_d // num_streams, h_pass2_streams, h_pass1_streams
            )
        ):
            # W8-7 S3: fused Triton epilogues (2 kernels + the 3 GEMMs).
            return _fused_depth_attn_mixer(
                self, h_pass2_streams, h_pass1_streams, num_streams
            )
        orig_dtype = h_pass2_streams.dtype
        h2 = h_pass2_streams.unflatten(-1, (num_streams, -1)).float()
        h1 = h_pass1_streams.unflatten(-1, (num_streams, -1)).float()
        h2_n = _rms_norm_f32(h2)
        h1_n = _rms_norm_f32(h1)
        q = self.q_proj(h2_n)  # [T, R, rank]
        k1 = self.k_proj(h1_n)
        k2 = self.k_proj(h2_n)
        # Convex 2-way softmax attention weight on Pass-1 vs Pass-2 per stream.
        s1 = (q * k1).sum(dim=-1, keepdim=True) * self.scale
        s2 = (q * k2).sum(dim=-1, keepdim=True) * self.scale
        w1 = torch.sigmoid(s1 - s2)
        h1_hat = _rms_match_f32(h1, h2)
        blended = (1.0 - w1) * h2 + w1 * h1_hat
        out = h2 + torch.tanh(self.g_attn) * (blended - h2)
        return out.flatten(-2).to(orig_dtype)


class WideKnowinInputGate(nn.Module):
    """Per-stream FP32 bounded-tanh Knowin AI InputGate over wide residuals.

    Maps `(a_t, s_1)` per residual stream (`[T, R, D]`) into a bounded
    `[-eta, +eta]` perturbation added to `a_t`. `w_up` is zero-initialized so
    step-0 output is bit-exact `a_t` (zero perturbation).
    """

    def __init__(self, hidden_size: int, rank: int = 136, eta: float = 0.40) -> None:
        super().__init__()
        self.eta = float(eta)
        self.w_down = nn.Linear(2 * hidden_size, rank, bias=True, dtype=torch.float32)
        self.w_up = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_down.bias)
        nn.init.zeros_(self.w_up.weight)

    def forward(
        self, a_streams: torch.Tensor, s_streams: torch.Tensor, num_streams: int
    ) -> torch.Tensor:
        orig_dtype = a_streams.dtype
        a = a_streams.unflatten(-1, (num_streams, -1))
        s = s_streams.unflatten(-1, (num_streams, -1))
        inp = torch.cat([_rms_norm_f32(a), _rms_norm_f32(s)], dim=-1)
        h = torch.tanh(self.w_down(inp))
        delta = self.eta * torch.tanh(self.w_up(h))
        return (a.float() + delta).flatten(-2).to(orig_dtype)


class WideLoopResBridge(nn.Module):
    """Cycle-boundary `W=1` LoopRes cross-pass bridge (`L20 -> L21`).

    Zero-initialized `w_up` guarantees exact step-0 identity (`0.0` delta).
    """

    def __init__(self, hidden_size: int, rank: int = 64) -> None:
        super().__init__()
        self.w_down = nn.Linear(2 * hidden_size, rank, bias=True, dtype=torch.float32)
        self.w_up = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_down.bias)
        nn.init.zeros_(self.w_up.weight)

    def forward(
        self,
        h_pass2_streams: torch.Tensor,
        h_pass1_mid_streams: torch.Tensor,
        num_streams: int,
    ) -> torch.Tensor:
        orig_dtype = h_pass2_streams.dtype
        h2 = h_pass2_streams.unflatten(-1, (num_streams, -1))
        h1 = h_pass1_mid_streams.unflatten(-1, (num_streams, -1))
        inp = torch.cat([_rms_norm_f32(h2), _rms_norm_f32(h1)], dim=-1)
        delta = self.w_up(F.silu(self.w_down(inp)))
        return (h2.float() + delta).flatten(-2).to(orig_dtype)


class WideUpLoopOutputGate(nn.Module):
    """Zero-initialized output residual merger (`s_1 + gate * (s_2 - s_1)`).

    `w_up` is zero-initialized so at step 0 the merged residual is bit-exact
    equal to Pass 1 (`s_1`), ensuring exact Pass-1 preservation.
    """

    def __init__(self, hidden_size: int, rank: int = 64) -> None:
        super().__init__()
        self.w_down = nn.Linear(2 * hidden_size, rank, bias=True, dtype=torch.float32)
        self.w_up = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_down.bias)
        nn.init.zeros_(self.w_up.weight)

    def forward(
        self, s1_streams: torch.Tensor, s2_streams: torch.Tensor, num_streams: int
    ) -> torch.Tensor:
        total_d = s1_streams.shape[-1]
        if (
            total_d % num_streams == 0
            and _loop_gate_fusable(total_d // num_streams, s1_streams, s2_streams)
        ):
            # W8-7 S3: fused Triton epilogues (2 kernels + the 2 GEMMs).
            return _fused_up_loop_output_gate(
                self, s1_streams, s2_streams, num_streams
            )
        orig_dtype = s1_streams.dtype
        s1 = s1_streams.unflatten(-1, (num_streams, -1))
        s2 = s2_streams.unflatten(-1, (num_streams, -1))
        inp = torch.cat([_rms_norm_f32(s1), _rms_norm_f32(s2)], dim=-1)
        g = torch.tanh(self.w_up(F.gelu(self.w_down(inp))))
        out = s1.float() + g * (s2.float() - s1.float())
        return out.flatten(-2).to(orig_dtype)


class WidePass2LayerAdapter(nn.Module):
    """Per-layer Pass-2-only LOOM low-rank residual adapter over wide streams.

    Zero-initialized `w_up` ensures step-0 output is bit-exact `h_streams`.
    """

    def __init__(self, hidden_size: int, rank: int = 128) -> None:
        super().__init__()
        self.w_down = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
        self.w_up = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_up.weight)

    def forward(self, h_streams: torch.Tensor, num_streams: int) -> torch.Tensor:
        orig_dtype = h_streams.dtype
        h = h_streams.unflatten(-1, (num_streams, -1))
        delta = self.w_up(F.silu(self.w_down(_rms_norm_f32(h))))
        return (h.float() + delta).flatten(-2).to(orig_dtype)


class Pass2LinearLoRA(nn.Module):
    """W8-5 Stage-2 `Foil` Pass-2-only sparse linear LoRA (arXiv:2609.35751).

    Standard low-rank linear residual (`y = x + w_up(w_down(x))`, no
    activation) applied to SparseMQA `Q` & `O` projections on Core layers
    ONLY during Pass 2 (Pass 1 cost: two `None` attribute checks = 0.0 ms).
    `w_up` is zero-initialized so Step-0 output is bit-exact identity.
    FP32 weights, CUDA-graph safe (static shapes, no host sync).
    """

    def __init__(self, in_features: int, out_features: int, rank: int) -> None:
        super().__init__()
        self.w_down = nn.Linear(
            in_features, rank, bias=False, dtype=torch.float32
        )
        self.w_up = nn.Linear(rank, out_features, bias=False, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=1.0 / (in_features**0.5))
        nn.init.zeros_(self.w_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_up(self.w_down(x.float())).to(x.dtype)


class WideLearnedHaltingRouter(nn.Module):
    """Lightweight `<0.2M`-param FP32 per-token halting router."""

    def __init__(self, hidden_size: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_dim, bias=True, dtype=torch.float32)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=True, dtype=torch.float32)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        # Negative bias -> conservative default halt prob until trained.
        nn.init.constant_(self.fc2.bias, -2.0)

    def forward(self, s1_streams: torch.Tensor, num_streams: int) -> torch.Tensor:
        # Mean across wide streams -> [T, D] -> [T] trigger probability in (0, 1).
        h = s1_streams.unflatten(-1, (num_streams, -1)).mean(dim=-2)
        return torch.sigmoid(self.fc2(F.gelu(self.fc1(_rms_norm_f32(h))))).squeeze(-1)


class Mistral5LoopCoreController(nn.Module):
    """Runtime controller executing state-safe Pass-2 Core looping on ML5."""

    def __init__(
        self,
        cfg: LoopCoreConfig,
        hidden_size: int,
        num_residual_streams: int,
        device: torch.device | str | None = None,
        num_experts: int = 512,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.start_layer = cfg.start_layer
        self.end_layer = cfg.end_layer
        self.midpoint_layer = cfg.midpoint_layer
        self.hidden_size = hidden_size
        self.num_residual_streams = num_residual_streams
        self.num_experts = max(1, int(num_experts))

        if cfg.input_gate_mode == "rms_skip":
            self.input_gate: nn.Module = WideRMSInputGate(
                hidden_size,
                num_streams=num_residual_streams,
                rank=cfg.input_gate_rank,
            )
        else:
            self.input_gate = WideKnowinInputGate(
                hidden_size, rank=cfg.input_gate_rank, eta=cfg.input_gate_eta
            )
        self.cross_pass_layers: tuple[int, ...] = (
            cfg.cross_pass_layers
            if cfg.cross_pass_layers
            else (
                tuple(i for i in range(cfg.start_layer, cfg.end_layer) if i % 5 == 2)
                or (cfg.midpoint_layer,)
                if cfg.cross_pass_mode == "depth_attn"
                else (cfg.midpoint_layer,)
            )
        )
        self.capture_layer_indices: frozenset[int] = frozenset(self.cross_pass_layers)
        if cfg.cross_pass_mode == "depth_attn":
            self.loop_res: nn.Module | None = None
            self.depth_attn_mixers = nn.ModuleDict(
                {
                    str(idx): WideDepthAttnResMixer(
                        hidden_size,
                        num_streams=num_residual_streams,
                        rank=cfg.loop_res_rank,
                    )
                    for idx in self.cross_pass_layers
                }
            )
        else:
            self.loop_res = WideLoopResBridge(hidden_size, rank=cfg.loop_res_rank)
            self.depth_attn_mixers = nn.ModuleDict()
        self.output_gate = WideUpLoopOutputGate(
            hidden_size, rank=cfg.output_gate_rank
        )
        self.layer_adapters = nn.ModuleDict(
            {
                str(idx): WidePass2LayerAdapter(hidden_size, rank=cfg.adapter_rank)
                for idx in range(cfg.start_layer, cfg.end_layer)
            }
            if cfg.adapter_rank > 0
            else {}
        )
        self.router_biases = nn.ParameterDict()
        # W8-5 Stage-2 `Foil` Pass-2-only SparseMQA Q/O LoRAs, keyed "17",
        # "22", ... exactly like `router_biases`. Populated lazily in
        # `attach_layers` / `register_attn_loras`.
        self.attn_q_loras: nn.ModuleDict = nn.ModuleDict()
        self.attn_o_loras: nn.ModuleDict = nn.ModuleDict()
        self.halting_router = WideLearnedHaltingRouter(
            hidden_size, hidden_dim=cfg.halting_hidden
        )
        # W8-5 Feature B: `WideMTPInputBridge` (`r=32`, `<1M` FP32 params).
        # Saved/loaded automatically by `save_adapters`/`load_adapters`; the
        # zero-init `w_up` keeps the Step-0 draft bit-exact.
        self.mtp_bridge: WideMTPInputBridge | None = None
        if cfg.mtp_bridge_rank > 0:
            self.mtp_bridge = WideMTPInputBridge(
                hidden_size, rank=cfg.mtp_bridge_rank
            )
        if device is not None:
            self.to(device)

        # Saved per-layer Pass-1 topk indices for Core SparseMQA layers.
        self._saved_topk: dict[int, torch.Tensor] = {}
        # 2-graph conditional dispatch override ("pass1" | "pass2" | None).
        self._force_pass2_mode: str | None = None
        # Async non-blocking 4-byte D2H halting state serialized on cur_s
        # (zero cross-stream race, zero host sync).
        param_dev = next(self.parameters()).device
        self._halt_prob_gpu = torch.zeros(1, dtype=torch.float32, device=param_dev)
        self._is_cuda_cond = cfg.conditional and param_dev.type == "cuda"
        if self._is_cuda_cond:
            self._halt_prob_cpu = torch.zeros(
                1, dtype=torch.float32, device="cpu", pin_memory=True
            )
            self._halt_d2h_event: torch.cuda.Event | None = torch.cuda.Event()
        else:
            self._halt_prob_cpu = torch.zeros(
                1, dtype=torch.float32, device="cpu"
            )
            self._halt_d2h_event = None
        self._halt_d2h_pending: bool = False
        self._cond_active: bool = False
        self._cond_sticky_left: int = 0
        self._last_halt_prob: float = 0.0
        # [THINK]-only phase gating state (CPU-only, zero GPU sync).
        self._req_in_think: dict[str, bool] = {}
        self._think_phase_active: bool = not cfg.think_only
        # W8-5 Feature A: per-request loop opt-in state (CPU-only bookkeeping;
        # `_req_loop_active` gates Pass 2 for the WHOLE batch).
        self._req_loop_enabled: dict[str, bool] = {}
        self._req_loop_active: bool = not cfg.per_request_opt_in
        # W8-7: AutoThink convergence coupling — set once per round by the
        # model runner (`set_autothink_gate`). When True, AutoThink is about
        # to close `[/THINK]` (budget reached / early-exit armed) and Pass 2
        # is suppressed for that round (`decide_next_pass2` / eager `run_pass2`).
        self._autothink_suppress: bool = False
        self._last_replay_was_pass2: bool = False
        # W8-5 Feature B: last async MTP step-0 confidence (`DLoop` dispatch).
        self._last_mtp_conf: float = 1.0
        # W8-5 Feature B: non-persistent GPU scalar gating the MTP bridge
        # delta (0.0 = Pass 1 -> exact 0.0 delta; 1.0 = Pass 2 -> active).
        # 100% CUDA-graph safe inside a single MTP graph, zero host sync.
        if self.mtp_bridge is not None:
            self.register_buffer(
                "_mtp_bridge_flag",
                torch.zeros(1, dtype=torch.float32, device=param_dev),
                persistent=False,
            )
        else:
            self._mtp_bridge_flag = None
        # Counters for live telemetry / diagnostics.
        self.total_decode_calls: int = 0
        self.total_pass2_runs: int = 0

        if cfg.weights_path:
            self.load_adapters(cfg.weights_path)

        logger.info(
            "Mistral5LoopCoreController enabled: mode=%s core=L%d..L%d "
            "(cp=%s/%s) input_gate=%s passes=%d decode_only=%s moe_spec=%s "
            "pass2_topk=%s reuse_topk=%s conditional=%s halt_mode=%s "
            "think_only=%s cd_omega=%.2f adapter_rank=%d router_bias=%s "
            "skip_gdp=%s compact_k=%d compact_win=%d compact_gate=%s attn_lora=%d "
            "loop_models=%s mtp_bridge_rank=%d dloop_tau=%.2f "
            "moe_spec_vault0_only=%s skip_shared_pass2=%s",
            cfg.mode,
            cfg.start_layer,
            cfg.end_layer - 1,
            cfg.cross_pass_mode,
            list(self.cross_pass_layers),
            cfg.input_gate_mode,
            cfg.num_passes,
            cfg.decode_only,
            cfg.moe_spec_gpu_only,
            cfg.pass2_top_k,
            cfg.reuse_topk,
            cfg.conditional,
            cfg.halt_mode,
            cfg.think_only,
            cfg.loop_cd_omega,
            cfg.adapter_rank,
            cfg.router_bias_enabled,
            cfg.skip_gdp,
            cfg.pass2_compact_k,
            cfg.pass2_compact_window,
            cfg.pass2_compact_gate,
            cfg.attn_lora_rank,
            list(cfg.loop_model_names),
            cfg.mtp_bridge_rank,
            cfg.dloop_tau,
            cfg.moe_spec_vault0_only,
            cfg.skip_shared_pass2,
        )

    def load_adapters(self, path: str) -> None:
        from safetensors.torch import load_file

        state = load_file(path, device=str(next(self.parameters()).device))
        missing, unexpected = self.load_state_dict(state, strict=False)
        logger.info(
            "Loaded loop_core adapters from %s (missing=%d, unexpected=%d)",
            path,
            len(missing),
            len(unexpected),
        )

    def save_adapters(self, path: str) -> None:
        from safetensors.torch import save_file

        save_file({k: v.detach().cpu() for k, v in self.state_dict().items()}, path)

    def should_loop_batch(self, num_tokens: int) -> bool:
        if not self.cfg.enabled:
            return False
        return not (self.cfg.decode_only and num_tokens > self.cfg.max_decode_tokens)

    def preallocate_buffers(self, layers: nn.ModuleList) -> None:
        """Eagerly allocate persistent Pass-1 topk buffers & Pass-2 router
        biases outside CUDA graph pools."""
        param_dev = next(self.parameters()).device
        if self.cfg.router_bias_enabled:
            for idx in range(self.start_layer, self.end_layer):
                mlp = getattr(layers[idx], "mlp", None)
                if mlp is not None and hasattr(mlp, "experts"):
                    key = str(idx)
                    if key not in self.router_biases:
                        n_exp = getattr(
                            getattr(mlp, "gate", None),
                            "out_features",
                            self.num_experts,
                        )
                        if not isinstance(n_exp, int) or n_exp <= 0:
                            n_exp = self.num_experts
                        self.router_biases[key] = nn.Parameter(
                            torch.zeros(
                                n_exp, dtype=torch.float32, device=param_dev
                            )
                        )
            if self.cfg.weights_path:
                # Re-apply checkpoint now that router_biases are registered.
                self.load_adapters(self.cfg.weights_path)
        if not self.cfg.reuse_topk:
            return
        for idx in range(self.start_layer, self.end_layer):
            attn = getattr(layers[idx], "self_attn", None)
            if (
                attn is not None
                and hasattr(attn, "attn")
                and hasattr(attn, "indexer")
                and not getattr(attn, "skip_topk", False)
            ):
                topk_buf = getattr(attn.attn, "topk_indices_buffer", None)
                if topk_buf is not None:
                    cap = (
                        self.cfg.max_decode_tokens
                        if self.cfg.decode_only
                        else topk_buf.shape[0]
                    )
                    self._saved_topk[idx] = torch.empty(
                        (cap, topk_buf.shape[1]),
                        dtype=topk_buf.dtype,
                        device=topk_buf.device,
                    )

    def register_attn_loras(
        self, layer_specs: dict[int, tuple[int, int, int]]
    ) -> None:
        """Register Pass-2 SparseMQA Q/O LoRAs without constructing full vLLM
        layers (offline trainer path).

        `layer_specs` maps Core layer index -> `(in_dim, q_dim, o_in_dim)`;
        registration keys (`"17"`, `"22"`, ...) match `attach_layers` 100%.
        """
        if self.cfg.attn_lora_rank <= 0 or not layer_specs:
            return
        param_dev = next(self.parameters()).device
        registered_new = False
        for idx, (in_dim, q_dim, o_in_dim) in sorted(layer_specs.items()):
            key = str(idx)
            if key not in self.attn_q_loras:
                self.attn_q_loras[key] = Pass2LinearLoRA(
                    in_dim, q_dim, self.cfg.attn_lora_rank
                ).to(param_dev)
                registered_new = True
            if key not in self.attn_o_loras:
                self.attn_o_loras[key] = Pass2LinearLoRA(
                    o_in_dim, in_dim, self.cfg.attn_lora_rank
                ).to(param_dev)
                registered_new = True
        if registered_new and self.cfg.weights_path:
            self.load_adapters(self.cfg.weights_path)

    def attach_layers(self, layers: nn.ModuleList) -> None:
        """Lazily register `Foil` Pass-2-only SparseMQA Q/O LoRAs on Core
        SparseMQA layers (GDP layers are skipped entirely).

        Q-LoRA: `hidden_size -> rank -> q_size` (matches the normed BF16
        attention input). O-LoRA: `num_heads * v_head_dim -> rank ->
        hidden_size` (matches the concatenated attention output).
        """
        if self.cfg.attn_lora_rank > 0 and _tp_world_size() > 1:
            # Fail loud: the Q-LoRA runs on the full hidden_size input and the
            # O-LoRA on the pre-all-reduce concatenated attention output, so
            # both assume unsharded tensors. On TP > 1 ranks would silently
            # diverge and the TP-sharded checkpoint would mismatch.
            raise ValueError(
                "VLLM_MISTRAL5_LOOP_ATTN_LORA_RANK > 0 currently requires TP=1"
            )
        if self.cfg.attn_lora_rank <= 0:
            return
        param_dev = next(self.parameters()).device
        registered_new = False
        for idx in range(self.start_layer, self.end_layer):
            attn = getattr(layers[idx], "self_attn", None)
            # SparseMQA-only: GDP layers have no `.attn`/`.q_size`/`.o_proj`.
            if not (
                attn is not None
                and hasattr(attn, "attn")
                and hasattr(attn, "q_size")
                and hasattr(attn, "o_proj")
            ):
                continue
            key = str(idx)
            in_dim = self.hidden_size
            q_dim = int(attn.q_size)
            o_in_dim = int(
                getattr(attn, "num_heads", 16) * getattr(attn, "v_head_dim", 256)
            )
            if key not in self.attn_q_loras:
                self.attn_q_loras[key] = Pass2LinearLoRA(
                    in_dim, q_dim, self.cfg.attn_lora_rank
                ).to(param_dev)
                registered_new = True
            if key not in self.attn_o_loras:
                self.attn_o_loras[key] = Pass2LinearLoRA(
                    o_in_dim, in_dim, self.cfg.attn_lora_rank
                ).to(param_dev)
                registered_new = True
        if registered_new and self.cfg.weights_path:
            self.load_adapters(self.cfg.weights_path)

    def _compute_halt_score(self, exit_streams: torch.Tensor) -> torch.Tensor:
        """Compute per-token halt trigger score in `[0, 1]` per `halt_mode`."""
        mode = self.cfg.halt_mode
        if mode == "syndrome":
            return compute_wide_stream_syndrome(
                exit_streams, self.num_residual_streams
            )
        learned = self.halting_router(exit_streams, self.num_residual_streams)
        if mode == "hybrid":
            syn = compute_wide_stream_syndrome(
                exit_streams, self.num_residual_streams
            )
            return 0.5 * (learned + syn)
        return learned

    def record_halt_prob(self, exit_streams: torch.Tensor) -> None:
        """CUDA-graph-safe halting score evaluation into `_halt_prob_gpu`."""
        p_max = self._compute_halt_score(exit_streams).max()
        self._halt_prob_gpu.copy_(p_max.reshape(1))

    def observe_mtp_confidence(self, conf: float) -> None:
        """`DLoop`: store the latest async MTP step-0 confidence in `[0, 1]`."""
        self._last_mtp_conf = max(0.0, min(1.0, float(conf)))

    def set_autothink_gate(self, suppress: bool) -> None:
        """W8-7: record the AutoThink convergence gate for this round.

        Pure CPU bookkeeping (one bool store) — zero GPU ops, zero syncs,
        no-op overhead when AutoThink is disabled (the model runner never
        calls it without an active controller).
        """
        self._autothink_suppress = bool(suppress)

    def set_mtp_bridge_active(self, active: bool) -> None:
        """Update the CUDA-graph-safe GPU scalar bridge flag.

        No-op when the bridge is disabled; never mutates the flag inside a
        CUDA-graph capture stream (host-side `fill_` only runs at eager /
        replay time — the captured graph reads whatever the persistent
        4-byte buffer holds when it is replayed).
        """
        if self.mtp_bridge is None or self._mtp_bridge_flag is None:
            return
        if (
            self._mtp_bridge_flag.is_cuda
            and torch.cuda.is_current_stream_capturing()
        ):
            return
        self._mtp_bridge_flag.fill_(1.0 if active else 0.0)

    def attach_mtp_model(self, mtp_model: nn.Module | None) -> None:
        """Attach the bridge + flag onto `Mistral5MTPModel` (idempotent)."""
        if self.mtp_bridge is None or mtp_model is None:
            return
        inner = getattr(mtp_model, "model", None)
        if inner is None:
            return
        # Idempotent on BOTH attributes: a re-attach after `ctrl` moved or
        # `_mtp_bridge_flag` was (re)allocated must refresh the flag ref.
        if (
            getattr(inner, "_loop_mtp_bridge", None) is self.mtp_bridge
            and getattr(inner, "_loop_mtp_bridge_flag", None)
            is self._mtp_bridge_flag
        ):
            return
        # `object.__setattr__` keeps the bridge OUT of `inner._modules` so it
        # never shows up in `named_modules()` / `named_parameters()` /
        # `state_dict()` (non-owning, shared-with-controller reference).
        object.__setattr__(inner, "_loop_mtp_bridge", self.mtp_bridge)
        object.__setattr__(inner, "_loop_mtp_bridge_flag", self._mtp_bridge_flag)

    def init_new_req_think(
        self, req_id: str, prompt_token_ids: list[int] | Any
    ) -> None:
        """Initialize `[THINK]` phase state from a new request's prompt tokens."""
        if not self.cfg.think_only:
            return
        start_id = self.cfg.think_start_token_id
        end_id = self.cfg.think_end_token_id
        in_think = False
        if prompt_token_ids is not None:
            for tid in reversed(prompt_token_ids):
                if tid == end_id:
                    in_think = False
                    break
                if tid == start_id:
                    in_think = True
                    break
        self._req_in_think[req_id] = in_think

    def init_new_req(
        self,
        req_id: str,
        prompt_token_ids: list[int] | Any,
        extra_args: dict[str, Any] | None = None,
    ) -> None:
        """Track per-request loop opt-in + `[THINK]` init for a new request.

        Backward compatible: when `per_request_opt_in` is off (default) every
        request loops unless an explicit `loop_core_enabled=False` override
        is present in `extra_args`.
        """
        if self.cfg.per_request_opt_in:
            enabled = (
                bool(extra_args.get("loop_core_enabled", False))
                if isinstance(extra_args, dict)
                else False
            )
        else:
            enabled = (
                bool(extra_args.get("loop_core_enabled", True))
                if isinstance(extra_args, dict)
                else True
            )
        self._req_loop_enabled[req_id] = enabled
        self.init_new_req_think(req_id, prompt_token_ids)

    def observe_sampled_tokens(
        self, req_ids: list[str], sampled_token_ids: list[list[int]]
    ) -> None:
        """Update per-request `[THINK]` phase from verified CPU sampled tokens."""
        if not self.cfg.think_only:
            return
        start_id = self.cfg.think_start_token_id
        end_id = self.cfg.think_end_token_id
        for rid, tids in zip(req_ids, sampled_token_ids):
            state = self._req_in_think.get(rid, False)
            for tid in tids:
                if tid == start_id:
                    state = True
                elif tid == end_id:
                    state = False
            self._req_in_think[rid] = state

    def on_finished_reqs(self, finished_req_ids: Any) -> None:
        if not finished_req_ids:
            return
        for rid in finished_req_ids:
            self._req_in_think.pop(rid, None)
            self._req_loop_enabled.pop(rid, None)

    def sync_active_reqs(self, active_req_ids: list[str]) -> None:
        """Set batch-level `_think_phase_active` before FULL graph replay."""
        # Only loop-enabled requests may ever drive Pass 2: a lossless
        # request stuck in `[THINK]` NEVER triggers a replay. Unconditional
        # so an explicit `extra_args={"loop_core_enabled": False}` override
        # is honored in EVERY mode (conditional-only and unconditional too).
        loop_rids = [
            rid
            for rid in active_req_ids
            if self._req_loop_enabled.get(rid, not self.cfg.per_request_opt_in)
        ]
        if self.cfg.per_request_opt_in:
            self._req_loop_active = bool(loop_rids)
        else:
            self._req_loop_active = bool(loop_rids) if active_req_ids else True
        if self.cfg.think_only:
            self._think_phase_active = any(
                self._req_in_think.get(rid, False) for rid in loop_rids
            )
        else:
            self._think_phase_active = self._req_loop_active

    def observe_prefill_exit(self, last_token_streams: torch.Tensor) -> None:
        """Seed conditional 2-graph dispatch from the final prefill token's L25
        hidden state so Decode Round 0 immediately selects the right graph."""
        if not self.cfg.conditional or last_token_streams.numel() == 0:
            return
        if (
            last_token_streams.is_cuda
            and torch.cuda.is_current_stream_capturing()
        ):
            return
        self.record_halt_prob(last_token_streams)
        self.enqueue_halt_d2h(force=True)

    def _update_hysteresis(self, prob: float) -> bool:
        self._last_halt_prob = prob
        if prob >= self.cfg.halt_threshold:
            self._cond_active = True
            self._cond_sticky_left = self.cfg.min_loop_rounds
        elif self._cond_sticky_left > 0:
            self._cond_sticky_left -= 1
        elif prob < self.cfg.halt_threshold_off:
            self._cond_active = False
        return self._cond_active

    def decide_next_pass2(self) -> bool:
        """Non-blocking decision for 2-graph conditional replay (zero sync)."""
        if self._halt_d2h_pending:
            ready = (
                self._halt_d2h_event is None
                or self._halt_d2h_event.query()
            )
            if ready:
                prob = float(self._halt_prob_cpu[0].item())
                self._halt_d2h_pending = False
                self._update_hysteresis(prob)
        self.total_decode_calls += 1
        # W8-5 Feature A: per-request opt-in gate (BEFORE conditional / think
        # checks) — with zero loop-enabled requests in the batch, Pass 2 must
        # never replay, and a lossless request in `[THINK]` never triggers it.
        if not self._req_loop_active:
            self._cond_active = False
            self._cond_sticky_left = 0
            self._last_replay_was_pass2 = False
            self.set_mtp_bridge_active(False)
            return False
        if self.cfg.think_only and not self._think_phase_active:
            self._cond_active = False
            self._cond_sticky_left = 0
            self._last_replay_was_pass2 = False
            self.set_mtp_bridge_active(False)
            return False
        # W8-7 AutoThink convergence coupling: when AutoThink is about to
        # close `[/THINK]` this round (budget reached or DEER/CORE early-exit
        # armed), skip Pass 2 immediately — the latent re-run would be wasted
        # on a converged wrap-up. Pure CPU flag check, zero GPU ops.
        if self._autothink_suppress:
            self._cond_active = False
            self._cond_sticky_left = 0
            self._last_replay_was_pass2 = False
            self.set_mtp_bridge_active(False)
            return False
        # W8-5 Feature B `DLoop` (arXiv:2610.07659) predictive dispatch: a low
        # async MTP step-0 confidence predicts a bad draft, so proactively arm
        # Pass 2 for this round — zero extra GPU kernels, zero host sync.
        if (
            self.cfg.conditional
            and self.cfg.dloop_tau > 0.0
            and (1.0 - self._last_mtp_conf) >= self.cfg.dloop_tau
        ):
            self._cond_active = True
            self._cond_sticky_left = max(
                self._cond_sticky_left, self.cfg.min_loop_rounds
            )
        if not self.cfg.conditional:
            # Unconditional looping (e.g. `think_only=True, conditional=False`):
            # [THINK] rounds always replay `graph_pass2` via 2-graph dispatch.
            self.total_pass2_runs += 1
            self._last_replay_was_pass2 = True
            self.set_mtp_bridge_active(True)
            return True
        if self._cond_active:
            self.total_pass2_runs += 1
        self._last_replay_was_pass2 = self._cond_active
        self.set_mtp_bridge_active(self._last_replay_was_pass2)
        return self._cond_active

    def enqueue_halt_d2h(self, *, force: bool = False) -> None:
        """Async 4-byte D2H copy of `_halt_prob_gpu` serialized on `cur_s`."""
        if not self.cfg.conditional or (self._halt_d2h_pending and not force):
            return
        if self._is_cuda_cond and self._halt_d2h_event is not None:
            cur_s = torch.cuda.current_stream(self._halt_prob_gpu.device)
            self._halt_prob_cpu.copy_(self._halt_prob_gpu, non_blocking=True)
            self._halt_d2h_event.record(cur_s)
            self._halt_d2h_pending = True
        else:
            self._halt_prob_cpu.copy_(self._halt_prob_gpu)
            self._halt_d2h_pending = True

    def attach_pass1_topk_capture(
        self, layers: nn.ModuleList, num_tokens: int
    ) -> None:
        """Enable Pass-1 topk capture on Core SparseMQA layers before Core runs."""
        if not self.cfg.reuse_topk or not self.should_loop_batch(num_tokens):
            return
        for idx in range(self.start_layer, self.end_layer):
            attn = getattr(layers[idx], "self_attn", None)
            if (
                attn is not None
                and hasattr(attn, "attn")
                and hasattr(attn, "indexer")
                and not getattr(attn, "skip_topk", False)
            ):
                buf = self._saved_topk.get(idx)
                topk_buf = getattr(attn.attn, "topk_indices_buffer", None)
                if topk_buf is not None:
                    needs_alloc = (
                        buf is None
                        or buf.shape[0] < num_tokens
                        or buf.shape[1] != topk_buf.shape[1]
                        or buf.device != topk_buf.device
                    )
                    if needs_alloc:
                        capturing = (
                            topk_buf.is_cuda
                            and torch.cuda.is_current_stream_capturing()
                        )
                        if capturing:
                            # Never cache graph-private allocations across graphs.
                            attn._loop_save_topk_buf = None
                            continue
                        buf = torch.empty(
                            (
                                max(num_tokens, self.cfg.max_decode_tokens),
                                topk_buf.shape[1],
                            ),
                            dtype=topk_buf.dtype,
                            device=topk_buf.device,
                        )
                        self._saved_topk[idx] = buf
                    attn._loop_save_topk_buf = buf

    def clear_pass1_topk_capture(self, layers: nn.ModuleList) -> None:
        for idx in range(self.start_layer, self.end_layer):
            attn = getattr(layers[idx], "self_attn", None)
            if attn is not None and hasattr(attn, "_loop_save_topk_buf"):
                attn._loop_save_topk_buf = None

    @staticmethod
    def _collect_gdp_active_slots(gdp_attn: Any) -> torch.Tensor | None:
        meta_fn = getattr(gdp_attn, "_metadata", None)
        if meta_fn is None:
            return None
        metadata = meta_fn()
        if metadata is None:
            return None
        parts: list[torch.Tensor] = []
        has_typed_counts = False
        for attr, count_attr in (
            ("spec_state_indices_tensor", "num_spec_decodes"),
            ("non_spec_state_indices_tensor", "num_decodes"),
            ("prefill_state_indices", "num_prefills"),
        ):
            n = getattr(metadata, count_attr, None)
            if isinstance(n, int):
                has_typed_counts = True
                if n <= 0:
                    continue
            t = getattr(metadata, attr, None)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                if isinstance(n, int) and n < t.shape[0]:
                    t = t[:n]
                parts.append(t.reshape(-1))
        if not parts and not has_typed_counts:
            t = getattr(metadata, "state_indices_tensor", None)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                parts.append(t.reshape(-1))
        if not parts:
            return None
        slots = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return slots.clamp(min=0).long()

    def _snapshot_core_gdp(
        self, layers: nn.ModuleList
    ) -> list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
        snaps = []
        for idx in range(self.start_layer, self.end_layer):
            attn = getattr(layers[idx], "self_attn", None)
            kv = getattr(attn, "kv_cache", None)
            if kv is None or not isinstance(kv, (tuple, list)) or len(kv) < 2:
                continue
            slots = self._collect_gdp_active_slots(attn)
            if slots is None:
                continue
            conv_state, ssm_state = kv[0], kv[1]
            snaps.append(
                (
                    conv_state,
                    ssm_state,
                    slots,
                    conv_state.index_select(0, slots),
                    ssm_state.index_select(0, slots),
                )
            )
        return snaps

    @staticmethod
    def _restore_core_gdp(
        snaps: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ],
    ) -> None:
        for conv_state, ssm_state, slots, saved_conv, saved_ssm in snaps:
            conv_state.index_copy_(0, slots, saved_conv)
            ssm_state.index_copy_(0, slots, saved_ssm)

    def _pass2_next_reads_dead(self, layers: nn.ModuleList, idx: int) -> bool:
        """True when the `loop_block_input` returned by Core layer `idx` on
        Pass 2 is discarded by `run_pass2` (so its fused next-layer read is
        dead work). Mirrors the exact reset conditions in the Pass-2 loop."""
        if idx == self.end_layer - 1:
            # run_pass2 returns `(merged, None)` — the readout read is dead.
            return True
        key = str(idx)
        if self.cfg.mode == "gated" and (
            key in self.layer_adapters
            or (
                self.cfg.cross_pass_mode == "depth_attn"
                and idx in self.capture_layer_indices
            )
            or (self.loop_res is not None and idx == self.midpoint_layer)
        ):
            return True
        if self.cfg.skip_gdp and idx + 1 < self.end_layer:
            # A Skip-GDP GDP+None next layer early-returns `(streams, None)`.
            nxt = layers[idx + 1]
            attn = getattr(nxt, "self_attn", None)
            is_sparse_mqa = attn is not None and hasattr(attn, "attn") and hasattr(
                attn, "indexer"
            )
            if (
                getattr(nxt, "mlp", None) is None
                and attn is not None
                and not is_sparse_mqa
            ):
                return True
        return False

    def _set_pass2_flags(
        self,
        layers: nn.ModuleList,
        active: bool,
        compact_idx: torch.Tensor | None = None,
    ) -> None:
        for idx in range(self.start_layer, self.end_layer):
            layer = layers[idx]
            layer._loop_pass2_active = active
            layer._loop_pass2_skip_gdp = active and self.cfg.skip_gdp
            # W8-7 S3: `run_pass2` discards `loop_block_input` right after
            # the LAST Core layer (returns `None` at exit), after layers whose
            # adapter / cross-pass mixer output resets it to `None`, and
            # before GDP+None layers under Skip-GDP (they early-return
            # `None`). Computing this layer's `next_wide_reads()` on Pass 2 is
            # then 100% dead work — flag it so `Mistral5DecoderLayer.forward`
            # / `_forward_pass2_mlp_only` issue a pure write instead of a
            # fused write+read. Cleared in the `finally` via `active=False`.
            layer._loop_pass2_skip_next_reads = (
                active and self._pass2_next_reads_dead(layers, idx)
            )
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "attn") and hasattr(attn, "indexer"):
                attn._loop_pass2_readonly_kv = active
                attn.attn._loop_pass2_readonly_kv = active
                if attn.indexer is not None:
                    attn.indexer._loop_pass2_readonly_kv = active
                attn._loop_pass2_reuse_topk = (
                    self._saved_topk.get(idx)
                    if (
                        active
                        and self.cfg.reuse_topk
                        and not getattr(attn, "skip_topk", False)
                    )
                    else None
                )
                # W8-5 Stage-2 `Foil` Pass-2-only SparseMQA Q/O LoRAs:
                # attached on Pass 2 (when registered), always reset to None
                # in the `finally` (`active=False`) so Pass 1 is bit-exact.
                key = str(idx)
                attn._loop_pass2_q_lora = (
                    self.attn_q_loras[key]
                    if (active and key in self.attn_q_loras)
                    else None
                )
                attn._loop_pass2_o_lora = (
                    self.attn_o_loras[key]
                    if (active and key in self.attn_o_loras)
                    else None
                )
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "experts"):
                key = str(idx)
                mlp._loop_pass2_active = active
                mlp._loop_pass2_moe_spec = active and self.cfg.moe_spec_gpu_only
                mlp._loop_pass2_allow_vault = active and self.cfg.moe_spec_allow_vault
                mlp._loop_pass2_vault0_only = active and self.cfg.moe_spec_vault0_only
                # W9-2: consumed by `MistralLatentMoE._run_shared_experts`
                # (routed-only Pass-2 contribution, no shared GEMMs).
                mlp._loop_pass2_skip_shared = active and self.cfg.skip_shared_pass2
                mlp._loop_pass2_top_k = self.cfg.pass2_top_k if active else None
                mlp._loop_pass2_router_bias = (
                    self.router_biases[key]
                    if (active and key in self.router_biases)
                    else None
                )
                # W8-5 Design C1 compact-gather: `None` whenever Pass-2 flags
                # are cleared (`finally`), so GDP mixing is never contaminated
                # and the lossless path never enters the compact MoE branch.
                mlp._loop_pass2_compact_idx = compact_idx if active else None
                fe = mlp._get_humming_fe() if hasattr(mlp, "_get_humming_fe") else None
                cache = getattr(fe, "_expert_cache", None) if fe is not None else None
                if cache is not None:
                    cache._loop_pass2_active = active
                    # W8-7 light S1: GPU0-only Pass-2 residency guarantee
                    # (no vault). Combined with `cache._full_gpu0_residency`
                    # this lets `finish_layer_hybrid` skip the join kernel.
                    cache._loop_pass2_gpu0_only = (
                        active
                        and self.cfg.moe_spec_gpu_only
                        and not self.cfg.moe_spec_allow_vault
                    )
                    c_idx = getattr(fe, "_cache_layer_idx", -1)
                    deferred = getattr(cache, "_deferred_promo_layers", None)
                    defer_now = getattr(cache, "_defer_promo_now", None)
                    if (
                        active
                        and deferred is not None
                        and c_idx in deferred
                        and callable(defer_now)
                        and defer_now()
                        and getattr(getattr(cache, "device", None), "type", "")
                        == "cuda"
                    ):
                        ev_list = getattr(cache, "_promo_ev_done_layers", None)
                        if ev_list is not None and 0 <= c_idx < len(ev_list):
                            torch.cuda.current_stream(cache.device).wait_event(
                                ev_list[c_idx]
                            )
                        deferred.discard(c_idx)

    def run_pass2(
        self,
        layers: nn.ModuleList,
        positions: torch.Tensor,
        entry_streams: torch.Tensor,
        pass1_exit_streams: torch.Tensor,
        pass1_next_block_input: Any,
        pass1_mid_streams: torch.Tensor | None = None,
        pass1_saved_states: dict[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Execute state-safe Pass-2 (..Pass-R) over `start_layer..end_layer-1`.

        Returns `(merged_residual_streams, block_input_for_coda)`.
        Always restores GDP state and clears all Pass-2 flags in `try/finally`.
        """
        num_tokens = positions.shape[-1]
        if not self.should_loop_batch(num_tokens):
            self.set_mtp_bridge_active(False)
            return pass1_exit_streams, pass1_next_block_input

        # 2-graph conditional dispatch modes (used during FULL graph capture).
        if self._force_pass2_mode == "pass1":
            if self.cfg.conditional:
                self.record_halt_prob(pass1_exit_streams)
            self.set_mtp_bridge_active(False)
            return pass1_exit_streams, pass1_next_block_input

        if self._force_pass2_mode == "pass2":
            if self.cfg.conditional:
                self.record_halt_prob(pass1_exit_streams)
        else:
            self.total_decode_calls += 1
            capturing = (
                pass1_exit_streams.is_cuda
                and torch.cuda.is_current_stream_capturing()
            )
            # Eager per-request opt-in gate: a batch with zero loop-enabled
            # requests never re-runs the Core (skipped during CUDA graph
            # capture where 2-graph replay dispatch decides instead).
            if not self._req_loop_active and not capturing:
                self.set_mtp_bridge_active(False)
                return pass1_exit_streams, pass1_next_block_input
            # Eager [THINK]-phase gate (skipped during CUDA graph capture where
            # 2-graph dispatch selects graph_pass1 vs graph_pass2 at replay
            # time, exactly like the conditional halting gate right below).
            if (
                self.cfg.think_only
                and not self._think_phase_active
                and not capturing
            ):
                self.set_mtp_bridge_active(False)
                return pass1_exit_streams, pass1_next_block_input
            # W8-7 AutoThink convergence coupling (eager mirror of the
            # `decide_next_pass2` gate below).
            if self._autothink_suppress and not capturing:
                self.set_mtp_bridge_active(False)
                return pass1_exit_streams, pass1_next_block_input
            # Eager conditional halting gate (skipped during CUDA graph capture
            # where 2-graph conditional dispatch selects graph_pass1 vs graph_pass2).
            if self.cfg.conditional and not (
                pass1_exit_streams.is_cuda
                and torch.cuda.is_current_stream_capturing()
            ):
                probs = self._compute_halt_score(pass1_exit_streams)
                prob_max = float(probs.max().item())
                if not self._update_hysteresis(prob_max):
                    self.set_mtp_bridge_active(False)
                    return pass1_exit_streams, pass1_next_block_input
            self.total_pass2_runs += 1

        # Pass 2 actually executes from here on: arm the MTP bridge flag so
        # the next draft step-0 applies the learned delta (no-op during CUDA
        # graph capture — the graph reads the buffer at replay time).
        self.set_mtp_bridge_active(True)
        saved_map: dict[int, torch.Tensor] = (
            dict(pass1_saved_states) if pass1_saved_states is not None else {}
        )
        if pass1_mid_streams is not None and self.midpoint_layer not in saved_map:
            saved_map[self.midpoint_layer] = pass1_mid_streams

        cur_s = pass1_exit_streams
        # W8-5 Skip-GDP: GDP sublayers do not run on Pass 2, so there is
        # nothing to snapshot/restore (drops the index_select/index_copy_
        # state ops from the Pass-2 graph entirely).
        snaps = [] if self.cfg.skip_gdp else self._snapshot_core_gdp(layers)
        # W8-5 Design C1 (`M_p2=k` Static Compact-Gather): ONLY activate on
        # Skip-GDP Pass 2 — GDP recurrent state is never re-run and Core
        # SparseMQA layers are read-only KV, so all M tokens are mutually
        # independent and the `k` selected tokens never contaminate GDP
        # mixing. `num_tokens > k` keeps `torch.topk` valid and the returned
        # `[k]` index tensor shape static (CUDA-graph safe, zero host sync).
        compact_scores: torch.Tensor | None = None
        compact_idx: torch.Tensor | None = None
        # `win` narrows the top-k candidate pool to the first `win` tokens
        # (default `num_tokens`); indices returned by `topk` stay in `[0, win)`.
        win = (
            min(num_tokens, self.cfg.pass2_compact_window)
            if self.cfg.pass2_compact_window > 0
            else num_tokens
        )
        if (
            self.cfg.pass2_compact_k > 0
            and self.cfg.skip_gdp
            and num_tokens > self.cfg.pass2_compact_k
            and win >= self.cfg.pass2_compact_k
        ):
            compact_scores = self._compute_halt_score(pass1_exit_streams)
            compact_idx = torch.topk(
                compact_scores[:win],
                k=self.cfg.pass2_compact_k,
                dim=0,
                sorted=False,
            ).indices
        try:
            self._set_pass2_flags(layers, True, compact_idx=compact_idx)
            for _ in range(1, self.cfg.num_passes):
                if self.cfg.mode == "gated":
                    h = self.input_gate(
                        entry_streams, cur_s, self.num_residual_streams
                    )
                else:
                    # Cycle-aligned RYS feeds Pass-1 exit back into L16.
                    h = cur_s
                # Critical invariant: always pass block_input=None entering L16
                # so L25's prefetched L26 readout never feeds into L16.
                loop_block_input = None
                for idx in range(self.start_layer, self.end_layer):
                    h, loop_block_input = layers[idx](
                        positions, h, loop_block_input
                    )
                    if self.cfg.mode == "gated":
                        key = str(idx)
                        if key in self.layer_adapters:
                            h = self.layer_adapters[key](
                                h, self.num_residual_streams
                            )
                            # Recompute next layer's input_reads from adapted h.
                            loop_block_input = None
                        if (
                            self.cfg.cross_pass_mode == "depth_attn"
                            and key in self.depth_attn_mixers
                            and idx in saved_map
                        ):
                            h = self.depth_attn_mixers[key](
                                h, saved_map[idx], self.num_residual_streams
                            )
                            loop_block_input = None
                        elif (
                            self.loop_res is not None
                            and idx == self.midpoint_layer
                            and idx in saved_map
                        ):
                            h = self.loop_res(
                                h, saved_map[idx], self.num_residual_streams
                            )
                            # Recompute L21's input_reads from updated h.
                            loop_block_input = None
                cur_s = h
        finally:
            self._set_pass2_flags(layers, False)
            self._restore_core_gdp(snaps)

        if self.cfg.mode == "gated":
            merged = self.output_gate(
                pass1_exit_streams, cur_s, self.num_residual_streams
            )
            if self.cfg.loop_cd_omega > 0.0:
                m_f = merged.unflatten(-1, (self.num_residual_streams, -1)).float()
                p1_f = pass1_exit_streams.unflatten(
                    -1, (self.num_residual_streams, -1)
                ).float()
                cd = m_f + self.cfg.loop_cd_omega * (m_f - p1_f)
                merged = (
                    _rms_match_f32(cd, m_f)
                    .flatten(-2)
                    .to(pass1_exit_streams.dtype)
                )
        else:
            alpha = self.cfg.rys_alpha
            if alpha <= 0.0:
                return pass1_exit_streams, pass1_next_block_input
            if alpha >= 1.0:
                merged = cur_s
            else:
                merged = (
                    (1.0 - alpha) * pass1_exit_streams.float()
                    + alpha * cur_s.float()
                ).to(pass1_exit_streams.dtype)

        if compact_idx is not None:
            # W8-5 Compact-Gather merge: the `k` selected tokens keep their
            # fresh Pass-2 streams (reverted to bit-exact Pass-1 when gated
            # off by `pass2_compact_gate`); every other token keeps its
            # 100% bit-exact Pass-1 streams. `record_halt_prob` (when
            # `cfg.conditional`) has already run above on `pass1_exit_streams`.
            keep = torch.zeros(num_tokens, dtype=torch.bool, device=merged.device)
            keep.scatter_(0, compact_idx, True)
            if self.cfg.pass2_compact_gate and compact_scores is not None:
                keep = keep & (compact_scores >= self.cfg.halt_threshold)
            merged = torch.where(keep.unsqueeze(-1), merged, pass1_exit_streams)

        # Reset block_input=None so Coda's first layer (L26) recomputes its
        # wide-residual readout from the merged Pass-2 residual streams.
        return merged, None


_VAULT_PEER_SLOT_FLAG_CACHE: int | None = None


def _vault_peer_slot_flag() -> int:
    """Bit marking Vault1/peer (GUI) slots inside `vault_slot_of_dev0`.

    Primary-vault (Vault0) entries are plain `>= 0` slot ids; peer entries
    carry `_VAULT_PEER_SLOT_FLAG` (0x10000). Slot ids are always strictly
    below the flag (n_slots assert when the vaults are linked), so
    `(slot & flag) != 0` identifies peer-resident experts exactly. Lazy
    import: the vault module binds the CUDA vault library on first use.
    """
    global _VAULT_PEER_SLOT_FLAG_CACHE
    if _VAULT_PEER_SLOT_FLAG_CACHE is None:
        from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import (
            _VAULT_PEER_SLOT_FLAG,
        )

        _VAULT_PEER_SLOT_FLAG_CACHE = int(_VAULT_PEER_SLOT_FLAG)
    return _VAULT_PEER_SLOT_FLAG_CACHE


def get_loop_pass2_moe_spec_mask(mlp: nn.Module) -> torch.Tensor | None:
    """Return boolean `[E]` mask of disallowed experts for Pass-2 MoE-Spec,
    or None when MoE-Spec is inactive or the cache is unavailable.

    Uses a CUDA-graph-safe underfilled-cache guard (`allowed.sum() >= top_k`)
    so cold dummy warmups never mask all experts to `-1e9`.
    """
    if not getattr(mlp, "_loop_pass2_moe_spec", False):
        return None
    fe = mlp._get_humming_fe() if hasattr(mlp, "_get_humming_fe") else None
    cache = getattr(fe, "_expert_cache", None) if fe is not None else None
    if cache is None:
        return None
    layer_idx = getattr(fe, "_cache_layer_idx", -1)
    if layer_idx < 0:
        return None
    e = cache.num_experts
    base = layer_idx * e
    gpu0_mask = cache.slot_of[base : base + e] >= 0
    if (
        getattr(mlp, "_loop_pass2_allow_vault", False)
        and getattr(cache, "_remote_vault", None) is not None
    ):
        v_slot = cache._remote_vault.vault_slot_of_dev0[base : base + e]
        if getattr(mlp, "_loop_pass2_vault0_only", False):
            # W9-2 Vault0-only: unmask the PRIMARY vault besides GPU0; peer
            # (Vault1/GUI) slots carry `_VAULT_PEER_SLOT_FLAG` and stay
            # masked together with CPU-only experts, so the GUI vault GPU
            # never sees Pass-2 traffic (keeps `99.67%` of Core route mass
            # on GPU0 + Vault0 on 3x 3090).
            peer = _vault_peer_slot_flag()
            v_mask = (v_slot >= 0) & ((v_slot & peer) == 0)
        else:
            v_mask = v_slot >= 0
        allowed = gpu0_mask | v_mask
    else:
        allowed = gpu0_mask
    if allowed.dtype != torch.bool:
        return None
    top_k = getattr(
        getattr(mlp, "experts", None), "top_k", None
    ) or getattr(getattr(mlp, "experts", None), "experts_per_token", 10)
    if not isinstance(top_k, int) or top_k <= 0:
        top_k = 10
    has_enough = allowed.sum() >= top_k
    return torch.where(has_enough, ~allowed, torch.zeros_like(allowed))


def apply_loop_pass2_moe_spec(
    router_logits: torch.Tensor,
    mlp: nn.Module,
) -> torch.Tensor:
    """Apply optional LOOM Pass-2 router bias and MoE-Spec GPU-residency mask.

    W8-7 S2: when the sigmoid loop-aware router fully owns the Pass-2 bias+
    mask (`mlp._loop_pass2_fused_route`, both bias spaces), this is a no-op —
    `_loop_aware_routing` applies the bias and the GPU0-residency mask with a
    SINGLE `get_loop_pass2_moe_spec_mask` call per layer, eliminating the
    duplicate mask computation + application that ran here before every
    `select_experts`.
    """
    if getattr(mlp, "_loop_pass2_fused_route", False):
        return router_logits
    router_bias = getattr(mlp, "_loop_pass2_router_bias", None)
    if router_bias is not None:
        router_logits = (
            router_logits + router_bias.to(router_logits.dtype).unsqueeze(0)
        )
    mask_out = get_loop_pass2_moe_spec_mask(mlp)
    if mask_out is None:
        return router_logits
    return router_logits.masked_fill(mask_out.unsqueeze(0), -1e9)


def apply_loop_pass2_topk_cap(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    pass2_top_k: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optionally drop the bottom `(top_k - pass2_top_k)` routes on Pass 2
    while keeping fixed `[M, top_k]` tensor shapes for CUDA-graph safety."""
    if pass2_top_k is None or pass2_top_k >= topk_ids.shape[1] or pass2_top_k <= 0:
        return topk_weights, topk_ids
    # Keep top `pass2_top_k` highest-weight routes; mask tail to -1 & renorm.
    k = topk_ids.shape[1]
    order = torch.argsort(topk_weights, dim=-1, descending=True)
    sorted_ids = topk_ids.gather(1, order)
    sorted_w = topk_weights.gather(1, order)
    orig_sum = sorted_w.sum(dim=-1, keepdim=True)
    kept_w = sorted_w[:, :pass2_top_k]
    kept_sum = kept_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    scaled_w = kept_w * (orig_sum / kept_sum)
    new_w = torch.zeros_like(topk_weights)
    new_w[:, :pass2_top_k] = scaled_w
    new_ids = torch.full_like(topk_ids, -1)
    new_ids[:, :pass2_top_k] = sorted_ids[:, :pass2_top_k]
    # Preserve padding rows (where all original ids were -1).
    pad_rows = (topk_ids < 0).all(dim=-1, keepdim=True)
    new_w = torch.where(pad_rows, torch.zeros_like(new_w), new_w)
    new_ids = torch.where(pad_rows, torch.full_like(new_ids, -1), new_ids)
    assert new_ids.shape[1] == k
    return new_w, new_ids
