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
    pass2_top_k: int | None = None
    weights_path: str = ""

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
            moe_spec_allow_vault=_env_flag("VLLM_MISTRAL5_LOOP_MOE_SPEC_VAULT", "0"),
            pass2_top_k=p2_topk_raw if p2_topk_raw > 0 else None,
            weights_path=os.getenv("VLLM_MISTRAL5_LOOP_WEIGHTS", "").strip(),
        )


def _rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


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

        self.input_gate = WideKnowinInputGate(
            hidden_size, rank=cfg.input_gate_rank, eta=cfg.input_gate_eta
        )
        self.loop_res = WideLoopResBridge(hidden_size, rank=cfg.loop_res_rank)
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
        self.halting_router = WideLearnedHaltingRouter(
            hidden_size, hidden_dim=cfg.halting_hidden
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
        # Counters for live telemetry / diagnostics.
        self.total_decode_calls: int = 0
        self.total_pass2_runs: int = 0

        if cfg.weights_path:
            self.load_adapters(cfg.weights_path)

        logger.info(
            "Mistral5LoopCoreController enabled: mode=%s core=L%d..L%d "
            "(mid=L%d) passes=%d decode_only=%s moe_spec=%s pass2_topk=%s "
            "reuse_topk=%s conditional=%s adapter_rank=%d router_bias=%s",
            cfg.mode,
            cfg.start_layer,
            cfg.end_layer - 1,
            cfg.midpoint_layer,
            cfg.num_passes,
            cfg.decode_only,
            cfg.moe_spec_gpu_only,
            cfg.pass2_top_k,
            cfg.reuse_topk,
            cfg.conditional,
            cfg.adapter_rank,
            cfg.router_bias_enabled,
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

    def record_halt_prob(self, exit_streams: torch.Tensor) -> None:
        """CUDA-graph-safe halting router evaluation into `_halt_prob_gpu`."""
        p_max = self.halting_router(
            exit_streams, self.num_residual_streams
        ).max()
        self._halt_prob_gpu.copy_(p_max.reshape(1))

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
        if self._cond_active:
            self.total_pass2_runs += 1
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

    def _set_pass2_flags(
        self, layers: nn.ModuleList, active: bool
    ) -> None:
        for idx in range(self.start_layer, self.end_layer):
            layer = layers[idx]
            layer._loop_pass2_active = active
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
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "experts"):
                mlp._loop_pass2_active = active
                mlp._loop_pass2_moe_spec = active and self.cfg.moe_spec_gpu_only
                mlp._loop_pass2_allow_vault = active and self.cfg.moe_spec_allow_vault
                mlp._loop_pass2_top_k = self.cfg.pass2_top_k if active else None
                key = str(idx)
                mlp._loop_pass2_router_bias = (
                    self.router_biases[key]
                    if (active and key in self.router_biases)
                    else None
                )
                fe = mlp._get_humming_fe() if hasattr(mlp, "_get_humming_fe") else None
                cache = getattr(fe, "_expert_cache", None) if fe is not None else None
                if cache is not None:
                    cache._loop_pass2_active = active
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
    ) -> tuple[torch.Tensor, Any]:
        """Execute state-safe Pass-2 (..Pass-R) over `start_layer..end_layer-1`.

        Returns `(merged_residual_streams, block_input_for_coda)`.
        Always restores GDP state and clears all Pass-2 flags in `try/finally`.
        """
        num_tokens = positions.shape[-1]
        if not self.should_loop_batch(num_tokens):
            return pass1_exit_streams, pass1_next_block_input

        # 2-graph conditional dispatch modes (used during FULL graph capture).
        if self._force_pass2_mode == "pass1":
            if self.cfg.conditional:
                self.record_halt_prob(pass1_exit_streams)
            return pass1_exit_streams, pass1_next_block_input

        if self._force_pass2_mode == "pass2":
            if self.cfg.conditional:
                self.record_halt_prob(pass1_exit_streams)
        else:
            self.total_decode_calls += 1
            # Eager conditional halting gate (skipped during CUDA graph capture
            # where 2-graph conditional dispatch selects graph_pass1 vs graph_pass2).
            if self.cfg.conditional and not (
                pass1_exit_streams.is_cuda
                and torch.cuda.is_current_stream_capturing()
            ):
                probs = self.halting_router(
                    pass1_exit_streams, self.num_residual_streams
                )
                prob_max = float(probs.max().item())
                if not self._update_hysteresis(prob_max):
                    return pass1_exit_streams, pass1_next_block_input
            self.total_pass2_runs += 1

        cur_s = pass1_exit_streams
        snaps = self._snapshot_core_gdp(layers)
        try:
            self._set_pass2_flags(layers, True)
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
                        self.cfg.mode == "gated"
                        and idx == self.midpoint_layer
                        and pass1_mid_streams is not None
                    ):
                        h = self.loop_res(
                            h, pass1_mid_streams, self.num_residual_streams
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

        # Reset block_input=None so Coda's first layer (L26) recomputes its
        # wide-residual readout from the merged Pass-2 residual streams.
        return merged, None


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
        v_mask = cache._remote_vault.vault_slot_of_dev0[base : base + e] >= 0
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
    """Apply optional LOOM Pass-2 router bias and MoE-Spec GPU-residency mask."""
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
