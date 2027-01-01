# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8-7 zero-overhead `AutoThink` controller for Mistral-5-Nano.

Strictly opt-in behind `VLLM_MISTRAL5_AUTOTHINK` (default `0`): when disabled
the controller is simply never constructed, adding zero overhead and zero
behavior change anywhere on the lossless production path.

When enabled it provides budget-forcing / early-exit enforcement WITHOUT
flipping `Sampler.has_extra_logits_proc` (the `SplitDF12LMHead` trap): no
`LogitsProcessor` is registered, so the fast split-LM-head decode path stays
100% active. Enforcement uses two tiny UVA-backed int32 buffers:

- `step0_ban` (`[max_num_reqs]`, 0/1): on the prefill / step-0 path ONLY
  (`input_batch.num_draft_tokens == 0`, which never enters
  `try_split_lm_head_sample`), token `34` (`[THINK]`) is masked to `-inf` for
  banned rows — trivial queries answer directly at full speed (`AdaptThink` /
  `NoThinking`) with ZERO prompt mutation and 100% shared prefix cache.
- `force_action` (`[max_num_reqs]`, `-1` or the end marker `35`): read inside
  `try_split_lm_head_sample` AFTER `exact_ze_argmax`, forcing ONLY row
  `start_idx + 0` of a flagged request to `[/THINK]` (rows `1..7` untouched —
  no `[/THINK][/THINK]` double emission; any MTP drafts after the marker are
  rejected losslessly by `_exact_ze_verify_and_count_kernel`).

On 99.8% of decode rounds `any_forced_end` is `False` (single bool check =
`0.00 ms/rd` fast path). The controller also exposes
`should_suppress_loop(req_ids)` so `loop_core.decide_next_pass2()` can skip
Pass 2 on the round AutoThink is about to close `[/THINK]` (AutoThink +
AutoLoop convergence coupling).

Per-request state is pure CPU/numpy (updated from the async
`observe_sampled_tokens` callback, zero host-GPU syncs); think-token budgets
come from `sampling_params.extra_args["autothink_budget"]` (or
`thinking_token_budget`), with `autothink_effort="none"` / budget `0`
triggering the step-0 ban.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.states import RequestState

_INT32_MAX = np.iinfo(np.int32).max


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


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
        return val if np.isfinite(val) else default
    except ValueError:
        return default


class _CpuInt32Buffer:
    """CPU-only stand-in for `UvaBackedTensor` (CPU test containers / no-CUDA
    platforms: the `.gpu` view stays host-side, which is device-consistent
    with the CPU sampler paths)."""

    def __init__(self, size: int) -> None:
        self.cpu = torch.zeros(size, dtype=torch.int32)
        self.np = self.cpu.numpy()
        self.gpu = self.cpu

    def copy_to_uva(self, n: int | None = None) -> torch.Tensor:
        return self.gpu


def _make_int32_buffer(size: int) -> Any:
    """UVA-backed on real GPU deployments; plain CPU tensor when pinned
    host memory is unavailable (CPU-only unit-test containers)."""
    try:
        return UvaBackedTensor(size, dtype=torch.int32)
    except RuntimeError:
        return _CpuInt32Buffer(size)


class AutoThinkController:
    """Per-request `[THINK]` budget / early-exit state machine (CPU-only).

    GPU footprint: two `[max_num_reqs]` int32 UVA buffers (4
    `max_num_reqs` bytes total). Steady-state decode overhead: one bool
    check in `try_split_lm_head_sample` + one bool check in the step-0
    sampler path. Zero host-GPU syncs, CUDA-graph safe.
    """

    def __init__(
        self,
        req_states: RequestState,
        think_start_id: int = 34,
        think_end_id: int = 35,
    ) -> None:
        self.req_states = req_states
        self.max_num_reqs = req_states.max_num_reqs
        self.device = req_states.device
        self.think_start_id = think_start_id
        self.think_end_id = think_end_id

        # DEER/CORE high-confidence plateau early-exit knobs.
        self.tau_conf = _env_float("VLLM_MISTRAL5_AUTOTHINK_TAU_CONF", 0.88)
        self.conf_plateau_k = _env_int(
            "VLLM_MISTRAL5_AUTOTHINK_CONF_PLATEAU_K", 4
        )
        self.min_think_tokens = _env_int(
            "VLLM_MISTRAL5_AUTOTHINK_MIN_THINK_TOKENS", 128
        )

        # step0_ban[idx] in {0, 1}: ban token `[THINK]` on the step-0 path.
        self.step0_ban = _make_int32_buffer(self.max_num_reqs)
        self.step0_ban.np.fill(0)
        self.step0_ban.copy_to_uva()
        # force_action[idx] in {-1, think_end_id}: force row `start_idx + 0`
        # of a flagged request to the end marker on the split-LM-head path.
        self.force_action = _make_int32_buffer(self.max_num_reqs)
        self.force_action.np.fill(-1)
        self.force_action.copy_to_uva()

        # Host-side per-request state (numpy, req-slot indexed).
        self._budget_np = np.full(self.max_num_reqs, -1, dtype=np.int64)
        self._in_think_np = np.zeros(self.max_num_reqs, dtype=bool)
        self._used_np = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._plateau_np = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._pending_np = np.zeros(self.max_num_reqs, dtype=bool)
        # True until the request's first sampled token is observed: a
        # step-0-banned request is still awaiting its step-0 round, so
        # `try_split_lm_head_sample` must bail and let the Sampler /
        # RejectionSampler path mask `[THINK]` before `apply_min_p`.
        self._awaiting_step0_np = np.zeros(self.max_num_reqs, dtype=bool)
        self._ban_dirty = False
        self._force_dirty = False
        # Fast-path flags (staged-write refreshed): `any_forced_end` gates
        # the split-LM-head hook (99.8% of rounds False -> 0.00 ms/rd).
        self.any_ban = False
        self.any_forced_end = False
        # Latest async MTP step-0 confidence in [0, 1] (DEER/CORE signal).
        # Default 0.0 + `_has_live_mtp_conf=False`: with no live measured
        # confidence the plateau can NEVER grow, so a standalone AutoThink
        # (no speculator wired) never early-exits at `min_think_tokens`.
        self._last_mtp_conf: float = 0.0
        self._has_live_mtp_conf: bool = False

    def _clear_slot(self, req_idx: int) -> None:
        """Reset EVERY piece of per-request state (host numpy + UVA views).
        Called on `add_request` BEFORE any tracking decision so slot reuse
        never leaks stale state onto untracked requests, and on request
        finish while `req_id_to_index` still maps the slot."""
        self._budget_np[req_idx] = -1
        self._in_think_np[req_idx] = False
        self._used_np[req_idx] = 0
        self._plateau_np[req_idx] = 0
        self._pending_np[req_idx] = False
        self._awaiting_step0_np[req_idx] = False
        if self.step0_ban.np[req_idx] != 0:
            self.step0_ban.np[req_idx] = 0
            self._ban_dirty = True
        if self.force_action.np[req_idx] != -1:
            self.force_action.np[req_idx] = -1
            self._force_dirty = True

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------
    def add_request(self, req_idx: int, sampling_params: Any) -> None:
        """Track a new request from `Sampler.add_request` (zero cost when the
        request carries no AutoThink args)."""
        extra_args = getattr(sampling_params, "extra_args", None)
        extra = extra_args if isinstance(extra_args, dict) else {}
        # Budgets come from `vllm_xargs` extra_args ONLY — NEVER touch
        # `sampling_params.thinking_token_budget` so the `SplitDF12LMHead`
        # fast path stays 100% active.
        budget = extra.get("autothink_budget")
        if budget is None:
            budget = extra.get("thinking_token_budget")
        effort = extra.get("autothink_effort")
        # Clear the slot FIRST: slot reuse by an untracked request must
        # never inherit stale ban/force/budget state.
        self._clear_slot(req_idx)
        if budget is None and effort is None:
            return
        if budget is not None:
            budget = int(min(max(int(budget), 0), _INT32_MAX))
        # `budget == 0` or `effort == "none"` -> ban `[THINK]` on step 0.
        step0_ban = bool(effort == "none" or (budget is not None and budget == 0))
        if budget is None:
            budget = _INT32_MAX
        self._budget_np[req_idx] = budget
        self._awaiting_step0_np[req_idx] = step0_ban
        if self.step0_ban.np[req_idx] != int(step0_ban):
            self.step0_ban.np[req_idx] = int(step0_ban)
            self._ban_dirty = True
        # W8-7 Round-2 P1: NO per-request `apply_staged_writes()` here — it
        # rotates the 2-slot `UvaBackedTensor` ring once PER REQUEST, so >= 2
        # requests arriving in one step overwrite the in-flight slot 0 while
        # the GPU is still reading it. Batch-level flushes already cover this
        # safely exactly once per step: `Sampler.apply_staged_writes()` (end
        # of the `scheduled_new_reqs` loop in `GPUModelRunner.add_requests`)
        # and `at_think.apply_staged_writes()` (once before every forward).

    def on_finished_reqs(self, finished_req_ids: Any) -> None:
        """Slot hygiene: called from `GPUModelRunner.finish_requests` BEFORE
        `_remove_request` (while `req_id_to_index` still maps the slots)."""
        if not finished_req_ids:
            return
        r2i = self.req_states.req_id_to_index
        for rid in finished_req_ids:
            idx = r2i.get(rid)
            if idx is not None:
                self._clear_slot(idx)
        self.apply_staged_writes()

    def observe_mtp_confidence(self, conf: float) -> None:
        """`DEER`/`CORE` signal: latest REAL async MTP step-0 confidence
        readout. Only called by the model runner once a confidence-enabled
        speculator has actually completed a D2H readout, so a single call
        marks the signal live (the 0.0 default never arms the plateau)."""
        self._last_mtp_conf = max(0.0, min(1.0, float(conf)))
        self._has_live_mtp_conf = True

    # ------------------------------------------------------------------
    # Sampled-token observation (pure CPU, zero GPU syncs)
    # ------------------------------------------------------------------
    def observe_sampled_tokens(
        self, req_ids: list[str], sampled_token_ids: list[list[int]]
    ) -> None:
        start_id = self.think_start_id
        end_id = self.think_end_id
        r2i = self.req_states.req_id_to_index
        for rid, tids in zip(req_ids, sampled_token_ids):
            idx = r2i.get(rid)
            if idx is None or self._budget_np[idx] < 0:
                continue
            # W8-7 Round-2 P1: an EMPTY observation (chunked prefill: this
            # round produced no sampled token) must NOT advance the step-0
            # state machine — the request is still awaiting its REAL step-0
            # round, and its ban must stay armed so the fallback
            # `RejectionSampler` / `Sampler` masks `[THINK]` when it happens.
            if not tids:
                continue
            # A real token 0 was sampled: the step-0 round has happened.
            self._awaiting_step0_np[idx] = False
            # Retire `step0_ban` too so it is strictly STEP-0-only: once the
            # step-0 round has run, the ban must never fire again on a
            # subsequent decode step.
            if self.step0_ban.np[idx] != 0:
                self.step0_ban.np[idx] = 0
                self._ban_dirty = True
            in_think = bool(self._in_think_np[idx])
            used = int(self._used_np[idx])
            plateau = int(self._plateau_np[idx])
            pending = bool(self._pending_np[idx])
            for tid in tids:
                if tid == end_id:
                    in_think = False
                    plateau = 0
                    pending = False
                elif tid == start_id:
                    # Entering `[THINK]`: the opening marker itself does NOT
                    # count against the budget (budget=1 allows exactly one
                    # thinking content token before `[/THINK]` is forced).
                    in_think = True
                elif in_think:
                    used += 1
            force = -1
            if in_think:
                budget = int(self._budget_np[idx])
                # 1) Hard ceiling (BudgetForcing / `s1`): budget exhausted.
                if used >= budget:
                    force = end_id
                    pending = True
                else:
                    # 2) DEER/CORE confidence plateau: high stable step-0
                    # confidence for `conf_plateau_k` consecutive rounds once
                    # past the minimum think floor -> early `[/THINK]`.
                    # Only a LIVE measured confidence can grow the plateau
                    # (standalone AutoThink never early-exits).
                    if (
                        self._has_live_mtp_conf
                        and self.conf_plateau_k > 0
                        and self._last_mtp_conf >= self.tau_conf
                    ):
                        plateau += 1
                    else:
                        plateau = 0
                    if (
                        used >= self.min_think_tokens
                        and plateau >= self.conf_plateau_k
                    ):
                        pending = True
                    if pending:
                        force = end_id
            else:
                plateau = 0
                pending = False
            self._in_think_np[idx] = in_think
            self._used_np[idx] = used
            self._plateau_np[idx] = plateau
            self._pending_np[idx] = pending
            if self.force_action.np[idx] != force:
                self.force_action.np[idx] = force
                self._force_dirty = True
        # P0-1: refresh the UVA buffers IMMEDIATELY on steady-state decode
        # rounds too (pure host-side check + tiny copy, CUDA-graph safe):
        # `Sampler.apply_staged_writes` only runs when new requests arrive.
        self.apply_staged_writes()

    # ------------------------------------------------------------------
    # Staged writes (called from `Sampler.apply_staged_writes`)
    # ------------------------------------------------------------------
    def apply_staged_writes(self) -> None:
        if self._ban_dirty:
            self.step0_ban.copy_to_uva()
            self._ban_dirty = False
            self.any_ban = bool(np.any(self.step0_ban.np > 0))
        if self._force_dirty:
            self.force_action.copy_to_uva()
            self._force_dirty = False
            self.any_forced_end = bool(np.any(self.force_action.np > 0))

    # ------------------------------------------------------------------
    # GPU-side hooks
    # ------------------------------------------------------------------
    def get_step0_ban_think_reqs(self, req_ids: list[str]) -> list[bool]:
        """Per-request step-0 `[THINK]` ban flags (`False` when untracked)."""
        r2i = self.req_states.req_id_to_index
        return [
            bool(self.step0_ban.np[r2i[rid]] > 0)
            if rid in r2i and self._budget_np[r2i[rid]] >= 0
            else False
            for rid in req_ids
        ]

    def step0_ban_row_mask(self, idx_mapping_np: np.ndarray) -> np.ndarray | None:
        """Numpy bool `[num_reqs]` mask for the step-0 path, or `None` when no
        active request bans `[THINK]` (host-only check -> zero GPU ops).
        NOTE: this compact mask is a scheduled-batch GATE only — the GPU-side
        masking indexes the `[max_num_reqs]` UVA buffer directly."""
        ban = self.step0_ban.np[idx_mapping_np] > 0
        return ban if ban.any() else None

    def any_awaiting_step0(self, idx_mapping_np: np.ndarray) -> bool:
        """Host-only check: is any scheduled request still awaiting its
        step-0 round with a `[THINK]` ban armed?"""
        return bool(self._awaiting_step0_np[idx_mapping_np].any())

    def get_decode_force_end_think_reqs(self, req_ids: list[str]) -> list[int]:
        """Per-request decode force actions (`-1` = no-op on 99.8% rounds)."""
        r2i = self.req_states.req_id_to_index
        return [
            int(self.force_action.np[r2i[rid]])
            if rid in r2i and self._budget_np[r2i[rid]] >= 0
            else -1
            for rid in req_ids
        ]

    def should_suppress_loop(self, req_ids: list[str]) -> bool:
        """AutoThink + AutoLoop coupling: True when ANY active request is
        about to close `[/THINK]` (budget reached / early-exit armed), so
        `loop_core.decide_next_pass2()` skips Pass 2 on that round."""
        r2i = self.req_states.req_id_to_index
        for rid in req_ids:
            idx = r2i.get(rid)
            if (
                idx is not None
                and self._budget_np[idx] >= 0
                and self.force_action.np[idx] > 0
            ):
                return True
        return False


def maybe_create_autothink_controller(
    req_states: RequestState,
) -> AutoThinkController | None:
    """Construct the controller only when `VLLM_MISTRAL5_AUTOTHINK` is on.

    Default (`0`) returns `None` -> zero overhead, zero behavior change, and
    `SplitDF12LMHead` stays fully active on the lossless production path.
    """
    if not _env_flag("VLLM_MISTRAL5_AUTOTHINK", "0"):
        return None
    think_start_id = _env_int("VLLM_MISTRAL5_AUTOTHINK_THINK_START_ID", 34)
    think_end_id = _env_int("VLLM_MISTRAL5_AUTOTHINK_THINK_END_ID", 35)
    return AutoThinkController(
        req_states,
        think_start_id=think_start_id,
        think_end_id=think_end_id,
    )
