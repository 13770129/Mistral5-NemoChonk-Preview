# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.models.mistral.mistral5.nvidia.autothink import (
    _env_float,
    _env_int,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.async_utils import new_d2h_stream, stream
from vllm.v1.worker.gpu.spec_decode.draft_bridge import (
    _device_tensor,
    apply_draft_bridge,
)
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


@triton.jit
def _set_suffix_mtp_bypass_preds_kernel(
    match_lens_ptr,
    num_valid_ptr,
    run_full_ptr,
    run_kv_only_ptr,
    num_reqs,
    threshold,
    min_valid,
    BLOCK_R: tl.constexpr,
):
    """Set mutually exclusive unified-MTP CUDA-graph predicates on GPU.

    Triggers KV-only bypass iff every active request in the batch has a suffix
    match >= `threshold` with at least `min_valid` valid continuation tokens,
    guaranteeing that suffix unconditionally overwrites all MTP draft slots
    [0, min_valid) with zero host-GPU sync and bit-exact draft tokens.
    """
    offs = tl.arange(0, BLOCK_R)
    mask = offs < num_reqs
    ml = tl.load(match_lens_ptr + offs, mask=mask, other=threshold)
    nv = tl.load(num_valid_ptr + offs, mask=mask, other=min_valid)
    covered = (ml >= threshold) & (nv >= min_valid)
    all_covered = tl.min(tl.where(mask, covered.to(tl.int32), 1), axis=0) != 0
    bypass = all_covered & (num_reqs > 0)
    tl.store(run_full_ptr, (~bypass).to(tl.int1))
    tl.store(run_kv_only_ptr, bypass.to(tl.int1))


@triton.jit(do_not_specialize=["n_mtp"])
def _mark_onehot_draft_rows_kernel(
    onehot_ptr,
    onehot_stride,
    idx_mapping_ptr,
    suffix_valid_k_ptr,
    bridged_ptr,
    n_mtp,
    NUM_STEPS: tl.constexpr,
):
    """Mark deterministic delta-q rows on the draft logits cache.

    A row is delta for k < suffix_valid_k when the suffix proposer owns those
    slots, for steps >= 2 when the bridge overwrote the tail, and for steps
    >= n_mtp when the MTP tail holds a fixed token.
    """
    req_idx = tl.program_id(0)
    req_state = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    suffix_valid_k = 0
    if suffix_valid_k_ptr is not None:
        suffix_valid_k = tl.load(suffix_valid_k_ptr + req_idx)
    is_bridged = False
    if bridged_ptr is not None:
        is_bridged = tl.load(bridged_ptr + req_idx) != 0
    row = req_state * onehot_stride
    for k in tl.static_range(NUM_STEPS):
        flag = (k < suffix_valid_k) | (k >= n_mtp)
        if k >= 2:
            flag = flag | is_bridged
        tl.store(onehot_ptr + row + k, flag.to(tl.int32))


@triton.jit
def _merge_suffix_and_bridge_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    suffix_drafts_ptr,
    suffix_drafts_stride,
    match_lens_ptr,
    num_valid_ptr,
    use_suffix_out_ptr,
    suffix_valid_k_out_ptr,
    bridged_ptr,
    idx_mapping_ptr,
    total_len_ptr,
    token_ids_ptr,
    token_ids_stride,
    threshold,
    NUM_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused in-place suffix merge + draft bridge (single launch, zero cast)."""
    req_idx = tl.program_id(0)
    match_len = tl.load(match_lens_ptr + req_idx)
    num_valid = tl.load(num_valid_ptr + req_idx)
    use = match_len >= threshold
    tl.store(use_suffix_out_ptr + req_idx, use)
    if suffix_valid_k_out_ptr is not None:
        tl.store(
            suffix_valid_k_out_ptr + req_idx,
            tl.where(use, num_valid, 0).to(tl.int32),
        )
    if bridged_ptr is not None:
        tl.store(bridged_ptr + req_idx, 0)
    d_row = req_idx.to(tl.int64) * draft_tokens_stride
    if use:
        s_row = req_idx.to(tl.int64) * suffix_drafts_stride
        for k in tl.static_range(NUM_STEPS):
            if k < num_valid:
                tok = tl.load(suffix_drafts_ptr + s_row + k)
                tok = tl.maximum(tok, 0)
                tl.store(draft_tokens_ptr + d_row + k, tok)
        return

    req = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    if seq_len < NUM_STEPS + 2:
        return

    d0 = tl.load(draft_tokens_ptr + d_row)
    d1 = tl.load(draft_tokens_ptr + d_row + 1)
    row = token_ids_ptr + req * token_ids_stride

    end = seq_len - NUM_STEPS
    start_block = tl.maximum(0, seq_len - 4096) // BLOCK
    end_block = end // BLOCK
    b = end_block
    found_pos = tl.full((), -1, tl.int64)
    while (b >= start_block) & (found_pos < 0):
        offsets = tl.arange(0, BLOCK)
        p = b * BLOCK + offsets
        mask = (p >= 0) & (p <= end)
        t0 = tl.load(row + p, mask=mask, other=0).to(tl.int64)
        t1 = tl.load(row + p + 1, mask=mask, other=0).to(tl.int64)
        match = mask & (t0 == d0) & (t1 == d1)
        best_pos = tl.max(tl.where(match, p, -1))
        found_pos = tl.maximum(found_pos, best_pos)
        b -= 1
    if found_pos >= 0:
        for s in tl.static_range(2, NUM_STEPS):
            tl.store(
                draft_tokens_ptr + d_row + s,
                tl.load(row + found_pos + s).to(
                    draft_tokens_ptr.dtype.element_ty
                ),
            )
        if bridged_ptr is not None:
            tl.store(bridged_ptr + req_idx, 1)


@triton.jit
def _merge_suffix_drafts_inplace_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    suffix_drafts_ptr,
    suffix_drafts_stride,
    match_lens_ptr,
    num_valid_ptr,
    use_suffix_out_ptr,
    suffix_valid_k_out_ptr,
    threshold,
    n_steps,
):
    """Fused in-place per-slot suffix draft merge (replaces 9 PyTorch ops)."""
    req_idx = tl.program_id(0)
    match_len = tl.load(match_lens_ptr + req_idx)
    num_valid = tl.load(num_valid_ptr + req_idx)
    use = match_len >= threshold
    tl.store(use_suffix_out_ptr + req_idx, use)
    if suffix_valid_k_out_ptr is not None:
        tl.store(
            suffix_valid_k_out_ptr + req_idx,
            tl.where(use, num_valid, 0).to(tl.int32),
        )
    if not use:
        return
    d_row = req_idx * draft_tokens_stride
    s_row = req_idx * suffix_drafts_stride
    k = 0
    while k < n_steps:
        if k < num_valid:
            tok = tl.load(suffix_drafts_ptr + s_row + k)
            tok = tl.maximum(tok, 0)
            tl.store(draft_tokens_ptr + d_row + k, tok)
        k += 1


class MTPSpeculator(TargetDependentARSpeculator):

    @staticmethod
    def _merge_suffix_drafts(
        draft_tokens,
        suffix,
        num_reqs: int,
        n: int,
        use_suffix,
    ):
        """Per-slot merge of suffix drafts into the MTP draft tokens.

        Only suffix-owned slots k < suffix.num_valid carry real suffix
        tokens; later slots are last_tok padding that must never overwrite
        valid MTP d1/d2 predictions.
        """
        valid_slots = use_suffix.unsqueeze(1) & (
            torch.arange(n, device=draft_tokens.device)[None, :]
            < suffix.num_valid[:num_reqs].unsqueeze(1)
        )
        merged = torch.where(
            valid_slots,
            suffix.drafts[:num_reqs, :n].clamp(min=0),
            draft_tokens[:num_reqs, :n],
        )
        return merged, valid_slots

    share_mtp_topk_indices: bool = False

    def __init__(self, vllm_config, device, req_states=None):
        super().__init__(vllm_config, device)
        self._req_states = req_states
        self._draft_bridge_enabled = os.environ.get(
            "VLLM_DRAFT_BRIDGE", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._fused_suffix_bridge = os.environ.get(
            "VLLM_FUSED_SUFFIX_BRIDGE", "1"
        ).strip().lower() not in ("0", "false", "no")
        # Asymmetric hybrid MTP: MTP drafts for a limited, adaptively chosen
        # number of steps while the suffix proposer fills the full
        # num_speculative_steps.
        self.mtp_min_steps = int(os.environ.get("VLLM_MTP_MIN_STEPS", "3"))
        self.mtp_max_steps = int(os.environ.get("VLLM_MTP_MAX_STEPS", "0"))
        if self.mtp_max_steps <= 0:
            self.mtp_max_steps = self.num_speculative_steps
        self.mtp_max_steps = min(
            max(self.mtp_max_steps, 1), self.num_speculative_steps
        )
        self.adaptive_mtp = os.environ.get("VLLM_MTP_ADAPTIVE_STEPS") == "1"
        self._acc_ema = 0.65
        self._cur_mtp_steps = (
            min(self.mtp_min_steps, self.mtp_max_steps)
            if self.adaptive_mtp
            else self.mtp_max_steps
        )
        self._prev_mtp_steps = self._cur_mtp_steps
        self._ema_enabled = os.environ.get(
            "VLLM_ADAPTIVE_EMA", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._ema_cost: dict[int, float] = {}
        self._ema_switch_ms: float = 0.0
        self._ema_last_ts: float | None = None
        self._ema_last_k: int = self._cur_mtp_steps
        self._is_step0_prefill = False
        self._step0_conf_ema = 1.0
        # W8-5 Feature B (`DLoop`): the async step-0 confidence ring is ONLY
        # allocated when loop-core DLoop predictive dispatch is active (i.e.
        # `VLLM_MISTRAL5_LOOP_CORE=1` AND `VLLM_MISTRAL5_LOOP_DLOOP_TAU > 0`),
        # so the lossless production default (`LOOP_CORE=0`) pays ZERO extra
        # D2H stream / ring buffers / copy kernels.
        try:
            _dloop_tau = float(
                os.environ.get("VLLM_MISTRAL5_LOOP_DLOOP_TAU", "0") or 0.0
            )
        except ValueError:
            _dloop_tau = 0.0
        self._dloop_conf_enabled = (
            os.environ.get("VLLM_MISTRAL5_LOOP_CORE", "0").strip().lower()
            in ("1", "true", "yes", "on")
            and _dloop_tau > 0.0
        )
        # W8-7 P0-4: AutoThink DEER/CORE also needs the async step-0
        # confidence ring — enabled when AutoThink is on with a real plateau
        # config (`tau_conf < 1.0`, `plateau_k > 0`). Zero cost when
        # `AUTOTHINK=0` and `LOOP_CORE=0`.
        self._autothink_conf_enabled = (
            os.environ.get("VLLM_MISTRAL5_AUTOTHINK", "0").strip().lower()
            in ("1", "true", "yes", "on")
            and _env_int("VLLM_MISTRAL5_AUTOTHINK_CONF_PLATEAU_K", 4) > 0
            and _env_float("VLLM_MISTRAL5_AUTOTHINK_TAU_CONF", 0.88) < 1.0
        )
        self._last_step0_conf: float = 1.0
        # True only after a real async D2H confidence readout: the 1.0
        # pre-measurement default must never feed DLoop / AutoThink as a
        # live signal.
        self._has_real_step0_conf = False
        self._early_exit_enabled = self.early_exit_tau > 0.0
        if (
            (self.adaptive_mtp and self.mtp_max_steps > self.mtp_min_steps)
            or self._early_exit_enabled
            or self._dloop_conf_enabled
            or self._autothink_conf_enabled
        ):
            self._d2h_stream = new_d2h_stream(device)
            self._acc_ring_gpu = [
                torch.zeros(2, dtype=torch.int32, device=device)
                for _ in range(2)
            ]
            self._acc_ring_cpu = [
                torch.zeros(2, dtype=torch.int32, pin_memory=True)
                for _ in range(2)
            ]
            self._acc_ring_events = [torch.Event() for _ in range(2)]
            self._acc_ring_pending = [False, False]
            self._acc_ring_k = [self._cur_mtp_steps, self._cur_mtp_steps]
            self._acc_ring_idx = 0
            self._conf_ring_gpu = [
                torch.ones(1, dtype=torch.float32, device=device)
                for _ in range(2)
            ]
            self._conf_ring_cpu = [
                torch.ones(1, dtype=torch.float32, pin_memory=True)
                for _ in range(2)
            ]
        else:
            self._d2h_stream = None
        self.suffix_speculator = None
        self._bridge_mask = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self._use_suffix_buf = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        self._suffix_valid_k_buf = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self._suffix_mtp_bypass_enabled = os.environ.get(
            "VLLM_MTP_SUFFIX_BYPASS", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._suffix_bypass_eligible_for_step = False
        if os.environ.get("VLLM_MTP_SUFFIX_HYBRID") == "1":
            assert req_states is not None
            self.suffix_speculator = SuffixSpeculator(
                vllm_config, device, req_states
            )
            self.suffix_match_threshold = int(
                os.environ.get("VLLM_MTP_SUFFIX_MIN_MATCH", "4")
            )

    def _wants_unified_conditional_kv_only(self) -> bool:
        return super()._wants_unified_conditional_kv_only() or (
            self._suffix_mtp_bypass_enabled
            and self.suffix_speculator is not None
        )

    def on_kv_only_prefill_end(self, num_reqs: int) -> None:
        self._is_step0_prefill = False
        # W8-6 P1-2: disarm the loop-core MTP input bridge — the kv-only
        # prefill ran as draft step 0; autoregressive steps 1..K-1 (when the
        # unified graph falls back to `full_branch`) must stay bridge-free.
        if hasattr(self.model, "set_loop_mtp_bridge_step0"):
            self.model.set_loop_mtp_bridge_step0(False)
        # W8-6 P2-1: the suffix MTP bypass skips `sample_draft` (and with it
        # the `step0_max_prob` update), so a stale LOW confidence from an
        # earlier round could spuriously trigger `DLoop` Pass-2. An exact
        # suffix match IS a perfect draft -> confidence exactly 1.0.
        if (
            self._dloop_conf_enabled or self._autothink_conf_enabled
        ) and self.step0_max_prob is not None:
            self.step0_max_prob[:num_reqs].fill_(1.0)

    def _prepare_unified_graph_predicates(
        self, num_reqs: int, num_speculative_tokens: int
    ) -> None:
        if not self._unified_mtp_conditional_enabled:
            return
        if (
            num_speculative_tokens > 0
            and self._suffix_bypass_eligible_for_step
            and self.suffix_speculator is not None
            and num_reqs > 0
        ):
            _set_suffix_mtp_bypass_preds_kernel[(1,)](
                self.suffix_speculator.match_lens,
                self.suffix_speculator.num_valid,
                self._unified_run_full,
                self._unified_run_kv_only,
                num_reqs,
                self.suffix_match_threshold,
                num_speculative_tokens,
                BLOCK_R=triton.next_power_of_2(max(1, num_reqs)),
                num_warps=1,
            )
            return
        super()._prepare_unified_graph_predicates(
            num_reqs, num_speculative_tokens
        )

    def supports_onehot_draft_logits(self) -> bool:
        return True

    def get_decode_capture_steps(self) -> int:
        return self.mtp_max_steps

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.use_local_argmax_reduction is None
            and not self.use_draft_logits
            and not self.use_acceptance_estimator
        ):
            self.use_local_argmax_reduction = getattr(
                draft_model, "prefer_local_argmax_reduction", False
            )
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and (
                getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
                or os.environ.get("VLLM_MTP_INDEX_SHARE") == "1"
            )
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # Capped-vocab drafts need -inf cached fill so off-cap tokens have q=0.
        if getattr(self.model, "draft_vocab_cap", 0):
            dtype, _ = super().draft_logits_spec(vllm_config)
            return dtype, float("-inf")
        return super().draft_logits_spec(vllm_config)

    def on_prefill_begin(self, num_reqs: int) -> None:
        self._is_step0_prefill = True
        # W8-6 P1-2: arm the loop-core MTP input bridge for draft step 0
        # (host-side bool, CUDA-graph capture safe — the bridge op is baked
        # into the captured `_prefill` region only).
        if hasattr(self.model, "set_loop_mtp_bridge_step0"):
            self.model.set_loop_mtp_bridge_step0(True)
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        self._is_step0_prefill = False
        # W8-6 P1-2: disarm the bridge BEFORE autoregressive draft steps
        # 1..K-1 (eager AND captured) so those steps never run the bridge op.
        if hasattr(self.model, "set_loop_mtp_bridge_step0"):
            self.model.set_loop_mtp_bridge_step0(False)
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_requests_finished(self, finished_req_ids):
        super().on_requests_finished(finished_req_ids)
        if self.suffix_speculator is not None:
            self.suffix_speculator.on_requests_finished(finished_req_ids)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if self.suffix_speculator is not None:
            self.suffix_speculator.add_request(req_index, new_req_data)

    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler):
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        if self._d2h_stream is None:
            return
        idx = self._acc_ring_idx
        if self._acc_ring_pending[idx] and self._acc_ring_events[idx].query():
            if (
                self._early_exit_enabled
                or self._dloop_conf_enabled
                or self._autothink_conf_enabled
            ):
                c = float(self._conf_ring_cpu[idx][0].item())
                # `DLoop` reads the RAW latest confidence; early-exit keeps
                # its own EMA smoothing on top.
                self._last_step0_conf = c
                self._has_real_step0_conf = True
                if self._early_exit_enabled:
                    self._step0_conf_ema = 0.7 * self._step0_conf_ema + 0.3 * c
            if self.adaptive_mtp and self.mtp_max_steps > self.mtp_min_steps:
                acc = int(self._acc_ring_cpu[idx][0].item())
                drafted = int(self._acc_ring_cpu[idx][1].item())
                k_obs = self._acc_ring_k[idx]
                self._update_adaptive_depth(acc, drafted, k_obs)
            self._acc_ring_pending[idx] = False
        cur_s = torch.accelerator.current_stream(self.device)
        self._d2h_stream.wait_stream(cur_s)
        with stream(self._d2h_stream, cur_s):
            acc_t = (num_sampled - 1).clamp(min=0).sum().to(torch.int32)
            rej_t = num_rejected.sum().to(torch.int32)
            self._acc_ring_gpu[idx][0] = acc_t
            self._acc_ring_gpu[idx][1] = acc_t + rej_t
            self._acc_ring_cpu[idx].copy_(
                self._acc_ring_gpu[idx], non_blocking=True
            )
            if (
                self._early_exit_enabled
                or self._dloop_conf_enabled
                or self._autothink_conf_enabled
            ):
                conf = self.step0_max_prob[: input_batch.num_reqs].mean()
                self._conf_ring_gpu[idx][0] = conf
                self._conf_ring_cpu[idx].copy_(
                    self._conf_ring_gpu[idx], non_blocking=True
                )
            self._acc_ring_events[idx].record(self._d2h_stream)
        self._acc_ring_pending[idx] = True
        self._acc_ring_k[idx] = self._cur_mtp_steps
        self._acc_ring_idx ^= 1

    def _update_adaptive_depth(
        self, num_accepted: int, num_drafted: int, k_obs: int
    ) -> None:
        now = time.perf_counter()
        if self._ema_last_ts is not None:
            dt_ms = (now - self._ema_last_ts) * 1000.0
            if 0.5 < dt_ms < 250.0:
                prev_c = self._ema_cost.get(k_obs)
                self._ema_cost[k_obs] = (
                    dt_ms
                    if prev_c is None
                    else (0.85 * prev_c + 0.15 * dt_ms)
                )
                if k_obs != self._ema_last_k:
                    delta = max(0.0, dt_ms - self._ema_cost[k_obs])
                    self._ema_switch_ms = (
                        0.85 * self._ema_switch_ms + 0.15 * delta
                    )
        self._ema_last_ts = now
        self._ema_last_k = k_obs
        if num_drafted > 0:
            rate = max(0.0, min(1.0, num_accepted / num_drafted))
            self._acc_ema = 0.85 * self._acc_ema + 0.15 * rate
        if self._ema_enabled and self._ema_cost:
            base_c = min(self._ema_cost.values())
            p = max(0.05, min(0.95, self._acc_ema))
            best_k, best_score = self._cur_mtp_steps, -1.0
            for k in range(self.mtp_min_steps, self.mtp_max_steps + 1):
                exp_tok = (1.0 - p ** (k + 1)) / (1.0 - p)
                c = self._ema_cost.get(
                    k,
                    base_c * (1.0 + 0.06 * (k - self.mtp_min_steps)),
                )
                pen = (
                    0.8 * self._ema_switch_ms
                    if k != self._cur_mtp_steps
                    else 0.0
                )
                score = exp_tok / max(1e-3, c + pen)
                if score > best_score:
                    best_score, best_k = score, k
            self._cur_mtp_steps = best_k
        else:
            if self._acc_ema >= 0.72:
                self._cur_mtp_steps = min(
                    self._cur_mtp_steps + 1, self.mtp_max_steps
                )
            elif self._acc_ema <= 0.45:
                self._cur_mtp_steps = max(
                    self._cur_mtp_steps - 1, self.mtp_min_steps
                )

    def reset_state(self):
        super().reset_state()
        self._step0_conf_ema = 1.0
        self._last_step0_conf = 1.0
        self._has_real_step0_conf = False
        self._ema_last_ts = None
        if self.suffix_speculator is not None:
            self.suffix_speculator.reset_state()

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        suffix = self.suffix_speculator
        n = (
            num_speculative_tokens
            if num_speculative_tokens is not None
            else self.num_speculative_steps
        )

        n_mtp = min(n, self.mtp_max_steps)
        if self.adaptive_mtp and not dummy_run and not is_profile:
            n_mtp = min(n_mtp, self._cur_mtp_steps)
        if (
            self._early_exit_enabled
            and not dummy_run
            and not is_profile
            and self._step0_conf_ema < self.early_exit_tau
        ):
            n_mtp = min(n_mtp, 1)

        if suffix is not None and not dummy_run and not is_profile and n > 0:
            suffix.propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile,
                num_speculative_tokens,
            )
        self._suffix_bypass_eligible_for_step = (
            self._suffix_mtp_bypass_enabled
            and suffix is not None
            and not dummy_run
            and not is_profile
            and n > 0
            and n_mtp > 1
            and self.draft_watermarker is None
            and not self.enable_adaptive_verification
            and not self._early_exit_enabled
            and (
                self.draft_logits is None
                or self.draft_logits.onehot is not None
                or self.use_exact_ze
            )
        )
        try:
            draft_tokens = super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile,
                n_mtp,
            )
        finally:
            self._suffix_bypass_eligible_for_step = False
        num_reqs = input_batch.num_reqs
        if n > 0 and n_mtp < n:
            # Fill MTP tail with valid token ID 0 (<unk>) even on warmup/dummy_run
            # so target embed_tokens never hits an OOB gather; rejection sampling
            # remains 100% strictly lossless.
            draft_tokens[:num_reqs, n_mtp:n] = 0
        use_suffix = None
        suffix_valid_k = None
        bridged = None
        if suffix is not None and not dummy_run and not is_profile and n > 0:
            need_conf = (
                getattr(self, "enable_adaptive_verification", False)
                and hasattr(self, "draft_token_confidence_probs")
                and hasattr(suffix, "draft_token_confidence_probs")
            )
            if not need_conf and draft_tokens.is_cuda:
                use_suffix = self._use_suffix_buf[:num_reqs]
                need_valid_k = (
                    self.draft_logits is not None
                    and self.draft_logits.onehot is not None
                    and not self.use_exact_ze
                )
                suffix_valid_k = (
                    self._suffix_valid_k_buf[:num_reqs]
                    if need_valid_k
                    else None
                )
                do_bridge = (
                    self._draft_bridge_enabled
                    and self._req_states is not None
                    and n >= 3
                    and n_mtp >= 2
                )
                if do_bridge and self._fused_suffix_bridge and num_reqs > 0:
                    token_ids = getattr(
                        self._req_states, "all_token_ids", None
                    )
                    if token_ids is None:
                        token_ids = self._req_states.token_ids
                    seq_lens = getattr(self._req_states, "total_len", None)
                    if seq_lens is None:
                        seq_lens = getattr(
                            self._req_states, "num_tokens", None
                        )
                    if seq_lens is None:
                        seq_lens = self._req_states.num_computed_tokens
                    token_ids_gpu = _device_tensor(token_ids).contiguous()
                    seq_lens_gpu = _device_tensor(seq_lens).contiguous()
                    idx_map_gpu = input_batch.idx_mapping[:num_reqs].contiguous()
                    overridden = (
                        self._bridge_mask[:num_reqs] if need_valid_k else None
                    )
                    assert draft_tokens.stride(1) == 1
                    _merge_suffix_and_bridge_kernel[(num_reqs,)](
                        draft_tokens,
                        draft_tokens.stride(0),
                        suffix.drafts,
                        suffix.drafts.stride(0),
                        suffix.match_lens,
                        suffix.num_valid,
                        use_suffix,
                        suffix_valid_k,
                        overridden,
                        idx_map_gpu,
                        seq_lens_gpu,
                        token_ids_gpu,
                        token_ids_gpu.stride(0),
                        self.suffix_match_threshold,
                        NUM_STEPS=n,
                        BLOCK=256,
                        num_warps=1,
                    )
                    if overridden is not None:
                        bridged = overridden
                    do_bridge = False
                else:
                    _merge_suffix_drafts_inplace_kernel[(num_reqs,)](
                        draft_tokens,
                        draft_tokens.stride(0),
                        suffix.drafts,
                        suffix.drafts.stride(0),
                        suffix.match_lens,
                        suffix.num_valid,
                        use_suffix,
                        suffix_valid_k,
                        self.suffix_match_threshold,
                        n,
                    )
            else:
                use_suffix = (
                    suffix.match_lens[:num_reqs]
                    >= self.suffix_match_threshold
                )
                suffix_valid_k = torch.where(
                    use_suffix, suffix.num_valid[:num_reqs], 0
                ).to(torch.int32)
                draft_tokens[:num_reqs, :n], valid_slots = (
                    self._merge_suffix_drafts(
                        draft_tokens, suffix, num_reqs, n, use_suffix
                    )
                )
                if need_conf:
                    # Elementwise, sync-free merge: matched suffix rows take their
                    # learned per-slot confidences; other rows keep their own.
                    # The MTP tail is zeroed for non-suffix rows below.
                    conf = self.draft_token_confidence_probs[:num_reqs, :n]
                    suffix_conf = suffix.draft_token_confidence_probs[
                        :num_reqs, :n
                    ].to(conf.dtype)
                    conf.copy_(torch.where(valid_slots, suffix_conf, conf))
                    if n_mtp < n:
                        self.draft_token_confidence_probs[
                            :num_reqs, n_mtp:n
                        ].mul_(
                            valid_slots[:, n_mtp:n].to(
                                self.draft_token_confidence_probs.dtype
                            )
                        )
                do_bridge = (
                    self._draft_bridge_enabled
                    and self._req_states is not None
                    and n >= 3
                    and n_mtp >= 2
                )
            if do_bridge:
                overridden = None
                if (
                    self.draft_logits is not None
                    and self.draft_logits.onehot is not None
                    and not self.use_exact_ze
                ):
                    overridden = self._bridge_mask[:num_reqs]
                apply_draft_bridge(
                    draft_tokens,
                    use_suffix,
                    self._req_states,
                    input_batch.idx_mapping[:num_reqs],
                    num_reqs,
                    n,
                    overridden,
                )
                if overridden is not None:
                    bridged = overridden
        # Mark deterministic delta draft rows for rejection sampling.
        if (
            self.draft_logits is not None
            and self.draft_logits.onehot is not None
            and not self.use_exact_ze
            and not dummy_run
            and not is_profile
            and num_reqs > 0
        ):
            _mark_onehot_draft_rows_kernel[(num_reqs,)](
                self.draft_logits.onehot,
                self.draft_logits.onehot.stride(0),
                input_batch.idx_mapping[:num_reqs],
                suffix_valid_k,
                bridged,
                n_mtp,
                NUM_STEPS=self.num_speculative_steps,
            )
        return draft_tokens
