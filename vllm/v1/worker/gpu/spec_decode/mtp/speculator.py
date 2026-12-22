# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.draft_bridge import apply_draft_bridge
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False

    def __init__(self, vllm_config, device, req_states=None):
        super().__init__(vllm_config, device)
        self._req_states = req_states
        self._draft_bridge_enabled = os.environ.get(
            "VLLM_DRAFT_BRIDGE", "1"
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
        self.suffix_speculator = None
        if os.environ.get("VLLM_MTP_SUFFIX_HYBRID") == "1":
            assert req_states is not None
            assert not getattr(self, "use_draft_logits", False)
            self.suffix_speculator = SuffixSpeculator(
                vllm_config, device, req_states
            )
            self.suffix_match_threshold = int(
                os.environ.get("VLLM_MTP_SUFFIX_MIN_MATCH", "4")
            )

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

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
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

    def reset_state(self):
        super().reset_state()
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

        # Adapt the MTP draft depth from a host-side acceptance mirror when
        # one exists. Never sync the GPU just to read acceptance; without a
        # host mirror, keep the configured maximum depth.
        if (
            self.adaptive_mtp
            and not dummy_run
            and not is_profile
            and self.mtp_max_steps > self.mtp_min_steps
        ):
            num_rejected_np = getattr(input_batch, "num_rejected_np", None)
            num_sampled_np = getattr(input_batch, "num_sampled_np", None)
            if num_rejected_np is not None and num_sampled_np is not None:
                num_accepted = (num_sampled_np - 1).clip(min=0).sum()
                num_rejected = int(num_rejected_np.sum())
                num_drafted = int(num_accepted) + num_rejected
                if num_drafted > 0:
                    self._acc_ema = 0.9 * self._acc_ema + 0.1 * (
                        int(num_accepted) / num_drafted
                    )
                    if self._acc_ema >= 0.75:
                        self._cur_mtp_steps = min(
                            self._cur_mtp_steps + 1, self.mtp_max_steps
                        )
                    elif self._acc_ema <= 0.55:
                        self._cur_mtp_steps = max(
                            self._cur_mtp_steps - 1, self.mtp_min_steps
                        )
            else:
                # No host mirror: keep the maximum depth, no host sync.
                self._cur_mtp_steps = self.mtp_max_steps
            self._prev_mtp_steps = self._cur_mtp_steps
        n_mtp = min(n, self._cur_mtp_steps)

        if suffix is not None and not dummy_run and not is_profile:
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
        num_reqs = input_batch.num_reqs
        if n > 0 and n_mtp < n:
            # Fill MTP tail with valid token ID 0 (<unk>) even on warmup/dummy_run
            # so target embed_tokens never hits an OOB gather; rejection sampling
            # remains 100% strictly lossless.
            draft_tokens[:num_reqs, n_mtp:n] = 0
        if suffix is not None and not dummy_run and not is_profile:
            if n > 0:
                use_suffix = (
                    suffix.match_lens[:num_reqs]
                    >= self.suffix_match_threshold
                )
                draft_tokens[:num_reqs, :n] = torch.where(
                    use_suffix.unsqueeze(1),
                    suffix.drafts[:num_reqs, :n].clamp(min=0),
                    draft_tokens[:num_reqs, :n],
                )
                if (
                    n_mtp < n
                    and getattr(self, "enable_adaptive_verification", False)
                    and hasattr(self, "draft_token_confidence_probs")
                ):
                    self.draft_token_confidence_probs[:num_reqs, n_mtp:n][
                        ~use_suffix
                    ] = 0.0
                if (
                    self._draft_bridge_enabled
                    and self._req_states is not None
                    and n >= 3
                    and (self.draft_logits is None or self.use_exact_ze)
                ):
                    apply_draft_bridge(
                        draft_tokens,
                        use_suffix,
                        self._req_states,
                        input_batch.idx_mapping[:num_reqs],
                        num_reqs,
                        n,
                    )
        return draft_tokens
