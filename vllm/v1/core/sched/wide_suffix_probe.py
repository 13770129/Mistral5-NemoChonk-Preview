# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side dynamic wide suffix escalation (Wave 10-3 / P1+M1).

When `VLLM_DYNAMIC_WIDE_SUFFIX=1` and `num_speculative_tokens > base_k` (e.g.,
`num_speculative_tokens=7`, `base_k=3`, `VLLM_MTP_MAX_STEPS=3`), the scheduler
runs at `base_k` (`M=4`) by default so unseen chat/reasoning pays zero extra
verify tokens or MoE activations, and dynamically escalates to `wide_k` (`M=8`)
ONLY on single-request decode steps whose recent token tail has a verified
exact `>= min_match`-token suffix match with enough continuation tokens in the
request's own prompt/output history.

Strictly 100% lossless: only adjusts the speculative draft width
`num_spec_tokens_to_schedule`; target verification remains exact.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


def is_dynamic_wide_suffix_enabled() -> bool:
    return os.environ.get("VLLM_DYNAMIC_WIDE_SUFFIX", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def is_dynamic_wide_grammar_enabled() -> bool:
    return os.environ.get("VLLM_DYNAMIC_WIDE_GRAMMAR", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def get_dynamic_wide_suffix_base_k() -> int:
    try:
        val = int(os.environ.get("VLLM_DYNAMIC_WIDE_SUFFIX_BASE_K", "3"))
    except ValueError:
        val = 3
    return max(1, val)


@dataclass
class _ReqSuffixIndex:
    index: dict[tuple[int, int, int, int], int] = field(default_factory=dict)
    indexed_upto: int = 0


class WideSuffixProbe:
    """Bounded-memory O(1) incremental 4-gram tail probe for dynamic wide K."""

    _KEY_LEN = 4

    def __init__(
        self,
        base_k: int | None = None,
        min_match: int | None = None,
        window: int | None = None,
        max_entries_per_req: int = 32768,
    ) -> None:
        if base_k is None:
            base_k = get_dynamic_wide_suffix_base_k()
        if min_match is None:
            min_match = int(
                os.environ.get(
                    "VLLM_DYNAMIC_WIDE_SUFFIX_MIN_MATCH",
                    os.environ.get("VLLM_MTP_SUFFIX_MIN_MATCH", "4"),
                )
            )
        if window is None:
            window = int(
                os.environ.get("VLLM_DYNAMIC_WIDE_SUFFIX_WINDOW", "8192")
            )
        self.base_k = max(1, base_k)
        self.min_match = max(self._KEY_LEN, min_match)
        self.window = max(256, window)
        self.max_entries_per_req = max(self.window, max_entries_per_req)
        self.enable_wide_grammar = is_dynamic_wide_grammar_enabled()
        self._grammar_forced_drafts_enabled = (
            os.environ.get("VLLM_GRAMMAR_FORCED_DRAFTS", "1")
            .strip()
            .lower()
            not in ("0", "false", "no")
        )
        self._reqs: dict[str, _ReqSuffixIndex] = {}

    @staticmethod
    def _grammar_has_wide_forced(
        request: Any, base_k: int, wide_k: int
    ) -> bool:
        """True when a compiled grammar guarantees >= base_k+1 forced draft
        tokens (i.e. >= base_k+2 total forced tokens including the current
        bonus position) without mutating grammar state."""
        sreq = getattr(request, "structured_output_request", None)
        if sreq is None:
            return False
        if (
            getattr(sreq, "reasoner", None) is not None
            and getattr(sreq, "reasoning_ended", None) is not True
        ):
            return False
        grammar = getattr(sreq, "grammar", None)
        if grammar is None or not hasattr(grammar, "fast_forward_tokens"):
            return False
        if getattr(grammar, "is_terminated", lambda: False)():
            return False
        ff = grammar.fast_forward_tokens(wide_k + 1)
        return ff is not None and len(ff) >= base_k + 2

    def discard(self, req_ids: Iterable[str]) -> None:
        for req_id in req_ids:
            self._reqs.pop(req_id, None)

    def _update_and_match(self, req_id: str, toks: Any) -> bool:
        n = len(toks)
        if n < self.min_match + self.base_k + 1:
            return False

        state = self._reqs.get(req_id)
        if state is None:
            state = _ReqSuffixIndex()
            # Cap initial indexing to the trailing `window` tokens so 1M-ctx
            # prompts never incur large CPU setup latency.
            state.indexed_upto = max(self._KEY_LEN, n - self.window)
            self._reqs[req_id] = state
        elif (
            len(state.index) + max(0, (n - 1) - state.indexed_upto)
            > self.max_entries_per_req
            or state.indexed_upto > n - 1
        ):
            # Keep memory strictly bounded on very long generations and reset
            # cleanly if a resumable streaming session truncates token history.
            state.index.clear()
            state.indexed_upto = max(self._KEY_LEN, n - self.window)

        # Index 4-grams ending at positions p in [indexed_upto, n - 2].
        # Stopping at n - 2 ensures:
        #   1) the current tail ending at n never matches itself, and
        #   2) repeated calls at the same `n` (AsyncScheduler 1-step lag) are
        #      idempotent and preserve earlier matches.
        target_upto = n - 1
        idx = state.index
        p = state.indexed_upto
        while p < target_upto:
            idx[(toks[p - 4], toks[p - 3], toks[p - 2], toks[p - 1])] = p
            p += 1
        if target_upto > state.indexed_upto:
            state.indexed_upto = target_upto

        tail = (toks[n - 4], toks[n - 3], toks[n - 2], toks[n - 1])
        prev_end = idx.get(tail)
        if prev_end is None:
            return False

        # Require enough continuation tokens after prev_end to beat base_k.
        if n - prev_end < self.base_k + 1:
            return False

        # Verify extended prefix when min_match > 4.
        if self.min_match > self._KEY_LEN:
            if prev_end < self.min_match:
                return False
            for off in range(self._KEY_LEN + 1, self.min_match + 1):
                if toks[prev_end - off] != toks[n - off]:
                    return False
        return True

    def choose_spec_tokens(
        self,
        num_scheduled_tokens: Mapping[str, int],
        requests: Mapping[str, Any],
        wide_k: int,
    ) -> int:
        base_k = min(self.base_k, wide_k)
        if wide_k <= base_k or len(num_scheduled_tokens) != 1:
            return base_k

        req_id, sched_toks = next(iter(num_scheduled_tokens.items()))
        request = requests.get(req_id)
        if request is None:
            return base_k
        if getattr(request, "is_prefill_chunk", False):
            return base_k
        use_so = bool(getattr(request, "use_structured_output", False))
        if use_so and not self.enable_wide_grammar:
            return base_k
        # Only escalate once decoding has started (never on prefill steps).
        num_out = getattr(request, "num_output_tokens", 0)
        if num_out <= 0 or sched_toks > wide_k + 1:
            return base_k
        # Don't waste wide drafts when the request is about to hit max_tokens.
        max_tokens = getattr(request, "max_tokens", None)
        placeholders = getattr(request, "num_output_placeholders", 0)
        if (
            max_tokens is not None
            and (max_tokens - (num_out + placeholders)) <= base_k + 1
        ):
            return base_k

        if (
            use_so
            and self._grammar_forced_drafts_enabled
            and self._grammar_has_wide_forced(request, base_k, wide_k)
        ):
            return wide_k

        toks = getattr(request, "all_token_ids", None)
        if toks is None:
            return base_k
        return wide_k if self._update_and_match(req_id, toks) else base_k
