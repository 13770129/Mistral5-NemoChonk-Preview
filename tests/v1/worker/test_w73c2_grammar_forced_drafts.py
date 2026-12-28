# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W7-3C-2 grammar-forced deterministic-span drafts."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.structured_output import (
    StructuredOutputManager,
    _single_allowed_token,
)
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
from vllm.v1.worker.gpu.sample.batch_shard import _shard_grammar_output


class _FakeSequenceGrammar(StructuredOutputGrammar):
    """Deterministic finite sequence grammar: step s allows `allowed[s]`."""

    def __init__(self, allowed: list[list[int]]):
        self.allowed = allowed
        self.pos = 0

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        for t in tokens:
            if self.pos >= len(self.allowed) or t not in self.allowed[self.pos]:
                return False
            self.pos += 1
        return True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        out = []
        p = self.pos
        for t in tokens:
            if p >= len(self.allowed) or t not in self.allowed[p]:
                break
            out.append(t)
            p += 1
        return out

    def rollback(self, num_tokens: int) -> None:
        assert 0 <= num_tokens <= self.pos
        self.pos -= num_tokens

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        bitmask[batch_index].zero_()
        if self.pos >= len(self.allowed):
            return
        row = bitmask[batch_index].numpy().view(np.uint32)
        for t in self.allowed[self.pos]:
            row[t >> 5] |= np.uint32(1 << (t & 31))

    def is_terminated(self) -> bool:
        return self.pos >= len(self.allowed)

    def reset(self) -> None:
        self.pos = 0


def test_single_allowed_token_handles_exact_multi_zero_and_tail_padding() -> None:
    # Exact multiple of 32 vocab
    row = np.zeros(4, dtype=np.uint32)
    assert _single_allowed_token(row, 128) == -1
    row[2] = np.uint32(1 << 5)
    assert _single_allowed_token(row, 128) == 69
    row[2] |= np.uint32(1 << 6)
    assert _single_allowed_token(row, 128) == -1

    # Non-multiple-of-32 vocab with dirty padding bits above vocab_size
    row_pad = np.zeros(2, dtype=np.uint32)
    row_pad[0] = np.uint32(1 << 3)
    row_pad[1] = np.uint32(0xFFFF0000)  # padding bits >= 40 (tail_bits=8)
    assert _single_allowed_token(row_pad, 40) == 3
    row_pad[0] = 0
    row_pad[1] = np.uint32(0xFFFF0000 | (1 << 7))  # token 39 + dirty pad bits
    assert _single_allowed_token(row_pad, 40) == 39
    row_pad[1] = np.uint32(0xFFFF0000)  # only padding bits set
    assert _single_allowed_token(row_pad, 40) == -1


def _make_manager(vocab_size: int = 128, k: int = 3) -> StructuredOutputManager:
    mgr = object.__new__(StructuredOutputManager)
    mgr.vllm_config = SimpleNamespace(
        num_spec_tokens_for_verification=k,
        model_config=SimpleNamespace(
            is_diffusion=False, get_vocab_size=lambda: vocab_size
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    mgr._grammar_bitmask = None
    mgr._forced_probe_bitmask = None
    mgr._full_mask = torch.tensor(-1, dtype=torch.int32)
    mgr._grammar_forced_drafts_enabled = True
    mgr.fill_bitmask_parallel_threshold = 128
    mgr.enable_in_reasoning = True
    mgr.reasoner_cls = None
    return mgr


def test_grammar_bitmask_with_forced_extracts_and_rolls_back_cleanly() -> None:
    # Sequence: pos 0 -> forced [10], pos 1 -> forced [20], pos 2 -> forced [30],
    # pos 3 -> forced [40], pos 4 -> free [50, 51], pos 5 -> forced [60]
    grammar = _FakeSequenceGrammar([[10], [20], [30], [40], [50, 51], [60]])
    req = SimpleNamespace(
        use_structured_output=True,
        structured_output_request=SimpleNamespace(
            grammar=grammar,
            reasoning_ended=True,
            masked_reasoning_end_ids=(),
        ),
    )
    mgr = _make_manager(vocab_size=128, k=3)

    # Scheduled spec tokens [10, 20, 30] match pos 0, 1, 2
    bitmask, forced = mgr.grammar_bitmask_with_forced(
        {"r0": req}, ["r0"], {"r0": [10, 20, 30]}
    )
    # Grammar FSM must be rolled back to exact starting state pos == 0!
    assert grammar.pos == 0
    assert bitmask is not None and bitmask.shape == (4, 4)
    assert forced is not None and forced.shape == (1, 4, 3)

    # Outcome i=0 (bonus=10 at pos 0) -> forced pos 1,2,3 = [20, 30, 40]
    assert forced[0, 0].tolist() == [20, 30, 40]
    # Outcome i=1 (accepted 10, bonus=20) -> pos 2,3 forced, pos 4 free
    assert forced[0, 1].tolist() == [30, 40, -1]
    # Outcome i=2 (accepted 10,20, bonus=30) -> pos 3 forced, pos 4 free
    assert forced[0, 2].tolist() == [40, -1, -1]
    # Outcome i=3 (accepted 10,20,30, bonus=40) -> pos 4 free
    assert forced[0, 3].tolist() == [-1, -1, -1]

    # When disabled via flag, returns (bitmask, None) with identical bitmask.
    mgr._grammar_forced_drafts_enabled = False
    bm_off, forced_off = mgr.grammar_bitmask_with_forced(
        {"r0": req}, ["r0"], {"r0": [10, 20, 30]}
    )
    assert grammar.pos == 0
    assert forced_off is None
    assert np.array_equal(bitmask, bm_off)


def test_grammar_bitmask_with_forced_returns_none_when_no_forced_spans() -> None:
    grammar = _FakeSequenceGrammar([[1, 2], [3, 4], [5, 6]])
    req = SimpleNamespace(
        use_structured_output=True,
        structured_output_request=SimpleNamespace(
            grammar=grammar,
            reasoning_ended=True,
            masked_reasoning_end_ids=(),
        ),
    )
    mgr = _make_manager(vocab_size=128, k=3)
    bitmask, forced = mgr.grammar_bitmask_with_forced(
        {"r0": req}, ["r0"], {"r0": [1, 3]}
    )
    assert grammar.pos == 0
    assert bitmask is not None
    assert forced is None


def test_shard_grammar_output_preserves_next_forced_tokens() -> None:
    bm = np.arange(8 * 4, dtype=np.int32).reshape(8, 4)
    nf = np.arange(2 * 4 * 3, dtype=np.int32).reshape(2, 4, 3)
    go = GrammarOutput(["r0", "r1"], bm, nf)
    sharded = _shard_grammar_output(go, ["r1"])
    assert sharded is not None
    assert sharded.structured_output_request_ids == ["r1"]
    assert sharded.next_forced_tokens is not None
    assert np.array_equal(sharded.next_forced_tokens, nf[1:2])


class _BoundedRollbackGrammar(_FakeSequenceGrammar):
    """Enforces xgrammar/outlines bounded rollback ring of depth `max_rollback`."""

    def __init__(self, allowed: list[list[int]], max_rollback: int):
        super().__init__(allowed)
        self.max_rollback = max_rollback
        self.history_len = 0
        self.peak_depth = 0

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        ok = super().accept_tokens(request_id, tokens)
        if ok:
            self.history_len += len(tokens)
            self.peak_depth = max(self.peak_depth, self.history_len)
            if self.history_len > self.max_rollback:
                raise RuntimeError(
                    f"Rollback ring overflow: depth={self.history_len} > "
                    f"max_rollback={self.max_rollback}"
                )
        return ok

    def rollback(self, num_tokens: int) -> None:
        if num_tokens > self.history_len:
            raise RuntimeError(
                f"Rollback underflow: {num_tokens} > {self.history_len}"
            )
        super().rollback(num_tokens)
        self.history_len -= num_tokens


def test_bounded_rollback_2k_fits_full_forced_span() -> None:
    # 7 consecutive forced tokens with K=3 -> peak simultaneous depth is
    # state_advancements=3 + extra_adv=3 == 6 == 2*K.
    k = 3
    grammar = _BoundedRollbackGrammar(
        [[10], [20], [30], [40], [50], [60], [70]], max_rollback=2 * k
    )
    req = SimpleNamespace(
        use_structured_output=True,
        structured_output_request=SimpleNamespace(
            grammar=grammar,
            reasoning_ended=True,
            masked_reasoning_end_ids=(),
        ),
    )
    mgr = _make_manager(vocab_size=128, k=k)
    bitmask, forced = mgr.grammar_bitmask_with_forced(
        {"r0": req}, ["r0"], {"r0": [10, 20, 30]}
    )
    assert bitmask is not None and forced is not None
    assert grammar.pos == 0 and grammar.history_len == 0
    assert grammar.peak_depth == 2 * k
    assert forced[0, 3].tolist() == [50, 60, 70]

