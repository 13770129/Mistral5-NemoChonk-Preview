# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for W10-14:
1. _all_drafts_grammar_forced exactness across reachable outcomes, mixed
   batches, partial spans, chunked prefill, and env disable gate.
2. Zero-alloc uint64 _single_allowed_token equivalence against bit-exact
   reference across all boundary vocab sizes (0, 1, 31, 32, 33, 63, 64, 65,
   96, 262144), non-contiguous views, multi-bit, and empty masks.
3. AutoregressiveSpeculator.capture prefill_capture_fn forwarding of
   allow_kv_only_bypass=True when _mtp_prefill_row_bypass_graph is enabled."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vllm.v1.structured_output import _single_allowed_token
from vllm.v1.worker.gpu.model_runner import _all_drafts_grammar_forced


def _ref_single_allowed_token(row_u32: np.ndarray, vocab_size: int) -> int:
    if vocab_size <= 0:
        return -1
    found = -1
    for tok in range(vocab_size):
        word = int(row_u32[tok >> 5])
        if (word >> (tok & 31)) & 1:
            if found >= 0:
                return -1
            found = tok
    return found


@pytest.mark.parametrize(
    "vocab_size", [0, 1, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 130]
)
def test_single_allowed_token_exhaustive_boundaries(vocab_size: int):
    n_words = max(1, (vocab_size + 31) // 32)
    row = np.zeros(n_words, dtype=np.uint32)

    # All-zero mask -> -1
    assert _single_allowed_token(row, vocab_size) == -1

    # Every single bit position in [0, vocab_size) + stray high tail bits
    for tok in range(vocab_size):
        row.fill(0)
        row[tok >> 5] |= np.uint32(1 << (tok & 31))
        # Set bits >= vocab_size in the tail word; they must be ignored!
        if vocab_size & 31:
            tail_word_idx = vocab_size >> 5
            high_mask = (~((1 << (vocab_size & 31)) - 1)) & 0xFFFFFFFF
            row[tail_word_idx] |= np.uint32(high_mask)
        assert _single_allowed_token(row, vocab_size) == tok
        assert _single_allowed_token(row, vocab_size) == _ref_single_allowed_token(
            row, vocab_size
        )

    # Multi-bit pairs across w0, later uint64 words, odd u32 word, and tail word
    if vocab_size >= 2:
        pairs = [(0, 1), (0, vocab_size - 1), (vocab_size - 2, vocab_size - 1)]
        if vocab_size > 65:
            pairs.extend([(63, 64), (64, 65), (32, vocab_size - 1)])
        for a, b in pairs:
            row.fill(0)
            row[a >> 5] |= np.uint32(1 << (a & 31))
            row[b >> 5] |= np.uint32(1 << (b & 31))
            assert _single_allowed_token(row, vocab_size) == -1

    # Non-contiguous strided slice fallback
    if vocab_size >= 64:
        mat = np.zeros((n_words, 2), dtype=np.uint32)
        strided = mat[:, 0]
        assert not strided.flags.c_contiguous
        strided[1] = np.uint32(1 << 5)
        assert _single_allowed_token(strided, vocab_size) == 37
        strided[0] = np.uint32(1 << 0)
        assert _single_allowed_token(strided, vocab_size) == -1


def test_single_allowed_token_262k_vocab():
    vocab_size = 262_144
    row = np.zeros(vocab_size // 32, dtype=np.uint32)
    # Full unconstrained bitmask -> fast O(1) -1
    row.fill(np.uint32(0xFFFFFFFF))
    assert _single_allowed_token(row, vocab_size) == -1

    for tok in (0, 1, 31, 32, 63, 64, 131_071, 131_072, 262_143):
        row.fill(0)
        row[tok >> 5] = np.uint32(1 << (tok & 31))
        assert _single_allowed_token(row, vocab_size) == tok
        # Adding a second bit anywhere returns -1
        other = (tok + 137) % vocab_size
        row[other >> 5] |= np.uint32(1 << (other & 31))
        assert _single_allowed_token(row, vocab_size) == -1


def _make_batch(req_ids: list[str], sched_tokens: list[int]):
    return SimpleNamespace(
        num_reqs=len(req_ids),
        req_ids=req_ids,
        num_scheduled_tokens=np.array(sched_tokens, dtype=np.int32),
    )


def test_all_drafts_grammar_forced_cases(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", raising=False)

    # Single request with 4 scheduled tokens (1 + 3 drafts -> outcomes 0..3).
    # Unreachable outcomes 4..7 remain -1, yet bypass MUST trigger!
    forced = np.full((1, 8, 7), -1, dtype=np.int32)
    forced[0, :4, :3] = np.array([[10, 11, 12]] * 4, dtype=np.int32)
    gout = SimpleNamespace(
        structured_output_request_ids=["r0"],
        next_forced_tokens=forced,
    )
    batch = _make_batch(["r0"], [4])
    assert _all_drafts_grammar_forced(batch, gout, 3)

    # Dynamic wide grammar K=7: needs all 7 slots forced across reachable outcomes.
    assert not _all_drafts_grammar_forced(batch, gout, 7)
    forced[0, :4, :7] = 99
    assert _all_drafts_grammar_forced(batch, gout, 7)

    # Single unforced slot in one reachable outcome -> False.
    forced[0, 3, 2] = -1
    assert not _all_drafts_grammar_forced(batch, gout, 3)
    forced[0, 3, 2] = 99

    # Env disable gate VLLM_GRAMMAR_FORCED_MTP_BYPASS=0 -> False.
    monkeypatch.setenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", "0")
    assert not _all_drafts_grammar_forced(batch, gout, 3)
    monkeypatch.setenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", "1")

    # Mixed batch (one non-grammar request) -> False.
    mixed_batch = _make_batch(["r0", "r1"], [4, 4])
    assert not _all_drafts_grammar_forced(mixed_batch, gout, 3)

    # Long/chunked prefill (n_sched > mask_stride) -> False.
    prefill_batch = _make_batch(["r0"], [16])
    assert not _all_drafts_grammar_forced(prefill_batch, gout, 3)

    # K <= 1 -> False (MTP already skips multi-step decode).
    assert not _all_drafts_grammar_forced(batch, gout, 1)
    assert not _all_drafts_grammar_forced(batch, gout, 0)

    # Multi-request batch where all requests are fully forced -> True.
    forced2 = np.full((2, 8, 7), -1, dtype=np.int32)
    forced2[0, :4, :3] = 5
    forced2[1, :2, :3] = 6
    gout2 = SimpleNamespace(
        structured_output_request_ids=["r1", "r0"],  # reversed order
        next_forced_tokens=forced2,
    )
    batch2 = _make_batch(["r0", "r1"], [2, 4])
    assert _all_drafts_grammar_forced(batch2, gout2, 3)


def test_autoregressive_capture_prefill_row_bypass_forwarding():
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        AutoRegressiveSpeculator,
    )

    recorded: list[tuple[bool, object, dict]] = []

    class _FakeMgr:
        use_breakable_cg = False

        def capture(self, fn, *args, **kwargs):
            recorded.append((fn is dummy._prefill, fn, {}))
            fn(1, 4, None, None, None)

    class _NoopBuf:
        def zero_(self):
            return self

        def fill_(self, v):
            return self

    for enabled in (False, True):
        calls: list[dict] = []

        def _fake_prefill(*args, _calls=calls, **kwargs):
            _calls.append(kwargs)

        dummy = SimpleNamespace(
            _mtp_prefill_row_bypass_graph=enabled,
            _prefill=_fake_prefill,
            _prefill_capture_inputs=lambda: (None, None),
            _prefill_capture_slot_mappings=lambda: None,
            prefill_cudagraph_manager=_FakeMgr(),
            decode_cudagraph_manager=None,
            last_token_indices=_NoopBuf(),
            idx_mapping=_NoopBuf(),
            current_draft_step=_NoopBuf(),
            model_state=None,
            block_tables=None,
            kv_cache_config=None,
            max_num_reqs=1,
            on_prefill_begin=lambda n: None,
            on_prefill_end=lambda n: None,
            vllm_config=SimpleNamespace(num_spec_tokens_for_verification=0),
            get_decode_capture_steps=lambda: 0,
        )
        AutoRegressiveSpeculator.capture(dummy)
        is_direct = recorded[-1][0]
        if enabled:
            assert not is_direct
            assert calls == [{"allow_kv_only_bypass": True}]
        else:
            assert is_direct
            assert calls == [{}]
