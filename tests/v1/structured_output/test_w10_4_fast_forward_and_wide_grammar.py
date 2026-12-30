# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Wave 10-4: Rust llguidance fast-forward & wide grammar escalation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from vllm.v1.core.sched.wide_suffix_probe import (
    WideSuffixProbe,
    is_dynamic_wide_grammar_enabled,
)
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
from vllm.v1.utils import ConstantList


class _FakeGrammar(StructuredOutputGrammar):
    """Minimal mock grammar tracking fill_bitmask / accept / rollback counts."""

    def __init__(self, forced_seq: list[int], ff_result: list[int] | None):
        self.forced_seq = list(forced_seq)
        self.ff_result = ff_result
        self.pos = 0
        self.fill_calls = 0
        self.accept_calls = 0
        self.rollback_calls = 0
        self.terminated = False

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        self.accept_calls += 1
        for tok in tokens:
            if self.pos < len(self.forced_seq) and tok == self.forced_seq[self.pos]:
                self.pos += 1
            else:
                return False
        return True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        out: list[int] = []
        p = self.pos
        for tok in tokens:
            if p < len(self.forced_seq) and tok == self.forced_seq[p]:
                out.append(tok)
                p += 1
            else:
                break
        return out

    def rollback(self, num_tokens: int) -> None:
        self.rollback_calls += 1
        self.pos = max(0, self.pos - num_tokens)

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        self.fill_calls += 1
        row = bitmask[batch_index]
        row.zero_()
        if self.pos < len(self.forced_seq):
            tok = self.forced_seq[self.pos]
            u32 = row.numpy().view(np.uint32)
            u32[tok >> 5] |= np.uint32(1 << (tok & 31))
        else:
            row.fill_(-1)

    def is_terminated(self) -> bool:
        return self.terminated

    def reset(self) -> None:
        self.pos = 0

    def fast_forward_tokens(self, max_tokens: int) -> list[int] | None:
        if self.ff_result is None:
            return None
        return self.ff_result[self.pos : self.pos + max_tokens]


def _make_manager(vocab_size: int = 256, max_spec: int = 7) -> StructuredOutputManager:
    mgr = object.__new__(StructuredOutputManager)
    mgr.vllm_config = SimpleNamespace(
        num_spec_tokens_for_verification=max_spec,
        model_config=SimpleNamespace(
            is_diffusion=False,
            get_vocab_size=lambda: vocab_size,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
    )
    mgr._grammar_bitmask = None
    mgr._forced_probe_bitmask = None
    mgr._full_mask = torch.tensor(-1, dtype=torch.int32)
    mgr._grammar_forced_drafts_enabled = True
    mgr.fill_bitmask_parallel_threshold = 128
    mgr.enable_in_reasoning = True
    mgr.reasoner_cls = None
    return mgr


def test_fast_forward_replaces_probe_loop_and_matches_fallback():
    forced = [10, 20, 30, 40, 50, 60]
    g_ff = _FakeGrammar(forced, ff_result=forced)
    g_fb = _FakeGrammar(forced, ff_result=None)

    mgr_ff = _make_manager(vocab_size=256, max_spec=7)
    mgr_fb = _make_manager(vocab_size=256, max_spec=7)

    req_ff = SimpleNamespace(
        structured_output_request=SimpleNamespace(
            grammar=g_ff, reasoning_ended=True, masked_reasoning_end_ids=()
        ),
        _all_token_ids=[],
        prompt_token_ids=[],
    )
    req_fb = SimpleNamespace(
        structured_output_request=SimpleNamespace(
            grammar=g_fb, reasoning_ended=True, masked_reasoning_end_ids=()
        ),
        _all_token_ids=[],
        prompt_token_ids=[],
    )

    bm_ff, nf_ff = mgr_ff.grammar_bitmask_with_forced(
        {"r1": req_ff}, ["r1"], {"r1": [10, 20, 30]}, collect_forced=True
    )
    bm_fb, nf_fb = mgr_fb.grammar_bitmask_with_forced(
        {"r1": req_fb}, ["r1"], {"r1": [10, 20, 30]}, collect_forced=True
    )

    assert bm_ff is not None and bm_fb is not None
    assert np.array_equal(bm_ff, bm_fb)
    assert nf_ff is not None and nf_fb is not None
    assert np.array_equal(nf_ff, nf_fb)
    # Fast-forward path skipped all inner probe fill_bitmask & rollback churn!
    assert g_ff.fill_calls == 4
    assert g_fb.fill_calls > g_ff.fill_calls + 10
    assert g_ff.pos == 0 and g_fb.pos == 0


def test_fast_forward_mismatch_safely_falls_back():
    forced = [10, 20, 30, 40]
    # Bogus ff[0] != forced_bonus (99 != 10) must fall back to exact bitmask loop
    g = _FakeGrammar(forced, ff_result=[99, 88, 77, 66])
    mgr = _make_manager(vocab_size=256, max_spec=4)
    req = SimpleNamespace(
        structured_output_request=SimpleNamespace(
            grammar=g, reasoning_ended=True, masked_reasoning_end_ids=()
        ),
        _all_token_ids=[],
        prompt_token_ids=[],
    )
    _, nf = mgr.grammar_bitmask_with_forced(
        {"r1": req}, ["r1"], {"r1": []}, collect_forced=True
    )
    assert nf is not None
    assert list(nf[0, 0, :3]) == [20, 30, 40]
    assert g.pos == 0


def test_wide_grammar_escalation_and_guards(monkeypatch):
    monkeypatch.delenv("VLLM_DYNAMIC_WIDE_GRAMMAR", raising=False)
    assert not is_dynamic_wide_grammar_enabled()

    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_GRAMMAR", "1")
    assert is_dynamic_wide_grammar_enabled()
    probe = WideSuffixProbe(base_k=3, min_match=4, window=1024)

    # 1) Novel tokens, but grammar guarantees 5 forced tokens -> K=7
    g_long = _FakeGrammar([1, 2, 3, 4, 5, 6], ff_result=[1, 2, 3, 4, 5, 6])
    req_long = SimpleNamespace(
        all_token_ids=ConstantList([100, 101, 102, 103, 104, 105, 106, 107]),
        num_output_tokens=5,
        max_tokens=256,
        is_prefill_chunk=False,
        use_structured_output=True,
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(
            grammar=g_long, reasoner=None, reasoning_ended=None
        ),
    )
    assert probe.choose_spec_tokens({"r1": 4}, {"r1": req_long}, wide_k=7) == 7

    # 2) While still reasoning (reasoner & reasoning_ended=False) -> base_k
    req_thinking = SimpleNamespace(
        all_token_ids=ConstantList([100, 101, 102, 103, 104, 105, 106, 107]),
        num_output_tokens=5,
        max_tokens=256,
        is_prefill_chunk=False,
        use_structured_output=True,
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(
            grammar=g_long, reasoner=object(), reasoning_ended=False
        ),
    )
    assert probe.choose_spec_tokens({"r2": 4}, {"r2": req_thinking}, wide_k=7) == 3

    # 3) Short forced span (<=4) with NO suffix repeat -> stays base_k
    g_short = _FakeGrammar([1, 2, 3], ff_result=[1, 2, 3])
    req_short = SimpleNamespace(
        all_token_ids=ConstantList([100, 101, 102, 103, 104, 105, 106, 107]),
        num_output_tokens=5,
        max_tokens=256,
        is_prefill_chunk=False,
        use_structured_output=True,
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(
            grammar=g_short, reasoner=None, reasoning_ended=True
        ),
    )
    assert probe.choose_spec_tokens({"r3": 4}, {"r3": req_short}, wide_k=7) == 3

    # 4) Repeated JSON array key 4-gram suffix match -> escalates K=7 even when ff=[]
    g_empty = _FakeGrammar([], ff_result=[])
    rep_toks = list(range(10, 30)) + [99, 10, 11, 12, 13]
    req_rep = SimpleNamespace(
        all_token_ids=ConstantList(rep_toks),
        num_output_tokens=10,
        max_tokens=256,
        is_prefill_chunk=False,
        use_structured_output=True,
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(
            grammar=g_empty, reasoner=None, reasoning_ended=True
        ),
    )
    assert probe.choose_spec_tokens({"r4": 4}, {"r4": req_rep}, wide_k=7) == 7


def test_real_guidance_grammar_fast_forward_and_canonical_guard():
    import json
    from concurrent.futures import Future

    import llguidance
    from llguidance import torch as llguidance_torch

    from vllm.v1.structured_output import _single_allowed_token
    from vllm.v1.structured_output.backend_guidance import GuidanceGrammar
    from vllm.v1.structured_output.request import StructuredOutputRequest

    # Minimal synthetic canonical byte-level tokenizer for fast CPU testing.
    class _ByteTok:
        eos_token_id = 128
        bos_token_id = None
        tokens = [bytes([i]) for i in range(128)] + [b"<eos>"]
        special_token_ids = [128]

        def __call__(self, data: bytes) -> list[int]:
            return list(data)

    bt = _ByteTok()
    vocab = bt.tokens
    eos_id = bt.eos_token_id
    ll_tok = llguidance.LLTokenizer(llguidance.TokenizerWrapper(bt))
    assert ll_tok.is_canonical

    schema = json.dumps(
        {
            "type": "object",
            "properties": {"long_key_name": {"type": "boolean"}},
            "required": ["long_key_name"],
            "additionalProperties": False,
        }
    )
    compiled = llguidance.LLMatcher.grammar_from_json_schema(schema)
    g = GuidanceGrammar(
        ll_matcher=llguidance.LLMatcher(ll_tok, compiled),
        ll_tokenizer=ll_tok,
        vocab_size=len(vocab),
    )

    sample = b'{"long_key_name":true}'
    sample_ids = list(sample)
    bm = torch.empty((1, (len(vocab) + 31) // 32), dtype=torch.int32)
    saw_long_ff = False
    for tid in sample_ids:
        ff = g.fast_forward_tokens(8)
        llguidance_torch.fill_next_token_bitmask(g.ll_matcher, bm, 0)
        single = _single_allowed_token(bm[0].numpy().view(np.uint32), len(vocab))
        if ff:
            assert single == ff[0]
            if len(ff) >= 5:
                saw_long_ff = True
        assert g.accept_tokens("r_real", [tid])
    assert saw_long_ff

    # At terminal stopped state, fast_forward_tokens returns [] (not None).
    assert g.ll_matcher.is_stopped()
    assert g.fast_forward_tokens(8) == []

    # Non-canonical tokenizer guard must return None so fallback loop runs.
    g_noncanon = GuidanceGrammar(
        ll_matcher=llguidance.LLMatcher(ll_tok, compiled),
        ll_tokenizer=SimpleNamespace(is_canonical=False, eos_token=eos_id),
        vocab_size=len(vocab),
    )
    assert g_noncanon.fast_forward_tokens(8) is None

    # Pending Future, Exception, terminated grammar, and VLLM_GRAMMAR_FORCED_DRAFTS=0.
    pending: Future = Future()
    sreq_pending = SimpleNamespace(grammar=None, _grammar=pending)
    req_pending = SimpleNamespace(structured_output_request=sreq_pending)
    assert not WideSuffixProbe._grammar_has_wide_forced(req_pending, 3, 7)

    sreq_real = StructuredOutputRequest(params=SimpleNamespace())
    sreq_real.grammar = pending
    assert sreq_real.grammar is None
    assert not WideSuffixProbe._grammar_has_wide_forced(
        SimpleNamespace(structured_output_request=sreq_real), 3, 7
    )

    sreq_err = SimpleNamespace(grammar=RuntimeError("bad"))
    assert not WideSuffixProbe._grammar_has_wide_forced(
        SimpleNamespace(structured_output_request=sreq_err), 3, 7
    )

    g_term = _FakeGrammar([1, 2, 3, 4, 5, 6], ff_result=[1, 2, 3, 4, 5, 6])
    g_term.terminated = True
    assert not WideSuffixProbe._grammar_has_wide_forced(
        SimpleNamespace(structured_output_request=SimpleNamespace(grammar=g_term)),
        3,
        7,
    )


def test_wide_grammar_forced_disabled_by_env(monkeypatch):
    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_GRAMMAR", "1")
    monkeypatch.setenv("VLLM_GRAMMAR_FORCED_DRAFTS", "0")
    probe = WideSuffixProbe(base_k=3, min_match=4, window=1024)
    g_long = _FakeGrammar([1, 2, 3, 4, 5, 6], ff_result=[1, 2, 3, 4, 5, 6])
    req = SimpleNamespace(
        all_token_ids=ConstantList([100, 101, 102, 103, 104, 105, 106, 107]),
        num_output_tokens=5,
        max_tokens=256,
        is_prefill_chunk=False,
        use_structured_output=True,
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(
            grammar=g_long, reasoner=None, reasoning_ended=True
        ),
    )
    assert probe.choose_spec_tokens({"r1": 4}, {"r1": req}, wide_k=7) == 3
