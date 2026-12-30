# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for W9-1: opt-in gigatoken Tekken/HF acceleration, segment
LRU prefix cache, and Mistral [TOOL_CALLS] llguidance slices."""

from __future__ import annotations

import concurrent.futures
import copy
import json
from pathlib import Path

import pytest

TEKKEN_MODEL_DIR = Path("/models/NemoChonk-Nano-95B-A7B-Preview")


def _has_gigatoken() -> bool:
    try:
        import gigatoken  # noqa: F401

        return True
    except ImportError:
        return False


def test_segment_encode_cache_exact_and_eviction():
    from vllm.tokenizers.gigatoken import _SegmentEncodeCache

    cache = _SegmentEncodeCache(max_bytes=4096, min_chars=8)
    assert cache.get("short") is None
    cache.put("short", [1, 2, 3])
    assert cache.get("short") is None

    s1 = "a" * 32
    s2 = "b" * 32
    cache.put(s1, [1001, 1002, 1003])
    assert cache.get(s1) == [1001, 1002, 1003]
    cache.put(s2, [2001, 2002])
    assert cache.get(s2) == [2001, 2002]
    # Mutating returned list must not corrupt cache.
    got = cache.get(s1)
    assert got is not None
    got.append(9999)
    assert cache.get(s1) == [1001, 1002, 1003]

    # Non-ASCII UCS-4 strings accounted via sys.getsizeof (no 4x undercount).
    emoji_s = "🚀" * 400
    cache.put(emoji_s, [1, 2])
    assert cache._cur_bytes <= cache._max_bytes


def test_hf_truncation_resolution_rules():
    from vllm.tokenizers.gigatoken import _resolve_hf_truncation

    assert _resolve_hf_truncation(False, 16) == (True, None)
    assert _resolve_hf_truncation("do_not_truncate", 16) == (True, None)
    assert _resolve_hf_truncation(None, None) == (True, None)
    assert _resolve_hf_truncation(None, 16) == (True, 16)
    assert _resolve_hf_truncation(True, 16) == (True, 16)
    assert _resolve_hf_truncation("longest_first", 16) == (True, 16)
    assert _resolve_hf_truncation("only_first", 16) == (True, 16)
    # Must fall back to HF for model_max_length / 0 / unsupported strategy.
    assert _resolve_hf_truncation(True, None) == (False, None)
    assert _resolve_hf_truncation(True, 0) == (False, None)
    assert _resolve_hf_truncation("only_second", 16) == (False, None)


def test_envs_compile_factors_ignores_w91_flags():
    import vllm.envs as envs

    f0 = envs.compile_factors()
    for name in (
        "VLLM_USE_GIGATOKEN",
        "VLLM_GIGATOKEN_MIN_BYTES",
        "VLLM_GIGATOKEN_CACHE_MB",
        "VLLM_GIGATOKEN_STRICT",
        "VLLM_GIGATOKEN_PARALLEL",
        "VLLM_MISTRAL_ENCODE_CACHE_MB",
        "VLLM_LLG_MISTRAL_SLICES",
    ):
        assert name not in f0


@pytest.mark.skipif(
    not (TEKKEN_MODEL_DIR / "tekken.json").is_file(),
    reason="NemoChonk tekken.json not present in container",
)
def test_mistral_llguidance_slices_bit_exact(monkeypatch):
    import llguidance
    from mistral_common.guidance.tokenizer import from_mistral_tokenizer

    from vllm.tokenizers.mistral import MistralTokenizer

    monkeypatch.setenv("VLLM_LLG_MISTRAL_SLICES", "1")
    monkeypatch.setenv("VLLM_USE_GIGATOKEN", "0")
    monkeypatch.setenv("VLLM_MISTRAL_ENCODE_CACHE_MB", "0")
    tok = MistralTokenizer.from_pretrained(str(TEKKEN_MODEL_DIR))

    ll_default = from_mistral_tokenizer(tok.mistral)
    ll_sliced = tok.llg_tokenizer
    assert ll_sliced.vocab_size == ll_default.vocab_size == 262144

    # Test JSON schema + Lark grammar stepping through text -> [TOOL_CALLS] -> JSON.
    g_json = llguidance.grammar_from(
        "json_schema",
        json.dumps(
            {
                "type": "object",
                "properties": {
                    "thought": {"type": "string"},
                    "action": {"type": "string", "enum": ["search", "run"]},
                },
                "required": ["thought", "action"],
                "additionalProperties": False,
            }
        ),
    )
    g_lark = llguidance.grammar_from(
        "lark",
        r"""
start: text "[TOOL_CALLS]" json_obj
text: /[^<\[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]+/
json_obj: %json {"type": "object", "properties": {"k": {"type": "string"}}}
""",
    )

    for gram, seq in (
        (g_json, '{"thought": "hello world", "action": "run"}'),
        (g_lark, 'Thinking step 1\nnext line[TOOL_CALLS]{"k": "val"}'),
    ):
        m_ref = llguidance.LLMatcher(ll_default, gram)
        m_opt = llguidance.LLMatcher(ll_sliced, gram)
        assert not m_ref.get_error()
        assert not m_opt.get_error()
        assert m_opt.compute_bitmask() == m_ref.compute_bitmask()
        for tid in tok.tokenizer.encode(seq, bos=False, eos=False):
            r_ok = m_ref.consume_token(tid)
            o_ok = m_opt.consume_token(tid)
            assert o_ok == r_ok
            if not o_ok or m_opt.is_stopped():
                break
            assert m_opt.compute_bitmask() == m_ref.compute_bitmask()


@pytest.mark.skipif(
    not ((TEKKEN_MODEL_DIR / "tekken.json").is_file() and _has_gigatoken()),
    reason="Requires NemoChonk tekken.json and gigatoken",
)
def test_mistral_gigatoken_bit_exact_and_thread_safe(monkeypatch):
    from vllm.tokenizers.mistral import MistralTokenizer

    monkeypatch.setenv("VLLM_USE_GIGATOKEN", "0")
    monkeypatch.setenv("VLLM_MISTRAL_ENCODE_CACHE_MB", "0")
    ref_tok = MistralTokenizer.from_pretrained(str(TEKKEN_MODEL_DIR))

    monkeypatch.setenv("VLLM_USE_GIGATOKEN", "1")
    monkeypatch.setenv("VLLM_MISTRAL_ENCODE_CACHE_MB", "16")
    monkeypatch.setenv("VLLM_GIGATOKEN_CACHE_MB", "32")
    gt_tok = MistralTokenizer.from_pretrained(str(TEKKEN_MODEL_DIR))
    assert getattr(gt_tok.tokenizer, "_vllm_encode_accelerated", False)
    assert getattr(gt_tok.tokenizer, "_vllm_gigatoken_bpe", None) is not None

    samples = [
        "",
        "Hello, world!",
        "[INST] <s> [/INST] [THINK] 1234567 9876543210 [/THINK] [TOOL_CALLS]",
        "日本語 🚀 Привет العربية —–…≤≥≠≈∞ " * 40,
        "def foo(x):\n    return x * 2\n" * 200,
        "lone surrogate \ud800 fallback check",
    ]
    for s in samples:
        for bos in (False, True):
            for eos in (False, True):
                assert gt_tok.tokenizer.encode(s, bos=bos, eos=eos) == (
                    ref_tok.tokenizer.encode(s, bos=bos, eos=eos)
                )

    # Non-string input must raise like native Tekkenizer (not silently return []).
    with pytest.raises((TypeError, ValueError)):
        gt_tok.tokenizer.encode(None, bos=False, eos=False)  # type: ignore[arg-type]

    # Chat template parity (multi-turn with repeated system prompt).
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant. " * 40},
        {"role": "user", "content": "Write quicksort in Python.\n" * 30},
        {"role": "assistant", "content": "```python\ndef qs(a): return a\n```\n" * 20},
        {"role": "user", "content": "Now optimize it for 1234567890 elements [INST]!"},
    ]
    ref_chat = ref_tok.apply_chat_template(messages, add_generation_prompt=True)
    gt_chat_1 = gt_tok.apply_chat_template(messages, add_generation_prompt=True)
    gt_chat_2 = gt_tok.apply_chat_template(messages, add_generation_prompt=True)
    assert gt_chat_1 == ref_chat
    assert gt_chat_2 == ref_chat

    # Concurrent 4-thread safety (matches BaseRenderer._executor).
    def _worker(idx: int) -> bool:
        s = samples[idx % (len(samples) - 1)]
        return gt_tok.tokenizer.encode(s, bos=False, eos=False) == (
            ref_tok.tokenizer.encode(s, bos=False, eos=False)
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker, range(32)))
    assert all(results)


@pytest.mark.skipif(not _has_gigatoken(), reason="Requires gigatoken")
def test_hf_gigatoken_cached_pool_vocab_mutation_and_truncation(monkeypatch):
    from tokenizers import Tokenizer as RustTokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast

    from vllm.tokenizers.gigatoken import maybe_accelerate_hf_tokenizer
    from vllm.tokenizers.hf import get_cached_tokenizer, maybe_make_thread_pool

    # Build a tiny offline GPT-2 style ByteLevel BPE fast tokenizer.
    rust_tok = RustTokenizer(BPE())
    rust_tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    rust_tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=320,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=ByteLevel.alphabet(),
    )
    rust_tok.train_from_iterator(
        [
            "Hello, world! 1234567 quick brown fox jumps over the lazy dog.",
            "def foo(x): return x + 1\n" * 20,
        ],
        trainer=trainer,
    )
    raw = PreTrainedTokenizerFast(
        tokenizer_object=rust_tok,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
    )
    ref = copy.deepcopy(raw)
    cached = get_cached_tokenizer(raw)

    monkeypatch.setenv("VLLM_USE_GIGATOKEN", "1")
    monkeypatch.setenv("VLLM_GIGATOKEN_CACHE_MB", "16")
    monkeypatch.setenv("VLLM_GIGATOKEN_STRICT", "1")
    wrapped = maybe_accelerate_hf_tokenizer(cached)
    assert getattr(wrapped, "_vllm_gigatoken_hf_wrapped", False)

    # Parity on plain encode, __call__, do_not_truncate, right/left truncation.
    s = "Hello, world! 1234567 quick brown fox"
    assert wrapped.encode(s) == ref.encode(s)
    assert wrapped.encode(s, add_special_tokens=False) == ref.encode(
        s, add_special_tokens=False
    )
    assert wrapped(s)["input_ids"] == ref(s)["input_ids"]
    assert wrapped(s, truncation="do_not_truncate", max_length=4)["input_ids"] == (
        ref(s, truncation="do_not_truncate", max_length=4)["input_ids"]
    )
    assert wrapped(s, truncation=True, max_length=4)["input_ids"] == (
        ref(s, truncation=True, max_length=4)["input_ids"]
    )
    wrapped.truncation_side = "left"
    ref.truncation_side = "left"
    assert wrapped(s, truncation=True, max_length=4)["input_ids"] == (
        ref(s, truncation=True, max_length=4)["input_ids"]
    )
    wrapped.truncation_side = "right"
    ref.truncation_side = "right"

    # copy.copy, concurrent copy.deepcopy (TokenizerPool), and pickle must work cleanly.
    import pickle

    shallow = copy.copy(wrapped)
    deep = copy.deepcopy(wrapped)
    assert type(shallow) is type(wrapped)
    assert getattr(shallow, "_vllm_gigatoken_hf_wrapped", False)
    assert getattr(deep, "_vllm_gigatoken_hf_wrapped", False)
    assert deep._vllm_gt_state is wrapped._vllm_gt_state

    def _dc_worker(_: int) -> bool:
        d = copy.deepcopy(wrapped)
        return (
            getattr(d, "_vllm_gigatoken_hf_wrapped", False)
            and d._vllm_gt_state is wrapped._vllm_gt_state
            and d.encode(s) == ref.encode(s)
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        assert all(ex.map(_dc_worker, range(16)))

    unpickled = pickle.loads(pickle.dumps(wrapped))
    assert getattr(unpickled, "_vllm_gigatoken_hf_wrapped", False)
    assert unpickled.encode(s) == ref.encode(s)

    # Uncached PreTrainedTokenizerFast must also pickle without RecursionError.
    raw_wrapped = maybe_accelerate_hf_tokenizer(copy.deepcopy(ref))
    assert getattr(raw_wrapped, "_vllm_gigatoken_hf_wrapped", False)
    raw_unpickled = pickle.loads(pickle.dumps(raw_wrapped))
    assert getattr(raw_unpickled, "_vllm_gigatoken_hf_wrapped", False)
    assert raw_unpickled.encode(s) == ref.encode(s)

    # Ephemeral CachedTokenizer classes created by deepcopy must be GC-eligible.
    import gc

    from vllm.tokenizers.gigatoken import _HF_PROXY_CLASSES

    gc.collect()
    n_before = len(_HF_PROXY_CLASSES)
    for _ in range(5):
        _tmp = copy.deepcopy(wrapped)
        del _tmp
    gc.collect()
    assert len(_HF_PROXY_CLASSES) <= n_before

    pool = maybe_make_thread_pool(wrapped, 2)
    assert pool.encode(s) == ref.encode(s)

    # Post-init add_special_tokens (enable_prompt_embeds pattern) must auto-bypass!
    deep.add_special_tokens({"additional_special_tokens": ["<prompt_embeds>"]})
    ids = deep.encode("<prompt_embeds>", add_special_tokens=False)
    assert len(ids) == 1
    assert ids[0] == deep.convert_tokens_to_ids("<prompt_embeds>")

    # token_type_ids respected when requested.
    enc_tti = wrapped(s, return_token_type_ids=True)
    assert "token_type_ids" in enc_tti
