# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in `gigatoken` Rust SIMD tokenizer acceleration and segment prefix cache.

Provides 100% bit-exact lossless encode acceleration for:
- Mistral Tekkenizers (e.g., Tekken v15 262K vocab via `nemotron_right_aligned`
  SIMD pretokenizer, with native `+num_special_tokens` offset inside Rust and
  optional thread-safe segment LRU caching).
- HuggingFace fast (`TokenizersBackend`) tokenizers via a deepcopy/pool-safe
  pure-ID fast-path proxy that preserves `apply_chat_template`,
  `return_offsets_mapping`, `llguidance`/`xgrammar`, truncation semantics, and
  backend vocab-mutation safety.

Always uses `&self` `encode_batch_list` (GIL-released, thread-safe `WorkerPool`)
and caps per-worker cache memory via `gigatoken.set_max_cache_bytes(...)`.
"""

from __future__ import annotations

import array
import base64
import contextlib
import copyreg
import hashlib
import json
import os
import sys
import tempfile
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

logger = init_logger(__name__)

# Exact regex -> gigatoken SIMD pretokenizer scheme map
# (matches `gigatoken/src/pretokenize/options.rs`).
_PAT_STR_TO_SCHEME: dict[str, str] = {
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): "nemotron_right_aligned",
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): "nemotron",
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): "o200k",
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): "gpt4",
}

_PARITY_PROBES: tuple[str, ...] = (
    "Hello, world!",
    "[INST] <s> [/INST] [THINK] 1234567 9876543210 [/THINK] [TOOL_CALLS]",
    (
        'def f(x: int) -> list[str]:\n'
        '    return [f"{i}: 日本語 🚀 Привет العربية" for i in range(x)]\n'
    ),
    "   \n\n\t\t   spaces   and\r\nnewlines   ",
    '{"key": "value", "nums": [0, 12, 123, 1234, 12345, 123456, 1234567]}',
    "Don't can't won't I've we're they'll it'd -- ... => != <= >=",
)

# Minimum segment character length to store in the Tekken segment LRU cache.
_SEGMENT_CACHE_MIN_CHARS = 256
# Parallel split threshold matching gigatoken's 2 * MIN_CHUNK_BYTES (only used
# when VLLM_GIGATOKEN_PARALLEL=1 and inside the originating PID).
_PARALLEL_MIN_CHARS = 2 * 1024 * 1024
_INIT_PID = os.getpid()


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> tuple[str, ...]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = [""] * 256
    for b, c in zip(bs, cs):
        table[b] = chr(c)
    return tuple(table)


def _should_use_parallel(total_chars: int, resolve_parallel_fn: Any) -> Any:
    if (
        envs.VLLM_GIGATOKEN_PARALLEL
        and total_chars >= _PARALLEL_MIN_CHARS
        and os.getpid() == _INIT_PID
        and resolve_parallel_fn is not None
    ):
        return resolve_parallel_fn(None)
    return False


class _SegmentEncodeCache:
    """Thread-safe byte-budgeted LRU cache mapping raw text -> packed uint32 IDs.

    Because `Tekkenizer.encode(s, bos=False, eos=False)` is a pure deterministic
    function of `s` and `InstructTokenizer*` calls it per message/tool/think
    segment, caching segments >= 256 chars skips re-tokenizing unchanged system
    prompts, tool schemas, and prior multi-turn messages with 100% exactness.
    """

    def __init__(self, max_bytes: int, min_chars: int = _SEGMENT_CACHE_MIN_CHARS):
        self._max_bytes = max_bytes
        self._min_chars = min_chars
        self._cur_bytes = 0
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[bytes, int]] = OrderedDict()

    def get(self, s: str) -> list[int] | None:
        if len(s) < self._min_chars:
            return None
        with self._lock:
            entry = self._entries.get(s)
            if entry is None:
                return None
            self._entries.move_to_end(s)
            raw = entry[0]
        arr = array.array("I")
        arr.frombytes(raw)
        return arr.tolist()

    def put(self, s: str, ids: list[int]) -> None:
        if len(s) < self._min_chars:
            return
        raw = array.array("I", ids).tobytes()
        entry_bytes = sys.getsizeof(s) + len(raw) + 128
        if entry_bytes > self._max_bytes // 2:
            return
        with self._lock:
            old = self._entries.pop(s, None)
            if old is not None:
                self._cur_bytes -= old[1]
            while self._entries and self._cur_bytes + entry_bytes > self._max_bytes:
                _, (_, old_bytes) = self._entries.popitem(last=False)
                self._cur_bytes -= old_bytes
            self._entries[s] = (raw, entry_bytes)
            self._cur_bytes += entry_bytes


def _tekken_cache_path(
    items: list[tuple[bytes, int]], scheme: str, pat_str: str, shift: int
) -> Path:
    """Compute a collision-free SHA-256 disk-cache path over the full vocab."""
    hasher = hashlib.sha256()
    hasher.update(scheme.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(pat_str.encode("utf-8"))
    hasher.update(f"\x00{shift}\x00{len(items)}\x00".encode("ascii"))
    for tok_bytes, rank in items:
        hasher.update(rank.to_bytes(4, "little", signed=False))
        hasher.update(len(tok_bytes).to_bytes(4, "little", signed=False))
        hasher.update(tok_bytes)
    digest = hasher.hexdigest()[:20]
    return Path(envs.VLLM_CACHE_ROOT) / "gigatoken" / f"tekken_{digest}.json"


def _build_tekken_hf_json_bytes(
    items: list[tuple[bytes, int]],
    shift: int,
    scheme: str,
    pat_str: str,
    cache_path: Path,
) -> bytes:
    from gigatoken.gigatoken_rs import BPETokenizer

    with tempfile.NamedTemporaryFile("w", suffix=".tiktoken", delete=False) as tf:
        tmp_path = tf.name
        for tok_bytes, rank in items:
            tf.write(f"{base64.b64encode(tok_bytes).decode('ascii')} {rank}\n")
    try:
        bpe0 = BPETokenizer.from_tiktoken(tmp_path, scheme, {})
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)

    b2u = _bytes_to_unicode()
    vocab = {
        "".join(b2u[b] for b in tok_bytes): rank + shift
        for tok_bytes, rank in items
    }
    merges = [
        ["".join(b2u[b] for b in a), "".join(b2u[b] for b in b_bytes)]
        for a, b_bytes in bpe0.merges
    ]
    del bpe0

    payload = json.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": pat_str},
                "behavior": "Isolated",
                "invert": False,
            },
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": None,
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": False,
                "vocab": vocab,
                "merges": merges,
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    # Atomic, thread-safe temp file write into cache_dir with cleanup on error.
    tmp_cache_path: str | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_path.parent,
            prefix=f".tmp_{cache_path.name}_",
            delete=False,
        ) as cf:
            tmp_cache_path = cf.name
            cf.write(payload)
        os.replace(tmp_cache_path, cache_path)
        tmp_cache_path = None
    except OSError:
        if tmp_cache_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_cache_path)
    return payload


def _load_tekken_gigatoken_bpe(
    tekkenizer: Tekkenizer, scheme: str, pat_str: str
) -> Any:
    from gigatoken.gigatoken_rs import load_hf_json

    ranks: dict[bytes, int] = tekkenizer._tekken_token2id_nospecial
    shift = int(tekkenizer.num_special_tokens)
    items = sorted(ranks.items(), key=lambda kv: kv[1])
    cache_path = _tekken_cache_path(items, scheme, pat_str, shift)

    # Try disk cache first; if corrupt/truncated, remove and rebuild cleanly.
    if cache_path.is_file():
        try:
            return load_hf_json(cache_path.read_bytes())
        except Exception as exc:
            logger.warning(
                "Corrupt gigatoken Tekken cache %s (%s); rebuilding.",
                cache_path,
                exc,
            )
            with contextlib.suppress(OSError):
                cache_path.unlink()

    payload = _build_tekken_hf_json_bytes(items, shift, scheme, pat_str, cache_path)
    return load_hf_json(payload)


def _handle_fallback(msg: str, exc: Exception | None = None) -> None:
    if envs.VLLM_GIGATOKEN_STRICT:
        if exc is not None:
            raise exc
        raise RuntimeError(msg)
    if exc is not None:
        logger.warning_once("%s (%s); falling back to native tokenizer.", msg, exc)
    else:
        logger.warning_once("%s; falling back to native tokenizer.", msg)


def maybe_accelerate_tekkenizer(tekkenizer: Tekkenizer) -> bool:
    """Optionally patch `tekkenizer.encode` with gigatoken and/or segment LRU cache.

    Returns True if `tekkenizer.encode` was accelerated.
    """
    use_gt = bool(envs.VLLM_USE_GIGATOKEN)
    cache_mb = max(0, int(envs.VLLM_MISTRAL_ENCODE_CACHE_MB))
    if not use_gt and cache_mb <= 0:
        return False
    if getattr(tekkenizer, "_vllm_encode_accelerated", False):
        return True

    orig_encode = tekkenizer.encode
    bos_id = tekkenizer.bos_id
    eos_id = tekkenizer.eos_id
    gt_bpe = None
    resolve_parallel_fn = None

    if use_gt:
        try:
            import gigatoken
            from gigatoken._parallel import resolve_parallel
        except ImportError as exc:
            _handle_fallback(
                "VLLM_USE_GIGATOKEN=1 requested, but `gigatoken` is not installed",
                exc,
            )
        else:
            pat_str = getattr(getattr(tekkenizer, "_model", None), "_pat_str", None)
            scheme = _PAT_STR_TO_SCHEME.get(pat_str or "")
            if scheme is None:
                _handle_fallback(
                    "VLLM_USE_GIGATOKEN=1: Tekken pretokenizer regex is not in "
                    "gigatoken's verified SIMD scheme table"
                )
            else:
                try:
                    cache_mb_gt = max(1, int(envs.VLLM_GIGATOKEN_CACHE_MB))
                    gigatoken.set_max_cache_bytes(cache_mb_gt * 1024 * 1024)
                    candidate = _load_tekken_gigatoken_bpe(
                        tekkenizer, scheme, pat_str
                    )
                    for probe in _PARITY_PROBES:
                        ref = orig_encode(probe, bos=False, eos=False)
                        got = candidate.encode_batch_list([probe], parallel=False)[0]
                        if got != ref:
                            raise ValueError(
                                f"Tekken parity mismatch on probe {probe!r}: "
                                f"len {len(got)} vs {len(ref)}"
                            )
                    gt_bpe = candidate
                    resolve_parallel_fn = resolve_parallel
                    logger.info(
                        "VLLM_USE_GIGATOKEN=1 active on Mistral Tekkenizer "
                        "(scheme=%s, shift=%d, cache=%d MiB, min_bytes=%d, "
                        "parallel=%s, parity=6/6 bit-exact).",
                        scheme,
                        tekkenizer.num_special_tokens,
                        cache_mb_gt,
                        int(envs.VLLM_GIGATOKEN_MIN_BYTES),
                        bool(envs.VLLM_GIGATOKEN_PARALLEL),
                    )
                except Exception as exc:
                    _handle_fallback(
                        "VLLM_USE_GIGATOKEN=1 failed Tekkenizer setup/parity check",
                        exc,
                    )

    seg_cache = (
        _SegmentEncodeCache(cache_mb * 1024 * 1024) if cache_mb > 0 else None
    )
    if gt_bpe is None and seg_cache is None:
        return False

    min_bytes = max(0, int(envs.VLLM_GIGATOKEN_MIN_BYTES))

    def _accelerated_encode(s: str, bos: bool, eos: bool) -> list[int]:
        if s == "":
            ids: list[int] = []
        elif not isinstance(s, str):
            return orig_encode(s, bos=bos, eos=eos)
        else:
            cached = seg_cache.get(s) if seg_cache is not None else None
            if cached is not None:
                ids = cached
            elif gt_bpe is not None and (min_bytes == 0 or len(s) >= min_bytes):
                try:
                    parallel = _should_use_parallel(len(s), resolve_parallel_fn)
                    ids = gt_bpe.encode_batch_list([s], parallel=parallel)[0]
                except (TypeError, UnicodeEncodeError, ValueError):
                    ids = orig_encode(s, bos=False, eos=False)
                if seg_cache is not None:
                    seg_cache.put(s, ids)
            else:
                ids = orig_encode(s, bos=False, eos=False)
                if seg_cache is not None:
                    seg_cache.put(s, ids)
        if bos:
            ids.insert(0, bos_id)
        if eos:
            ids.append(eos_id)
        return ids

    tekkenizer.encode = _accelerated_encode  # type: ignore[method-assign]
    tekkenizer._vllm_encode_accelerated = True  # type: ignore[attr-defined]
    tekkenizer._vllm_gigatoken_bpe = gt_bpe  # type: ignore[attr-defined]
    tekkenizer._vllm_segment_cache = seg_cache  # type: ignore[attr-defined]
    if seg_cache is not None:
        logger.info(
            "VLLM_MISTRAL_ENCODE_CACHE_MB=%d active on Mistral Tekkenizer "
            "(min_chars=%d).",
            cache_mb,
            _SEGMENT_CACHE_MIN_CHARS,
        )
    return True


@dataclass(frozen=True)
class _GigatokenHfState:
    """Immutable shared gigatoken state safely reused across TokenizerPool copies."""

    gt_tok: Any
    wrap_truncate_cls: Any
    resolve_parallel_fn: Any
    prefix_ids: tuple[int, ...]
    suffix_ids: tuple[int, ...]
    orig_backend_vocab_size: int
    min_bytes: int


_HF_PROXY_CLASSES: weakref.WeakKeyDictionary[type, weakref.ref[type]] = (
    weakref.WeakKeyDictionary()
)
_HF_PROXY_LOCK = threading.Lock()


def _reconstruct_from_reduce(base_reduce: tuple[Any, ...]) -> Any:
    func, args = base_reduce[0], base_reduce[1]
    obj = func(*args)
    if len(base_reduce) > 2 and base_reduce[2] is not None:
        if hasattr(obj, "__setstate__"):
            obj.__setstate__(base_reduce[2])
        elif isinstance(base_reduce[2], dict):
            obj.__dict__.update(base_reduce[2])
    if len(base_reduce) > 3 and base_reduce[3] is not None:
        obj.extend(base_reduce[3])
    if len(base_reduce) > 4 and base_reduce[4] is not None:
        for k, v in base_reduce[4]:
            obj[k] = v
    return obj


def _reconstruct_gigatoken_hf(base_reduce: tuple[Any, ...]) -> Any:
    """Reconstruct an unpickled HF tokenizer and re-apply gigatoken if enabled."""
    obj = _reconstruct_from_reduce(base_reduce)
    return maybe_accelerate_hf_tokenizer(obj)


def _resolve_hf_truncation(
    truncation: bool | str | None, max_length: int | None
) -> tuple[bool, int | None]:
    """Return `(can_fast, max_tokens)` honoring exact HF truncation rules.

    - `truncation in (False, "do_not_truncate")` or `(None, None)` -> no truncation.
    - `truncation in (True, "longest_first", "only_first")` or `(None, max_length)`
      -> truncate iff `max_length` is an explicit positive `int`; otherwise fall
      back to `super()` so `model_max_length` / `max_length=0` match HF exactly.
    - Any other strategy string (e.g. `"only_second"`) -> fall back to `super()`.
    """
    if truncation is False or truncation == "do_not_truncate":
        return True, None
    if truncation is None:
        if max_length is None:
            return True, None
        if isinstance(max_length, int) and max_length > 0:
            return True, max_length
        return False, None
    if truncation in (True, "longest_first", "only_first"):
        if isinstance(max_length, int) and max_length > 0:
            return True, max_length
        return False, None
    return False, None


def _fast_encode_hf(
    tok: Any,
    texts: list[str],
    add_special_tokens: bool,
    truncation: bool | str | None,
    max_length: int | None,
) -> list[list[int]] | None:
    state: _GigatokenHfState | None = getattr(tok, "_vllm_gt_state", None)
    if state is None:
        return None
    if getattr(tok, "split_special_tokens", False):
        return None
    backend = getattr(tok, "backend_tokenizer", None)
    if (
        backend is None
        or backend.get_vocab_size(with_added_tokens=True)
        != state.orig_backend_vocab_size
    ):
        return None
    can_fast, max_toks = _resolve_hf_truncation(truncation, max_length)
    if not can_fast:
        return None
    truncate_left = getattr(tok, "truncation_side", "right") == "left"
    prefix = list(state.prefix_ids) if add_special_tokens else []
    suffix = list(state.suffix_ids) if add_special_tokens else []
    if max_toks is not None:
        cap = max_toks - len(prefix) - len(suffix)
        if cap <= 0:
            return None
    else:
        cap = None
    pt = state.wrap_truncate_cls(
        prefix=prefix,
        suffix=suffix,
        max_tokens=cap,
        truncate_left=truncate_left,
    )
    total_chars = sum(len(t) for t in texts)
    parallel = _should_use_parallel(total_chars, state.resolve_parallel_fn)
    try:
        return state.gt_tok._encode_batch_list_compat(texts, pt, parallel=parallel)
    except Exception:
        return None


def _get_hf_proxy_class(base_cls: type) -> type:
    with _HF_PROXY_LOCK:
        cached_ref = _HF_PROXY_CLASSES.get(base_cls)
        if cached_ref is not None:
            cached = cached_ref()
            if cached is not None:
                return cached

        from transformers import BatchEncoding

        class _GigatokenHfProxy(base_cls):  # type: ignore[valid-type, misc]
            _vllm_gigatoken_hf_wrapped = True

            def __copy__(self) -> Any:
                state = getattr(self, "_vllm_gt_state", None)
                base_copy = getattr(base_cls, "__copy__", None)
                if callable(base_copy):
                    dup = base_copy(self)
                else:
                    dup = object.__new__(type(self))
                    dup.__dict__.update(self.__dict__)
                if state is not None:
                    if not getattr(dup, "_vllm_gigatoken_hf_wrapped", False):
                        dup.__class__ = _get_hf_proxy_class(type(dup))
                    dup._vllm_gt_state = state
                return dup

            def __deepcopy__(self, memo: dict[int, Any]) -> Any:
                import copy as _copy

                state = getattr(self, "_vllm_gt_state", None)
                if state is not None:
                    memo[id(state)] = state
                base_dc = getattr(base_cls, "__deepcopy__", None)
                if callable(base_dc):
                    dup = base_dc(self, memo)
                elif base_cls.__reduce__ is not object.__reduce__:
                    base_red = base_cls.__reduce__(self)
                    dup = _reconstruct_from_reduce(_copy.deepcopy(base_red, memo))
                else:
                    dup = object.__new__(type(self))
                    memo[id(self)] = dup
                    dup.__dict__.update(_copy.deepcopy(self.__dict__, memo))
                if state is not None:
                    if not getattr(dup, "_vllm_gigatoken_hf_wrapped", False):
                        dup.__class__ = _get_hf_proxy_class(type(dup))
                    dup._vllm_gt_state = state
                return dup

            def __reduce__(self) -> Any:
                if base_cls.__reduce__ is not object.__reduce__:
                    base_red = base_cls.__reduce__(self)
                else:
                    getstate = getattr(base_cls, "__getstate__", None)
                    raw_state = (
                        getstate(self) if callable(getstate) else dict(self.__dict__)
                    )
                    if isinstance(raw_state, dict) and "_vllm_gt_state" in raw_state:
                        raw_state = {
                            k: v
                            for k, v in raw_state.items()
                            if k != "_vllm_gt_state"
                        }
                    base_red = (copyreg.__newobj__, (base_cls,), raw_state)
                return (_reconstruct_gigatoken_hf, (base_red,))

            def encode(
                self,
                text: Any,
                text_pair: Any = None,
                add_special_tokens: bool = True,
                padding: bool | str = False,
                truncation: bool | str | None = None,
                max_length: int | None = None,
                stride: int = 0,
                return_tensors: str | None = None,
                **kwargs: Any,
            ) -> Any:
                state: _GigatokenHfState | None = getattr(self, "_vllm_gt_state", None)
                if (
                    state is not None
                    and isinstance(text, str)
                    and text_pair is None
                    and not padding
                    and stride == 0
                    and return_tensors is None
                    and not kwargs
                    and (state.min_bytes == 0 or len(text) >= state.min_bytes)
                ):
                    res = _fast_encode_hf(
                        self, [text], add_special_tokens, truncation, max_length
                    )
                    if res is not None:
                        return res[0]
                return super().encode(
                    text,
                    text_pair=text_pair,
                    add_special_tokens=add_special_tokens,
                    padding=padding,
                    truncation=truncation,
                    max_length=max_length,
                    stride=stride,
                    return_tensors=return_tensors,
                    **kwargs,
                )

            def __call__(
                self,
                text: Any = None,
                text_pair: Any = None,
                add_special_tokens: bool = True,
                padding: bool | str = False,
                truncation: bool | str | None = None,
                max_length: int | None = None,
                stride: int = 0,
                is_split_into_words: bool = False,
                return_tensors: str | None = None,
                return_token_type_ids: bool | None = None,
                return_attention_mask: bool | None = None,
                return_overflowing_tokens: bool = False,
                return_special_tokens_mask: bool = False,
                return_offsets_mapping: bool = False,
                return_length: bool = False,
                **kwargs: Any,
            ) -> Any:
                state: _GigatokenHfState | None = getattr(self, "_vllm_gt_state", None)
                input_names = getattr(
                    self, "model_input_names", ("input_ids", "attention_mask")
                )
                want_token_type_ids = return_token_type_ids is True or (
                    return_token_type_ids is None and "token_type_ids" in input_names
                )
                want_attention_mask = return_attention_mask is True or (
                    return_attention_mask is None and "attention_mask" in input_names
                )
                can_fast = (
                    state is not None
                    and text_pair is None
                    and not padding
                    and stride == 0
                    and not is_split_into_words
                    and return_tensors is None
                    and not want_token_type_ids
                    and not return_overflowing_tokens
                    and not return_special_tokens_mask
                    and not return_offsets_mapping
                    and not return_length
                    and not kwargs
                )
                if can_fast and isinstance(text, str) and (
                    state.min_bytes == 0 or len(text) >= state.min_bytes
                ):
                    res = _fast_encode_hf(
                        self, [text], add_special_tokens, truncation, max_length
                    )
                    if res is not None:
                        ids = res[0]
                        data: dict[str, Any] = {"input_ids": ids}
                        if want_attention_mask:
                            data["attention_mask"] = [1] * len(ids)
                        return BatchEncoding(data)
                elif (
                    can_fast
                    and isinstance(text, list)
                    and text
                    and all(isinstance(t, str) for t in text)
                    and (
                        state.min_bytes == 0
                        or sum(len(t) for t in text) >= state.min_bytes
                    )
                ):
                    res = _fast_encode_hf(
                        self, text, add_special_tokens, truncation, max_length
                    )
                    if res is not None:
                        data = {"input_ids": res}
                        if want_attention_mask:
                            data["attention_mask"] = [[1] * len(r) for r in res]
                        return BatchEncoding(data)
                return super().__call__(
                    text,
                    text_pair=text_pair,
                    add_special_tokens=add_special_tokens,
                    padding=padding,
                    truncation=truncation,
                    max_length=max_length,
                    stride=stride,
                    is_split_into_words=is_split_into_words,
                    return_tensors=return_tensors,
                    return_token_type_ids=return_token_type_ids,
                    return_attention_mask=return_attention_mask,
                    return_overflowing_tokens=return_overflowing_tokens,
                    return_special_tokens_mask=return_special_tokens_mask,
                    return_offsets_mapping=return_offsets_mapping,
                    return_length=return_length,
                    **kwargs,
                )

        _GigatokenHfProxy.__name__ = f"Gigatoken{base_cls.__name__}"
        _GigatokenHfProxy.__qualname__ = _GigatokenHfProxy.__name__
        _HF_PROXY_CLASSES[base_cls] = weakref.ref(_GigatokenHfProxy)
        return _GigatokenHfProxy


def _verify_hf_parity(tokenizer: Any, state: _GigatokenHfState) -> None:
    """Verify bit-exact parity across empty, special tokens, and truncation."""
    specials = list(getattr(tokenizer, "all_special_tokens", ()) or ())[:5]
    probes = ["", *_PARITY_PROBES[:3]]
    if specials:
        probes.append(" ".join(specials) + " hello " + specials[0])

    orig_side = getattr(tokenizer, "truncation_side", "right")
    try:
        for add_sp in (True, False):
            prefix = list(state.prefix_ids) if add_sp else []
            suffix = list(state.suffix_ids) if add_sp else []
            pt = state.wrap_truncate_cls(
                prefix=prefix,
                suffix=suffix,
                max_tokens=None,
                truncate_left=False,
            )
            for probe in probes:
                ref = tokenizer.encode(probe, add_special_tokens=add_sp)
                got = state.gt_tok._encode_batch_list_compat(
                    [probe], pt, parallel=False
                )[0]
                if got != ref:
                    raise ValueError(
                        f"HF gigatoken parity mismatch (add_special={add_sp}) "
                        f"on {probe!r}: {got} vs {ref}"
                    )

        # Verify both right and left truncation parity.
        trunc_probe = _PARITY_PROBES[1]
        for side, is_left in (("right", False), ("left", True)):
            tokenizer.truncation_side = side
            for add_sp in (True, False):
                prefix = list(state.prefix_ids) if add_sp else []
                suffix = list(state.suffix_ids) if add_sp else []
                cap = 4 - len(prefix) - len(suffix)
                if cap < 0:
                    continue
                ref = tokenizer.encode(
                    trunc_probe,
                    add_special_tokens=add_sp,
                    truncation=True,
                    max_length=4,
                )
                pt = state.wrap_truncate_cls(
                    prefix=prefix,
                    suffix=suffix,
                    max_tokens=cap,
                    truncate_left=is_left,
                )
                got = state.gt_tok._encode_batch_list_compat(
                    [trunc_probe], pt, parallel=False
                )[0]
                if got != ref:
                    raise ValueError(
                        f"HF gigatoken truncation parity mismatch "
                        f"(side={side}, add_special={add_sp}): {got} vs {ref}"
                    )
    finally:
        tokenizer.truncation_side = orig_side


def maybe_accelerate_hf_tokenizer(tokenizer: Any) -> Any:
    """Optionally accelerate an HF fast (`TokenizersBackend`) tokenizer in place.

    Preserves `apply_chat_template`, `return_offsets_mapping`, `backend_tokenizer`,
    `copy.copy`/`copy.deepcopy` (`TokenizerPool`), and falls back automatically
    if the backend vocab size changes after init.
    """
    if not envs.VLLM_USE_GIGATOKEN:
        return tokenizer
    if getattr(tokenizer, "_vllm_gigatoken_hf_wrapped", False):
        return tokenizer

    from transformers import TokenizersBackend

    if not isinstance(tokenizer, TokenizersBackend):
        return tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return tokenizer

    try:
        import gigatoken
        from gigatoken._hf_compat import _template_special_ids
        from gigatoken._parallel import resolve_parallel
        from gigatoken.gigatoken_rs import _WrapTruncate
    except ImportError as exc:
        _handle_fallback(
            "VLLM_USE_GIGATOKEN=1 requested, but `gigatoken` is not installed",
            exc,
        )
        return tokenizer

    try:
        cache_mb_gt = max(1, int(envs.VLLM_GIGATOKEN_CACHE_MB))
        gigatoken.set_max_cache_bytes(cache_mb_gt * 1024 * 1024)
        gt_tok = gigatoken.Tokenizer(tokenizer)
        pp = json.loads(backend.to_str()).get("post_processor")
        prefix_ids, suffix_ids = _template_special_ids(pp)
        state = _GigatokenHfState(
            gt_tok=gt_tok,
            wrap_truncate_cls=_WrapTruncate,
            resolve_parallel_fn=resolve_parallel,
            prefix_ids=tuple(prefix_ids),
            suffix_ids=tuple(suffix_ids),
            orig_backend_vocab_size=backend.get_vocab_size(with_added_tokens=True),
            min_bytes=max(0, int(envs.VLLM_GIGATOKEN_MIN_BYTES)),
        )
        _verify_hf_parity(tokenizer, state)
    except Exception as exc:
        _handle_fallback(
            "VLLM_USE_GIGATOKEN=1: HF tokenizer unsupported or failed parity check",
            exc,
        )
        return tokenizer

    base_cls = type(tokenizer)
    tokenizer.__class__ = _get_hf_proxy_class(base_cls)
    tokenizer._vllm_gt_state = state
    logger.info(
        "VLLM_USE_GIGATOKEN=1 active on HF tokenizer %s (cache=%d MiB, "
        "min_bytes=%d, parallel=%s).",
        base_cls.__name__,
        cache_mb_gt,
        state.min_bytes,
        bool(envs.VLLM_GIGATOKEN_PARALLEL),
    )
    return tokenizer
