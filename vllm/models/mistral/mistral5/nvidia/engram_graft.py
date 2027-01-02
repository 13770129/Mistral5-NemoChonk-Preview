# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8-8: Native opt-in Engram-L1-Graft-V3 for `Mistral5`
(`NemoChonk-Nano-95B-A7B`).

Strictly opt-in behind `VLLM_MISTRAL5_ENGRAM_GRAFT` (default `0`): when
disabled, `Mistral5Model._engram_graft` stays `None`,
`layers[0].next_wide_reads` (the L0 -> L1 wide-residual write+read fusion)
stays 100% untouched, and there is ZERO extra VRAM, ZERO file descriptors,
ZERO threads, ZERO LRU cache, ZERO GPU ops, ZERO host syncs and ZERO extra
imports on the lossless production path (144/144 bit-exact parity).

When enabled, this module ports the clean-room Apache-2.0 reference
implementation (`run_engram_pytorch.py` shipped with
`nemochonk95b_engram_l1_graft_v3.safetensors`) bit-identically:

- `CausalUtf8Bridge`: RFC 3629 causal byte-to-UTF-8 suffix window with
  incomplete-codepoint holdback (plus `clone()` for MTP-7 speculative
  lookahead without mutating committed state, and `feed_token_id`).
- `load_tekken_id_to_bytes`: Tekken vocab rank -> raw UTF-8 bytes.
- `Layer1EngramStore`: zero-copy O(1) `os.pread` reader for the DeepSeek
  donor Layer-1 FP8 E4M3FN + UE8M0 table with a raw 264-byte-row LRU cache
  and a persistent batched pread `ThreadPoolExecutor`.
- `Mistral5EngramGraft`: the exact Native V3 gate/delta equation injecting
  strictly into the dominant-RMS mHC residual stream `s2`
  (`mhc_target_stream = 2`) after decoder layer 0, with the two mandatory
  audit safeguards:
  (a) a relative `h_s2` norm cap (`VLLM_MISTRAL5_ENGRAM_NORM_CAP`, default
      0.40) that clips the pathological 344% punctuation spikes, and
  (b) the Mode 2B context-aware alphanumeric trigger-span gate
      (`passes_alnum_gate`) that keeps `Answer:` / `objects.` / `std::`
      alive while killing prose sentence-final punctuation fires; Mode 2B+
      (`VLLM_MISTRAL5_ENGRAM_ALNUM_GATE=2`) additionally blocks pure-digit
      triggers, the bare `/` attachment, and donor spans with < 2
      alphanumeric tokens.

A mandatory `__engram_l1_v3__` prefix-cache salt (see
`BaseServing._apply_engram_model_routing`) isolates grafted KV caches from
lossless ones because Layer-1 injection mutates every downstream layer.
"""

from __future__ import annotations

import atexit
import base64
import json
import math
import os
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from vllm.logger import init_logger

logger = init_logger(__name__)

ENGRAM_SALT = "__engram_l1_v3__"

_ROW_BYTES = 256
_SCALE_BYTES = 8
_RAW_ROW_BYTES = _ROW_BYTES + _SCALE_BYTES
# Number of pinned host staging slots for the graph path. Every graph-mode
# H2D rotates to the next slot so Step `T+1` NEVER overwrites pinned host
# memory while Step `T`'s async DMA is still in flight (P0-2, needed under
# `async_scheduling=True`).
_RING_DEPTH = 3

# DeepSeek ByteLevel donor-tokenizer whitespace markers (P1-3): ByteLevel
# maps `' '` -> `'Ġ'` (U+0120), `'\n'` -> `'Ċ'` (U+010A) and `'\t'` ->
# `'ĉ'` (U+0109) in `tokenizer.json`, and Python's `str.isalnum()`
# returns True for all three markers. The Mode 2B alphanumeric gate must
# exclude them when counting alphanumeric DONOR-tail tokens, or pure
# whitespace donor spans like `["Ġ", "Ċ"]` would pass as "alphanumeric".
_BYTELEVEL_WS_MARKERS = frozenset("ĠĊĉ")


def _parse_valid_alpha(raw: Any) -> float:
    """Parse an `engram_alpha` request value, rejecting bools and
    non-finite floats with a `ValueError` (P1-3).

    `True` / `False` are common JSON accidentals (a boolean is not an
    alpha), and `inf` / `nan` would poison both the gate equation and the
    per-alpha cache salt. Negative values are returned unchanged (callers
    treat `<= 0.0` as an explicit opt-out).
    """
    if isinstance(raw, bool):
        raise ValueError(f"Invalid engram_alpha (bool): {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid engram_alpha: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Invalid engram_alpha (non-finite): {raw!r}")
    return val


def _parse_suffix_start(raw: Any) -> int:
    """Parse the optional per-request `engram_suffix_start_pos` value:
    clamped to a non-negative int; invalid values fall back to `0` (score
    every position - 100% identical to today).

    `True` / `False` are rejected BEFORE `int()` (P1-4): a bool is not a
    position, and `int(True) == 1` would otherwise silently arm a bogus
    1-token suffix window. Non-finite floats raise inside `int()`
    (`float("inf")` -> `OverflowError`, `nan` -> `ValueError`) and are
    absorbed into the same `0` fallback.
    """
    if isinstance(raw, bool):
        return 0
    try:
        val = int(raw)
    except (TypeError, ValueError, OverflowError):
        return 0
    return val if val > 0 else 0


# ---------------------------------------------------------------------------
# Env parsing helpers (same style as `autothink.py`)
# ---------------------------------------------------------------------------
def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _env_bool_default_on(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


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


def _env_alnum_gate(default: int = 1) -> int:
    """`VLLM_MISTRAL5_ENGRAM_ALNUM_GATE`: `0` = off, `1` = Mode 2B,
    `2` = Mode 2B+. Legacy boolean spellings (`true`/`false`/`on`/`off`)
    keep working; anything else falls back to the default."""
    raw = os.getenv("VLLM_MISTRAL5_ENGRAM_ALNUM_GATE", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        return 1
    if raw == "2":
        return 2
    return default


def _parse_tau_override(raw: str | None) -> float | None:
    """Parse the optional `VLLM_MISTRAL5_ENGRAM_TAU` runtime gate-threshold
    override.

    Unset / empty / <= 0 -> `None` (use the adapter metadata's calibrated
    tau). A value in `(0.0, 1.0]` is used verbatim, clamped to
    `[0.0, 1.0]`. Non-finite (inf / nan) or non-numeric values are ignored
    with a warning so a typo can never poison the gate equation.
    """
    text = (raw or "").strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        logger.warning(
            "Ignoring invalid VLLM_MISTRAL5_ENGRAM_TAU=%r (not a float); "
            "using the adapter calibrated tau.",
            text,
        )
        return None
    if not math.isfinite(val):
        logger.warning(
            "Ignoring non-finite VLLM_MISTRAL5_ENGRAM_TAU=%r; using the "
            "adapter calibrated tau.",
            text,
        )
        return None
    if val <= 0.0:
        return None
    return min(1.0, max(0.0, val))


# ---------------------------------------------------------------------------
# A. Config
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class EngramGraftConfig:
    """Parsed `VLLM_MISTRAL5_ENGRAM_*` configuration.

    Every knob defaults to the strict lossless production invariant:
    `enabled=False` means the graft is never constructed at all.
    """

    enabled: bool = False
    adapter_path: str = (
        "/opt/engram/graft_v3/nemochonk95b_engram_l1_graft_v3.safetensors"
    )
    tables_dir: str = "/opt/engram/deepseek_l1"
    tekken_path: str = ""
    alpha: float = 1.0
    norm_cap: float = 0.40
    # Optional runtime override of the tau-gated Mode-V3 sigmoid threshold.
    # `None` (unset / empty / <= 0 env value) keeps the adapter metadata's
    # calibrated `calibrated_tau` (0.705).
    tau_override: float | None = None
    # Mode 2B context-aware alphanumeric trigger-span gate: `0` = off,
    # `1` = Mode 2B, `2` = Mode 2B+ (also blocks pure-digit triggers, the
    # bare `/` attachment, and donor spans with < 2 alphanumeric tokens).
    alnum_gate: int = 1
    decode_enabled: bool = True
    decode_max_pos: int = 8
    cache_rows: int = 524288
    io_threads: int = 8
    prefill_chunk_tokens: int = 512
    max_graph_tokens: int = 64
    # Tier-1 speed (`VLLM_MISTRAL5_ENGRAM_PIN_SCALES`): pin the donor
    # `embed.weight_scale_inv` slice (`n_rows * 8` bytes = 2.86 GiB for
    # the 384M-row Layer-1 table) in host RAM once at startup (~1.5 s
    # sequential read), eliminating the second random 4 KiB `os.pread`
    # per row (-50% NVMe IOPS).
    pin_scales: bool = True
    # Suffix-only groundwork (`VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY`): a
    # per-request `engram_suffix_start_pos` suppresses prefill store
    # lookups before that absolute prompt position while the bridge keeps
    # advancing so suffix positions fire on the exact trailing 256-byte
    # context. `0` scores every position (identical to today).
    suffix_only: bool = False

    @classmethod
    def from_env(cls, model_path: str | None = None) -> EngramGraftConfig:
        tekken_path = os.getenv("VLLM_MISTRAL5_ENGRAM_TEKKEN_PATH", "").strip()
        if not tekken_path and model_path:
            cand = Path(model_path) / "tekken.json"
            if cand.is_file():
                tekken_path = str(cand)
        io_threads = min(32, max(1, _env_int("VLLM_MISTRAL5_ENGRAM_IO_THREADS", 8)))
        return cls(
            enabled=_env_flag("VLLM_MISTRAL5_ENGRAM_GRAFT", "0"),
            adapter_path=os.getenv(
                "VLLM_MISTRAL5_ENGRAM_ADAPTER_PATH",
                "/opt/engram/graft_v3/nemochonk95b_engram_l1_graft_v3.safetensors",
            ),
            tables_dir=os.getenv(
                "VLLM_MISTRAL5_ENGRAM_TABLES_DIR", "/opt/engram/deepseek_l1"
            ),
            tekken_path=tekken_path,
            alpha=max(0.0, _env_float("VLLM_MISTRAL5_ENGRAM_ALPHA", 1.0)),
            norm_cap=_env_float("VLLM_MISTRAL5_ENGRAM_NORM_CAP", 0.40),
            tau_override=_parse_tau_override(os.getenv("VLLM_MISTRAL5_ENGRAM_TAU")),
            alnum_gate=_env_alnum_gate(),
            decode_enabled=_env_bool_default_on("VLLM_MISTRAL5_ENGRAM_DECODE", "1"),
            decode_max_pos=max(1, _env_int("VLLM_MISTRAL5_ENGRAM_DECODE_MAX_POS", 8)),
            cache_rows=max(0, _env_int("VLLM_MISTRAL5_ENGRAM_CACHE_ROWS", 524288)),
            io_threads=io_threads,
            prefill_chunk_tokens=max(
                64, _env_int("VLLM_MISTRAL5_ENGRAM_PREFILL_CHUNK", 512)
            ),
            max_graph_tokens=max(
                8, _env_int("VLLM_MISTRAL5_ENGRAM_MAX_GRAPH_TOKENS", 64)
            ),
            pin_scales=_env_bool_default_on("VLLM_MISTRAL5_ENGRAM_PIN_SCALES", "1"),
            suffix_only=_env_flag("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "0"),
        )


# ---------------------------------------------------------------------------
# B. CausalUtf8Bridge / tekken vocab / Mode 2B alphanumeric gate
# ---------------------------------------------------------------------------
class CausalUtf8Bridge:
    """RFC 3629 causal byte-to-UTF-8 suffix window with incomplete-codepoint
    holdback. Bit-identical port of the reference implementation, plus
    `clone()` (MTP-7 speculative lookahead snapshots) and `feed_token_id`."""

    def __init__(self, max_bytes: int = 256):
        self.max_bytes = max_bytes
        self.win = bytearray()
        self.pend = bytearray()

    def reset(self) -> None:
        self.win.clear()
        self.pend.clear()

    def clone(self) -> CausalUtf8Bridge:
        """Fast copy of `(win, pend)` used to score MTP-7 speculative draft
        positions WITHOUT ever mutating the committed bridge state."""
        other = CausalUtf8Bridge.__new__(CausalUtf8Bridge)
        other.max_bytes = self.max_bytes
        other.win = bytearray(self.win)
        other.pend = bytearray(self.pend)
        return other

    def feed_token_id(
        self, tid: int, id2b: dict[int, bytes]
    ) -> tuple[str | None, bytes]:
        """Feed one Tekken token id. Special (`< n_special`) or unknown ids
        reset the bridge (they carry no raw bytes); returns
        `(window_text, raw_bytes)`, or `(None, b"")` after a reset."""
        raw = id2b.get(tid)
        if raw is None:
            self.reset()
            return None, b""
        return self.feed(raw), raw

    def feed(self, raw: bytes) -> str:
        self.pend.extend(raw)
        i = 0
        n = len(self.pend)
        out = bytearray()
        while i < n:
            b0 = self.pend[i]
            if b0 < 0x80:
                out.append(b0)
                i += 1
            elif (b0 & 0xE0) == 0xC0:
                if i + 2 > n:
                    break
                b1 = self.pend[i + 1]
                cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
                if (b1 & 0xC0) == 0x80 and cp >= 0x80:
                    out.extend(self.pend[i : i + 2])
                    i += 2
                else:
                    out.extend(b"\xef\xbf\xbd")
                    i += 1
            elif (b0 & 0xF0) == 0xE0:
                if i + 3 > n:
                    break
                b1, b2 = self.pend[i + 1], self.pend[i + 2]
                cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
                if (
                    (b1 & 0xC0) == 0x80
                    and (b2 & 0xC0) == 0x80
                    and cp >= 0x800
                    and not (0xD800 <= cp <= 0xDFFF)
                ):
                    out.extend(self.pend[i : i + 3])
                    i += 3
                else:
                    out.extend(b"\xef\xbf\xbd")
                    i += 1
            elif (b0 & 0xF8) == 0xF0:
                if i + 4 > n:
                    break
                b1, b2, b3 = self.pend[i + 1], self.pend[i + 2], self.pend[i + 3]
                cp = (
                    ((b0 & 0x07) << 18)
                    | ((b1 & 0x3F) << 12)
                    | ((b2 & 0x3F) << 6)
                    | (b3 & 0x3F)
                )
                if (
                    (b1 & 0xC0) == 0x80
                    and (b2 & 0xC0) == 0x80
                    and (b3 & 0xC0) == 0x80
                    and 0x10000 <= cp <= 0x10FFFF
                ):
                    out.extend(self.pend[i : i + 4])
                    i += 4
                else:
                    out.extend(b"\xef\xbf\xbd")
                    i += 1
            else:
                out.extend(b"\xef\xbf\xbd")
                i += 1
        del self.pend[:i]
        self.win.extend(out)
        if len(self.win) > self.max_bytes:
            trim = len(self.win) - self.max_bytes
            while trim < len(self.win) and (self.win[trim] & 0xC0) == 0x80:
                trim += 1
            del self.win[:trim]
        return self.win.decode("utf-8", errors="replace")


def load_tekken_id_to_bytes(tekken_json: Path) -> dict[int, bytes]:
    j = json.loads(tekken_json.read_text(encoding="utf-8"))
    n_special = int(j.get("config", {}).get("default_num_special_tokens", 1000))
    id2b: dict[int, bytes] = {}
    for entry in j.get("vocab", []):
        rank = int(entry["rank"])
        tid = rank + n_special
        if "token_bytes" in entry and entry["token_bytes"] is not None:
            id2b[tid] = base64.b64decode(entry["token_bytes"])
    return id2b


def passes_alnum_gate(
    cur_bytes: bytes,
    win_text: str,
    donor_tail4_strs: list[str],
    mode: int = 1,
) -> bool:
    """Mode 2B (default) / Mode 2B+ (`mode == 2`): Context-Aware
    Alphanumeric Trigger Span Gate.

    1. Pure whitespace / newline trigger tokens never fire.
    2. The trailing 4-token DONOR window must contain alphanumeric
       characters: at least one token (Mode 2B), or at least
       `min(2, len(tail4))` alphanumeric TOKENS (Mode 2B+; kills
       boilerplate single-alnum punctuation collisions while keeping
       multi-token entity/API spans).
    3. Tokens that themselves contain an alphanumeric char always pass
       (Mode 2B+ additionally blocks pure-digit tokens: standalone
       numbers in math scratchpads / code line numbers carry no static
       factual n-gram value).
    4. Non-alphanumeric tokens fire ONLY as code attachment points: the
       token must be EXACTLY one of `:` / `.` / `::` / `->` / `/` (no
       trailing whitespace - prose sentence-final tokens tokenize as
       `". "` / `", "` and are blocked; Mode 2B+ drops the bare `/` so
       math fractions and prose slashes cannot fire) AND the character
       immediately preceding the token in the window must be
       alphanumeric (`Answer:`, `objects.`, `std::`, `ptr->`, `a/`).

    The exact-match rule in step 4 is what separates the healthy code
    member-completion fires from CornetMachine's 87/87 long-context prose
    punctuation spikes: `objects.` (bare `.` token, preceded by an
    identifier) stays alive while `"world. "` (`. ` token) is blocked.
    """
    cur_str = cur_bytes.decode("utf-8", errors="ignore")
    if cur_str.strip() == "":
        return False
    if mode >= 2:
        # P1-3: ByteLevel whitespace markers (Ġ / Ċ / ĉ) are
        # `.isalnum() == True` for Python but carry NO alphanumeric
        # content - exclude them or whitespace-only donor spans would
        # pass the gate.
        n_alnum = sum(
            1
            for t in donor_tail4_strs
            if any(ch.isalnum() and ch not in _BYTELEVEL_WS_MARKERS for ch in t)
        )
        if not donor_tail4_strs or n_alnum < min(2, len(donor_tail4_strs)):
            return False
        # P1-2: strip first - whitespace-prefixed numbers (`" 45"`) are
        # pure-digit triggers too (`.isdigit()` alone is False for them).
        if cur_str.strip().isdigit():
            return False
    elif not any(
        any(ch.isalnum() and ch not in _BYTELEVEL_WS_MARKERS for ch in t)
        for t in donor_tail4_strs
    ):
        return False
    if any(ch.isalnum() for ch in cur_str):
        return True
    attach = (":", ".", "::", "->") if mode >= 2 else (":", ".", "::", "->", "/")
    if cur_str in attach:
        prefix = win_text[: max(0, len(win_text) - len(cur_str))]
        if prefix and prefix[-1].isalnum():
            return True
    return False


# ---------------------------------------------------------------------------
# C. Layer1EngramStore
# ---------------------------------------------------------------------------
def _make_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            val = (man / 8.0) * (2.0**-6)
        elif exp == 15 and man == 7:
            val = 0.0
        else:
            val = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        lut[b] = sign * val
    return lut


class Layer1EngramStore:
    """Zero-copy O(1) `os.pread` reader for the DeepSeek donor Layer-1
    FP8 E4M3FN + UE8M0 table, extended for vLLM batched serving:

    - raw 264-byte rows (`256B` FP8 weight + `8B` UE8M0 scale) cached in an
      `OrderedDict` LRU (default `524288` rows ~= `138 MiB` RAM) owned by
      the single calling thread (P1-1: worker threads are lock-free);
      with `pin_scales=True` the UE8M0 scales live in host RAM and the
      LRU holds 256-byte weight rows only,
    - a persistent `ThreadPoolExecutor` executing ONE batched lock-free
      `os.pread` worker per chunk of missing rows (never per-row future
      dispatch, never LRU access from workers),
    - `hash_window_with_tail4` returning the exact 24-head rolling XOR hash
      AND the trailing <=4 donor token strings for the Mode 2B gate,
    - `gather_batch_fp32` deduplicating all missing row ids across the whole
      batch before touching the disk (zero `os.pread` for `None` / gated /
      non-Engram tokens) and dequantizing straight from the fetched map
      (each missing row read exactly ONCE, even with `cache_rows == 0`).
    """

    def __init__(
        self,
        tables_dir: Path,
        cache_rows: int = 131072,
        io_threads: int = 8,
        pin_scales: bool = True,
    ):
        self.tables_dir = tables_dir
        self.closed = False
        manifest_path = tables_dir / "engram-L1.json"
        if not manifest_path.is_file():
            manifest_path = tables_dir / "engram.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Neither engram-L1.json nor engram.json found in {tables_dir}"
            )
        j = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.token_map = [int(x) for x in j["token_map"]]
        self.pad = int(j["pad_id"])
        self.primes = [int(x) for x in j["primes"]]
        self.mult = [int(x) for x in j["multipliers"]]
        if len(self.primes) != 24 or len(self.mult) != 4:
            raise ValueError("Expected 24 primes and 4 multipliers in Layer-1 manifest")

        tok_path = tables_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Donor tokenizer.json not found in {tables_dir}")
        from tokenizers import Tokenizer

        self.donor_tok = Tokenizer.from_file(str(tok_path))

        tinfo = (j.get("tables_in_place") or {}).get("1")
        if tinfo and Path(tinfo["path"]).is_file():
            st_path = Path(tinfo["path"])
        else:
            st_path = tables_dir / "engram-tables" / "engram-L1.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Layer-1 table safetensors not found: {st_path}")

        self.fd = os.open(str(st_path), os.O_RDONLY)
        # Own every post-open resource BEFORE any parsing/validation so a
        # failure anywhere below closes the fd / pool instead of leaking
        # them (P2).
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.cache_rows = max(0, int(cache_rows))
        self.io_threads = max(1, min(32, int(io_threads)))
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=self.io_threads,
            thread_name_prefix="engram-pread",
        )
        # Owned post-open BEFORE any parsing so a failure anywhere below
        # releases the pinned table cleanly in `close()`.
        self._scales_ram: np.ndarray | None = None
        atexit.register(self.close)
        try:
            hdr_len = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
            hdr = json.loads(os.pread(self.fd, hdr_len, 8).decode("utf-8"))
            base = 8 + hdr_len

            w_key = next(
                k
                for k in hdr
                if k != "__metadata__"
                and (k.endswith("embed.weight") or k.endswith(".weight"))
            )
            s_key = next(
                k
                for k in hdr
                if k != "__metadata__"
                and (
                    k.endswith("embed.weight_scale_inv")
                    or k.endswith("scale_inv")
                    or k.endswith(".scale")
                )
            )
            self.w_off = base + int(hdr[w_key]["data_offsets"][0])
            self.s_off = base + int(hdr[s_key]["data_offsets"][0])
            self.n_rows = int(hdr[w_key]["shape"][0])
            self.head_dim = int(hdr[w_key]["shape"][1])
            self.n_scales = int(hdr[s_key]["shape"][1])
            if self.head_dim != 256 or self.n_scales != 8:
                raise ValueError(
                    f"Unexpected Layer-1 geometry: head_dim={self.head_dim}, "
                    f"scales={self.n_scales}"
                )

            self.offsets = [0]
            for p in self.primes:
                self.offsets.append(self.offsets[-1] + p)
            if self.offsets[-1] > self.n_rows:
                raise ValueError(
                    f"Prime sum {self.offsets[-1]} exceeds table rows {self.n_rows}"
                )

            self.e4_lut = _make_fp8_e4m3fn_lut()
            self.e8_lut = np.array(
                [
                    0.0 if (u == 0 or u == 255) else math.ldexp(1.0, u - 127)
                    for u in range(256)
                ],
                dtype=np.float32,
            )

            if pin_scales and self.n_rows > 0:
                # P2-2: validate the scales slice geometry against the
                # weight table BEFORE pinning it in host RAM - a corrupt
                # / mismatched safetensors header would otherwise pin
                # `n_rows` silently WRONG per-row scales (and every
                # dequantized vector with them). Both asserts run inside
                # the `__init__` try-block, so a failure still triggers
                # the `close()` cleanup (fd / pool / atexit ref).
                assert int(hdr[s_key]["shape"][0]) == self.n_rows, (
                    f"Layer-1 scale rows {int(hdr[s_key]['shape'][0])} != "
                    f"weight rows {self.n_rows}"
                )
                s_span = int(hdr[s_key]["data_offsets"][1]) - int(
                    hdr[s_key]["data_offsets"][0]
                )
                assert s_span == self.n_rows * _SCALE_BYTES, (
                    f"Layer-1 scale span {s_span} bytes != "
                    f"{self.n_rows * _SCALE_BYTES} expected"
                )
                self._pin_scales_in_ram()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True)
        fd = getattr(self, "fd", -1)
        if fd >= 0:
            os.close(fd)
            self.fd = -1
        cache = getattr(self, "cache", None)
        if cache is not None:
            cache.clear()
        # Release the pinned `weight_scale_inv` table (2.86 GiB).
        self._scales_ram = None
        atexit.unregister(self.close)

    def _pin_scales_in_ram(self) -> None:
        """Read the entire `embed.weight_scale_inv` slice (`n_rows * 8`
        bytes = 2.86 GiB for the 384M-row Layer-1 table) sequentially into
        host RAM ONCE at startup (~1.5 s of sequential NVMe read in 64 MiB
        chunks), so `_fetch_chunk` can drop the second random 4 KiB
        `os.pread` per row: -50% NVMe IOPS and syscalls."""
        total = self.n_rows * _SCALE_BYTES
        scales = np.empty((self.n_rows, _SCALE_BYTES), dtype=np.uint8)
        flat = scales.reshape(-1)
        chunk = 64 * 1024 * 1024
        pos = 0
        while pos < total:
            n = min(chunk, total - pos)
            raw = self._pread_exact(self.fd, n, self.s_off + pos)
            flat[pos : pos + n] = np.frombuffer(raw, dtype=np.uint8)
            pos += n
        self._scales_ram = scales
        logger.info(
            "[W8-8 Engram] Pinned embed.weight_scale_inv in host RAM "
            "(%.2f GiB) -> -50%% NVMe IOPS",
            total / (1024**3),
        )

    @staticmethod
    def _pread_exact(fd: int, size: int, offset: int) -> bytes:
        """`os.pread` loop that handles short reads cleanly: returns
        exactly `size` bytes or raises `OSError` (never a silent short
        buffer)."""
        buf = bytearray()
        while len(buf) < size:
            chunk = os.pread(fd, size - len(buf), offset + len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) != size:
            raise OSError(
                f"Short preread at offset {offset}: got {len(buf)} of "
                f"{size} bytes"
            )
        return bytes(buf)

    def _fetch_chunk(self, chunk: list[int]) -> list[tuple[int, bytes]]:
        """Worker-thread body: lock-free `os.pread` ONLY (P1-1).

        Runs on `ThreadPoolExecutor` threads; it must NEVER touch
        `self.cache` (or any other shared mutable state) - the raw-row LRU
        is owned by the single calling thread. Each row is read exactly
        once so `cache_rows == 0` (or a batch larger than the LRU) no
        longer pays 2x I/O.

        With the UE8M0 scales pinned in host RAM (`_scales_ram`), each row
        costs exactly ONE 256-byte weight `os.pread` (ZERO scale preads:
        -50% NVMe IOPS) and only the 256-byte weight row enters the LRU.
        """
        fd = self.fd
        scales_ram = self._scales_ram
        out: list[tuple[int, bytes]] = []
        if scales_ram is not None:
            for rid in chunk:
                w = self._pread_exact(fd, _ROW_BYTES, self.w_off + rid * _ROW_BYTES)
                out.append((rid, w))
            return out
        w_off, s_off = self.w_off, self.s_off
        for rid in chunk:
            w = self._pread_exact(fd, _ROW_BYTES, w_off + rid * _ROW_BYTES)
            s = self._pread_exact(fd, _SCALE_BYTES, s_off + rid * _SCALE_BYTES)
            out.append((rid, w + s))
        return out

    def _fetch_raw_rows(self, row_ids: list[int]) -> dict[int, bytes]:
        """Deduplicated, chunked, batched pread of all missing raw rows.

        Runs entirely on the SINGLE calling thread: LRU lookups, worker
        fan-out, LRU insertion and eviction happen here; the worker futures
        only touch the fd with lock-free `os.pread` (no `OrderedDict` race).
        Returns a `row_id -> raw` map containing BOTH cache hits and
        freshly fetched rows, so `gather_batch_fp32` dequantizes straight
        from it (no second `os.pread` pass).
        """
        raw_map: dict[int, bytes] = {}
        missing: list[int] = []
        cache = self.cache
        can_cache = self.cache_rows > 0
        for rid in row_ids:
            if can_cache:
                hit = cache.get(rid)
                if hit is not None:
                    cache.move_to_end(rid)
                    raw_map[rid] = hit
                    continue
            missing.append(rid)
        if not missing:
            return raw_map
        ids = missing
        nchunks = min(self.io_threads, len(ids))
        fetched: list[tuple[int, bytes]] = []
        if self._pool is None or nchunks <= 1:
            fetched = self._fetch_chunk(ids)
        else:
            size = (len(ids) + nchunks - 1) // nchunks
            futures = []
            for c in range(nchunks):
                part = ids[c * size : (c + 1) * size]
                if part:
                    futures.append(self._pool.submit(self._fetch_chunk, part))
            for fut in futures:
                fetched.extend(fut.result())
        for rid, raw in fetched:
            raw_map[rid] = raw
        if can_cache:
            # Single-threaded LRU insertion + clean eviction.
            for rid, raw in fetched:
                cache[rid] = raw
            while len(cache) > self.cache_rows:
                cache.popitem(last=False)
        return raw_map

    def hash_window(self, text: str) -> tuple[int, ...] | None:
        """Exact 2/3/4-gram x 8-head = 24-head Layer-1 hash matching the
        B-Line C++ Layer1Hasher (bit-identical reference port)."""
        ids = self.donor_tok.encode(text, add_special_tokens=False).ids
        if not ids:
            return None
        comp = [self.token_map[t] if 0 <= t < len(self.token_map) else -1 for t in ids]
        pos = len(comp) - 1
        tok, blocked = [0, 0, 0, 0], False
        for s in range(4):
            src = comp[pos - s] if pos >= s else comp[0]
            blocked = blocked or (pos < s) or (src == -1)
            tok[s] = self.pad if blocked else src
        mask64 = (1 << 64) - 1
        rolling = (tok[0] * self.mult[0]) & mask64
        out = [0] * 24
        for i in range(1, 4):
            rolling ^= (tok[i] * self.mult[i]) & mask64
            sr = rolling - (1 << 64) if (rolling & (1 << 63)) else rolling
            b0 = (i - 1) * 8
            for h in range(8):
                out[b0 + h] = (sr % self.primes[b0 + h]) + self.offsets[b0 + h]
        return tuple(out)

    def hash_window_with_tail4(
        self, text: str
    ) -> tuple[tuple[int, ...] | None, list[str]]:
        """`hash_window` plus the decoded strings of the trailing up-to-4
        DONOR tokens (used by the Mode 2B alphanumeric gate)."""
        ids = self.donor_tok.encode(text, add_special_tokens=False).ids
        if not ids:
            return None, []
        tail4: list[str] = []
        for t in ids[-4:]:
            piece = self.donor_tok.id_to_token(t)
            if piece is None:
                try:
                    piece = self.donor_tok.decode([t])
                except Exception:
                    piece = ""
            tail4.append(piece)
        comp = [self.token_map[t] if 0 <= t < len(self.token_map) else -1 for t in ids]
        pos = len(comp) - 1
        tok, blocked = [0, 0, 0, 0], False
        for s in range(4):
            src = comp[pos - s] if pos >= s else comp[0]
            blocked = blocked or (pos < s) or (src == -1)
            tok[s] = self.pad if blocked else src
        mask64 = (1 << 64) - 1
        rolling = (tok[0] * self.mult[0]) & mask64
        out = [0] * 24
        for i in range(1, 4):
            rolling ^= (tok[i] * self.mult[i]) & mask64
            sr = rolling - (1 << 64) if (rolling & (1 << 63)) else rolling
            b0 = (i - 1) * 8
            for h in range(8):
                out[b0 + h] = (sr % self.primes[b0 + h]) + self.offsets[b0 + h]
        return tuple(out), tail4

    def gather_batch_fp32(
        self,
        hids_list: list[tuple[int, ...] | None],
        out_np: np.ndarray,
    ) -> None:
        """Dequantize all valid rows into `out_np` (`[N, 6144]` float32).

        - `None` entries are skipped (rows left untouched; callers keep the
          matching `valid_alpha` slots at 0.0 so they are bit-exact masked).
        - ALL missing row ids across the whole batch are deduplicated and
          fetched with ONE batched pread worker per chunk.
        - Dequantization is vectorized via the e4m3fn / ue8m0 LUTs and is
          bit-identical to the reference `gather_6144`.
        """
        pos_idx: list[np.ndarray] = []
        uniq: dict[int, int] = {}
        row_ids: list[int] = []
        for hids in hids_list:
            if hids is None:
                pos_idx.append(np.empty(0, dtype=np.int64))
                continue
            idx = np.empty(len(hids), dtype=np.int64)
            for j, rid in enumerate(hids):
                u = uniq.get(rid)
                if u is None:
                    u = len(row_ids)
                    uniq[rid] = u
                    row_ids.append(rid)
                idx[j] = u
            pos_idx.append(idx)
        if not row_ids:
            return
        raw_map = self._fetch_raw_rows(row_ids)
        raws = b"".join(raw_map[rid] for rid in row_ids)
        scales_ram = self._scales_ram
        if scales_ram is not None:
            # Pinned scales: cache/fetched rows are 256-byte weight rows.
            w_np = np.frombuffer(raws, dtype=np.uint8).reshape(
                len(row_ids), _ROW_BYTES
            )
            s_np = scales_ram[row_ids]
        else:
            raw_np = np.frombuffer(raws, dtype=np.uint8).reshape(
                len(row_ids), _RAW_ROW_BYTES
            )
            w_np = np.ascontiguousarray(raw_np[:, :_ROW_BYTES])
            s_np = np.ascontiguousarray(raw_np[:, _ROW_BYTES:])
        vecs = (self.e4_lut[w_np].reshape(len(row_ids), 8, 32) * self.e8_lut[s_np][
            :, :, None
        ]).reshape(len(row_ids), _ROW_BYTES)
        for i, idx in enumerate(pos_idx):
            if idx.size:
                out_np[i] = vecs[idx].reshape(-1)

    def gather_6144(self, hids: tuple[int, ...]) -> np.ndarray:
        """Reference-compatible single-row gather (used by tests / self-test)."""
        out = np.empty((_ROW_BYTES * len(hids),), dtype=np.float32)
        self.gather_batch_fp32([hids], out.reshape(1, -1))
        return out


# ---------------------------------------------------------------------------
# D. Mistral5EngramGraft
# ---------------------------------------------------------------------------
def _is_capturing(device: torch.device) -> bool:
    """True while a CUDA graph capture is in flight on `device`'s stream.
    Used ONLY to avoid capturing the (pointless) alpha-buffer memset that
    would otherwise permanently zero the masks inside the replayed graph."""
    if device.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


class Mistral5EngramGraft(nn.Module):
    """Native V3 Engraft-L1 residual graft for NemoChonk (mHC stream s2).

    - Exact `compute_delta` port of the reference `EngramGraftLayer1Nemo`
      (tau-gated sigmoid on RMS-normalized angular alignment) plus the
      mandatory CornetMachine relative norm cap.
    - `apply_after_layer0` is 100% CUDA-graph safe: the decode path
      (`num_tokens <= max_graph_tokens`) always executes static,
      shape-fixed tensor ops reading `_e_buf_gpu` / `_valid_alpha_buf_gpu`,
      with a bit-exact `torch.where` passthrough for `valid_alpha == 0`
      rows. The eager prefill path streams the staged rows to the GPU in
      chunks and is skipped entirely (`0.00 ms`) when no Engraft token is
      staged for the step.
    - Per-request bridge lifecycle (`add_request` / `finish_requests` /
      `prepare_batch`) keeps the committed `CausalUtf8Bridge` exactly
      synchronized with the verified token stream on the MAIN worker
      thread, directly from vLLM's ground-truth request state
      (`req_states.num_computed_tokens.gpu` + `req_states.all_token_ids.gpu`).
      There is NO `observe_sampled_tokens` callback and no `t0` to clobber:
      the async-output thread never touches bridge state, so the bridge is
      bit-exact even under `async_scheduling=True` + mixed prefill+draft
      steps + MTP-7 acceptance + preemption resume (P0-2 / P1-2), with
      prefix-cache-hit self-healing.
    """

    def __init__(
        self,
        cfg: EngramGraftConfig,
        device: str | torch.device = "cpu",
        store: Any | None = None,
        id2b: dict[int, bytes] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = 3072
        self.d_engram = 6144
        adapter_path = Path(cfg.adapter_path)
        with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("license") != "apache-2.0" or meta.get("provenance") != (
                "clean-room"
            ):
                raise ValueError(
                    f"Adapter missing clean-room apache-2.0 metadata: {meta}"
                )
            self.meta = meta
            self.target_stream = int(meta.get("mhc_target_stream", "2"))
            self.tau = float(meta.get("calibrated_tau", "0.705"))
            if cfg.tau_override is not None:
                # Runtime threshold override (W8-8): log the applied value
                # on the graft startup info line so operators can audit the
                # active gate threshold directly from the server log.
                self.tau = float(cfg.tau_override)
                logger.info(
                    "W8-8 Engram graft startup: VLLM_MISTRAL5_ENGRAM_TAU="
                    "%.6f overrides adapter calibrated_tau=%s",
                    self.tau,
                    meta.get("calibrated_tau", "0.705"),
                )
            self.eps = float(meta.get("eps", "1e-5"))
            self.norm_cap = float(cfg.norm_cap)

            self.register_buffer(
                "norm_e", f.get_tensor("layer1.engram_graft.norm_e.weight").float()
            )
            self.register_buffer(
                "norm_h", f.get_tensor("layer1.engram_graft.norm_h.weight").float()
            )
            self.register_buffer(
                "norm_k", f.get_tensor("layer1.engram_graft.norm_k.weight").float()
            )
            self.register_buffer(
                "w_key",
                f.get_tensor("layer1.engram_graft.w_key.weight").to(torch.bfloat16),
            )
            self.register_buffer(
                "w_val",
                f.get_tensor("layer1.engram_graft.w_val.weight").to(torch.bfloat16),
            )
            self.register_buffer(
                "gate_bias", f.get_tensor("layer1.engram_graft.gate_bias").float()
            )
            self.register_buffer(
                "gamma", f.get_tensor("layer1.engram_graft.gamma").float()
            )

        if tuple(self.w_key.shape) != (self.d_model, self.d_engram):
            raise ValueError(f"Unexpected w_key shape: {tuple(self.w_key.shape)}")
        if tuple(self.w_val.shape) != (self.d_model, self.d_engram):
            raise ValueError(f"Unexpected w_val shape: {tuple(self.w_val.shape)}")

        # Store / tekken bridge injection points (CPU-only unit tests may
        # pass lightweight fakes; production builds the real os.pread store).
        # P2-3: resolve + validate the Tekken vocab BEFORE constructing the
        # `Layer1EngramStore` - a missing `tekken.json` must fail LOUDLY
        # before the store ever opens its fd / pins its 2.86 GiB
        # `_scales_ram` / registers its `atexit` ref, never after.
        if id2b is None:
            tp = cfg.tekken_path
            if tp and Path(tp).is_file():
                id2b = load_tekken_id_to_bytes(Path(tp))
            else:
                # P2: fail LOUDLY - a graft without a Tekken vocab cannot
                # map token ids to UTF-8 bytes and would silently stage
                # nothing (every bridge feed resets).
                raise FileNotFoundError(
                    "Mistral5EngramGraft requires a valid tekken.json (set "
                    "VLLM_MISTRAL5_ENGRAM_TEKKEN_PATH or place tekken.json "
                    f"in the model directory); looked at: {tp or '<unset>'}"
                )
        if store is None:
            store = Layer1EngramStore(
                Path(cfg.tables_dir),
                cache_rows=cfg.cache_rows,
                io_threads=cfg.io_threads,
                pin_scales=cfg.pin_scales,
            )
        try:
            # P2-3: everything after store creation is failure-safe - a
            # crash here (bad device, OOM, ...) must release the store's
            # fd / pinned `_scales_ram` / `atexit` ref instead of leaking
            # them until process exit.
            self.store = store
            self.id2b = id2b

            self._max_graph_tokens = int(cfg.max_graph_tokens)
            device_t = torch.device(device)
            self._alloc_graph_buffers(device_t)
            # Eager prefill staging (grown lazily; plain pageable numpy is fine
            # since the eager path copies synchronously in chunks).
            self._prefill_e_cpu: np.ndarray | None = None
            self._prefill_va_cpu: np.ndarray | None = None
            self._prefill_rows = 0
            self._prefill_active = False

            # Per-request lifecycle state (host-only).
            self._req_alpha: dict[str, float] = {}
            self._req_bridge: dict[str, CausalUtf8Bridge] = {}
            self._req_committed_len: dict[str, int] = {}
            self._req_suffix_start: dict[str, int] = {}
            # Exact CPU mirror of the prefill token ids `[0 .. prefill_len)`,
            # captured at `add_request` time. On real vLLM
            # `new_req_data.prompt_token_ids` already covers preemption-resume
            # generated tokens (len == prefill_len), which is what P0-3 needs.
            self._req_prefill_tokens: dict[str, list[int] | None] = {}

            self.to(device_t)
        except BaseException:
            store.close()
            raise

    def _alloc_graph_buffers(self, device_t: torch.device) -> None:
        """(Re)allocate the static CUDA-graph input buffers and the pinned
        host H2D staging ring for `_max_graph_tokens` rows."""
        pin_memory = device_t.type == "cuda" and torch.cuda.is_available()
        cap = self._max_graph_tokens
        # Static CUDA-graph input buffers (decoded rows + per-token alpha).
        self._e_buf_gpu = torch.zeros(
            (cap, self.d_engram), dtype=torch.float32, device=device_t
        )
        self._valid_alpha_buf_gpu = torch.zeros(
            cap, dtype=torch.float32, device=device_t
        )
        # Pinned host staging RING for the graph path (true async H2D).
        # `_RING_DEPTH` slots, zero-initialized: rows never gathered must
        # never feed garbage (e.g. Inf/NaN bit patterns) into the
        # graph-path GEMMs, and Step `T+1` stages into the NEXT slot so it
        # never overwrites pinned host memory while Step `T`'s async DMA is
        # still in flight (P0-2).
        self._e_cpu_ring = [
            torch.zeros(
                (cap, self.d_engram),
                dtype=torch.float32,
                device="cpu",
                pin_memory=pin_memory,
            )
            for _ in range(_RING_DEPTH)
        ]
        self._va_cpu_ring = [
            torch.zeros(
                cap, dtype=torch.float32, device="cpu", pin_memory=pin_memory
            )
            for _ in range(_RING_DEPTH)
        ]
        self._ring_idx = 0
        self._e_cpu_t = self._e_cpu_ring[0]
        self._va_cpu_t = self._va_cpu_ring[0]
        self._e_cpu = self._e_cpu_t.numpy()
        self._va_cpu = self._va_cpu_t.numpy()
        self._last_graph_had_engram = False

    def ensure_graph_capacity(self, min_tokens: int) -> None:
        """Grow the static CUDA-graph buffers to at least `min_tokens`
        rows (P0-4).

        Called from `ModelRunner.capture_model()` with the widest CUDA-graph
        capture size BEFORE any graph is captured, so a capture can never
        exceed (and silently bake a NO-OP into) the Engram decode path.
        Reallocation happens on the startup path only (no in-flight graph
        replays yet); it is a no-op when the buffers already fit.
        """
        min_tokens = int(min_tokens)
        if min_tokens <= self._max_graph_tokens:
            return
        device_t = self._e_buf_gpu.device
        self._max_graph_tokens = min_tokens
        self._alloc_graph_buffers(device_t)

    # ------------------------------------------------------------------
    # Adapter math (exact reference equation + norm cap)
    # ------------------------------------------------------------------
    @staticmethod
    def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return x * rms * w

    @torch.no_grad()
    def compute_delta(
        self, h_s2: torch.Tensor, e_fp32: torch.Tensor, valid_alpha: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Native V3 delta (dtype-matching `h_s2`) + tau-gated gate.

        Pure static tensor ops only: no host branches on tensor values, so
        this is safe inside captured CUDA graphs. `valid_alpha == 0` rows
        produce an exact 0.0 delta (and the caller additionally passes them
        through `torch.where` bit-exactly).
        """
        e_norm = self._rms_norm(e_fp32.float(), self.norm_e, self.eps).to(
            torch.bfloat16
        )
        k = F.linear(e_norm, self.w_key).float()
        v = F.linear(e_norm, self.w_val).float()
        h_f32 = h_s2.float()
        h_n = self._rms_norm(h_f32, self.norm_h, self.eps)
        k_n = self._rms_norm(k, self.norm_k, self.eps)
        z = (h_n * k_n).sum(dim=-1) / math.sqrt(self.d_model) + self.gate_bias
        g_raw = torch.sigmoid(z)
        g = torch.where(g_raw >= self.tau, g_raw, torch.zeros_like(g_raw))
        delta = (valid_alpha.to(g.dtype) * self.gamma * g).unsqueeze(-1) * v
        if self.norm_cap > 0.0:
            # CornetMachine relative norm cap: `||delta|| <= norm_cap *
            # ||h_s2||`. Scale-invariant identity for normal (10-30%)
            # injections (`clamp_max(1.0)` keeps `delta * 1.0` bit-exact);
            # clips only pathological spikes (e.g. the 344% `.` fires).
            h_norm = h_f32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            d_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cap_scale = ((self.norm_cap * h_norm) / d_norm).clamp_max(1.0)
            delta = delta * cap_scale
        delta = delta.to(h_s2.dtype)
        return delta, g

    @torch.no_grad()
    def apply_after_layer0(self, residual_streams: torch.Tensor) -> torch.Tensor:
        """Inject the staged delta strictly into stream 2, out-of-place.

        Decode / CUDA-graph path (`num_tokens <= max_graph_tokens`): static
        shape-fixed ops on the pre-staged device buffers. Eager prefill path
        (`num_tokens > max_graph_tokens`): chunked H2D from the host staging
        arrays, skipped entirely when nothing is staged this step.
        """
        num_tokens = int(residual_streams.shape[0])
        d = self.d_model
        num_streams = int(residual_streams.shape[-1]) // d
        s2_off = self.target_stream * d
        if num_tokens <= self._max_graph_tokens:
            e = self._e_buf_gpu[:num_tokens]
            va = self._valid_alpha_buf_gpu[:num_tokens]
            s2 = residual_streams[:, s2_off : s2_off + d]
            delta, _ = self.compute_delta(s2, e, va)
            active_mask = (va > 0.0).unsqueeze(-1)
            new_s2 = torch.where(active_mask, s2 + delta, s2)
            return self._reassemble(residual_streams, new_s2, s2_off, d, num_streams)
        if _is_capturing(residual_streams.device):
            # P0-4: a CUDA-graph capture wider than the static Engram
            # buffers would silently bake a NO-OP into the replayed graph.
            # `capture_model()` must have called `ensure_graph_capacity()`
            # with the widest capture size - fail loudly if it did not.
            raise RuntimeError(
                f"Mistral5EngramGraft CUDA graph capture "
                f"num_tokens={num_tokens} exceeds "
                f"max_graph_tokens={self._max_graph_tokens}"
            )
        # Eager prefill path.
        if not self._prefill_active or self._prefill_va_cpu is None:
            return residual_streams
        out = residual_streams.clone()
        chunk = int(self.cfg.prefill_chunk_tokens)
        device = residual_streams.device
        for lo in range(0, num_tokens, chunk):
            hi = min(lo + chunk, num_tokens)
            e = torch.from_numpy(np.ascontiguousarray(self._prefill_e_cpu[lo:hi])).to(
                device
            )
            va = torch.from_numpy(np.ascontiguousarray(self._prefill_va_cpu[lo:hi])).to(
                device
            )
            s2 = residual_streams[lo:hi, s2_off : s2_off + d]
            delta, _ = self.compute_delta(s2, e, va)
            active_mask = (va > 0.0).unsqueeze(-1)
            out[lo:hi, s2_off : s2_off + d] = torch.where(
                active_mask, s2 + delta, s2
            )
        return out

    @staticmethod
    def _reassemble(
        residual_streams: torch.Tensor,
        new_s2: torch.Tensor,
        s2_off: int,
        d: int,
        num_streams: int,
    ) -> torch.Tensor:
        """Out-of-place `[s0, s1, new_s2, ...]` reassembly (never mutates the
        input tensor)."""
        if num_streams == 3 and s2_off == 2 * d:
            return torch.cat((residual_streams[:, :s2_off], new_s2), dim=-1)
        pieces = []
        for s in range(num_streams):
            if s == s2_off // d:
                pieces.append(new_s2)
            else:
                pieces.append(residual_streams[:, s * d : (s + 1) * d])
        return torch.cat(pieces, dim=-1) if len(pieces) > 1 else pieces[0]

    # ------------------------------------------------------------------
    # Per-request lifecycle
    # ------------------------------------------------------------------
    def add_request(
        self,
        req_id: str,
        sampling_params: Any,
        token_ids: Any = None,
        prompt_token_ids: Any = None,
    ) -> None:
        """Track an opt-in request (`extra_args["engram_alpha"] > 0` and
        `cfg.alpha > 0`). Untracked requests have every staging slot forced
        to `valid_alpha = 0.0` -> bit-exact lossless.

        `token_ids` is the EXACT prefill token list
        (`new_req_data.prefill_token_ids`: on real vLLM a CPU
        `list[int]` of length `prefill_len`, including preemption-resume
        generated tokens - P0-3). It becomes the zero-sync CPU mirror the
        prefill path reads. The legacy `prompt_token_ids` mirror
        (`new_req_data.prompt_token_ids`) is used only when `token_ids`
        is not provided (minimal test doubles).
        Invalid `engram_alpha` values (bool / non-finite) are ignored and
        treated as `0.0` with a warning (P1-3). The optional per-request
        `engram_suffix_start_pos` (suffix-only groundwork) suppresses
        prefill store lookups before that absolute prompt position while
        the bridge still advances for exact trailing context.
        """
        extra = getattr(sampling_params, "extra_args", None) or {}
        raw = extra.get("engram_alpha", 0.0)
        try:
            alpha = _parse_valid_alpha(raw)
        except ValueError:
            logger.warning(
                "Ignoring invalid engram_alpha=%r for request %s "
                "(treating as 0.0 / lossless).",
                raw,
                req_id,
            )
            alpha = 0.0
        if alpha > 0.0 and self.cfg.alpha > 0.0:
            mirror = token_ids if token_ids is not None else prompt_token_ids
            self._req_alpha[req_id] = alpha
            self._req_bridge[req_id] = CausalUtf8Bridge()
            self._req_committed_len[req_id] = 0
            self._req_suffix_start[req_id] = _parse_suffix_start(
                extra.get("engram_suffix_start_pos", 0)
            )
            self._req_prefill_tokens[req_id] = (
                None if mirror is None else [int(t) for t in mirror]
            )
        else:
            self._remove_req(req_id)

    def finish_requests(self, req_ids: Any) -> None:
        for rid in req_ids:
            self._remove_req(rid)

    def _remove_req(self, req_id: str) -> None:
        self._req_alpha.pop(req_id, None)
        self._req_bridge.pop(req_id, None)
        self._req_committed_len.pop(req_id, None)
        self._req_suffix_start.pop(req_id, None)
        self._req_prefill_tokens.pop(req_id, None)

    # ------------------------------------------------------------------
    # Pre-forward staging (host-side, before CUDA-graph replay)
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_num_computed(
        input_batch: Any, req_states: Any, i: int, req_idx: int
    ) -> int:
        arr = getattr(input_batch, "num_computed_tokens_np", None)
        if arr is not None and i < arr.shape[0]:
            return int(arr[i])
        for name in ("num_computed_tokens_cpu", "num_computed_tokens_np"):
            cand = getattr(req_states, name, None)
            if cand is not None:
                return int(cand[req_idx])
        return 0

    def _resolve_prefill_len(
        self,
        input_batch: Any,
        req_states: Any,
        batch_idx: int,
        req_idx: int,
        rid: str,
    ) -> int:
        """Resolve `prefill_len` (NOT `prompt_len`) for one request (P0-3).

        `prefill_len` is the number of tokens passed to the model runner.
        On preemption-resume vLLM re-adds the request with
        `prefill_len > prompt_len` (prompt + already-generated tokens);
        using `num_prompt_tokens` there would mis-route generated tokens
        into the decode path and double/miss feeds.
        """
        # 1. Exact CPU mirror captured at `add_request` time
        #    (`new_req_data.prompt_token_ids`, len == prefill_len).
        mirror = self._req_prefill_tokens.get(rid)
        if mirror is not None:
            return len(mirror)
        # 2. Batch-level prefill_len (real vLLM `InputBatch`).
        pl_np = getattr(input_batch, "prefill_len_np", None)
        if pl_np is not None and batch_idx < pl_np.shape[0]:
            return int(pl_np[batch_idx])
        # 3. Request-state prefill_len (UVA-backed on real vLLM).
        pl = getattr(req_states, "prefill_len", None)
        if pl is not None:
            np_view = getattr(pl, "np", None)
            if np_view is not None:
                return int(np_view[req_idx])
        # 4. Minimal test doubles only.
        cand = getattr(req_states, "num_prompt_tokens", None)
        if cand is not None:
            return int(cand[req_idx])
        pl = getattr(req_states, "prompt_len", None)
        if pl is not None:
            np_view = getattr(pl, "np", None)
            if np_view is not None:
                return int(np_view[req_idx])
        return 0

    def _prefill_token_window(
        self,
        rid: str,
        req_states: Any,
        req_idx: int,
        win_start: int,
        win_end: int,
    ) -> list[int] | None:
        """Prefill token ids `[win_start : win_end)` - CPU sources ONLY
        (ZERO GPU sync): the `add_request` mirror first, then CPU fallbacks
        for minimal unit-test doubles. Returns `None` when no CPU source
        covers the window (caller stages nothing -> lossless rows)."""
        if win_end <= win_start:
            return []
        mirror = self._req_prefill_tokens.get(rid)
        if mirror is not None and win_end <= len(mirror):
            return mirror[win_start:win_end]
        ptids = getattr(req_states, "prefill_token_ids", None)
        if ptids is not None and win_end <= len(ptids):
            return [int(t) for t in ptids[win_start:win_end]]
        ati = getattr(req_states, "all_token_ids", None)
        np_view = getattr(ati, "np", None) if ati is not None else None
        if np_view is not None and req_idx < np_view.shape[0]:
            return [int(t) for t in np_view[req_idx, win_start:win_end].tolist()]
        if isinstance(ati, np.ndarray) and ati.ndim == 2 and req_idx < ati.shape[0]:
            return [int(t) for t in ati[req_idx, win_start:win_end].tolist()]
        return None

    def _committed_token_window(
        self,
        rid: str,
        req_states: Any,
        req_idx: int,
        win_start: int,
        win_end: int,
    ) -> list[int] | None:
        """Committed token ids `[win_start : win_end)` from vLLM's
        ground-truth `req_states.all_token_ids` (P0-2). The GPU tensor read
        is one tiny host copy; the caller has already synchronized Step
        `T`'s post-update via the `num_computed_tokens.gpu` `.item()` read.
        CPU mirrors serve as the fallback for unit tests. Returns `None`
        when no source covers the window (caller leaves bridge state
        untouched rather than claiming a length it has not consumed)."""
        if win_end <= win_start:
            return []
        ati = getattr(req_states, "all_token_ids", None)
        if ati is not None:
            gpu = getattr(ati, "gpu", None)
            if gpu is not None and req_idx < gpu.shape[0]:
                return [
                    int(t)
                    for t in gpu[req_idx, win_start:win_end]
                    .detach()
                    .to("cpu")
                    .tolist()
                ]
            np_view = getattr(ati, "np", None)
            if np_view is not None and req_idx < np_view.shape[0]:
                return [int(t) for t in np_view[req_idx, win_start:win_end].tolist()]
            if isinstance(ati, np.ndarray) and ati.ndim == 2 and req_idx < ati.shape[0]:
                return [int(t) for t in ati[req_idx, win_start:win_end].tolist()]
        mirror = self._req_prefill_tokens.get(rid)
        if mirror is not None and win_end <= len(mirror):
            return mirror[win_start:win_end]
        return None

    @staticmethod
    def _clamp_suffix_start(req_states: Any, req_idx: int, suffix_start: int) -> int:
        """Clamp `engram_suffix_start_pos` to the request's `prompt_len`
        (P2-5).

        `suffix_start` is an absolute PROMPT position. On preemption-resume
        `prefill_len = prompt_len + generated`, so an unclamped
        `suffix_start > prompt_len` would also suppress scoring of
        already-generated OUTPUT tokens replayed inside the resume prefill.
        Clamping to `prompt_len` keeps the suppression strictly inside the
        prompt. Only vLLM's ground-truth `req_states.prompt_len.np` is
        consulted; when it is unavailable (minimal test doubles) the value
        is returned unchanged (100% identical to today).
        """
        if suffix_start <= 0:
            return suffix_start
        pl = getattr(req_states, "prompt_len", None)
        np_view = getattr(pl, "np", None) if pl is not None else None
        if np_view is not None and req_idx < np_view.shape[0]:
            prompt_len = int(np_view[req_idx])
            if prompt_len > 0 and suffix_start > prompt_len:
                return prompt_len
        return suffix_start

    def prepare_batch(
        self,
        input_batch: Any,
        req_states: Any,
        padded_num_tokens: int | None = None,
    ) -> None:
        """Stage per-token engram rows + alphas BEFORE the model forward /
        CUDA-graph replay - on the MAIN worker thread, synchronized against
        vLLM's ground-truth request state (P0-2: the async output thread
        never touches bridge state, so there is no cross-thread race and no
        `t0` to clobber).

        Zero-op (`0.00 ms`) whenever no Engraft request is scheduled: a
        single `any()` host check, plus one tiny async GPU memset when
        transitioning a previously-Engrafted graph back to the lossless
        state (never captured - see `_is_capturing`).
        """
        self._prefill_active = False
        req_ids = input_batch.req_ids
        has_engram = any(rid in self._req_alpha for rid in req_ids)

        if not has_engram:
            if self._last_graph_had_engram and not _is_capturing(
                self._e_buf_gpu.device
            ):
                self._valid_alpha_buf_gpu.zero_()
                self._last_graph_had_engram = False
            return

        num_tokens = int(input_batch.num_tokens)
        if padded_num_tokens is None:
            padded_num_tokens = int(input_batch.num_tokens_after_padding)
        rows = max(
            num_tokens,
            int(input_batch.num_tokens_after_padding),
            int(padded_num_tokens),
        )

        graph_mode = rows <= self._max_graph_tokens
        if graph_mode:
            # Rotate the pinned H2D ring BEFORE staging (P0-2): Step `T+1`
            # must never overwrite the pinned slot that Step `T`'s async
            # DMA is still reading from (`async_scheduling=True`).
            self._ring_idx = (self._ring_idx + 1) % _RING_DEPTH
            self._e_cpu_t = self._e_cpu_ring[self._ring_idx]
            self._va_cpu_t = self._va_cpu_ring[self._ring_idx]
            self._e_cpu = self._e_cpu_t.numpy()
            self._va_cpu = self._va_cpu_t.numpy()
            e_staged = self._e_cpu
            va_staged = self._va_cpu
        else:
            self._ensure_prefill_capacity(rows)
            e_staged = self._prefill_e_cpu
            va_staged = self._prefill_va_cpu
        va_staged[:rows] = 0.0
        staged_hids: list[tuple[int, ...] | None] = [None] * num_tokens
        # P1-5: True iff at least one token slot staged a row
        # (`va_staged[qpos] > 0.0`) - a 100%-suppressed chunk (e.g. a
        # suffix-only prefix segment) must cost ZERO store gathers.
        any_staged = False

        qsl = input_batch.query_start_loc_np
        idx_map = input_batch.idx_mapping_np
        decode_enabled = self.cfg.decode_enabled
        gate_on = self.cfg.alnum_gate
        id2b = self.id2b

        for i, rid in enumerate(req_ids):
            q_start, q_end = int(qsl[i]), int(qsl[i + 1])
            if q_end <= q_start:
                continue  # padding row (FULL-graph slots keep va = 0.0)
            if rid not in self._req_alpha:
                continue  # lossless rows: va stays 0.0 (bit-exact)
            alpha = self._req_alpha[rid]
            req_idx = int(idx_map[i])
            num_computed = self._resolve_num_computed(
                input_batch, req_states, i, req_idx
            )
            prefill_len = self._resolve_prefill_len(
                input_batch, req_states, i, req_idx, rid
            )
            bridge = self._req_bridge[rid]
            # P2-5: never let a stale prompt-position suffix window
            # suppress already-generated output tokens on preemption-resume
            # (`prefill_len > prompt_len`) - clamp to `prompt_len`.
            suffix_start = self._clamp_suffix_start(
                req_states, req_idx, self._req_suffix_start.get(rid, 0)
            )

            # ---- Prefill portion (prompt tokens still being computed) ----
            # Prompt tokens are read STRICTLY from the CPU mirror captured
            # at `add_request` time (ZERO GPU sync).
            prefill_n = min(q_end - q_start, prefill_len - num_computed)
            if prefill_n < 0:
                prefill_n = 0
            if prefill_n > 0:
                if self._req_committed_len[rid] != num_computed:
                    # Self-healing rebuild (prefix-cache hits AND
                    # preemption resume): restore the exact bridge context
                    # from the trailing 256-token CPU mirror window.
                    rebuilt = CausalUtf8Bridge()
                    lo = max(0, num_computed - 256)
                    window = self._prefill_token_window(
                        rid, req_states, req_idx, lo, num_computed
                    )
                    if window:
                        for tid in window:
                            rebuilt.feed_token_id(int(tid), id2b)
                    self._req_bridge[rid] = rebuilt
                    bridge = rebuilt
                    self._req_committed_len[rid] = num_computed
                feed = self._prefill_token_window(
                    rid,
                    req_states,
                    req_idx,
                    num_computed,
                    num_computed + prefill_n,
                )
                fed = 0
                if feed is not None:
                    n_feed = min(prefill_n, len(feed))
                    for j in range(n_feed):
                        qpos = q_start + j
                        win_str, raw = bridge.feed_token_id(int(feed[j]), id2b)
                        if win_str is None:
                            continue
                        if num_computed + j < suffix_start:
                            # Suffix-only groundwork: keep advancing the
                            # bridge (exact trailing 256-byte context
                            # approaching the suffix) with ZERO store
                            # hash/pread, leaving the row bit-exact
                            # lossless (valid_alpha stays 0.0).
                            continue
                        hids, tail4 = self.store.hash_window_with_tail4(win_str)
                        if hids is None:
                            continue
                        if gate_on and not passes_alnum_gate(
                            raw, win_str, tail4, mode=gate_on
                        ):
                            continue
                        staged_hids[qpos] = hids
                        va_staged[qpos] = alpha
                        any_staged = True
                    fed = n_feed
                self._req_committed_len[rid] = num_computed + fed

            # ---- Decode portion (speculative draft scoring) ----
            decode_n = (q_end - q_start) - prefill_n
            if decode_n <= 0:
                continue
            if not decode_enabled:
                # Prefill-Only Mode: ZERO GPU sync, zero decode overhead.
                continue

            # Ground-truth committed length, synchronized on THIS (main
            # worker) thread (P0-2). For pure decode steps a tiny D2H
            # `.item()` synchronizes Step `T`'s `_post_update_kernel`, so
            # `req_states.all_token_ids.gpu` and `input_batch.input_ids`
            # below are 100% finalized even under `async_scheduling=True`.
            if prefill_n > 0:
                # Mixed prefill+draft step (P1-2): the bridge above is
                # already exact right up to `prefill_len`.
                true_nc = num_computed + prefill_n
            else:
                nct = getattr(req_states, "num_computed_tokens", None)
                nct_gpu = getattr(nct, "gpu", None)
                if nct_gpu is not None:
                    true_nc = int(nct_gpu[req_idx].item())
                else:
                    true_nc = num_computed

            # Bring the committed bridge to the EXACT position `true_nc`
            # (verified tokens only - rejected MTP drafts never touch it,
            # and preemption / rollback jumps are handled below).
            cur_len = self._req_committed_len[rid]
            if cur_len != true_nc:
                if cur_len < true_nc and (true_nc - cur_len) <= 256:
                    win_start = cur_len  # just the newly committed tokens
                else:
                    # Preemption / jump / rollback: rebuild from the
                    # trailing 256-token window (the bridge suffix state is
                    # fully determined by its last <=256 bytes).
                    bridge = CausalUtf8Bridge()
                    self._req_bridge[rid] = bridge
                    win_start = max(0, true_nc - 256)
                window = self._committed_token_window(
                    rid, req_states, req_idx, win_start, true_nc
                )
                if window is None:
                    # No readable token source (minimal test double):
                    # leave the bridge claiming nothing rather than a
                    # length it has not actually consumed.
                    self._req_committed_len[rid] = win_start
                else:
                    for tid in window:
                        bridge.feed_token_id(int(tid), id2b)
                    self._req_committed_len[rid] = win_start + len(window)

            # This request's decode tokens only (e.g. 8 int32s) - never
            # issued for lossless-only batches.
            dec_tids = (
                input_batch.input_ids[q_start + prefill_n : q_end]
                .detach()
                .to("cpu", non_blocking=False)
                .tolist()
            )
            # MTP-7 lookahead WITHOUT ever mutating committed state.
            tmp_bridge = bridge.clone()
            n_score = min(len(dec_tids), int(self.cfg.decode_max_pos))
            for j in range(n_score):
                qpos = q_start + prefill_n + j
                win_str, raw = tmp_bridge.feed_token_id(int(dec_tids[j]), id2b)
                if win_str is None:
                    continue
                hids, tail4 = self.store.hash_window_with_tail4(win_str)
                if hids is None:
                    continue
                if gate_on and not passes_alnum_gate(
                    raw, win_str, tail4, mode=gate_on
                ):
                    continue
                staged_hids[qpos] = hids
                va_staged[qpos] = alpha
                any_staged = True

        # Batched O(1) pread gather (dedup across the whole batch).
        # P1-5: skip the store gather entirely when NOTHING staged a row
        # (zero preads, zero dequant, zero wasted work on 100%-suppressed
        # suffix-only prefix chunks).
        if any_staged and num_tokens > 0:
            self.store.gather_batch_fp32(staged_hids, e_staged[:num_tokens])

        if graph_mode:
            # Static graph buffers: rows `[num_tokens, rows)` (FULL-graph
            # padding) keep `valid_alpha = 0.0` -> bit-exact masked rows.
            # Async H2D from the ring slot staged above; the next
            # graph-mode step rotates to a fresh slot (P0-2).
            self._e_buf_gpu[:num_tokens].copy_(
                self._e_cpu_t[:num_tokens], non_blocking=True
            )
            self._valid_alpha_buf_gpu[:rows].copy_(
                self._va_cpu_t[:rows], non_blocking=True
            )
            self._last_graph_had_engram = True
        else:
            # P1-5: `_prefill_active` follows the ACTUAL staged state - a
            # fully-suppressed eager prefill chunk must leave the flag
            # False so `apply_after_layer0` early-returns before ANY H2D
            # copy / delta GEMM (0.00 ms lossless step).
            self._prefill_active = any_staged
            # P0-1: NEVER clear `_last_graph_had_engram` without actually
            # zeroing `_valid_alpha_buf_gpu` - a stale nonzero mask would
            # otherwise leak into a future LOSSLESS graph replay (the
            # `has_engram == False` cleanup is gated on this flag). The
            # memset is stream-ordered after Step `T`'s async H2D (same
            # stream) and never captured.
            if self._last_graph_had_engram and not _is_capturing(
                self._e_buf_gpu.device
            ):
                self._valid_alpha_buf_gpu.zero_()
                self._last_graph_had_engram = False

    def _ensure_prefill_capacity(self, rows: int) -> None:
        if self._prefill_e_cpu is None or self._prefill_rows < rows:
            cap = max(rows, 1024)
            self._prefill_e_cpu = np.zeros((cap, self.d_engram), dtype=np.float32)
            self._prefill_va_cpu = np.zeros(cap, dtype=np.float32)
            self._prefill_rows = cap
        # Stale rows beyond the per-step zeroed `va[:rows]` are always
        # masked by `va == 0` inside `apply_after_layer0`, so no further
        # clearing is needed here.

    def close(self) -> None:
        store = getattr(self, "store", None)
        if store is not None and hasattr(store, "close"):
            store.close()
