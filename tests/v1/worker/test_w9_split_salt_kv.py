# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Track-4 W9: `aLoRA`-style split-salt
prefix-stock + suffix-active cross-variant KV & GDP SSM sharing.

Covers:
1. `generate_block_hash_extra_keys` + full `hash_request_tokens` block-hash
   chain: with `block_size=1600` and `P=3200` on a 4,000-token prompt, the
   stock prefix blocks 0 (`0..1599`) and 1 (`1600..3199`) hash BIT-EXACTLY
   IDENTICALLY across Stock / Suffix-Engram / Suffix-Uncensored /
   Suffix-Uncensored-Engram-Loop, while the split block 2 (`3200..4799`)
   and the chained block 3 (`4800..6399`) are pairwise distinct (zero stock
   contamination). Unaligned split positions and `P == 0` (full isolation)
   are covered too, plus the default-OFF `suffix_cache_salt=None` no-op.
2. Serving router hooks: default-OFF (`*_SUFFIX_ONLY=0`) keeps the exact
   legacy `cache_salt`s; `*_SUFFIX_ONLY=1` with `L=4000` seeds
   `cache_salt="__fw_base__"`, attaches `suffix_cache_salt=(3200, tag)`
   and arms `engram_suffix_start_pos` / `freeweights_suffix_start_pos`;
   `L=500` (`P=0`) falls back to the legacy full-salt path; per-request
   `extra_args` overrides, alpha-tagged suffixes, `VLLM_SPLIT_SALT_BLOCK_SIZE`
   override/clamping and `__fw_uncens__|__engram_l1_v3__` composition.
3. Plumbing: `EngineCoreRequest` msgpack round-trip preserves
   `suffix_cache_salt` (and stays byte-compatible when absent);
   `Request.from_engine_core_request` forwards it; `Request` block hashing
   consumes it end-to-end.
4. Worker-side per-token position masking in `freeweights.py`: prefix rows
   (`abs_pos < suffix_start`) get strength `0.0`, suffix + decode rows get
   the request strength `1.0`; chunked prefill, warm prefix-cache hits,
   mixed batches, preemption-resume `prompt_len` clamping, eager
   `_fw_all_zero` skip transitions, `_fw_last_state` H2D caching, the
   `VLLM_FREEWEIGHTS_FAST=0` fallback path and the
   `freeweights_suffix_start_pos` parse safety (bool / non-finite
   rejection).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    generate_block_hash_extra_keys,
    get_request_block_hasher,
    init_none_hash,
    to_event_extra_keys,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 1600
SPLIT_POS = 3200  # P for L = 4000: ((4000 - 1) // 1600) * 1600
ENGRAM_SALT = "__engram_l1_v3__"
FW_BASE_SALT = "__fw_base__"
FW_UNCENS_SALT = "__fw_uncens__"


@pytest.fixture(autouse=True)
def _hash_fn():
    init_none_hash(sha256)


# ---------------------------------------------------------------------------
# 1. Block-hash chain: prefix-stock parity + suffix isolation
# ---------------------------------------------------------------------------


def _make_request(
    request_id: str,
    prompt_token_ids: list[int],
    cache_salt: str | None,
    suffix_cache_salt: tuple[int, str] | None = None,
    block_size: int = BLOCK_SIZE,
) -> Request:
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        cache_salt=cache_salt,
        suffix_cache_salt=suffix_cache_salt,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    return request


def _l4_request(variant_salt: str | None, suffix: tuple[int, str] | None) -> Request:
    """A 4,000-token prompt request grown to 6,400 tokens so all four
    1,600-token blocks (the last two of which carry the active suffix) are
    fully hashed - exactly like a real decode continuation."""
    request = _make_request("req", list(range(4000)), variant_salt, suffix)
    # 2 full prefix blocks already hashed; generate 2400 tokens to fill
    # blocks 2 and 3.
    request.append_output_token_ids(list(range(100, 2500)))
    assert len(request.block_hashes) == 4
    return request


_STOCK = (FW_BASE_SALT, None)
_SUFFIX_ENGRAM = (FW_BASE_SALT, (SPLIT_POS, ENGRAM_SALT))
_SUFFIX_UNCENS = (FW_BASE_SALT, (SPLIT_POS, FW_UNCENS_SALT))
_SUFFIX_COMBINED = (
    FW_BASE_SALT,
    (SPLIT_POS, f"{FW_UNCENS_SALT}|{ENGRAM_SALT}"),
)


def test_w9_prefix_blocks_bit_identical_across_variants() -> None:
    """Blocks 0..1 (strictly below P=3200) hash BIT-EXACTLY identically
    across Stock and every suffix variant (100% lossless sharing)."""
    variants = [_STOCK, _SUFFIX_ENGRAM, _SUFFIX_UNCENS, _SUFFIX_COMBINED]
    requests = [_l4_request(salt, suffix) for salt, suffix in variants]

    stock = requests[0]
    for other in requests[1:]:
        # Bit-exact prefix parity: blocks 0 and 1.
        assert other.block_hashes[0] == stock.block_hashes[0]
        assert other.block_hashes[1] == stock.block_hashes[1]
        # The prefix hashes must differ from the salted suffix hashes.
        assert stock.block_hashes[0] != other.block_hashes[2]


def test_w9_suffix_blocks_pairwise_distinct() -> None:
    """Block 2 (contains P=3200) and the chained block 3 are pairwise
    distinct across the 4 variants - zero Stock contamination possible."""
    variants = [_STOCK, _SUFFIX_ENGRAM, _SUFFIX_UNCENS, _SUFFIX_COMBINED]
    requests = [_l4_request(salt, suffix) for salt, suffix in variants]

    for idx in (2, 3):
        hashes = [req.block_hashes[idx] for req in requests]
        assert len(set(hashes)) == 4, f"block {idx} hashes must be 4-distinct"
    # SHA-256 chaining: salted block 3 also differs per variant even though
    # its own token ids + suffix tag repeat, because block 2 differs.
    assert requests[0].block_hashes[3] != requests[1].block_hashes[3]


def test_w9_generate_block_hash_extra_keys_suffix_window() -> None:
    """`generate_block_hash_extra_keys` injects `("suffix_salt", tag)` ONLY
    at the first block containing `suffix_cache_salt[0]`."""

    class _MiniReq:
        lora_request = None
        prompt_embeds = None
        mm_features: list[Any] = []
        cache_salt = FW_BASE_SALT
        suffix_cache_salt: tuple[int, str] | None = (SPLIT_POS, ENGRAM_SALT)
        _prompt_embeds_per_block_hashes: dict[Any, Any] = {}

    req = _MiniReq()
    # Blocks strictly below P: no suffix key (block 0 still carries the
    # base cache_salt; block 1 carries no extra keys at all).
    extra, _ = generate_block_hash_extra_keys(req, 0, 1600, 0)
    assert extra is not None
    assert ("suffix_salt", ENGRAM_SALT) not in extra
    extra, _ = generate_block_hash_extra_keys(req, 1600, 3200, 0)
    assert ("suffix_salt", ENGRAM_SALT) not in (extra or ())
    # Block containing P (block-aligned: start == P): suffix key present.
    extra, _ = generate_block_hash_extra_keys(req, 3200, 4800, 0)
    assert ("suffix_salt", ENGRAM_SALT) in extra
    # A later block: suffix key present ONLY via hash chaining (the extra
    # keys of block 3 carry no salt entry again).
    extra3, _ = generate_block_hash_extra_keys(req, 4800, 6400, 0)
    assert ("suffix_salt", ENGRAM_SALT) not in (extra3 or ())

    # Unaligned split position inside block 2 still lands on block 2 only.
    req.suffix_cache_salt = (3300, FW_UNCENS_SALT)
    extra, _ = generate_block_hash_extra_keys(req, 1600, 3200, 0)
    assert ("suffix_salt", FW_UNCENS_SALT) not in (extra or ())
    extra, _ = generate_block_hash_extra_keys(req, 3200, 4800, 0)
    assert ("suffix_salt", FW_UNCENS_SALT) in extra

    # suffix_pos == 0 lands on block 0 (full isolation).
    req.suffix_cache_salt = (0, FW_UNCENS_SALT)
    extra, _ = generate_block_hash_extra_keys(req, 0, 1600, 0)
    assert ("suffix_salt", FW_UNCENS_SALT) in extra

    # KV-cache events: BlockPool passes the request cleanly and the untagged
    # per-block event list publishes the bare suffix tag (same treatment as
    # cache_salt keys).
    req.suffix_cache_salt = (SPLIT_POS, ENGRAM_SALT)
    extra, _ = generate_block_hash_extra_keys(req, 3200, 4800, 0)
    events = to_event_extra_keys([None, extra])
    assert events is not None
    assert events[0] is None
    assert ENGRAM_SALT in events[1]


def test_w9_default_off_suffix_none_hashes_untouched() -> None:
    """`suffix_cache_salt=None` (strict default) hashes identically to a
    request that predates the feature: byte-identical block hashes."""
    legacy = _make_request("legacy", list(range(4000)), FW_BASE_SALT)
    legacy.append_output_token_ids(list(range(100, 2500)))
    fresh = _l4_request(FW_BASE_SALT, None)
    assert legacy.block_hashes == fresh.block_hashes
    # And a no-salt request is untouched as well.
    nosalt = _make_request("nosalt", list(range(4000)), None)
    nosalt.append_output_token_ids(list(range(100, 2500)))
    assert len(set(nosalt.block_hashes)) == 4


def test_w9_unaligned_suffix_prefix_still_shared() -> None:
    """An UNALIGNED split position (3300) still keeps every block strictly
    below it bit-identical to Stock (end_token_idx <= s_pos has no salt)."""
    stock = _l4_request(FW_BASE_SALT, None)
    unaligned = _l4_request(FW_BASE_SALT, (3300, ENGRAM_SALT))
    assert unaligned.block_hashes[0] == stock.block_hashes[0]
    assert unaligned.block_hashes[1] == stock.block_hashes[1]
    assert unaligned.block_hashes[2] != stock.block_hashes[2]
    assert unaligned.block_hashes[3] != stock.block_hashes[3]


def test_w9_zero_split_pos_full_isolation() -> None:
    """`suffix_cache_salt=(0, tag)` isolates from block 0 onward - 100%
    identical isolation semantics to the legacy full salt."""
    short = _make_request("short", list(range(2000)), FW_BASE_SALT, (0, ENGRAM_SALT))
    stock = _make_request("stock", list(range(2000)), FW_BASE_SALT)
    assert short.block_hashes[0] != stock.block_hashes[0]


def _l4_request_lookahead(
    prompt_len: int,
    suffix: tuple[int, str] | None,
    grow_to: int,
) -> Request:
    """A request hashed with the MTP lookahead hasher
    (`num_hash_lookahead_tokens=1`), grown to `grow_to` tokens so the
    blocks demanded by the caller are fully hashed."""
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id="req-lookahead",
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=sampling_params,
        pooling_params=None,
        cache_salt=FW_BASE_SALT,
        suffix_cache_salt=suffix,
        block_hasher=get_request_block_hasher(
            BLOCK_SIZE, sha256, num_hash_lookahead_tokens=1
        ),
    )
    if grow_to > prompt_len:
        request.append_output_token_ids(list(range(100, 100 + grow_to - prompt_len)))
    return request


def test_w9_mtp_lookahead_no_prefix_oversalting() -> None:
    """P1-1: with `num_hash_lookahead_tokens=1` (MTP), the lookahead token
    at position `P` must NOT over-salt block `[P - B, P)`: block 0 of
    L=2000 (P=1600) and blocks 0..1 of L=4000 (P=3200) stay BIT-EXACT with
    Stock, while the first block `[P, P + B)` is distinct."""
    # L=2000 -> P=1600: block 0 ([0,1600)) hashes with lookahead token 1600
    # == P; the suffix guard must NOT fire on the extended hash window.
    stock = _l4_request_lookahead(2000, None, 3201)
    suffixed = _l4_request_lookahead(2000, (1600, FW_UNCENS_SALT), 3201)
    # 3201 tokens - 1 lookahead = 3200 -> exactly blocks 0 and 1 hashed.
    assert len(stock.block_hashes) == 2
    assert len(suffixed.block_hashes) == 2
    # Block 0: bit-exact Stock parity despite the lookahead touching P.
    assert suffixed.block_hashes[0] == stock.block_hashes[0]
    # Block 1 ([1600,3200) == [P, P+B)): properly isolated.
    assert suffixed.block_hashes[1] != stock.block_hashes[1]

    # L=4000 -> P=3200: blocks 0..1 share, block 2 ([P, P+B)) is distinct.
    stock = _l4_request_lookahead(4000, None, 4801)
    suffixed = _l4_request_lookahead(4000, (SPLIT_POS, ENGRAM_SALT), 4801)
    # 4801 tokens - 1 lookahead = 4800 -> blocks 0, 1, 2 hashed.
    assert len(stock.block_hashes) == 3
    assert len(suffixed.block_hashes) == 3
    assert suffixed.block_hashes[0] == stock.block_hashes[0]
    assert suffixed.block_hashes[1] == stock.block_hashes[1]
    assert suffixed.block_hashes[2] != stock.block_hashes[2]

    # The lookahead extra keys themselves are identical on shared blocks
    # (same `(extra_keys, lookahead_token)` shape), so parity is genuine.
    suffix_tag = ENGRAM_SALT
    req = _l4_request_lookahead(4000, (SPLIT_POS, ENGRAM_SALT), 4000)
    # Block 0 window EXTENDED by the lookahead reaches token 1600; block 1
    # reaches 3200 == P. Neither may carry the suffix key ...
    extra, _ = generate_block_hash_extra_keys(
        req, 0, 1601, 0, suffix_end_token_idx=1600
    )
    assert ("suffix_salt", suffix_tag) not in (extra or ())
    extra, _ = generate_block_hash_extra_keys(
        req, 1600, 3201, 0, suffix_end_token_idx=3200
    )
    assert ("suffix_salt", suffix_tag) not in (extra or ())
    # ... while the DEFAULT (no suffix_end override) still fires on that
    # same block-1 window - i.e. the guard, not the check itself, was the
    # fix (lookahead token P must not salt block [P - B, P)).
    extra, _ = generate_block_hash_extra_keys(req, 1600, 3201, 0)
    assert ("suffix_salt", suffix_tag) in extra
    # Block 2 ([3200,4800)) carries the suffix key in both modes.
    extra, _ = generate_block_hash_extra_keys(
        req, 3200, 4801, 0, suffix_end_token_idx=4800
    )
    assert ("suffix_salt", suffix_tag) in extra


# ---------------------------------------------------------------------------
# 2. Serving router hooks
# ---------------------------------------------------------------------------


def _serving_mod():
    return pytest.importorskip("vllm.entrypoints.serve.engine.serving")


def _run_routing(mod: Any, alias: str, engine_input: dict, sp: Any) -> None:
    mod.BaseServing._apply_freeweights_model_routing(None, alias, engine_input, sp)
    mod.BaseServing._apply_engram_model_routing(None, alias, engine_input, sp)


def _engine_input(length: int) -> dict:
    return {"prompt_token_ids": list(range(length))}


def test_w9_serving_default_off_legacy_salts(monkeypatch) -> None:
    """`*_SUFFIX_ONLY` unset/0: byte-identical legacy salts, no
    `suffix_cache_salt`, no start-pos arming."""
    mod = _serving_mod()
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-engram",
    )
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", raising=False)
    monkeypatch.delenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", raising=False)
    monkeypatch.delenv("VLLM_SPLIT_SALT_BLOCK_SIZE", raising=False)

    # Base alias: legacy strength-0.0 + base salt only.
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert "suffix_cache_salt" not in engine_input
    assert sp.extra_args["freeweights_strength"] == 0.0
    assert "engram_suffix_start_pos" not in (sp.extra_args or {})
    assert "freeweights_suffix_start_pos" not in (sp.extra_args or {})

    # Engram alias: legacy FULL salt (tag inside cache_salt).
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == f"{FW_BASE_SALT}|{ENGRAM_SALT}"
    assert "suffix_cache_salt" not in engine_input
    assert "engram_suffix_start_pos" not in (sp.extra_args or {})

    # Uncensored alias (not a base alias): untouched.
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert "cache_salt" not in engine_input
    assert "suffix_cache_salt" not in engine_input


def test_w9_serving_suffix_only_engram(monkeypatch) -> None:
    """`VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY=1`, L=4000: base salt seeds to
    `__fw_base__`, Engram tag moves into `suffix_cache_salt=(3200, tag)`,
    `engram_suffix_start_pos=3200` arms the worker prefill window."""
    mod = _serving_mod()
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-engram",
    )
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "1")
    monkeypatch.delenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", raising=False)

    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, ENGRAM_SALT)
    assert sp.extra_args["engram_alpha"] == pytest.approx(1.0)
    assert sp.extra_args["engram_suffix_start_pos"] == SPLIT_POS
    assert "freeweights_suffix_start_pos" not in (sp.extra_args or {})
    assert sp.extra_args["freeweights_strength"] == 0.0
    # The base-alias request itself stays untouched (Stock = strength 0).
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert "suffix_cache_salt" not in engine_input


def test_w9_serving_suffix_only_freeweights(monkeypatch) -> None:
    """`VLLM_FREEWEIGHTS_SUFFIX_ONLY=1`, L=4000: uncensored request seeds
    `__fw_base__` + `suffix_cache_salt=(3200, "__fw_uncens__")` and arms
    `freeweights_suffix_start_pos=3200`. Stock base alias untouched."""
    mod = _serving_mod()
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "mistral-5-nano")
    monkeypatch.setenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", "1")
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", raising=False)

    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, FW_UNCENS_SALT)
    assert sp.extra_args["freeweights_suffix_start_pos"] == SPLIT_POS
    assert "engram_suffix_start_pos" not in (sp.extra_args or {})

    # Base alias request: strength 0.0 (dormant), NO suffix anything.
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert "suffix_cache_salt" not in engine_input
    assert "freeweights_suffix_start_pos" not in (sp.extra_args or {})


def test_w9_serving_suffix_only_composed(monkeypatch) -> None:
    """Both suffix flags active: ONE split point, combined suffix tag
    `__fw_uncens__|__engram_l1_v3__`, both start-pos extras armed."""
    mod = _serving_mod()
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-engram",
    )
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "1")
    monkeypatch.setenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", "1")

    # Uncensored + explicit engram alpha => both interventions suffix-active.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 1.0})
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert engine_input["suffix_cache_salt"] == (
        SPLIT_POS,
        f"{FW_UNCENS_SALT}|{ENGRAM_SALT}",
    )
    assert sp.extra_args["freeweights_suffix_start_pos"] == SPLIT_POS
    assert sp.extra_args["engram_suffix_start_pos"] == SPLIT_POS

    # A base-alias ENGRAM request: freeweights stay dormant (strength 0.0),
    # the engram suffix composes onto the already-seeded base salt.
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, ENGRAM_SALT)


def test_w9_serving_suffix_short_prompt_falls_back(monkeypatch) -> None:
    """L=500 (P == 0): identical to today's legacy full-salt behavior."""
    mod = _serving_mod()
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-engram",
    )
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "1")
    monkeypatch.setenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", "1")

    # Engram: falls back to the full-salt isolation path.
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(500)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == f"{FW_BASE_SALT}|{ENGRAM_SALT}"
    assert "suffix_cache_salt" not in engine_input
    assert "engram_suffix_start_pos" not in (sp.extra_args or {})

    # Uncensored: no salt, no arming (identical to today).
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(500)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert "cache_salt" not in engine_input
    assert "suffix_cache_salt" not in engine_input
    assert "freeweights_suffix_start_pos" not in (sp.extra_args or {})

    # L exactly == block_size: P == 0 -> fallback as well.
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(1600)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == f"{FW_BASE_SALT}|{ENGRAM_SALT}"


def test_w9_serving_suffix_alpha_tag(monkeypatch) -> None:
    """Alpha != 1.0 keeps its per-alpha suffix tag in `suffix_cache_salt`."""
    mod = _serving_mod()
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-engram",
    )
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "1")

    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 0.5})
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, f"{ENGRAM_SALT}|a=0.5")
    assert sp.extra_args["engram_suffix_start_pos"] == SPLIT_POS


def test_w9_serving_suffix_per_request_override(monkeypatch) -> None:
    """Per-request `extra_args["*_suffix_only"]` overrides the env flag."""
    mod = _serving_mod()
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-engram",
    )
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", raising=False)
    monkeypatch.delenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", raising=False)

    # Opt-IN via extra_args with env OFF.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_suffix_only": True})
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, ENGRAM_SALT)
    assert engine_input["cache_salt"] == FW_BASE_SALT

    sp = SamplingParams(max_tokens=4, extra_args={"freeweights_suffix_only": True})
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, FW_UNCENS_SALT)

    # Opt-OUT via extra_args with env ON.
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "1")
    monkeypatch.setenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", "1")
    sp = SamplingParams(
        max_tokens=4,
        extra_args={"engram_suffix_only": False, "freeweights_suffix_only": False},
    )
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == f"{FW_BASE_SALT}|{ENGRAM_SALT}"
    assert "suffix_cache_salt" not in engine_input
    sp = SamplingParams(
        max_tokens=4,
        extra_args={"engram_suffix_only": False, "freeweights_suffix_only": False},
    )
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert "cache_salt" not in engine_input
    assert "suffix_cache_salt" not in engine_input


def test_w9_serving_split_salt_block_size(monkeypatch) -> None:
    """`VLLM_SPLIT_SALT_BLOCK_SIZE` override + >= 16 clamp."""
    mod = _serving_mod()
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "mistral-5-nano")
    monkeypatch.setenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", "1")

    monkeypatch.setenv("VLLM_SPLIT_SALT_BLOCK_SIZE", "100")
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["suffix_cache_salt"][0] == 3900  # 3999 // 100 * 100
    assert sp.extra_args["freeweights_suffix_start_pos"] == 3900

    # Invalid values fall back to 1600.
    monkeypatch.setenv("VLLM_SPLIT_SALT_BLOCK_SIZE", "bogus")
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["suffix_cache_salt"][0] == SPLIT_POS

    # Clamp >= 16.
    monkeypatch.setenv("VLLM_SPLIT_SALT_BLOCK_SIZE", "1")
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(400)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["suffix_cache_salt"][0] == 384  # 399 // 16 * 16


def test_w9_serving_parse_suffix_only_opt_safety() -> None:
    """String / junk `*_suffix_only` values parse like the env flags."""
    mod = _serving_mod()
    parse = mod._parse_suffix_only_opt
    assert parse(None) is None
    assert parse(True) is True
    assert parse(False) is False
    assert parse("1") is True
    assert parse("yes") is True
    assert parse("0") is False
    assert parse("false") is False
    assert parse("junk") is False
    assert parse(5) is True
    assert parse(0) is False

    assert mod._split_salt_block_size.__name__ == "_split_salt_block_size"


def test_w9_serving_uncensored_engram_suffix_none_base_salt(monkeypatch) -> None:
    """P0-1/P0-2 partition matrix: `FREEWEIGHTS_SUFFIX_ONLY=0` +
    `ENGRAM_SUFFIX_ONLY=1` on `mistral-5-nano-uncensored-engram` keeps
    `cache_salt=None` (100% isolated from Stock's `__fw_base__`), and with
    an EMPTY `VLLM_FREEWEIGHTS_BASE_MODEL_NAME` Stock and Suffix-Engram
    share the un-salted `cache_salt=None` partition."""
    mod = _serving_mod()
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "mistral-5-nano")
    monkeypatch.setenv(
        "VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-uncensored-engram"
    )
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "1")
    monkeypatch.delenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", raising=False)

    # Stock keeps the `__fw_base__` partition (seeded by FW routing).
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert "suffix_cache_salt" not in engine_input

    # Uncensored-Engram with FW suffix-only OFF: the FW hook returns
    # without seeding (no manual suffix pos), and the Engram suffix path
    # (P0-1) no longer seeds `__fw_base__` either -> cache_salt stays None.
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored-engram", engine_input, sp)
    assert engine_input.get("cache_salt") is None
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, ENGRAM_SALT)
    assert sp.extra_args["engram_suffix_start_pos"] == SPLIT_POS
    assert "freeweights_suffix_start_pos" not in (sp.extra_args or {})
    assert "freeweights_strength" not in (sp.extra_args or {})

    # Empty base alias list (P0-2): FW routing is a full no-op, so Stock
    # requests keep cache_salt=None AND the Suffix-Engram request shares
    # that exact None partition (zero re-partitioning of the pool).
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "")
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano", engine_input, sp)
    assert engine_input.get("cache_salt") is None
    assert "suffix_cache_salt" not in engine_input
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored-engram", engine_input, sp)
    assert engine_input.get("cache_salt") is None
    assert engine_input["suffix_cache_salt"] == (SPLIT_POS, ENGRAM_SALT)

    # Short prompt (P=0): Engram falls back to the full-salt path, now on
    # top of whatever FW routing left in place (None here) - no seeding.
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "mistral-5-nano")
    sp = SamplingParams(max_tokens=4)
    engine_input = _engine_input(500)
    _run_routing(mod, "mistral-5-nano-uncensored-engram", engine_input, sp)
    assert engine_input["cache_salt"] == ENGRAM_SALT
    assert "suffix_cache_salt" not in engine_input


def test_w9_serving_empty_base_aliases_suffix_env_full_noop(monkeypatch) -> None:
    """P0-2: empty `VLLM_FREEWEIGHTS_BASE_MODEL_NAME` +
    `VLLM_FREEWEIGHTS_SUFFIX_ONLY=1` leaves Stock completely untouched:
    `cache_salt=None`, `suffix_cache_salt=None`, no start-pos arming - for
    base AND uncensored aliases alike."""
    mod = _serving_mod()
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "")
    monkeypatch.setenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", "1")
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_GRAFT", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", raising=False)

    for alias in ("mistral-5-nano", "mistral-5-nano-uncensored"):
        sp = SamplingParams(max_tokens=4)
        engine_input = _engine_input(4000)
        _run_routing(mod, alias, engine_input, sp)
        assert engine_input.get("cache_salt") is None
        assert "suffix_cache_salt" not in engine_input
        assert "freeweights_suffix_start_pos" not in (sp.extra_args or {})
        assert "engram_suffix_start_pos" not in (sp.extra_args or {})
        assert "freeweights_strength" not in (sp.extra_args or {})


def test_w9_serving_manual_suffix_start_salt_isolation(monkeypatch) -> None:
    """P1-2: a manual `freeweights_suffix_start_pos=1000` on a non-base
    request with `FREEWEIGHTS_SUFFIX_ONLY=0` isolates the masked prefix via
    the full `__fw_uncens__|s=1000` cache salt (no suffix_cache_salt is
    attached; Engram's `|s=<pos>` guard, mirrored)."""
    mod = _serving_mod()
    monkeypatch.setenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "mistral-5-nano")
    monkeypatch.delenv("VLLM_FREEWEIGHTS_SUFFIX_ONLY", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_GRAFT", raising=False)
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", raising=False)

    # Bare salt: uncensored full-graft request with a manual suffix window.
    sp = SamplingParams(max_tokens=4, extra_args={"freeweights_suffix_start_pos": 1000})
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["cache_salt"] == f"{FW_UNCENS_SALT}|s=1000"
    assert "suffix_cache_salt" not in engine_input
    # The caller-armed manual position is preserved for the worker.
    assert sp.extra_args["freeweights_suffix_start_pos"] == 1000

    # A pre-existing user salt composes.
    sp = SamplingParams(max_tokens=4, extra_args={"freeweights_suffix_start_pos": 1000})
    engine_input = {"prompt_token_ids": list(range(4000)), "cache_salt": "user-salt"}
    _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
    assert engine_input["cache_salt"] == f"user-salt|{FW_UNCENS_SALT}|s=1000"

    # pos == 0 and bool values are no-ops (parse-safety fallback).
    for junk in (0, True, "bogus"):
        sp = SamplingParams(
            max_tokens=4, extra_args={"freeweights_suffix_start_pos": junk}
        )
        engine_input = _engine_input(4000)
        _run_routing(mod, "mistral-5-nano-uncensored", engine_input, sp)
        assert "cache_salt" not in engine_input

    # Stock alias: the base branch returns BEFORE the P1-2 guard, so the
    # manual extra never leaks a salt onto the `__fw_base__` partition.
    sp = SamplingParams(max_tokens=4, extra_args={"freeweights_suffix_start_pos": 1000})
    engine_input = _engine_input(4000)
    _run_routing(mod, "mistral-5-nano", engine_input, sp)
    assert engine_input["cache_salt"] == FW_BASE_SALT
    assert "suffix_cache_salt" not in engine_input


# ---------------------------------------------------------------------------
# 3. Plumbing: EngineCoreRequest msgpack + Request forwarding
# ---------------------------------------------------------------------------


def test_w9_engine_core_request_msgpack_roundtrip() -> None:
    msgspec = pytest.importorskip("msgspec")
    engine_mod = pytest.importorskip("vllm.v1.engine")
    EngineCoreRequest = engine_mod.EngineCoreRequest

    def _make(suffix: tuple[int, str] | None) -> Any:
        req = EngineCoreRequest(
            request_id="r1",
            prompt_token_ids=None,
            mm_features=None,
            sampling_params=None,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=FW_BASE_SALT,
            data_parallel_rank=None,
        )
        if suffix is not None:
            req.suffix_cache_salt = suffix
        return req

    # Field present: tuple round-trips exactly.
    req = _make((SPLIT_POS, ENGRAM_SALT))
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(req), type=EngineCoreRequest
    )
    assert decoded.suffix_cache_salt == (SPLIT_POS, ENGRAM_SALT)
    assert isinstance(decoded.suffix_cache_salt, tuple)

    # Field absent: default None (old encoders stay compatible).
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(_make(None)), type=EngineCoreRequest
    )
    assert decoded.suffix_cache_salt is None


def test_w9_request_from_engine_core_request_forwards_suffix() -> None:
    engine_mod = pytest.importorskip("vllm.v1.engine")
    EngineCoreRequest = engine_mod.EngineCoreRequest
    ecr = EngineCoreRequest(
        request_id="r1",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=FW_BASE_SALT,
        data_parallel_rank=None,
        suffix_cache_salt=(SPLIT_POS, FW_UNCENS_SALT),
    )
    request = Request.from_engine_core_request(ecr, block_hasher=None)
    assert request.cache_salt == FW_BASE_SALT
    assert request.suffix_cache_salt == (SPLIT_POS, FW_UNCENS_SALT)


# ---------------------------------------------------------------------------
# 4. freeweights.py worker-side per-token position masking
# ---------------------------------------------------------------------------

fw_mod = pytest.importorskip("vllm.models.mistral.mistral5.nvidia.freeweights")
MistralLarge5FreeweightsModelState = fw_mod.MistralLarge5FreeweightsModelState
MambaHybridModelState = pytest.importorskip(
    "vllm.v1.worker.gpu.model_states.mamba_hybrid"
).MambaHybridModelState

FW_BUF = 4096  # real vLLM sizes the strength buffer to max_num_tokens


@pytest.fixture(autouse=True)
def _fw_noop_parent_prepare(monkeypatch: pytest.MonkeyPatch):
    """No-op the parent-state `prepare_inputs` (rope/mm wiring the `__new__`
    harness does not build) so tests exercise ONLY the freeweights strength
    staging logic."""
    monkeypatch.setattr(
        MambaHybridModelState,
        "prepare_inputs",
        lambda self, ib, rs: {},
        raising=True,
    )


def _make_fw_state(default_strength: float = 1.0) -> Any:
    state = MistralLarge5FreeweightsModelState.__new__(
        MistralLarge5FreeweightsModelState
    )
    state.max_num_reqs = 4
    state._fw_default_strength = default_strength
    state._req_fw_strength = np.full(4, default_strength, dtype=np.float32)
    state._req_fw_suffix_start = np.zeros(4, dtype=np.int64)
    state._fw_strength_buf = torch.full(
        (FW_BUF,), default_strength, dtype=torch.float32
    )
    state._fw_strength_cpu = torch.full(
        (FW_BUF,), default_strength, dtype=torch.float32
    )
    state._fw_strength_cpu_np = state._fw_strength_cpu.numpy()
    state._fw_all_zero = [False]
    state._fw_last_state = None
    return state


def _fw_batch(
    q_lens: list[int],
    idx: list[int],
    num_computed: list[int],
    n_pad: int | None = None,
) -> SimpleNamespace:
    qsl = np.zeros(len(q_lens) + 1, dtype=np.int32)
    np.cumsum(np.asarray(q_lens, dtype=np.int32), out=qsl[1:])
    total = int(sum(q_lens))
    return SimpleNamespace(
        num_reqs=len(idx),
        num_tokens=total,
        num_tokens_after_padding=total if n_pad is None else n_pad,
        query_start_loc_np=qsl,
        idx_mapping_np=np.asarray(idx, dtype=np.intp),
        num_computed_tokens_np=np.asarray(num_computed, dtype=np.int32),
    )


def _prompt_len_req_states(prompt_lens: list[int]) -> SimpleNamespace:
    """Real-vLLM-shaped req_states with a `.np` view for prompt_len."""
    return SimpleNamespace(
        prompt_len=SimpleNamespace(np=np.asarray(prompt_lens, dtype=np.int32))
    )


def _buf(state: Any, n: int) -> list[float]:
    return state._fw_strength_buf[:n].tolist()


def test_w9_fw_suffix_mask_cold_prefill(monkeypatch) -> None:
    """Cold chunked prefill below the split point: every row DORMANT (0.0),
    `_fw_all_zero` True (eager kernels skipped). At/after the split: s."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state = _make_fw_state()
    state._req_fw_strength[0] = 1.0
    state._req_fw_suffix_start[0] = SPLIT_POS

    # Chunk 1: tokens 0..1600 of a 4000-token prompt (suffix at 3200).
    state.prepare_inputs(_fw_batch([1600], [0], [0]), None)
    assert _buf(state, 1600) == [0.0] * 1600
    assert state._fw_all_zero == [True]

    # Chunk 2: tokens 1600..3200 -> still fully dormant.
    state.prepare_inputs(_fw_batch([1600], [0], [1600]), None)
    assert _buf(state, 1600) == [0.0] * 1600
    assert state._fw_all_zero == [True]

    # Chunk 3: tokens 3200..4000 -> fully ACTIVE.
    state.prepare_inputs(_fw_batch([800], [0], [3200]), None)
    assert _buf(state, 800) == [1.0] * 800
    assert state._fw_all_zero == [False]

    # Decode rounds: all ACTIVE.
    state.prepare_inputs(_fw_batch([1], [0], [4000]), None)
    assert _buf(state, 1) == [1.0]


def test_w9_fw_suffix_mask_straddling_chunk(monkeypatch) -> None:
    """A prefill chunk spanning the split point is split into a dormant
    head and an active tail at the exact absolute position."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state = _make_fw_state()
    state._req_fw_strength[0] = 1.0
    state._req_fw_suffix_start[0] = 2000  # unaligned split

    # Chunk 3 of a 3200-token prompt: tokens 1600..3200; split at 2000.
    state.prepare_inputs(_fw_batch([1600], [0], [1600]), None)
    assert _buf(state, 1600) == [0.0] * 400 + [1.0] * 1200
    assert state._fw_all_zero == [False]


def test_w9_fw_suffix_mask_mixed_batch(monkeypatch) -> None:
    """A batch mixing a lossless request and a suffix-armed request."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state = _make_fw_state()
    state._req_fw_strength[0] = 1.0
    state._req_fw_strength[1] = 1.0
    state._req_fw_suffix_start[1] = 1600

    # req0: tokens 0..100 (lossless, active); req1: tokens 0..1600 (dormant).
    state.prepare_inputs(_fw_batch([100, 1600], [0, 1], [0, 0]), None)
    assert _buf(state, 1700) == [1.0] * 100 + [0.0] * 1600
    assert state._fw_all_zero == [False]

    # Same batch again (identical layout): cached, but content unchanged.
    state.prepare_inputs(_fw_batch([100, 1600], [0, 1], [0, 0]), None)
    assert _buf(state, 1700) == [1.0] * 100 + [0.0] * 1600

    # req1 advances past its suffix: active tail appears.
    state.prepare_inputs(_fw_batch([100, 1600], [0, 1], [0, 800]), None)
    assert _buf(state, 1700) == [1.0] * 100 + [0.0] * 800 + [1.0] * 800


def test_w9_fw_suffix_mask_prefix_hit_resume(monkeypatch) -> None:
    """Warm prefix-cache hit / preemption resume: `num_computed` jumps to
    (or past) the split point -> rows stay ACTIVE with zero masking."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state = _make_fw_state()
    state._req_fw_strength[0] = 1.0
    state._req_fw_suffix_start[0] = SPLIT_POS

    # Prefix hit: 3200 tokens recomputed for free, chunk covers the suffix.
    state.prepare_inputs(_fw_batch([800], [0], [3200]), None)
    assert _buf(state, 800) == [1.0] * 800
    assert state._fw_all_zero == [False]


def test_w9_fw_suffix_clamped_to_prompt_len(monkeypatch) -> None:
    """Preemption resume with `prefill_len > prompt_len`: `suffix_start` is
    clamped to `prompt_len`, so replayed GENERATED tokens keep strength s."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state = _make_fw_state()
    state._req_fw_strength[0] = 1.0
    # A bogus oversized suffix position (e.g. caller error).
    state._req_fw_suffix_start[0] = 4800

    req_states = _prompt_len_req_states([4000])
    # Resume prefill: tokens 3200..4800 = 800 prompt + 800 generated.
    state.prepare_inputs(_fw_batch([1600], [0], [3200]), req_states)
    # Clamped to prompt_len=4000: prompt rows 3200..3999 stay suppressed,
    # replayed GENERATED rows 4000..4800 keep strength s.
    assert _buf(state, 1600) == [0.0] * 800 + [1.0] * 800
    assert state._fw_all_zero == [False]


def test_w9_fw_suffix_clamp_helper() -> None:
    """`_clamp_fw_suffix_start` mirrors `engram_graft._clamp_suffix_start`."""
    clamp = MistralLarge5FreeweightsModelState._clamp_fw_suffix_start
    req_states = _prompt_len_req_states([4000, 10])
    assert clamp(req_states, 0, 4800) == 4000
    assert clamp(req_states, 0, 4000) == 4000
    assert clamp(req_states, 0, 3200) == 3200
    assert clamp(req_states, 0, 0) == 0
    assert clamp(req_states, 1, 4800) == 10  # tiny prompt
    # No ground-truth prompt_len: returned unchanged.
    assert clamp(None, 0, 4800) == 4800


def test_w9_fw_suffix_slow_path_masking(monkeypatch) -> None:
    """`VLLM_FREEWEIGHTS_FAST=0` fallback applies the same per-token mask."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "0")
    state = _make_fw_state()
    state._req_fw_strength[0] = 1.0
    state._req_fw_suffix_start[0] = 2000

    state.prepare_inputs(_fw_batch([1600], [0], [1600]), None)
    assert _buf(state, 1600) == [0.0] * 400 + [1.0] * 1200
    assert state._fw_all_zero == [False]

    # No suffix armed -> legacy layout.
    state2 = _make_fw_state()
    state2._req_fw_strength[0] = 1.0
    state2.prepare_inputs(_fw_batch([1600], [0], [1600]), None)
    assert _buf(state2, 1600) == [1.0] * 1600


def test_w9_fw_suffix_no_suffix_bit_identical_layout(monkeypatch) -> None:
    """Strict default (no suffix armed): byte-identical legacy layout and
    `_fw_last_state` H2D caching behavior."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state = _make_fw_state()
    state._req_fw_strength[0] = 1.0

    state.prepare_inputs(_fw_batch([1600], [0], [0]), None)
    assert _buf(state, 1600) == [1.0] * 1600
    assert state._fw_all_zero == [False]
    # Identical replay: unchanged state (no re-upload; buffer untouched).
    buf_before = state._fw_strength_buf.clone()
    state.prepare_inputs(_fw_batch([1600], [0], [0]), None)
    assert torch.equal(state._fw_strength_buf, buf_before)
    assert state._fw_all_zero == [False]


def test_w9_fw_add_request_parses_suffix_pos(monkeypatch) -> None:
    """`add_request` parses `freeweights_suffix_start_pos` safely."""
    monkeypatch.setattr(MambaHybridModelState, "add_request", lambda self, i, d: None)
    state = _make_fw_state()

    def _req(extra: dict | None) -> Any:
        return SimpleNamespace(
            sampling_params=SimpleNamespace(extra_args=extra),
            num_computed_tokens=0,
        )

    state.add_request(0, _req({"freeweights_suffix_start_pos": 3200}))
    assert state._req_fw_suffix_start[0] == 3200

    # Default OFF: zero.
    state.add_request(1, _req(None))
    assert state._req_fw_suffix_start[1] == 0
    # No extra_args at all.
    state.add_request(2, _req({}))
    assert state._req_fw_suffix_start[2] == 0


def test_w9_fw_parse_suffix_start_safety() -> None:
    """`_parse_fw_suffix_start` rejects bools / junk / non-finite like the
    engraft parser."""
    parse = fw_mod._parse_fw_suffix_start
    assert parse(3200) == 3200
    assert parse("1600") == 1600
    assert parse(2.9) == 2  # int() truncation, mirroring engram_graft
    assert parse(0) == 0
    assert parse(-5) == 0
    assert parse(True) == 0  # bool rejected BEFORE int()
    assert parse(False) == 0
    assert parse(None) == 0
    assert parse("junk") == 0
    assert parse(float("inf")) == 0
    assert parse(float("nan")) == 0


def test_w9_fw_suffix_spans_unit() -> None:
    """`_fw_suffix_spans` span math across the aligned/unaligned/decode
    cases (local spans `[q0, q1)` with absolute positions
    `num_computed + j`)."""
    state = _make_fw_state()

    # No suffix armed: single active span (legacy-exact).
    state._req_fw_suffix_start[0] = 0
    batch = _fw_batch([1600], [0], [0])
    assert state._fw_suffix_spans(batch, None, 0, 0, 10, 20, 1.0) == ((10, 20, 1.0),)

    # Aligned suffix, cold chunk fully below it: fully dormant.
    state._req_fw_suffix_start[0] = SPLIT_POS
    assert state._fw_suffix_spans(batch, None, 0, 0, 0, 1600, 1.0) == ((0, 1600, 0.0),)

    # Unaligned suffix straddling the chunk: dormant head + active tail.
    state._req_fw_suffix_start[0] = 2000
    resume = _fw_batch([1600], [0], [1600])
    assert state._fw_suffix_spans(resume, None, 0, 0, 0, 1600, 1.0) == (
        (0, 400, 0.0),
        (400, 1600, 1.0),
    )

    # Chunk starting at/after the suffix: fully active (decode & warm hits).
    state._req_fw_suffix_start[0] = SPLIT_POS
    warm = _fw_batch([800], [0], [3200])
    assert state._fw_suffix_spans(warm, None, 0, 0, 0, 800, 1.0) == ((0, 800, 1.0),)
    decode = _fw_batch([1], [0], [4000])
    assert state._fw_suffix_spans(decode, None, 0, 0, 0, 1, 1.0) == ((0, 1, 1.0),)
