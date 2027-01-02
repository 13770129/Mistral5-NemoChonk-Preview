# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for W8-8: Native opt-in `Engram-L1-Graft-V3` for
`Mistral5` (`NemoChonk-Nano-95B-A7B`).

Covers:
1. Default-OFF (`VLLM_MISTRAL5_ENGRAM_GRAFT=0`): config disabled, model
   wiring leaves `layers[0].next_wide_reads` untouched, serving routing is
   a no-op with zero `cache_salt`.
2. Real adapter parity: `Mistral5EngramGraft.compute_delta` matches the
   clean-room reference `run_engram_pytorch.py` bit-for-bit (norm_cap=0),
   and `valid_alpha == 0.0` is a bit-exact out-of-place passthrough.
3. CornetMachine relative norm cap: a synthetic 344%-style residual spike
   is clamped to <= 0.4001 while a normal 15% injection is bit-untouched.
4. Mode 2B context-aware alphanumeric trigger-span gate.
5. Serving `cache_salt` isolation (`__engram_l1_v3__`, per-alpha suffix).
6. Exact MTP-7 bridge lifecycle: zero double-feed across prefill ->
   decode rounds with rejected drafts, prefix-cache-hit self-healing,
   Prefill-Only mode (zero `input_ids` access), and mixed lossless+engram
   batches (s0/s1 and lossless s2 bit-exact).
7. Real Layer-1 table lookup smoke vs the reference implementation
   (`first3_rids == (6684502, 24229916, 40372618)`).
8. W8-8.1 pre-commit review regressions: P0-1 (eager prefill zeroes the
   stale graph alpha mask), P0-2 (ground-truth async decode bridge parity
   across MTP-7 k=3/k=1/k=0 + 3-slot pinned H2D ring rotation), P0-3
   (preemption-resume `prefill_len > prompt_len` + resolution priority),
   P0-4 (`ensure_graph_capacity` + capture fail-loud), P1-1 (thread-safe
   LRU / no 2x `os.pread`), P1-2 (mixed prefill+draft step exactness),
   P1-3 + P2s (invalid `engram_alpha` rejection, graft-flag explicit-alpha
   salt, tekken fail-loud, serving top-level import, store fd-leak /
   close cleanup).
9. Track-2 Tier-1: `pin_scales` host-RAM scale pinning (bit-exact
   dequant + exactly ONE `os.pread` per row), Mode 2B+ alphanumeric gate
   (`alnum_gate=2`), and suffix-only start-position groundwork
   (`engram_suffix_start_pos`).
10. AGY Wave-1 pre-commit review regressions: P1-1 (per-position `|s=`
   suffix-only cache-salt isolation in serving routing), P1-2
   (whitespace-prefixed digit triggers blocked in Mode 2B+), P1-3
   (DeepSeek ByteLevel whitespace markers are NOT alphanumeric), P1-4
   (`_parse_suffix_start` bool / non-finite safety), P1-5
   (100%-suppressed eager prefill = `_prefill_active == False` + zero
   store gathers), P2-2 (scale header geometry asserts + short-read /
   EOF cleanup), P2-3 (tekken.json validated BEFORE the store pins
   2.86 GiB; post-store init failures release it), P2-5 (`suffix_start`
   clamped to `prompt_len` so preemption-resume never suppresses
   generated output) + chunked-prefill / prefix-cache-hit suffix
   coverage, and `pin_scales=True` with `io_threads=4`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm.models.mistral.mistral5.nvidia.engram_graft import (
    _ROW_BYTES,
    _SCALE_BYTES,
    ENGRAM_SALT,
    CausalUtf8Bridge,
    EngramGraftConfig,
    Layer1EngramStore,
    Mistral5EngramGraft,
    _make_fp8_e4m3fn_lut,
    _parse_suffix_start,
    load_tekken_id_to_bytes,
    passes_alnum_gate,
)

_ENGRAM_ENV_VARS = [
    name for name in os.environ if name.startswith("VLLM_MISTRAL5_ENGRAM")
]

_PROMPT = "Question: What is the capital city of Kazakhstan?\nAnswer:"


def _find_existing(*candidates: str) -> str | None:
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None


_ADAPTER = _find_existing(
    os.getenv("VLLM_MISTRAL5_ENGRAM_ADAPTER_PATH", ""),
    "/opt/engram/graft_v3/nemochonk95b_engram_l1_graft_v3.safetensors",
    "/fast/engram-4k/graft_v3/nemochonk95b_engram_l1_graft_v3.safetensors",
)
_TABLES = _find_existing(
    os.getenv("VLLM_MISTRAL5_ENGRAM_TABLES_DIR", "") + "/engram-L1.json",
    "/opt/engram/deepseek_l1/engram-L1.json",
    "/fast/engram-4k/deepseek_l1/engram-L1.json",
)
_REFERENCE = _find_existing(
    "/opt/engram/graft_v3/run_engram_pytorch.py",
    "/fast/engram-4k/graft_v3/run_engram_pytorch.py",
)

requires_adapter = pytest.mark.skipif(
    _ADAPTER is None or _REFERENCE is None,
    reason="real graft_v3 adapter / reference implementation not available",
)
requires_tables = pytest.mark.skipif(
    _TABLES is None, reason="real DeepSeek Layer-1 engram tables not available"
)


def _load_reference():
    spec = importlib.util.spec_from_file_location(
        "run_engram_pytorch_ref", _REFERENCE
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg(**overrides: Any) -> EngramGraftConfig:
    defaults: dict[str, Any] = {
        "enabled": True,
        "adapter_path": _ADAPTER,
        "tables_dir": (
            str(Path(_TABLES).parent) if _TABLES else "/opt/engram/deepseek_l1"
        ),
        "tekken_path": "",
        "alpha": 1.0,
        "norm_cap": 0.0,
        "tau_override": None,
        "decode_max_pos": 8,
        "cache_rows": 1024,
        "io_threads": 4,
        "prefill_chunk_tokens": 64,
        "max_graph_tokens": 64,
    }
    defaults.update(overrides)
    return EngramGraftConfig(**defaults)


class _FakeStore:
    """Lightweight `Layer1EngramStore` stand-in (no table / tokenizer I/O)."""

    def __init__(self) -> None:
        self.hash_calls: list[str] = []
        self.gather_calls: list[list[tuple[int, ...] | None]] = []

    def hash_window_with_tail4(self, text: str):
        self.hash_calls.append(text)
        base = abs(hash(text)) % 100000
        hids = tuple(base * 24 + i for i in range(24))
        return hids, ["astana"]

    def gather_batch_fp32(self, hids_list, out_np) -> None:
        self.gather_calls.append(list(hids_list))
        for i, hids in enumerate(hids_list):
            if hids is not None:
                out_np[i] = float(hids[0] % 97) * 0.001

    def close(self) -> None:
        pass


def _make_graft(**cfg_overrides: Any) -> Mistral5EngramGraft:
    return Mistral5EngramGraft(
        _cfg(**cfg_overrides),
        device="cpu",
        store=_FakeStore(),
        id2b=_synthetic_id2b(),
    )


def _sp(alpha: float | None = 1.0) -> SimpleNamespace:
    extra = {} if alpha is None else {"engram_alpha": alpha}
    return SimpleNamespace(extra_args=extra)


# ---------------------------------------------------------------------------
# 1. Default-OFF invariant
# ---------------------------------------------------------------------------
def test_w8_8_config_default_off(monkeypatch) -> None:
    for var in _ENGRAM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    cfg = EngramGraftConfig.from_env(model_path=None)
    assert cfg.enabled is False
    assert cfg.alpha == 1.0
    assert cfg.norm_cap == 0.40
    assert cfg.alnum_gate == 1
    assert cfg.pin_scales is True
    assert cfg.suffix_only is False
    assert cfg.decode_enabled is True
    assert cfg.decode_max_pos == 8
    assert cfg.cache_rows == 524288
    assert cfg.io_threads == 8
    assert cfg.prefill_chunk_tokens == 512
    assert cfg.max_graph_tokens == 64
    assert cfg.tekken_path == ""
    assert cfg.adapter_path.endswith("nemochonk95b_engram_l1_graft_v3.safetensors")
    assert cfg.tables_dir.endswith("deepseek_l1")


def test_w8_8_config_env_parse_and_clamps(monkeypatch) -> None:
    for var in _ENGRAM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_GRAFT", "1")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_ALPHA", "-3.0")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_DECODE_MAX_POS", "0")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_CACHE_ROWS", "-5")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_IO_THREADS", "99")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_PREFILL_CHUNK", "1")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MAX_GRAPH_TOKENS", "2")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_NORM_CAP", "0")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_ALNUM_GATE", "0")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_DECODE", "0")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_TEKKEN_PATH", "/tmp/tekken.json")
    cfg = EngramGraftConfig.from_env(model_path="/fake/model/dir")
    assert cfg.enabled is True
    assert cfg.alpha == 0.0  # clamped >= 0.0 (master kill switch)
    assert cfg.decode_max_pos == 1  # clamped >= 1
    assert cfg.cache_rows == 0  # clamped >= 0
    assert cfg.io_threads == 32  # clamped 1..32
    assert cfg.prefill_chunk_tokens == 64  # clamped >= 64
    assert cfg.max_graph_tokens == 8  # clamped >= 8
    assert cfg.norm_cap == 0.0  # <= 0.0 disables the cap
    assert cfg.alnum_gate == 0
    assert cfg.decode_enabled is False
    # tekken_path env var wins over the model-dir auto-discovery.
    assert cfg.tekken_path == "/tmp/tekken.json"

    # Auto-discovery only fires when the file actually exists.
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_TEKKEN_PATH", raising=False)
    cfg2 = EngramGraftConfig.from_env(model_path="/fake/model/dir")
    assert cfg2.tekken_path == ""


def test_w8_8_model_wiring_default_off_source_check() -> None:
    """`VLLM_MISTRAL5_ENGRAM_GRAFT=0` must leave the lossless model wiring
    100% untouched: `layers[0].next_wide_reads` is only ever cleared inside
    the engram-gated branch, and the forward injection is guarded by
    `_engram_graft is not None and idx == 0`."""
    import inspect

    from vllm.models.mistral.mistral5.nvidia.model import Mistral5Model

    src = Path(inspect.getsourcefile(Mistral5Model)).read_text(encoding="utf-8")
    assert "self._engram_graft = None" in src
    assert "cast(Mistral5DecoderLayer, self.layers[0]).next_wide_reads = None" in src
    # The `next_wide_reads = None` kill must sit strictly after the enabled
    # check inside the engram branch.
    kill_pos = src.index(
        "cast(Mistral5DecoderLayer, self.layers[0]).next_wide_reads = None"
    )
    enabled_pos = src.rindex("engram_cfg.enabled", 0, kill_pos)
    assert enabled_pos < kill_pos
    assert "engram_graft is not None and idx == 0" in src
    assert "apply_after_layer0" in src
    assert "sequence-parallel residual path" in src


def test_w8_8_serving_routing_default_off_noop(monkeypatch) -> None:
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    from vllm import SamplingParams

    for var in _ENGRAM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    routing = serving_mod.BaseServing._apply_engram_model_routing
    sp = SamplingParams(max_tokens=4)
    engine_input: dict = {"cache_salt": "__fw_base__"}
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == "__fw_base__"
    assert sp.extra_args is None
    engine_input = {}
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert "cache_salt" not in engine_input


# ---------------------------------------------------------------------------
# B. CausalUtf8Bridge extras + tekken loader
# ---------------------------------------------------------------------------
def test_w8_8_bridge_clone_isolation() -> None:
    br = CausalUtf8Bridge()
    win1 = br.feed(b"h\xc3\xa9llo")  # complete multi-byte sequence
    fork = br.clone()
    win2 = fork.feed(b" wor")  # only mutates the fork
    assert fork.win != br.win
    assert bytes(br.win) == win1.encode("utf-8")
    assert win2.startswith(win1)
    # pend holdback: an incomplete code point is not emitted.
    br2 = CausalUtf8Bridge()
    assert br2.feed(b"ab\xc3") == "ab"
    assert br2.feed(b"\xa9x") == "ab\u00e9x"
    assert bytes(br2.win) == b"ab\xc3\xa9x"


def test_w8_8_bridge_feed_token_id_special_reset() -> None:
    id2b = {1000: b"hello", 1001: b" world"}
    br = CausalUtf8Bridge()
    br.feed_token_id(1000, id2b)
    win, raw = br.feed_token_id(1001, id2b)
    assert raw == b" world"
    assert win == "hello world"
    # Special / unknown ids reset the bridge and return (None, b"").
    win, raw = br.feed_token_id(42, id2b)  # < n_special -> special
    assert win is None and raw == b""
    assert bytes(br.win) == b"" and bytes(br.pend) == b""


def test_w8_8_load_tekken_id_to_bytes(tmp_path) -> None:
    import base64
    import json

    payload = {
        "config": {"default_num_special_tokens": 1000},
        "vocab": [
            {"rank": 0, "token_bytes": base64.b64encode(b"abc").decode()},
            {"rank": 5, "token_bytes": None},  # specials carry no bytes
            {"rank": 7, "token_bytes": base64.b64encode(b"\xc3\xa9").decode()},
        ],
    }
    p = tmp_path / "tekken.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    id2b = load_tekken_id_to_bytes(p)
    assert id2b == {1000: b"abc", 1007: b"\xc3\xa9"}


# ---------------------------------------------------------------------------
# 4. Mode 2B alphanumeric gate
# ---------------------------------------------------------------------------
def test_w8_8_alnum_gate_allows() -> None:
    assert passes_alnum_gate(
        b":", "Question: ...?\nAnswer:", ["?", "\n", "Answer", ":"]
    )
    assert passes_alnum_gate(
        b".",
        "bpy.context.collection.objects.",
        ["coll", ".", "objects", "."],
    )
    assert passes_alnum_gate(b"::", "std::", ["std", "::"])
    assert passes_alnum_gate(b"->", "ptr->", ["ptr", "->"])
    assert passes_alnum_gate(b"/", "a/", ["a", "/"])
    assert passes_alnum_gate(b"Astana", "Astana", ["is", " Astana"])
    # Alphanumeric token passes even when the donor window check would
    # matter - and the donor-tail4 requirement is enforced separately.
    assert passes_alnum_gate(b"Astana", "...Astana", [".", ".", ".", " Astana"])


def test_w8_8_alnum_gate_blocks() -> None:
    # Pure whitespace / newline triggers never fire.
    assert not passes_alnum_gate(b"\n\n", "x\n\n", ["x", "\n", "\n"])
    assert not passes_alnum_gate(b"   ", "x   ", ["x", " ", " "])
    # Prose sentence-final punctuation (trailing whitespace in the token).
    assert not passes_alnum_gate(b". ", "Hello world. ", ["world", ". "])
    assert not passes_alnum_gate(b", ", "Hello world, ", ["world", ", "])
    # Ellipsis / brackets / quotes: not attachment points.
    assert not passes_alnum_gate(b"...", "end...", ["end", "..."])
    assert not passes_alnum_gate(b")", "f(x)", ["f", "(", "x", ")"])
    assert not passes_alnum_gate(b",", "a,b", ["a", ","])
    # Non-alnum donor 4-grams never fire.
    assert not passes_alnum_gate(b".", ". . . .", [". ", ". ", ". ", " ."])
    # Attachment punctuation with NO preceding identifier is blocked.
    assert not passes_alnum_gate(b".", "x . ", [" ", ". ", " ."])
    assert not passes_alnum_gate(b"->", "(->", ["(", "->"])


# ---------------------------------------------------------------------------
# 2. Real adapter parity (norm_cap=0) + bit-exact alpha=0 passthrough
# ---------------------------------------------------------------------------
@requires_adapter
def test_w8_8_real_adapter_compute_delta_parity() -> None:
    ref = _load_reference()
    ref_mod = ref.EngramGraftLayer1Nemo(Path(_ADAPTER), alpha=1.0, device="cpu")
    graft = _make_graft(norm_cap=0.0)
    assert graft.tau == pytest.approx(0.705)
    assert float(graft.gamma.item()) == pytest.approx(0.725565, abs=1e-5)
    assert float(graft.gate_bias.item()) == pytest.approx(-0.010734, abs=1e-4)
    assert graft.target_stream == 2

    torch.manual_seed(0)
    h32 = torch.randn(4, 3072, dtype=torch.float32)
    e = torch.randn(4, 6144, dtype=torch.float32)
    valid = torch.tensor([1.0, 1.0, 0.0, 1.0])
    d_ref, g_ref = ref_mod.compute_delta(h32.clone(), e.clone(), valid.clone())
    d_my, g_my = graft.compute_delta(h32.clone(), e.clone(), valid.clone())
    max_diff = float((d_ref - d_my).abs().max())
    assert torch.equal(d_ref, d_my) or max_diff < 1e-6, max_diff
    assert torch.equal(g_ref, g_my) or float((g_ref - g_my).abs().max()) < 1e-6

    # bf16 hidden states (non-fp32 residual configs) too.
    h16 = torch.randn(4, 3072, dtype=torch.bfloat16)
    d_ref, _ = ref_mod.compute_delta(h16.clone(), e.clone(), valid.clone())
    d_my, _ = graft.compute_delta(h16.clone(), e.clone(), valid.clone())
    assert torch.equal(d_ref, d_my) or float((d_ref - d_my).abs().max()) < 1e-6


@requires_adapter
def test_w8_8_valid_alpha_zero_bit_exact_passthrough() -> None:
    graft = _make_graft(norm_cap=0.40, max_graph_tokens=64)
    torch.manual_seed(1)
    residual = torch.randn(8, 9216, dtype=torch.float32)
    assert not graft._last_graph_had_engram
    out = graft.apply_after_layer0(residual)
    # Fresh (out-of-place) tensor, bit-identical values.
    assert out.data_ptr() != residual.data_ptr()
    assert torch.equal(out, residual)


# ---------------------------------------------------------------------------
# 3. CornetMachine relative norm cap
# ---------------------------------------------------------------------------
@requires_adapter
def test_w8_8_relative_norm_cap_clamps_spikes() -> None:
    graft = _make_graft(norm_cap=0.40)
    torch.manual_seed(2)
    e = torch.randn(1, 6144, dtype=torch.float32)
    va = torch.ones(1, dtype=torch.float32)

    # Craft a FIRING direction: the gate is scale-invariant (angular), so
    # aligning h with k_n drives z to ~sqrt(d) + bias (g ~= 1) - exactly
    # like a real high-confidence engram hit.
    with torch.no_grad():
        e_norm = graft._rms_norm(e, graft.norm_e, graft.eps).to(torch.bfloat16)
        k = F.linear(e_norm, graft.w_key).float()
        h_dir = graft._rms_norm(k, graft.norm_k, graft.eps)

    # Pathological spike: tiny residual -> uncapped ratio >> 100%.
    h_spike = h_dir * 1e-3
    graft.norm_cap = 0.0
    d_uncapped = graft.compute_delta(h_spike, e, va)[0]
    graft.norm_cap = 0.40
    d_capped = graft.compute_delta(h_spike, e, va)[0]
    assert float(d_uncapped.float().norm()) > 0.0
    ratio_uncapped = float(
        d_uncapped.float().norm() / h_spike.float().norm().clamp_min(1e-6)
    )
    ratio_capped = float(
        d_capped.float().norm() / h_spike.float().norm().clamp_min(1e-6)
    )
    assert ratio_uncapped > 1.0  # 344%-style residual spike
    assert ratio_capped <= 0.4001

    # Normal ~15% injection must be COMPLETELY untouched (scale==1.0).
    # The uncapped delta magnitude is h-scale-invariant (angular gate), so
    # pick ||h|| = ||delta|| / 0.15 for an exactly-15% injection.
    target = float(d_uncapped.float().norm()) / 0.15 / float(h_dir.norm())
    h_normal = h_dir * target
    graft.norm_cap = 0.0
    d_normal_uncapped = graft.compute_delta(h_normal, e, va)[0]
    graft.norm_cap = 0.40
    d_normal_capped = graft.compute_delta(h_normal, e, va)[0]
    ratio = float(d_normal_uncapped.float().norm() / h_normal.float().norm())
    assert 0.10 < ratio < 0.20
    assert torch.equal(d_normal_uncapped, d_normal_capped)


# ---------------------------------------------------------------------------
# 3b. `VLLM_MISTRAL5_ENGRAM_TAU` runtime gate-threshold override
# ---------------------------------------------------------------------------
@requires_adapter
def test_w8_8_tau_env_override_gates(monkeypatch) -> None:
    """W8-8: optional `VLLM_MISTRAL5_ENGRAM_TAU` runtime override.

    Unset keeps the adapter metadata's calibrated tau (0.705); setting the
    env var to `0.85` overrides `self.tau`, suppressing marginal gates
    (`0.705 <= g_raw < 0.85`) to exact `0.0` while strong gates
    (`g_raw >= 0.85`) still fire bit-identically.
    """
    for var in _ENGRAM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    # 1. Parse contract: unset / empty / <= 0 / non-finite -> None.
    assert EngramGraftConfig.from_env(model_path=None).tau_override is None
    for raw in ("", "0", "-0.5", "inf", "nan", "abc"):
        monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_TAU", raw)
        assert EngramGraftConfig.from_env(model_path=None).tau_override is None
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_TAU", "1.5")
    assert EngramGraftConfig.from_env(model_path=None).tau_override == 1.0
    monkeypatch.delenv("VLLM_MISTRAL5_ENGRAM_TAU", raising=False)

    # 2. Default unset: calibrated adapter tau, marginal gates alive.
    graft_default = _make_graft(norm_cap=0.0)
    assert graft_default.tau == pytest.approx(0.705)

    # 3. Env override is parsed into the config and applied at graft init.
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_TAU", "0.85")
    cfg = EngramGraftConfig.from_env(model_path=None)
    assert cfg.tau_override == pytest.approx(0.85)
    graft = _make_graft(norm_cap=0.0, tau_override=cfg.tau_override)
    assert graft.tau == pytest.approx(0.85)

    # Craft exact-firing hidden states: with `h_n = norm_h ∘ rms_norm(h)`
    # and `k_n` fixed by `e`, the gate logit is `z = (h_n · k_n) / sqrt(d)
    # + bias`, i.e. linear in the unit-RMS direction `u = rms_norm(h)`
    # projected onto `w = norm_h ∘ k_n`. Blend `w` with an orthogonal
    # random direction to hit an exact target `g_raw`.
    d_model, d_engram = graft.d_model, graft.d_engram
    bias = float(graft.gate_bias.item())
    torch.manual_seed(3)
    e = torch.randn(1, d_engram, dtype=torch.float32)
    va = torch.ones(1, dtype=torch.float32)
    with torch.no_grad():
        e_norm = graft._rms_norm(e, graft.norm_e, graft.eps).to(torch.bfloat16)
        k = F.linear(e_norm, graft.w_key).float()
        k_n = graft._rms_norm(k, graft.norm_k, graft.eps)
        w = graft.norm_h * k_n
        w_norm = float(w.norm())
        assert w_norm > 0.0
        w_rms = w * (math.sqrt(d_model) / w_norm)  # unit-RMS direction of w

        def _h_for_gate(g_target: float) -> torch.Tensor:
            z = math.log(g_target / (1.0 - g_target))
            s = (z - bias) * math.sqrt(d_model)
            cos_t = s / (math.sqrt(d_model) * w_norm)
            assert 0.0 < cos_t < 1.0
            r = torch.randn(1, d_model, dtype=torch.float32)
            # Orthogonalize against w (Gram-Schmidt; note `w_rms` has L2
            # norm `sqrt(d_model)`, so the projection needs the
            # `||w_rms||^2` factor).
            w_rms_sq = float(w_rms.pow(2).sum())
            r = r - ((r @ w_rms.T) / w_rms_sq) * w_rms
            r_rms = r * (math.sqrt(d_model) / float(r.norm()))
            return cos_t * w_rms + math.sqrt(1.0 - cos_t**2) * r_rms

    # Marginal hit: fires under calibrated tau 0.705, dies at 0.85.
    h_marginal = _h_for_gate(0.78)
    d_def, g_def = graft_default.compute_delta(h_marginal, e, va)
    assert float(g_def[0]) == pytest.approx(0.78, abs=5e-3)
    assert 0.705 <= float(g_def[0]) < 0.85
    assert float(g_def[0]) > 0.0
    assert float(d_def.norm()) > 0.0
    d_ovr, g_ovr = graft.compute_delta(h_marginal, e, va)
    # Exact `0.0` gate -> exact `0.0` (lossless) delta.
    assert float(g_ovr.abs().max()) == 0.0
    assert float(d_ovr.abs().max()) == 0.0

    # Strong hit (g_raw >= 0.85): preserved bit-identically.
    h_strong = _h_for_gate(0.95)
    d_def_s, g_def_s = graft_default.compute_delta(h_strong, e, va)
    d_ovr_s, g_ovr_s = graft.compute_delta(h_strong, e, va)
    assert float(g_def_s[0]) >= 0.85
    assert float(g_ovr_s[0]) > 0.0
    assert torch.equal(g_def_s, g_ovr_s)
    assert torch.equal(d_def_s, d_ovr_s)


# ---------------------------------------------------------------------------
# 5. Serving cache_salt isolation
# ---------------------------------------------------------------------------
def test_w8_8_serving_cache_salt_isolation(monkeypatch) -> None:
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    from vllm import SamplingParams

    routing = serving_mod.BaseServing._apply_engram_model_routing
    fw_routing = serving_mod.BaseServing._apply_freeweights_model_routing
    monkeypatch.setenv(
        "VLLM_FREEWEIGHTS_BASE_MODEL_NAME",
        "mistral-5-nano,mistral-5-nano-loop,"
        "mistral-5-nano-engram,mistral-5-nano-engram-loop",
    )
    monkeypatch.setenv(
        "VLLM_MISTRAL5_ENGRAM_MODEL_NAMES",
        "mistral-5-nano-engram,mistral-5-nano-engram-loop",
    )

    def run(alias: str) -> tuple[Any, dict]:
        sp = SamplingParams(max_tokens=4)
        engine_input: dict = {}
        fw_routing(None, alias, engine_input, sp)
        routing(None, alias, engine_input, sp)
        return sp, engine_input

    # Both engram aliases share the EXACT same salt (KV shared between
    # them) on top of the freeweights base salt.
    for alias in ("mistral-5-nano-engram", "mistral-5-nano-engram-loop"):
        sp, engine_input = run(alias)
        assert engine_input["cache_salt"] == f"__fw_base__|{ENGRAM_SALT}"
        assert sp.extra_args["engram_alpha"] == pytest.approx(1.0)

    # Lossless aliases keep the base salt only: 100% isolated from Engram.
    for alias in ("mistral-5-nano", "mistral-5-nano-loop"):
        sp, engine_input = run(alias)
        assert engine_input["cache_salt"] == "__fw_base__"
        assert "engram_alpha" not in (sp.extra_args or {})

    # Explicit caller opt-out on an engram alias: NO salt.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 0.0})
    engine_input: dict = {}
    fw_routing(None, "mistral-5-nano-engram", engine_input, sp)
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == "__fw_base__"
    assert sp.extra_args["engram_alpha"] == 0.0

    # Explicit opt-in with a CUSTOM alpha on a NON-engram alias still
    # isolates the cache - under its own per-alpha salt suffix so e.g.
    # 0.5-grafted KV never shares blocks with alpha==1.0 KV.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 0.5})
    engine_input = {}
    fw_routing(None, "mistral-5-nano-uncensored", engine_input, sp)
    routing(None, "mistral-5-nano-uncensored", engine_input, sp)
    # (uncensored is not a freeweights base alias -> no __fw_base__ seed)
    assert engine_input["cache_salt"] == f"{ENGRAM_SALT}|a=0.5"
    assert sp.extra_args["engram_alpha"] == pytest.approx(0.5)

    # VLLM_MISTRAL5_ENGRAM_ALPHA overrides the default engram alpha AND
    # the salt suffix tracks the effective alpha.
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_ALPHA", "0.25")
    sp, engine_input = run("mistral-5-nano-engram")
    assert sp.extra_args["engram_alpha"] == pytest.approx(0.25)
    assert engine_input["cache_salt"] == f"__fw_base__|{ENGRAM_SALT}|a=0.25"


def test_w8_8_serving_cache_salt_default_alpha1_shared(monkeypatch) -> None:
    """Engram aliases at the DEFAULT alpha == 1.0 share the exact
    `__fw_base__|__engram_l1_v3__` salt (P1-3: no `|a=` suffix)."""
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    from vllm import SamplingParams

    routing = serving_mod.BaseServing._apply_engram_model_routing
    monkeypatch.setenv(
        "VLLM_MISTRAL5_ENGRAM_MODEL_NAMES",
        "mistral-5-nano-engram,mistral-5-nano-engram-loop",
    )
    sp = SamplingParams(max_tokens=4)
    engine_input: dict = {}
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == ENGRAM_SALT
    assert sp.extra_args["engram_alpha"] == pytest.approx(1.0)



# ---------------------------------------------------------------------------
# 6. MTP-7 bridge lifecycle & prefix-cache self-healing
# ---------------------------------------------------------------------------
_ALPHA_BYTES = "abcdefghijklmnopqrstuvwxyz "


def _synthetic_id2b() -> dict[int, bytes]:
    return {1000 + i: ch.encode("utf-8") for i, ch in enumerate(_ALPHA_BYTES)}


def _enc(text: str) -> list[int]:
    return [1000 + _ALPHA_BYTES.index(ch) for ch in text]


def _make_lifecycle_graft(**cfg_overrides: Any) -> Mistral5EngramGraft:
    return _make_graft(**cfg_overrides)


def _fake_batch(
    req_ids: list[str],
    q_lens: list[int],
    input_ids: list[int] | None,
    num_computed: list[int],
) -> SimpleNamespace:
    qsl = np.zeros(len(q_lens) + 1, dtype=np.int32)
    np.cumsum(np.asarray(q_lens, dtype=np.int32), out=qsl[1:])
    return SimpleNamespace(
        req_ids=req_ids,
        num_reqs=len(req_ids),
        num_tokens=int(sum(q_lens)),
        num_tokens_after_padding=int(sum(q_lens)),
        query_start_loc_np=qsl,
        idx_mapping_np=np.arange(len(req_ids), dtype=np.intp),
        input_ids=(
            None
            if input_ids is None
            else torch.tensor(input_ids, dtype=torch.int32)
        ),
        num_computed_tokens_np=np.asarray(num_computed, dtype=np.int32),
    )


def _fake_req_states(prompt_lens: list[int]) -> SimpleNamespace:
    """Minimal (CPU-only) req_states double for PREFILL-path tests."""
    return SimpleNamespace(
        num_prompt_tokens=np.asarray(prompt_lens, dtype=np.int32),
        num_computed_tokens_cpu=np.zeros(len(prompt_lens), dtype=np.int32),
    )


class _FakeAsyncReqStates:
    """Real-vLLM-shaped req_states double for the async decode path
    (P0-2): GPU(-shaped) `num_computed_tokens.gpu` + `all_token_ids.gpu`
    tensors, so `prepare_batch` reads the ground-truth committed stream.
    `post_update_like` simulates vLLM's `_post_update_kernel`.
    """

    def __init__(
        self,
        rows: int,
        width: int,
        prompt_lens: list[int] | None = None,
    ) -> None:
        self.all_token_ids = SimpleNamespace(
            gpu=torch.zeros((rows, width), dtype=torch.int32)
        )
        self.num_computed_tokens = SimpleNamespace(
            gpu=torch.zeros((rows,), dtype=torch.int32)
        )
        self.num_prompt_tokens = np.asarray(prompt_lens or [], dtype=np.int32)

    def seed_tokens(self, req_idx: int, token_ids: list[int]) -> None:
        self.all_token_ids.gpu[req_idx, : len(token_ids)] = torch.tensor(
            token_ids, dtype=torch.int32
        )

    def post_update_like(
        self,
        req_idx: int,
        committed_tokens: list[int],
        new_num_computed: int,
    ) -> None:
        """Append verified tokens at the current end of stream and set the
        ground-truth `num_computed_tokens.gpu` (main-stream work that Step
        `T+1`'s `.item()` read would synchronize with)."""
        nc = int(self.num_computed_tokens.gpu[req_idx])
        row = self.all_token_ids.gpu[req_idx]
        row[nc : nc + len(committed_tokens)] = torch.tensor(
            committed_tokens, dtype=torch.int32
        )
        self.num_computed_tokens.gpu[req_idx] = new_num_computed


def _bridge_bytes(bridge: CausalUtf8Bridge) -> tuple[bytes, bytes]:
    return bytes(bridge.win), bytes(bridge.pend)


def _ground_truth_bridge(token_ids: list[int], id2b) -> CausalUtf8Bridge:
    gt = CausalUtf8Bridge()
    for tid in token_ids:
        gt.feed_token_id(tid, id2b)
    return gt


def test_w8_8_mtp7_bridge_lifecycle_exact() -> None:
    """W8-8 P0-2: exact committed-bridge parity across a prefill step and
    MTP-7 decode rounds (k=3 / k=1 / k=0 accepted) with NO
    `observe_sampled_tokens` call anywhere - `prepare_batch` alone reads
    the ground truth (`req_states.num_computed_tokens.gpu` +
    `req_states.all_token_ids.gpu`), so rejected drafts never leak in and
    `y_next` is fed exactly once by the next round's window read."""
    graft = _make_lifecycle_graft()
    id2b = graft.id2b
    # P0-2: the callback API is GONE from the graft entirely.
    assert not hasattr(graft, "observe_sampled_tokens")

    prompt_ids = _enc("the capital city of")
    assert len(prompt_ids) == 19
    graft.add_request("r1", _sp(), prompt_ids)
    states = _FakeAsyncReqStates(rows=1, width=256, prompt_lens=[19])
    states.seed_tokens(0, prompt_ids)

    # ---- Final prefill step: all 19 prompt tokens computed. ----
    batch = _fake_batch(["r1"], [19], list(prompt_ids), [0])
    graft.prepare_batch(batch, states, padded_num_tokens=19)
    assert graft._req_committed_len["r1"] == 19
    gt = _ground_truth_bridge(prompt_ids, id2b)
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)
    committed_bridge = graft._req_bridge["r1"]

    # Final prefill samples y0: post_update appends it at index 19 and
    # advances num_computed to 19 (it is NOT fed to the bridge yet - it
    # stays decode round 1's input_ids[0]).
    y0 = _enc("a")[0]
    states.post_update_like(0, [y0], new_num_computed=19)

    # ---- Decode round 1: M=8 -> [y0, d1..d7], 3 accepted + y_next. ----
    d = [_enc(ch)[0] for ch in ["q", "w", "e", "r", "t", "z", "u"]]
    y_next = _enc("m")[0]
    dec1 = [y0] + d
    batch = _fake_batch(["r1"], [8], dec1, [19])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    # Ground truth synced: committed_len == 19 == true_nc, bridge untouched.
    assert int(states.num_computed_tokens.gpu[0]) == 19
    assert graft._req_committed_len["r1"] == 19
    assert graft._req_bridge["r1"] is committed_bridge  # fork, never mutate
    assert graft._va_cpu[:8].max() > 0.0  # decode rows staged
    # 3 accepted + bonus y_next committed (num_computed 19 -> 23).
    states.post_update_like(0, [d[0], d[1], d[2], y_next], new_num_computed=23)

    # ---- Decode round 2: [y_next, e1..e7], 1 accepted + y2. ----
    e_ids = [_enc(ch)[0] for ch in ["b", "n", "h", "j", "k", "l", "p"]]
    y2 = _enc("c")[0]
    batch = _fake_batch(["r1"], [8], [y_next] + e_ids, [23])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    # The window read [19:23] fed EXACTLY the accepted tokens + y_next.
    assert graft._req_committed_len["r1"] == 23
    gt = _ground_truth_bridge(prompt_ids + [d[0], d[1], d[2], y_next], id2b)
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)
    states.post_update_like(0, [e_ids[0], y2], new_num_computed=25)

    # ---- Decode round 3: [y2, f1..f7], 0 accepted + y3. ----
    f_ids = [_enc(ch)[0] for ch in ["g", "v", "x", "o", "i", "y", "q"]]
    y3 = _enc("d")[0]
    batch = _fake_batch(["r1"], [8], [y2] + f_ids, [25])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    assert graft._req_committed_len["r1"] == 25
    gt = _ground_truth_bridge(
        prompt_ids + [d[0], d[1], d[2], y_next, e_ids[0], y2], id2b
    )
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)
    states.post_update_like(0, [y3], new_num_computed=26)

    # ---- Decode round 4: single-token commit (k=0 case follow-up). ----
    g_ids = [_enc(ch)[0] for ch in ["s", "w", "a", "r", "t", "z", "u"]]
    batch = _fake_batch(["r1"], [8], [y3] + g_ids, [26])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    assert graft._req_committed_len["r1"] == 26
    gt = _ground_truth_bridge(
        prompt_ids + [d[0], d[1], d[2], y_next, e_ids[0], y2, y3], id2b
    )
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)

    # finish_requests cleans every per-request dict.
    graft.finish_requests(["r1"])
    assert "r1" not in graft._req_alpha
    assert "r1" not in graft._req_bridge
    assert "r1" not in graft._req_committed_len
    assert "r1" not in graft._req_prefill_tokens


def test_w8_8_prefix_cache_hit_self_healing() -> None:
    graft = _make_lifecycle_graft()
    id2b = graft.id2b
    prompt_ids = _enc("abcdef ghij klmno")
    graft.add_request("r2", _sp(), prompt_ids)

    # Prefix-cache hit: FIRST step already has num_computed=10 > 0 while
    # committed_len starts at 0 -> rebuild from the trailing tokens.
    batch = _fake_batch(["r2"], [7], list(prompt_ids[10:17]), [10])
    graft.prepare_batch(batch, _fake_req_states([17]), padded_num_tokens=7)
    assert graft._req_committed_len["r2"] == 17
    gt = _ground_truth_bridge(prompt_ids, id2b)
    assert _bridge_bytes(graft._req_bridge["r2"]) == _bridge_bytes(gt)


def test_w8_8_prefill_only_mode_zero_d2h() -> None:
    graft = _make_lifecycle_graft(decode_enabled=False)
    prompt_ids = _enc("hello world")
    graft.add_request("r3", _sp(), prompt_ids)

    batch = _fake_batch(["r3"], [11], list(prompt_ids), [0])
    graft.prepare_batch(batch, _fake_req_states([11]), padded_num_tokens=11)
    assert graft._req_committed_len["r3"] == 11
    assert graft.store.gather_calls  # prefill fired (rows staged)

    # Decode round with `input_ids=None` AND no `num_computed_tokens.gpu`
    # on the double: touching either would raise, proving Prefill-Only
    # Mode issues ZERO D2H / ZERO GPU sync on decode rounds (rows are
    # staged strictly as lossless `valid_alpha = 0.0`).
    batch = _fake_batch(["r3"], [8], None, [11])
    graft.prepare_batch(batch, _fake_req_states([11]), padded_num_tokens=8)
    assert graft._req_committed_len["r3"] == 11
    assert np.all(graft._va_cpu[:8] == 0.0)


def test_w8_8_mixed_batch_lossless_bit_exact() -> None:
    graft = _make_lifecycle_graft(max_graph_tokens=64)
    prompt_ids = _enc("abcdefghijkl")
    assert len(prompt_ids) == 12
    graft.add_request("req1", _sp(), prompt_ids)
    # req0 never opts in -> lossless.

    states = _FakeAsyncReqStates(rows=2, width=128, prompt_lens=[12, 12])
    states.seed_tokens(1, prompt_ids)
    states.num_computed_tokens.gpu[:] = 12  # both fully prefetched

    # Deterministic delta plumbing probe: delta = 0.25 * valid_alpha.
    orig_compute = graft.compute_delta

    def probe_delta(h_s2, e_fp32, valid_alpha):
        delta = valid_alpha.to(h_s2.dtype).unsqueeze(-1) * 0.25
        return delta.expand_as(h_s2).contiguous(), torch.zeros(h_s2.shape[:-1])

    graft.compute_delta = probe_delta  # type: ignore[method-assign]
    try:
        dec = [_enc(ch)[0] for ch in "abcdefgh"]
        # Rows 0..7 = req0 (lossless decode), rows 8..15 = req1 (engram).
        input_ids = [dec[0]] * 8 + [dec[0]] * 8
        batch = _fake_batch(["req0", "req1"], [8, 8], input_ids, [12, 12])
        graft.prepare_batch(batch, states, padded_num_tokens=16)
        assert graft._last_graph_had_engram
        va = graft._va_cpu[:16].copy()
        assert np.all(va[:8] == 0.0)  # req0 rows bit-inactive
        assert np.all(va[8:16] > 0.0)  # req1 rows armed
        assert graft._e_cpu[:8].sum() == 0.0  # zero preads for req0 rows
        assert graft._e_cpu[8:16].sum() != 0.0  # req1 rows gathered

        torch.manual_seed(3)
        residual = torch.randn(16, 9216, dtype=torch.float32)
        out = graft.apply_after_layer0(residual)
        # s0 / s1 streams bit-exact for EVERY row.
        assert torch.equal(out[:, :3072], residual[:, :3072])
        assert torch.equal(out[:, 3072:6144], residual[:, 3072:6144])
        # Lossless req0: stream 2 bit-exact too.
        assert torch.equal(out[:8, 6144:], residual[:8, 6144:])
        # Engram req1: stream 2 shifted by exactly the alpha-scaled delta.
        assert torch.allclose(out[8:16, 6144:], residual[8:16, 6144:] + 0.25)
    finally:
        graft.compute_delta = orig_compute  # type: ignore[method-assign]


def test_w8_8_untracked_request_alpha_cleanup() -> None:
    graft = _make_lifecycle_graft()
    graft.add_request("a", SimpleNamespace(extra_args={"engram_alpha": 1.0}), [1000])
    assert "a" in graft._req_alpha
    # alpha <= 0 (or explicit 0) must remove any stale entry.
    graft.add_request("a", SimpleNamespace(extra_args={"engram_alpha": 0.0}), [1000])
    assert "a" not in graft._req_alpha
    graft.add_request("a", SimpleNamespace(extra_args={}), [1000])
    assert "a" not in graft._req_alpha
    graft.add_request("a", SimpleNamespace(extra_args=None), None)
    assert "a" not in graft._req_alpha


# ---------------------------------------------------------------------------
# 7. Real Layer-1 table lookup smoke
# ---------------------------------------------------------------------------
@requires_tables
def test_w8_8_real_layer1_store_lookup() -> None:
    ref = _load_reference()
    ref_store = ref.Layer1EngramStore(Path(_TABLES).parent, cache_rows=1024)
    store = Layer1EngramStore(
        Path(_TABLES).parent, cache_rows=1024, io_threads=4, pin_scales=False
    )
    try:
        hids_ref = ref_store.hash_window(_PROMPT)
        hids_my, tail4 = store.hash_window_with_tail4(_PROMPT)
        assert hids_my is not None and hids_ref is not None
        assert hids_my == hids_ref
        assert hids_my[:3] == (6684502, 24229916, 40372618)

        # tail4 matches the reference donor-token decode.
        ids = ref_store.donor_tok.encode(_PROMPT, add_special_tokens=False).ids
        assert tail4 == [ref_store.donor_tok.id_to_token(t) for t in ids[-4:]]

        # Bit-exact dequantized gather vs the reference.
        vec_ref = ref_store.gather_6144(hids_ref)
        out = np.zeros((2, 6144), dtype=np.float32)
        store.gather_batch_fp32([hids_my, hids_my], out)
        assert np.array_equal(out[0], vec_ref)
        assert np.array_equal(out[0], out[1])  # dedup -> identical rows
        assert len(store.cache) <= 1024  # LRU bound respected

        # LRU hit path returns identical values.
        out2 = np.zeros((1, 6144), dtype=np.float32)
        store.gather_batch_fp32([hids_my], out2)
        assert np.array_equal(out2[0], vec_ref)

        # None rows are skipped (no preads) and leave `out` untouched.
        out3 = np.full((2, 6144), 7.0, dtype=np.float32)
        store.gather_batch_fp32([None, hids_my], out3)
        assert np.all(out3[0] == 7.0)
        assert np.array_equal(out3[1], vec_ref)
    finally:
        ref_store.close()
        store.close()


@requires_adapter
def test_w8_8_eager_prefill_path_chunked() -> None:
    """Eager prefill path (> max_graph_tokens rows): chunked H2D with
    bit-exact passthrough on non-engram rows."""
    graft = _make_lifecycle_graft(max_graph_tokens=8, prefill_chunk_tokens=64)
    prompt_ids = _enc("abcd fghj klmnopqrst")  # 20 tokens, 2 whitespace
    graft.add_request("r4", _sp(), prompt_ids)
    batch = _fake_batch(["r4"], [20], list(prompt_ids), [0])
    graft.prepare_batch(batch, _fake_req_states([20]), padded_num_tokens=20)
    assert graft._prefill_active
    assert not graft._last_graph_had_engram

    orig_compute = graft.compute_delta

    def probe_delta(h_s2, e_fp32, valid_alpha):
        delta = valid_alpha.to(h_s2.dtype).unsqueeze(-1) * 0.5
        return delta.expand_as(h_s2).contiguous(), torch.zeros(h_s2.shape[:-1])

    graft.compute_delta = probe_delta  # type: ignore[method-assign]
    try:
        torch.manual_seed(4)
        residual = torch.randn(20, 9216, dtype=torch.float32)
        out = graft.apply_after_layer0(residual)
        assert torch.equal(out[:, :6144], residual[:, :6144])
        mask = torch.from_numpy(graft._prefill_va_cpu[:20] > 0)
        delta_rows = (out[:, 6144:] - residual[:, 6144:]).abs().amax(dim=-1)
        # Armed rows shift by ~delta (fp32 add/sub rounding aside); the
        # `torch.where`-masked rows are BIT-EXACT untouched.
        assert torch.allclose(delta_rows[mask], torch.tensor(0.5), atol=1e-6)
        assert torch.equal(delta_rows[~mask], torch.zeros((~mask).sum()))
        assert int(mask.sum()) == 18  # 2 whitespace tokens gated off
        # Identity when nothing is staged.
        graft._prefill_active = False
        assert graft.apply_after_layer0(residual) is residual
    finally:
        graft.compute_delta = orig_compute  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 8. W8-8.1 pre-commit regression tests (P0-1..P0-4, P1-1..P1-3, P2s)
# ---------------------------------------------------------------------------
def test_w8_8_p0_1_eager_prefill_zeroes_graph_alpha_buf() -> None:
    """P0-1: Engram decode (rows <= 64) -> Engram eager prefill (rows > 64)
    -> LOSSLESS decode (rows <= 64): the stale `_valid_alpha_buf_gpu` mask
    must actually be ZEROED (the old code only flipped the flag, so the
    lossless graph replay would have consumed stale nonzero alphas)."""
    graft = _make_lifecycle_graft(max_graph_tokens=64)
    prompt_ids = _enc("abcdefgh")
    graft.add_request("r1", _sp(), prompt_ids)

    # Step 1: final prefill (graph mode) arms the device alpha buffer.
    batch = _fake_batch(["r1"], [8], list(prompt_ids), [0])
    graft.prepare_batch(batch, _fake_req_states([8]), padded_num_tokens=8)
    assert graft._last_graph_had_engram
    assert float(graft._valid_alpha_buf_gpu[:8].max()) > 0.0

    # Step 2: engram decode (graph mode) - buffer still armed.
    dec = [prompt_ids[-1]] + [_enc("q")[0]] * 7
    batch = _fake_batch(["r1"], [8], dec, [8])
    graft.prepare_batch(batch, _fake_req_states([8]), padded_num_tokens=8)
    assert graft._last_graph_had_engram
    assert float(graft._valid_alpha_buf_gpu.max()) > 0.0

    # Step 3: Engram EAGER prefill (rows > max_graph_tokens): the P0-1 fix
    # must zero the stale device mask NOW.
    big_prompt = _enc("abcdefghijklmnopqrstuvwxyz") * 4  # 104 tokens
    graft.add_request("r2", _sp(), big_prompt)
    big_batch = _fake_batch(["r2"], [len(big_prompt)], list(big_prompt), [0])
    graft.prepare_batch(
        big_batch,
        _fake_req_states([len(big_prompt)]),
        padded_num_tokens=len(big_prompt),
    )
    assert graft._prefill_active
    assert not graft._last_graph_had_engram
    assert float(graft._valid_alpha_buf_gpu.abs().max()) == 0.0

    # Step 4: lossless decode (rows <= 64): the cleanup branch is now a
    # no-op and the graph replay stays bit-exact passthrough.
    graft.finish_requests(["r1", "r2"])
    batch = _fake_batch(["rx"], [8], [1000] * 8, [8])
    graft.prepare_batch(batch, _fake_req_states([8]), padded_num_tokens=8)
    assert not graft._last_graph_had_engram
    assert float(graft._valid_alpha_buf_gpu.abs().max()) == 0.0
    torch.manual_seed(0)
    residual = torch.randn(8, 9216, dtype=torch.float32)
    out = graft.apply_after_layer0(residual)
    assert out.data_ptr() != residual.data_ptr()  # fresh, out-of-place
    assert torch.equal(out, residual)  # bit-exact passthrough


def test_w8_8_p0_2_pinned_ring_rotates_without_overwrite() -> None:
    """P0-2: the 3-slot pinned H2D ring rotates `_ring_idx` (0 -> 1 -> 2
    -> 0) on every graph-mode H2D and Step `T+1` never overwrites the
    pinned slot Step `T`'s async DMA may still be reading."""
    graft = _make_lifecycle_graft(max_graph_tokens=64)
    assert graft._ring_idx == 0
    assert len(graft._e_cpu_ring) == 3 and len(graft._va_cpu_ring) == 3

    prompt_ids = _enc("abcdefgh")
    graft.add_request("r1", _sp(), prompt_ids)
    states = _FakeAsyncReqStates(rows=1, width=64, prompt_lens=[8])
    states.seed_tokens(0, prompt_ids)

    ring_seq: list[int] = []
    slots_seen: list[int] = []
    # Three graph-mode engram steps: prefill + two decode rounds.
    batch = _fake_batch(["r1"], [8], list(prompt_ids), [0])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    ring_seq.append(graft._ring_idx)
    slots_seen.append(graft._e_cpu_t)
    assert graft._ring_idx == 1

    dec = [prompt_ids[-1]] + [_enc("m")[0]] * 7
    batch = _fake_batch(["r1"], [8], dec, [8])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    ring_seq.append(graft._ring_idx)
    slots_seen.append(graft._e_cpu_t)
    va_slot1 = graft._va_cpu_ring[1][:8].clone()
    assert graft._ring_idx == 2

    dec2 = [_enc("m")[0]] + [_enc("n")[0]] * 7
    batch = _fake_batch(["r1"], [8], dec2, [8])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    ring_seq.append(graft._ring_idx)
    slots_seen.append(graft._e_cpu_t)
    assert ring_seq == [1, 2, 0]  # 0 -> 1 -> 2 -> 0 wraparound
    # Each step staged into a DISTINCT pinned slot.
    assert len({t.data_ptr() for t in slots_seen}) == 3
    assert graft._e_cpu_t is graft._e_cpu_ring[0]
    assert graft._va_cpu_t is graft._va_cpu_ring[0]
    # The previous step's slot was NOT overwritten / re-zeroed.
    assert torch.equal(graft._va_cpu_ring[1][:8], va_slot1)
    assert float(graft._va_cpu_ring[1][:8].max()) > 0.0


def test_w8_8_p0_3_preemption_resume_prefill_len() -> None:
    """P0-3: preemption resume with `prefill_len = 20 > prompt_len = 12`:
    ALL 20 tokens must run through the prefill path (not decode!) and
    `_req_committed_len == 20` - the exact `prefill_len` mirror from
    `add_request(token_ids=...)` wins over `num_prompt_tokens`."""
    graft = _make_lifecycle_graft()
    id2b = graft.id2b
    prompt12 = _enc("abcdefghijkl")
    gen8 = _enc("mnopqrst")
    full20 = prompt12 + gen8
    assert len(full20) == 20
    # Preemption resume: `new_req_data.prefill_token_ids` already carries
    # prompt + generated tokens (len == prefill_len == 20).
    graft.add_request("r1", _sp(), full20, prompt_token_ids=full20)

    states = _FakeAsyncReqStates(rows=1, width=64, prompt_lens=[12])
    assert graft._resolve_prefill_len(SimpleNamespace(), states, 0, 0, "r1") == 20

    # The scheduler reschedules ALL 20 tokens as one prefill chunk.
    batch = _fake_batch(["r1"], [20], list(full20), [0])
    graft.prepare_batch(batch, states, padded_num_tokens=20)
    assert graft._req_committed_len["r1"] == 20
    gt = _ground_truth_bridge(full20, id2b)
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)
    # All 20 rows armed -> they went through the prefill staging path.
    assert int((graft._va_cpu[:20] > 0).sum()) == 20


def test_w8_8_p0_3_resolve_prefill_len_priority() -> None:
    """P0-3: `_resolve_prefill_len` priority: add_request mirror >
    input_batch.prefill_len_np > req_states.prefill_len.np >
    num_prompt_tokens / prompt_len.np."""
    graft = _make_lifecycle_graft()
    graft._req_prefill_tokens["r1"] = [1, 2, 3]
    ib = SimpleNamespace(prefill_len_np=np.asarray([99], dtype=np.int32))
    rs = SimpleNamespace(
        prefill_len=SimpleNamespace(np=np.asarray([88], dtype=np.int32)),
        num_prompt_tokens=np.asarray([77], dtype=np.int32),
        prompt_len=SimpleNamespace(np=np.asarray([66], dtype=np.int32)),
    )
    # 1. Mirror wins.
    assert graft._resolve_prefill_len(ib, rs, 0, 0, "r1") == 3
    graft._req_prefill_tokens.pop("r1")
    # 2. input_batch.prefill_len_np.
    assert graft._resolve_prefill_len(ib, rs, 0, 0, "r1") == 99
    # 3. req_states.prefill_len.np.
    assert graft._resolve_prefill_len(SimpleNamespace(), rs, 0, 0, "r1") == 88
    # 4a. num_prompt_tokens fallback (minimal doubles).
    rs2 = SimpleNamespace(num_prompt_tokens=np.asarray([77], dtype=np.int32))
    assert graft._resolve_prefill_len(SimpleNamespace(), rs2, 0, 0, "r1") == 77
    # 4b. prompt_len.np fallback.
    rs3 = SimpleNamespace(
        prompt_len=SimpleNamespace(np=np.asarray([66], dtype=np.int32))
    )
    assert graft._resolve_prefill_len(SimpleNamespace(), rs3, 0, 0, "r1") == 66
    # 5. Nothing available -> 0 (prefill_n clamps to 0; no crash).
    empty = SimpleNamespace()
    assert graft._resolve_prefill_len(empty, empty, 0, 0, "r1") == 0


def test_w8_8_add_request_token_ids_mirror_priority() -> None:
    """Round-2 P0: `add_request(..., token_ids=prefill_20,
    prompt_token_ids=prompt_12)` must mirror the EXACT 20-token prefill
    stream (`token_ids == new_req_data.prefill_token_ids`, len ==
    `prefill_len`, incl. preemption-resumed output tokens) - NOT the
    12-token `prompt_token_ids`. Legacy `prompt_token_ids`-only doubles
    remain the fallback."""
    graft = _make_lifecycle_graft()
    prompt12 = _enc("abcdefghijkl")
    prefill20 = prompt12 + _enc("mnopqrst")
    assert len(prefill20) == 20 and len(prompt12) == 12
    graft.add_request(
        "r1", _sp(), token_ids=prefill20, prompt_token_ids=prompt12
    )
    mirror = graft._req_prefill_tokens["r1"]
    assert mirror == prefill20
    assert len(mirror) == 20
    assert len(mirror) != len(prompt12)

    # The mirror drives `prefill_len` resolution: 20, never 12.
    states = _FakeAsyncReqStates(rows=1, width=64, prompt_lens=[12])
    assert graft._resolve_prefill_len(SimpleNamespace(), states, 0, 0, "r1") == 20

    # Fallback: minimal test doubles passing only `prompt_token_ids`.
    graft.add_request("r2", _sp(), prompt_token_ids=prompt12)
    assert graft._req_prefill_tokens["r2"] == prompt12


def test_w8_8_p0_4_ensure_graph_capacity_and_capture_guard(monkeypatch) -> None:
    """P0-4: `ensure_graph_capacity` resizes every buffer cleanly, and a
    CUDA-graph capture wider than `_max_graph_tokens` raises
    `RuntimeError` loudly instead of silently baking a NO-OP."""
    import vllm.models.mistral.mistral5.nvidia.engram_graft as eg_mod

    graft = _make_lifecycle_graft(max_graph_tokens=8)
    assert graft._e_buf_gpu.shape == (8, 6144)
    graft.ensure_graph_capacity(128)
    assert graft._max_graph_tokens == 128
    assert graft._e_buf_gpu.shape == (128, 6144)
    assert graft._valid_alpha_buf_gpu.shape == (128,)
    assert len(graft._e_cpu_ring) == 3
    assert all(t.shape == (128, 6144) for t in graft._e_cpu_ring)
    assert all(t.shape == (128,) for t in graft._va_cpu_ring)
    assert graft._ring_idx == 0
    assert graft._e_cpu_t is graft._e_cpu_ring[0]
    assert graft._va_cpu_t is graft._va_cpu_ring[0]
    # Idempotent when the buffers already fit.
    graft.ensure_graph_capacity(64)
    assert graft._max_graph_tokens == 128

    big = torch.randn(129, 9216, dtype=torch.float32)
    # Without capture: > capacity stays on the (inactive) eager path ->
    # identity, no raise.
    out = graft.apply_after_layer0(big)
    assert torch.equal(out, big)

    # Simulate an in-flight CUDA graph capture: MUST fail loudly.
    monkeypatch.setattr(eg_mod, "_is_capturing", lambda device: True)
    with pytest.raises(RuntimeError, match="exceeds max_graph_tokens"):
        graft.apply_after_layer0(big)
    # Within capacity the (lossless) graph path stays capture-safe.
    small = torch.randn(128, 9216, dtype=torch.float32)
    out = graft.apply_after_layer0(small)
    assert out.shape == small.shape
    assert torch.equal(out, small)


def test_w8_8_capture_model_capture_descs_max_capacity() -> None:
    """Round-2 P1: `capture_model()` sizes the Engram graph buffers from
    the widest `cudagraph_manager._capture_descs` entry (the exact
    `cudagraph_utils.py` max-extraction), NOT from
    `cudagraph_capture_sizes` / `compilation_config` / `max_num_tokens`;
    no graphs -> no `ensure_graph_capacity` call."""
    import inspect

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    capture_src = inspect.getsource(GPUModelRunner.capture_model)
    assert "_capture_descs" in capture_src
    assert "for descs in capture_descs.values() for d in descs" in capture_src
    assert "if max_cap > 0:" in capture_src
    # The old lookup chain is gone from `capture_model`.
    assert "cudagraph_capture_sizes" not in capture_src
    assert "max_num_tokens" not in capture_src

    def extract(cudagraph_manager: Any) -> int:
        capture_descs = (
            getattr(cudagraph_manager, "_capture_descs", None) or {}
        )
        return max(
            (d.num_tokens for descs in capture_descs.values() for d in descs),
            default=0,
        )

    # Widest descriptor across every mode wins.
    mgr = SimpleNamespace(
        _capture_descs={
            "FULL": [SimpleNamespace(num_tokens=8), SimpleNamespace(num_tokens=64)],
            "PIECEWISE": [
                SimpleNamespace(num_tokens=256),
                SimpleNamespace(num_tokens=128),
            ],
        }
    )
    assert extract(mgr) == 256
    # No graphs captured yet -> 0 -> `ensure_graph_capacity` skipped.
    assert extract(SimpleNamespace(_capture_descs={})) == 0
    assert extract(SimpleNamespace()) == 0
    assert extract(None) == 0


def _make_bare_store(cache_rows: int, io_threads: int = 4) -> Layer1EngramStore:
    """`Layer1EngramStore` built without __init__ (no table / tokenizer
    I/O) for P1-1 unit tests; `_pread_exact` is replaced by a spy."""
    store = Layer1EngramStore.__new__(Layer1EngramStore)
    store.tables_dir = Path("/tmp")
    store.closed = False
    store.fd = -1
    store.w_off = 0
    store.s_off = 1 << 30
    store.n_rows = 1 << 20
    store.head_dim = 256
    store.n_scales = 8
    store.cache = OrderedDict()
    store.cache_rows = cache_rows
    store.io_threads = io_threads
    store._scales_ram = None
    store._pool = ThreadPoolExecutor(
        max_workers=io_threads, thread_name_prefix="engram-pread"
    )
    store.e4_lut = _make_fp8_e4m3fn_lut()
    store.e8_lut = np.array(
        [
            0.0 if (u == 0 or u == 255) else math.ldexp(1.0, u - 127)
            for u in range(256)
        ],
        dtype=np.float32,
    )
    return store


def _spy_pread(store, counts, lock):
    def spy(fd: int, size: int, offset: int) -> bytes:
        if size == 256:
            rid = offset // 256
            data = bytes([rid % 251]) * 256
        else:
            rid = (offset - (1 << 30)) // 8
            data = bytes([127]) * 8  # UE8M0 127 -> scale 2^0 = 1.0
        with lock:
            counts[rid] = counts.get(rid, 0) + 1
        return data

    return spy


def test_w8_8_p1_1_store_lru_threadsafe_no_double_io(monkeypatch) -> None:
    """P1-1: with `cache_rows == 0` a multi-threaded batched gather issues
    each missing `row_id` EXACTLY ONCE (no 2x `os.pread`), worker threads
    never touch the LRU, and `cache_rows > 0` caches fetched rows for
    zero-pread re-gathers."""
    import threading

    import vllm.models.mistral.mistral5.nvidia.engram_graft as eg_mod

    # ---- cache_rows == 0: single call, multi-threaded fan-out. ----
    store = _make_bare_store(cache_rows=0, io_threads=4)
    counts: dict[int, int] = {}
    lock = threading.Lock()
    spy = _spy_pread(store, counts, lock)
    monkeypatch.setattr(store, "_pread_exact", spy)
    try:
        rows = [17 * i + 3 for i in range(72)]
        hids_list = [tuple(rows[i : i + 24]) for i in range(0, 72, 24)]
        out = np.zeros((3, 6144), dtype=np.float32)
        store.gather_batch_fp32(hids_list, out)
        # Each row pread exactly twice total (256B weight + 8B scale) -
        # i.e. fetched ONCE (the old code re-read uncached rows).
        assert counts and set(counts) == set(rows)
        assert all(c == 2 for c in counts.values())
        # Dequantized values match the synthetic LUT bytes: each output
        # row is the concat of 24 rids x 256 identical FP8-decoded values
        # (scale byte 127 -> UE8M0 1.0).
        lut = eg_mod._make_fp8_e4m3fn_lut()
        for i in range(3):
            for j in range(24):
                expect = float(lut[rows[i * 24 + j] % 251])
                block = out[i, j * 256 : (j + 1) * 256]
                assert block.min() == expect and block.max() == expect
        # cache_rows == 0: nothing cached, nothing evicted, no race.
        assert len(store.cache) == 0
    finally:
        store.close()

    # ---- cache_rows > 0: concurrent callers with DISJOINT row sets; the
    # LRU must only ever be mutated by the calling threads (workers stay
    # lock-free), and re-gathers hit the cache with zero preads. ----
    store2 = _make_bare_store(cache_rows=1024, io_threads=8)

    class _RecordingLRU(OrderedDict):
        """Flags ANY mutation attempted from an engram-pread WORKER thread
        (the P1-1 invariant: pool threads stay lock-free; only calling
        threads own the LRU)."""

        def __init__(self) -> None:
            super().__init__()
            self.violations: list[str] = []

        @staticmethod
        def _is_worker() -> bool:
            return threading.current_thread().name.startswith("engram-pread")

        def __setitem__(self, key, value):
            if self._is_worker():
                self.violations.append(threading.current_thread().name)
            super().__setitem__(key, value)

        def move_to_end(self, key, last=True):
            if self._is_worker():
                self.violations.append(threading.current_thread().name)
            super().move_to_end(key, last=last)

    store2.cache = _RecordingLRU()
    counts2: dict[int, int] = {}
    spy2 = _spy_pread(store2, counts2, lock)
    monkeypatch.setattr(store2, "_pread_exact", spy2)
    try:
        groups = [
            [(1 << 20) + g * 24 + k for k in range(24)] for g in range(4)
        ]

        def gather(group):
            out = np.zeros((1, 6144), dtype=np.float32)
            store2.gather_batch_fp32([tuple(group)], out)
            return out

        with ThreadPoolExecutor(max_workers=4) as ex:
            outs = list(ex.map(gather, groups))
        assert all(o.shape == (1, 6144) for o in outs)
        # No engram-pread worker thread ever touched the LRU (disjoint
        # caller sets, so each row is fetched exactly once globally).
        assert store2.cache.violations == []
        all_rows = [r for g in groups for r in g]
        assert set(counts2) == set(all_rows)
        assert all(c == 2 for c in counts2.values())
        assert len(store2.cache) == 96
        # Warm cache: a second sequential gather issues ZERO preads.
        counts2.clear()
        out2 = np.zeros((4, 6144), dtype=np.float32)
        store2.gather_batch_fp32([tuple(g) for g in groups], out2)
        assert counts2 == {}
    finally:
        store2.close()


def test_w8_8_p1_2_mixed_prefill_draft_step() -> None:
    """P1-2: a mixed prefill+draft step (`prefill_n=1`, `decode_n=7`)
    advances the committed bridge EXACTLY to `prefill_len` - the 7 draft
    tokens are scored on a CLONE and never enter committed state, and no
    GPU sync (`.item()` / `.gpu`) is even touched."""
    graft = _make_lifecycle_graft()
    id2b = graft.id2b
    prompt_ids = _enc("abcdefghijklmnopqrst")
    assert len(prompt_ids) == 20
    graft.add_request("r1", _sp(), prompt_ids)
    # NOTE: plain CPU double WITHOUT `num_computed_tokens.gpu` - reaching
    # the GPU sync path here would crash the test.
    states = _fake_req_states([20])

    # Chunked prefill step 1: 12 of 20 prompt tokens.
    batch = _fake_batch(["r1"], [12], list(prompt_ids[:12]), [0])
    graft.prepare_batch(batch, states, padded_num_tokens=12)
    assert graft._req_committed_len["r1"] == 12

    # Mixed step: 19 computed + q_len 8 -> prefill_n=1 (token 19),
    # decode_n=7 (draft tokens only).
    drafts = [_enc(ch)[0] for ch in "vwxyzqr"]  # 7 alnum drafts (gate-passing)
    assert len(drafts) == 7
    batch = _fake_batch(["r1"], [8], [prompt_ids[19]] + drafts, [19])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    # Committed bridge == EXACTLY the full prompt (prefill_len == 20).
    assert graft._req_committed_len["r1"] == 20
    gt = _ground_truth_bridge(prompt_ids, id2b)
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)
    # Draft rows staged (clone-scoring worked) at q positions 1..7.
    assert np.all(graft._va_cpu[0] > 0.0)  # the final prompt token
    assert np.all(graft._va_cpu[1:8] > 0.0)  # draft rows
    # And a follow-up pure decode round picks up from the exact position:
    y0 = _enc("a")[0]
    states2 = _FakeAsyncReqStates(rows=1, width=64, prompt_lens=[20])
    states2.seed_tokens(0, prompt_ids + [y0])
    states2.num_computed_tokens.gpu[0] = 20
    batch = _fake_batch(["r1"], [8], [y0] + drafts, [20])
    graft.prepare_batch(batch, states2, padded_num_tokens=8)
    assert graft._req_committed_len["r1"] == 20
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)


def test_w8_8_p1_3_invalid_alpha_rejected(monkeypatch) -> None:
    """P1-3: `engram_alpha` = inf / nan / True are rejected (ValueError in
    serving routing; ignored -> 0.0 + warning in `add_request`)."""
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    from vllm import SamplingParams

    routing = serving_mod.BaseServing._apply_engram_model_routing
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")
    for bad in (float("inf"), float("nan"), True):
        sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": bad})
        engine_input: dict = {}
        with pytest.raises(ValueError):
            routing(None, "mistral-5-nano-engram", engine_input, sp)
        assert "cache_salt" not in engine_input

    # add_request ignores invalid alphas (treated as 0.0 -> untracked).
    graft = _make_lifecycle_graft()
    for bad in (float("inf"), float("nan"), True, False, -1.0):
        graft.add_request(
            "bad", SimpleNamespace(extra_args={"engram_alpha": bad}), [1000]
        )
        assert "bad" not in graft._req_alpha


def test_w8_8_p1_3_graft_flag_enables_explicit_alpha_salt(monkeypatch) -> None:
    """P1-3/P2: with `VLLM_MISTRAL5_ENGRAM_GRAFT=1` and
    `VLLM_MISTRAL5_ENGRAM_MODEL_NAMES=""`, an explicit
    `vllm_xargs={"engram_alpha": ...}` still gets the (per-alpha) salt;
    with BOTH knobs off it is a 100% no-op."""
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    from vllm import SamplingParams

    routing = serving_mod.BaseServing._apply_engram_model_routing
    for var in _ENGRAM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_GRAFT", "1")

    # Explicit alpha on a NON-engram alias with MODEL_NAMES="" -> salt.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 0.5})
    engine_input: dict = {}
    routing(None, "mistral-5-nano", engine_input, sp)
    assert engine_input["cache_salt"] == f"{ENGRAM_SALT}|a=0.5"
    assert sp.extra_args["engram_alpha"] == pytest.approx(0.5)

    # alpha == 1.0 uses the plain shared salt (no suffix).
    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 1.0})
    engine_input = {}
    routing(None, "mistral-5-nano", engine_input, sp)
    assert engine_input["cache_salt"] == ENGRAM_SALT

    # No explicit alpha + non-alias: flag alone does nothing.
    sp = SamplingParams(max_tokens=4)
    engine_input = {}
    routing(None, "mistral-5-nano", engine_input, sp)
    assert "cache_salt" not in engine_input
    assert sp.extra_args is None

    # BOTH knobs off: 100% no-op even with explicit alpha.
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_GRAFT", "0")
    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 0.5})
    engine_input = {}
    routing(None, "mistral-5-nano", engine_input, sp)
    assert "cache_salt" not in engine_input

    # GRAFT flag spellings all count.
    for flag in ("1", "true", "yes", "on", "TRUE"):
        monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_GRAFT", flag)
        sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 1.0})
        engine_input = {}
        routing(None, "mistral-5-nano", engine_input, sp)
        assert engine_input["cache_salt"] == ENGRAM_SALT


def test_w8_8_p2_tekken_missing_fails_loud(tmp_path) -> None:
    """P2: a missing / invalid tekken.json raises `FileNotFoundError`
    instead of silently constructing an empty id2b (nothing would ever
    fire)."""
    cfg = _cfg(tekken_path=str(tmp_path / "does_not_exist.json"))
    with pytest.raises(FileNotFoundError, match="tekken"):
        Mistral5EngramGraft(cfg, device="cpu", store=_FakeStore())
    # Also when no tekken path is configured at all.
    cfg = _cfg(tekken_path="")
    with pytest.raises(FileNotFoundError, match="tekken"):
        Mistral5EngramGraft(cfg, device="cpu", store=_FakeStore())


def test_w8_8_p2_serving_no_engram_graft_top_level_import() -> None:
    """P2: `serving.py` must NOT import `engram_graft` at top level
    (lossless / non-Mistral serving = zero extra import) and must inline
    the salt constant."""
    import inspect

    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    src = Path(inspect.getsourcefile(serving_mod)).read_text(encoding="utf-8")
    assert "from vllm.models.mistral.mistral5.nvidia.engram_graft" not in src
    assert "import engram_graft" not in src
    assert '__engram_l1_v3__' in src


@requires_tables
def test_w8_8_p2_store_init_failure_closes_fd(monkeypatch) -> None:
    """P2: a `Layer1EngramStore.__init__` failure after `os.open` must
    close the fd (no leak)."""
    import os as _os

    import vllm.models.mistral.mistral5.nvidia.engram_graft as eg_mod

    opened: list[int] = []
    real_open = _os.open

    def spy_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(eg_mod.os, "open", spy_open)

    def boom(*args, **kwargs):
        raise RuntimeError("corrupt safetensors header")

    monkeypatch.setattr(eg_mod.struct, "unpack", boom)
    tables_dir = Path(_TABLES).parent
    with pytest.raises(RuntimeError, match="corrupt safetensors header"):
        Layer1EngramStore(tables_dir, cache_rows=8, io_threads=2)
    fd = opened[-1]
    with pytest.raises(OSError):
        # EBADF proves the failure path closed the fd.
        _os.fstat(fd)


@requires_tables
def test_w8_8_p2_store_close_cleanup() -> None:
    """P2: `close()` clears the LRU cache, closes the fd, is idempotent,
    and the failure-safe `__init__` still produces a working store."""
    tables_dir = Path(_TABLES).parent
    store = Layer1EngramStore(
        tables_dir, cache_rows=8, io_threads=2, pin_scales=False
    )
    hids = store.hash_window(_PROMPT)
    out = np.zeros((1, 6144), dtype=np.float32)
    store.gather_batch_fp32([hids], out)
    assert len(store.cache) > 0
    fd = store.fd
    assert fd >= 0
    store.close()
    assert store.closed
    assert store.fd == -1
    assert len(store.cache) == 0
    with pytest.raises(OSError):
        os.fstat(fd)
    # Idempotent.
    store.close()


# ---------------------------------------------------------------------------
# 9. Track-2 Tier-1: pinned scales / Mode 2B+ gate / suffix-only groundwork
# ---------------------------------------------------------------------------
def _write_tiny_table(path: Path, n_rows: int) -> None:
    """Standalone engram table binary: `[n_rows x 256B]` FP8 weight rows
    at offset 0 followed by `[n_rows x 8B]` UE8M0 scale rows, with
    deterministic per-row byte patterns (scale codes 120..126 are valid
    UE8M0 exponents, never the 0/255 zero codes)."""
    w = bytearray()
    s = bytearray()
    for r in range(n_rows):
        w += bytes([(r * 7 + 3) % 256]) * _ROW_BYTES
        s += bytes([120 + (r % 7)]) * _SCALE_BYTES
    path.write_bytes(bytes(w) + bytes(s))


def _make_tiny_store(
    path: Path, n_rows: int, pin_scales: bool, cache_rows: int = 0
) -> Layer1EngramStore:
    """`Layer1EngramStore` built without `__init__` (no manifest /
    tokenizer I/O), pointed at a `_write_tiny_table` binary: single
    caller-thread fetches (`io_threads=1`, no pool) so pread counting is
    deterministic."""
    store = Layer1EngramStore.__new__(Layer1EngramStore)
    store.tables_dir = path.parent
    store.closed = False
    store.fd = os.open(str(path), os.O_RDONLY)
    store.w_off = 0
    store.s_off = n_rows * _ROW_BYTES
    store.n_rows = n_rows
    store.head_dim = _ROW_BYTES
    store.n_scales = _SCALE_BYTES
    store.cache = OrderedDict()
    store.cache_rows = cache_rows
    store.io_threads = 1
    store._pool = None
    store.e4_lut = _make_fp8_e4m3fn_lut()
    store.e8_lut = np.array(
        [
            0.0 if (u == 0 or u == 255) else math.ldexp(1.0, u - 127)
            for u in range(256)
        ],
        dtype=np.float32,
    )
    store._scales_ram = None
    if pin_scales:
        store._pin_scales_in_ram()
    return store


def test_w8_8_t1_config_tier1_knobs(monkeypatch) -> None:
    """Tier-1 env parsing: `VLLM_MISTRAL5_ENGRAM_PIN_SCALES` (default on),
    `VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY` (default off), and the 0|1|2
    `VLLM_MISTRAL5_ENGRAM_ALNUM_GATE` with legacy boolean spellings."""
    for var in _ENGRAM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    cfg = EngramGraftConfig.from_env(model_path=None)
    assert cfg.pin_scales is True
    assert cfg.suffix_only is False
    assert cfg.alnum_gate == 1

    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_PIN_SCALES", "0")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY", "1")
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_ALNUM_GATE", "2")
    cfg = EngramGraftConfig.from_env(model_path=None)
    assert cfg.pin_scales is False
    assert cfg.suffix_only is True
    assert cfg.alnum_gate == 2

    # Legacy boolean spellings + garbage fall back sanibly.
    for raw, want in (("true", 1), ("on", 1), ("false", 0), ("off", 0),
                      ("bogus", 1), ("", 1)):
        monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_ALNUM_GATE", raw)
        assert EngramGraftConfig.from_env(model_path=None).alnum_gate == want
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_PIN_SCALES", "false")
    assert EngramGraftConfig.from_env(model_path=None).pin_scales is False


def test_w8_8_t1_pin_scales_bit_exact_and_single_pread(tmp_path, monkeypatch) -> None:
    """`pin_scales=True` vs `pin_scales=False`: bit-exact identical
    dequantized vectors, exactly ONE 256-byte `os.pread` per row (ZERO
    8-byte scale preads) with scales pinned, 2x preads without, and
    256-byte (vs 264-byte) LRU rows."""
    import vllm.models.mistral.mistral5.nvidia.engram_graft as eg_mod

    n_rows = 40
    table = tmp_path / "tiny-L1.bin"
    _write_tiny_table(table, n_rows)
    store_pin = _make_tiny_store(table, n_rows, pin_scales=True)
    store_raw = _make_tiny_store(table, n_rows, pin_scales=False)
    store_pin_c = _make_tiny_store(table, n_rows, pin_scales=True, cache_rows=64)
    store_raw_c = _make_tiny_store(table, n_rows, pin_scales=False, cache_rows=64)
    try:
        # Pinned table == EXACT file bytes, flat `(n_rows, 8)` uint8.
        assert store_pin._scales_ram is not None
        assert store_pin._scales_ram.shape == (n_rows, 8)
        assert store_pin._scales_ram.dtype == np.uint8
        expect = np.frombuffer(
            table.read_bytes()[n_rows * _ROW_BYTES :], dtype=np.uint8
        ).reshape(n_rows, _SCALE_BYTES)
        assert np.array_equal(store_pin._scales_ram, expect)
        assert store_raw._scales_ram is None

        hids = tuple(range(3, 3 + 24))  # 24 valid row ids (< n_rows)
        out_pin = np.zeros((1, 6144), dtype=np.float32)
        out_raw = np.zeros((1, 6144), dtype=np.float32)

        counts: dict[int, int] = {}
        real_pread = eg_mod.os.pread

        def spy(fd: int, size: int, offset: int) -> bytes:
            counts[size] = counts.get(size, 0) + 1
            return real_pread(fd, size, offset)

        monkeypatch.setattr(eg_mod.os, "pread", spy)

        store_pin.gather_batch_fp32([hids], out_pin)
        pin_counts = dict(counts)
        counts.clear()
        store_raw.gather_batch_fp32([hids], out_raw)
        raw_counts = dict(counts)

        # Bit-exact identical dequantized vectors.
        assert np.abs(out_raw).max() > 0.0  # sanity: rows really decoded
        assert np.array_equal(out_pin, out_raw)
        # Pinned: exactly ONE 256B weight pread per row, ZERO 8B scale
        # preads. Unpinned: the old 2 preads per row.
        assert pin_counts == {_ROW_BYTES: 24}
        assert raw_counts == {_ROW_BYTES: 24, _SCALE_BYTES: 24}

        # LRU caching: pinned rows store 256 bytes (no scale copy),
        # unpinned rows still store the raw 264-byte w+s rows.
        out_pc = np.zeros((1, 6144), dtype=np.float32)
        out_rc = np.zeros((1, 6144), dtype=np.float32)
        counts.clear()
        store_pin_c.gather_batch_fp32([hids], out_pc)
        store_raw_c.gather_batch_fp32([hids], out_rc)
        assert np.array_equal(out_pc, out_raw)
        assert np.array_equal(out_rc, out_raw)
        assert len(next(iter(store_pin_c.cache.values()))) == _ROW_BYTES
        assert len(next(iter(store_raw_c.cache.values()))) == _ROW_BYTES + _SCALE_BYTES
        # Warm pinned LRU: zero preads, bit-exact again.
        counts.clear()
        out_pc2 = np.zeros((1, 6144), dtype=np.float32)
        store_pin_c.gather_batch_fp32([hids], out_pc2)
        assert counts == {}
        assert np.array_equal(out_pc2, out_raw)
    finally:
        store_pin.close()
        store_raw.close()
        store_pin_c.close()
        store_raw_c.close()


def test_w8_8_t1_pin_scales_close_releases_ram(tmp_path) -> None:
    """`close()` releases the pinned scale table cleanly (and stays
    idempotent); `pin_scales=False` never pins at all."""
    n_rows = 8
    table = tmp_path / "tiny-L1.bin"
    _write_tiny_table(table, n_rows)
    store = _make_tiny_store(table, n_rows, pin_scales=True)
    assert store._scales_ram is not None
    store.close()
    assert store._scales_ram is None
    store.close()  # idempotent
    store_off = _make_tiny_store(table, n_rows, pin_scales=False)
    try:
        assert store_off._scales_ram is None
    finally:
        store_off.close()


@requires_tables
def test_w8_8_t1_pin_scales_real_tables_bit_exact() -> None:
    """Production scenario: the real 384M-row Layer-1 table's
    `embed.weight_scale_inv` (2.86 GiB) pinned in host RAM gives
    bit-exact gathers vs the unpinned `os.pread` path."""
    tables_dir = Path(_TABLES).parent
    store_pin = Layer1EngramStore(
        tables_dir, cache_rows=8, io_threads=4, pin_scales=True
    )
    store_raw = Layer1EngramStore(
        tables_dir, cache_rows=8, io_threads=4, pin_scales=False
    )
    try:
        assert store_raw._scales_ram is None
        assert store_pin._scales_ram is not None
        assert store_pin._scales_ram.shape == (store_pin.n_rows, 8)
        hids = store_pin.hash_window(_PROMPT)
        out_pin = np.zeros((1, 6144), dtype=np.float32)
        out_raw = np.zeros((1, 6144), dtype=np.float32)
        store_pin.gather_batch_fp32([hids], out_pin)
        store_raw.gather_batch_fp32([hids], out_raw)
        assert np.array_equal(out_pin, out_raw)
    finally:
        store_pin.close()
        store_raw.close()


def test_w8_8_t1_alnum_gate_mode2() -> None:
    """Mode 2B+ (`mode=2`) blocks pure-digit triggers, the bare `/`
    attachment, and donor spans with < 2 alphanumeric tokens - while
    keeping `Answer:` / `objects.` / `std::` and multi-word entity spans
    alive. Mode 2B (`mode=1`, the default) is 100% unchanged."""
    # ---- Blocked by Mode 2B+ ----
    # Pure-digit current tokens (math scratchpads / line numbers).
    assert not passes_alnum_gate(b"123", "id 123", ["id", " ", "123"], mode=2)
    assert not passes_alnum_gate(b"45", "x = 45", ["x", " ", "=", " 45"], mode=2)
    # Bare `/` attachment (fractions, prose slashes).
    assert not passes_alnum_gate(b"/", "and/or", ["and", "/", "or", "/"], mode=2)
    assert not passes_alnum_gate(b"/", "3/4", ["3", "/", "4", "/"], mode=2)
    # Donor tail4 with < 2 alphanumeric tokens (boilerplate collisions),
    # even when the current token itself is alphanumeric.
    assert not passes_alnum_gate(b":", "x :", ["\n", " ", "(", "x"], mode=2)
    assert not passes_alnum_gate(b"Answer", "\nAnswer", ["\n", " ", "(", "x"], mode=2)
    # Single-alnum donor windows even at real attachment points: the SAME
    # construct fires once the donor span carries >= 2 alnum tokens.
    assert not passes_alnum_gate(b"::", "std::", ["(", "std", "::"], mode=2)
    assert not passes_alnum_gate(b"->", "ptr->", ["ptr", "->"], mode=2)

    # ---- Still allowed by Mode 2B+ ----
    # Attachment points preceded by an identifier in a >= 2-alnum span.
    assert passes_alnum_gate(
        b":", "...capital city of Kazakhstan?\nAnswer:",
        ["city", " of", "Answer", ":"],
        mode=2,
    )
    assert passes_alnum_gate(
        b".", "bpy.context.collection.objects.",
        ["collection", ".", "objects", "."],
        mode=2,
    )
    assert passes_alnum_gate(b"::", "using std::", ["using", "std", "::"], mode=2)
    assert passes_alnum_gate(b"->", "self ptr->", ["self", "ptr", "->"], mode=2)
    # Multi-word entity / API spans.
    assert passes_alnum_gate(b" Denali", "Mount Denali", ["Mount", " Denali"], mode=2)
    assert passes_alnum_gate(
        b"malloc_host", "sycl::malloc_host", ["::", "malloc", "_host"], mode=2
    )
    # min(2, len(tail4)) clamp: single-token donor windows need only one
    # alphanumeric token.
    assert passes_alnum_gate(b"x", "x", ["astana"], mode=2)
    # Alphanumeric mixed tokens (not pure digits) still pass.
    assert passes_alnum_gate(b"3D", "3D", ["a", "b", "3D"], mode=2)

    # ---- Mode 2B (default / mode=1) is 100% backward compatible ----
    assert passes_alnum_gate(b"123", "id 123", ["id", " ", "123"])
    assert passes_alnum_gate(b"123", "id 123", ["id", " ", "123"], mode=1)
    assert passes_alnum_gate(b"/", "a/", ["a", "/"], mode=1)
    assert passes_alnum_gate(b"Answer", "\nAnswer", ["\n", " ", "(", "x"], mode=1)
    assert passes_alnum_gate(b"::", "std::", ["std", "::"], mode=1)


def test_w8_8_t1_alnum_gate_mode2_prepare_batch() -> None:
    """End-to-end wiring: `cfg.alnum_gate == 2` suppresses exactly the
    rows Mode 2B would still arm (pure-digit `123` token, bare `/` with
    alphanumeric prefix) on identical batches."""
    id2b = dict(_synthetic_id2b())
    id2b[1100] = b"123"
    id2b[1101] = b"/"
    id2b[1102] = b":"
    # positions: 0'a' 1' ' 2"123" 3'd' 4':' 5'g' 6'/'
    prompt_ids = [
        _enc("a")[0],
        _enc(" ")[0],
        1100,
        _enc("d")[0],
        1102,
        _enc("g")[0],
        1101,
    ]
    assert len(prompt_ids) == 7

    armed: dict[int, list[bool]] = {}
    for gate in (1, 2):
        graft = _make_graft(alnum_gate=gate)
        graft.id2b = id2b
        graft.add_request(f"r{gate}", _sp(), prompt_ids)
        batch = _fake_batch([f"r{gate}"], [7], list(prompt_ids), [0])
        graft.prepare_batch(batch, _fake_req_states([7]), padded_num_tokens=7)
        armed[gate] = [bool(v > 0.0) for v in graft._va_cpu[:7]]

    # Mode 2B: digits and `/` fire (alnum chars / attachment point).
    assert armed[1] == [True, False, True, True, True, True, True]
    # Mode 2B+: ONLY the pure-digit token and the bare `/` are silenced.
    assert armed[2] == [True, False, False, True, True, True, False]


def test_w8_8_t1_suffix_start_pos_prefill_gating() -> None:
    """`engram_suffix_start_pos=10`: positions 0..9 stay bit-exact lossless
    (`valid_alpha == 0.0`, ZERO store hash/gather lookups) while the bridge
    still advances through every token; positions 10+ score on the exact
    full-context bridge window and fire normally."""
    graft = _make_lifecycle_graft()
    prompt_ids = _enc("abcdefghijklmnop")  # 16 single-char tokens
    assert len(prompt_ids) == 16
    sp = SimpleNamespace(
        extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": 10}
    )
    graft.add_request("r1", sp, prompt_ids)
    assert graft._req_suffix_start["r1"] == 10

    batch = _fake_batch(["r1"], [16], list(prompt_ids), [0])
    graft.prepare_batch(batch, _fake_req_states([16]), padded_num_tokens=16)

    fake = graft.store
    assert np.all(graft._va_cpu[:10] == 0.0)  # positions 0..9 lossless
    assert np.all(graft._va_cpu[10:16] > 0.0)  # positions 10..15 fire
    # ZERO store lookups for positions 0..9; positions 10..15 hashed on
    # the EXACT full-context bridge windows (not truncated suffixes).
    assert fake.hash_calls == [
        "abcdefghijk",  # position 10: bytes of tokens 0..10
        "abcdefghijkl",
        "abcdefghijklm",
        "abcdefghijklmn",
        "abcdefghijklmno",
        "abcdefghijklmnop",
    ]
    staged = fake.gather_calls[-1]
    assert all(h is None for h in staged[:10])  # no rows fetched for 0..9
    assert all(h is not None for h in staged[10:])
    # The bridge advanced through EVERY token (trailing 256B context).
    assert graft._req_committed_len["r1"] == 16
    gt = _ground_truth_bridge(prompt_ids, graft.id2b)
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)

    # Decode round after the suffix-gated prefill: exact committed bridge
    # (16 tokens), drafts score from that exact context.
    y0 = _enc("z")[0]
    states = _FakeAsyncReqStates(rows=1, width=64, prompt_lens=[16])
    states.seed_tokens(0, prompt_ids + [y0])
    states.num_computed_tokens.gpu[0] = 16
    drafts = [_enc(ch)[0] for ch in "qrstuvwx"]
    batch = _fake_batch(["r1"], [8], [y0] + drafts, [16])
    graft.prepare_batch(batch, states, padded_num_tokens=8)
    assert graft._req_committed_len["r1"] == 16
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)
    assert np.all(graft._va_cpu[:8] > 0.0)

    # Lifecycle cleanup covers the suffix-start dict too.
    graft.finish_requests(["r1"])
    assert "r1" not in graft._req_suffix_start


def test_w8_8_t1_suffix_start_pos_default_and_beyond_prompt() -> None:
    """`engram_suffix_start_pos` absent / 0 / beyond the prompt: 0 is 100%
    identical to today (every position scored); a start beyond the prompt
    keeps the entire prefill lossless with zero store lookups while the
    bridge still advances exactly."""
    prompt_ids = _enc("abcdefgh")  # 8 tokens

    # Default (absent) and explicit 0: identical to today.
    for extra in (
        {"engram_alpha": 1.0},
        {"engram_alpha": 1.0, "engram_suffix_start_pos": 0},
    ):
        graft = _make_lifecycle_graft()
        graft.add_request("r1", SimpleNamespace(extra_args=extra), prompt_ids)
        assert graft._req_suffix_start["r1"] == 0
        batch = _fake_batch(["r1"], [8], list(prompt_ids), [0])
        graft.prepare_batch(batch, _fake_req_states([8]), padded_num_tokens=8)
        assert np.all(graft._va_cpu[:8] > 0.0)
        assert len(graft.store.hash_calls) == 8

    # Start beyond the prompt: all rows lossless, zero lookups, bridge
    # still exact. P1-5: with ZERO staged rows the store gather is
    # skipped entirely (no `[None] * 8` call anymore).
    graft = _make_lifecycle_graft()
    graft.add_request(
        "r2",
        SimpleNamespace(
            extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": 100}
        ),
        prompt_ids,
    )
    batch = _fake_batch(["r2"], [8], list(prompt_ids), [0])
    graft.prepare_batch(batch, _fake_req_states([8]), padded_num_tokens=8)
    assert np.all(graft._va_cpu[:8] == 0.0)
    assert graft.store.hash_calls == []
    assert graft.store.gather_calls == []


def test_w8_8_t1_suffix_start_pos_parsing() -> None:
    """`engram_suffix_start_pos` parsing: ints pass through, numeric
    strings coerce, and invalid / negative values fall back to 0."""
    graft = _make_lifecycle_graft()
    for raw, want in ((10, 10), ("12", 12), (0, 0), (-5, 0), ("bogus", 0),
                      (None, 0), (1.9, 1)):
        graft.add_request(
            "r1",
            SimpleNamespace(
                extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": raw}
            ),
            [1000],
        )
        assert graft._req_suffix_start["r1"] == want
    # No extra_args at all -> 0.
    graft.add_request("r1", SimpleNamespace(extra_args=None), [1000])
    assert "r1" not in graft._req_suffix_start


# ---------------------------------------------------------------------------
# 10. AGY Wave-1 pre-commit review regressions (P1-1..P1-5, P2-2..P2-5)
# ---------------------------------------------------------------------------
def test_w8_8_p1_1_serving_suffix_start_salt_isolation(monkeypatch) -> None:
    """P1-1: a valid `engram_suffix_start_pos > 0` appends an isolated
    `|s=<pos>` suffix to the Engram `cache_salt` tag (mirroring
    `|a=<alpha>`) so suffix-only and full-graft requests can NEVER
    cross-contaminate prefix KV; invalid values (bool / non-finite /
    negative / garbage) parse to 0 and never alter the salt."""
    serving_mod = pytest.importorskip("vllm.entrypoints.serve.engine.serving")
    from vllm import SamplingParams

    routing = serving_mod.BaseServing._apply_engram_model_routing
    monkeypatch.setenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "mistral-5-nano-engram")

    # Suffix-only request at the DEFAULT alpha: `|s=1000` isolates it from
    # the plain shared full-graft salt.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_suffix_start_pos": 1000})
    engine_input: dict = {}
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == f"{ENGRAM_SALT}|s=1000"

    # Composed with a custom alpha AND an existing prefix salt.
    sp = SamplingParams(
        max_tokens=4,
        extra_args={"engram_alpha": 0.5, "engram_suffix_start_pos": 1000},
    )
    engine_input = {"cache_salt": "__fw_base__"}
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == f"__fw_base__|{ENGRAM_SALT}|a=0.5|s=1000"

    # A different suffix position gets a DIFFERENT (still isolated) salt.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_suffix_start_pos": 7})
    engine_input = {}
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == f"{ENGRAM_SALT}|s=7"

    # Invalid suffix values fall back to 0 -> the plain full-graft salt.
    for bad in (True, False, -3, "bogus", None, float("inf"), float("nan")):
        sp = SamplingParams(
            max_tokens=4,
            extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": bad},
        )
        engine_input = {}
        routing(None, "mistral-5-nano-engram", engine_input, sp)
        assert engine_input["cache_salt"] == ENGRAM_SALT

    # No suffix key at all: unchanged shared full-graft salt.
    sp = SamplingParams(max_tokens=4, extra_args={"engram_alpha": 1.0})
    engine_input = {}
    routing(None, "mistral-5-nano-engram", engine_input, sp)
    assert engine_input["cache_salt"] == ENGRAM_SALT

    # Serving-side parser mirrors the graft-side safety (P1-4).
    assert serving_mod._parse_suffix_start(float("inf")) == 0
    assert serving_mod._parse_suffix_start(True) == 0
    assert serving_mod._parse_suffix_start(1000) == 1000


def test_w8_8_p1_2_p1_3_alnum_gate_ws_digits_bytelevel() -> None:
    """P1-2: whitespace-prefixed pure-digit triggers (`b\" 45\"`) are now
    blocked in Mode 2B+ (`.isdigit()` alone misses them). P1-3: DeepSeek
    ByteLevel whitespace markers (`Ġ` U+0120 / `Ċ` U+010A / `ĉ` U+0109)
    are `.isalnum() == True` for Python but carry NO alphanumeric content:
    a `[\"Ċ\", \"Ġ\", \"Ġ(\", \"x\"]` donor tail (1 real alnum token) fails
    the >= 2-token Mode 2B+ gate, and marker-only spans fail Mode 2B too."""
    # --- P1-2: whitespace-prefixed digits blocked in Mode 2B+ only. ---
    assert not passes_alnum_gate(b" 45", "x 45", ["x", " ", "=", " 45"], mode=2)
    assert not passes_alnum_gate(b" 123", "a 123", ["a", " ", " 123"], mode=2)
    # Bare digits remain blocked (pre-P1-2 behavior preserved).
    assert not passes_alnum_gate(b"45", "x 45", ["x", " ", " 45"], mode=2)
    # Mode 2B (default) is 100% unchanged: " 45" contains alnum -> fires.
    assert passes_alnum_gate(b" 45", "x 45", ["x", " ", "=", " 45"], mode=1)

    # --- P1-3: ByteLevel markers are NOT alphanumeric donor content. ---
    tail4 = ["Ċ", "Ġ", "Ġ(", "x"]
    # Mode 2B+: only "x" is a REAL alnum token -> 1 < min(2, 4) -> blocked.
    assert not passes_alnum_gate(b"Answer", "\nAnswer", tail4, mode=2)
    # Mode 2B: the single "x" satisfies the >= 1-alnum-token requirement.
    assert passes_alnum_gate(b"Answer", "\nAnswer", tail4, mode=1)
    # Marker-only spans (zero real alnum) now fail BOTH modes: without the
    # P1-3 fix `Ġ` / `Ċ` counted as alphanumeric and slipped through.
    ws_only = ["Ċ", "Ġ", "Ġ(", "Ġ)"]
    assert not passes_alnum_gate(b"Answer", "\nAnswer", ws_only, mode=2)
    assert not passes_alnum_gate(b"Answer", "\nAnswer", ws_only, mode=1)
    # The markers no longer rescue attachment points either (the `Ġ`
    # "preceding char" in real windows is checked on win_text, unaffected).
    assert not passes_alnum_gate(b":", "ĠĊĠ(", ws_only, mode=1)
    # Python sanity: the markers really are `.isalnum() == True` (the bug),
    # and real alnum donor tokens still pass both gates.
    assert all(ch.isalnum() for ch in "ĠĊĉ")
    assert passes_alnum_gate(b"::", "std::", ["std", "::"], mode=1)
    assert passes_alnum_gate(b"::", "using std::", ["using", "std", "::"], mode=2)


def test_w8_8_p1_4_suffix_start_parse_safety() -> None:
    """P1-4: `_parse_suffix_start` rejects bools BEFORE `int()` (a bool is
    not a position) and absorbs non-finite floats (`int(inf)` raises
    `OverflowError`, `nan` -> `ValueError`) into the `0` fallback."""
    assert _parse_suffix_start(float("inf")) == 0
    assert _parse_suffix_start(float("-inf")) == 0
    assert _parse_suffix_start(float("nan")) == 0
    assert _parse_suffix_start(True) == 0
    assert _parse_suffix_start(False) == 0
    # Regular values are 100% unchanged (regression guard).
    assert _parse_suffix_start(1000) == 1000
    assert _parse_suffix_start("64") == 64
    assert _parse_suffix_start(2.9) == 2
    assert _parse_suffix_start(0) == 0
    assert _parse_suffix_start(-5) == 0
    assert _parse_suffix_start("bogus") == 0
    assert _parse_suffix_start(None) == 0

    # add_request wiring: a bool can no longer arm a bogus 1-token window.
    graft = _make_lifecycle_graft()
    graft.add_request(
        "r1",
        SimpleNamespace(
            extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": True}
        ),
        [1000],
    )
    assert graft._req_suffix_start["r1"] == 0


def test_w8_8_p1_5_suppressed_eager_prefill_zero_work() -> None:
    """P1-5: a 100%-suppressed eager prefill chunk (every position below
    `engram_suffix_start_pos`) leaves `_prefill_active == False`, makes
    ZERO store hashes / gathers, and `apply_after_layer0` is a bit-exact
    identity (same tensor object). A partially-scored chunk re-arms the
    eager path with the P0-1 alpha-buffer cleanup intact."""
    graft = _make_lifecycle_graft(max_graph_tokens=8, prefill_chunk_tokens=64)
    fake = graft.store
    prompt_ids = _enc("abcdefghijklmnopqrst")  # 20 tokens > max_graph_tokens
    graft.add_request(
        "r1",
        SimpleNamespace(
            extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": 10_000}
        ),
        prompt_ids,
    )
    batch = _fake_batch(["r1"], [20], list(prompt_ids), [0])
    graft.prepare_batch(batch, _fake_req_states([20]), padded_num_tokens=20)
    assert not graft._prefill_active
    assert fake.hash_calls == []
    assert fake.gather_calls == []  # P1-5: ZERO wasted H2D / GEMMs
    torch.manual_seed(0)
    residual = torch.randn(20, 9216, dtype=torch.float32)
    assert graft.apply_after_layer0(residual) is residual

    # A partially-scored chunk (suffix_start=10) re-arms the eager path.
    graft.add_request(
        "r1",
        SimpleNamespace(
            extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": 10}
        ),
        prompt_ids,
    )
    fake.hash_calls.clear()
    fake.gather_calls.clear()
    batch = _fake_batch(["r1"], [20], list(prompt_ids), [0])
    graft.prepare_batch(batch, _fake_req_states([20]), padded_num_tokens=20)
    assert graft._prefill_active
    assert len(fake.gather_calls) == 1
    assert all(h is None for h in fake.gather_calls[0][:10])
    assert all(h is not None for h in fake.gather_calls[0][10:])
    assert np.all(graft._prefill_va_cpu[:10] == 0.0)
    assert np.all(graft._prefill_va_cpu[10:20] > 0.0)
    out = graft.apply_after_layer0(residual)
    assert out.data_ptr() != residual.data_ptr()  # fresh out-of-place copy


def test_w8_8_p2_5_suffix_start_clamped_to_prompt_len() -> None:
    """P2-5: `suffix_start` is clamped to `prompt_len` (from
    `req_states.prompt_len.np`) during `prepare_batch`, so a preemption-
    resume prefill (`prefill_len = prompt_len + generated`) NEVER
    suppresses already-generated output tokens."""
    graft = _make_lifecycle_graft()
    prompt12 = _enc("abcdefghijkl")
    gen8 = _enc("mnopqrst")
    full20 = prompt12 + gen8
    assert len(full20) == 20
    sp = SimpleNamespace(
        extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": 15}
    )
    graft.add_request("r1", sp, full20)  # resume mirror: prefill_len == 20
    assert graft._req_suffix_start["r1"] == 15

    # Helper level: > prompt_len clamps; inside-prompt / disabled /
    # no-source values pass through unchanged.
    states = SimpleNamespace(
        prompt_len=SimpleNamespace(np=np.asarray([12], dtype=np.int64))
    )
    assert graft._clamp_suffix_start(states, 0, 15) == 12
    assert graft._clamp_suffix_start(states, 0, 5) == 5
    assert graft._clamp_suffix_start(states, 0, 0) == 0
    assert graft._clamp_suffix_start(SimpleNamespace(), 0, 15) == 15

    # End-to-end resume prefill: prompt rows 0..11 suppressed, generated
    # output tokens 12..19 all SCORE.
    batch = _fake_batch(["r1"], [20], list(full20), [0])
    graft.prepare_batch(batch, states, padded_num_tokens=20)
    assert np.all(graft._va_cpu[:12] == 0.0)
    assert np.all(graft._va_cpu[12:20] > 0.0)
    assert graft._req_committed_len["r1"] == 20
    gt = _ground_truth_bridge(full20, graft.id2b)
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)

    # Without a prompt_len source (minimal doubles): unclamped, i.e. 100%
    # identical to today (start=15 beyond the 8-token prompt: all lossless).
    graft.add_request("r2", sp, _enc("abcdefgh"))
    graft.store.gather_calls.clear()
    batch = _fake_batch(["r2"], [8], list(_enc("abcdefgh")), [0])
    graft.prepare_batch(batch, _fake_req_states([8]), padded_num_tokens=8)
    assert np.all(graft._va_cpu[:8] == 0.0)
    assert graft.store.gather_calls == []  # P1-5: nothing staged


def test_w8_8_p2_5_suffix_start_chunked_prefix_hit() -> None:
    """(e) Suffix-only groundwork across CHUNKED prefill with a prefix-
    cache hit: the rebuilt bridge self-heals from the trailing window and
    exactly the positions >= `engram_suffix_start_pos` fire, on exact
    full-context bridge windows, across both chunks."""
    graft = _make_lifecycle_graft()
    fake = graft.store
    prompt_ids = _enc("abcdefghijklmnop")  # 16 single-char tokens
    sp = SimpleNamespace(
        extra_args={"engram_alpha": 1.0, "engram_suffix_start_pos": 12}
    )
    graft.add_request("r1", sp, prompt_ids)
    assert graft._req_suffix_start["r1"] == 12

    # Prefix-cache hit chunk 1: num_computed=10 -> tokens 10..12; the
    # bridge rebuilds from tokens [0:10], 10/11 suppressed, 12 fires.
    batch = _fake_batch(["r1"], [3], list(prompt_ids[10:13]), [10])
    graft.prepare_batch(batch, _fake_req_states([16]), padded_num_tokens=3)
    assert np.all(graft._va_cpu[:3] == np.asarray([0.0, 0.0, 1.0]))
    assert fake.hash_calls == ["abcdefghijklm"]  # exact 13-char window
    assert graft._req_committed_len["r1"] == 13

    # Chunk 2 (num_computed=13): tokens 13..15 all >= suffix start.
    batch = _fake_batch(["r1"], [3], list(prompt_ids[13:16]), [13])
    graft.prepare_batch(batch, _fake_req_states([16]), padded_num_tokens=3)
    assert np.all(graft._va_cpu[:3] > 0.0)
    assert fake.hash_calls == [
        "abcdefghijklm",
        "abcdefghijklmn",
        "abcdefghijklmno",
        "abcdefghijklmnop",
    ]
    assert graft._req_committed_len["r1"] == 16
    gt = _ground_truth_bridge(prompt_ids, graft.id2b)
    assert _bridge_bytes(graft._req_bridge["r1"]) == _bridge_bytes(gt)
    # Two gather calls: exactly 1 staged row in chunk 1, 3 in chunk 2.
    assert [sum(h is not None for h in g) for g in fake.gather_calls] == [1, 3]


def _write_mini_engram_tables(
    tables_dir: Path,
    n_rows: int = 40,
    scale_shape_rows: int | None = None,
    scale_data_rows: int | None = None,
) -> int:
    """CPU-only production-shaped `Layer1EngramStore` directory: a real
    safetensors-format mini table (`embed.weight` `[n_rows, 256]` U8 +
    `embed.weight_scale_inv` `[scale_shape_rows, 8]` U8), an
    `engram-L1.json` manifest and a real WordLevel donor `tokenizer.json`,
    so `Layer1EngramStore.__init__` runs end-to-end (manifest -> donor
    tokenizer -> fd -> header parse -> P2-2 geometry asserts ->
    `_pin_scales_in_ram`) without the 2.86 GiB production table.
    `scale_shape_rows` / `scale_data_rows` let tests corrupt ONLY the
    header shape vs the actual scale payload span (P2-2). Returns the
    absolute file offset of the scales slice."""
    scale_shape_rows = n_rows if scale_shape_rows is None else scale_shape_rows
    scale_data_rows = scale_shape_rows if scale_data_rows is None else scale_data_rows
    tables_dir.mkdir(parents=True, exist_ok=True)
    w = bytearray()
    s = bytearray()
    for r in range(n_rows):
        w += bytes([(r * 7 + 3) % 256]) * _ROW_BYTES
    for r in range(scale_data_rows):
        s += bytes([120 + (r % 7)]) * _SCALE_BYTES
    header = {
        "embed.weight": {
            "dtype": "U8",
            "shape": [n_rows, _ROW_BYTES],
            "data_offsets": [0, n_rows * _ROW_BYTES],
        },
        "embed.weight_scale_inv": {
            "dtype": "U8",
            "shape": [scale_shape_rows, _SCALE_BYTES],
            "data_offsets": [
                n_rows * _ROW_BYTES,
                n_rows * _ROW_BYTES + scale_data_rows * _SCALE_BYTES,
            ],
        },
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    table = tables_dir / "engram-tables" / "engram-L1.safetensors"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_bytes(
        len(hdr_bytes).to_bytes(8, "little") + hdr_bytes + bytes(w) + bytes(s)
    )
    manifest = {
        "pad_id": 0,
        "primes": [1] * 24,  # offsets 0..24 <= n_rows
        "multipliers": [1, 2, 3, 4],
        "token_map": [0],
    }
    (tables_dir / "engram-L1.json").write_text(json.dumps(manifest))
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    donor = Tokenizer(WordLevel(vocab={"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
    donor.save(str(tables_dir / "tokenizer.json"))
    return 8 + len(hdr_bytes) + n_rows * _ROW_BYTES


def _spy_open_fd(monkeypatch, eg_mod) -> int:
    """Return (via closure list) the LAST fd opened through `eg_mod.os.open`
    so failure-path tests can prove `close()` ran (EBADF on fstat)."""
    opened: list[int] = []
    real_open = os.open

    def spy_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(eg_mod.os, "open", spy_open)
    return opened  # type: ignore[return-value]


def test_w8_8_p2_2_pin_scales_geometry_asserts(tmp_path, monkeypatch) -> None:
    """P2-2: `Layer1EngramStore.__init__` asserts the scales slice geometry
    against the weight table BEFORE pinning - a mismatched header shape or
    a short scale payload span raises (and the `__init__` failure path
    closes the fd instead of leaking it)."""
    import vllm.models.mistral.mistral5.nvidia.engram_graft as eg_mod

    opened = _spy_open_fd(monkeypatch, eg_mod)

    # Case 1: header scale shape[0] != weight rows.
    tables_dir = tmp_path / "shape-mismatch"
    _write_mini_engram_tables(tables_dir, n_rows=40, scale_shape_rows=32)
    with pytest.raises(AssertionError, match="scale rows 32 != weight rows 40"):
        Layer1EngramStore(tables_dir, cache_rows=8, io_threads=2, pin_scales=True)
    with pytest.raises(OSError):
        os.fstat(opened[-1])  # EBADF: __init__ failure closed the fd

    # Case 2: shape matches but the scale payload span is short (39 rows
    # of scale bytes behind a [40, 8] header).
    tables_dir = tmp_path / "span-mismatch"
    _write_mini_engram_tables(tables_dir, n_rows=40, scale_data_rows=39)
    with pytest.raises(AssertionError, match="scale span 312 bytes != 320"):
        Layer1EngramStore(tables_dir, cache_rows=8, io_threads=2, pin_scales=True)
    with pytest.raises(OSError):
        os.fstat(opened[-1])

    # Sanity: a well-formed mini table passes both asserts and pins.
    tables_dir = tmp_path / "well-formed"
    _write_mini_engram_tables(tables_dir, n_rows=40)
    store = Layer1EngramStore(tables_dir, cache_rows=8, io_threads=2, pin_scales=True)
    try:
        assert store._scales_ram is not None
        assert store._scales_ram.shape == (40, _SCALE_BYTES)
    finally:
        store.close()


def test_w8_8_p2_pin_scales_short_read_eof_cleanup(tmp_path, monkeypatch) -> None:
    """(f) A short read / EOF inside the scales slice during
    `_pin_scales_in_ram` raises `OSError` from `_pread_exact` and the
    `__init__` failure path runs the full `close()` cleanup (fd closed,
    pool shut down, atexit ref released) - never a silently truncated
    pinned table."""
    import vllm.models.mistral.mistral5.nvidia.engram_graft as eg_mod

    opened = _spy_open_fd(monkeypatch, eg_mod)
    tables_dir = tmp_path / "mini"
    n_rows = 40
    s_start = _write_mini_engram_tables(tables_dir, n_rows=n_rows)
    real_pread = os.pread

    def eof_pread(fd: int, size: int, offset: int) -> bytes:
        if offset >= s_start:
            return b""  # simulated EOF inside the scales slice
        return real_pread(fd, size, offset)

    monkeypatch.setattr(eg_mod.os, "pread", eof_pread)
    with pytest.raises(OSError, match="Short preread"):
        Layer1EngramStore(tables_dir, cache_rows=8, io_threads=2, pin_scales=True)
    with pytest.raises(OSError):
        os.fstat(opened[-1])  # EBADF: __init__ failure closed the fd


def test_w8_8_pin_scales_io_threads4_batched_pool(tmp_path, monkeypatch) -> None:
    """(g) `pin_scales=True` with `io_threads=4`: the batched
    `ThreadPoolExecutor` fan-out path dequantizes bit-exactly vs the
    unpinned store, with exactly ONE 256B weight pread per row and ZERO
    8B scale preads."""
    import vllm.models.mistral.mistral5.nvidia.engram_graft as eg_mod

    tables_dir = tmp_path / "mini"
    _write_mini_engram_tables(tables_dir, n_rows=40)
    store_pin = Layer1EngramStore(
        tables_dir, cache_rows=8, io_threads=4, pin_scales=True
    )
    store_raw = Layer1EngramStore(
        tables_dir, cache_rows=8, io_threads=4, pin_scales=False
    )
    try:
        assert store_pin._pool is not None
        assert store_raw._pool is not None
        assert store_pin._scales_ram is not None
        assert store_raw._scales_ram is None

        hids = tuple(range(16, 40))  # 24 valid row ids (fan-out chunks)
        out_pin = np.zeros((1, 6144), dtype=np.float32)
        out_raw = np.zeros((1, 6144), dtype=np.float32)

        counts: dict[int, int] = {}
        real_pread = os.pread

        def spy(fd: int, size: int, offset: int) -> bytes:
            counts[size] = counts.get(size, 0) + 1
            return real_pread(fd, size, offset)

        monkeypatch.setattr(eg_mod.os, "pread", spy)
        store_pin.gather_batch_fp32([hids], out_pin)
        pin_counts = dict(counts)
        counts.clear()
        store_raw.gather_batch_fp32([hids], out_raw)
        raw_counts = dict(counts)

        assert np.abs(out_raw).max() > 0.0  # sanity: rows really decoded
        assert np.array_equal(out_pin, out_raw)  # bit-exact vs unpinned
        assert pin_counts == {_ROW_BYTES: 24}  # ONE weight pread per row
        assert raw_counts == {_ROW_BYTES: 24, _SCALE_BYTES: 24}
    finally:
        store_pin.close()
        store_raw.close()
