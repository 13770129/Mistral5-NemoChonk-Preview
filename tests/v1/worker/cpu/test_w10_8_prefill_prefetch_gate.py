# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for W10-8 full-saturation prefill prefetch token threshold."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
    HummingExpertCache,
)


def _make_stub_cache(
    *,
    enabled: bool = True,
    min_tokens: int = 10240,
    num_layers: int = 28,
    active_slots: int = 4928,
    has_vault: bool = True,
) -> SimpleNamespace:
    stub = SimpleNamespace(
        _prefill_prefetch_enabled=enabled,
        _prefill_prefetch_min_tokens=min_tokens,
        num_layers=num_layers,
        active_slots=active_slots,
        _remote_vault=object() if has_vault else None,
        _sync_pending_prefetch=MagicMock(),
    )
    return stub


@pytest.mark.parametrize(
    ("env_val", "expected"),
    [
        (None, 10240),
        ("10240", 10240),
        ("12288", 12288),
        ("512", 1024),
        ("0", 1024),
        ("-100", 1024),
        ("not-an-int", 10240),
        ("", 10240),
    ],
)
def test_parse_prefill_prefetch_min_tokens(
    monkeypatch: pytest.MonkeyPatch, env_val: str | None, expected: int
):
    if env_val is None:
        monkeypatch.delenv("VLLM_HUMMING_PREFILL_PREFETCH_MIN_TOKENS", raising=False)
    else:
        monkeypatch.setenv("VLLM_HUMMING_PREFILL_PREFETCH_MIN_TOKENS", env_val)
    assert HummingExpertCache._parse_prefill_prefetch_min_tokens() == expected


@pytest.mark.parametrize("num_tokens", [1, 1029, 2048, 4598, 7182, 10239])
def test_prefetch_skipped_below_min_tokens(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
):
    """Short/medium prefills (<10240 tokens) must skip blind non-vault prefetch."""
    monkeypatch.setattr("torch.cuda.is_current_stream_capturing", lambda: False)
    stub = _make_stub_cache(enabled=True, min_tokens=10240)
    HummingExpertCache.maybe_prefetch_next_layer(
        stub, layer_idx=0, num_tokens=num_tokens
    )
    stub._sync_pending_prefetch.assert_not_called()


def test_prefetch_skipped_on_last_layer_or_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("torch.cuda.is_current_stream_capturing", lambda: False)
    # Disabled
    stub_off = _make_stub_cache(enabled=False, min_tokens=10240)
    HummingExpertCache.maybe_prefetch_next_layer(
        stub_off, layer_idx=0, num_tokens=14505
    )
    stub_off._sync_pending_prefetch.assert_not_called()

    # Last layer
    stub_last = _make_stub_cache(enabled=True, min_tokens=10240, num_layers=28)
    HummingExpertCache.maybe_prefetch_next_layer(
        stub_last, layer_idx=27, num_tokens=14505
    )
    stub_last._sync_pending_prefetch.assert_not_called()

    # Active slots below guard
    stub_low = _make_stub_cache(enabled=True, min_tokens=10240, active_slots=512)
    HummingExpertCache.maybe_prefetch_next_layer(
        stub_low, layer_idx=0, num_tokens=14505
    )
    stub_low._sync_pending_prefetch.assert_not_called()

    # Stream capturing
    monkeypatch.setattr("torch.cuda.is_current_stream_capturing", lambda: True)
    stub_cap = _make_stub_cache(enabled=True, min_tokens=10240)
    HummingExpertCache.maybe_prefetch_next_layer(
        stub_cap, layer_idx=0, num_tokens=14505
    )
    stub_cap._sync_pending_prefetch.assert_not_called()


@pytest.mark.parametrize("num_tokens", [10240, 14505])
def test_prefetch_triggers_at_or_above_min_tokens(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
):
    """Full-saturation chunks (>=10240 tokens) enter the async prefetch path."""
    monkeypatch.setattr("torch.cuda.is_current_stream_capturing", lambda: False)
    sentinel = RuntimeError("reached_sync_pending_prefetch")
    stub = _make_stub_cache(enabled=True, min_tokens=10240)
    stub._sync_pending_prefetch.side_effect = sentinel
    with pytest.raises(RuntimeError, match="reached_sync_pending_prefetch"):
        HummingExpertCache.maybe_prefetch_next_layer(
            stub, layer_idx=0, num_tokens=num_tokens
        )
    stub._sync_pending_prefetch.assert_called_once()
