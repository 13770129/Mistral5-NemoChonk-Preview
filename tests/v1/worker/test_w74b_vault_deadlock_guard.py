# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for W7-4B vault-watcher boot spin-hang deadlock guard."""

from __future__ import annotations

import types

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
    HummingExpertCache,
)


class _FakeEvent:
    def __init__(self, polls_until_ready: int = 3) -> None:
        self.recorded_streams: list[object] = []
        self.query_calls = 0
        self._polls_until_ready = polls_until_ready

    def record(self, stream: object) -> None:
        self.recorded_streams.append(stream)

    def query(self) -> bool:
        self.query_calls += 1
        return self.query_calls >= self._polls_until_ready


def _make_stub_cache(
    *,
    has_vault: bool = True,
    eager_drain: bool = True,
    polls_until_ready: int = 3,
) -> tuple[HummingExpertCache, _FakeEvent, list[tuple]]:
    cache = object.__new__(HummingExpertCache)
    joins: list[tuple] = []

    class _FakeCpuMoe:
        max_promote = 0

        def join(self, output, num_tokens, **kwargs):
            joins.append((output, num_tokens, kwargs))

    ev = _FakeEvent(polls_until_ready=polls_until_ready)
    cache.device = torch.device("cpu")
    cache.num_layers = 28
    cache._cpu_moe = _FakeCpuMoe()
    cache._remote_vault = (
        types.SimpleNamespace(vault_dev_seq="seq", vmb_dev0=1234)
        if has_vault
        else None
    )
    cache._async_promo_enabled = False
    cache._defer_promo_join = False
    cache._oracle = None
    cache._eager_vault_ev = ev
    cache._vault_eager_drain = eager_drain
    return cache, ev, joins


def test_eager_mode_polls_event_without_blocking_sync(monkeypatch) -> None:
    cache, ev, joins = _make_stub_cache(
        has_vault=True, eager_drain=True, polls_until_ready=3
    )
    stream_sentinel = object()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: stream_sentinel)
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "is_active", staticmethod(lambda: False)
    )

    def _boom_sync(*_a, **_kw):
        raise AssertionError("Blocking cuda.synchronize must not be called")

    monkeypatch.setattr(torch.cuda, "synchronize", _boom_sync)

    out = torch.zeros((2, 8))
    cache.finish_layer_hybrid(0, out, 2)
    assert len(joins) == 1
    assert ev.recorded_streams == [stream_sentinel]
    assert ev.query_calls == 3


def test_cudagraph_capture_skips_eager_vault_drain(monkeypatch) -> None:
    cache, ev, joins = _make_stub_cache(has_vault=True, eager_drain=True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "is_active", staticmethod(lambda: False)
    )

    cache.finish_layer_hybrid(0, torch.zeros((2, 8)), 2)
    assert len(joins) == 1
    assert ev.recorded_streams == []
    assert ev.query_calls == 0


def test_breakable_capture_skips_eager_vault_drain(monkeypatch) -> None:
    cache, ev, joins = _make_stub_cache(has_vault=True, eager_drain=True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "is_active", staticmethod(lambda: True)
    )

    cache.finish_layer_hybrid(0, torch.zeros((2, 8)), 2)
    assert len(joins) == 1
    assert ev.recorded_streams == []
    assert ev.query_calls == 0


def test_kill_switch_and_no_vault_skip_eager_drain(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "is_active", staticmethod(lambda: False)
    )

    for has_vault, eager_drain in ((True, False), (False, True)):
        cache, ev, joins = _make_stub_cache(
            has_vault=has_vault, eager_drain=eager_drain
        )
        cache.finish_layer_hybrid(0, torch.zeros((2, 8)), 2)
        assert len(joins) == 1
        assert ev.recorded_streams == []
        assert ev.query_calls == 0
