# SPDX-License-Identifier: Apache-2.0
"""W10-36 tests: non-destructive elastic VMM regrow & >=512K decode topk route."""

from __future__ import annotations

import types

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.v1.engine.core import EngineCore
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache


class _FakeExpertCache:
    def __init__(self, active: int, peak: int, regrow_to: int) -> None:
        self.active_slots = active
        self._peak_active_slots = peak
        self._regrow_to = regrow_to
        self._vram_target_b = 24 << 30
        self.grow_calls: list[tuple[int, int]] = []

    def elastic_grow_to_available(
        self, reserve_bytes: int = 0, max_vram_target_bytes: int = 0
    ) -> int:
        self.grow_calls.append((reserve_bytes, max_vram_target_bytes))
        self.active_slots = max(self.active_slots, self._regrow_to)
        return self.active_slots


def test_regrow_idle_without_reset_preserves_kv_and_restores_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-destructive regrow must restore lent slots without touching KV."""
    kv = ExtensibleKVCache.__new__(ExtensibleKVCache)
    expert = _FakeExpertCache(active=4096, peak=4928, regrow_to=4928)
    kv._elastic_expert_cache = expert
    kv.reserved_headroom_bytes = 256 << 20
    kv.torch_reserve_growth_bytes = 128 << 20
    mapped_before = bytearray(b"\x01" * 64 + b"\x00" * 64)
    kv._elastic_block_mapped = mapped_before

    # Should NOT call synchronize/empty_cache if we mock accelerator unavailable
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    # Recent shrink (< settle_s) must defer both regrow and full reclaim
    expert._last_shrink_time = 999.0
    monkeypatch.setattr(
        "vllm.v1.worker.extensible_kv_cache.time.monotonic", lambda: 1001.0
    )
    assert kv.regrow_idle_without_reset() is True
    assert len(expert.grow_calls) == 0

    # Once settle window (>= 5s) elapses, regrow restores peak without touching KV
    monkeypatch.setattr(
        "vllm.v1.worker.extensible_kv_cache.time.monotonic", lambda: 1005.0
    )
    assert kv.should_reclaim_elastic_kv_cache() is True
    assert kv.regrow_idle_without_reset() is True
    assert expert.active_slots == 4928
    assert len(expert.grow_calls) == 1
    assert expert.grow_calls[0] == ((256 << 20) + (512 << 20), 24 << 30)
    # KV mapping bitmap untouched
    assert kv._elastic_block_mapped == mapped_before
    # Recent headroom demand (e.g. back-to-back logprobs=True or prefill burst
    # where cache is already shrunk and deficit<=0) must also defer regrow!
    expert.active_slots = 4480
    expert._last_shrink_time = 990.0
    kv._last_headroom_demand_time = 1003.0
    monkeypatch.setattr(
        "vllm.v1.worker.extensible_kv_cache.time.monotonic", lambda: 1006.0
    )
    assert kv.regrow_idle_without_reset() is True
    assert len(expert.grow_calls) == 1
    assert expert.active_slots == 4480

    # Once settle window (>= 5s) elapses after last demand too, regrow fires
    monkeypatch.setattr(
        "vllm.v1.worker.extensible_kv_cache.time.monotonic", lambda: 1008.5
    )
    assert kv.regrow_idle_without_reset() is True
    assert expert.active_slots == 4928
    assert len(expert.grow_calls) == 2

    # Second call at peak is a fast no-op
    assert kv.regrow_idle_without_reset() is True
    assert len(expert.grow_calls) == 2


def test_regrow_idle_without_reset_returns_false_when_kv_holds_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If mapped KV granules hold VRAM, regrow returns False for later reclaim."""
    kv = ExtensibleKVCache.__new__(ExtensibleKVCache)
    expert = _FakeExpertCache(active=2048, peak=4928, regrow_to=2560)
    kv._elastic_expert_cache = expert
    kv.reserved_headroom_bytes = 128 << 20
    kv.torch_reserve_growth_bytes = 128 << 20
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    assert kv.regrow_idle_without_reset() is False
    assert expert.active_slots == 2560


def test_engine_core_fast_regrow_skips_prefix_cache_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EngineCore fast regrow restores peak slots without resetting prefix cache."""
    core = EngineCore.__new__(EngineCore)
    core._elastic_reexpand_enabled = True
    core._elastic_reexpand_last = -float("inf")
    core._elastic_regrow_last = -float("inf")
    core._elastic_regrow_cooldown_s = 2.0
    core.is_sleeping = lambda: False

    calls: list[str] = []
    prefix_resets = [0]

    def _rpc(name: str):
        calls.append(name)
        if name == "should_reclaim_elastic_kv_cache":
            return [True]
        if name == "regrow_elastic_expert_cache":
            return [True]
        return None

    def _reset_prefix():
        prefix_resets[0] += 1
        return True

    core.model_executor = types.SimpleNamespace(collective_rpc=_rpc)
    core.scheduler = types.SimpleNamespace(reset_prefix_cache=_reset_prefix)

    now = [1000.0]
    monkeypatch.setattr("vllm.v1.engine.core.time.monotonic", lambda: now[0])

    core._maybe_reclaim_elastic_kv_cache()
    assert calls == [
        "should_reclaim_elastic_kv_cache",
        "regrow_elastic_expert_cache",
    ]
    assert prefix_resets[0] == 0

    # Within 2s cooldown, must be a zero-RPC no-op (even though full is eligible
    # wait: full WAS eligible because _elastic_reexpand_last == -inf, so simulate
    # a recent full reclaim too)
    core._elastic_reexpand_last = 1000.0
    calls.clear()
    now[0] = 1001.0
    core._maybe_reclaim_elastic_kv_cache()
    assert calls == []

    # After 2s cooldown, if fast regrow returns partial across heterogeneous
    # workers ([False, True]) and 300s has not elapsed, do NOT reset prefix cache
    def _rpc_partial(name: str):
        calls.append(name)
        if name == "should_reclaim_elastic_kv_cache":
            return [True, False]
        if name == "regrow_elastic_expert_cache":
            return [False, True]
        return None

    core.model_executor = types.SimpleNamespace(collective_rpc=_rpc_partial)
    now[0] = 1003.0
    core._maybe_reclaim_elastic_kv_cache()
    assert calls == [
        "should_reclaim_elastic_kv_cache",
        "regrow_elastic_expert_cache",
    ]
    assert prefix_resets[0] == 0

    # After 300s, fallback to full prefix-cache reset + KV reclaim
    calls.clear()
    now[0] = 1305.0
    core._maybe_reclaim_elastic_kv_cache()
    assert calls == [
        "should_reclaim_elastic_kv_cache",
        "regrow_elastic_expert_cache",
        "reclaim_elastic_kv_cache",
    ]
    assert prefix_resets[0] == 1

    # Negative cooldown disables fast regrow (rollback to legacy 300s-only path)
    core._elastic_regrow_cooldown_s = -1.0
    calls.clear()
    prefix_resets[0] = 0
    now[0] = 1610.0
    core._maybe_reclaim_elastic_kv_cache()
    assert calls == [
        "should_reclaim_elastic_kv_cache",
        "reclaim_elastic_kv_cache",
    ]
    assert prefix_resets[0] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("slen", "n_sub"), [(524288, 32), (1048576, 16)])
def test_decode_topk_matches_prefill_topk_high_ctx(
    slen: int, n_sub: int
) -> None:
    """ops.top_k_per_row_decode(next_n=1) must match top_k_per_row_prefill."""
    if not (
        hasattr(ops, "top_k_per_row_prefill")
        and hasattr(ops, "top_k_per_row_decode")
    ):
        pytest.skip("top_k_per_row ops unavailable")
    dev = torch.device("cuda:0")
    torch.manual_seed(42 + slen)
    k_eff = 2048
    logits = torch.randn((n_sub, slen), dtype=torch.float32, device=dev)
    rs = torch.zeros(n_sub, dtype=torch.int32, device=dev)
    re = torch.full((n_sub,), slen, dtype=torch.int32, device=dev)
    re[0] = 0
    re[1] = 1
    re[2] = 513
    re[3] = 2048
    re[4] = 2049
    re[5] = 4096

    out_pf = torch.empty((n_sub, k_eff), dtype=torch.int32, device=dev)
    out_dc = torch.empty((n_sub, k_eff), dtype=torch.int32, device=dev)
    ops.top_k_per_row_prefill(
        logits, rs, re, out_pf, n_sub, logits.stride(0), logits.stride(1), k_eff
    )
    ops.top_k_per_row_decode(
        logits, 1, re, out_dc, n_sub, logits.stride(0), logits.stride(1), k_eff
    )
    torch.accelerator.synchronize()

    for r in range(n_sub):
        rlen = int(re[r].item())
        if rlen <= k_eff:
            assert torch.equal(out_pf[r].sort().values, out_dc[r].sort().values)
        else:
            v_pf = logits[r, out_pf[r].long()].sort().values
            v_dc = logits[r, out_dc[r].long()].sort().values
            assert torch.equal(v_pf, v_dc)
            assert out_dc[r].unique().numel() == k_eff
