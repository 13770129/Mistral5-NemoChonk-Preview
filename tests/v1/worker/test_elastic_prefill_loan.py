# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for elastic VMM prefill-workspace lending (W7-2A)."""

from __future__ import annotations

import types

import torch

from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
    HummingExpertCache,
)
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache

GIB = 1024**3


def _make_kv_cache(
    *,
    decode_headroom: int = int(0.35 * GIB),
    prefill_headroom: int = int(1.6 * GIB),
    highctx_headroom: int = int(4.37 * GIB),
    highctx_min_mapped: int = int(1.25 * GIB),
    mapped_granules: int = 16,
    granule: int = 2 << 20,
    target_b: int = int(22.9 * GIB),
    min_tokens: int = 512,
    mid_tokens: int = 2048,
):
    cache = object.__new__(ExtensibleKVCache)
    cache._elastic_block_mapped = bytearray(1024)
    cache._elastic_headroom_bytes = decode_headroom
    cache._prefill_headroom_bytes = prefill_headroom
    cache._prefill_loan_min_tokens = min_tokens
    cache._prefill_loan_mid_tokens = mid_tokens
    cache._highctx_headroom_bytes = highctx_headroom
    cache._highctx_min_mapped_bytes = highctx_min_mapped
    cache.buffer = types.SimpleNamespace(
        device=torch.device("cpu"),
        granularity=granule,
        _buffer=types.SimpleNamespace(
            _mapped_granules=set(range(mapped_granules))
        ),
    )
    shrink_calls: list[int] = []
    cache._elastic_expert_cache = types.SimpleNamespace(
        _vram_target_b=target_b,
        shrink_to_free=lambda b: (shrink_calls.append(b), b)[1],
    )
    return cache, shrink_calls


def test_decode_batch_is_noop(monkeypatch) -> None:
    cache, shrink_calls = _make_kv_cache()
    mem_calls = 0

    def _fail_mem(_dev):
        nonlocal mem_calls
        mem_calls += 1
        return (0, 24 * GIB)

    monkeypatch.setattr(torch.accelerator, "get_memory_info", _fail_mem)
    assert cache.ensure_prefill_headroom(4) == 0
    assert cache.ensure_prefill_headroom(512) == 0
    assert mem_calls == 0
    assert shrink_calls == []


def test_mid_prefill_uses_half_tier_headroom(monkeypatch) -> None:
    # target=22.9 GiB, total=23.6 GiB, free=1.1 GiB -> used=22.5 GiB -> avail=0.4 GiB
    # mid tier req_h = 0.8 GiB -> deficit = 0.4 GiB
    total = int(23.6 * GIB)
    free = int(1.1 * GIB)
    cache, shrink_calls = _make_kv_cache(target_b=int(22.9 * GIB))
    emptied: list[bool] = []
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda _dev: (free, total)
    )
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: emptied.append(True)
    )

    freed = cache.ensure_prefill_headroom(2048)

    expected_deficit = int(0.8 * GIB) - (int(22.9 * GIB) - (total - free))
    assert emptied == [True]
    assert freed == expected_deficit
    assert shrink_calls == [expected_deficit]


def test_large_prefill_uses_full_headroom_and_empty_cache_can_satisfy(
    monkeypatch,
) -> None:
    total = int(23.6 * GIB)
    # First check: avail=0.4 GiB (<1.6 GiB); after empty_cache: avail=2.0 GiB
    mem_seq = iter([(int(1.1 * GIB), total), (int(2.7 * GIB), total)])
    cache, shrink_calls = _make_kv_cache(target_b=int(22.9 * GIB))
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda _dev: next(mem_seq)
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    assert cache.ensure_prefill_headroom(4096) == 0
    assert shrink_calls == []


def test_large_prefill_shrinks_when_still_short(monkeypatch) -> None:
    total = int(23.6 * GIB)
    free = int(1.1 * GIB)
    cache, shrink_calls = _make_kv_cache(target_b=int(22.9 * GIB))
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda _dev: (free, total)
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    freed = cache.ensure_prefill_headroom(14592)

    expected_deficit = int(1.6 * GIB) - (int(22.9 * GIB) - (total - free))
    assert freed == expected_deficit
    assert shrink_calls == [expected_deficit]


def test_force_full_for_logprobs_on_small_decode_batch(monkeypatch) -> None:
    # Small decode batch (M=4) with logprobs=True bypasses SplitDF12LMHead and
    # materializes [M, 262144] logits, so force_full=True must request full
    # 1.6 GiB headroom even though num_tokens <= 512.
    total = int(23.6 * GIB)
    free = int(1.1 * GIB)
    cache, shrink_calls = _make_kv_cache(target_b=int(22.9 * GIB))
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda _dev: (free, total)
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    freed = cache.ensure_prefill_headroom(4, force_full=True)

    expected_deficit = int(1.6 * GIB) - (int(22.9 * GIB) - (total - free))
    assert freed == expected_deficit
    assert shrink_calls == [expected_deficit]


def test_highctx_headroom_overrides_prefill_headroom(monkeypatch) -> None:
    total = int(23.6 * GIB)
    free = int(2.7 * GIB)  # avail = 2.0 GiB > 1.6 GiB, but < 4.37 GiB highctx
    # 700 granules * 2 MiB = 1400 MiB > 1.25 GiB threshold
    cache, shrink_calls = _make_kv_cache(
        mapped_granules=700, target_b=int(22.9 * GIB)
    )
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda _dev: (free, total)
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    freed = cache.ensure_prefill_headroom(4096)

    expected_deficit = int(4.37 * GIB) - (int(22.9 * GIB) - (total - free))
    assert freed == expected_deficit
    assert shrink_calls == [expected_deficit]


def test_large_tier_headroom_only_applies_above_large_tokens(monkeypatch) -> None:
    total = int(23.6 * GIB)
    free = int(1.1 * GIB)  # used=22.5 GiB -> avail=0.4 GiB
    cache, shrink_calls = _make_kv_cache(target_b=int(22.9 * GIB))
    cache._prefill_loan_large_tokens = 6144
    cache._prefill_large_headroom_bytes = int(2.2 * GIB)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda _dev: (free, total)
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    # 4K prefill stays on the 1.6 GiB tier (preserves GPU0 expert slots)
    freed_4k = cache.ensure_prefill_headroom(4598)
    expected_4k = int(1.6 * GIB) - (int(22.9 * GIB) - (total - free))
    assert freed_4k == expected_4k

    # 12K prefill (>6144) escalates to the 2.2 GiB tier (avoids allocator OOM stalls)
    freed_12k = cache.ensure_prefill_headroom(11305)
    expected_12k = int(2.2 * GIB) - (int(22.9 * GIB) - (total - free))
    assert freed_12k == expected_12k
    assert shrink_calls == [expected_4k, expected_12k]


def test_disabled_prefill_headroom_is_noop(monkeypatch) -> None:
    cache, shrink_calls = _make_kv_cache(prefill_headroom=0)
    monkeypatch.setattr(
        torch.accelerator,
        "get_memory_info",
        lambda _dev: (_ for _ in ()).throw(AssertionError("should not query")),
    )
    assert cache.ensure_prefill_headroom(14592) == 0
    assert shrink_calls == []


def test_shrink_to_free_drains_vault_swaps_before_unmap() -> None:
    events: list[str] = []
    ec = object.__new__(HummingExpertCache)
    ec._sync_pending_prefetch = lambda: events.append("sync_prefetch")
    ec._remote_vault = types.SimpleNamespace(
        drain_swaps=lambda: events.append("drain_swaps")
    )
    ec._invalidate_tail_slots = lambda new_s, old_s: None
    ec.active_slots = 4992
    ec._peak_active_slots = 4992
    ec._vmm_pool = types.SimpleNamespace(
        bytes_per_slab=64 * (3 << 20),
        slab_slots=64,
        shrink_slabs=lambda n, cb: (events.append(f"shrink:{n}"), 4992 - n * 64)[1],
    )

    freed = ec.shrink_to_free(2 * 64 * (3 << 20))

    assert events == ["sync_prefetch", "drain_swaps", "shrink:2"]
    assert freed == 2 * 64 * (3 << 20)
    assert ec.active_slots == 4864
    assert ec._peak_active_slots == 4992
