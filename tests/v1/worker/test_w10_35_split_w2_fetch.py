# SPDX-License-Identifier: Apache-2.0
"""W10-35 tests: split prefill (w13+s13) vs async (w2+s2) expert fetch overlap."""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
    HummingExpertCache,
)
from vllm.models.mistral.mistral5.nvidia.humming_expert_cache_kernels import (
    _fetch_experts_kernel,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_fetch", [0, 1, 7, 32])
@pytest.mark.parametrize(
    ("w13_i32", "w2_i32", "s13_b", "s2_b"),
    [
        (4096, 4096, 512, 512),
        (3077, 2053, 333, 277),  # non-multiple of BLOCK_W / BLOCK_S
        (4096, 4096, 32768, 32768),  # multi-chunk scale tensors (> BLOCK_S=4096)
    ],
)
def test_fetch_experts_kernel_copy_modes_bit_exact(
    n_fetch: int, w13_i32: int, w2_i32: int, s13_b: int, s2_b: int
) -> None:
    """COPY_MODE=1 (w13+s13) + COPY_MODE=2 (w2+s2) must match COPY_MODE=0 bit-exact."""
    torch.manual_seed(123 + n_fetch + w13_i32)
    e_total, n_slots = 40, 40
    dev = torch.device("cuda:0")

    hw13_c = torch.randint(
        -10000, 10000, (e_total, w13_i32), dtype=torch.int32
    ).pin_memory()
    hw2_c = torch.randint(
        -10000, 10000, (e_total, w2_i32), dtype=torch.int32
    ).pin_memory()
    hs13_c = torch.randint(0, 255, (e_total, s13_b), dtype=torch.uint8).pin_memory()
    hs2_c = torch.randint(0, 255, (e_total, s2_b), dtype=torch.uint8).pin_memory()

    hw13 = current_platform.get_accelerator_view_from_cpu_tensor(hw13_c)
    hw2 = current_platform.get_accelerator_view_from_cpu_tensor(hw2_c)
    hs13 = current_platform.get_accelerator_view_from_cpu_tensor(hs13_c)
    hs2 = current_platform.get_accelerator_view_from_cpu_tensor(hs2_c)

    # Sentinel-fill destination pools so we verify untouched tensors stay untouched
    pw13_ref = torch.full((n_slots, w13_i32), 777, device=dev, dtype=torch.int32)
    pw2_ref = torch.full((n_slots, w2_i32), 888, device=dev, dtype=torch.int32)
    ps13_ref = torch.full((n_slots, s13_b), 77, device=dev, dtype=torch.uint8)
    ps2_ref = torch.full((n_slots, s2_b), 88, device=dev, dtype=torch.uint8)

    pw13_sp = pw13_ref.clone()
    pw2_sp = pw2_ref.clone()
    ps13_sp = ps13_ref.clone()
    ps2_sp = ps2_ref.clone()

    perm = torch.randperm(e_total, device=dev, dtype=torch.int32)
    slots = torch.randperm(n_slots, device=dev, dtype=torch.int32)
    nm = torch.tensor([n_fetch], device=dev, dtype=torch.int32)

    _fetch_experts_kernel[(16,)](
        hw13, pw13_ref, w13_i32,
        hw2, pw2_ref, w2_i32,
        hs13, ps13_ref, s13_b,
        hs2, ps2_ref, s2_b,
        slots, perm, nm,
        BLOCK_W=1024, BLOCK_S=4096, COPY_MODE=0, num_warps=4,
    )

    # Phase 1: COPY_MODE=1 must copy ONLY w13 + s13 and leave w2 + s2 untouched
    _fetch_experts_kernel[(16,)](
        hw13, pw13_sp, w13_i32,
        hw2, pw2_sp, w2_i32,
        hs13, ps13_sp, s13_b,
        hs2, ps2_sp, s2_b,
        slots, perm, nm,
        BLOCK_W=1024, BLOCK_S=4096, COPY_MODE=1, num_warps=4,
    )
    torch.accelerator.synchronize()
    assert torch.equal(pw13_sp, pw13_ref)
    assert torch.equal(ps13_sp, ps13_ref)
    assert (pw2_sp == 888).all()
    assert (ps2_sp == 88).all()

    # Phase 2: COPY_MODE=2 on a side stream must complete w2 + s2 bit-exact
    side = torch.cuda.Stream(device=dev)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record()
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        _fetch_experts_kernel[(8,)](
            hw13, pw13_sp, w13_i32,
            hw2, pw2_sp, w2_i32,
            hs13, ps13_sp, s13_b,
            hs2, ps2_sp, s2_b,
            slots, perm, nm,
            BLOCK_W=1024, BLOCK_S=4096, COPY_MODE=2, num_warps=4,
        )
        ev_done.record(side)
    torch.cuda.current_stream(dev).wait_event(ev_done)
    torch.accelerator.synchronize()
    assert torch.equal(pw13_sp, pw13_ref)
    assert torch.equal(pw2_sp, pw2_ref)
    assert torch.equal(ps13_sp, ps13_ref)
    assert torch.equal(ps2_sp, ps2_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("split_env", ["1", "0"])
def test_prepare_layer_defer_w2_and_sync_invariants(
    monkeypatch: pytest.MonkeyPatch, split_env: str
) -> None:
    """Verify prepare_layer(defer_w2=True), wait_w2_ready, and rollback."""
    monkeypatch.setenv("VLLM_HUMMING_SPLIT_W2_FETCH", split_env)
    dev = torch.device("cuda:0")
    num_layers, num_experts, n_slots = 2, 16, 16
    w13_i32, w2_i32, s13_b, s2_b = 2048, 2048, 256, 256

    cache = HummingExpertCache.__new__(HummingExpertCache)
    cache.device = dev
    cache.num_layers = num_layers
    cache.num_experts = num_experts
    cache.n_slots = n_slots
    cache.fetch_grid = 16
    cache.async_fetch_grid = 4
    cache._w2_fetch_grid = 8
    cache._hit_bonus = 64
    cache._max_bonus = 448
    cache._retain_min_tokens = 0
    cache._last_freq_dump = 1e18
    cache.route_counts = None
    cache.w13_elems_i32 = w13_i32
    cache.w2_elems_i32 = w2_i32
    cache.s13_elems_u8 = s13_b
    cache.s2_elems_u8 = s2_b
    cache.slot_of = torch.full(
        (num_layers * num_experts,), -1, dtype=torch.int32, device=dev
    )
    cache.owner = torch.full((n_slots,), -1, dtype=torch.int32, device=dev)
    cache.usage = torch.zeros((n_slots,), dtype=torch.int64, device=dev)
    cache.last_step = torch.zeros((n_slots,), dtype=torch.int64, device=dev)
    cache.step = torch.zeros((1,), dtype=torch.int64, device=dev)
    cache.active_buf = torch.zeros((num_experts,), dtype=torch.int32, device=dev)
    cache.fetch_slots = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cache.fetch_experts = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cache.fetch_count = torch.zeros((1,), dtype=torch.int32, device=dev)
    cache.stats = torch.zeros((3,), dtype=torch.int64, device=dev)
    cache.active_n_slots_dev = torch.tensor([n_slots], dtype=torch.int32, device=dev)
    cache._prefetch_stream = torch.cuda.Stream(device=dev)
    cache._prefetch_ev_start = torch.cuda.Event()
    cache._prefetch_ev_done = torch.cuda.Event()
    cache._prefetch_pending_layer = -1
    cache._w2_fetch_ev_start = torch.cuda.Event()
    cache._w2_fetch_ev_done = torch.cuda.Event()
    cache._w2_fetch_pending = False

    torch.manual_seed(404)
    uva = current_platform.get_accelerator_view_from_cpu_tensor
    hw13_c = [
        torch.randint(-999, 999, (num_experts, w13_i32), dtype=torch.int32).pin_memory()
        for _ in range(num_layers)
    ]
    hw2_c = [
        torch.randint(-999, 999, (num_experts, w2_i32), dtype=torch.int32).pin_memory()
        for _ in range(num_layers)
    ]
    hs13_c = [
        torch.randint(0, 255, (num_experts, s13_b), dtype=torch.uint8).pin_memory()
        for _ in range(num_layers)
    ]
    hs2_c = [
        torch.randint(0, 255, (num_experts, s2_b), dtype=torch.uint8).pin_memory()
        for _ in range(num_layers)
    ]
    cache.host_w13_i32 = [uva(t) for t in hw13_c]
    cache.host_w2_i32 = [uva(t) for t in hw2_c]
    cache.host_s13_u8 = [uva(t) for t in hs13_c]
    cache.host_s2_u8 = [uva(t) for t in hs2_c]
    cache.pool_w13_i32 = torch.zeros((n_slots, w13_i32), dtype=torch.int32, device=dev)
    cache.pool_w2_i32 = torch.zeros((n_slots, w2_i32), dtype=torch.int32, device=dev)
    cache.pool_s13_u8 = torch.zeros((n_slots, s13_b), dtype=torch.uint8, device=dev)
    cache.pool_s2_u8 = torch.zeros((n_slots, s2_b), dtype=torch.uint8, device=dev)

    topk_ids = torch.arange(12, device=dev, dtype=torch.int32).view(12, 1)
    cache.prepare_layer(0, topk_ids, defer_w2=True)
    assert cache._w2_fetch_pending == (split_env == "1")
    cache.wait_w2_ready()
    assert cache._w2_fetch_pending is False
    torch.accelerator.synchronize()

    for e in range(12):
        sl = int(cache.slot_of[e].item())
        assert sl >= 0
        assert torch.equal(cache.pool_w13_i32[sl].cpu(), hw13_c[0][e])
        assert torch.equal(cache.pool_w2_i32[sl].cpu(), hw2_c[0][e])
        assert torch.equal(cache.pool_s13_u8[sl].cpu(), hs13_c[0][e])
        assert torch.equal(cache.pool_s2_u8[sl].cpu(), hs2_c[0][e])

    # Calling _sync_pending_prefetch must also drain a pending deferred w2 fetch
    cache.prepare_layer(1, topk_ids, defer_w2=True)
    assert cache._w2_fetch_pending == (split_env == "1")
    cache._sync_pending_prefetch()
    assert cache._w2_fetch_pending is False
    torch.accelerator.synchronize()
    for e in range(12):
        sl = int(cache.slot_of[num_experts + e].item())
        assert sl >= 0
        assert torch.equal(cache.pool_w2_i32[sl].cpu(), hw2_c[1][e])
        assert torch.equal(cache.pool_s2_u8[sl].cpu(), hs2_c[1][e])

    # Empty num_routes == 0 must return early without arming _w2_fetch_pending
    empty_ids = torch.empty((0, 1), device=dev, dtype=torch.int32)
    cache.prepare_layer(1, empty_ids, defer_w2=True)
    assert cache._w2_fetch_pending is False

    # All-hit n_fetch == 0 on same layer must stay bit-exact and drain cleanly
    cache.prepare_layer(1, topk_ids, defer_w2=True)
    assert cache._w2_fetch_pending == (split_env == "1")
    cache.wait_w2_ready()
    assert cache._w2_fetch_pending is False
    torch.accelerator.synchronize()
    for e in range(12):
        sl = int(cache.slot_of[num_experts + e].item())
        assert sl >= 0
        assert torch.equal(cache.pool_w13_i32[sl].cpu(), hw13_c[1][e])
        assert torch.equal(cache.pool_w2_i32[sl].cpu(), hw2_c[1][e])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_split_w2_chaining_with_prefetch_and_capture_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify split-w2 + maybe_prefetch_next_layer chaining and capture guard."""
    monkeypatch.setenv("VLLM_HUMMING_SPLIT_W2_FETCH", "1")
    dev = torch.device("cuda:0")
    num_layers, num_experts, n_slots = 2, 16, 1200
    w13_i32, w2_i32, s13_b, s2_b = 512, 512, 64, 64

    cache = HummingExpertCache.__new__(HummingExpertCache)
    cache.device = dev
    cache.num_layers = num_layers
    cache.num_experts = num_experts
    cache.n_slots = n_slots
    cache.active_slots = n_slots
    cache.fetch_grid = 8
    cache.async_fetch_grid = 4
    cache._w2_fetch_grid = 4
    cache._hit_bonus = 64
    cache._max_bonus = 448
    cache._retain_min_tokens = 0
    cache._last_freq_dump = 1e18
    cache.route_counts = None
    cache._remote_vault = None
    cache._prefill_prefetch_enabled = True
    cache._prefill_prefetch_min_tokens = 1024
    cache.w13_elems_i32 = w13_i32
    cache.w2_elems_i32 = w2_i32
    cache.s13_elems_u8 = s13_b
    cache.s2_elems_u8 = s2_b
    cache.slot_of = torch.full(
        (num_layers * num_experts,), -1, dtype=torch.int32, device=dev
    )
    cache.owner = torch.full((n_slots,), -1, dtype=torch.int32, device=dev)
    cache.usage = torch.zeros((n_slots,), dtype=torch.int64, device=dev)
    cache.last_step = torch.zeros((n_slots,), dtype=torch.int64, device=dev)
    cache.step = torch.zeros((1,), dtype=torch.int64, device=dev)
    cache.active_buf = torch.zeros((num_experts,), dtype=torch.int32, device=dev)
    cache.fetch_slots = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cache.fetch_experts = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cache.fetch_count = torch.zeros((1,), dtype=torch.int32, device=dev)
    cache._prefetch_active_buf = torch.zeros(
        (num_experts,), dtype=torch.int32, device=dev
    )
    cache._prefetch_slots = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cache._prefetch_experts = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cache._prefetch_count = torch.zeros((1,), dtype=torch.int32, device=dev)
    cache._non_vault_masks = [
        torch.ones((num_experts,), dtype=torch.int32, device=dev)
        for _ in range(num_layers)
    ]
    cache.stats = torch.zeros((3,), dtype=torch.int64, device=dev)
    cache.active_n_slots_dev = torch.tensor([n_slots], dtype=torch.int32, device=dev)
    cache._prefetch_stream = torch.cuda.Stream(device=dev)
    cache._prefetch_ev_start = torch.cuda.Event()
    cache._prefetch_ev_done = torch.cuda.Event()
    cache._prefetch_pending_layer = -1
    cache._w2_fetch_ev_start = torch.cuda.Event()
    cache._w2_fetch_ev_done = torch.cuda.Event()
    cache._w2_fetch_pending = False

    torch.manual_seed(909)
    uva = current_platform.get_accelerator_view_from_cpu_tensor
    hw13_c = [
        torch.randint(-999, 999, (num_experts, w13_i32), dtype=torch.int32).pin_memory()
        for _ in range(num_layers)
    ]
    hw2_c = [
        torch.randint(-999, 999, (num_experts, w2_i32), dtype=torch.int32).pin_memory()
        for _ in range(num_layers)
    ]
    hs13_c = [
        torch.randint(0, 255, (num_experts, s13_b), dtype=torch.uint8).pin_memory()
        for _ in range(num_layers)
    ]
    hs2_c = [
        torch.randint(0, 255, (num_experts, s2_b), dtype=torch.uint8).pin_memory()
        for _ in range(num_layers)
    ]
    cache.host_w13_i32 = [uva(t) for t in hw13_c]
    cache.host_w2_i32 = [uva(t) for t in hw2_c]
    cache.host_s13_u8 = [uva(t) for t in hs13_c]
    cache.host_s2_u8 = [uva(t) for t in hs2_c]
    cache.pool_w13_i32 = torch.zeros((n_slots, w13_i32), dtype=torch.int32, device=dev)
    cache.pool_w2_i32 = torch.zeros((n_slots, w2_i32), dtype=torch.int32, device=dev)
    cache.pool_s13_u8 = torch.zeros((n_slots, s13_b), dtype=torch.uint8, device=dev)
    cache.pool_s2_u8 = torch.zeros((n_slots, s2_b), dtype=torch.uint8, device=dev)

    topk_ids = torch.arange(10, device=dev, dtype=torch.int32).view(10, 1)

    # Layer 0 split fetch -> wait_w2_ready -> prefetch layer 1 -> layer 1 split fetch
    cache.prepare_layer(0, topk_ids, defer_w2=True)
    assert cache._w2_fetch_pending is True
    cache.wait_w2_ready()
    assert cache._w2_fetch_pending is False
    cache.maybe_prefetch_next_layer(0, 12000)
    assert cache._prefetch_pending_layer == 1
    cache.prepare_layer(1, topk_ids, defer_w2=True)
    assert cache._prefetch_pending_layer == -1
    assert cache._w2_fetch_pending is True
    cache.wait_w2_ready()
    assert cache._w2_fetch_pending is False
    torch.accelerator.synchronize()

    for layer_idx in (0, 1):
        for e in range(10):
            sl = int(cache.slot_of[layer_idx * num_experts + e].item())
            assert sl >= 0
            assert torch.equal(cache.pool_w13_i32[sl].cpu(), hw13_c[layer_idx][e])
            assert torch.equal(cache.pool_w2_i32[sl].cpu(), hw2_c[layer_idx][e])
            assert torch.equal(cache.pool_s13_u8[sl].cpu(), hs13_c[layer_idx][e])
            assert torch.equal(cache.pool_s2_u8[sl].cpu(), hs2_c[layer_idx][e])

    # Capture guard: when capturing, defer_w2 falls back to sync COPY_MODE=0
    cache.slot_of.fill_(-1)
    cache.owner.fill_(-1)
    cache.pool_w2_i32.zero_()
    cache.pool_s2_u8.zero_()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    cache.prepare_layer(0, topk_ids, defer_w2=True)
    assert cache._w2_fetch_pending is False
    torch.accelerator.synchronize()
    for e in range(10):
        sl = int(cache.slot_of[e].item())
        assert sl >= 0
        assert torch.equal(cache.pool_w2_i32[sl].cpu(), hw2_c[0][e])
        assert torch.equal(cache.pool_s2_u8[sl].cpu(), hs2_c[0][e])


def test_should_split_w2_fetch_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split-w2 must yield to inter-layer prefill prefetch when both would compete."""
    cache = HummingExpertCache.__new__(HummingExpertCache)
    cache._prefill_prefetch_enabled = True
    cache._prefill_prefetch_min_tokens = 10240
    cache._remote_vault = object()
    cache.active_slots = 4928

    monkeypatch.setenv("VLLM_HUMMING_SPLIT_W2_FETCH", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Decode M <= 8: never split
    assert cache.should_split_w2_fetch(1) is False
    assert cache.should_split_w2_fetch(8) is False
    # Short/medium prefill & tail chunks (< 10240): split enabled
    assert cache.should_split_w2_fetch(9) is True
    assert cache.should_split_w2_fetch(4598) is True
    assert cache.should_split_w2_fetch(7182) is True
    # Large chunk (>= 10240) with inter-layer prefetch active: yield to L+1 prefetch
    assert cache.should_split_w2_fetch(10240) is False
    assert cache.should_split_w2_fetch(14505) is False
    # If VMM shrunk active_slots below prefetch threshold (<768), split re-enables
    cache.active_slots = 512
    assert cache.should_split_w2_fetch(14505) is True
    # If inter-layer prefetch disabled, split runs on 14505 too
    cache.active_slots = 4928
    cache._prefill_prefetch_enabled = False
    assert cache.should_split_w2_fetch(14505) is True
    # Rollback env var disables split everywhere
    monkeypatch.setenv("VLLM_HUMMING_SPLIT_W2_FETCH", "0")
    assert cache.should_split_w2_fetch(4598) is False
    # Capture guard disables split
    monkeypatch.setenv("VLLM_HUMMING_SPLIT_W2_FETCH", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert cache.should_split_w2_fetch(4598) is False
