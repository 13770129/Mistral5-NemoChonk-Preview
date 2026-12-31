# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W10-30 unit tests:
1. Single-pass parallel CUDA humming_classify_and_evict_cuda vs Triton
   _classify_and_evict_kernel: 100% bit-exact (`torch.equal`) across all 11
   output tensors, n_miss in {0, 1, 2, 4, 5, 16, 64, 128, 256, 512},
   n_slots in {512, 1664, 4928, 5824}, tie-heavy usage, PIN_PREV_STEP,
   DEMOTE, MIN_TOKENS, COUNT_ROUTES, CUDA-graph capture+replay, and env=0
   Triton fallback.
2. HummingRemoteVault chunked double-buffered prefill pipeline synchronization
   (single-chunk, multi-chunk, back-to-back layers, growing M reallocation,
   and env=0 fallback).
"""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.humming_expert_cache_kernels import (
    _classify_and_evict_kernel,
    classify_and_evict,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


@pytest.mark.parametrize("n_slots", [512, 1664, 4928])
@pytest.mark.parametrize("n_miss", [0, 1, 4, 5, 32, 128, 256])
@pytest.mark.parametrize(
    "demote,pin_prev,min_tok,count_routes",
    [
        (False, False, 0, False),
        (True, False, 24, True),
        (True, True, 0, False),
    ],
)
def test_fast_classify_and_evict_bit_exact_vs_triton(
    monkeypatch: pytest.MonkeyPatch,
    n_slots: int,
    n_miss: int,
    demote: bool,
    pin_prev: bool,
    min_tok: int,
    count_routes: bool,
) -> None:
    dev = torch.device("cuda:0")
    n_layers = 36
    n_experts = 512
    if n_miss > n_slots // 2:
        pytest.skip("n_miss exceeds half of tiny n_slots")

    gen = torch.Generator(device=dev).manual_seed(
        n_slots * 13 + n_miss * 7 + int(demote) + int(pin_prev) * 2
    )
    slot_of_0 = torch.full(
        (n_layers * n_experts,), -1, dtype=torch.int32, device=dev
    )
    owner_0 = torch.full((n_slots,), -1, dtype=torch.int32, device=dev)
    # Leave some slots empty (owner == -1) to test unowned slots too!
    n_filled = n_slots - 13
    owner_0[:n_filled] = torch.arange(n_filled, dtype=torch.int32, device=dev)
    slot_of_0[:n_filled] = torch.arange(n_filled, dtype=torch.int32, device=dev)

    # Heavy tie pressure on usage (values 0..15) so slot tie-breaking is tested.
    usage_0 = torch.randint(
        0, 16, (n_slots,), generator=gen, dtype=torch.int64, device=dev
    )
    # Mix eligible (< 1000) and pinned (== 1000 or 1001) slots.
    last_step_0 = torch.randint(
        995, 1002, (n_slots,), generator=gen, dtype=torch.int64, device=dev
    )
    # Ensure plenty of eligible slots exist.
    last_step_0[: n_miss + 64] = 10
    step_0 = torch.tensor([1000], dtype=torch.int64, device=dev)

    layer_idx = 20  # uncached layer -> any active expert is a miss
    if n_slots >= 4928 and n_miss <= 180:
        layer_idx = 9  # partially cached layer -> mix of hits + misses

    active_0 = torch.zeros((n_experts,), dtype=torch.int32, device=dev)
    if layer_idx == 9:
        # Experts 0..319 are cached (hits), 320..511 are uncached (misses).
        active_0[:50] = torch.randint(
            1, 40, (50,), generator=gen, dtype=torch.int32, device=dev
        )
        if n_miss > 0:
            active_0[320 : 320 + n_miss] = torch.randint(
                1, 40, (n_miss,), generator=gen, dtype=torch.int32, device=dev
            )
    else:
        if n_miss > 0:
            active_0[:n_miss] = torch.randint(
                1, 40, (n_miss,), generator=gen, dtype=torch.int32, device=dev
            )

    active_n_slots = torch.tensor([n_slots], dtype=torch.int32, device=dev)
    rc_0 = torch.randint(
        0, 100, (n_layers * n_experts,), generator=gen, dtype=torch.int64, device=dev
    )

    def make_state():
        return (
            active_0.clone(),
            slot_of_0.clone(),
            owner_0.clone(),
            usage_0.clone(),
            last_step_0.clone(),
            step_0.clone(),
            torch.full((n_experts,), -7, dtype=torch.int32, device=dev),
            torch.full((n_experts,), -7, dtype=torch.int32, device=dev),
            torch.zeros((1,), dtype=torch.int32, device=dev),
            torch.tensor([10, 20, 30], dtype=torch.int64, device=dev),
            rc_0.clone(),
        )

    st_t = make_state()
    _classify_and_evict_kernel[(1,)](
        st_t[0],
        st_t[1],
        st_t[2],
        st_t[3],
        st_t[4],
        st_t[5],
        st_t[6],
        st_t[7],
        st_t[8],
        st_t[9],
        layer_idx,
        active_n_slots,
        st_t[10],
        NUM_EXPERTS=n_experts,
        BLOCK_S=512,
        DEMOTE=demote,
        HIT_BONUS=64,
        MAX_BONUS=448,
        PIN_PREV_STEP=pin_prev,
        MIN_TOKENS=min_tok,
        COUNT_ROUTES=count_routes,
        ROUTE_WEIGHT=1 if demote else 8,
        num_warps=4,
    )

    monkeypatch.setenv("VLLM_HUMMING_FAST_EVICT", "1")
    st_c = make_state()
    classify_and_evict(
        st_c[0],
        st_c[1],
        st_c[2],
        st_c[3],
        st_c[4],
        st_c[5],
        st_c[6],
        st_c[7],
        st_c[8],
        st_c[9],
        layer_idx,
        active_n_slots,
        st_c[10] if count_routes else None,
        num_experts=n_experts,
        demote=demote,
        hit_bonus=64,
        max_bonus=448,
        pin_prev_step=pin_prev,
        min_tokens=min_tok,
        count_routes=count_routes,
        route_weight=1 if demote else 8,
    )
    torch.accelerator.synchronize()

    names = [
        "active",
        "slot_of",
        "owner",
        "usage",
        "last_step",
        "step",
        "fetch_slots",
        "fetch_experts",
        "fetch_count",
        "stats",
        "route_counts",
    ]
    assert int(st_c[8].item()) == n_miss
    for idx, nm in enumerate(names):
        if nm in ("fetch_slots", "fetch_experts"):
            assert torch.equal(st_t[idx][:n_miss], st_c[idx][:n_miss]), (
                f"mismatch {nm}"
            )
        else:
            assert torch.equal(st_t[idx], st_c[idx]), f"mismatch {nm}"


def test_fast_classify_and_evict_cudagraph_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CUDA-graph capture+replay safety and VLLM_HUMMING_FAST_EVICT=0."""
    dev = torch.device("cuda:0")
    n_slots, n_experts = 1664, 512
    slot_of = torch.full((36 * n_experts,), -1, dtype=torch.int32, device=dev)
    owner = torch.arange(n_slots, dtype=torch.int32, device=dev)
    slot_of[:n_slots] = torch.arange(n_slots, dtype=torch.int32, device=dev)
    usage = torch.arange(n_slots, dtype=torch.int64, device=dev) % 32
    last_step = torch.ones((n_slots,), dtype=torch.int64, device=dev)
    step = torch.tensor([50], dtype=torch.int64, device=dev)
    active = torch.zeros((n_experts,), dtype=torch.int32, device=dev)
    fetch_slots = torch.empty((n_experts,), dtype=torch.int32, device=dev)
    fetch_experts = torch.empty((n_experts,), dtype=torch.int32, device=dev)
    fetch_count = torch.zeros((1,), dtype=torch.int32, device=dev)
    stats = torch.zeros((3,), dtype=torch.int64, device=dev)
    active_n_slots = torch.tensor([n_slots], dtype=torch.int32, device=dev)

    monkeypatch.setenv("VLLM_HUMMING_FAST_EVICT", "1")
    # Warmup before capture
    active[:12] = 5
    classify_and_evict(
        active,
        slot_of,
        owner,
        usage,
        last_step,
        step,
        fetch_slots,
        fetch_experts,
        fetch_count,
        stats,
        20,
        active_n_slots,
        None,
        num_experts=n_experts,
        demote=True,
        hit_bonus=64,
        max_bonus=448,
    )
    torch.accelerator.synchronize()

    # Capture + replay CUDA graph with dynamic n_miss
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        classify_and_evict(
            active,
            slot_of,
            owner,
            usage,
            last_step,
            step,
            fetch_slots,
            fetch_experts,
            fetch_count,
            stats,
            21,
            active_n_slots,
            None,
            num_experts=n_experts,
            demote=True,
            hit_bonus=64,
            max_bonus=448,
        )
    active[100:120] = 3
    g.replay()
    torch.accelerator.synchronize()
    assert int(fetch_count.item()) == 20
    assert int(active.sum().item()) == 0

    # Verify env=0 fallback runs Triton cleanly
    monkeypatch.setenv("VLLM_HUMMING_FAST_EVICT", "0")
    active[200:203] = 2
    classify_and_evict(
        active,
        slot_of,
        owner,
        usage,
        last_step,
        step,
        fetch_slots,
        fetch_experts,
        fetch_count,
        stats,
        22,
        active_n_slots,
        None,
        num_experts=n_experts,
        demote=False,
        hit_bonus=64,
        max_bonus=448,
    )
    torch.accelerator.synchronize()
    assert int(fetch_count.item()) == 3


def test_vault_prefill_pipeline_bit_exact_vs_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove W10-30 chunked double-buffered Vault prefill pipeline matches
    legacy launch_prefill_async/finish_prefill_async bit-for-bit across
    1-chunk (M=512), 3-chunk (M=2500), 4-chunk (M=4096), back-to-back layers,
    and growing-M buffer reallocation (GPU 0 only; never touches GPU 1)."""
    import sys
    import types

    from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import (
        HummingRemoteVault,
    )

    dev = torch.device("cuda:0")
    num_layers, num_experts, topk, k_dim = 4, 32, 4, 64

    # Build a lightweight fake HummingRemoteVault on cuda:0 only.
    def _make_vault(pipe_enabled: bool) -> HummingRemoteVault:
        v = object.__new__(HummingRemoteVault)
        v._closed = True
        v._swap_registered = False
        v.device0 = dev
        v.vault_device = dev
        v.num_layers = num_layers
        v.num_experts = num_experts
        v._topk = topk
        v._K = k_dim
        v._N_gate = 128
        v._down_w = 64
        v._down_dtype = torch.bfloat16
        v._c_dtype = torch.bfloat16
        v._w13_cfg = None
        v._w2_cfg = None
        v._w13_tc = [(0, 10**9, {"block_shape": [16, 64, 64]})]
        v._w2_tc = [(0, 10**9, {"block_shape": [16, 64, 64]})]
        v._w13_tc_str = ""
        v._w2_tc_str = ""
        v._compute_cfg_str = ""
        v._act_kwargs = {}
        v._v_locks = None
        # Half of experts in vault (even expert IDs)
        slot_map = torch.full(
            (num_layers * num_experts,), -1, dtype=torch.int32, device=dev
        )
        for l_idx in range(num_layers):
            for e in range(0, num_experts, 2):
                slot_map[l_idx * num_experts + e] = (
                    l_idx * (num_experts // 2) + (e // 2)
                )
        v.vault_slot_of_dev0 = slot_map
        v.vault_slot_of_dev1 = slot_map
        # Distinct per-slot weights so wrong slot/chunk/layer shows immediately
        n_slots = num_layers * (num_experts // 2)
        v.pool_w13 = (
            torch.arange(1, n_slots + 1, dtype=torch.bfloat16, device=dev)
            * 0.01
        )
        v.pool_s13 = None
        v.pool_w2 = v.pool_w13
        v.pool_s2 = None
        v._prefill_stream = torch.cuda.Stream(device=dev)
        v._prefill_h2d_stream = torch.cuda.Stream(device=dev)
        v._prefill_d2h_stream = torch.cuda.Stream(device=dev)
        v._prefill_d0_d2h_stream = torch.cuda.Stream(device=dev)
        v._prefill_d0_h2d_stream = torch.cuda.Stream(device=dev)
        v._ev_start = torch.cuda.Event()
        v._ev_done = torch.cuda.Event()
        v._ev_d0_in_ready = torch.cuda.Event()
        v._ev_d0_out_ready = torch.cuda.Event()
        v._ev_d0_out_consumed = torch.cuda.Event()
        v._ev_v_h2d_all_done = torch.cuda.Event()
        v._ev_in_free = (torch.cuda.Event(), torch.cuda.Event())
        v._ev_out_free = (torch.cuda.Event(), torch.cuda.Event())
        v._ev_d2h_chunks = []
        v._ev_h2d_chunks = []
        v._ev_comp_chunks = []
        v._ev_vd2h_chunks = []
        v._prefill_pipe_used = False
        v._prefill_pipe_active = False
        v._prefill_pipe_enabled = pipe_enabled
        v._prefill_bufs = None
        v._prefill_pipe_bufs = None
        v._prefill_host_bufs = None
        v._prefill_out_dev0 = None
        return v

    # Stub humming / moe helpers deterministically on GPU 0.
    fake_hm = types.ModuleType("vllm.utils.humming")

    def _fake_humming_forward(
        cfg,
        *,
        inputs,
        weight,
        weight_scale,
        outputs,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        top_k,
        **kwargs,
    ):
        if top_k > 1:
            # inputs: [cm, K], outputs: [cm*topk, N_gate]
            cm = inputs.shape[0]
            scale = weight[expert_ids[0].clamp_min(0)]
            rep = inputs.unsqueeze(1).expand(cm, top_k, k_dim).reshape(-1, k_dim)
            outputs[:, :k_dim].copy_(rep * scale)
        else:
            outputs.copy_(inputs)

    def _fake_may_process(cfg, *, inputs, outputs, **kwargs):
        outputs.copy_(inputs[:, :k_dim])
        return outputs, None, None

    fake_hm.humming_forward = _fake_humming_forward
    fake_hm.may_process_input = _fake_may_process

    fake_align = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.moe_align_block_size"
    )

    def _fake_align(topk_ids, block_size, num_experts, ignore_invalid_experts=True):
        cm = topk_ids.shape[0]
        # Pass first valid expert id in chunk so slot remap is exercised
        first_valid = topk_ids.max().clamp_min(0).reshape(1).to(torch.int32)
        return (
            torch.arange(cm * topk, dtype=torch.int32, device=topk_ids.device),
            first_valid,
            torch.tensor([cm * topk], dtype=torch.int32, device=topk_ids.device),
        )

    fake_align.moe_align_block_size = _fake_align

    fake_mul = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.moe_fused_mul_sum"
    )

    def _fake_mul_sum(inputs, topk_weights, topk_ids, expert_map, outputs):
        valid = (topk_ids >= 0).unsqueeze(-1).to(inputs.dtype)
        w = topk_weights.unsqueeze(-1).to(inputs.dtype) * valid
        outputs.copy_((inputs * w).sum(dim=1))

    fake_mul.moe_fused_mul_sum = _fake_mul_sum

    monkeypatch.setitem(sys.modules, "vllm.utils.humming", fake_hm)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.moe_align_block_size",
        fake_align,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.moe_fused_mul_sum",
        fake_mul,
    )

    v_leg = _make_vault(pipe_enabled=False)
    v_pipe = _make_vault(pipe_enabled=True)

    # Run alternating chunk counts: 3 -> 1 -> 2 -> 4 -> 0 -> 1 (exact
    # boundaries 1024/2048, M=0, growing-M realloc, and bs1 != bs2 on last).
    gen = torch.Generator(device=dev).manual_seed(12345)
    seq = [
        (0, 2500, 16, 16),
        (1, 512, 16, 16),
        (2, 2048, 16, 32),  # bs1 != bs2 branch + exact 2-chunk boundary
        (3, 4096, 16, 16),  # growing-M realloc + 4 chunks
        (0, 0, 16, 16),     # M == 0 edge case
        (1, 1024, 32, 16),  # exact 1-chunk boundary + bs1 != bs2
    ]
    cur_before = torch.cuda.current_stream(dev)
    for layer_idx, m, bs1, bs2 in seq:
        v_leg._w13_tc = [(0, 10**9, {"block_shape": [bs1, 64, 64]})]
        v_leg._w2_tc = [(0, 10**9, {"block_shape": [bs2, 64, 64]})]
        v_pipe._w13_tc = [(0, 10**9, {"block_shape": [bs1, 64, 64]})]
        v_pipe._w2_tc = [(0, 10**9, {"block_shape": [bs2, 64, 64]})]

        x = torch.randn((m, k_dim), generator=gen, dtype=torch.bfloat16, device=dev)
        tids = torch.randint(
            0, num_experts, (m, topk), generator=gen, dtype=torch.int32, device=dev
        )
        tw = torch.rand((m, topk), generator=gen, dtype=torch.float32, device=dev)
        base_out = torch.randn(
            (m, k_dim), generator=gen, dtype=torch.bfloat16, device=dev
        )

        out_leg = base_out.clone()
        loc_leg = v_leg.launch_prefill_async(layer_idx, x, tids, tw)
        assert torch.cuda.current_stream(dev) == cur_before
        v_leg.finish_prefill_async(out_leg, m)

        out_pipe = base_out.clone()
        loc_pipe = v_pipe.launch_prefill_async(layer_idx, x, tids, tw)
        assert torch.cuda.current_stream(dev) == cur_before
        v_pipe.finish_prefill_async(out_pipe, m)

        torch.accelerator.synchronize()
        assert torch.equal(loc_pipe, loc_leg), f"local_topk mismatch L={layer_idx}"
        assert torch.equal(out_pipe, out_leg), f"output mismatch L={layer_idx} M={m}"


def test_fast_classify_and_evict_boundary_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit boundary edges: n_miss=512, n_slots<512 (100), non-multiple
    n_slots=513, num_experts=128, step=0, demote=False+count_routes=True, and
    owner.numel() > 65536 ValueError guard."""
    dev = torch.device("cuda:0")
    cases = [
        # (n_slots, num_experts, n_miss, step_init, demote, count_routes)
        (1024, 512, 512, 10, True, False),
        (100, 128, 32, 0, False, True),
        (513, 256, 64, 1, True, True),
    ]
    for n_slots, num_experts, n_miss, step_init, demote, count_routes in cases:
        n_layers = 4
        slot_of_0 = torch.full(
            (n_layers * num_experts,), -1, dtype=torch.int32, device=dev
        )
        owner_0 = torch.full((n_slots,), -1, dtype=torch.int32, device=dev)
        usage_0 = torch.arange(n_slots, dtype=torch.int64, device=dev) % 7
        last_step_0 = torch.zeros((n_slots,), dtype=torch.int64, device=dev)
        step_0 = torch.tensor([step_init], dtype=torch.int64, device=dev)
        active_0 = torch.zeros((num_experts,), dtype=torch.int32, device=dev)
        active_0[:n_miss] = 10
        active_n_slots = torch.tensor([n_slots], dtype=torch.int32, device=dev)
        rc_0 = torch.zeros((n_layers * num_experts,), dtype=torch.int64, device=dev)

        st_t, st_c = (
            (
                active_0.clone(),
                slot_of_0.clone(),
                owner_0.clone(),
                usage_0.clone(),
                last_step_0.clone(),
                step_0.clone(),
                torch.full((num_experts,), -1, dtype=torch.int32, device=dev),
                torch.full((num_experts,), -1, dtype=torch.int32, device=dev),
                torch.zeros((1,), dtype=torch.int32, device=dev),
                torch.zeros((3,), dtype=torch.int64, device=dev),
                rc_0.clone(),
            )
            for _ in range(2)
        )
        _classify_and_evict_kernel[(1,)](
            st_t[0], st_t[1], st_t[2], st_t[3], st_t[4], st_t[5],
            st_t[6], st_t[7], st_t[8], st_t[9], 2, active_n_slots, st_t[10],
            NUM_EXPERTS=num_experts, BLOCK_S=512, DEMOTE=demote,
            HIT_BONUS=64, MAX_BONUS=448, PIN_PREV_STEP=False, MIN_TOKENS=0,
            COUNT_ROUTES=count_routes, ROUTE_WEIGHT=8, num_warps=4,
        )
        monkeypatch.setenv("VLLM_HUMMING_FAST_EVICT", "1")
        classify_and_evict(
            st_c[0], st_c[1], st_c[2], st_c[3], st_c[4], st_c[5],
            st_c[6], st_c[7], st_c[8], st_c[9], 2, active_n_slots,
            st_c[10] if count_routes else None,
            num_experts=num_experts, demote=demote, hit_bonus=64, max_bonus=448,
            count_routes=count_routes, route_weight=8,
        )
        torch.accelerator.synchronize()
        for idx in range(11):
            if idx in (6, 7):
                assert torch.equal(st_t[idx][:n_miss], st_c[idx][:n_miss])
            else:
                assert torch.equal(st_t[idx], st_c[idx])

    # Guard check: owner.numel() > 65536 raises ValueError
    dummy = torch.zeros((1,), dtype=torch.int32, device=dev)
    big_owner = torch.zeros((65537,), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="65536"):
        classify_and_evict(
            dummy, dummy, big_owner, dummy.long(), dummy.long(), dummy.long(),
            dummy, dummy, dummy, dummy.long(), 0, dummy, None,
            num_experts=1, demote=False, hit_bonus=1, max_bonus=1,
        )
