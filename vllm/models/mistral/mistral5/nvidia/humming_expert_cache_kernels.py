from __future__ import annotations
from vllm.triton_utils import tl, triton


@triton.jit
def _mark_active_kernel(
    topk_ids_ptr, active_ptr, num_routes, NUM_EXPERTS: tl.constexpr, BLOCK_R: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = offs < num_routes
    eid = tl.load(topk_ids_ptr + offs, mask=m, other=-1)
    valid = m & (eid >= 0) & (eid < NUM_EXPERTS)
    # Token counts gate recency refresh, so rare prefill hits stay cold.
    tl.atomic_add(active_ptr + eid, 1, mask=valid)


@triton.jit
def _classify_and_evict_kernel(
    active_ptr, slot_of_ptr, owner_ptr, usage_ptr, last_step_ptr, step_ptr,
    fetch_slots_ptr, fetch_experts_ptr, fetch_count_ptr, stats_ptr,
    layer_idx, active_n_slots_ptr, route_counts_ptr,
    NUM_EXPERTS: tl.constexpr, BLOCK_S: tl.constexpr, DEMOTE: tl.constexpr,
    HIT_BONUS: tl.constexpr, MAX_BONUS: tl.constexpr,
    PIN_PREV_STEP: tl.constexpr = False,
    MIN_TOKENS: tl.constexpr = 0,
    COUNT_ROUTES: tl.constexpr = False, ROUTE_WEIGHT: tl.constexpr = 1,
):
    # Load dynamic pool size so CUDA-graph captures observe growth/shrink.
    n_slots = tl.load(active_n_slots_ptr)
    cur_step = tl.load(step_ptr) + 1
    cur_step = tl.maximum(cur_step, 2)
    tl.store(step_ptr, cur_step)

    e_offs = tl.arange(0, NUM_EXPERTS)
    cnt = tl.load(active_ptr + e_offs)
    is_active = cnt != 0
    freq_cutoff = MIN_TOKENS > 0

    layer_base = layer_idx * NUM_EXPERTS
    if COUNT_ROUTES:
        rc = tl.load(route_counts_ptr + layer_base + e_offs)
        rc = rc + tl.where(is_active, ROUTE_WEIGHT, 0).to(tl.int64)
        tl.store(route_counts_ptr + layer_base + e_offs, rc)
    s = tl.load(slot_of_ptr + layer_base + e_offs)
    is_hit = is_active & (s >= 0)
    is_miss = is_active & (s < 0)

    # Pin hit slots for this layer call: last_step prevents this layer's own
    # miss-eviction loop from swapping out a live hit expert mid-call.
    tl.store(last_step_ptr + s, cur_step, mask=is_hit)
    if not DEMOTE:
        old_u = tl.load(usage_ptr + s, mask=is_hit, other=cur_step)
        boosted = tl.minimum(
            cur_step + MAX_BONUS, tl.maximum(old_u, cur_step) + HIT_BONUS
        )
        tl.store(usage_ptr + s, boosted, mask=is_hit)
    elif freq_cutoff:
        old_u = tl.load(usage_ptr + s, mask=is_hit, other=cur_step)
        tl.store(
            usage_ptr + s, tl.maximum(old_u, cur_step),
            mask=is_hit & (cnt >= MIN_TOKENS),
        )

    miss_idx = tl.cumsum(is_miss.to(tl.int32), axis=0) - 1
    n_miss = tl.sum(is_miss.to(tl.int32), axis=0)
    n_active = tl.sum(is_active.to(tl.int32), axis=0)
    tl.store(fetch_experts_ptr + miss_idx, e_offs.to(tl.int32), mask=is_miss)
    tl.debug_barrier()

    INF_KEY: tl.constexpr = 4611686018427387903
    s_base_offs = tl.arange(0, BLOCK_S)
    evict_cutoff = cur_step - 1 if PIN_PREV_STEP else cur_step
    for i in range(n_miss):
        best_key = tl.full((), INF_KEY, dtype=tl.int64)
        s0 = 0
        while s0 < n_slots:
            so = s0 + s_base_offs
            sm = so < n_slots
            ls = tl.load(last_step_ptr + so, mask=sm, other=cur_step)
            u = tl.load(usage_ptr + so, mask=sm, other=INF_KEY)
            eligible = sm & (ls < evict_cutoff)
            key = tl.where(eligible, (u << 16) | so.to(tl.int64), INF_KEY)
            best_key = tl.minimum(best_key, tl.min(key, axis=0))
            s0 += BLOCK_S
        best_slot = (best_key & 65535).to(tl.int32)
        e = tl.load(fetch_experts_ptr + i)
        miss_score = cur_step
        if DEMOTE:
            miss_score = tl.full((), 1, dtype=tl.int64)
        if freq_cutoff:
            miss_score = tl.where(
                tl.load(active_ptr + e) >= MIN_TOKENS, cur_step, miss_score
            )
        old_owner = tl.load(owner_ptr + best_slot)
        if old_owner >= 0:
            tl.store(slot_of_ptr + old_owner, -1)
        new_owner = layer_base + e
        tl.store(owner_ptr + best_slot, new_owner)
        tl.store(slot_of_ptr + new_owner, best_slot)
        tl.store(last_step_ptr + best_slot, cur_step)
        tl.store(usage_ptr + best_slot, miss_score)
        tl.store(fetch_slots_ptr + i, best_slot)
        tl.debug_barrier()

    tl.store(fetch_count_ptr, n_miss)
    tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + 1)
    tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + n_active.to(tl.int64))
    tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + n_miss.to(tl.int64))
    tl.store(active_ptr + e_offs, 0)


@triton.jit
def _invalidate_tail_slots_kernel(
    slot_of_ptr, owner_ptr, usage_ptr, last_step_ptr, active_n_slots_ptr,
    new_n_slots, old_n_slots, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    s_base_offs = tl.arange(0, BLOCK_S)
    s0 = new_n_slots
    while s0 < old_n_slots:
        s = s0 + s_base_offs
        m = s < old_n_slots
        old_owner = tl.load(owner_ptr + s, mask=m, other=-1)
        tl.store(slot_of_ptr + old_owner, -1, mask=m & (old_owner >= 0))
        tl.store(owner_ptr + s, -1, mask=m)
        tl.store(usage_ptr + s, 0, mask=m)
        tl.store(last_step_ptr + s, 0, mask=m)
        s0 += BLOCK_S
    if pid == 0:
        tl.store(active_n_slots_ptr, new_n_slots)


@triton.jit
def _fetch_experts_kernel(
    src_w13_ptr, dst_w13_ptr, w13_elems,
    src_w2_ptr, dst_w2_ptr, w2_elems,
    src_s13_ptr, dst_s13_ptr, s13_elems,
    src_s2_ptr, dst_s2_ptr, s2_elems,
    fetch_slots_ptr, fetch_experts_ptr, fetch_count_ptr,
    BLOCK_W: tl.constexpr, BLOCK_S: tl.constexpr,
):
    n_fetch = tl.load(fetch_count_ptr)
    if n_fetch <= 0:
        return
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    chunks_w13 = tl.cdiv(w13_elems, BLOCK_W)
    chunks_w2 = tl.cdiv(w2_elems, BLOCK_W)
    chunks_s13 = tl.cdiv(s13_elems, BLOCK_S)
    chunks_s2 = tl.cdiv(s2_elems, BLOCK_S)
    chunks_per_exp = chunks_w13 + chunks_w2 + chunks_s13 + chunks_s2
    total_chunks = n_fetch * chunks_per_exp
    c = pid
    while c < total_chunks:
        fi = c // chunks_per_exp
        rem = c % chunks_per_exp
        e = tl.load(fetch_experts_ptr + fi).to(tl.int64)
        sl = tl.load(fetch_slots_ptr + fi).to(tl.int64)
        if rem < chunks_w13:
            offs1 = rem * BLOCK_W + tl.arange(0, BLOCK_W)
            m1 = offs1 < w13_elems
            tl.store(dst_w13_ptr + sl * w13_elems + offs1, tl.load(src_w13_ptr + e * w13_elems + offs1, mask=m1, eviction_policy="evict_first"), mask=m1, cache_modifier=".wt")
        elif rem < chunks_w13 + chunks_w2:
            r2 = rem - chunks_w13
            offs2 = r2 * BLOCK_W + tl.arange(0, BLOCK_W)
            m2 = offs2 < w2_elems
            tl.store(dst_w2_ptr + sl * w2_elems + offs2, tl.load(src_w2_ptr + e * w2_elems + offs2, mask=m2, eviction_policy="evict_first"), mask=m2, cache_modifier=".wt")
        elif rem < chunks_w13 + chunks_w2 + chunks_s13:
            r3 = rem - chunks_w13 - chunks_w2
            offs3 = r3 * BLOCK_S + tl.arange(0, BLOCK_S)
            m3 = offs3 < s13_elems
            tl.store(dst_s13_ptr + sl * s13_elems + offs3, tl.load(src_s13_ptr + e * s13_elems + offs3, mask=m3, eviction_policy="evict_first"), mask=m3, cache_modifier=".wt")
        else:
            r4 = rem - chunks_w13 - chunks_w2 - chunks_s13
            offs4 = r4 * BLOCK_S + tl.arange(0, BLOCK_S)
            m4 = offs4 < s2_elems
            tl.store(dst_s2_ptr + sl * s2_elems + offs4, tl.load(src_s2_ptr + e * s2_elems + offs4, mask=m4, eviction_policy="evict_first"), mask=m4, cache_modifier=".wt")
        c += num_progs
