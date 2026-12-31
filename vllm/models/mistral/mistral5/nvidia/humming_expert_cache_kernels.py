from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_FAST_EVICT_LIB: ctypes.CDLL | None = None
_FAST_EVICT_FAILED = False


def _fast_evict_enabled() -> bool:
    return os.getenv("VLLM_HUMMING_FAST_EVICT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _load_or_build_classify_evict_lib() -> ctypes.CDLL | None:
    """Compile and cache humming_classify_evict.cu into ~/.cache/vllm/."""
    global _FAST_EVICT_LIB, _FAST_EVICT_FAILED
    if _FAST_EVICT_LIB is not None:
        return _FAST_EVICT_LIB
    if _FAST_EVICT_FAILED or not torch.cuda.is_available():
        return None
    try:
        from vllm.models.mistral.mistral5.nvidia.sm86_df12 import _find_nvcc

        nvcc = _find_nvcc()
        if not nvcc:
            _FAST_EVICT_FAILED = True
            return None
        src = Path(__file__).with_name("humming_classify_evict.cu")
        if not src.exists():
            _FAST_EVICT_FAILED = True
            return None
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
        cache_dir = Path.home() / ".cache" / "vllm" / "humming_classify_evict"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"humming_classify_evict_{arch}_{digest}.so"
        if not so_path.exists():
            tmp_path = cache_dir / f"{so_path.name}.tmp.{os.getpid()}"
            cmd = [
                nvcc,
                "-O3",
                f"-arch={arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(src),
                "-o",
                str(tmp_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_path, so_path)
        lib = ctypes.CDLL(str(so_path))
        fn = lib.humming_classify_and_evict_cuda
        fn.argtypes = (
            [ctypes.c_void_p] * 12
            + [ctypes.c_int32] * 9
            + [ctypes.c_void_p]
        )
        fn.restype = ctypes.c_int
        _FAST_EVICT_LIB = lib
        return lib
    except Exception as exc:
        logger.warning(
            "Failed to build humming_classify_evict CUDA kernel, "
            "falling back to Triton: %s",
            exc,
        )
        _FAST_EVICT_FAILED = True
        return None


def classify_and_evict(
    active_buf: torch.Tensor,
    slot_of: torch.Tensor,
    owner: torch.Tensor,
    usage: torch.Tensor,
    last_step: torch.Tensor,
    step: torch.Tensor,
    fetch_slots: torch.Tensor,
    fetch_experts: torch.Tensor,
    fetch_count: torch.Tensor,
    stats: torch.Tensor,
    layer_idx: int,
    active_n_slots_dev: torch.Tensor,
    route_counts: torch.Tensor | None,
    *,
    num_experts: int,
    demote: bool,
    hit_bonus: int,
    max_bonus: int,
    pin_prev_step: bool = False,
    min_tokens: int = 0,
    count_routes: bool = False,
    route_weight: int = 1,
) -> None:
    """Dispatch fast single-pass CUDA classify+evict (fallback to Triton)."""
    if owner.numel() > 65536:
        raise ValueError(
            f"classify_and_evict supports at most 65536 slots, got {owner.numel()}"
        )
    if _fast_evict_enabled() and 0 < num_experts <= 512:
        lib = _load_or_build_classify_evict_lib()
        if lib is not None:
            stream = torch.cuda.current_stream(active_buf.device).cuda_stream
            rc_ptr = (
                route_counts.data_ptr()
                if (count_routes and route_counts is not None)
                else 0
            )
            rc = lib.humming_classify_and_evict_cuda(
                ctypes.c_void_p(active_buf.data_ptr()),
                ctypes.c_void_p(slot_of.data_ptr()),
                ctypes.c_void_p(owner.data_ptr()),
                ctypes.c_void_p(usage.data_ptr()),
                ctypes.c_void_p(last_step.data_ptr()),
                ctypes.c_void_p(step.data_ptr()),
                ctypes.c_void_p(fetch_slots.data_ptr()),
                ctypes.c_void_p(fetch_experts.data_ptr()),
                ctypes.c_void_p(fetch_count.data_ptr()),
                ctypes.c_void_p(stats.data_ptr()),
                ctypes.c_void_p(active_n_slots_dev.data_ptr()),
                ctypes.c_void_p(rc_ptr),
                int(layer_idx),
                int(num_experts),
                1 if demote else 0,
                int(hit_bonus),
                int(max_bonus),
                1 if pin_prev_step else 0,
                int(min_tokens),
                1 if count_routes else 0,
                int(route_weight),
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(
                    f"humming_classify_and_evict_cuda failed (rc={rc})"
                )
            return

    _classify_and_evict_kernel[(1,)](
        active_buf,
        slot_of,
        owner,
        usage,
        last_step,
        step,
        fetch_slots,
        fetch_experts,
        fetch_count,
        stats,
        layer_idx,
        active_n_slots_dev,
        route_counts if route_counts is not None else stats,
        NUM_EXPERTS=num_experts,
        BLOCK_S=512,
        DEMOTE=demote,
        HIT_BONUS=hit_bonus,
        MAX_BONUS=max_bonus,
        PIN_PREV_STEP=pin_prev_step,
        MIN_TOKENS=min_tokens,
        COUNT_ROUTES=count_routes,
        ROUTE_WEIGHT=route_weight,
        num_warps=4,
    )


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
    COPY_MODE: tl.constexpr = 0,
):
    # COPY_MODE: 0 = all 4 tensors, 1 = w13+s13 only, 2 = w2+s2 only.
    n_fetch = tl.load(fetch_count_ptr)
    if n_fetch <= 0:
        return
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    chunks_w13 = tl.cdiv(w13_elems, BLOCK_W) if COPY_MODE != 2 else 0
    chunks_w2 = tl.cdiv(w2_elems, BLOCK_W) if COPY_MODE != 1 else 0
    chunks_s13 = tl.cdiv(s13_elems, BLOCK_S) if COPY_MODE != 2 else 0
    chunks_s2 = tl.cdiv(s2_elems, BLOCK_S) if COPY_MODE != 1 else 0
    chunks_per_exp = chunks_w13 + chunks_w2 + chunks_s13 + chunks_s2
    if chunks_per_exp <= 0:
        return
    total_chunks = n_fetch * chunks_per_exp
    c = pid
    while c < total_chunks:
        fi = c // chunks_per_exp
        rem = c % chunks_per_exp
        e = tl.load(fetch_experts_ptr + fi).to(tl.int64)
        sl = tl.load(fetch_slots_ptr + fi).to(tl.int64)
        if COPY_MODE != 2 and rem < chunks_w13:
            offs1 = rem * BLOCK_W + tl.arange(0, BLOCK_W)
            m1 = offs1 < w13_elems
            tl.store(dst_w13_ptr + sl * w13_elems + offs1, tl.load(src_w13_ptr + e * w13_elems + offs1, mask=m1, eviction_policy="evict_first"), mask=m1, cache_modifier=".wt")
        elif COPY_MODE != 1 and rem < chunks_w13 + chunks_w2:
            r2 = rem - chunks_w13
            offs2 = r2 * BLOCK_W + tl.arange(0, BLOCK_W)
            m2 = offs2 < w2_elems
            tl.store(dst_w2_ptr + sl * w2_elems + offs2, tl.load(src_w2_ptr + e * w2_elems + offs2, mask=m2, eviction_policy="evict_first"), mask=m2, cache_modifier=".wt")
        elif COPY_MODE != 2 and rem < chunks_w13 + chunks_w2 + chunks_s13:
            r3 = rem - chunks_w13 - chunks_w2
            offs3 = r3 * BLOCK_S + tl.arange(0, BLOCK_S)
            m3 = offs3 < s13_elems
            tl.store(dst_s13_ptr + sl * s13_elems + offs3, tl.load(src_s13_ptr + e * s13_elems + offs3, mask=m3, eviction_policy="evict_first"), mask=m3, cache_modifier=".wt")
        elif COPY_MODE != 1:
            r4 = rem - chunks_w13 - chunks_w2 - chunks_s13
            offs4 = r4 * BLOCK_S + tl.arange(0, BLOCK_S)
            m4 = offs4 < s2_elems
            tl.store(dst_s2_ptr + sl * s2_elems + offs4, tl.load(src_s2_ptr + e * s2_elems + offs4, mask=m4, eviction_policy="evict_first"), mask=m4, cache_modifier=".wt")
        c += num_progs
