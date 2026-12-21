"""Hardware-aware automatic pipeline-parallel topology planning.

Probes local GPU memory and PCIe host-to-device bandwidth, then plans
per-rank layer partitions and CPU offload amounts for heterogeneous
(e.g. hybrid MoE) models.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger

logger = init_logger(__name__)

_CACHED_PLAN: PPTopologyPlan | None = None


@dataclass
class PPTopologyPlan:
    """Result of automatic PP topology planning."""

    partitions: list[int]
    offload_gb_per_rank: list[float]
    offload_params_per_rank: list[set[str]]
    required_kv_gib_per_rank: list[float]
    rank_stats: list[dict[str, Any]]


def get_cached_pp_topology_plan() -> PPTopologyPlan | None:
    return _CACHED_PLAN


def _probe_local_gpu(gpu_memory_utilization: float) -> dict[str, Any]:
    """Probe local GPU memory capacity and PCIe H2D bandwidth."""
    device = torch.cuda.current_device()
    name = torch.cuda.get_device_name(device)
    free_b, total_b = torch.cuda.mem_get_info(device)
    external_used = max(0, total_b - free_b)
    vram_cap_b = max(0, int(total_b * gpu_memory_utilization) - external_used)

    # Measure pinned host-to-device copy bandwidth.
    size = 64 * 1024 * 1024
    try:
        cpu = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    except Exception:
        cpu = torch.empty(size, dtype=torch.uint8)
    gpu = torch.empty(size, dtype=torch.uint8, device=device)
    gpu.copy_(cpu, non_blocking=False)
    torch.cuda.synchronize()
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        gpu.copy_(cpu, non_blocking=False)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    avg_s = sum(timings) / len(timings)
    pcie_h2d_gbps = (size / 1e9) / avg_s
    del cpu, gpu
    torch.cuda.empty_cache()

    return {
        "device_name": name,
        "free_gib": free_b / 1024**3,
        "total_gib": total_b / 1024**3,
        "external_used_gib": external_used / 1024**3,
        "vram_cap_gib": vram_cap_b / 1024**3,
        "pcie_h2d_gbps": pcie_h2d_gbps,
    }


def _estimate_external_draft_cost(
    vllm_config: VllmConfig,
    embed_gib: float,
    max_len: int,
    max_seqs: int,
) -> tuple[float, float]:
    """Estimate draft weight/KV GiB for external speculative draft models."""
    spec = vllm_config.speculative_config
    if (
        spec is None
        or spec.draft_model_config is None
        or spec.method == "mtp"
    ):
        return 0.0, 0.0

    draft_hf = spec.draft_model_config.hf_text_config
    hidden = draft_hf.hidden_size
    inter = getattr(draft_hf, "intermediate_size", hidden * 4)
    n_heads = draft_hf.num_attention_heads
    n_kv_heads = getattr(draft_hf, "num_key_value_heads", 1)
    head_dim = getattr(draft_hf, "head_dim", hidden // n_heads)

    # Weights: sum local safetensors shards, else estimate analytically.
    if spec.model is not None and os.path.isdir(spec.model):
        draft_gib = sum(
            os.path.getsize(os.path.join(root, name))
            for root, _, files in os.walk(spec.model)
            for name in files
            if name.endswith(".safetensors")
        ) / 1024**3
    else:
        draft_gib = (
            draft_hf.num_hidden_layers
            * (
                3 * hidden * inter
                + hidden * (n_heads + 2 * n_kv_heads) * head_dim
                + n_heads * head_dim * hidden
            )
            * 2
            / 1024**3
        )
    q = str(spec.quantization or "").lower()
    if "4" in q:
        draft_gib *= 0.35
    elif "8" in q:
        draft_gib *= 0.58
    if (
        vllm_config.parallel_config.pipeline_parallel_size > 1
        and spec.uses_target_hidden_states
    ):
        # Last PP rank keeps target embed_tokens for hidden-state drafters.
        draft_gib += embed_gib

    # Reserve 0.65 GiB for PyTorch activation/reservation overhead.
    draft_gib += 0.65

    # KV cache: per-layer effective token span, 1 byte/elem for fp8.
    draft_kv_dtype = (
        spec.kv_cache_dtype or vllm_config.cache_config.cache_dtype
    )
    kv_bytes = 1 if "fp8" in str(draft_kv_dtype) else 2
    layer_types = getattr(draft_hf, "layer_types", None)
    sliding_window = getattr(draft_hf, "sliding_window", None)
    full_cap = int(os.environ.get("VLLM_DFLASH_FULL_ATTN_WINDOW", "0"))
    draft_kv_gib = 0.0
    for i in range(draft_hf.num_hidden_layers):
        if (
            layer_types is not None
            and i < len(layer_types)
            and layer_types[i] == "sliding_attention"
        ):
            span = min(max_len, max_seqs * (sliding_window or 4096))
        elif full_cap > 0:
            span = min(max_len, max_seqs * full_cap)
        else:
            span = max_len
        draft_kv_gib += (span * 2 * kv_bytes * n_kv_heads * head_dim) / 1024**3

    return draft_gib, draft_kv_gib


def _estimate_model_block_costs(
    vllm_config: VllmConfig,
) -> tuple[list[float], list[float], list[float], float, float, float, float]:
    """Estimate per-layer weight/MoE/KV costs and global costs.

    Returns (block_weight_gib, block_moe_gib, block_kv_gib, embed_gib,
    lm_head_gib, mtp_gib, mtp_kv_gib).
    """
    hf = vllm_config.model_config.hf_text_config
    max_len = vllm_config.model_config.max_model_len
    max_seqs = vllm_config.scheduler_config.max_num_seqs
    kv_dtype = vllm_config.cache_config.cache_dtype

    if getattr(hf, "hybrid_layer_pattern", None):
        from vllm.models.mistral.common.layer_pattern import (
            parse_hybrid_layer_pattern,
        )

        mixers, ffns = parse_hybrid_layer_pattern(hf.hybrid_layer_pattern)
        hidden = hf.hidden_size
        vocab = hf.vocab_size
        inter = getattr(hf, "intermediate_size", hidden * 4)
        n_heads = hf.num_attention_heads
        n_kv_heads = getattr(hf, "num_key_value_heads", 1)
        head_dim = getattr(hf, "head_dim", hidden // n_heads)
        n_exp = getattr(hf, "n_routed_experts", 0)
        moe_inter = getattr(hf, "moe_intermediate_size", 0)
        moe_latent = getattr(hf, "moe_latent_size", hidden)
        n_shared = getattr(hf, "n_shared_experts", 0)
        k_heads = getattr(hf, "linear_num_key_heads", 24)
        v_heads = getattr(hf, "linear_num_value_heads", 24)
        k_dim = getattr(hf, "linear_key_head_dim", 128)
        v_dim = getattr(hf, "linear_value_head_dim", 64)
        n_hh = getattr(hf, "linear_num_householder", 1)

        embed_gib = (vocab * hidden * 2) / 1024**3
        lm_head_gib = embed_gib
        mxfp4_exp_gib = (
            n_exp * 2 * moe_inter * moe_latent * (17.0 / 32.0)
        ) / 1024**3
        shared_gib = (
            n_shared * 2 * hidden * moe_inter * 1.03125
            + 2 * hidden * moe_latent * 2
            + hidden * n_exp * 4
        ) / 1024**3
        dense_gib = (2 * hidden * inter * 1.03125) / 1024**3
        gdp_gib = (
            hidden
            * (k_heads * k_dim * (1 + n_hh) + v_heads * v_dim * n_hh + v_heads * v_dim)
            * 2
            + v_heads * v_dim * hidden * 2
        ) / 1024**3
        mqa_gib = (
            (hidden * (n_heads + 2 * n_kv_heads) * head_dim
             + n_heads * head_dim * hidden)
            * 1.03125
        ) / 1024**3
        if kv_dtype == "fp8_ds_mla":
            kv_mqa_gib = (max_len * (528 + 132)) / 1024**3
        else:
            kv_mqa_gib = (max_len * 2 * n_kv_heads * head_dim * 2) / 1024**3
        kv_gdp_gib = (max_seqs * 6 * v_heads * v_dim * k_dim * 4) / 1024**3

        has_mtp = (
            vllm_config.speculative_config is not None
            and vllm_config.speculative_config.method == "mtp"
        )
        if has_mtp:
            mtp_gib = mxfp4_exp_gib + shared_gib + mqa_gib
            mtp_kv_gib = kv_mqa_gib
        else:
            mtp_gib, mtp_kv_gib = _estimate_external_draft_cost(
                vllm_config, embed_gib, max_len, max_seqs
            )

        block_weight_gib, block_moe_gib, block_kv_gib = [], [], []
        for m, f in zip(mixers, ffns):
            w = (gdp_gib if m == "linear_attention" else mqa_gib) + (
                mxfp4_exp_gib + shared_gib
                if f == "moe"
                else (dense_gib if f == "dense" else 0.0)
            )
            moe = mxfp4_exp_gib if f == "moe" else 0.0
            kv = kv_gdp_gib if m == "linear_attention" else kv_mqa_gib
            block_weight_gib.append(w)
            block_moe_gib.append(moe)
            block_kv_gib.append(kv)
        return (
            block_weight_gib,
            block_moe_gib,
            block_kv_gib,
            embed_gib,
            lm_head_gib,
            mtp_gib,
            mtp_kv_gib,
        )

    # Uniform fallback for dense transformer architectures.
    hidden = hf.hidden_size
    vocab = hf.vocab_size
    inter = getattr(hf, "intermediate_size", hidden * 4)
    n_heads = hf.num_attention_heads
    n_kv_heads = getattr(hf, "num_key_value_heads", 1)
    head_dim = getattr(hf, "head_dim", hidden // n_heads)
    n_layers = hf.num_hidden_layers

    embed_gib = (vocab * hidden * 2) / 1024**3
    lm_head_gib = embed_gib
    if kv_dtype == "fp8_ds_mla":
        kv_mqa_gib = (max_len * (528 + 132)) / 1024**3
    else:
        kv_mqa_gib = (max_len * 2 * n_kv_heads * head_dim * 2) / 1024**3

    attn_bytes = (
        hidden * (n_heads + 2 * n_kv_heads) * head_dim * 2
        + n_heads * head_dim * hidden * 2
    )
    mlp_bytes = 3 * hidden * inter * 2
    block_weight_gib = [(attn_bytes + mlp_bytes) / 1024**3] * n_layers
    block_moe_gib = [0.0] * n_layers
    block_kv_gib = [kv_mqa_gib] * n_layers
    mtp_gib, mtp_kv_gib = _estimate_external_draft_cost(
        vllm_config, embed_gib, max_len, max_seqs
    )
    return (
        block_weight_gib,
        block_moe_gib,
        block_kv_gib,
        embed_gib,
        lm_head_gib,
        mtp_gib,
        mtp_kv_gib,
    )


def _greedy_contiguous_cut(n_blocks: int, weights: list[float]) -> list[int]:
    """Split n_blocks into contiguous chunks proportional to weights.

    Every rank receives at least one block (when n_blocks >= len(weights)).
    """
    pp_size = len(weights)
    if n_blocks <= pp_size:
        return [1] * n_blocks + [0] * (pp_size - n_blocks)

    total = sum(weights)
    cumulative = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cumulative.append(acc)

    boundaries = []
    prev = 0
    for r in range(pp_size - 1):
        b = int(round(cumulative[r] * n_blocks))
        b = max(b, prev + 1, r + 1)
        b = min(b, n_blocks - (pp_size - 1 - r))
        boundaries.append(b)
        prev = b

    partitions = [boundaries[0]]
    partitions.extend(boundaries[i] - boundaries[i - 1] for i in range(1, len(boundaries)))
    partitions.append(n_blocks - boundaries[-1])
    return partitions


def plan_pp_topology(vllm_config: VllmConfig) -> PPTopologyPlan:
    """Plan PP partitions and per-rank offload based on probed hardware."""
    global _CACHED_PLAN
    if _CACHED_PLAN is not None:
        return _CACHED_PLAN

    pp_group = get_pp_group()
    pp_size = pp_group.world_size
    pp_rank = pp_group.rank_in_group

    local_stat = _probe_local_gpu(vllm_config.cache_config.gpu_memory_utilization)
    all_stats = [None] * pp_size
    torch.distributed.all_gather_object(all_stats, local_stat, group=pp_group.cpu_group)

    (block_weight_gib, block_moe_gib, block_kv_gib, embed_gib, lm_head_gib,
     mtp_gib, mtp_kv_gib) = _estimate_model_block_costs(vllm_config)
    n_blocks = len(block_weight_gib)
    runtime_overhead = [3.6 if r == pp_size - 1 else 2.4 for r in range(pp_size)]

    max_bw = max(s["pcie_h2d_gbps"] for s in all_stats)
    slow = [s["pcie_h2d_gbps"] < 0.5 * max_bw for s in all_stats]
    if all(slow):
        slow = [False] * pp_size

    endcap_w = [0.0] * pp_size
    endcap_kv = [0.0] * pp_size
    endcap_w[-1] = lm_head_gib + mtp_gib
    endcap_kv[-1] = mtp_kv_gib

    if pp_size == 2 and slow[0] != slow[1]:
        # Asymmetric case: pack as many layers as fit on the slow rank.
        if slow[0]:
            cap = max(1.0, all_stats[0]["vram_cap_gib"] - runtime_overhead[0])
            cum_w = cum_kv = 0.0
            count = 0
            while count < n_blocks - 1:
                nxt = block_weight_gib[count] + block_kv_gib[count]
                if count > 0 and cum_w + cum_kv + nxt > cap:
                    break
                cum_w += block_weight_gib[count]
                cum_kv += block_kv_gib[count]
                count += 1
            partitions = [count, n_blocks - count]
        else:
            cap = max(
                1.0,
                all_stats[1]["vram_cap_gib"]
                - endcap_w[1]
                - endcap_kv[1]
                - runtime_overhead[1],
            )
            cum_w = cum_kv = 0.0
            count = 0
            while count < n_blocks - 1:
                idx = n_blocks - 1 - count
                nxt = block_weight_gib[idx] + block_kv_gib[idx]
                if count > 0 and cum_w + cum_kv + nxt > cap:
                    break
                cum_w += block_weight_gib[idx]
                cum_kv += block_kv_gib[idx]
                count += 1
            partitions = [n_blocks - count, count]
    else:
        weights = [
            max(
                1.0,
                s["vram_cap_gib"] - endcap_w[i] - endcap_kv[i] - runtime_overhead[i],
            )
            for i, s in enumerate(all_stats)
        ]
        partitions = _greedy_contiguous_cut(n_blocks, weights)

    use_expert_cache = os.getenv('VLLM_HUMMING_EXPERT_CACHE',
                              'auto').strip().lower() != '0'

    offload_gb_per_rank = []
    offload_params_per_rank = []
    required_kv_gib_per_rank = []
    start = 0
    for r in range(pp_size):
        end = start + partitions[r]
        total_w = sum(block_weight_gib[start:end]) + endcap_w[r]
        total_kv = sum(block_kv_gib[start:end]) + endcap_kv[r]
        total_moe = sum(block_moe_gib[start:end])
        cap = all_stats[r]["vram_cap_gib"]
        deficit_no_embed = (total_w + total_kv + runtime_overhead[r]) - cap
        required_kv_gib_per_rank.append(total_kv)

        if r == 0:
            need_embed_offload = (
                total_w + embed_gib + total_kv + runtime_overhead[r]
            ) > cap
            if deficit_no_embed > 0 and total_moe > 0:
                if use_expert_cache:
                    offload_gb = total_moe * 1.15 + embed_gib + 1.0
                    params = {
                        "embed_tokens", "w13_weight", "w2_weight",
                        "w13_weight_scale", "w2_weight_scale"
                    }
                else:
                    offload_gb = min(
                        total_moe + embed_gib,
                        deficit_no_embed + embed_gib + 0.5
                    )
                    params = {"embed_tokens", "w13_weight", "w2_weight"}
            elif need_embed_offload and embed_gib > 0:
                offload_gb = embed_gib + 0.1
                params = {"embed_tokens"}
            else:
                offload_gb = 0.0
                params = set()
        else:
            if deficit_no_embed > 0 and total_moe > 0:
                if use_expert_cache:
                    offload_gb = total_moe * 1.15 + 1.0
                    params = {
                        "w13_weight", "w2_weight",
                        "w13_weight_scale", "w2_weight_scale"
                    }
                else:
                    offload_gb = min(total_moe, deficit_no_embed + 0.5)
                    params = {"w13_weight", "w2_weight"}
            else:
                offload_gb = 0.0
                params = set()

        offload_gb_per_rank.append(offload_gb)
        offload_params_per_rank.append(params)
        start = end

    plan = PPTopologyPlan(partitions, offload_gb_per_rank, offload_params_per_rank,
                           required_kv_gib_per_rank, all_stats)
    _CACHED_PLAN = plan

    if pp_rank == 0:
        for r in range(pp_size):
            s = all_stats[r]
            logger.info(
                "PP rank %d: %s, vram_cap=%.2f GiB, pcie_h2d=%.2f GB/s, "
                "partitions=%d, offload=%.2f GiB params=%s",
                r,
                s["device_name"],
                s["vram_cap_gib"],
                s["pcie_h2d_gbps"],
                partitions[r],
                offload_gb_per_rank[r],
                sorted(offload_params_per_rank[r]),
            )
    return plan
