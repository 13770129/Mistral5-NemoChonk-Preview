# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-sync, CUDA-graph-safe cross-layer predictive routing oracle."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _oracle_select_prefetch_kernel(
    topk_ids_ptr,
    num_routes,
    oracle_next_ptr,
    slot_of_ptr,
    vault_slot_of_ptr,
    owner_ptr,
    usage_ptr,
    last_step_ptr,
    step_ptr,
    fetch_slots_ptr,
    fetch_experts_ptr,
    fetch_count_ptr,
    layer_idx,
    active_n_slots_ptr,
    NUM_EXPERTS: tl.constexpr,
    HAS_VAULT: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    next_layer = layer_idx + 1
    n_slots = tl.load(active_n_slots_ptr)
    cur_step = tl.load(step_ptr)
    scan_n = tl.minimum(num_routes, 40)

    pred_e = -1
    for i in range(0, 40):
        if i < scan_n and pred_e < 0:
            e = tl.load(topk_ids_ptr + i)
            if e >= 0 and e < NUM_EXPERTS:
                cand = tl.load(
                    oracle_next_ptr + layer_idx * NUM_EXPERTS + e
                ).to(tl.int32)
                if cand >= 0 and cand < NUM_EXPERTS:
                    nkey = next_layer * NUM_EXPERTS + cand
                    in_g0 = tl.load(slot_of_ptr + nkey) >= 0
                    in_v = (
                        tl.load(vault_slot_of_ptr + nkey) >= 0
                        if HAS_VAULT
                        else False
                    )
                    if not in_g0 and not in_v:
                        pred_e = cand

    if pred_e < 0 or n_slots <= 0:
        tl.store(fetch_count_ptr, 0)
        return

    INF_SCORE = tl.constexpr(1 << 62)
    best_score = INF_SCORE
    best_slot = -1
    for start in range(0, 4096, BLOCK_S):
        offs = start + tl.arange(0, BLOCK_S)
        m = offs < n_slots
        ls = tl.load(last_step_ptr + offs, mask=m, other=cur_step)
        us = tl.load(usage_ptr + offs, mask=m, other=1 << 40)
        elig = m & (ls < cur_step)
        scores = tl.where(
            elig, (us << 20) + offs.to(tl.int64), INF_SCORE
        )
        loc_min = tl.min(scores, axis=0)
        if loc_min < best_score:
            best_score = loc_min
            best_slot = (loc_min & ((1 << 20) - 1)).to(tl.int32)

    if best_slot < 0:
        tl.store(fetch_count_ptr, 0)
        return

    old_key = tl.load(owner_ptr + best_slot)
    if old_key >= 0:
        tl.store(slot_of_ptr + old_key, -1)
    next_key = next_layer * NUM_EXPERTS + pred_e
    tl.store(owner_ptr + best_slot, next_key)
    tl.store(slot_of_ptr + next_key, best_slot)
    tl.store(usage_ptr + best_slot, 2)
    tl.store(last_step_ptr + best_slot, cur_step)
    tl.store(fetch_slots_ptr, best_slot)
    tl.store(fetch_experts_ptr, pred_e)
    tl.store(fetch_count_ptr, 1)


class HummingRoutingOracle:
    """Zero-sync L -> L+1 cold-miss predictor (28 KiB GPU LUT)."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        device: torch.device,
        hot_profile_path: str | None = None,
        oracle_profile_path: str | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.device = device
        table = np.full((num_layers, num_experts), -1, dtype=np.int16)

        if oracle_profile_path and Path(oracle_profile_path).is_file():
            arr = np.load(oracle_profile_path)
            if arr.ndim == 3 and arr.shape[:2] == (num_layers, num_experts):
                table = np.argmax(arr, axis=-1).astype(np.int16)
            elif arr.shape == (num_layers, num_experts):
                table = arr.astype(np.int16)
        elif hot_profile_path and Path(hot_profile_path).is_file():
            hp = np.load(hot_profile_path)
            if hp.shape == (num_layers, num_experts):
                for l in range(num_layers - 1):
                    # Rank L+1 experts from mid-hot cold band (top-64..320)
                    # so routed experts probe the hottest non-vault band.
                    order = np.argsort(-hp[l + 1])
                    band = order[min(200, num_experts - 1):min(328, num_experts)]
                    if len(band) > 0:
                        for e in range(num_experts):
                            table[l, e] = int(band[e % len(band)])
        table[num_layers - 1, :] = -1

        self.oracle_next = torch.from_numpy(table.reshape(-1)).to(device)
        self.fetch_slots = torch.empty((1,), dtype=torch.int32, device=device)
        self.fetch_experts = torch.empty((1,), dtype=torch.int32, device=device)
        self.fetch_count = torch.zeros((1,), dtype=torch.int32, device=device)
        self._dummy_vault = torch.empty((1,), dtype=torch.int32, device=device)

    def select_prefetch(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        slot_of: torch.Tensor,
        vault_slot_of: torch.Tensor | None,
        owner: torch.Tensor,
        usage: torch.Tensor,
        last_step: torch.Tensor,
        step: torch.Tensor,
        active_n_slots_dev: torch.Tensor,
    ) -> bool:
        if layer_idx + 1 >= self.num_layers:
            return False
        flat_ids = topk_ids.reshape(-1)
        _oracle_select_prefetch_kernel[(1,)](
            flat_ids,
            flat_ids.numel(),
            self.oracle_next,
            slot_of,
            vault_slot_of if vault_slot_of is not None else self._dummy_vault,
            owner,
            usage,
            last_step,
            step,
            self.fetch_slots,
            self.fetch_experts,
            self.fetch_count,
            layer_idx,
            active_n_slots_dev,
            NUM_EXPERTS=self.num_experts,
            HAS_VAULT=(vault_slot_of is not None),
            BLOCK_S=512,
            num_warps=4,
        )
        return True
