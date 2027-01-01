from __future__ import annotations

import atexit
import dataclasses
import json
import os
import time
from typing import Any

import numpy as np
import torch

import vllm.utils.humming as _hm
from vllm.logger import init_logger
from vllm.models.mistral.mistral5.nvidia.humming_df_scale import (
    can_use_df_scale,
    is_df_scale_enabled,
    pack_df2_w13_scale,
    pack_df4_w2_scale,
)
from vllm.models.mistral.mistral5.nvidia.humming_expert_cache_kernels import (
    _fast_evict_enabled,
    _fetch_experts_kernel,
    _invalidate_tail_slots_kernel,
    _load_or_build_classify_evict_lib,
    _mark_active_kernel,
    classify_and_evict,
)
from vllm.models.mistral.mistral5.nvidia.humming_vmm_pool import (
    HummingVmmPool,
    register_elastic_cache,
)
from vllm.triton_utils import triton

logger = init_logger(__name__)


def _load_hot_profile(path: str, num_layers: int, num_experts: int
                      ) -> list[tuple[int, int]] | None:
    """Load a Zipfian hot-expert profile into (layer, expert) order."""
    try:
        arr = np.load(path)
    except Exception:
        logger.warning("Failed to load hot profile %s", path)
        return None
    if arr.size != num_layers * num_experts:
        logger.warning(
            "Hot profile %s has %d entries, expected %d", path, arr.size,
            num_layers * num_experts)
        return None
    arr = arr.reshape(num_layers, num_experts)
    order = np.argsort(-arr.reshape(-1), kind='stable')
    return [(int(idx // num_experts), int(idx % num_experts))
            for idx in order]


class HummingExpertCache:
    """Lossless cross-layer GPU hot-expert slot cache for HummingIndexedExperts."""

    def __init__(
        self,
        layers_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        n_slots: int,
        device: torch.device,
        *,
        elastic_max_slots: int = 0,
        template_fe: Any | None = None,
    ) -> None:
        self.device = device
        self.num_layers = len(layers_data)
        self._layers_data = layers_data

        w13_0, w2_0, s13_0, s2_0 = layers_data[0]
        self.num_experts = int(w13_0.shape[0])
        self._df_scale = (
            is_df_scale_enabled()
            and can_use_df_scale(s13_0, s2_0))
        if self._df_scale:
            # DF-packed scale slots: w1 (24,4096) -> 32768 B, w2
            # (128,768) -> 65536 B. Raw scales remain untouched for CPU MoE.
            self.df_s13_slot_bytes = 32768
            self.df_s2_slot_bytes = 32768
            self._df_host_s13_u8 = []
            self._df_host_s2_u8 = []
            for _w13, _w2, _s13, _s2 in layers_data:
                self._df_host_s13_u8.append(
                    pack_df2_w13_scale(_s13.cpu()).contiguous().pin_memory())
                self._df_host_s2_u8.append(
                    pack_df4_w2_scale(
                        _s2.cpu(), ptr_device=device).contiguous().pin_memory())
        if self._df_scale:
            s13_tpl = torch.empty((self.df_s13_slot_bytes,),
                                  dtype=torch.uint8, device=device)
            s2_tpl = torch.empty((self.df_s2_slot_bytes,),
                                 dtype=torch.uint8, device=device)
        else:
            s13_tpl = s13_0[0]
            s2_tpl = s2_0[0]
        hp = os.getenv('VLLM_HUMMING_HOT_PROFILE', '').strip()
        self._hot_order = (
            _load_hot_profile(hp, self.num_layers, self.num_experts)
            if hp else None)

        if elastic_max_slots > n_slots:
            self._vmm_pool = HummingVmmPool(
                [w13_0[0], w2_0[0], s13_tpl, s2_tpl],
                base_slots=n_slots,
                max_slots=elastic_max_slots,
                device=device,
            )
            self.pool_w13 = self._vmm_pool.pool_w13
            self.pool_w2 = self._vmm_pool.pool_w2
            self.pool_s13 = self._vmm_pool.pool_s13
            self.pool_s2 = self._vmm_pool.pool_s2
            self.n_slots = self._vmm_pool.max_slots
            self.active_slots = self._vmm_pool.active_slots
            self._peak_active_slots = self.active_slots
            register_elastic_cache(device.index or 0, self)
        else:
            self._vmm_pool = None
            self.n_slots = int(n_slots)
            self.active_slots = int(n_slots)
            self._peak_active_slots = self.active_slots
            self.pool_w13 = torch.empty((self.n_slots, *w13_0.shape[1:]), dtype=w13_0.dtype, device=device)
            self.pool_w2 = torch.empty((self.n_slots, *w2_0.shape[1:]), dtype=w2_0.dtype, device=device)
            self.pool_s13 = torch.empty(
                (self.n_slots, *s13_tpl.shape), dtype=s13_tpl.dtype,
                device=device)
            self.pool_s2 = torch.empty(
                (self.n_slots, *s2_tpl.shape), dtype=s2_tpl.dtype,
                device=device)

        self.active_n_slots_dev = torch.tensor(
            [self.active_slots], dtype=torch.int32, device=device
        )

        self.pool_w13_i32 = self.pool_w13.view(torch.int32).reshape(-1)
        self.pool_w2_i32 = self.pool_w2.view(torch.int32).reshape(-1)
        self.pool_s13_u8 = self.pool_s13.view(torch.uint8).reshape(-1)
        self.pool_s2_u8 = self.pool_s2.view(torch.uint8).reshape(-1)

        self.host_w13_i32 = [t[0].contiguous().view(torch.int32).reshape(-1) for t in layers_data]
        self.host_w2_i32 = [t[1].contiguous().view(torch.int32).reshape(-1) for t in layers_data]
        if self._df_scale:
            self.host_s13_u8 = [
                b.view(torch.uint8).reshape(-1)
                for b in self._df_host_s13_u8]
            self.host_s2_u8 = [
                b.view(torch.uint8).reshape(-1)
                for b in self._df_host_s2_u8]
        else:
            self.host_s13_u8 = [
                t[2].contiguous().view(torch.uint8).reshape(-1)
                for t in layers_data]
            self.host_s2_u8 = [
                t[3].contiguous().view(torch.uint8).reshape(-1)
                for t in layers_data]

        self.w13_elems_i32 = w13_0[0].nbytes // 4
        self.w2_elems_i32 = w2_0[0].nbytes // 4
        self.s13_elems_u8 = (
            self.df_s13_slot_bytes if self._df_scale
            else s13_0[0].nbytes)
        self.s2_elems_u8 = (
            self.df_s2_slot_bytes if self._df_scale
            else s2_0[0].nbytes)

        slot_of_cpu = torch.full((self.num_layers * self.num_experts,), -1, dtype=torch.int32)
        owner_cpu = torch.full((self.n_slots,), -1, dtype=torch.int32)
        usage_cpu = torch.zeros((self.n_slots,), dtype=torch.int64)

        n_init = min(self.active_slots, self.num_layers * self.num_experts)
        for slot in range(n_init):
            if self._hot_order is not None:
                l_idx, e_idx = self._hot_order[slot]
            else:
                l_idx = slot % self.num_layers
                e_idx = slot // self.num_layers
            w13, w2, s13, s2 = layers_data[l_idx]
            self.pool_w13[slot].copy_(w13[e_idx], non_blocking=True)
            self.pool_w2[slot].copy_(w2[e_idx], non_blocking=True)
            if self._df_scale:
                self.pool_s13[slot].copy_(
                    self._df_host_s13_u8[l_idx][e_idx],
                    non_blocking=True)
                self.pool_s2[slot].copy_(
                    self._df_host_s2_u8[l_idx][e_idx],
                    non_blocking=True)
            else:
                self.pool_s13[slot].copy_(s13[e_idx], non_blocking=True)
                self.pool_s2[slot].copy_(s2[e_idx], non_blocking=True)
            key = l_idx * self.num_experts + e_idx
            slot_of_cpu[key] = slot
            owner_cpu[slot] = key
            usage_cpu[slot] = 2
        torch.cuda.synchronize(device)

        self.slot_of = slot_of_cpu.to(device)
        self.owner = owner_cpu.to(device)
        self.usage = usage_cpu.to(device)
        self.miss_count = torch.zeros(
            (self.num_layers * self.num_experts,),
            dtype=torch.int32,
            device=device,
        )
        self.ghost_step = torch.zeros((self.num_layers * self.num_experts,), dtype=torch.int64, device=device)
        self.last_step = torch.zeros((self.n_slots,), dtype=torch.int64, device=device)
        self.step = torch.tensor([2], dtype=torch.int64, device=device)
        self.active_buf = torch.zeros((self.num_experts,), dtype=torch.int32, device=device)
        self.fetch_slots = torch.empty((self.num_experts,), dtype=torch.int32, device=device)
        self.fetch_experts = torch.empty((self.num_experts,), dtype=torch.int32, device=device)
        self.fetch_count = torch.zeros((1,), dtype=torch.int32, device=device)
        self.stats = torch.zeros((3,), dtype=torch.int64, device=device)
        # Pre-compile fast classify+evict CUDA kernel at init (never during
        # CUDA-graph capture or live request).
        if _fast_evict_enabled() and self.num_experts <= 512:
            _load_or_build_classify_evict_lib()
        self.fetch_grid = min(64, torch.cuda.get_device_properties(device).multi_processor_count)
        try:
            async_grid = int(os.getenv("VLLM_HUMMING_ASYNC_FETCH_GRID", "16"))
        except ValueError:
            async_grid = 16
        if async_grid < 1:
            async_grid = 1
        self.async_fetch_grid = min(async_grid, self.fetch_grid)
        self._cpu_moe = None
        if os.getenv('VLLM_HUMMING_CPU_HYBRID', '0').strip().lower() in ('1', 'true', 'yes'):
            # Infer N1, K1 from Humming SM86 repacked shapes: w13 is [E, K1/16, 2*N1] int32
            k1 = int(w13_0.shape[1]) * 16
            n1 = int(w13_0.shape[2]) // 2
            if k1 <= 768 and n1 <= 4096 and w13_0.dtype == torch.int32 and s13_0.element_size() == 1:
                from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import HummingCpuMoe
                n_threads = int(os.getenv('VLLM_HUMMING_CPU_THREADS', '12'))
                self._cpu_moe = HummingCpuMoe(
                    layers_data, n1=n1, k1=k1, device=device,
                    num_threads=n_threads, num_experts=self.num_experts,
                )

        self._hit_bonus = int(os.getenv('VLLM_HUMMING_HIT_BONUS', '64'))
        self._max_bonus = int(os.getenv('VLLM_HUMMING_MAX_BONUS', '448'))
        self._freq_dump_path = os.getenv(
            'VLLM_HUMMING_FREQ_DUMP', '').strip()
        if self._freq_dump_path:
            self.route_counts = torch.zeros(
                (self.num_layers * self.num_experts,), dtype=torch.int64,
                device=device)
            self._last_freq_dump = time.monotonic()
            atexit.register(self._dump_route_counts)
        else:
            self.route_counts = None
        self._last_shrink_time = -float("inf")

        reserved_keys: set[int] | None = None
        after_gpu0 = os.getenv("VLLM_HUMMING_VAULT_AFTER_GPU0", "0").strip().lower()
        if (
            after_gpu0 not in ("", "0", "false", "no")
            and self._hot_order is not None
            and self._vmm_pool is not None
        ):
            if after_gpu0 in ("1", "true", "yes"):
                reserve_slots = self.n_slots
            else:
                try:
                    reserve_slots = min(self.n_slots, max(0, int(after_gpu0)))
                except ValueError:
                    reserve_slots = 0
            if reserve_slots > 0:
                reserved_keys = {
                    layer_idx * self.num_experts + e
                    for layer_idx, e in self._hot_order[:reserve_slots]
                }
        self._remote_vault = None
        self._remote_vault2 = None
        if (
            self._cpu_moe is not None
            and os.getenv("VLLM_HUMMING_REMOTE_VAULT", "0").strip().lower()
            in ("1", "true", "yes")
            and torch.cuda.device_count() >= 2
        ):
            from .humming_remote_vault import (
                _VAULT_PEER_SLOT_FLAG,
                HummingRemoteVault,
            )

            vault0_dev = int(os.getenv("VLLM_HUMMING_VAULT_DEVICE", "1"))
            self._remote_vault = HummingRemoteVault(
                layers_data=layers_data,
                template_fe=template_fe,
                gpu0_slot_of_cpu=slot_of_cpu,
                device0=device,
                vault_dev_idx=vault0_dev,
                max_vram_gib=float(
                    os.getenv("VLLM_HUMMING_VAULT_MAX_VRAM_GIB", "21.5")
                ),
                hot_order=self._hot_order,
                reserved_keys=reserved_keys,
                vault_id=0,
            )
            if self._remote_vault.vmb_host:
                self._cpu_moe.set_vault_mailbox(self._remote_vault.vmb_host)
            vault_swap_env = os.getenv(
                "VLLM_HUMMING_VAULT_SWAP", "1"
            ).strip().lower() not in ("0", "false", "no")
            if vault_swap_env and self._remote_vault.n_slots > 0:
                vault_host_s2 = self.host_s2_u8
                if self._df_scale:
                    vault_host_s2 = []
                    esc_keepalive: list[torch.Tensor] = []
                    v_dev = self._remote_vault.vault_device
                    for l_idx, df_s2 in enumerate(self._df_host_s2_u8):
                        full_esc = (df_s2[:, 0] & 1).bool()
                        if not bool(full_esc.any()):
                            vault_host_s2.append(self.host_s2_u8[l_idx])
                            continue
                        s2_v = df_s2.clone().contiguous()
                        raw_s2_u8 = layers_data[l_idx][3].view(torch.uint8)
                        for ei in (
                            full_esc.nonzero(as_tuple=False)
                            .flatten()
                            .tolist()
                        ):
                            raw_v = (
                                raw_s2_u8[ei]
                                .cpu()
                                .contiguous()
                                .to(device=v_dev, dtype=torch.uint8)
                            )
                            esc_keepalive.append(raw_v)
                            s2_v[ei, 8:16].view(torch.int64).fill_(
                                raw_v.data_ptr()
                            )
                        s2_v = s2_v.pin_memory()
                        vault_host_s2.append(
                            s2_v.view(torch.uint8).reshape(-1)
                        )
                    self._remote_vault._swap_escape_keepalive = esc_keepalive
                self._remote_vault.register_swap_sources(
                    host_w13=self.host_w13_i32,
                    host_w2=self.host_w2_i32,
                    host_s13=self.host_s13_u8,
                    host_s2=vault_host_s2,
                    w13_slot_bytes=self.w13_elems_i32 * 4,
                    w2_slot_bytes=self.w2_elems_i32 * 4,
                    s13_slot_bytes=self.s13_elems_u8,
                    s2_slot_bytes=self.s2_elems_u8,
                )

            vault2_env = os.getenv("VLLM_HUMMING_VAULT2_DEVICE", "").strip()
            if vault2_env:
                try:
                    vault2_dev = int(vault2_env)
                except ValueError:
                    vault2_dev = -1
                dev0_idx = (
                    device.index
                    if device.index is not None
                    else torch.cuda.current_device()
                )
                if (
                    0 <= vault2_dev < torch.cuda.device_count()
                    and vault2_dev != vault0_dev
                    and vault2_dev != dev0_idx
                ):
                    vault2_excluded = (
                        set(reserved_keys) if reserved_keys else set()
                    ) | self._remote_vault.resident_keys
                    vault2 = HummingRemoteVault(
                        layers_data=layers_data,
                        template_fe=template_fe,
                        gpu0_slot_of_cpu=slot_of_cpu,
                        device0=device,
                        vault_dev_idx=vault2_dev,
                        max_vram_gib=float(
                            os.getenv(
                                "VLLM_HUMMING_VAULT2_MAX_VRAM_GIB", "12.0"
                            )
                        ),
                        hot_order=self._hot_order,
                        reserved_keys=vault2_excluded,
                        vault_id=1,
                        reserve_gib=float(
                            os.getenv(
                                "VLLM_HUMMING_VAULT2_RESERVE_GIB", "1.0"
                            )
                        ),
                        prefill_chunk_env="VLLM_HUMMING_VAULT2_PREFILL_CHUNK",
                        prefill_chunk_default=512,
                    )
                    if vault2.n_slots > 0:
                        assert vault2.n_slots < _VAULT_PEER_SLOT_FLAG, (
                            f"Vault1 n_slots={vault2.n_slots} exceeds "
                            f"VAULT_PEER_SLOT_FLAG={_VAULT_PEER_SLOT_FLAG}"
                        )
                        v2_cpu = vault2.vault_slot_of_cpu
                        v2_mask = v2_cpu >= 0
                        merged_cpu = (
                            self._remote_vault.vault_slot_of_dev0.cpu()
                        )
                        merged_cpu[v2_mask] = (
                            v2_cpu[v2_mask] | _VAULT_PEER_SLOT_FLAG
                        )
                        self._remote_vault.vault_slot_of_dev0.copy_(merged_cpu)
                        self._remote_vault.lib.cuda_vault_link_peer(
                            self._remote_vault.vmb_dev0,
                            vault2.vmb_dev0,
                            vault2.vault_dev_seq.data_ptr(),
                        )
                        self._remote_vault2 = vault2
                        logger.info(
                            "Dual Remote Vault linked: Vault0(cuda:%d, %d slots) "
                            "+ Vault1(cuda:%d, %d remnant slots, %.2f GiB weights)",
                            vault0_dev,
                            self._remote_vault.n_slots,
                            vault2_dev,
                            vault2.n_slots,
                            (vault2.n_slots * vault2.bytes_per_expert)
                            / 1024**3,
                        )
                    else:
                        vault2.close()
                else:
                    logger.warning(
                        "Ignoring VLLM_HUMMING_VAULT2_DEVICE=%r "
                        "(device_count=%d, dev0=%d, vault0=%d)",
                        vault2_env,
                        torch.cuda.device_count(),
                        dev0_idx,
                        vault0_dev,
                    )

        self._vault_prefill_enabled = os.getenv(
            "VLLM_HUMMING_VAULT_PREFILL", "1"
        ).strip().lower() not in ("0", "false", "no")

        # W10-45: When the guaranteed non-shrinkable GPU0 floor (slot_of_cpu >= 0:
        # base_slots under elastic VMM, or all n_init slots when non-elastic)
        # plus Vault0 (+ Vault1) cover 100% of unique experts and vault promotion
        # is off, cpu_moe misses are permanently 0, so skip the 28x/rd idle
        # _promo_stream event/fetch/join graph nodes. On 2x 3090 or elastic VMM
        # with uncovered elastic tail experts, max_promote stays active unchanged.
        unique_gpu_keys: set[int] = set(
            torch.nonzero(slot_of_cpu >= 0).reshape(-1).tolist()
        )
        if self._remote_vault is not None:
            unique_gpu_keys |= self._remote_vault.resident_keys
        if self._remote_vault2 is not None:
            unique_gpu_keys |= self._remote_vault2.resident_keys
        unique_gpu_experts = len(unique_gpu_keys)
        # W8-7 light S1: GPU0-only FULL-residency latch. True when EVERY
        # expert of every layer is GPU0-resident by construction (host-known,
        # zero syncs): then the Pass-2 GPU0-only routing mask trivially
        # guarantees zero expert misses for every round, so
        # `finish_layer_hybrid` can skip the mailbox/vault `join` kernel
        # launch bit-exactly (nothing to merge). Maintained by
        # `expand_active_slots` / `shrink_to_free`.
        self._full_gpu0_residency = (
            int((slot_of_cpu >= 0).sum()) >= self.num_layers * self.num_experts
        )
        try:
            vault_promo_thresh = int(
                os.getenv("VLLM_HUMMING_VAULT_PROMOTE_THRESH", "0")
            )
        except ValueError:
            vault_promo_thresh = 0
        auto_skip_promo = (
            os.getenv("VLLM_HUMMING_AUTO_SKIP_IDLE_PROMO", "1").strip().lower()
            not in ("0", "false", "no")
        )
        if (
            auto_skip_promo
            and self._cpu_moe is not None
            and self._cpu_moe.max_promote > 0
            and vault_promo_thresh <= 0
            and (self._remote_vault is None or self._vault_prefill_enabled)
            and unique_gpu_experts >= self.num_layers * self.num_experts
        ):
            self._cpu_moe.max_promote = 0
            logger.info(
                "HummingExpertCache: 100%% guaranteed GPU VRAM residency "
                "(%d/%d experts, vault_promote_thresh=0); auto-disabling idle "
                "_promo_stream launches (VLLM_HUMMING_AUTO_SKIP_IDLE_PROMO=0 "
                "to override)",
                unique_gpu_experts,
                self.num_layers * self.num_experts,
            )
        try:
            hybrid_chunk_raw = os.getenv(
                "VLLM_HUMMING_HYBRID_CHUNK_MAX_M", "32"
            ).strip()
            self._hybrid_chunk_max_m = max(0, int(hybrid_chunk_raw))
        except ValueError:
            self._hybrid_chunk_max_m = 32
        self._prefill_prefetch_enabled = os.getenv(
            "VLLM_HUMMING_PREFILL_PREFETCH", "0"
        ).strip().lower() not in ("0", "false", "no")
        self._prefill_prefetch_min_tokens = (
            self._parse_prefill_prefetch_min_tokens()
        )
        try:
            retain_min_tokens = int(
                os.getenv("VLLM_HUMMING_PREFILL_RETAIN_MIN_TOKENS", "8")
            )
        except ValueError:
            retain_min_tokens = 8
        self._retain_min_tokens = max(0, retain_min_tokens)
        self._async_promo_enabled = os.getenv("VLLM_HUMMING_ASYNC_PROMO", "1").strip().lower() not in ("0", "false", "no")
        self._oracle = None
        if os.getenv("VLLM_HUMMING_ORACLE", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            from .humming_oracle import HummingRoutingOracle

            self._oracle = HummingRoutingOracle(
                self.num_layers,
                self.num_experts,
                device,
                hot_profile_path=os.getenv("VLLM_HUMMING_HOT_PROFILE", "").strip()
                or None,
                oracle_profile_path=os.getenv(
                    "VLLM_HUMMING_ORACLE_PROFILE", ""
                ).strip()
                or None,
            )
        self._defer_promo_join = (
            os.getenv("VLLM_HUMMING_DEFER_PROMO_JOIN", "1").strip().lower()
            in ("1", "true", "yes")
            and self._cpu_moe is not None
            and self._async_promo_enabled
            and self._cpu_moe.max_promote > 0
            and self._oracle is None
        )
        if self._defer_promo_join:
            n_l = self.num_layers
            self._promo_fetch_slots = torch.empty(
                (n_l, self.num_experts), dtype=torch.int32, device=device
            )
            self._promo_fetch_experts = torch.empty(
                (n_l, self.num_experts), dtype=torch.int32, device=device
            )
            self._promo_fetch_count = torch.zeros(
                (n_l, 1), dtype=torch.int32, device=device
            )
            self._promo_ev_start_layers = [
                torch.cuda.Event() for _ in range(n_l)
            ]
            self._promo_ev_done_layers = [
                torch.cuda.Event() for _ in range(n_l)
            ]
        self._deferred_promo_layers: set[int] = set()
        self._promo_stream = torch.cuda.Stream(device=device, priority=0)
        self._promo_ev_start = torch.cuda.Event()
        self._promo_ev_done = torch.cuda.Event()
        self._eager_vault_ev = torch.cuda.Event(enable_timing=False)
        self._vault_eager_drain = (
            os.getenv("VLLM_HUMMING_VAULT_EAGER_DRAIN", "1").strip().lower()
            not in ("0", "false", "no")
        )
        self._prefetch_stream = torch.cuda.Stream(device=device)
        self._prefetch_ev_start = torch.cuda.Event()
        self._prefetch_ev_done = torch.cuda.Event()
        self._prefetch_pending_layer: int = -1
        self._w2_fetch_ev_start = torch.cuda.Event()
        self._w2_fetch_ev_done = torch.cuda.Event()
        self._w2_fetch_pending: bool = False
        self._w2_fetch_grid = max(4, min(self.fetch_grid, 16))
        self._prefetch_active_buf = torch.zeros(
            (self.num_experts,), dtype=torch.int32, device=device
        )
        self._prefetch_slots = torch.empty(
            (self.num_experts,), dtype=torch.int32, device=device
        )
        self._prefetch_experts = torch.empty(
            (self.num_experts,), dtype=torch.int32, device=device
        )
        self._prefetch_count = torch.zeros(
            (1,), dtype=torch.int32, device=device
        )
        if self._remote_vault is not None:
            self._non_vault_masks = [
                (self._remote_vault.vault_slot_of_dev0[
                    l * self.num_experts:(l + 1) * self.num_experts] < 0)
                .to(torch.int32).contiguous()
                for l in range(self.num_layers)
            ]
        else:
            self._non_vault_masks = [
                torch.ones((self.num_experts,), dtype=torch.int32,
                           device=device)
                for _ in range(self.num_layers)
            ]

    def _defer_promo_now(self) -> bool:
        if not self._defer_promo_join:
            return False
        if not torch.cuda.is_current_stream_capturing():
            return False
        from vllm.compilation.breakable_cudagraph import (
            BreakableCUDAGraphCapture,
        )
        if BreakableCUDAGraphCapture.is_active():
            return False
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        try:
            mode = get_forward_context().cudagraph_runtime_mode
        except Exception:
            return False
        return mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)

    @staticmethod
    def _split_w2_fetch_enabled() -> bool:
        return os.getenv("VLLM_HUMMING_SPLIT_W2_FETCH", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def should_split_w2_fetch(self, num_tokens: int) -> bool:
        if (
            not self._split_w2_fetch_enabled()
            or num_tokens < 9
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        # When inter-layer prefill prefetch is active, _prefetch_stream must
        # launch L+1 prefetch immediately BEFORE w13(s=0) rather than deferring
        # w2 on the same stream (L is already prefetched with n_fetch == 0).
        min_slots = 768 if self._remote_vault is not None else 1152
        if (
            self._prefill_prefetch_enabled
            and num_tokens >= self._prefill_prefetch_min_tokens
            and self.active_slots >= min_slots
        ):
            return False
        return True

    def wait_w2_ready(self) -> None:
        if self._w2_fetch_pending:
            torch.cuda.current_stream(self.device).wait_event(
                self._w2_fetch_ev_done
            )
            self._w2_fetch_pending = False

    def _sync_pending_prefetch(self) -> None:
        self.wait_w2_ready()
        if self._prefetch_pending_layer >= 0:
            torch.cuda.current_stream(self.device).wait_event(
                self._prefetch_ev_done
            )
            self._prefetch_pending_layer = -1

    def can_vault_prefill(self, num_tokens: int) -> bool:
        return (
            self._remote_vault is not None
            and self._remote_vault.vault_n_slots > 0
            and self._vault_prefill_enabled
            and num_tokens >= 9
            and not torch.cuda.is_current_stream_capturing()
        )

    def prepare_layer_prefill_with_vault(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        defer_w2: bool = False,
    ) -> torch.Tensor:
        local_topk_ids = self._remote_vault.launch_prefill_async(
            layer_idx, hidden_states, topk_ids, topk_weights
        )
        if (
            self._remote_vault2 is not None
            and self._remote_vault2.vault_n_slots > 0
        ):
            local_topk_ids = self._remote_vault2.launch_prefill_async(
                layer_idx, hidden_states, local_topk_ids, topk_weights
            )
        self.prepare_layer(layer_idx, local_topk_ids, defer_w2=defer_w2)
        return local_topk_ids

    def finish_layer_prefill_with_vault(
        self, output: torch.Tensor, num_tokens: int
    ) -> None:
        self._remote_vault.finish_prefill_async(output, num_tokens)
        if (
            self._remote_vault2 is not None
            and self._remote_vault2.vault_n_slots > 0
        ):
            self._remote_vault2.finish_prefill_async(output, num_tokens)

    @staticmethod
    def _parse_prefill_prefetch_min_tokens() -> int:
        raw = os.getenv("VLLM_HUMMING_PREFILL_PREFETCH_MIN_TOKENS", "10240")
        try:
            parsed = int(raw)
        except ValueError:
            parsed = 10240
        return max(1024, parsed)

    def maybe_prefetch_next_layer(
        self, layer_idx: int, num_tokens: int
    ) -> None:
        if (
            not self._prefill_prefetch_enabled
            or num_tokens < self._prefill_prefetch_min_tokens
            or layer_idx + 1 >= self.num_layers
            or self.active_slots < (768 if self._remote_vault is not None else 1152)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        next_l = layer_idx + 1
        self._sync_pending_prefetch()
        self._prefetch_ev_start.record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._prefetch_stream):
            self._prefetch_stream.wait_event(self._prefetch_ev_start)
            self._prefetch_active_buf.copy_(self._non_vault_masks[next_l])
            classify_and_evict(
                self._prefetch_active_buf,
                self.slot_of,
                self.owner,
                self.usage,
                self.last_step,
                self.step,
                self._prefetch_slots,
                self._prefetch_experts,
                self._prefetch_count,
                self.stats,
                next_l,
                self.active_n_slots_dev,
                self.route_counts,
                num_experts=self.num_experts,
                demote=True,
                hit_bonus=self._hit_bonus,
                max_bonus=self._max_bonus,
                pin_prev_step=True,
            )
            _fetch_experts_kernel[(self.async_fetch_grid,)](
                self.host_w13_i32[next_l], self.pool_w13_i32,
                self.w13_elems_i32,
                self.host_w2_i32[next_l], self.pool_w2_i32,
                self.w2_elems_i32,
                self.host_s13_u8[next_l], self.pool_s13_u8,
                self.s13_elems_u8,
                self.host_s2_u8[next_l], self.pool_s2_u8,
                self.s2_elems_u8,
                self._prefetch_slots, self._prefetch_experts,
                self._prefetch_count,
                BLOCK_W=1024, BLOCK_S=4096, num_warps=4,
            )
            self._prefetch_ev_done.record(self._prefetch_stream)
        self._prefetch_pending_layer = next_l

    def prepare_layer(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        *,
        defer_w2: bool = False,
    ) -> None:
        self._sync_pending_prefetch()
        flat_ids = topk_ids.reshape(-1)
        num_routes = flat_ids.numel()
        if num_routes == 0:
            return
        demote = topk_ids.size(0) >= 9
        retain_min = self._retain_min_tokens if demote else 0
        _mark_active_kernel[(triton.cdiv(num_routes, 256),)](
            flat_ids, self.active_buf, num_routes, NUM_EXPERTS=self.num_experts, BLOCK_R=256, num_warps=4,
        )
        classify_and_evict(
            self.active_buf,
            self.slot_of,
            self.owner,
            self.usage,
            self.last_step,
            self.step,
            self.fetch_slots,
            self.fetch_experts,
            self.fetch_count,
            self.stats,
            layer_idx,
            self.active_n_slots_dev,
            self.route_counts,
            num_experts=self.num_experts,
            demote=demote,
            hit_bonus=self._hit_bonus,
            max_bonus=self._max_bonus,
            min_tokens=retain_min,
            count_routes=(self.route_counts is not None),
            route_weight=(1 if demote else 8),
        )
        if (
            defer_w2
            and self._split_w2_fetch_enabled()
            and not torch.cuda.is_current_stream_capturing()
        ):
            _fetch_experts_kernel[(self.fetch_grid,)](
                self.host_w13_i32[layer_idx], self.pool_w13_i32, self.w13_elems_i32,
                self.host_w2_i32[layer_idx], self.pool_w2_i32, self.w2_elems_i32,
                self.host_s13_u8[layer_idx], self.pool_s13_u8, self.s13_elems_u8,
                self.host_s2_u8[layer_idx], self.pool_s2_u8, self.s2_elems_u8,
                self.fetch_slots, self.fetch_experts, self.fetch_count,
                BLOCK_W=1024, BLOCK_S=4096, COPY_MODE=1, num_warps=4,
            )
            self._w2_fetch_ev_start.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._prefetch_stream):
                self._prefetch_stream.wait_event(self._w2_fetch_ev_start)
                _fetch_experts_kernel[(self._w2_fetch_grid,)](
                    self.host_w13_i32[layer_idx], self.pool_w13_i32, self.w13_elems_i32,
                    self.host_w2_i32[layer_idx], self.pool_w2_i32, self.w2_elems_i32,
                    self.host_s13_u8[layer_idx], self.pool_s13_u8, self.s13_elems_u8,
                    self.host_s2_u8[layer_idx], self.pool_s2_u8, self.s2_elems_u8,
                    self.fetch_slots, self.fetch_experts, self.fetch_count,
                    BLOCK_W=1024, BLOCK_S=4096, COPY_MODE=2, num_warps=4,
                )
                self._w2_fetch_ev_done.record(self._prefetch_stream)
            self._w2_fetch_pending = True
        else:
            _fetch_experts_kernel[(self.fetch_grid,)](
                self.host_w13_i32[layer_idx], self.pool_w13_i32, self.w13_elems_i32,
                self.host_w2_i32[layer_idx], self.pool_w2_i32, self.w2_elems_i32,
                self.host_s13_u8[layer_idx], self.pool_s13_u8, self.s13_elems_u8,
                self.host_s2_u8[layer_idx], self.pool_s2_u8, self.s2_elems_u8,
                self.fetch_slots, self.fetch_experts, self.fetch_count,
                BLOCK_W=1024, BLOCK_S=4096, COPY_MODE=0, num_warps=4,
            )
        if (self.route_counts is not None and demote
                and not torch.cuda.is_current_stream_capturing()
                and time.monotonic() - self._last_freq_dump >= 5.0):
            self._last_freq_dump = time.monotonic()
            self._dump_route_counts()

    def take_fused_alignment(self):
        cpu_moe = self._cpu_moe
        if cpu_moe is None:
            return None
        return cpu_moe.take_last_fused()

    def remap_expert_ids(self, layer_idx: int, expert_ids: torch.Tensor) -> torch.Tensor:
        base = layer_idx * self.num_experts
        if (
            self._cpu_moe is not None
            and expert_ids.is_cuda
            and self.slot_of.device == expert_ids.device
            and expert_ids.dtype == torch.int32
            and expert_ids.is_contiguous()
            and os.getenv("VLLM_HUMMING_FAST_REMAP_EIDS", "1")
            .strip()
            .lower()
            not in ("0", "false", "no", "off")
        ):
            out = torch.empty_like(expert_ids)
            n_eids = expert_ids.numel()
            if n_eids > 0:
                stream = int(
                    torch.cuda.current_stream(expert_ids.device).cuda_stream
                )
                self._cpu_moe.lib.cuda_vault_launch_remap_eids_const(
                    expert_ids.data_ptr(),
                    out.data_ptr(),
                    self.slot_of.data_ptr(),
                    base,
                    n_eids,
                    self.num_experts,
                    stream,
                )
            return out
        layer_slots = self.slot_of[base : base + self.num_experts]
        valid = (expert_ids >= 0) & (expert_ids < self.num_experts)
        safe_idx = expert_ids.clamp(0, self.num_experts - 1).long()
        mapped = layer_slots[safe_idx].clamp_min(0)
        return torch.where(valid, mapped, expert_ids)

    def can_hybrid_decode(self, num_tokens: int, hidden_dim: int) -> bool:
        return (
            self._cpu_moe is not None
            and 0 < num_tokens <= self._cpu_moe.MAX_M
            and hidden_dim == self._cpu_moe.k1
        )

    @property
    def hybrid_max_m(self) -> int:
        return self._cpu_moe.MAX_M if self._cpu_moe is not None else 0

    def can_chunked_hybrid_decode(
        self, num_tokens: int, hidden_dim: int
    ) -> bool:
        """True when 9 <= M <= VLLM_HUMMING_HYBRID_CHUNK_MAX_M (default 32)
        with an active Remote Vault so multi-stream decode (e.g. conc=3/4,
        M=12/16) stays inside CUDA-graphed dual-vault hybrid slices instead of
        falling into PCIe prepare_layer fetches/evictions."""
        if (
            self._cpu_moe is None
            or self._remote_vault is None
            or self._remote_vault.vault_n_slots <= 0
        ):
            return False
        chunk_max = getattr(self, "_hybrid_chunk_max_m", 32)
        return (
            self._cpu_moe.MAX_M > 0
            and chunk_max > self._cpu_moe.MAX_M
            and self._cpu_moe.MAX_M < num_tokens <= chunk_max
            and hidden_dim == self._cpu_moe.k1
        )

    def sync_layer_deferred_promo(self, layer_idx: int) -> None:
        """Wait on any deferred promo for `layer_idx` before reusing its
        per-layer fetch buffer across chunked hybrid slices (capture-safe)."""
        if (
            getattr(self, "_defer_promo_join", False)
            and getattr(self, "_async_promo_enabled", False)
            and self._cpu_moe is not None
            and self._cpu_moe.max_promote > 0
            and layer_idx in getattr(self, "_deferred_promo_layers", ())
        ):
            torch.cuda.current_stream(self.device).wait_event(
                self._promo_ev_done_layers[layer_idx]
            )
            self._deferred_promo_layers.discard(layer_idx)

    def prepare_layer_hybrid(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        moe_block_size: int = 0,
        w2_block_size: int = 0,
    ) -> torch.Tensor:
        self._sync_pending_prefetch()
        assert self._cpu_moe is not None
        vault_kwargs = {}
        if self._remote_vault is not None:
            vault_kwargs = {
                "vault_slot_of": self._remote_vault.vault_slot_of_dev0,
                "vault_dev_seq": self._remote_vault.vault_dev_seq,
                "vmb_dev0": self._remote_vault.vmb_dev0,
            }
        fetch_slots = self.fetch_slots
        fetch_experts = self.fetch_experts
        fetch_count = self.fetch_count
        if self._defer_promo_join:
            fetch_slots = self._promo_fetch_slots[layer_idx]
            fetch_experts = self._promo_fetch_experts[layer_idx]
            fetch_count = self._promo_fetch_count[layer_idx]
        hit_topk_ids = self._cpu_moe.dispatch(
            layer_idx=layer_idx,
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            slot_of=self.slot_of,
            usage=self.usage,
            last_step=self.last_step,
            step=self.step,
            stats=self.stats,
            num_experts=self.num_experts,
            owner=self.owner,
            miss_count=self.miss_count,
            ghost_step=self.ghost_step,
            fetch_slots=fetch_slots,
            fetch_experts=fetch_experts,
            fetch_count=fetch_count,
            active_n_slots_dev=self.active_n_slots_dev,
            route_counts=self.route_counts,
            moe_block_size=moe_block_size,
            w2_block_size=w2_block_size,
            **vault_kwargs,
        )
        if self._async_promo_enabled and self._cpu_moe.max_promote > 0:
            if self._defer_promo_join:
                ev_start = self._promo_ev_start_layers[layer_idx]
                ev_done = self._promo_ev_done_layers[layer_idx]
            else:
                ev_start = self._promo_ev_start
                ev_done = self._promo_ev_done
            ev_start.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._promo_stream):
                self._promo_stream.wait_event(ev_start)
                _fetch_experts_kernel[(self.async_fetch_grid,)](
                    self.host_w13_i32[layer_idx], self.pool_w13_i32, self.w13_elems_i32,
                    self.host_w2_i32[layer_idx], self.pool_w2_i32, self.w2_elems_i32,
                    self.host_s13_u8[layer_idx], self.pool_s13_u8, self.s13_elems_u8,
                    self.host_s2_u8[layer_idx], self.pool_s2_u8, self.s2_elems_u8,
                    fetch_slots, fetch_experts, fetch_count,
                    BLOCK_W=1024, BLOCK_S=4096, num_warps=4,
                )
                ev_done.record(self._promo_stream)
            if self._defer_promo_join and self._defer_promo_now():
                self._deferred_promo_layers.add(layer_idx)
        if self._oracle is not None and layer_idx + 1 < self.num_layers:
            v_slots = (
                self._remote_vault.vault_slot_of_dev0
                if self._remote_vault is not None
                else None
            )
            self._oracle.select_prefetch(
                layer_idx,
                topk_ids,
                self.slot_of,
                v_slots,
                self.owner,
                self.usage,
                self.last_step,
                self.step,
                self.active_n_slots_dev,
            )
            self._promo_ev_start.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._promo_stream):
                self._promo_stream.wait_event(self._promo_ev_start)
                next_l = layer_idx + 1
                _fetch_experts_kernel[(self.async_fetch_grid,)](
                    self.host_w13_i32[next_l],
                    self.pool_w13_i32,
                    self.w13_elems_i32,
                    self.host_w2_i32[next_l],
                    self.pool_w2_i32,
                    self.w2_elems_i32,
                    self.host_s13_u8[next_l],
                    self.pool_s13_u8,
                    self.s13_elems_u8,
                    self.host_s2_u8[next_l],
                    self.pool_s2_u8,
                    self.s2_elems_u8,
                    self._oracle.fetch_slots,
                    self._oracle.fetch_experts,
                    self._oracle.fetch_count,
                    BLOCK_W=1024,
                    BLOCK_S=4096,
                    num_warps=4,
                )
                self._promo_ev_done.record(self._promo_stream)
        return hit_topk_ids

    def finish_layer_hybrid(
        self,
        layer_idx: int,
        output: torch.Tensor,
        num_tokens: int,
    ) -> None:
        assert self._cpu_moe is not None
        vault_kwargs = self._finish_layer_hybrid_pre(layer_idx)
        if (
            not vault_kwargs
            and getattr(self, "_loop_pass2_active", False)
            and getattr(self, "_loop_pass2_gpu0_only", False)
            and getattr(self, "_full_gpu0_residency", False)
        ):
            # W8-7 light S1: GPU0-only Pass 2 with FULL expert residency —
            # every routed expert hit the GPU0 pool (`tok_hit_counts ==
            # top_k`, zero mailbox rows, zero CPU-pool work, no `dev_seq`
            # advance), so the mailbox/vault merge adds exactly zero and the
            # `hybrid_join_kernel` launch is skipped bit-exactly. `output`
            # was already fully written by `moe_fused_mul_sum`. NEVER applied
            # to `finish_layer_hybrid_fused` (its kernel computes the
            # mul-sum itself) and never when a vault is engaged.
            pass
        else:
            self._cpu_moe.join(output, num_tokens, **vault_kwargs)
        self._finish_layer_hybrid_post(layer_idx)

    def finish_layer_hybrid_fused(
        self,
        layer_idx: int,
        down_output: torch.Tensor,
        topk_weights: torch.Tensor,
        hit_topk_ids: torch.Tensor,
        output: torch.Tensor,
        num_tokens: int,
    ) -> None:
        assert self._cpu_moe is not None
        vault_kwargs = self._finish_layer_hybrid_pre(layer_idx)
        self._cpu_moe.join_fused(
            down_output,
            topk_weights,
            hit_topk_ids,
            output,
            num_tokens,
            **vault_kwargs,
        )
        self._finish_layer_hybrid_post(layer_idx)

    def _finish_layer_hybrid_pre(self, layer_idx: int) -> dict[str, Any]:
        assert self._cpu_moe is not None
        vault_kwargs: dict[str, Any] = {}
        if self._remote_vault is not None:
            vault_kwargs = {
                "vault_dev_seq": self._remote_vault.vault_dev_seq,
                "vmb_dev0": self._remote_vault.vmb_dev0,
            }
        if self._cpu_moe.max_promote > 0 and not self._async_promo_enabled:
            _fetch_experts_kernel[(self.fetch_grid,)](
                self.host_w13_i32[layer_idx], self.pool_w13_i32, self.w13_elems_i32,
                self.host_w2_i32[layer_idx], self.pool_w2_i32, self.w2_elems_i32,
                self.host_s13_u8[layer_idx], self.pool_s13_u8, self.s13_elems_u8,
                self.host_s2_u8[layer_idx], self.pool_s2_u8, self.s2_elems_u8,
                self.fetch_slots, self.fetch_experts, self.fetch_count,
                BLOCK_W=1024, BLOCK_S=4096, num_warps=4,
            )
        return vault_kwargs

    def _finish_layer_hybrid_post(self, layer_idx: int) -> None:
        assert self._cpu_moe is not None
        if (
            getattr(self, "_vault_eager_drain", True)
            and self._remote_vault is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm.compilation.breakable_cudagraph import (
                BreakableCUDAGraphCapture,
            )

            if not BreakableCUDAGraphCapture.is_active():
                ev = getattr(self, "_eager_vault_ev", None)
                if ev is not None:
                    # Drain GPU0 hybrid_join_kernel via non-blocking event
                    # polling before returning to eager Python (where Triton
                    # JIT cuModuleLoad / cudaMalloc / graph capture acquires
                    # CUDA driver locks that can circularly deadlock with
                    # GPU1 cuda_vault_watcher's cudaGraphLaunch). Never runs
                    # during CUDA graph capture or replay (0 steady-state cost).
                    ev.record(torch.cuda.current_stream(self.device))
                    while not ev.query():
                        time.sleep(0.00005)
        if self._defer_promo_join:
            if (
                layer_idx == self.num_layers - 1
                or getattr(self, "_loop_pass2_active", False)
                or not self._defer_promo_now()
            ):
                torch.cuda.current_stream(self.device).wait_event(
                    self._promo_ev_done_layers[layer_idx]
                )
                self._deferred_promo_layers.discard(layer_idx)
            if layer_idx == self.num_layers - 1:
                self._deferred_promo_layers.clear()
        elif (
            self._cpu_moe.max_promote > 0 and self._async_promo_enabled
        ) or (self._oracle is not None and layer_idx + 1 < self.num_layers):
            torch.cuda.current_stream(self.device).wait_event(
                self._promo_ev_done
            )

    def _dump_route_counts(self) -> None:
        if self.route_counts is None or not self._freq_dump_path:
            return
        try:
            counts = self.route_counts.view(
                self.num_layers, self.num_experts).cpu().numpy()
            tmp = self._freq_dump_path + '.tmp.npy'
            np.save(tmp, counts)
            os.replace(tmp, self._freq_dump_path)
        except Exception:
            logger.exception("Failed to dump route counts to %s",
                            self._freq_dump_path)

    def _invalidate_tail_slots(self, new_slots: int, old_slots: int) -> None:
        _invalidate_tail_slots_kernel[(1,)](
            self.slot_of, self.owner, self.usage, self.last_step,
            self.active_n_slots_dev, new_slots, old_slots,
            BLOCK_S=512, num_warps=4,
        )

    def elastic_grow_to_available(
        self,
        reserve_bytes: int = 384 << 20,
        max_vram_target_bytes: int = 0,
    ) -> int:
        if self._vmm_pool is None:
            return self.active_slots
        free_b, total_b = torch.cuda.mem_get_info(self.device)
        elastic_reserve_gib = float(
            os.getenv("VLLM_HUMMING_ELASTIC_RESERVE_GIB", "0") or "0"
        )
        if elastic_reserve_gib > 0:
            reserve_bytes = min(
                reserve_bytes, int(elastic_reserve_gib * 1024**3)
            )
        if max_vram_target_bytes > 0:
            budget = max(
                0, max_vram_target_bytes - (total_b - free_b) - reserve_bytes
            )
        else:
            budget = max(0, free_b - reserve_bytes)
        n_slabs = budget // self._vmm_pool.bytes_per_slab
        if n_slabs > 0:
            old_active = self.active_slots
            new_active = self._vmm_pool.grow_slabs(int(n_slabs))
            self.active_slots = new_active
            self._peak_active_slots = max(
                self._peak_active_slots, new_active
            )
            self.active_n_slots_dev.fill_(new_active)
            if new_active > old_active:
                if self._remote_vault is not None:
                    self._remote_vault.drain_swaps()
                if self._remote_vault2 is not None:
                    self._remote_vault2.abort_prequeue()
                slot_list = self.slot_of.cpu().tolist()
                owner_list = self.owner.cpu().tolist()
                usage_list = self.usage.cpu().tolist()
                vault_list = (
                    self._remote_vault.vault_slot_of_dev0.cpu().tolist()
                    if self._remote_vault is not None
                    else None
                )
                num_layers = self.num_layers
                num_experts = self.num_experts
                pairs = [[] for _ in range(num_layers)]
                hot_iter = (
                    iter(self._hot_order)
                    if self._hot_order is not None else None)
                for s in range(old_active, new_active):
                    if owner_list[s] >= 0:
                        continue
                    if hot_iter is not None:
                        for l, e in hot_iter:
                            key = l * num_experts + e
                            if slot_list[key] < 0 and (
                                vault_list is None or vault_list[key] == -1
                            ):
                                break
                        else:
                            break
                    else:
                        l = s % num_layers
                        e = s // num_layers
                        while e < num_experts:
                            key = l * num_experts + e
                            if slot_list[key] < 0 and (
                                vault_list is None or vault_list[key] == -1
                            ):
                                break
                            l += 1
                            if l == num_layers:
                                l = 0
                                e += 1
                        if e >= num_experts:
                            break
                    pairs[l].append((s, e))
                    slot_list[key] = s
                    owner_list[s] = key
                    usage_list[s] = 2
                # Batched per-layer fills via chunked index_copy_ (like the vault).
                for l, layer_pairs in enumerate(pairs):
                    if not layer_pairs:
                        continue
                    ss, es = zip(*layer_pairs)
                    w13, w2, s13, s2 = self._layers_data[l]
                    c_sel = torch.tensor(es, device=w13.device)
                    c_slots = torch.tensor(ss, device=self.device)
                    pool_s13_u8 = self.pool_s13.view(torch.uint8)
                    pool_s2_u8 = self.pool_s2.view(torch.uint8)
                    for start in range(0, c_sel.numel(), 32):
                        sel = c_sel[start:start + 32]
                        slots = c_slots[start:start + 32]
                        self.pool_w13.index_copy_(
                            0, slots, w13[sel])
                        self.pool_w2.index_copy_(
                            0, slots, w2[sel])
                        if self._df_scale:
                            sel_cpu = sel.cpu()
                            pool_s13_u8.index_copy_(
                                0, slots,
                                self._df_host_s13_u8[l][sel_cpu].to(
                                    self.device, non_blocking=True))
                            pool_s2_u8.index_copy_(
                                0, slots,
                                self._df_host_s2_u8[l][sel_cpu].to(
                                    self.device, non_blocking=True))
                        else:
                            pool_s13_u8.index_copy_(
                                0, slots,
                                s13.view(torch.uint8)[sel])
                            pool_s2_u8.index_copy_(
                                0, slots,
                                s2.view(torch.uint8)[sel])
                self.slot_of.copy_(
                    torch.as_tensor(slot_list, dtype=torch.int32))
                self.owner.copy_(
                    torch.as_tensor(owner_list, dtype=torch.int32))
                self.usage.copy_(
                    torch.as_tensor(usage_list, dtype=torch.int64))
                torch.cuda.synchronize(self.device)
                self._full_gpu0_residency = (
                    sum(1 for v in slot_list if v >= 0)
                    >= self.num_layers * self.num_experts
                )
            logger.info(
                "HummingExpertCache elastic VMM expanded: %d -> %d/%d slots"
                " (%.1f%%, %.2f GiB)",
                old_active, new_active, self.n_slots,
                100.0 * new_active / self.n_slots,
                self._vmm_pool.physical_bytes / 1024**3,
            )
        return self.active_slots

    def shrink_to_free(self, needed_bytes: int) -> int:
        self._sync_pending_prefetch()
        if self._remote_vault is not None:
            self._remote_vault.drain_swaps()
        if self._remote_vault2 is not None:
            self._remote_vault2.abort_prequeue()
        if self._vmm_pool is None or needed_bytes <= 0:
            return 0
        n_slabs = (
            needed_bytes + self._vmm_pool.bytes_per_slab - 1
        ) // self._vmm_pool.bytes_per_slab
        old_slots = self.active_slots
        new_slots = self._vmm_pool.shrink_slabs(
            int(n_slabs), self._invalidate_tail_slots
        )
        self.active_slots = new_slots
        self._peak_active_slots = max(
            self._peak_active_slots, new_slots
        )
        # W8-7 P1-10 light S1: exact latch refresh. Shrinking can only LOSE
        # GPU0-resident experts (tail-slot invalidation), never gain them:
        # below full capacity the latch is trivially False; at/above it, the
        # latch survives only if it was already True AND every expert is
        # still GPU0-resident (`slot_of >= 0`). `shrink_to_free` is already
        # a rare host-synced VMM op, so this `.item()` adds no hot-path
        # cost while being 100% exact.
        total = self.num_layers * self.num_experts
        if new_slots < total:
            self._full_gpu0_residency = False
        else:
            self._full_gpu0_residency = (
                self._full_gpu0_residency
                and bool((self.slot_of >= 0).all().item())
            )
        freed = (
            (old_slots - new_slots)
            // self._vmm_pool.slab_slots
            * self._vmm_pool.bytes_per_slab
        )
        if freed > 0:
            self._last_shrink_time = time.monotonic()
            logger.info(
                "HummingExpertCache elastic VMM shrunk: %d -> %d slots"
                " (freed %.2f GiB for KV)",
                old_slots, new_slots, freed / 1024**3,
            )
        return freed


def maybe_init_humming_expert_cache(
    model: torch.nn.Module, vllm_config: Any
) -> HummingExpertCache | None:
    if os.getenv("VLLM_HUMMING_EXPERT_CACHE", "auto").strip().lower() == "0":
        return None
    from vllm.distributed.parallel_state import (
        get_pp_group,
        model_parallel_is_initialized,
    )
    from vllm.distributed.pp_auto_topology import get_cached_pp_topology_plan
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )

    matched = []
    for name, m in model.named_modules():
        qm = getattr(m, "quant_method", None)
        mk = getattr(qm, "moe_kernel", None) if qm is not None else None
        fe = getattr(mk, "fused_experts", None) if mk is not None else None
        w13 = getattr(m, "w13_weight", None)
        if (
            isinstance(fe, HummingIndexedExperts)
            and w13 is not None
            and getattr(w13, "_vllm_is_uva_offloaded", False)
        ):
            matched.append((name, m, fe))
    if not matched:
        return None

    device = torch.device("cuda", torch.cuda.current_device())
    layers_data = [
        (m.w13_weight.data, m.w2_weight.data, m.w13_weight_scale.data, m.w2_weight_scale.data)
        for _, m, _ in matched
    ]
    num_experts = int(layers_data[0][0].shape[0])
    if is_df_scale_enabled() and can_use_df_scale(
            layers_data[0][2], layers_data[0][3]):
        bytes_per_expert = (
            int(layers_data[0][0][0].nbytes)
            + int(layers_data[0][1][0].nbytes)
            + 32768 + 32768
        )
    else:
        bytes_per_expert = sum(int(t[0].nbytes) for t in layers_data[0])
    max_slots = len(matched) * num_experts
    kv_reserve_gib = float(os.getenv("VLLM_HUMMING_KV_RESERVE_GIB", "0"))
    if kv_reserve_gib > 0:
        kv_b = int(kv_reserve_gib * 1024**3)
    else:
        pp_rank = get_pp_group().rank_in_group if model_parallel_is_initialized() else 0
        plan = get_cached_pp_topology_plan()
        if plan is not None and pp_rank < len(plan.required_kv_gib_per_rank):
            kv_b = int(plan.required_kv_gib_per_rank[pp_rank] * 1024**3)
        else:
            kv_b = int(4.5 * 1024**3)
    spec_config = vllm_config.speculative_config
    if (
        spec_config is not None
        and spec_config.method not in (None, "mtp", "ngram", "suffix")
    ):
        if int(os.getenv("VLLM_DFLASH_FULL_ATTN_WINDOW", "0")) > 0:
            kv_b += int(0.35 * 1024**3)
        else:
            kv_b += int(1.6 * 1024**3)

    override = int(os.getenv("VLLM_HUMMING_EXPERT_CACHE_SLOTS", "0"))
    target_b = 0
    if override > 0:
        n_slots = max(num_experts, min(max_slots, override))
    else:
        free_b, total_b = torch.cuda.mem_get_info(device)
        util = float(vllm_config.cache_config.gpu_memory_utilization)
        target_b = int(total_b * util)
        runtime_b = int(2.2 * 1024**3)
        used_b = total_b - free_b
        avail_b = max(0, target_b - used_b - kv_b - runtime_b)
        n_slots = max(num_experts, min(max_slots, avail_b // bytes_per_expert))

    elastic = os.getenv("VLLM_HUMMING_VMM_ELASTIC", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if elastic:
        elastic_max_slots = min(max_slots, n_slots + int(kv_b // bytes_per_expert))
        cache = HummingExpertCache(
            layers_data,
            n_slots,
            device,
            elastic_max_slots=elastic_max_slots,
            template_fe=matched[0][2],
        )
        cache._vram_target_b = target_b
    else:
        cache = HummingExpertCache(
            layers_data, n_slots, device, template_fe=matched[0][2]
        )

    for idx, (_, _m, fe) in enumerate(matched):
        fe._expert_cache = cache
        fe._cache_layer_idx = idx
        fe.humming_configs["w13"] = dataclasses.replace(fe.humming_configs["w13"], num_experts=cache.n_slots)
        fe.humming_configs["w2"] = dataclasses.replace(fe.humming_configs["w2"], num_experts=cache.n_slots)
        fe.w13_tuning_config = _hm.get_heuristics_config(
            layer_config=fe.humming_configs["w13"],
            use_f16_accum=fe.compute_config["use_f16_accum"],
            use_batch_invariant=fe.compute_config["use_batch_invariant"],
            gemm_type=fe.humming_gemm_type(),
        )
        fe.w2_tuning_config = _hm.get_heuristics_config(
            layer_config=fe.humming_configs["w2"],
            use_f16_accum=fe.compute_config["use_f16_accum"],
            use_batch_invariant=fe.compute_config["use_batch_invariant"],
            gemm_type=fe.humming_gemm_type(),
        )
        fe.w13_tuning_config_str = json.dumps(fe.w13_tuning_config)
        fe.w2_tuning_config_str = json.dumps(fe.w2_tuning_config)

    pool_gib = (cache.active_slots * bytes_per_expert) / 1024**3
    host_gib = (max_slots * bytes_per_expert) / 1024**3
    logger.info(
        "HummingExpertCache active: %d layers, %d/%d GPU slots (%.1f%%, %.2f GiB VRAM), %.2f GiB pinned UVA host bank.",
        len(matched), cache.active_slots, cache.n_slots,
        100.0 * cache.active_slots / cache.n_slots, pool_gib, host_gib,
    )
    return cache
