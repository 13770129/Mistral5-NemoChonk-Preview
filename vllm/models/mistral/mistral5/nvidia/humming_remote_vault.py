"""Remote vault GPU cache for cold experts evicted from the GPU0 Humming pool.

Experts not resident in the GPU0 ``HummingCpuMoe`` slot table are spilled to a
second CUDA device (the vault). Their weights live in persistent per-weight-type
pools allocated here; the C++ vault watcher thread consumes routes through the
zero-copy ``RemoteVaultMailbox`` and executes them via per-batch-size captured
graphs on the vault stream.
"""

from __future__ import annotations

import atexit
import ctypes
import os

import torch

from vllm.logger import init_logger

from .humming_cpu_moe import _load_or_build_lib
from .humming_df_scale import (
    can_use_df_scale,
    is_df_scale_enabled,
    pack_df2_w13_scale,
    pack_df4_w2_scale,
)

logger = init_logger(__name__)

_VAULT_RESERVE_GIB = float(os.getenv("VLLM_HUMMING_VAULT_RESERVE_GIB", "1.2"))
_VAULT_PEER_SLOT_FLAG = 0x10000


def _bind_vault_lib(lib: ctypes.CDLL) -> None:
    """Bind argtypes/restype for every cuda_vault_* entry point."""

    lib.cuda_vault_alloc_mailbox.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.cuda_vault_alloc_mailbox.restype = ctypes.c_void_p

    lib.cuda_vault_free_mailbox.argtypes = [ctypes.c_void_p]
    lib.cuda_vault_free_mailbox.restype = None

    lib.cuda_vault_free_mailbox_id.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.cuda_vault_free_mailbox_id.restype = None

    lib.cuda_vault_link_peer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_link_peer.restype = None

    lib.cuda_vault_create_stream.argtypes = [ctypes.c_int]
    lib.cuda_vault_create_stream.restype = ctypes.c_void_p

    lib.cuda_vault_destroy_stream.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_destroy_stream.restype = None

    lib.cuda_vault_begin_capture.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_begin_capture.restype = ctypes.c_int

    lib.cuda_vault_end_capture.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.cuda_vault_end_capture.restype = ctypes.c_int

    lib.cuda_vault_end_capture_id.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.cuda_vault_end_capture_id.restype = ctypes.c_int

    lib.cuda_vault_launch_unpack.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_unpack.restype = None

    lib.cuda_vault_launch_unpack_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_unpack_v2.restype = None

    lib.cuda_vault_launch_unpack_aligned.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_unpack_aligned.restype = None

    lib.cuda_vault_launch_unpack_aligned_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_unpack_aligned_v2.restype = None

    lib.cuda_vault_launch_remap_eids.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_remap_eids.restype = None

    lib.cuda_vault_launch_remap_eids_const.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_remap_eids_const.restype = None

    lib.cuda_vault_launch_pack_and_signal.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_pack_and_signal.restype = None

    lib.cuda_vault_launch_pack_and_signal_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_pack_and_signal_v2.restype = None

    lib.cuda_vault_launch_mul_sum_pack_and_signal.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_mul_sum_pack_and_signal.restype = None

    lib.cuda_vault_launch_mul_sum_pack_and_signal_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_mul_sum_pack_and_signal_v2.restype = None

    lib.cuda_vault_watcher_start.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_watcher_start.restype = None

    lib.cuda_vault_watcher_start_id.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_watcher_start_id.restype = None

    lib.cuda_vault_watcher_stop.argtypes = []
    lib.cuda_vault_watcher_stop.restype = None

    lib.cuda_vault_watcher_stop_id.argtypes = [ctypes.c_int]
    lib.cuda_vault_watcher_stop_id.restype = None

    lib.cuda_vault_register_exec.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_register_exec.restype = None

    lib.cuda_vault_register_exec_id.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_register_exec_id.restype = None

    lib.cuda_vault_register_prequeue_capable.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cuda_vault_register_prequeue_capable.restype = None

    lib.cuda_vault_register_prequeue_capable_id.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cuda_vault_register_prequeue_capable_id.restype = None

    lib.cuda_vault_abort_prequeue.argtypes = [ctypes.c_void_p]
    lib.cuda_vault_abort_prequeue.restype = None

    lib.cuda_vault_abort_prequeue_id.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.cuda_vault_abort_prequeue_id.restype = None

    lib.cuda_vault_register_swap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_register_swap.restype = ctypes.c_int

    lib.cuda_vault_drain_swaps.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.cuda_vault_drain_swaps.restype = None


def _pick_bs(tc, valid_m):
    for lower, upper, config in tc:
        if lower < valid_m <= upper:
            return config["block_shape"][0]
    return 64

class HummingRemoteVault:
    """Second-GPU expert cache backing HummingCpuMoe cold misses."""

    def __init__(
        self,
        layers_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                torch.Tensor]],
        template_fe: torch.Tensor,
        gpu0_slot_of_cpu: torch.Tensor,
        device0: torch.device,
        vault_dev_idx: int = 1,
        max_vram_gib: float = 21.5,
        hot_order: list[tuple[int, int]] | None = None,
        reserved_keys: set[int] | None = None,
        vault_id: int = 0,
        reserve_gib: float | None = None,
        prefill_chunk_env: str | None = None,
        prefill_chunk_default: int = 2048,
    ) -> None:
        self._closed = False
        self.vault_id = int(vault_id)
        self._reserve_gib = (
            _VAULT_RESERVE_GIB if reserve_gib is None else float(reserve_gib)
        )
        self._prefill_chunk_env = (
            prefill_chunk_env
            if prefill_chunk_env is not None
            else (
                "VLLM_HUMMING_VAULT_PREFILL_CHUNK"
                if self.vault_id == 0
                else "VLLM_HUMMING_VAULT2_PREFILL_CHUNK"
            )
        )
        self._prefill_chunk_default = int(prefill_chunk_default)
        self.lib = _load_or_build_lib()
        _bind_vault_lib(self.lib)
        self.device0 = torch.device(device0)
        self.vault_dev_idx = int(vault_dev_idx)
        self.vault_device = torch.device("cuda", self.vault_dev_idx)
        self.max_vram_gib = float(max_vram_gib)
        self.layers_data = layers_data
        self.num_layers = len(layers_data)
        if not layers_data:
            raise ValueError("layers_data must be non-empty")

        # Per-expert footprint for budget planning.
        w13, w2, s13, s2 = layers_data[0]
        self._df_scale = (
            is_df_scale_enabled()
            and can_use_df_scale(s13, s2))
        self.bytes_per_expert = (
            int(w13[0].nbytes) + int(w2[0].nbytes)
            + 32768 + 32768
        ) if self._df_scale else sum(
            int(t[0].nbytes) for t in layers_data[0])

        # Collect experts not resident on GPU0 (gpu0_slot_of_cpu < 0).
        flat_slots = gpu0_slot_of_cpu.reshape(-1).cpu()
        self.num_experts = flat_slots.numel() // self.num_layers
        cands = [
            [
                e
                for e in range(self.num_experts)
                if int(flat_slots[l * self.num_experts + e]) < 0
                and (reserved_keys is None
                     or l * self.num_experts + e not in reserved_keys)
            ]
            for l in range(self.num_layers)
        ]
        total_cands = sum(len(c) for c in cands)

        # Slot budget: VLLM_HUMMING_VAULT[2]_SLOTS overrides the VRAM-derived
        # cap (max_vram_gib minus the reserve).
        slots_env = (
            "VLLM_HUMMING_VAULT_SLOTS"
            if self.vault_id == 0
            else "VLLM_HUMMING_VAULT2_SLOTS"
        )
        env_slots = os.getenv(slots_env)
        if env_slots is not None:
            n_slots = min(total_cands, max(0, int(env_slots)))
        elif self.bytes_per_expert > 0:
            free_b, total_b = torch.cuda.mem_get_info(self.vault_device)
            used_b = total_b - free_b
            reserve_b = int(self._reserve_gib * 1024**3)
            avail_b = max(
                0, min(free_b - reserve_b,
                       int(self.max_vram_gib * 1024**3) - used_b - reserve_b))
            n_slots = min(total_cands, avail_b // self.bytes_per_expert)
        else:
            n_slots = 0

        # Round-robin assignment across layers keeps every layer represented.
        vault_slot_of_cpu = torch.full(
            (self.num_layers * self.num_experts,), -1,
            dtype=torch.int32,
        )
        cursors = [0] * self.num_layers
        next_slot = 0
        # Hot experts (e.g., Zipfian-ranked) take priority over round-robin.
        used_hot = False
        if hot_order:
            for l, e in hot_order:
                if next_slot >= n_slots:
                    break
                if 0 <= l < self.num_layers and 0 <= e < self.num_experts:
                    key = l * self.num_experts + e
                    if (
                        (reserved_keys is None or key not in reserved_keys)
                        and int(flat_slots[key]) < 0
                        and int(vault_slot_of_cpu[key]) < 0
                    ):
                        vault_slot_of_cpu[key] = next_slot
                        next_slot += 1
                        used_hot = True
        while next_slot < n_slots:
            any_left = False
            for l in range(self.num_layers):
                cursor = cursors[l]
                if cursor < len(cands[l]):
                    any_left = True
                    if next_slot < n_slots:
                        e = cands[l][cursor]
                        cursors[l] = cursor + 1
                        key = l * self.num_experts + e
                        if int(vault_slot_of_cpu[key]) < 0:
                            vault_slot_of_cpu[key] = next_slot
                            next_slot += 1
            if not any_left:
                break
        self.n_slots = next_slot
        self.vault_n_slots = self.n_slots
        self.vault_slot_of_cpu = vault_slot_of_cpu
        self.resident_keys: set[int] = set(
            torch.nonzero(vault_slot_of_cpu >= 0).reshape(-1).tolist()
        )
        self.vault_slot_of_dev0 = vault_slot_of_cpu.to(self.device0)

        self.pool_w13 = torch.empty(
            (self.n_slots, *w13.shape[1:]), dtype=w13.dtype,
            device=self.vault_device)
        self.pool_w2 = torch.empty(
            (self.n_slots, *w2.shape[1:]), dtype=w2.dtype,
            device=self.vault_device)
        if self._df_scale:
            self.pool_s13 = torch.empty(
                (self.n_slots, 32768), dtype=torch.uint8,
                device=self.vault_device)
            self.pool_s2 = torch.empty(
                (self.n_slots, 32768), dtype=torch.uint8,
                device=self.vault_device)
        else:
            self.pool_s13 = torch.empty(
                (self.n_slots, *s13.shape[1:]), dtype=s13.dtype,
                device=self.vault_device)
            self.pool_s2 = torch.empty(
                (self.n_slots, *s2.shape[1:]), dtype=s2.dtype,
                device=self.vault_device)
        self.vault_slot_of_dev1 = vault_slot_of_cpu.to(self.vault_device)

        # Copy assigned expert weights into the vault pools: gather in
        # chunks of 32 experts via CPU to avoid UVA map-buffer failures.
        if self.n_slots:
            mapping = vault_slot_of_cpu.view(
                self.num_layers, self.num_experts)
            for l, (w13, w2, s13, s2) in enumerate(layers_data):
                row = mapping[l]
                sel = torch.nonzero(row >= 0).squeeze(1)
                if sel.numel() == 0:
                    continue
                slots = row[sel].long().to(self.vault_device)
                for start in range(0, sel.numel(), 32):
                    c_sel = sel[start:start + 32]
                    c_sel_src = c_sel.to(w13.device) if w13.is_cuda else c_sel
                    c_slots = slots[start:start + 32]
                    self.pool_w13.index_copy_(
                        0, c_slots,
                        w13[c_sel_src].cpu().to(self.vault_device))
                    self.pool_w2.index_copy_(
                        0, c_slots,
                        w2[c_sel_src].cpu().to(self.vault_device))
                    if self._df_scale:
                        self.pool_s13.index_copy_(
                            0, c_slots,
                            pack_df2_w13_scale(
                                s13[c_sel_src].cpu()).to(self.vault_device))
                        self.pool_s2.index_copy_(
                            0, c_slots,
                            pack_df4_w2_scale(
                                s2[c_sel_src].cpu(),
                                ptr_device=self.vault_device).to(self.vault_device))
                    else:
                        self.pool_s13.view(torch.uint8).index_copy_(
                            0, c_slots,
                            s13.view(torch.uint8)[c_sel_src].cpu().to(
                                self.vault_device))
                        self.pool_s2.view(torch.uint8).index_copy_(
                            0, c_slots,
                            s2.view(torch.uint8)[c_sel_src].cpu().to(
                                self.vault_device))

        # Free temporary copy buffers used to populate the vault pools before
        # capturing the per-M graphs below.
        torch.cuda.empty_cache()

        # Zero-copy mailbox shared by device0 and the vault.
        dev0_ptr = ctypes.c_void_p()
        dev1_ptr = ctypes.c_void_p()
        host_ptr = self.lib.cuda_vault_alloc_mailbox(
            ctypes.byref(dev0_ptr), self.vault_dev_idx,
            ctypes.byref(dev1_ptr))
        if not host_ptr:
            raise RuntimeError("cuda_vault_alloc_mailbox failed")
        self.vmb_host = host_ptr
        self.vmb_dev0 = dev0_ptr.value
        self.vmb_dev1 = dev1_ptr.value

        self.vault_stream = self.lib.cuda_vault_create_stream(
            self.vault_dev_idx)
        if not self.vault_stream:
            self.lib.cuda_vault_free_mailbox_id(self.vault_id, self.vmb_host)
            raise RuntimeError("cuda_vault_create_stream failed")

        self._vault_stream = int(self.vault_stream)

        self.vault_dev_seq = torch.zeros((2,), dtype=torch.int32,
                                        device=self.device0)

        self._capture_graphs(template_fe)
        self._prefill_stream = torch.cuda.Stream(device=self.vault_device)
        self._prefill_h2d_stream = torch.cuda.Stream(device=self.vault_device)
        self._prefill_d2h_stream = torch.cuda.Stream(device=self.vault_device)
        self._prefill_d0_d2h_stream = torch.cuda.Stream(device=self.device0)
        self._prefill_d0_h2d_stream = torch.cuda.Stream(device=self.device0)
        self._ev_start = torch.cuda.Event()
        self._ev_done = torch.cuda.Event()
        self._ev_d0_in_ready = torch.cuda.Event()
        self._ev_d0_out_ready = torch.cuda.Event()
        self._ev_d0_out_consumed = torch.cuda.Event()
        self._ev_v_h2d_all_done = torch.cuda.Event()
        self._ev_in_free = (torch.cuda.Event(), torch.cuda.Event())
        self._ev_out_free = (torch.cuda.Event(), torch.cuda.Event())
        self._ev_d2h_chunks: list[torch.cuda.Event] = []
        self._ev_h2d_chunks: list[torch.cuda.Event] = []
        self._ev_comp_chunks: list[torch.cuda.Event] = []
        self._ev_vd2h_chunks: list[torch.cuda.Event] = []
        self._prefill_pipe_used = False
        self._prefill_pipe_active = False
        self._prefill_pipe_enabled = os.getenv(
            "VLLM_HUMMING_VAULT_PREFILL_PIPE", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        self._prefill_bufs = None
        self._prefill_pipe_bufs = None
        self._prefill_pipe_chunk: int = 0
        self._prefill_host_bufs = None
        self._prefill_out_dev0 = None
        self.lib.cuda_vault_watcher_start_id(
            self.vault_id, self.vmb_host, self.vault_dev_idx, self.vault_stream)
        atexit.register(self.close)
        logger.info(
            "HummingRemoteVault[%d] active on cuda:%d: %d/%d experts "
            "(budget %.1f GiB, %d slots) (%s)", self.vault_id,
            self.vault_dev_idx, self.n_slots, total_cands,
            self.max_vram_gib - self._reserve_gib, self.n_slots,
            "Zipfian" if used_hot else "round-robin")

    def _capture_graphs(self, template_fe: torch.Tensor) -> None:
        self._graphs = {}
        if template_fe is None or self.vault_n_slots <= 0:
            return

        import dataclasses
        import json

        import vllm.utils.humming as _hm
        from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )
        from vllm.model_executor.layers.quantization.utils.humming.activation import (
            get_humming_activation,
        )

        w13_cfg = dataclasses.replace(
            template_fe.humming_configs["w13"],
            num_experts=self.vault_n_slots)
        w2_cfg = dataclasses.replace(
            template_fe.humming_configs["w2"],
            num_experts=self.vault_n_slots)

        def _heuristics(layer_config):
            return _hm.get_heuristics_config(
                layer_config=layer_config,
                use_f16_accum=template_fe.compute_config["use_f16_accum"],
                use_batch_invariant=template_fe.compute_config[
                    "use_batch_invariant"],
                gemm_type=template_fe.humming_gemm_type())

        w13_tc = _heuristics(w13_cfg)
        w2_tc = _heuristics(w2_cfg)
        if os.getenv("VLLM_HUMMING_VAULT_STREAM_K",
                      "0").strip().lower() not in ("1", "true", "yes"):
            w13_tc = [[lo, hi, {**cfg, "use_stream_k": False}]
                      for lo, hi, cfg in w13_tc]
            w2_tc = [[lo, hi, {**cfg, "use_stream_k": False}]
                      for lo, hi, cfg in w2_tc]
        w13_tc_str = json.dumps(w13_tc)
        w2_tc_str = json.dumps(w2_tc)

        topk = int(template_fe.moe_config.experts_per_token)
        K = int(template_fe._hidden_dim)
        N_gate = int(template_fe._gate_up_dim)
        down_w = int(template_fe._down_input_width)
        down_dtype = template_fe._down_a_torch_dtype
        c_dtype = template_fe._c_torch_dtype
        compute_cfg_str = template_fe.compute_config_str
        act_kwargs = get_humming_activation(
            template_fe.moe_config.activation, template_fe.activation_config)
        v_locks = (
            torch.zeros_like(template_fe.locks, device=self.vault_device)
            if getattr(template_fe, 'locks', None) is not None else None)
        self._v_locks = v_locks
        self._w13_cfg, self._w2_cfg = w13_cfg, w2_cfg
        self._w13_tc, self._w2_tc = w13_tc, w2_tc
        self._w13_tc_str, self._w2_tc_str = w13_tc_str, w2_tc_str
        self._compute_cfg_str = compute_cfg_str
        self._act_kwargs = act_kwargs
        self._topk, self._K, self._N_gate, self._down_w = topk, K, N_gate, down_w
        self._down_dtype, self._c_dtype = down_dtype, c_dtype

        self._graph_bufs = {}
        fused_align_enabled = os.getenv(
            "VLLM_HUMMING_VAULT_FUSED_ALIGN", "1"
        ).strip().lower() not in ("0", "false", "no")
        max_m = 8
        max_valid_m = max_m * topk
        max_bs = max(
            max(_pick_bs(w13_tc, m * topk) for m in range(1, max_m + 1)),
            max(_pick_bs(w2_tc, m * topk) for m in range(1, max_m + 1)),
        )
        with torch.cuda.device(self.vault_device):
            ext_stream = torch.cuda.ExternalStream(
                int(self._vault_stream), device=self.vault_device)
            # Vault graphs M=1..8 execute strictly sequentially on vault_stream,
            # so sharing one M=8 scratch pool cuts 7x duplicate GPU1 buffers.
            v_x_max = torch.zeros(
                (max_m, K), dtype=torch.bfloat16, device=self.vault_device)
            v_topk_max = torch.full(
                (max_m, topk), -1, dtype=torch.int32,
                device=self.vault_device)
            v_weights_max = torch.zeros(
                (max_m, topk), dtype=torch.float32, device=self.vault_device)
            v_layer_idx_shared = torch.zeros(
                (1,), dtype=torch.int32, device=self.vault_device)
            v_tok_counts_max = torch.zeros(
                (max_m,), dtype=torch.int32, device=self.vault_device)
            v_gate_up_max = torch.empty(
                (max_valid_m, N_gate), dtype=c_dtype,
                device=self.vault_device)
            v_down_in_max = torch.empty(
                (max_valid_m, down_w), dtype=down_dtype,
                device=self.vault_device)
            v_down_out_max = torch.empty(
                (max_valid_m, K), dtype=c_dtype, device=self.vault_device)
            v_out_max = torch.zeros(
                (max_m, K), dtype=c_dtype, device=self.vault_device)
            v_sorted_ids_max = torch.empty(
                (max_valid_m * max_bs,), dtype=torch.int32,
                device=self.vault_device)
            v_expert_ids_max = torch.empty(
                (max_valid_m,), dtype=torch.int32, device=self.vault_device)
            v_num_padded_shared = torch.zeros(
                (1,), dtype=torch.int32, device=self.vault_device)
            v_skip_flag_shared = torch.zeros(
                (1,), dtype=torch.int32, device=self.vault_device)
            self._shared_graph_pool = (
                v_x_max, v_topk_max, v_weights_max, v_layer_idx_shared,
                v_tok_counts_max, v_gate_up_max, v_down_in_max,
                v_down_out_max, v_out_max, v_sorted_ids_max,
                v_expert_ids_max, v_num_padded_shared, v_skip_flag_shared)

            for M in range(1, max_m + 1):
                valid_m = M * topk
                bs1 = _pick_bs(w13_tc, valid_m)
                bs2 = _pick_bs(w2_tc, valid_m)
                use_fused_align = (
                    fused_align_enabled
                    and bs1 == bs2
                    and self.num_experts <= 1024
                    and valid_m <= 128
                )
                v_x = v_x_max[:M]
                v_topk = v_topk_max[:M]
                v_weights = v_weights_max[:M]
                v_layer_idx = v_layer_idx_shared
                v_tok_counts = v_tok_counts_max[:M]
                v_gate_up = v_gate_up_max[:valid_m]
                v_down_in = v_down_in_max[:valid_m]
                v_down_out = v_down_out_max[:valid_m]
                v_out = v_out_max[:M]
                max_pad = valid_m * bs1
                v_sorted_ids = v_sorted_ids_max[:max_pad]
                v_expert_ids = v_expert_ids_max[:valid_m]
                v_num_padded = v_num_padded_shared
                self._graph_bufs[M] = (
                    v_x, v_topk, v_weights, v_layer_idx, v_tok_counts,
                    v_gate_up, v_down_in, v_down_out, v_out)

                def _step():
                    cur_stream = int(torch.cuda.current_stream(
                        self.vault_device).cuda_stream)
                    if use_fused_align:
                        self.lib.cuda_vault_launch_unpack_aligned_v2(
                            self.vmb_dev1, v_x.data_ptr(), v_topk.data_ptr(),
                            v_weights.data_ptr(), v_layer_idx.data_ptr(),
                            v_tok_counts.data_ptr(),
                            self.vault_slot_of_dev1.data_ptr(),
                            v_sorted_ids.data_ptr(), v_expert_ids.data_ptr(),
                            v_num_padded.data_ptr(),
                            v_skip_flag_shared.data_ptr(), M, topk, K,
                            self.num_experts, bs1, max_pad, cur_stream)
                        sorted_ids, expert_ids, num_padded = (
                            v_sorted_ids, v_expert_ids, v_num_padded)
                    else:
                        self.lib.cuda_vault_launch_unpack_v2(
                            self.vmb_dev1, v_x.data_ptr(), v_topk.data_ptr(),
                            v_weights.data_ptr(), v_layer_idx.data_ptr(),
                            v_tok_counts.data_ptr(),
                            v_skip_flag_shared.data_ptr(), M, topk, K,
                            cur_stream)
                        (sorted_ids, expert_ids, num_padded) = (
                            moe_align_block_size(
                                topk_ids=v_topk, block_size=bs1,
                                num_experts=self.num_experts,
                                ignore_invalid_experts=True)[:3])
                        self.lib.cuda_vault_launch_remap_eids(
                            expert_ids.data_ptr(),
                            self.vault_slot_of_dev1.data_ptr(),
                            v_layer_idx.data_ptr(), expert_ids.numel(),
                            self.num_experts, cur_stream)
                    _hm.humming_forward(
                        w13_cfg, inputs=v_x, weight=self.pool_w13,
                        weight_scale=self.pool_s13, outputs=v_gate_up,
                        sorted_ids=sorted_ids, expert_ids=expert_ids,
                        num_tokens_padded=num_padded, top_k=topk,
                        compute_config=compute_cfg_str,
                        tuning_config=w13_tc_str, valid_shape_m=valid_m,
                        locks=v_locks)
                    w2_in, w2_s, w2_s2 = _hm.may_process_input(
                        w2_cfg, inputs=v_gate_up, outputs=v_down_in,
                        **act_kwargs)
                    if bs2 != bs1:
                        (sorted_ids2, expert_ids2, num_padded2) = (
                            moe_align_block_size(
                                topk_ids=v_topk, block_size=bs2,
                                num_experts=self.num_experts,
                                ignore_invalid_experts=True)[:3])
                        self.lib.cuda_vault_launch_remap_eids(
                            expert_ids2.data_ptr(),
                            self.vault_slot_of_dev1.data_ptr(),
                            v_layer_idx.data_ptr(), expert_ids2.numel(),
                            self.num_experts, cur_stream)
                    else:
                        sorted_ids2, expert_ids2, num_padded2 = (
                            sorted_ids, expert_ids, num_padded)
                    sparse_w2_done = False
                    if (
                        valid_m <= 512
                        and w2_s is None
                        and w2_s2 is None
                    ):
                        from vllm.models.mistral.mistral5.nvidia import (
                            sm86_sparse_w2,
                        )

                        sparse_w2_done = (
                            sm86_sparse_w2.is_mxfp4_w2_config(
                                w2_cfg,
                                getattr(template_fe, "quant_config", None),
                            )
                            and sm86_sparse_w2.sparse_w2_forward(
                                w2_in,
                                sorted_ids2,
                                expert_ids2,
                                num_padded2,
                                self.pool_w2,
                                self.pool_s2,
                                v_down_out,
                                valid_m,
                                bs2,
                            )
                        )
                    if not sparse_w2_done:
                        _hm.humming_forward(
                            w2_cfg, inputs=w2_in, weight=self.pool_w2,
                            weight_scale=self.pool_s2, input_scale=w2_s,
                            input_scale_2=w2_s2, outputs=v_down_out,
                            sorted_ids=sorted_ids2, expert_ids=expert_ids2,
                            num_tokens_padded=num_padded2, top_k=1,
                            compute_config=compute_cfg_str,
                            tuning_config=w2_tc_str, valid_shape_m=valid_m,
                            locks=v_locks)
                    use_fused_epilogue = (
                        os.getenv("VLLM_HUMMING_FUSED_EPILOGUE", "1")
                        .strip()
                        .lower()
                        in ("1", "true", "yes")
                        and M <= 8
                        and topk <= 16
                        and v_down_out.dtype == torch.bfloat16
                        and v_weights.dtype == torch.float32
                        and v_topk.dtype == torch.int32
                    )
                    if use_fused_epilogue:
                        self.lib.cuda_vault_launch_mul_sum_pack_and_signal_v2(
                            v_down_out.data_ptr(),
                            v_weights.data_ptr(),
                            v_topk.data_ptr(),
                            self.vmb_dev1,
                            v_layer_idx.data_ptr(),
                            v_skip_flag_shared.data_ptr(),
                            M,
                            topk,
                            K,
                            cur_stream,
                        )
                    else:
                        moe_fused_mul_sum(
                            inputs=v_down_out.view(M, topk, K),
                            topk_weights=v_weights, topk_ids=v_topk,
                            expert_map=None, outputs=v_out)
                        self.lib.cuda_vault_launch_pack_and_signal_v2(
                            v_out.data_ptr(), v_tok_counts.data_ptr(),
                            self.vmb_dev1, v_layer_idx.data_ptr(),
                            v_skip_flag_shared.data_ptr(), M, K, cur_stream)

                # Warm up on the external stream; the third execution is
                # captured into the per-M graph.
                with torch.cuda.stream(ext_stream):
                    for _ in range(2):
                        _step()
                torch.cuda.synchronize(self.vault_device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=ext_stream):
                    _step()
                self._graphs[M] = g
                self.lib.cuda_vault_register_exec_id(
                    self.vault_id, M, int(g.raw_cuda_graph_exec()))
                self.lib.cuda_vault_register_prequeue_capable_id(
                    self.vault_id, M, 1)

    def register_swap_sources(
        self,
        host_w13: list[torch.Tensor],
        host_w2: list[torch.Tensor],
        host_s13: list[torch.Tensor],
        host_s2: list[torch.Tensor],
        w13_slot_bytes: int,
        w2_slot_bytes: int,
        s13_slot_bytes: int,
        s2_slot_bytes: int,
    ) -> bool:
        """Register pinned host banks for zero-VRAM GPU0<->GPU1 vault swap."""
        if (
            self._closed
            or self.n_slots <= 0
            or not getattr(self, "vmb_host", None)
            or os.getenv("VLLM_HUMMING_VAULT_SWAP", "1").strip().lower()
            in ("0", "false", "no")
        ):
            return False
        if (
            len(host_w13) != self.num_layers
            or len(host_w2) != self.num_layers
            or len(host_s13) != self.num_layers
            or len(host_s2) != self.num_layers
        ):
            logger.warning(
                "HummingRemoteVault swap disabled: host bank layer count "
                "mismatch (%d vs %d)",
                len(host_w13),
                self.num_layers,
            )
            return False
        expected = (
            self.pool_w13[0].nbytes,
            self.pool_w2[0].nbytes,
            self.pool_s13[0].nbytes,
            self.pool_s2[0].nbytes,
        )
        actual = (
            int(w13_slot_bytes),
            int(w2_slot_bytes),
            int(s13_slot_bytes),
            int(s2_slot_bytes),
        )
        if actual != expected:
            logger.warning(
                "HummingRemoteVault swap disabled: slot byte stride mismatch "
                "host=%s vs vault=%s",
                actual,
                expected,
            )
            return False
        arr_t = ctypes.c_void_p * self.num_layers
        p_w13 = arr_t(*(int(t.data_ptr()) for t in host_w13))
        p_w2 = arr_t(*(int(t.data_ptr()) for t in host_w2))
        p_s13 = arr_t(*(int(t.data_ptr()) for t in host_s13))
        p_s2 = arr_t(*(int(t.data_ptr()) for t in host_s2))
        rc = int(
            self.lib.cuda_vault_register_swap(
                self.vmb_host,
                int(self.num_layers),
                int(self.num_experts),
                int(self.n_slots),
                int(w13_slot_bytes),
                int(w2_slot_bytes),
                int(s13_slot_bytes),
                int(s2_slot_bytes),
                ctypes.byref(p_w13),
                ctypes.byref(p_w2),
                ctypes.byref(p_s13),
                ctypes.byref(p_s2),
                int(self.pool_w13.data_ptr()),
                int(self.pool_w2.data_ptr()),
                int(self.pool_s13.data_ptr()),
                int(self.pool_s2.data_ptr()),
                int(self.vault_slot_of_dev0.data_ptr()),
                int(self.vault_slot_of_dev1.data_ptr()),
            )
        )
        if rc != 0:
            logger.warning(
                "HummingRemoteVault swap registration failed (rc=%d)", rc
            )
            return False
        self._swap_registered = True
        self._swap_host_refs = (host_w13, host_w2, host_s13, host_s2)
        logger.info(
            "HummingRemoteVault zero-VRAM GPU0<->GPU1 swap enabled "
            "(%d layers, %d vault slots, slot bytes=%s)",
            self.num_layers,
            self.n_slots,
            actual,
        )
        return True

    def drain_swaps(self, sync_dev0: bool = True) -> None:
        """Flush any in-flight GPU0<->GPU1 vault swaps before prefill/grow."""
        if (
            self._closed
            or not getattr(self, "_swap_registered", False)
            or not getattr(self, "vmb_host", None)
            or not getattr(self, "vmb_dev0", None)
        ):
            return
        dev0_stream = torch.cuda.current_stream(self.device0).cuda_stream
        self.lib.cuda_vault_drain_swaps(
            self.vmb_host,
            self.vmb_dev0,
            dev0_stream,
            1 if sync_dev0 else 0,
        )

    def abort_prequeue(self, sync_dev0: bool = True) -> None:
        """Abort any pre-queued decode graph on this vault cleanly."""
        if self._closed or not getattr(self, "vmb_host", None):
            return
        if sync_dev0:
            torch.cuda.current_stream(self.device0).synchronize()
        self.lib.cuda_vault_abort_prequeue_id(self.vault_id, self.vmb_host)

    def launch_prefill_async(self, layer_idx: int, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        import vllm.utils.humming as _hm
        from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        self.drain_swaps(sync_dev0=(layer_idx == 0))
        if (
            layer_idx == 0
            and not getattr(self, "_swap_registered", False)
            and getattr(self, "vmb_host", None)
        ):
            self.abort_prequeue(sync_dev0=True)
        base = layer_idx * self.num_experts
        lv0 = self.vault_slot_of_dev0[base:base + self.num_experts]
        valid = (topk_ids >= 0) & (topk_ids < self.num_experts)
        safe = topk_ids.clamp(0, self.num_experts - 1).long()
        in_v = valid & (lv0[safe] >= 0) & ((lv0[safe] & _VAULT_PEER_SLOT_FLAG) == 0)
        vt0 = torch.where(in_v, topk_ids, -1).to(torch.int32).contiguous()
        local_topk_ids = torch.where(in_v, -1, topk_ids)
    
        x0 = (hidden_states if (hidden_states.is_contiguous()
                                and hidden_states.dtype == torch.bfloat16)
               else hidden_states.to(torch.bfloat16).contiguous())
        tw0 = (topk_weights if (topk_weights.is_contiguous()
                                and topk_weights.dtype == torch.float32)
               else topk_weights.to(torch.float32).contiguous())
    
        M = int(topk_ids.size(0))
        if M == 0:
            self._prefill_pipe_active = False
            return local_topk_ids

        cur0 = torch.cuda.current_stream(self.device0)
        out = self._prefill_out_dev0
        if (
            out is None
            or out.device != self.device0
            or out.dtype != self._c_dtype
            or out.shape[0] < M
            or out.shape[1] != self._K
        ):
            if out is not None and self._prefill_pipe_used:
                out.record_stream(self._prefill_d0_h2d_stream)
                out.record_stream(cur0)
            out = self._prefill_out_dev0 = torch.empty(
                (M, self._K), dtype=self._c_dtype, device=self.device0
            )

        if (
            self._prefill_host_bufs is None
            or self._prefill_host_bufs[0].shape[0] < M
        ):
            if self._prefill_host_bufs is not None and self._prefill_pipe_used:
                # Drain any in-flight copies touching the old pinned buffers
                # before dropping references.
                self._ev_v_h2d_all_done.synchronize()
                self._ev_d0_out_ready.synchronize()
            self._prefill_host_bufs = (
                torch.empty(
                    (M, self._K), dtype=torch.bfloat16, pin_memory=True
                ),
                torch.empty(
                    (M, self._topk), dtype=torch.int32, pin_memory=True
                ),
                torch.empty(
                    (M, self._topk), dtype=torch.float32, pin_memory=True
                ),
                torch.empty(
                    (M, self._K), dtype=self._c_dtype, pin_memory=True
                ),
            )
        h_x, h_vt, h_tw, h_out = self._prefill_host_bufs

        if not self._prefill_pipe_enabled:
            self._prefill_pipe_active = False
            h_x[:M].copy_(x0, non_blocking=True)
            h_vt[:M].copy_(vt0, non_blocking=True)
            h_tw[:M].copy_(tw0, non_blocking=True)

            self._ev_start.record(cur0)

            with (
                torch.cuda.device(self.vault_device),
                torch.cuda.stream(self._prefill_stream),
            ):
                self._prefill_stream.wait_event(self._ev_start)
                CHUNK = 1024
                if self._prefill_bufs is None:
                    v_gate_up = torch.empty(
                        (CHUNK * self._topk, self._N_gate),
                        dtype=self._c_dtype,
                        device=self.vault_device,
                    )
                    v_down_in = torch.empty(
                        (CHUNK * self._topk, self._down_w),
                        dtype=self._down_dtype,
                        device=self.vault_device,
                    )
                    v_down_out = torch.empty(
                        (CHUNK * self._topk, self._K),
                        dtype=self._c_dtype,
                        device=self.vault_device,
                    )
                    v_out = torch.empty(
                        (CHUNK, self._K),
                        dtype=self._c_dtype,
                        device=self.vault_device,
                    )
                    self._prefill_bufs = (
                        v_gate_up,
                        v_down_in,
                        v_down_out,
                        v_out,
                    )
                v_gate_up, v_down_in, v_down_out, v_out = self._prefill_bufs

                x_v = h_x[:M].to(self.vault_device, non_blocking=True)
                tids_v = h_vt[:M].to(self.vault_device, non_blocking=True)
                tw_v = h_tw[:M].to(self.vault_device, non_blocking=True)

                lv1 = self.vault_slot_of_dev1[base : base + self.num_experts]

                def _remap(eids):
                    ve = (eids >= 0) & (eids < self.num_experts)
                    se = eids.clamp(0, self.num_experts - 1).long()
                    return torch.where(ve, lv1[se].clamp_min(0), eids)

                for s in range(0, M, CHUNK):
                    e = min(M, s + CHUNK)
                    cm = e - s
                    valid_m = cm * self._topk

                    v_out_c = v_out[:cm]
                    v_out_c.zero_()

                    bs1 = _pick_bs(self._w13_tc, valid_m)
                    bs2 = _pick_bs(self._w2_tc, valid_m)

                    sids, eids, npad = moe_align_block_size(
                        topk_ids=tids_v[s:e],
                        block_size=bs1,
                        num_experts=self.num_experts,
                        ignore_invalid_experts=True,
                    )[:3]
                    eids = _remap(eids)

                    _hm.humming_forward(
                        self._w13_cfg,
                        inputs=x_v[s:e],
                        weight=self.pool_w13,
                        weight_scale=self.pool_s13,
                        outputs=v_gate_up[:valid_m],
                        sorted_ids=sids,
                        expert_ids=eids,
                        num_tokens_padded=npad,
                        top_k=self._topk,
                        compute_config=self._compute_cfg_str,
                        tuning_config=self._w13_tc_str,
                        valid_shape_m=valid_m,
                        locks=self._v_locks,
                    )

                    w2_in, w2_s, w2_s2 = _hm.may_process_input(
                        self._w2_cfg,
                        inputs=v_gate_up[:valid_m],
                        outputs=v_down_in[:valid_m],
                        **self._act_kwargs,
                    )

                    if bs2 != bs1:
                        sids2, eids2, npad2 = moe_align_block_size(
                            topk_ids=tids_v[s:e],
                            block_size=bs2,
                            num_experts=self.num_experts,
                            ignore_invalid_experts=True,
                        )[:3]
                        eids2 = _remap(eids2)
                    else:
                        sids2, eids2, npad2 = sids, eids, npad

                    _hm.humming_forward(
                        self._w2_cfg,
                        inputs=w2_in,
                        weight=self.pool_w2,
                        weight_scale=self.pool_s2,
                        input_scale=w2_s,
                        input_scale_2=w2_s2,
                        outputs=v_down_out[:valid_m],
                        sorted_ids=sids2,
                        expert_ids=eids2,
                        num_tokens_padded=npad2,
                        top_k=1,
                        compute_config=self._compute_cfg_str,
                        tuning_config=self._w2_tc_str,
                        valid_shape_m=valid_m,
                        locks=self._v_locks,
                    )

                    moe_fused_mul_sum(
                        inputs=v_down_out[:valid_m].view(
                            cm, self._topk, self._K
                        ),
                        topk_weights=tw_v[s:e],
                        topk_ids=tids_v[s:e],
                        expert_map=None,
                        outputs=v_out_c,
                    )

                    h_out[s:e].copy_(v_out_c, non_blocking=True)

                self._ev_done.record(self._prefill_stream)
            torch.cuda.set_stream(cur0)
            return local_topk_ids

        # W10-30 / W10-38: Full-duplex chunked double-buffered prefill pipeline.
        # W10-38 defaults CHUNK=2048 when GPU1 has >=256 MiB safety margin after
        # allocation (auto-falling back to 1024 if tight), halving GPU1 Vault
        # weight reads and 64-row padding waste on 4K-1M prefills.
        if self._prefill_pipe_chunk <= 0:
            self._prefill_pipe_chunk = self._resolve_prefill_pipe_chunk()
        CHUNK = self._prefill_pipe_chunk
        n_chunks = (M + CHUNK - 1) // CHUNK
        while len(self._ev_d2h_chunks) < n_chunks:
            self._ev_d2h_chunks.append(torch.cuda.Event())
            self._ev_h2d_chunks.append(torch.cuda.Event())
            self._ev_comp_chunks.append(torch.cuda.Event())
            self._ev_vd2h_chunks.append(torch.cuda.Event())

        self._ev_d0_in_ready.record(cur0)
        x0.record_stream(self._prefill_d0_d2h_stream)
        vt0.record_stream(self._prefill_d0_d2h_stream)
        tw0.record_stream(self._prefill_d0_d2h_stream)
        out.record_stream(self._prefill_d0_h2d_stream)
        out.record_stream(cur0)

        prev_used = self._prefill_pipe_used
        # Queue chunked GPU0 -> pinned host D2H on dedicated GPU0 copy stream.
        with torch.cuda.stream(self._prefill_d0_d2h_stream):
            self._prefill_d0_d2h_stream.wait_event(self._ev_d0_in_ready)
            if prev_used:
                self._prefill_d0_d2h_stream.wait_event(self._ev_v_h2d_all_done)
            for c in range(n_chunks):
                s = c * CHUNK
                e = min(M, s + CHUNK)
                h_x[s:e].copy_(x0[s:e], non_blocking=True)
                h_vt[s:e].copy_(vt0[s:e], non_blocking=True)
                h_tw[s:e].copy_(tw0[s:e], non_blocking=True)
                self._ev_d2h_chunks[c].record(self._prefill_d0_d2h_stream)

        # Allocate double-buffered 2xCHUNK GPU1 staging once (saves peak VRAM
        # vs per-call full-M x_v allocation).
        with torch.cuda.device(self.vault_device):
            if self._prefill_pipe_bufs is None:
                v_gate_up = torch.empty(
                    (CHUNK * self._topk, self._N_gate),
                    dtype=self._c_dtype,
                    device=self.vault_device,
                )
                v_down_in = torch.empty(
                    (CHUNK * self._topk, self._down_w),
                    dtype=self._down_dtype,
                    device=self.vault_device,
                )
                v_down_out = torch.empty(
                    (CHUNK * self._topk, self._K),
                    dtype=self._c_dtype,
                    device=self.vault_device,
                )
                v_x_db = (
                    torch.empty(
                        (CHUNK, self._K),
                        dtype=torch.bfloat16,
                        device=self.vault_device,
                    ),
                    torch.empty(
                        (CHUNK, self._K),
                        dtype=torch.bfloat16,
                        device=self.vault_device,
                    ),
                )
                v_tids_db = (
                    torch.empty(
                        (CHUNK, self._topk),
                        dtype=torch.int32,
                        device=self.vault_device,
                    ),
                    torch.empty(
                        (CHUNK, self._topk),
                        dtype=torch.int32,
                        device=self.vault_device,
                    ),
                )
                v_tw_db = (
                    torch.empty(
                        (CHUNK, self._topk),
                        dtype=torch.float32,
                        device=self.vault_device,
                    ),
                    torch.empty(
                        (CHUNK, self._topk),
                        dtype=torch.float32,
                        device=self.vault_device,
                    ),
                )
                v_out_db = (
                    torch.empty(
                        (CHUNK, self._K),
                        dtype=self._c_dtype,
                        device=self.vault_device,
                    ),
                    torch.empty(
                        (CHUNK, self._K),
                        dtype=self._c_dtype,
                        device=self.vault_device,
                    ),
                )
                self._prefill_pipe_bufs = (
                    v_gate_up,
                    v_down_in,
                    v_down_out,
                    v_x_db,
                    v_tids_db,
                    v_tw_db,
                    v_out_db,
                )
            (
                v_gate_up,
                v_down_in,
                v_down_out,
                v_x_db,
                v_tids_db,
                v_tw_db,
                v_out_db,
            ) = self._prefill_pipe_bufs

            lv1 = self.vault_slot_of_dev1[base : base + self.num_experts]
            use_fast_remap = os.getenv(
                "VLLM_HUMMING_FAST_REMAP_EIDS", "1"
            ).strip().lower() not in ("0", "false", "no", "off")

            def _remap_pipe(eids):
                if (
                    use_fast_remap
                    and eids.dtype == torch.int32
                    and eids.is_contiguous()
                ):
                    n_eids = eids.numel()
                    if n_eids > 0:
                        st = int(
                            torch.cuda.current_stream(
                                self.vault_device
                            ).cuda_stream
                        )
                        self.lib.cuda_vault_launch_remap_eids_const(
                            eids.data_ptr(),
                            eids.data_ptr(),
                            self.vault_slot_of_dev1.data_ptr(),
                            base,
                            n_eids,
                            self.num_experts,
                            st,
                        )
                    return eids
                ve = (eids >= 0) & (eids < self.num_experts)
                se = eids.clamp(0, self.num_experts - 1).long()
                return torch.where(ve, lv1[se].clamp_min(0), eids)

            if prev_used:
                self._prefill_d2h_stream.wait_event(self._ev_d0_out_ready)

            for c in range(n_chunks):
                s = c * CHUNK
                e = min(M, s + CHUNK)
                cm = e - s
                slot = c & 1
                valid_m = cm * self._topk

                # Stage 1 (GPU1 H2D): pinned host -> v_*_db[slot]
                with torch.cuda.stream(self._prefill_h2d_stream):
                    self._prefill_h2d_stream.wait_event(self._ev_d2h_chunks[c])
                    if c >= 2 or prev_used:
                        self._prefill_h2d_stream.wait_event(
                            self._ev_in_free[slot]
                        )
                    v_x_db[slot][:cm].copy_(h_x[s:e], non_blocking=True)
                    v_tids_db[slot][:cm].copy_(h_vt[s:e], non_blocking=True)
                    v_tw_db[slot][:cm].copy_(h_tw[s:e], non_blocking=True)
                    self._ev_h2d_chunks[c].record(self._prefill_h2d_stream)
                    if c == n_chunks - 1:
                        self._ev_v_h2d_all_done.record(
                            self._prefill_h2d_stream
                        )

                # Stage 2 (GPU1 Compute): MoE on slot -> v_out_db[slot]
                with torch.cuda.stream(self._prefill_stream):
                    self._prefill_stream.wait_event(self._ev_h2d_chunks[c])
                    if c >= 2 or prev_used:
                        self._prefill_stream.wait_event(
                            self._ev_out_free[slot]
                        )
                    v_x_c = v_x_db[slot][:cm]
                    v_tids_c = v_tids_db[slot][:cm]
                    v_tw_c = v_tw_db[slot][:cm]
                    v_out_c = v_out_db[slot][:cm]
                    v_out_c.zero_()

                    bs1 = _pick_bs(self._w13_tc, valid_m)
                    bs2 = _pick_bs(self._w2_tc, valid_m)

                    sids, eids, npad = moe_align_block_size(
                        topk_ids=v_tids_c,
                        block_size=bs1,
                        num_experts=self.num_experts,
                        ignore_invalid_experts=True,
                    )[:3]
                    eids = _remap_pipe(eids)

                    _hm.humming_forward(
                        self._w13_cfg,
                        inputs=v_x_c,
                        weight=self.pool_w13,
                        weight_scale=self.pool_s13,
                        outputs=v_gate_up[:valid_m],
                        sorted_ids=sids,
                        expert_ids=eids,
                        num_tokens_padded=npad,
                        top_k=self._topk,
                        compute_config=self._compute_cfg_str,
                        tuning_config=self._w13_tc_str,
                        valid_shape_m=valid_m,
                        locks=self._v_locks,
                    )

                    w2_in, w2_s, w2_s2 = _hm.may_process_input(
                        self._w2_cfg,
                        inputs=v_gate_up[:valid_m],
                        outputs=v_down_in[:valid_m],
                        **self._act_kwargs,
                    )

                    if bs2 != bs1:
                        sids2, eids2, npad2 = moe_align_block_size(
                            topk_ids=v_tids_c,
                            block_size=bs2,
                            num_experts=self.num_experts,
                            ignore_invalid_experts=True,
                        )[:3]
                        eids2 = _remap_pipe(eids2)
                    else:
                        sids2, eids2, npad2 = sids, eids, npad

                    _hm.humming_forward(
                        self._w2_cfg,
                        inputs=w2_in,
                        weight=self.pool_w2,
                        weight_scale=self.pool_s2,
                        input_scale=w2_s,
                        input_scale_2=w2_s2,
                        outputs=v_down_out[:valid_m],
                        sorted_ids=sids2,
                        expert_ids=eids2,
                        num_tokens_padded=npad2,
                        top_k=1,
                        compute_config=self._compute_cfg_str,
                        tuning_config=self._w2_tc_str,
                        valid_shape_m=valid_m,
                        locks=self._v_locks,
                    )

                    moe_fused_mul_sum(
                        inputs=v_down_out[:valid_m].view(
                            cm, self._topk, self._K
                        ),
                        topk_weights=v_tw_c,
                        topk_ids=v_tids_c,
                        expert_map=None,
                        outputs=v_out_c,
                    )

                    self._ev_in_free[slot].record(self._prefill_stream)
                    self._ev_comp_chunks[c].record(self._prefill_stream)

                # Stage 3 (GPU1 D2H): v_out_db[slot] -> pinned host h_out[s:e]
                with torch.cuda.stream(self._prefill_d2h_stream):
                    self._prefill_d2h_stream.wait_event(
                        self._ev_comp_chunks[c]
                    )
                    h_out[s:e].copy_(v_out_db[slot][:cm], non_blocking=True)
                    self._ev_out_free[slot].record(self._prefill_d2h_stream)
                    self._ev_vd2h_chunks[c].record(self._prefill_d2h_stream)

        # Stage 4 (GPU0 H2D): pinned host h_out[s:e] -> _prefill_out_dev0[s:e]
        with torch.cuda.stream(self._prefill_d0_h2d_stream):
            if prev_used:
                self._prefill_d0_h2d_stream.wait_event(
                    self._ev_d0_out_consumed
                )
            for c in range(n_chunks):
                s = c * CHUNK
                e = min(M, s + CHUNK)
                self._prefill_d0_h2d_stream.wait_event(
                    self._ev_vd2h_chunks[c]
                )
                out[s:e].copy_(h_out[s:e], non_blocking=True)
            self._ev_d0_out_ready.record(self._prefill_d0_h2d_stream)

        torch.cuda.set_stream(cur0)
        self._prefill_pipe_used = True
        self._prefill_pipe_active = True
        return local_topk_ids

    def _resolve_prefill_pipe_chunk(self) -> int:
        chunk_env = getattr(
            self, "_prefill_chunk_env", "VLLM_HUMMING_VAULT_PREFILL_CHUNK"
        )
        chunk_default = int(getattr(self, "_prefill_chunk_default", 2048))
        raw = os.getenv(chunk_env, str(chunk_default)).strip()
        try:
            req = int(raw) if raw else chunk_default
        except ValueError:
            req = chunk_default
        req = max(256, min(4096, req))
        c_sz = torch.empty((), dtype=self._c_dtype).element_size()
        d_sz = torch.empty((), dtype=self._down_dtype).element_size()
        bytes_per_tok = (
            self._topk * (self._N_gate * c_sz + self._down_w * d_sz + self._K * c_sz)
            + 2 * (self._K * 2 + self._topk * 8 + self._K * c_sz)
        )
        chosen = req
        if chosen > 1024 and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(self.vault_device)
            need_b = chosen * bytes_per_tok
            if need_b + (256 << 20) > free_b:
                chosen = 1024
        logger.info(
            "HummingRemoteVault[%d] prefill pipeline CHUNK=%d (requested=%d, %.1f MiB staging)",
            getattr(self, "vault_id", 0),
            chosen,
            req,
            (chosen * bytes_per_tok) / (1024 * 1024),
        )
        return chosen

    def finish_prefill_async(self, output: torch.Tensor, num_tokens: int) -> None:
        if num_tokens <= 0:
            return
        cur0 = torch.cuda.current_stream(self.device0)
        if self._prefill_pipe_active:
            cur0.wait_event(self._ev_d0_out_ready)
            output.add_(self._prefill_out_dev0[:num_tokens])
            self._ev_d0_out_consumed.record(cur0)
            self._prefill_pipe_active = False
        else:
            cur0.wait_event(self._ev_done)
            self._prefill_out_dev0[:num_tokens].copy_(
                self._prefill_host_bufs[3][:num_tokens], non_blocking=True
            )
            output.add_(self._prefill_out_dev0[:num_tokens])
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.lib.cuda_vault_watcher_stop_id(self.vault_id)
        except Exception:
            pass
        self._graphs.clear()
        if getattr(self, "vault_stream", None):
            try:
                self.lib.cuda_vault_destroy_stream(
                    self.vault_dev_idx, self.vault_stream)
            except Exception:
                pass
            self.vault_stream = None
        if getattr(self, "vmb_host", None):
            try:
                self.lib.cuda_vault_free_mailbox_id(
                    self.vault_id, self.vmb_host)
            except Exception:
                pass
            self.vmb_host = None
        self._swap_registered = False
        self._swap_host_refs = None
        self._swap_escape_keepalive = None
        for attr in (
            "pool_w13",
            "pool_w2",
            "pool_s13",
            "pool_s2",
            "vault_slot_of_dev0",
            "vault_slot_of_dev1",
            "vault_dev_seq",
            "_prefill_bufs",
            "_prefill_pipe_bufs",
            "_prefill_host_bufs",
            "_prefill_out_dev0",
        ):
            try:
                setattr(self, attr, None)
            except Exception:
                pass
