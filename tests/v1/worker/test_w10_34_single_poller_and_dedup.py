# SPDX-License-Identifier: Apache-2.0
"""W10-34 tests: single-poller fused join, GPU0-VRAM mask packing, and x_bf16 dedup."""

from __future__ import annotations

import ctypes

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import (
    CpuMoeLayerDesc,
    _load_or_build_lib,
)

CPU_MOE_MAX_M = 8
CPU_MOE_MAX_K = 768
CPU_MOE_MAX_MISS = 80
VAULT_MAX_TOPK = 16


class CpuMoeMailboxView(ctypes.Structure):
    _fields_ = [
        ("doorbell", ctypes.c_uint32),
        ("alt_x_row_mask", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32 * 14),
        ("done", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32 * 15),
        ("layer_idx", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("n_miss_experts", ctypes.c_int32),
        ("miss_row_mask", ctypes.c_uint32),
        ("miss_eids", ctypes.c_int32 * CPU_MOE_MAX_MISS),
        ("miss_ntoks", ctypes.c_int32 * CPU_MOE_MAX_MISS),
        ("miss_toks", (ctypes.c_int32 * CPU_MOE_MAX_M) * CPU_MOE_MAX_MISS),
        ("miss_weights", (ctypes.c_float * CPU_MOE_MAX_M) * CPU_MOE_MAX_MISS),
        ("_pad_x", ctypes.c_uint8 * 48),
        ("x_bf16", ctypes.c_uint16 * (CPU_MOE_MAX_M * CPU_MOE_MAX_K)),
        ("y_f32", ctypes.c_float * (CPU_MOE_MAX_M * CPU_MOE_MAX_K)),
    ]


class RemoteVaultMailboxView(ctypes.Structure):
    _fields_ = [
        ("doorbell", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32 * 15),
        ("done", ctypes.c_uint32),
        ("vault_row_mask", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32 * 14),
        ("layer_idx", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("topk", ctypes.c_int32),
        ("n_vault_routes", ctypes.c_int32),
        ("vault_topk_ids", ctypes.c_int32 * (CPU_MOE_MAX_M * VAULT_MAX_TOPK)),
        ("vault_weights", ctypes.c_float * (CPU_MOE_MAX_M * VAULT_MAX_TOPK)),
        ("_pad_x", ctypes.c_uint8 * 48),
        ("x_bf16", ctypes.c_uint16 * (CPU_MOE_MAX_M * CPU_MOE_MAX_K)),
        ("y_bf16", ctypes.c_uint16 * (CPU_MOE_MAX_M * CPU_MOE_MAX_K)),
    ]


def _alloc_pair(lib):
    mb_dev = ctypes.c_void_p()
    mb_host = lib.cuda_moe_alloc_mailbox(ctypes.byref(mb_dev))
    assert mb_host
    vmb_dev0 = ctypes.c_void_p()
    vmb_dev1 = ctypes.c_void_p()
    lib.cuda_vault_alloc_mailbox.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.cuda_vault_alloc_mailbox.restype = ctypes.c_void_p
    lib.cuda_vault_free_mailbox.argtypes = [ctypes.c_void_p]
    lib.cuda_vault_free_mailbox.restype = None
    vmb_host = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(vmb_dev0), 0, ctypes.byref(vmb_dev1)
    )
    assert vmb_host
    return mb_host, mb_dev.value, vmb_host, vmb_dev0.value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 2, 4, 8])
@pytest.mark.parametrize("packed_masks", [True, False])
@pytest.mark.parametrize("regime", ["all_modes", "hits_only", "empty_no_work"])
def test_single_poller_join_bit_exact_and_zero_pcie_mask_read(
    monkeypatch: pytest.MonkeyPatch, m: int, packed_masks: bool, regime: str
) -> None:
    """1-CTA single-poller join must be bit-for-bit identical to legacy M-CTA."""
    lib = _load_or_build_lib()
    dev = torch.device("cuda:0")
    mb_host, mb_dev, vmb_host, vmb_dev0 = _alloc_pair(lib)
    try:
        mb = CpuMoeMailboxView.from_address(mb_host)
        vmb = RemoteVaultMailboxView.from_address(vmb_host)
        torch.manual_seed(100 + m * 17)
        topk, k = 10, CPU_MOE_MAX_K

        down_out = torch.randn((m, topk, k), device=dev, dtype=torch.bfloat16)
        topk_w = torch.rand((m, topk), device=dev, dtype=torch.float32) * 0.5
        hit_ids = torch.full((m, topk), -1, device=dev, dtype=torch.int32)
        miss_mask = 0
        vault_mask = 0

        if regime == "all_modes":
            for r in range(m):
                if r % 3 != 2:
                    hit_ids[r, 0] = r
                    hit_ids[r, 3] = r + 10
                if r % 2 == 0:
                    miss_mask |= 1 << r
                if r % 3 != 0 or r == 0:
                    vault_mask |= 1 << r
            seq, vseq = 7, 11
        elif regime == "hits_only":
            for r in range(m):
                if r % 2 == 0:
                    hit_ids[r, 1] = r
            seq, vseq = 0, 0
        else:
            seq, vseq = 0, 0

        # Populate CPU y_f32 and Vault y_bf16
        y_cpu = torch.randn((m, k), dtype=torch.float32)
        y_vlt = torch.randn((m, k), dtype=torch.bfloat16)
        ctypes.memmove(mb.y_f32, y_cpu.data_ptr(), m * k * 4)
        ctypes.memmove(vmb.y_bf16, y_vlt.data_ptr(), m * k * 2)
        mb.done = seq
        vmb.done = vseq

        if packed_masks:
            # Poison PCIe masks: kernel MUST read GPU0-VRAM packed masks instead!
            mb.miss_row_mask = 0xDEADBEEF
            vmb.vault_row_mask = 0xCAFEBABE
            raw_seq = ((miss_mask & 0xFF) << 24) | seq if seq else 0
            raw_vseq = ((vault_mask & 0xFF) << 24) | vseq if vseq else 0
        else:
            mb.miss_row_mask = miss_mask
            vmb.vault_row_mask = vault_mask
            raw_seq = seq
            raw_vseq = vseq

        dev_seq = torch.tensor([seq, raw_seq], dtype=torch.uint32, device=dev)
        vdev_seq = torch.tensor([vseq, raw_vseq], dtype=torch.uint32, device=dev)

        sentinel = torch.full((m, k), 3.25, device=dev, dtype=torch.bfloat16)
        out_leg = sentinel.clone()
        out_1cta = sentinel.clone()
        stream = torch.cuda.current_stream(dev).cuda_stream

        monkeypatch.setenv("VLLM_HUMMING_SINGLE_POLLER_JOIN", "0")
        lib.cuda_moe_launch_mul_sum_join(
            down_out.data_ptr(),
            topk_w.data_ptr(),
            hit_ids.data_ptr(),
            out_leg.data_ptr(),
            dev_seq.data_ptr(),
            mb_dev,
            m,
            topk,
            k,
            vdev_seq.data_ptr(),
            vmb_dev0,
            stream,
        )

        monkeypatch.setenv("VLLM_HUMMING_SINGLE_POLLER_JOIN", "1")
        lib.cuda_moe_launch_mul_sum_join(
            down_out.data_ptr(),
            topk_w.data_ptr(),
            hit_ids.data_ptr(),
            out_1cta.data_ptr(),
            dev_seq.data_ptr(),
            mb_dev,
            m,
            topk,
            k,
            vdev_seq.data_ptr(),
            vmb_dev0,
            stream,
        )
        torch.accelerator.synchronize()
        assert torch.equal(out_leg, out_1cta)

        # Verify CUDA graph capture + 10 replays match eagerly
        out_cg = sentinel.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            lib.cuda_moe_launch_mul_sum_join(
                down_out.data_ptr(),
                topk_w.data_ptr(),
                hit_ids.data_ptr(),
                out_cg.data_ptr(),
                dev_seq.data_ptr(),
                mb_dev,
                m,
                topk,
                k,
                vdev_seq.data_ptr(),
                vmb_dev0,
                torch.cuda.current_stream(dev).cuda_stream,
            )
        for _ in range(10):
            out_cg.copy_(sentinel)
            g.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out_leg, out_cg)
    finally:
        lib.cuda_vault_free_mailbox(vmb_host)
        lib.cuda_moe_free_mailbox(mb_host)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dual_mailbox_x_bf16_dedup_and_seq24_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping miss+vault rows skip mb->x_bf16 writes; CPU reads vmb->x_bf16."""
    lib = _load_or_build_lib()
    dev = torch.device("cuda:0")
    mb_host, mb_dev, vmb_host, vmb_dev0 = _alloc_pair(lib)
    try:
        mb = CpuMoeMailboxView.from_address(mb_host)
        vmb = RemoteVaultMailboxView.from_address(vmb_host)
        torch.manual_seed(321)

        m, topk, k, num_experts = 4, 4, CPU_MOE_MAX_K, 32
        x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)

        # Expert 0..3 -> GPU0 hit; Expert 4..7 -> GPU1 Vault; Expert 8..31 -> CPU miss
        slot_of = torch.full((num_experts,), -1, device=dev, dtype=torch.int32)
        slot_of[:4] = torch.arange(4, dtype=torch.int32, device=dev)
        vault_slot_of = torch.full((num_experts,), -1, device=dev, dtype=torch.int32)
        vault_slot_of[4:8] = torch.arange(4, dtype=torch.int32, device=dev)

        # Row 0: hit + miss + vault (OVERLAP -> skip mb->x_bf16[0]!)
        # Row 1: miss ONLY (must write mb->x_bf16[1]!)
        # Row 2: vault ONLY (must write vmb->x_bf16[2], skip mb->x_bf16[2]!)
        # Row 3: hit + miss + vault (OVERLAP -> skip mb->x_bf16[3]!)
        topk_ids = torch.tensor(
            [
                [0, 4, 8, 9],
                [10, 11, 0, 1],
                [5, 6, 2, 3],
                [7, 12, 0, 1],
            ],
            device=dev,
            dtype=torch.int32,
        )
        topk_w = torch.full((m, topk), 0.25, device=dev, dtype=torch.float32)

        hit_topk = torch.empty_like(topk_ids)
        tok_hits = torch.zeros((m,), device=dev, dtype=torch.int32)
        usage = torch.zeros((8,), device=dev, dtype=torch.int64)
        last_step = torch.zeros((8,), device=dev, dtype=torch.int64)
        step = torch.zeros((1,), device=dev, dtype=torch.int64)
        # Test exact 24-bit wraparound: 0x00FFFFFF -> 1!
        dev_seq = torch.tensor([0x00FFFFFF, 0], dtype=torch.int32, device=dev)
        vdev_seq = torch.tensor([0x00FFFFFF, 0], dtype=torch.int32, device=dev)
        stats = torch.zeros((3,), device=dev, dtype=torch.int64)
        owner = torch.full((8,), -1, device=dev, dtype=torch.int32)
        miss_count = torch.zeros((num_experts,), device=dev, dtype=torch.int32)
        fetch_slots = torch.zeros((4,), device=dev, dtype=torch.int32)
        fetch_experts = torch.zeros((4,), device=dev, dtype=torch.int32)
        fetch_count = torch.zeros((1,), device=dev, dtype=torch.int32)
        active_n = torch.tensor([4], device=dev, dtype=torch.int32)

        # Register vault x pointer & poison mb->x_bf16 with sentinel 0x5555
        lib.cpu_moe_set_vault_x_ptr(vmb_host)
        lib.cuda_moe_set_vault_x_registered(1)
        ctypes.memset(mb.x_bf16, 0x55, m * k * 2)
        ctypes.memset(vmb.x_bf16, 0xAA, m * k * 2)
        monkeypatch.setenv("VLLM_HUMMING_DEDUP_X_BF16", "1")

        stream = torch.cuda.current_stream(dev).cuda_stream
        lib.cuda_moe_launch_dispatch(
            x.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            hit_topk.data_ptr(),
            tok_hits.data_ptr(),
            slot_of.data_ptr(),
            usage.data_ptr(),
            last_step.data_ptr(),
            step.data_ptr(),
            dev_seq.data_ptr(),
            stats.data_ptr(),
            mb_dev,
            0,
            num_experts,
            m,
            topk,
            k,
            owner.data_ptr(),
            miss_count.data_ptr(),
            fetch_slots.data_ptr(),
            fetch_experts.data_ptr(),
            fetch_count.data_ptr(),
            active_n.data_ptr(),
            0,
            0,
            vault_slot_of.data_ptr(),
            vdev_seq.data_ptr(),
            vmb_dev0,
            0,
            0,
            64,
            448,
            stream,
        )
        torch.accelerator.synchronize()

        expected_miss = (1 << 0) | (1 << 1) | (1 << 3)
        expected_vault = (1 << 0) | (1 << 2) | (1 << 3)
        expected_overlap = expected_miss & expected_vault  # rows 0 & 3

        assert mb.miss_row_mask == expected_miss
        assert mb.alt_x_row_mask == expected_overlap
        # Seq wrapped cleanly from 0x00FFFFFF -> 1 and packed masks into top 8 bits!
        assert mb.doorbell == 1
        assert vmb.doorbell == 1
        dseq = dev_seq.cpu().tolist()
        vseq = vdev_seq.cpu().tolist()
        assert dseq[0] == 1
        assert (dseq[1] & 0x00FFFFFF) == 1
        assert ((dseq[1] >> 24) & 0xFF) == expected_miss
        assert vseq[0] == 1
        assert (vseq[1] & 0x00FFFFFF) == 1
        assert ((vseq[1] >> 24) & 0xFF) == expected_vault

        # mb->x_bf16 rows 0, 2, 3 must stay untouched (0x5555); row 1 matches x[1]
        x_u16 = x.view(torch.uint16).cpu()
        mb_x = torch.frombuffer(bytearray(mb.x_bf16), dtype=torch.uint16).view(
            CPU_MOE_MAX_M, k
        )
        vmb_x = torch.frombuffer(bytearray(vmb.x_bf16), dtype=torch.uint16).view(
            CPU_MOE_MAX_M, k
        )
        for r in (0, 2, 3):
            assert (mb_x[r] == 0x5555).all(), f"row {r} should not be written to mb"
        assert torch.equal(mb_x[1], x_u16[1])
        for r in (0, 2, 3):
            assert torch.equal(vmb_x[r], x_u16[r])
        assert (vmb_x[1] == 0xAAAA).all()

        # Prove end-to-end AVX2 CPU pool produces bit-exact y_f32 (dedup ON vs OFF)
        n1, k1 = 128, CPU_MOE_MAX_K
        w13 = torch.randint(
            -100000, 100000, (num_experts, k1 // 16, 2 * n1), dtype=torch.int32
        )
        s13 = torch.full((num_experts, k1 // 32, n1), 124, dtype=torch.uint8)
        w2 = torch.randint(
            -100000, 100000, (num_experts, n1 // 16, 2 * k1), dtype=torch.int32
        )
        s2 = torch.full((num_experts, n1 // 32, k1), 124, dtype=torch.uint8)
        descs = (CpuMoeLayerDesc * 1)(
            CpuMoeLayerDesc(
                w13=w13.data_ptr(),
                s13=s13.data_ptr(),
                w2=w2.data_ptr(),
                s2=s2.data_ptr(),
                N1=n1,
                K1=k1,
            )
        )
        # Reset doorbell before starting pool
        mb.doorbell = 0
        mb.done = 0
        lib.cpu_moe_pool_start(mb_host, descs, 1, 2)
        try:
            # Run with dedup=1 (alt_x_row_mask = rows 0 & 3 read from vmb->x_bf16)
            mb.doorbell = 1
            while mb.done != 1:
                pass
            y_dedup = torch.frombuffer(bytearray(mb.y_f32), dtype=torch.float32).clone()

            # Run with dedup=0 (copy all miss rows into mb->x_bf16, alt_x_row_mask = 0)
            for r in (0, 1, 3):
                ctypes.memmove(
                    ctypes.addressof(mb.x_bf16) + r * k * 2,
                    x_u16[r].contiguous().data_ptr(),
                    k * 2,
                )
            mb.alt_x_row_mask = 0
            mb.doorbell = 2
            while mb.done != 2:
                pass
            y_plain = torch.frombuffer(bytearray(mb.y_f32), dtype=torch.float32).clone()
            assert torch.equal(y_dedup[: m * k], y_plain[: m * k])
        finally:
            lib.cpu_moe_pool_stop()

        # Verify rollback VLLM_HUMMING_DEDUP_X_BF16=0 writes ALL miss rows to mb->x_bf16
        monkeypatch.setenv("VLLM_HUMMING_DEDUP_X_BF16", "0")
        ctypes.memset(mb.x_bf16, 0x55, m * k * 2)
        lib.cuda_moe_launch_dispatch(
            x.data_ptr(), topk_ids.data_ptr(), topk_w.data_ptr(),
            hit_topk.data_ptr(), tok_hits.data_ptr(), slot_of.data_ptr(),
            usage.data_ptr(), last_step.data_ptr(), step.data_ptr(),
            dev_seq.data_ptr(), stats.data_ptr(), mb_dev,
            0, num_experts, m, topk, k, owner.data_ptr(), miss_count.data_ptr(),
            fetch_slots.data_ptr(), fetch_experts.data_ptr(), fetch_count.data_ptr(),
            active_n.data_ptr(), 0, 0, vault_slot_of.data_ptr(),
            vdev_seq.data_ptr(), vmb_dev0, 0, 0, 64, 448, stream,
        )
        torch.accelerator.synchronize()
        assert mb.alt_x_row_mask == 0
        mb_x_off = torch.frombuffer(bytearray(mb.x_bf16), dtype=torch.uint16).view(
            CPU_MOE_MAX_M, k
        )
        for r in (0, 1, 3):
            assert torch.equal(mb_x_off[r], x_u16[r])
    finally:
        lib.cuda_vault_free_mailbox(vmb_host)
        vmb_host = None

    # After freeing vault mailbox, dedup registration must auto-clear even with env=1
    try:
        monkeypatch.setenv("VLLM_HUMMING_DEDUP_X_BF16", "1")
        ctypes.memset(mb.x_bf16, 0x55, m * k * 2)
        lib.cuda_moe_launch_dispatch(
            x.data_ptr(), topk_ids.data_ptr(), topk_w.data_ptr(),
            hit_topk.data_ptr(), tok_hits.data_ptr(), slot_of.data_ptr(),
            usage.data_ptr(), last_step.data_ptr(), step.data_ptr(),
            dev_seq.data_ptr(), stats.data_ptr(), mb_dev,
            0, num_experts, m, topk, k, owner.data_ptr(), miss_count.data_ptr(),
            fetch_slots.data_ptr(), fetch_experts.data_ptr(), fetch_count.data_ptr(),
            active_n.data_ptr(), 0, 0, 0, 0, 0, 0, 0, 64, 448, stream,
        )
        torch.accelerator.synchronize()
        assert mb.alt_x_row_mask == 0
    finally:
        lib.cuda_moe_free_mailbox(mb_host)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k_dim", [256, 260])
def test_single_poller_edge_cases_null_vmb_empty_row_and_k_fallback(
    monkeypatch: pytest.MonkeyPatch, k_dim: int
) -> None:
    """Verify null vmb, empty row zero-overwrite when expected!=0, and K fallback."""
    lib = _load_or_build_lib()
    dev = torch.device("cuda:0")
    mb_dev = ctypes.c_void_p()
    mb_host = lib.cuda_moe_alloc_mailbox(ctypes.byref(mb_dev))
    assert mb_host
    try:
        mb = CpuMoeMailboxView.from_address(mb_host)
        torch.manual_seed(555 + k_dim)
        m, topk = 4, 8
        down_out = torch.randn((m, topk, k_dim), device=dev, dtype=torch.bfloat16)
        topk_w = torch.rand((m, topk), device=dev, dtype=torch.float32) * 0.5
        # Row 0: hit only; Row 1: miss only; Row 2: NEITHER hit nor miss! Row 3: both
        hit_ids = torch.full((m, topk), -1, device=dev, dtype=torch.int32)
        hit_ids[0, 0] = 1
        hit_ids[3, 2] = 2
        miss_mask = (1 << 1) | (1 << 3)
        y_cpu = torch.randn((m, k_dim), dtype=torch.float32)
        ctypes.memmove(mb.y_f32, y_cpu.data_ptr(), m * k_dim * 4)
        mb.done = 5
        mb.miss_row_mask = 0xDEADBEEF
        raw_seq = ((miss_mask & 0xFF) << 24) | 5
        dev_seq = torch.tensor([5, raw_seq], dtype=torch.uint32, device=dev)

        sentinel = torch.full((m, k_dim), 4.5, device=dev, dtype=torch.bfloat16)
        out_leg = sentinel.clone()
        out_new = sentinel.clone()
        stream = torch.cuda.current_stream(dev).cuda_stream

        monkeypatch.setenv("VLLM_HUMMING_SINGLE_POLLER_JOIN", "0")
        lib.cuda_moe_launch_mul_sum_join(
            down_out.data_ptr(), topk_w.data_ptr(), hit_ids.data_ptr(),
            out_leg.data_ptr(), dev_seq.data_ptr(), mb_dev.value,
            m, topk, k_dim, 0, 0, stream,
        )
        monkeypatch.setenv("VLLM_HUMMING_SINGLE_POLLER_JOIN", "1")
        lib.cuda_moe_launch_mul_sum_join(
            down_out.data_ptr(), topk_w.data_ptr(), hit_ids.data_ptr(),
            out_new.data_ptr(), dev_seq.data_ptr(), mb_dev.value,
            m, topk, k_dim, 0, 0, stream,
        )
        torch.accelerator.synchronize()
        assert torch.equal(out_leg, out_new)
        # Row 2 had neither hit nor miss while expected!=0 -> zeroed in both!
        if k_dim % 8 == 0:
            assert (out_new[2] == 0).all()
    finally:
        lib.cuda_moe_free_mailbox(mb_host)
