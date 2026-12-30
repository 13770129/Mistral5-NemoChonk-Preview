# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 tests for W10-11 mailbox & PCIe x1/x8 traffic surgery:
1. Bounded n_miss flush & miss_row_mask (inactive rows untouched in mb).
2. Active-row-only vault_pack_and_signal_kernel & vault_row_mask on done line.
3. Active-row-only hybrid_join_kernel (ignores sentinel garbage on inactive
   rows, preserves hit-only rows, zeroes all-padded rows, CUDA-graph safe).
4. Promoted slot last_step pin (cur_step + num_layers) for DEFER_PROMO_JOIN."""

from __future__ import annotations

import ctypes

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import _load_or_build_lib

MAX_M = 8
MAX_K = 768
MAX_MISS = 80
VAULT_MAX_TOPK = 16


class _CpuMoeMailboxPrefix(ctypes.Structure):
    _fields_ = [
        ("doorbell", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32 * 15),
        ("done", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32 * 15),
        ("layer_idx", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("n_miss_experts", ctypes.c_int32),
        ("miss_row_mask", ctypes.c_uint32),
        ("miss_eids", ctypes.c_int32 * MAX_MISS),
        ("miss_ntoks", ctypes.c_int32 * MAX_MISS),
        ("miss_toks", (ctypes.c_int32 * MAX_M) * MAX_MISS),
        ("miss_weights", (ctypes.c_float * MAX_M) * MAX_MISS),
        ("_pad3", ctypes.c_uint8 * 48),
        ("x_bf16", ctypes.c_uint16 * (MAX_M * MAX_K)),
        ("y_f32", ctypes.c_float * (MAX_M * MAX_K)),
    ]


class _RemoteVaultMailboxHead(ctypes.Structure):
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
        ("vault_topk_ids", ctypes.c_int32 * (MAX_M * VAULT_MAX_TOPK)),
        ("vault_weights", ctypes.c_float * (MAX_M * VAULT_MAX_TOPK)),
        ("_pad2", ctypes.c_uint8 * 48),
        ("x_bf16", ctypes.c_uint16 * (MAX_M * MAX_K)),
        ("y_bf16", ctypes.c_uint16 * (MAX_M * MAX_K)),
    ]


def _need_cuda0():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


def _bind_vault_fns(lib: ctypes.CDLL) -> None:
    lib.cuda_vault_alloc_mailbox.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_alloc_mailbox.restype = ctypes.c_void_p
    lib.cuda_vault_free_mailbox.argtypes = [ctypes.c_void_p]
    lib.cuda_vault_free_mailbox.restype = None
    lib.cuda_vault_launch_pack_and_signal.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_pack_and_signal.restype = None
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


def test_bounded_miss_flush_row_masks_and_promo_pin():
    _need_cuda0()
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    _bind_vault_fns(lib)

    mb_dev = ctypes.c_void_p()
    mb_host = lib.cuda_moe_alloc_mailbox(ctypes.byref(mb_dev))
    assert mb_host
    vmb_dev0 = ctypes.c_void_p()
    vmb_dev1 = ctypes.c_void_p()
    vmb_host = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(vmb_dev0), 0, ctypes.byref(vmb_dev1)
    )
    assert vmb_host

    try:
        M, topk, K, num_experts, n_slots = 4, 4, MAX_K, 64, 32
        layer_idx = 0
        mb = _CpuMoeMailboxPrefix.from_address(mb_host)
        vmb = _RemoteVaultMailboxHead.from_address(vmb_host)

        # Fill sentinels in CPU mailbox tail and inactive x rows.
        for i in range(MAX_MISS):
            mb.miss_eids[i] = 7777
            mb.miss_ntoks[i] = 7777
        sentinel_u16 = 0xBEEF
        for i in range(M * K):
            mb.x_bf16[i] = sentinel_u16
            vmb.x_bf16[i] = sentinel_u16

        # Experts 0..19 on GPU0, 20..39 on Vault, 40..63 on CPU miss.
        slot_of = torch.full((num_experts,), -1, dtype=torch.int32, device=dev)
        slot_of[:20] = torch.arange(20, dtype=torch.int32, device=dev)
        vault_slot_of = torch.full((num_experts,), -1, dtype=torch.int32, device=dev)
        vault_slot_of[20:40] = torch.arange(20, dtype=torch.int32, device=dev)

        # Row 0: hit-only. Row 1: hit+vault. Row 2: hit+miss (expert 45).
        # Row 3: padded (-1).
        topk_ids = torch.tensor(
            [
                [0, 1, 2, 3],
                [4, 5, 22, 23],
                [6, 7, 45, 45],
                [-1, -1, -1, -1],
            ],
            dtype=torch.int32,
            device=dev,
        )
        topk_weights = torch.full((M, topk), 0.25, dtype=torch.float32, device=dev)
        x = (
            torch.arange(1, M * K + 1, dtype=torch.int32, device=dev)
            .to(torch.bfloat16)
            .view(M, K)
            .contiguous()
        )
        hit_ids = torch.empty((M, topk), dtype=torch.int32, device=dev)
        thc = torch.zeros((M,), dtype=torch.int32, device=dev)
        usage = torch.zeros((n_slots,), dtype=torch.int64, device=dev)
        last_step = torch.zeros((n_slots,), dtype=torch.int64, device=dev)
        step = torch.tensor([10], dtype=torch.int64, device=dev)
        dev_seq = torch.zeros((2,), dtype=torch.int32, device=dev)
        vault_dev_seq = torch.zeros((2,), dtype=torch.int32, device=dev)
        stats = torch.zeros((3,), dtype=torch.int64, device=dev)
        owner = torch.full((n_slots,), -1, dtype=torch.int32, device=dev)
        owner[:20] = torch.arange(20, dtype=torch.int32, device=dev)
        miss_count = torch.zeros((num_experts,), dtype=torch.int32, device=dev)
        miss_count[45] = 1  # will reach promote_thresh=2 -> triggers promo!
        fetch_slots = torch.full((4,), -1, dtype=torch.int32, device=dev)
        fetch_experts = torch.full((4,), -1, dtype=torch.int32, device=dev)
        fetch_count = torch.zeros((1,), dtype=torch.int32, device=dev)
        active_n_slots = torch.tensor([n_slots], dtype=torch.int32, device=dev)

        st = int(torch.cuda.current_stream(dev).cuda_stream)
        lib.cuda_moe_launch_dispatch(
            x.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            hit_ids.data_ptr(),
            thc.data_ptr(),
            slot_of.data_ptr(),
            usage.data_ptr(),
            last_step.data_ptr(),
            step.data_ptr(),
            dev_seq.data_ptr(),
            stats.data_ptr(),
            mb_dev.value,
            layer_idx,
            num_experts,
            M,
            topk,
            K,
            owner.data_ptr(),
            miss_count.data_ptr(),
            fetch_slots.data_ptr(),
            fetch_experts.data_ptr(),
            fetch_count.data_ptr(),
            active_n_slots.data_ptr(),
            2,  # promote_thresh
            2,  # max_promote
            vault_slot_of.data_ptr(),
            vault_dev_seq.data_ptr(),
            vmb_dev0.value,
            0,
            0,
            64,
            448,
            st,
        )
        torch.accelerator.synchronize()

        # 1. Bounded n_miss flush: only entry 0 written; entries 1..79 keep sentinel.
        assert mb.n_miss_experts == 1
        assert mb.miss_eids[0] == 45
        assert mb.miss_eids[1] == 7777
        assert mb.miss_eids[MAX_MISS - 1] == 7777
        assert mb.miss_row_mask == (1 << 2)
        assert mb.doorbell == 1
        assert vmb.doorbell == 1

        # 2. Only active rows copied into mb->x_bf16 (row 2) & vmb->x_bf16 (row 1).
        x_u16 = x.view(torch.uint16).cpu()
        for r in range(M):
            mb_row = list(mb.x_bf16[r * K : (r + 1) * K])
            vmb_row = list(vmb.x_bf16[r * K : (r + 1) * K])
            if r == 2:
                assert mb_row == x_u16[r].tolist()
            else:
                assert all(v == sentinel_u16 for v in mb_row)
            if r == 1:
                assert vmb_row == x_u16[r].tolist()
            else:
                assert all(v == sentinel_u16 for v in vmb_row)

        # 3. Promoted slot last_step pinned to cur_step (11) + num_layers (28) = 39.
        assert int(fetch_count.item()) == 1
        pslot = int(fetch_slots[0].item())
        assert pslot >= 20
        assert int(last_step[pslot].item()) == 11 + 28
    finally:
        lib.cuda_vault_free_mailbox(vmb_host)
        lib.cuda_moe_free_mailbox(mb_host)


def test_vault_pack_and_hybrid_join_active_row_masking_and_cudagraph():
    _need_cuda0()
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    _bind_vault_fns(lib)

    mb_dev = ctypes.c_void_p()
    mb_host = lib.cuda_moe_alloc_mailbox(ctypes.byref(mb_dev))
    assert mb_host
    vmb_dev0 = ctypes.c_void_p()
    vmb_dev1 = ctypes.c_void_p()
    vmb_host = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(vmb_dev0), 0, ctypes.byref(vmb_dev1)
    )
    assert vmb_host

    try:
        M, K = 4, MAX_K
        mb = _CpuMoeMailboxPrefix.from_address(mb_host)
        vmb = _RemoteVaultMailboxHead.from_address(vmb_host)

        # Pre-poison inactive rows in both mailboxes with huge garbage (9999.0).
        poison_bf16 = (
            torch.tensor([9999.0], dtype=torch.bfloat16).view(torch.uint16).item()
        )
        for i in range(M * K):
            mb.y_f32[i] = 9999.0
            vmb.y_bf16[i] = poison_bf16

        # Row 0: hit-only (value 1.5). Row 1: hit(2.0) + vault(3.5) -> 5.5.
        # Row 2: hit(4.0) + miss(1.25) -> 5.25. Row 3: padded (dirty 8888.0 -> 0.0).
        for c in range(K):
            mb.y_f32[2 * K + c] = 1.25
        mb.miss_row_mask = 1 << 2
        mb.done = 1

        src_y = torch.full((M, K), 7777.0, dtype=torch.bfloat16, device=dev)
        src_y[1].fill_(3.5)
        tok_counts = torch.tensor([0, 2, 0, 0], dtype=torch.int32, device=dev)
        vmb.doorbell = 1

        st = int(torch.cuda.current_stream(dev).cuda_stream)
        lib.cuda_vault_launch_pack_and_signal(
            src_y.data_ptr(), tok_counts.data_ptr(), vmb_dev1.value, M, K, st
        )
        torch.accelerator.synchronize()

        assert vmb.done == 1
        assert vmb.vault_row_mask == (1 << 1)
        # Verify inactive rows 0, 2, 3 in vmb->y_bf16 were NOT overwritten!
        assert vmb.y_bf16[0] == poison_bf16
        assert vmb.y_bf16[2 * K] == poison_bf16
        assert vmb.y_bf16[3 * K] == poison_bf16

        output = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
        output[0].fill_(1.5)
        output[1].fill_(2.0)
        output[2].fill_(4.0)
        output[3].fill_(8888.0)
        thc = torch.tensor([4, 2, 2, 0], dtype=torch.int32, device=dev)
        dev_seq = torch.tensor([1, 1], dtype=torch.int32, device=dev)
        vault_dev_seq = torch.tensor([1, 1], dtype=torch.int32, device=dev)

        def _launch_join():
            cur_st = int(torch.cuda.current_stream(dev).cuda_stream)
            lib.cuda_moe_launch_join(
                output.data_ptr(),
                thc.data_ptr(),
                dev_seq.data_ptr(),
                mb_dev.value,
                M,
                K,
                vault_dev_seq.data_ptr(),
                vmb_dev0.value,
                cur_st,
            )

        _launch_join()
        torch.accelerator.synchronize()
        assert torch.equal(
            output[0], torch.full((K,), 1.5, dtype=torch.bfloat16, device=dev)
        )
        assert torch.equal(
            output[1], torch.full((K,), 5.5, dtype=torch.bfloat16, device=dev)
        )
        assert torch.equal(
            output[2], torch.full((K,), 5.25, dtype=torch.bfloat16, device=dev)
        )
        assert torch.equal(
            output[3], torch.zeros((K,), dtype=torch.bfloat16, device=dev)
        )

        # Verify CUDA-graph capture & replay reproduces exact values.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _launch_join()
        output[0].fill_(1.5)
        output[1].fill_(2.0)
        output[2].fill_(4.0)
        output[3].fill_(8888.0)
        g.replay()
        torch.accelerator.synchronize()
        assert torch.equal(
            output[0], torch.full((K,), 1.5, dtype=torch.bfloat16, device=dev)
        )
        assert torch.equal(
            output[1], torch.full((K,), 5.5, dtype=torch.bfloat16, device=dev)
        )
        assert torch.equal(
            output[2], torch.full((K,), 5.25, dtype=torch.bfloat16, device=dev)
        )
        assert torch.equal(
            output[3], torch.zeros((K,), dtype=torch.bfloat16, device=dev)
        )
        # Full 8-state (has_hit, has_miss, has_vault) truth-table test (M=8):
        # Row 0: (0,0,0) padded -> 0.0
        # Row 1: (0,0,1) vault-only -> 3.0
        # Row 2: (0,1,0) miss-only -> 1.5
        # Row 3: (0,1,1) miss+vault -> 4.5
        # Row 4: (1,0,0) hit-only -> 2.0 (preserved!)
        # Row 5: (1,0,1) hit+vault -> 5.0
        # Row 6: (1,1,0) hit+miss -> 3.5
        # Row 7: (1,1,1) hit+miss+vault -> 6.5
        M8 = 8
        for i in range(M8 * K):
            mb.y_f32[i] = 9999.0
            vmb.y_bf16[i] = 0x459F  # garbage bf16
        miss_mask8 = (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7)
        vault_mask8 = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7)
        for r in (2, 3, 6, 7):
            for c in range(K):
                mb.y_f32[r * K + c] = 1.5
        v3_u16 = torch.tensor([3.0], dtype=torch.bfloat16).view(torch.uint16).item()
        for r in (1, 3, 5, 7):
            for c in range(K):
                vmb.y_bf16[r * K + c] = v3_u16
        mb.miss_row_mask = miss_mask8
        vmb.vault_row_mask = vault_mask8
        mb.done = 2
        vmb.done = 2
        out8 = torch.full((M8, K), 8888.0, dtype=torch.bfloat16, device=dev)
        for r in (4, 5, 6, 7):
            out8[r].fill_(2.0)
        thc8 = torch.tensor([0, 0, 0, 0, 2, 2, 2, 2], dtype=torch.int32, device=dev)
        dseq8 = torch.tensor([2, 2], dtype=torch.int32, device=dev)
        vseq8 = torch.tensor([2, 2], dtype=torch.int32, device=dev)
        lib.cuda_moe_launch_join(
            out8.data_ptr(),
            thc8.data_ptr(),
            dseq8.data_ptr(),
            mb_dev.value,
            M8,
            K,
            vseq8.data_ptr(),
            vmb_dev0.value,
            st,
        )
        torch.accelerator.synchronize()
        expected_vals = [0.0, 3.0, 1.5, 4.5, 2.0, 5.0, 3.5, 6.5]
        for r, val in enumerate(expected_vals):
            assert torch.equal(
                out8[r], torch.full((K,), val, dtype=torch.bfloat16, device=dev)
            )
    finally:
        lib.cuda_vault_free_mailbox(vmb_host)
        lib.cuda_moe_free_mailbox(mb_host)


def test_vault_unpack_skips_inactive_rows_and_legacy_zero_mask_fallback():
    _need_cuda0()
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    _bind_vault_fns(lib)

    mb_dev = ctypes.c_void_p()
    mb_host = lib.cuda_moe_alloc_mailbox(ctypes.byref(mb_dev))
    assert mb_host
    vmb_dev0 = ctypes.c_void_p()
    vmb_dev1 = ctypes.c_void_p()
    vmb_host = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(vmb_dev0), 0, ctypes.byref(vmb_dev1)
    )
    assert vmb_host

    try:
        M, topk, K = 4, 4, MAX_K
        mb = _CpuMoeMailboxPrefix.from_address(mb_host)
        vmb = _RemoteVaultMailboxHead.from_address(vmb_host)

        # Put sentinel garbage in inactive rows (0, 2, 3) and known data in row 1.
        sentinel_u16 = 0xBEEF
        row1_u16 = 0x3F80  # bf16 1.0
        for r in range(M):
            val = row1_u16 if r == 1 else sentinel_u16
            for c in range(K):
                vmb.x_bf16[r * K + c] = val
        vmb.layer_idx = 0
        for i in range(M * topk):
            vmb.vault_topk_ids[i] = -1
            vmb.vault_weights[i] = 0.0
        vmb.vault_topk_ids[1 * topk + 0] = 5
        vmb.vault_weights[1 * topk + 0] = 0.5

        dst_x = torch.full((M, K), 7.0, dtype=torch.bfloat16, device=dev)
        dst_topk = torch.zeros((M, topk), dtype=torch.int32, device=dev)
        dst_weights = torch.zeros((M, topk), dtype=torch.float32, device=dev)
        dst_layer = torch.zeros((1,), dtype=torch.int32, device=dev)
        dst_tc = torch.zeros((M,), dtype=torch.int32, device=dev)
        st = int(torch.cuda.current_stream(dev).cuda_stream)

        # Both unpack and unpack_and_align must copy row 1 and zero inactive rows.
        lib.cuda_vault_launch_unpack(
            vmb_dev1.value,
            dst_x.data_ptr(),
            dst_topk.data_ptr(),
            dst_weights.data_ptr(),
            dst_layer.data_ptr(),
            dst_tc.data_ptr(),
            M,
            topk,
            K,
            st,
        )
        torch.accelerator.synchronize()
        assert dst_tc.tolist() == [0, 1, 0, 0]
        assert torch.equal(
            dst_x[1].view(torch.uint16),
            torch.full((K,), row1_u16, dtype=torch.uint16, device=dev),
        )
        for inactive in (0, 2, 3):
            assert torch.equal(
                dst_x[inactive], torch.zeros((K,), dtype=torch.bfloat16, device=dev)
            )

        dst_x.fill_(9.0)
        v_slot_of = torch.arange(64, dtype=torch.int32, device=dev)
        sorted_ids = torch.empty((M * topk * 16,), dtype=torch.int32, device=dev)
        expert_ids = torch.empty((M * topk,), dtype=torch.int32, device=dev)
        ntp = torch.zeros((1,), dtype=torch.int32, device=dev)
        lib.cuda_vault_launch_unpack_aligned(
            vmb_dev1.value,
            dst_x.data_ptr(),
            dst_topk.data_ptr(),
            dst_weights.data_ptr(),
            dst_layer.data_ptr(),
            dst_tc.data_ptr(),
            v_slot_of.data_ptr(),
            sorted_ids.data_ptr(),
            expert_ids.data_ptr(),
            ntp.data_ptr(),
            M,
            topk,
            K,
            64,
            16,
            M * topk * 16,
            st,
        )
        torch.accelerator.synchronize()
        assert torch.equal(
            dst_x[1].view(torch.uint16),
            torch.full((K,), row1_u16, dtype=torch.uint16, device=dev),
        )
        for inactive in (0, 2, 3):
            assert torch.equal(
                dst_x[inactive], torch.zeros((K,), dtype=torch.bfloat16, device=dev)
            )

        # Legacy caller compatibility: mask==0 falls back to all rows (0xFFFFFFFFu).
        for i in range(M * K):
            mb.y_f32[i] = 0.5
            vmb.y_bf16[i] = 0x3E80  # bf16 0.25
        mb.miss_row_mask = 0
        vmb.vault_row_mask = 0
        mb.done = 1
        vmb.done = 1
        output = torch.full((M, K), 1.0, dtype=torch.bfloat16, device=dev)
        thc = torch.full((M,), 2, dtype=torch.int32, device=dev)
        dev_seq = torch.tensor([1, 1], dtype=torch.int32, device=dev)
        vault_dev_seq = torch.tensor([1, 1], dtype=torch.int32, device=dev)
        lib.cuda_moe_launch_join(
            output.data_ptr(),
            thc.data_ptr(),
            dev_seq.data_ptr(),
            mb_dev.value,
            M,
            K,
            vault_dev_seq.data_ptr(),
            vmb_dev0.value,
            st,
        )
        torch.accelerator.synchronize()
        assert torch.equal(
            output, torch.full((M, K), 1.75, dtype=torch.bfloat16, device=dev)
        )
    finally:
        lib.cuda_vault_free_mailbox(vmb_host)
        lib.cuda_moe_free_mailbox(mb_host)
