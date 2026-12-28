# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact tests & CUDA-graph tests for W7-2B vault fused unpack+align+remap."""

from __future__ import annotations

import ctypes

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia.humming_cpu_moe import (
    _load_or_build_lib,
)
from vllm.models.mistral.mistral_large5.nvidia.humming_remote_vault import (
    _bind_vault_lib,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


class _RemoteVaultMailboxHead(ctypes.Structure):
    """Mirror of RemoteVaultMailbox prefix from humming_cpu_moe_shared.h."""

    _fields_ = [
        ("doorbell", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32 * 15),
        ("done", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32 * 15),
        ("layer_idx", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("topk", ctypes.c_int32),
        ("n_vault_routes", ctypes.c_int32),
        ("vault_topk_ids", ctypes.c_int32 * 128),
        ("vault_weights", ctypes.c_float * 128),
        ("_align_x", ctypes.c_uint32 * 12),  # 1168 -> 1216 (alignas(64))
        ("x_bf16", ctypes.c_uint16 * (8 * 768)),
    ]


@pytest.mark.parametrize("M", [1, 2, 4, 8])
@pytest.mark.parametrize("block_size", [8, 16, 32])
@pytest.mark.parametrize(
    "pattern", ["mixed", "all_empty", "all_same", "all_unique", "unmapped"]
)
def test_vault_unpack_aligned_bit_exact(
    M: int, block_size: int, pattern: str
) -> None:
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    _bind_vault_lib(lib)

    dev0_ptr = ctypes.c_void_p()
    dev1_ptr = ctypes.c_void_p()
    host_ptr = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(dev0_ptr), 0, ctypes.byref(dev1_ptr)
    )
    assert host_ptr
    try:
        topk = 8
        K = 768
        num_layers = 4
        num_experts = 512
        valid_m = M * topk
        layer_idx = 2

        torch.manual_seed(1000 + M * 100 + block_size)
        x_cpu = torch.randn(M, K, dtype=torch.bfloat16)
        w_cpu = torch.rand(M, topk, dtype=torch.float32)
        if pattern == "all_empty":
            topk_cpu = torch.full((M, topk), -1, dtype=torch.int32)
        elif pattern == "all_same":
            topk_cpu = torch.full((M, topk), 137, dtype=torch.int32)
        elif pattern == "all_unique":
            topk_cpu = (
                torch.arange(valid_m, dtype=torch.int32).view(M, topk) * 7
                % num_experts
            )
        elif pattern == "unmapped":
            topk_cpu = torch.randint(0, num_experts, (M, topk), dtype=torch.int32)
        else:
            topk_cpu = torch.randint(-200, num_experts, (M, topk), dtype=torch.int32)
            topk_cpu = torch.where(
                topk_cpu < 0, torch.full_like(topk_cpu, -1), topk_cpu
            )

        vault_slot_of = torch.full(
            (num_layers * num_experts,), -1, dtype=torch.int32, device=dev
        )
        if pattern != "unmapped":
            vault_slot_of[:] = torch.arange(
                num_layers * num_experts, dtype=torch.int32, device=dev
            ) % 7000
            # Sprinkle a few unmapped (-1) slots in mixed mode.
            vault_slot_of[::13] = -1

        mb = _RemoteVaultMailboxHead.from_address(host_ptr)
        mb.layer_idx = layer_idx
        mb.M = M
        mb.topk = topk
        for i, v in enumerate(topk_cpu.reshape(-1).tolist()):
            mb.vault_topk_ids[i] = v
        for i, v in enumerate(w_cpu.reshape(-1).tolist()):
            mb.vault_weights[i] = v
        x_u16 = x_cpu.view(torch.uint16).reshape(-1).tolist()
        for i, v in enumerate(x_u16):
            mb.x_bf16[i] = v

        stream = int(torch.cuda.current_stream(dev).cuda_stream)

        # Reference path: legacy unpack + moe_align_block_size + remap_eids
        ref_x = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
        ref_topk = torch.empty((M, topk), dtype=torch.int32, device=dev)
        ref_w = torch.empty((M, topk), dtype=torch.float32, device=dev)
        ref_lidx = torch.empty((1,), dtype=torch.int32, device=dev)
        ref_cnt = torch.empty((M,), dtype=torch.int32, device=dev)
        lib.cuda_vault_launch_unpack(
            dev1_ptr.value, ref_x.data_ptr(), ref_topk.data_ptr(),
            ref_w.data_ptr(), ref_lidx.data_ptr(), ref_cnt.data_ptr(),
            M, topk, K, stream,
        )
        ref_sorted, ref_eids, ref_num_pad = moe_align_block_size(
            topk_ids=ref_topk,
            block_size=block_size,
            num_experts=num_experts,
            ignore_invalid_experts=True,
        )[:3]
        lib.cuda_vault_launch_remap_eids(
            ref_eids.data_ptr(), vault_slot_of.data_ptr(),
            ref_lidx.data_ptr(), ref_eids.numel(), num_experts, stream,
        )

        # Fused path
        max_pad = valid_m * block_size
        got_x = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
        got_topk = torch.empty((M, topk), dtype=torch.int32, device=dev)
        got_w = torch.empty((M, topk), dtype=torch.float32, device=dev)
        got_lidx = torch.empty((1,), dtype=torch.int32, device=dev)
        got_cnt = torch.empty((M,), dtype=torch.int32, device=dev)
        got_sorted = torch.empty((max_pad,), dtype=torch.int32, device=dev)
        got_eids = torch.empty((valid_m,), dtype=torch.int32, device=dev)
        got_num_pad = torch.empty((1,), dtype=torch.int32, device=dev)
        lib.cuda_vault_launch_unpack_aligned(
            dev1_ptr.value, got_x.data_ptr(), got_topk.data_ptr(),
            got_w.data_ptr(), got_lidx.data_ptr(), got_cnt.data_ptr(),
            vault_slot_of.data_ptr(), got_sorted.data_ptr(),
            got_eids.data_ptr(), got_num_pad.data_ptr(),
            M, topk, K, num_experts, block_size, max_pad, stream,
        )
        torch.accelerator.synchronize()

        assert torch.equal(got_x, ref_x)
        assert torch.equal(got_topk, ref_topk)
        assert torch.equal(got_w, ref_w)
        assert torch.equal(got_lidx, ref_lidx)
        assert torch.equal(got_cnt, ref_cnt)
        assert torch.equal(got_num_pad, ref_num_pad)
        n_pad = int(ref_num_pad.item())
        assert n_pad <= max_pad
        assert torch.equal(got_sorted[:n_pad], ref_sorted[:n_pad])
        n_blk = n_pad // block_size
        assert torch.equal(got_eids[:n_blk], ref_eids[:n_blk])
        assert (got_eids[n_blk:] == -1).all()
        assert (got_sorted[n_pad:] == valid_m).all()
    finally:
        lib.cuda_vault_free_mailbox(host_ptr)


def test_vault_unpack_aligned_cudagraph_shared_pool() -> None:
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    _bind_vault_lib(lib)

    dev0_ptr = ctypes.c_void_p()
    dev1_ptr = ctypes.c_void_p()
    host_ptr = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(dev0_ptr), 0, ctypes.byref(dev1_ptr)
    )
    assert host_ptr
    try:
        topk, K, num_experts, bs = 8, 768, 512, 8
        max_m = 8
        max_valid = max_m * topk
        vault_slot_of = torch.arange(
            4 * num_experts, dtype=torch.int32, device=dev
        )
        x_max = torch.zeros((max_m, K), dtype=torch.bfloat16, device=dev)
        topk_max = torch.full((max_m, topk), -1, dtype=torch.int32, device=dev)
        w_max = torch.zeros((max_m, topk), dtype=torch.float32, device=dev)
        lidx = torch.zeros((1,), dtype=torch.int32, device=dev)
        cnt_max = torch.zeros((max_m,), dtype=torch.int32, device=dev)
        sorted_max = torch.empty((max_valid * bs,), dtype=torch.int32, device=dev)
        eids_max = torch.empty((max_valid,), dtype=torch.int32, device=dev)
        num_pad = torch.zeros((1,), dtype=torch.int32, device=dev)

        graphs = {}
        for M in (4, 8):
            vm = M * topk
            mp = vm * bs
            g = torch.cuda.CUDAGraph()

            def _run(m=M, valid_m=vm, max_pad=mp):
                st = int(torch.cuda.current_stream(dev).cuda_stream)
                lib.cuda_vault_launch_unpack_aligned(
                    dev1_ptr.value, x_max[:m].data_ptr(),
                    topk_max[:m].data_ptr(), w_max[:m].data_ptr(),
                    lidx.data_ptr(), cnt_max[:m].data_ptr(),
                    vault_slot_of.data_ptr(), sorted_max[:max_pad].data_ptr(),
                    eids_max[:valid_m].data_ptr(), num_pad.data_ptr(),
                    m, topk, K, num_experts, bs, max_pad, st,
                )

            _run()
            torch.accelerator.synchronize()
            with torch.cuda.graph(g):
                _run()
            graphs[M] = g

        mb = _RemoteVaultMailboxHead.from_address(host_ptr)
        for M, layer_idx in [(4, 1), (8, 3), (4, 0)]:
            mb.layer_idx = layer_idx
            mb.M = M
            mb.topk = topk
            for i in range(M * topk):
                mb.vault_topk_ids[i] = (i * 19) % num_experts if i % 3 == 0 else -1
            graphs[M].replay()
            torch.accelerator.synchronize()
            assert int(lidx.item()) == layer_idx
            active = sorted(
                {(i * 19) % num_experts for i in range(M * topk) if i % 3 == 0}
            )
            assert int(num_pad.item()) == len(active) * bs
            expected_slots = [layer_idx * num_experts + e for e in active]
            assert eids_max[: len(active)].cpu().tolist() == expected_slots
    finally:
        lib.cuda_vault_free_mailbox(host_ptr)
