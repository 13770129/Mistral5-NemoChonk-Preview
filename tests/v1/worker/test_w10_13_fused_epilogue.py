# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 bit-exactness & CUDA-graph tests for W10-13 fused MoE epilogues:
1. GPU1 vault_mul_sum_pack_signal_kernel vs moe_fused_mul_sum + vault_pack_and_signal
2. GPU0 hybrid_mul_sum_join_kernel vs moe_fused_mul_sum + hybrid_join (all 8 states +
   hit-only early return + legacy mask fallback + CUDA-graph capture/replay)."""

from __future__ import annotations

import ctypes

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import _load_or_build_lib
from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import _bind_vault_lib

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


@pytest.mark.parametrize("M", [1, 4, 8])
def test_vault_mul_sum_pack_signal_bit_exact_and_cudagraph(M: int):
    _need_cuda0()
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    _bind_vault_lib(lib)

    vmb_dev0_a = ctypes.c_void_p()
    vmb_dev1_a = ctypes.c_void_p()
    vmb_host_a = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(vmb_dev0_a), 0, ctypes.byref(vmb_dev1_a)
    )
    vmb_dev0_b = ctypes.c_void_p()
    vmb_dev1_b = ctypes.c_void_p()
    vmb_host_b = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(vmb_dev0_b), 0, ctypes.byref(vmb_dev1_b)
    )
    assert vmb_host_a and vmb_host_b

    try:
        topk, K = 10, MAX_K
        torch.manual_seed(100 + M)
        vmb_a = _RemoteVaultMailboxHead.from_address(vmb_host_a)
        vmb_b = _RemoteVaultMailboxHead.from_address(vmb_host_b)

        poison = 0xBEEF
        for i in range(M * K):
            vmb_a.y_bf16[i] = poison
            vmb_b.y_bf16[i] = poison

        down_out = torch.randn((M, topk, K), dtype=torch.bfloat16, device=dev)
        weights = torch.rand((M, topk), dtype=torch.float32, device=dev) * 0.2
        topk_ids = torch.full((M, topk), -1, dtype=torch.int32, device=dev)
        # Leave even rows inactive when M > 1 to test inactive-row skipping.
        for r in range(M):
            if M == 1 or (r % 2 == 1):
                topk_ids[r, 0] = 3
                topk_ids[r, 4] = 17
                topk_ids[r, 9] = 42
        tok_counts = (topk_ids >= 0).sum(dim=1).to(torch.int32).contiguous()

        vmb_a.doorbell = 7
        vmb_b.doorbell = 7

        # Reference: separate Triton moe_fused_mul_sum + vault_pack_and_signal
        ref_out = torch.full((M, K), 999.0, dtype=torch.bfloat16, device=dev)
        moe_fused_mul_sum(
            inputs=down_out,
            topk_weights=weights,
            topk_ids=topk_ids,
            expert_map=None,
            outputs=ref_out,
        )
        st = int(torch.cuda.current_stream(dev).cuda_stream)
        lib.cuda_vault_launch_pack_and_signal(
            ref_out.data_ptr(), tok_counts.data_ptr(), vmb_dev1_a.value, M, K, st
        )

        # Fused W10-13 kernel
        lib.cuda_vault_launch_mul_sum_pack_and_signal(
            down_out.data_ptr(),
            weights.data_ptr(),
            topk_ids.data_ptr(),
            vmb_dev1_b.value,
            M,
            topk,
            K,
            st,
        )
        torch.accelerator.synchronize()

        assert vmb_b.done == vmb_a.done == 7
        assert vmb_b.vault_row_mask == vmb_a.vault_row_mask
        assert list(vmb_b.y_bf16[: M * K]) == list(vmb_a.y_bf16[: M * K])

        # Verify CUDA-graph capture & replay reproduces bit-exact output.
        for i in range(M * K):
            vmb_b.y_bf16[i] = poison
        vmb_b.doorbell = 8
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cur_st = int(torch.cuda.current_stream(dev).cuda_stream)
            lib.cuda_vault_launch_mul_sum_pack_and_signal(
                down_out.data_ptr(),
                weights.data_ptr(),
                topk_ids.data_ptr(),
                vmb_dev1_b.value,
                M,
                topk,
                K,
                cur_st,
            )
        for i in range(M * K):
            vmb_b.y_bf16[i] = poison
        vmb_b.doorbell = 9
        g.replay()
        torch.accelerator.synchronize()
        assert vmb_b.done == 9
        assert vmb_b.vault_row_mask == vmb_a.vault_row_mask
        assert list(vmb_b.y_bf16[: M * K]) == list(vmb_a.y_bf16[: M * K])
    finally:
        lib.cuda_vault_free_mailbox(vmb_host_a)
        lib.cuda_vault_free_mailbox(vmb_host_b)


def test_hybrid_mul_sum_join_bit_exact_all_8_states_and_cudagraph():
    _need_cuda0()
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    _bind_vault_lib(lib)

    mb_dev = ctypes.c_void_p()
    mb_host = lib.cuda_moe_alloc_mailbox(ctypes.byref(mb_dev))
    vmb_dev0 = ctypes.c_void_p()
    vmb_dev1 = ctypes.c_void_p()
    vmb_host = lib.cuda_vault_alloc_mailbox(
        ctypes.byref(vmb_dev0), 0, ctypes.byref(vmb_dev1)
    )
    assert mb_host and vmb_host

    try:
        M, topk, K = 8, 10, MAX_K
        torch.manual_seed(2026)
        mb = _CpuMoeMailboxPrefix.from_address(mb_host)
        vmb = _RemoteVaultMailboxHead.from_address(vmb_host)

        down_out = torch.randn((M, topk, K), dtype=torch.bfloat16, device=dev)
        weights = torch.rand((M, topk), dtype=torch.float32, device=dev) * 0.2
        hit_ids = torch.full((M, topk), -1, dtype=torch.int32, device=dev)
        # Rows 0..3: no hits; Rows 4..7: 3..6 hit experts each (covers all 8 states).
        for r in range(4, 8):
            for k in range(r - 1):
                hit_ids[r, k] = k + 1
        thc = (hit_ids >= 0).sum(dim=1).to(torch.int32).contiguous()

        # Populate CPU miss & Vault partials + masks covering all 8 states:
        # 0:(0,0,0) 1:(0,0,1) 2:(0,1,0) 3:(0,1,1)
        # 4:(1,0,0) 5:(1,0,1) 6:(1,1,0) 7:(1,1,1)
        miss_mask = (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7)
        vault_mask = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7)
        cpu_vals = torch.randn((M, K), dtype=torch.float32) * 0.5
        vault_vals = (torch.randn((M, K), dtype=torch.bfloat16) * 0.5).view(
            torch.uint16
        )
        for r in range(M):
            for c in range(K):
                mb.y_f32[r * K + c] = (
                    float(cpu_vals[r, c].item()) if (miss_mask & (1 << r)) else 9999.0
                )
                vmb.y_bf16[r * K + c] = (
                    int(vault_vals[r, c].item()) if (vault_mask & (1 << r)) else 0x459F
                )
        mb.miss_row_mask = miss_mask
        vmb.vault_row_mask = vault_mask
        mb.done = 3
        vmb.done = 5
        dev_seq = torch.tensor([3, 3], dtype=torch.int32, device=dev)
        vdev_seq = torch.tensor([5, 5], dtype=torch.int32, device=dev)

        # Reference: separate Triton moe_fused_mul_sum + hybrid_join_kernel
        out_ref = torch.full((M, K), 777.0, dtype=torch.bfloat16, device=dev)
        moe_fused_mul_sum(
            inputs=down_out,
            topk_weights=weights,
            topk_ids=hit_ids,
            expert_map=None,
            outputs=out_ref,
        )
        st = int(torch.cuda.current_stream(dev).cuda_stream)
        lib.cuda_moe_launch_join(
            out_ref.data_ptr(),
            thc.data_ptr(),
            dev_seq.data_ptr(),
            mb_dev.value,
            M,
            K,
            vdev_seq.data_ptr(),
            vmb_dev0.value,
            st,
        )

        # Fused W10-13 kernel
        out_fused = torch.full((M, K), 777.0, dtype=torch.bfloat16, device=dev)
        lib.cuda_moe_launch_mul_sum_join(
            down_out.data_ptr(),
            weights.data_ptr(),
            hit_ids.data_ptr(),
            out_fused.data_ptr(),
            dev_seq.data_ptr(),
            mb_dev.value,
            M,
            topk,
            K,
            vdev_seq.data_ptr(),
            vmb_dev0.value,
            st,
        )
        torch.accelerator.synchronize()
        assert torch.equal(out_fused, out_ref)

        # Verify hit-only early return (expected == 0 && vault_expected == 0).
        zero_seq = torch.tensor([3, 0], dtype=torch.int32, device=dev)
        out_ref_hit = torch.full((M, K), 123.0, dtype=torch.bfloat16, device=dev)
        out_fused_hit = torch.full((M, K), 123.0, dtype=torch.bfloat16, device=dev)
        moe_fused_mul_sum(
            inputs=down_out,
            topk_weights=weights,
            topk_ids=hit_ids,
            expert_map=None,
            outputs=out_ref_hit,
        )
        lib.cuda_moe_launch_mul_sum_join(
            down_out.data_ptr(),
            weights.data_ptr(),
            hit_ids.data_ptr(),
            out_fused_hit.data_ptr(),
            zero_seq.data_ptr(),
            mb_dev.value,
            M,
            topk,
            K,
            zero_seq.data_ptr(),
            vmb_dev0.value,
            st,
        )
        torch.accelerator.synchronize()
        assert torch.equal(out_fused_hit, out_ref_hit)

        # Verify CUDA-graph capture & replay matches reference bit-for-bit.
        out_graph = torch.full((M, K), 777.0, dtype=torch.bfloat16, device=dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cur_st = int(torch.cuda.current_stream(dev).cuda_stream)
            lib.cuda_moe_launch_mul_sum_join(
                down_out.data_ptr(),
                weights.data_ptr(),
                hit_ids.data_ptr(),
                out_graph.data_ptr(),
                dev_seq.data_ptr(),
                mb_dev.value,
                M,
                topk,
                K,
                vdev_seq.data_ptr(),
                vmb_dev0.value,
                cur_st,
            )
        out_graph.fill_(777.0)
        g.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out_graph, out_ref)
    finally:
        lib.cuda_vault_free_mailbox(vmb_host)
        lib.cuda_moe_free_mailbox(mb_host)
