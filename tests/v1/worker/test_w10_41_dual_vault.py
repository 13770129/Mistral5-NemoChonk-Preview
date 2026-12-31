"""Unit tests for W10-41 Dual Remote Vault (3x RTX 3090, GUI GPU remnants)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

# Offsets in CpuMoeMailbox (humming_cpu_moe_shared.h)
_CPU_OFF_DOORBELL = 0
_CPU_OFF_DONE = 64
_CPU_OFF_LAYER_IDX = 128
_CPU_OFF_M = 132
_CPU_OFF_N_MISS = 136
_CPU_OFF_MISS_MASK = 140
_CPU_MOE_MAX_M = 8
_CPU_MOE_MAX_K = 768
_CPU_MOE_MAX_MISS = 80
_CPU_OFF_MISS_EIDS = 144
_CPU_OFF_MISS_NTOKS = _CPU_OFF_MISS_EIDS + _CPU_MOE_MAX_MISS * 4
_CPU_OFF_MISS_TOKS = _CPU_OFF_MISS_NTOKS + _CPU_MOE_MAX_MISS * 4
_CPU_OFF_MISS_WEIGHTS = (
    _CPU_OFF_MISS_TOKS + _CPU_MOE_MAX_MISS * _CPU_MOE_MAX_M * 4
)
_CPU_OFF_X_BF16 = (
    (_CPU_OFF_MISS_WEIGHTS + _CPU_MOE_MAX_MISS * _CPU_MOE_MAX_M * 4) + 63
) & ~63
_CPU_OFF_Y_F32 = _CPU_OFF_X_BF16 + _CPU_MOE_MAX_M * _CPU_MOE_MAX_K * 2


def _run_dual_vault_subprocess(scenario: str) -> str:
    code = f"""
import ctypes, os, threading, time, torch
from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import (
    _load_or_build_lib,
)
from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import (
    _VAULT_PEER_SLOT_FLAG,
    _bind_vault_lib,
)

scenario = {scenario!r}
if scenario == "multi_cta_join":
    os.environ["VLLM_HUMMING_SINGLE_POLLER_JOIN"] = "0"
else:
    os.environ["VLLM_HUMMING_SINGLE_POLLER_JOIN"] = "1"
os.environ["VLLM_HUMMING_VAULT_PREQUEUE"] = "1"
os.environ["VLLM_HUMMING_VAULT2_PREQUEUE"] = "0"
os.environ["VLLM_HUMMING_VAULT_PREQUEUE_ABORT_US"] = "50000"
os.environ["VLLM_HUMMING_NUM_LAYERS"] = "28"

lib = _load_or_build_lib()
_bind_vault_lib(lib)

dev = torch.device("cuda:0")
K = 768
topk = 4
num_experts = 32
bs = 8

# Allocate CPU mailbox + two Vault mailboxes on cuda:0
mb_dev = ctypes.c_void_p()
mb_host = lib.cuda_moe_alloc_mailbox(ctypes.byref(mb_dev))
assert mb_host

v0_dev0 = ctypes.c_void_p()
v0_dev1 = ctypes.c_void_p()
v0_host = lib.cuda_vault_alloc_mailbox(
    ctypes.byref(v0_dev0), 0, ctypes.byref(v0_dev1)
)
assert v0_host

v1_dev0 = ctypes.c_void_p()
v1_dev1 = ctypes.c_void_p()
v1_host = lib.cuda_vault_alloc_mailbox(
    ctypes.byref(v1_dev0), 0, ctypes.byref(v1_dev1)
)
assert v1_host

s0_ptr = lib.cuda_vault_create_stream(0)
s1_ptr = lib.cuda_vault_create_stream(0)
assert s0_ptr and s1_ptr
ext_s0 = torch.cuda.ExternalStream(int(s0_ptr), device=dev)
ext_s1 = torch.cuda.ExternalStream(int(s1_ptr), device=dev)

# Tier split:
#   0..7   -> GPU0 (slot_of = eid)
#   8..15  -> Vault0 (vault_slot_of = eid - 8)
#   16..23 -> Vault1 (vault_slot_of = _VAULT_PEER_SLOT_FLAG | (eid - 16))
#   24..31 -> CPU miss (slot_of = -1, vault_slot_of = -1)
slot_of = torch.full((28 * num_experts,), -1, dtype=torch.int32, device=dev)
vault_slot_of = torch.full((28 * num_experts,), -1, dtype=torch.int32, device=dev)
v0_slot_of_dev1 = torch.full((28 * num_experts,), -1, dtype=torch.int32, device=dev)
v1_slot_of_dev1 = torch.full((28 * num_experts,), -1, dtype=torch.int32, device=dev)
for l in range(28):
    base = l * num_experts
    for e in range(8):
        slot_of[base + e] = e
    for e in range(8, 16):
        vault_slot_of[base + e] = e - 8
        v0_slot_of_dev1[base + e] = e - 8
    for e in range(16, 24):
        vault_slot_of[base + e] = _VAULT_PEER_SLOT_FLAG | (e - 16)
        v1_slot_of_dev1[base + e] = e - 16

def build_vault_graphs(vault_id, vmb_dev, slot_tbl_dev1, ext_stream, const_val):
    v_x = torch.zeros((8, K), dtype=torch.bfloat16, device=dev)
    v_topk = torch.full((8, topk), -1, dtype=torch.int32, device=dev)
    v_w = torch.zeros((8, topk), dtype=torch.float32, device=dev)
    v_lidx = torch.zeros((1,), dtype=torch.int32, device=dev)
    v_tc = torch.zeros((8,), dtype=torch.int32, device=dev)
    v_sids = torch.empty((8 * topk * bs,), dtype=torch.int32, device=dev)
    v_eids = torch.empty((8 * topk,), dtype=torch.int32, device=dev)
    v_npad = torch.zeros((1,), dtype=torch.int32, device=dev)
    v_skip = torch.zeros((1,), dtype=torch.int32, device=dev)
    v_down = torch.full((8, topk, K), const_val, dtype=torch.bfloat16, device=dev)
    graphs = {{}}
    for M in (1, 4, 8):
        valid_m = M * topk
        max_pad = valid_m * bs
        def _step(M=M, valid_m=valid_m, max_pad=max_pad):
            st = int(torch.cuda.current_stream(dev).cuda_stream)
            lib.cuda_vault_launch_unpack_aligned_v2(
                vmb_dev, v_x[:M].data_ptr(), v_topk[:M].data_ptr(),
                v_w[:M].data_ptr(), v_lidx.data_ptr(),
                v_tc[:M].data_ptr(), slot_tbl_dev1.data_ptr(),
                v_sids[:max_pad].data_ptr(), v_eids[:valid_m].data_ptr(),
                v_npad.data_ptr(), v_skip.data_ptr(),
                M, topk, K, num_experts, bs, max_pad, st,
            )
            lib.cuda_vault_launch_mul_sum_pack_and_signal_v2(
                v_down[:M].data_ptr(), v_w[:M].data_ptr(),
                v_topk[:M].data_ptr(), vmb_dev, v_lidx.data_ptr(),
                v_skip.data_ptr(), M, topk, K, st,
            )
        with torch.cuda.stream(ext_stream):
            _step()
            _step()
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=ext_stream):
            _step()
        graphs[M] = g
        lib.cuda_vault_register_exec_id(vault_id, M, int(g.raw_cuda_graph_exec()))
        lib.cuda_vault_register_prequeue_capable_id(vault_id, M, 1)
    keepalive = (
        v_x, v_topk, v_w, v_lidx, v_tc, v_sids, v_eids,
        v_npad, v_skip, v_down, graphs,
    )
    return keepalive

# Vault 0 outputs 2.0 * sum(weights_v0), Vault 1 outputs 5.0 * sum(weights_v1),
# GPU 0 outputs 1.0 * sum(weights_gpu0), CPU outputs 7.0 * sum(weights_cpu).
ka0 = build_vault_graphs(0, v0_dev1.value, v0_slot_of_dev1, ext_s0, 2.0)
ka1 = build_vault_graphs(1, v1_dev1.value, v1_slot_of_dev1, ext_s1, 5.0)

# Minimal CPU watcher thread echoing 7.0 * sum(weights_cpu) per active token.
cpu_stop = threading.Event()
def _cpu_worker():
    last = 0
    while not cpu_stop.is_set():
        db = ctypes.c_uint32.from_address(mb_host + {_CPU_OFF_DOORBELL}).value
        if db != last:
            last = db
            M_cur = ctypes.c_int32.from_address(mb_host + {_CPU_OFF_M}).value
            n_miss = ctypes.c_int32.from_address(mb_host + {_CPU_OFF_N_MISS}).value
            row_sum = [0.0] * M_cur
            for j in range(n_miss):
                nt = ctypes.c_int32.from_address(
                    mb_host + {_CPU_OFF_MISS_NTOKS} + j * 4
                ).value
                for k_i in range(nt):
                    tok = ctypes.c_int32.from_address(
                        mb_host + {_CPU_OFF_MISS_TOKS} + (j * 8 + k_i) * 4
                    ).value
                    wt = ctypes.c_float.from_address(
                        mb_host + {_CPU_OFF_MISS_WEIGHTS} + (j * 8 + k_i) * 4
                    ).value
                    if 0 <= tok < M_cur:
                        row_sum[tok] += 7.0 * wt
            for m in range(M_cur):
                val = row_sum[m]
                row_ptr = mb_host + {_CPU_OFF_Y_F32} + m * K * 4
                arr = (ctypes.c_float * K).from_address(row_ptr)
                for c in range(K):
                    arr[c] = val
            ctypes.c_uint32.from_address(mb_host + {_CPU_OFF_DONE}).value = db
        else:
            time.sleep(0.00005)

cpu_thread = threading.Thread(target=_cpu_worker, daemon=True)
cpu_thread.start()

lib.cuda_vault_watcher_start_id(0, v0_host, 0, s0_ptr)
lib.cuda_vault_watcher_start_id(1, v1_host, 0, s1_ptr)

v0_dev_seq = torch.zeros((2,), dtype=torch.int32, device=dev)
v1_dev_seq = torch.zeros((2,), dtype=torch.int32, device=dev)
dev_seq = torch.zeros((2,), dtype=torch.int32, device=dev)

if scenario != "unlinked_single_vault":
    lib.cuda_vault_link_peer(v0_dev0.value, v1_dev0.value, v1_dev_seq.data_ptr())

usage = torch.zeros((64,), dtype=torch.int64, device=dev)
last_step = torch.zeros((64,), dtype=torch.int64, device=dev)
step = torch.zeros((1,), dtype=torch.int64, device=dev)
stats = torch.zeros((3,), dtype=torch.int64, device=dev)
owner = torch.full((64,), -1, dtype=torch.int32, device=dev)
miss_count = torch.zeros((28 * num_experts,), dtype=torch.int32, device=dev)
fetch_slots = torch.zeros((64,), dtype=torch.int32, device=dev)
fetch_experts = torch.zeros((64,), dtype=torch.int32, device=dev)
fetch_count = torch.zeros((1,), dtype=torch.int32, device=dev)
active_n_slots = torch.tensor([64], dtype=torch.int32, device=dev)
tok_hit_counts = torch.zeros((8,), dtype=torch.int32, device=dev)

def run_case(layer_idx, tids_list, w_list, use_join_kernel=False, capture_graph=False):
    M = len(tids_list)
    x = torch.ones((M, K), dtype=torch.bfloat16, device=dev)
    tids = torch.tensor(tids_list, dtype=torch.int32, device=dev)
    tw = torch.tensor(w_list, dtype=torch.float32, device=dev)
    hit_ids = torch.empty((M, topk), dtype=torch.int32, device=dev)
    down_out = torch.ones((M, topk, K), dtype=torch.bfloat16, device=dev)
    output = torch.full((M, K), -999.0, dtype=torch.bfloat16, device=dev)

    def _op():
        st = int(torch.cuda.current_stream(dev).cuda_stream)
        lib.cuda_moe_launch_dispatch(
            x.data_ptr(), tids.data_ptr(), tw.data_ptr(),
            hit_ids.data_ptr(), tok_hit_counts.data_ptr(),
            slot_of.data_ptr(), usage.data_ptr(), last_step.data_ptr(),
            step.data_ptr(), dev_seq.data_ptr(), stats.data_ptr(),
            mb_dev.value, layer_idx, num_experts, M, topk, K,
            owner.data_ptr(), miss_count.data_ptr(),
            fetch_slots.data_ptr(), fetch_experts.data_ptr(),
            fetch_count.data_ptr(), active_n_slots.data_ptr(),
            0, 0,
            vault_slot_of.data_ptr(), v0_dev_seq.data_ptr(), v0_dev0.value,
            0, 0, 64, 448, st,
        )
        if use_join_kernel:
            # Simulate GPU0 hit output in bf16 before calling hybrid_join_kernel.
            mask = (hit_ids >= 0).to(torch.float32)
            gpu0_sum = (tw * mask).sum(dim=1, keepdim=True).to(torch.bfloat16)
            output.copy_(gpu0_sum.expand(M, K))
            lib.cuda_moe_launch_join(
                output.data_ptr(), tok_hit_counts.data_ptr(),
                dev_seq.data_ptr(), mb_dev.value, M, K,
                v0_dev_seq.data_ptr(), v0_dev0.value, st,
            )
        else:
            lib.cuda_moe_launch_mul_sum_join(
                down_out.data_ptr(), tw.data_ptr(), hit_ids.data_ptr(),
                output.data_ptr(), dev_seq.data_ptr(), mb_dev.value,
                M, topk, K, v0_dev_seq.data_ptr(), v0_dev0.value, st,
            )

    if capture_graph:
        _op()
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _op()
        for _ in range(10):
            output.fill_(-999.0)
            g.replay()
        torch.cuda.synchronize(dev)
    else:
        _op()
        torch.cuda.synchronize(dev)

    # Compute exact reference in BF16 matching kernel rounding.
    linked = (scenario != "unlinked_single_vault")
    exp_rows = []
    for m in range(M):
        gpu0_acc = 0.0
        v0_acc = 0.0
        v1_acc = 0.0
        cpu_acc = 0.0
        for k_i in range(topk):
            e = tids_list[m][k_i]
            w = w_list[m][k_i]
            if 0 <= e < 8:
                gpu0_acc += w
            elif 8 <= e < 16:
                v0_acc += 2.0 * w
            elif 16 <= e < 24:
                if linked:
                    v1_acc += 5.0 * w
                else:
                    cpu_acc += 7.0 * w
            elif 24 <= e < 32:
                cpu_acc += 7.0 * w
        has_hit = any(0 <= e < 8 for e in tids_list[m])
        tot = (
            float(torch.tensor(gpu0_acc, dtype=torch.bfloat16).float())
            if has_hit
            else 0.0
        )
        if cpu_acc != 0.0:
            tot += cpu_acc
        if v0_acc != 0.0:
            tot += float(torch.tensor(v0_acc, dtype=torch.bfloat16).float())
        if v1_acc != 0.0:
            tot += float(torch.tensor(v1_acc, dtype=torch.bfloat16).float())
        exp_rows.append(torch.full((K,), tot, dtype=torch.bfloat16, device=dev))
    exp = torch.stack(exp_rows, dim=0)
    assert torch.equal(output, exp), (
        f"Mismatch layer={{layer_idx}} M={{M}}: got={{output[:, 0].tolist()}} "
        f"exp={{exp[:, 0].tolist()}}"
    )
    # Verify hit_topk_ids only contains GPU0 hits.
    hit_cpu = hit_ids.cpu().tolist()
    for m in range(M):
        for k_i in range(topk):
            e = tids_list[m][k_i]
            assert hit_cpu[m][k_i] == (e if 0 <= e < 8 else -1)

try:
    if scenario in ("1cta_join", "multi_cta_join"):
        # 1) 100% 3-GPU VRAM (n_miss == 0): GPU0 + Vault0 + Vault1 mixed
        run_case(0, [[0, 8, 16, 17], [1, 2, 18, 9], [16, 17, 18, 19], [8, 9, 10, 11]],
                 [[0.25, 0.25, 0.25, 0.25]] * 4)
        # 2) Vault1-only (n_miss == 0, n_vault == 0, n_vault2 > 0)
        run_case(1, [[16, 17, 18, 19]], [[0.1, 0.2, 0.3, 0.4]])
        # 3) Vault0-only (n_miss == 0, n_vault > 0, n_vault2 == 0)
        run_case(2, [[8, 9, 10, 11]], [[0.25, 0.25, 0.25, 0.25]])
        # 4) GPU0-only (n_miss == 0, n_vault == 0, n_vault2 == 0)
        run_case(3, [[0, 1, 2, 3]], [[0.25, 0.25, 0.25, 0.25]])
        # 5) All 4 tiers (GPU0 + Vault0 + Vault1 + CPU, n_miss > 0) at M=4 and M=8
        run_case(4, [[0, 8, 16, 24], [1, 9, 17, 25], [16, 24, 25, 26], [0, 1, 2, 3]],
                 [[0.25, 0.25, 0.25, 0.25]] * 4)
        run_case(5, [[0, 8, 16, 24]] * 8, [[0.25, 0.25, 0.25, 0.25]] * 8)
        # 6) Explicit hybrid_join_kernel path (non-fused epilogue)
        run_case(6, [[0, 8, 16, 24], [16, 17, 18, 19], [0, 1, 2, 3], [8, 9, 16, 17]],
                 [[0.25, 0.25, 0.25, 0.25]] * 4, use_join_kernel=True)
        # 7) Full CUDA graph capture + 10 replays (3-GPU 0-miss & 4-tier)
        run_case(7, [[0, 8, 16, 17], [1, 9, 18, 19], [16, 17, 18, 19], [0, 1, 8, 9]],
                 [[0.25, 0.25, 0.25, 0.25]] * 4, capture_graph=True)
        run_case(8, [[0, 8, 16, 24], [1, 9, 17, 25], [2, 10, 18, 26], [3, 11, 19, 27]],
                 [[0.25, 0.25, 0.25, 0.25]] * 4, capture_graph=True)
        print(f"OK {{scenario}}")

    elif scenario == "unlinked_single_vault":
        # Without cuda_vault_link_peer, Vault1-tagged slots fall back to CPU cleanly
        run_case(0, [[0, 8, 16, 24], [1, 9, 17, 25], [0, 1, 8, 9], [16, 17, 18, 19]],
                 [[0.25, 0.25, 0.25, 0.25]] * 4)
        print("OK unlinked_single_vault")

    elif scenario == "independent_close":
        # Stop Vault1 independently and confirm Vault0 still serves routes cleanly.
        run_case(0, [[0, 8, 16, 17]], [[0.25, 0.25, 0.25, 0.25]])
        lib.cuda_vault_watcher_stop_id(1)
        lib.cuda_vault_free_mailbox_id(1, v1_host)
        v1_host = 0
        # Vault0 still works!
        run_case(1, [[0, 8, 9, 10]], [[0.25, 0.25, 0.25, 0.25]])
        print("OK independent_close")
finally:
    cpu_stop.set()
    cpu_thread.join(timeout=2.0)
    lib.cuda_vault_watcher_stop_id(1)
    lib.cuda_vault_watcher_stop_id(0)
    del ka0, ka1
    lib.cuda_vault_destroy_stream(0, s1_ptr)
    lib.cuda_vault_destroy_stream(0, s0_ptr)
    if v1_host:
        lib.cuda_vault_free_mailbox_id(1, v1_host)
    if v0_host:
        lib.cuda_vault_free_mailbox_id(0, v0_host)
    lib.cuda_moe_free_mailbox(mb_host)
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"Scenario {scenario} failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc.stdout.strip()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "scenario",
    [
        "1cta_join",
        "multi_cta_join",
        "unlinked_single_vault",
        "independent_close",
    ],
)
def test_w10_41_dual_vault_dispatch_and_join(scenario: str) -> None:
    out = _run_dual_vault_subprocess(scenario)
    assert f"OK {scenario}" in out


def test_w10_41_prefill_mask_isolation_and_disjoint_coverage() -> None:
    from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import (
        _VAULT_PEER_SLOT_FLAG,
    )

    num_experts = 512
    # Simulate Vault0 owning 0..299 and Vault1 owning 300..511 (tagged).
    lv0 = torch.full((num_experts,), -1, dtype=torch.int32)
    lv1 = torch.full((num_experts,), -1, dtype=torch.int32)
    for e in range(100, 350):
        lv0[e] = e - 100
    for e in range(350, 512):
        lv0[e] = _VAULT_PEER_SLOT_FLAG | (e - 350)
        lv1[e] = e - 350

    topk_ids = torch.tensor([[5, 120, 400, -1], [99, 349, 350, 511]], dtype=torch.int32)
    valid = (topk_ids >= 0) & (topk_ids < num_experts)
    safe = topk_ids.clamp(0, num_experts - 1).long()

    # Vault 0 prefill mask: strictly untagged Vault 0 slots.
    in_v0 = valid & (lv0[safe] >= 0) & ((lv0[safe] & _VAULT_PEER_SLOT_FLAG) == 0)
    rem_after_v0 = torch.where(in_v0, -1, topk_ids)

    # Vault 1 prefill mask on remaining routes: strictly Vault 1 slots.
    valid1 = (rem_after_v0 >= 0) & (rem_after_v0 < num_experts)
    safe1 = rem_after_v0.clamp(0, num_experts - 1).long()
    in_v1 = valid1 & (lv1[safe1] >= 0) & ((lv1[safe1] & _VAULT_PEER_SLOT_FLAG) == 0)
    local_gpu0 = torch.where(in_v1, -1, rem_after_v0)

    assert torch.equal(
        in_v0, torch.tensor([[False, True, False, False], [False, True, False, False]])
    )
    assert torch.equal(
        in_v1, torch.tensor([[False, False, True, False], [False, False, True, True]])
    )
    assert torch.equal(
        local_gpu0, torch.tensor([[5, -1, -1, -1], [99, -1, -1, -1]], dtype=torch.int32)
    )
    # Disjointness & non-vault mask (< 0 excludes BOTH Vault0 and Vault1).
    assert not bool((in_v0 & in_v1).any())
    non_vault = lv0 < 0
    assert int(non_vault.sum()) == 100
