"""Unit tests for W10-39 pre-queued GPU-1 decode graph & doorbell spin."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

# Offsets in RemoteVaultMailbox (humming_cpu_moe_shared.h)
_OFF_DOORBELL = 0
_OFF_DONE = 64
_OFF_ROW_MASK = 68
_OFF_DONE_LAYER = 72
_OFF_PQ_ACK = 76
_OFF_LAYER_IDX = 128
_OFF_M = 132
_OFF_TOPK = 136
_OFF_N_ROUTES = 140
_OFF_TOPK_IDS = 144
_CPU_MOE_MAX_M = 8
_VAULT_MAX_TOPK = 16
_CPU_MOE_MAX_K = 768
_OFF_WEIGHTS = _OFF_TOPK_IDS + _CPU_MOE_MAX_M * _VAULT_MAX_TOPK * 4
_OFF_X_BF16 = ((_OFF_WEIGHTS + _CPU_MOE_MAX_M * _VAULT_MAX_TOPK * 4) + 63) & ~63
_OFF_Y_BF16 = _OFF_X_BF16 + _CPU_MOE_MAX_M * _CPU_MOE_MAX_K * 2


def _run_watcher_subprocess(scenario: str) -> str:
    """Run each watcher scenario in a fresh subprocess for clean static state."""
    code = f"""
import ctypes, os, time, torch
from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import (
    _load_or_build_lib,
)
from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import (
    _bind_vault_lib,
)

OFF_DOORBELL = {_OFF_DOORBELL}
OFF_DONE = {_OFF_DONE}
OFF_ROW_MASK = {_OFF_ROW_MASK}
OFF_DONE_LAYER = {_OFF_DONE_LAYER}
OFF_PQ_ACK = {_OFF_PQ_ACK}
OFF_LAYER_IDX = {_OFF_LAYER_IDX}
OFF_M = {_OFF_M}
OFF_TOPK = {_OFF_TOPK}
OFF_N_ROUTES = {_OFF_N_ROUTES}
OFF_TOPK_IDS = {_OFF_TOPK_IDS}
OFF_WEIGHTS = {_OFF_WEIGHTS}
OFF_X_BF16 = {_OFF_X_BF16}
OFF_Y_BF16 = {_OFF_Y_BF16}

lib = _load_or_build_lib()
_bind_vault_lib(lib)

dev = torch.device("cuda:0")
dev0_ptr = ctypes.c_void_p()
dev1_ptr = ctypes.c_void_p()
vmb_host = lib.cuda_vault_alloc_mailbox(
    ctypes.byref(dev0_ptr), 0, ctypes.byref(dev1_ptr)
)
assert vmb_host
vmb_dev = dev1_ptr.value
stream_ptr = lib.cuda_vault_create_stream(0)
assert stream_ptr
ext_stream = torch.cuda.ExternalStream(int(stream_ptr), device=dev)

K = 768
topk = 4
num_experts = 32
bs = 8
slot_of = torch.arange(28 * num_experts, dtype=torch.int32, device=dev) % 64

v_x_max = torch.zeros((8, K), dtype=torch.bfloat16, device=dev)
v_topk_max = torch.full((8, topk), -1, dtype=torch.int32, device=dev)
v_weights_max = torch.zeros((8, topk), dtype=torch.float32, device=dev)
v_layer_idx = torch.zeros((1,), dtype=torch.int32, device=dev)
v_tok_counts_max = torch.zeros((8,), dtype=torch.int32, device=dev)
v_sorted_max = torch.empty((8 * topk * bs,), dtype=torch.int32, device=dev)
v_eids_max = torch.empty((8 * topk,), dtype=torch.int32, device=dev)
v_npad = torch.zeros((1,), dtype=torch.int32, device=dev)
v_skip = torch.zeros((1,), dtype=torch.int32, device=dev)
v_down_max = torch.ones((8, topk, K), dtype=torch.bfloat16, device=dev)
scenario = {scenario!r}
use_fused_epilogue = (scenario == "fused_epilogue_28_layers")

graphs = {{}}
for M in (1, 4):
    valid_m = M * topk
    max_pad = valid_m * bs
    def _step(M=M, valid_m=valid_m, max_pad=max_pad):
        s = int(torch.cuda.current_stream(dev).cuda_stream)
        lib.cuda_vault_launch_unpack_aligned_v2(
            vmb_dev, v_x_max[:M].data_ptr(), v_topk_max[:M].data_ptr(),
            v_weights_max[:M].data_ptr(), v_layer_idx.data_ptr(),
            v_tok_counts_max[:M].data_ptr(), slot_of.data_ptr(),
            v_sorted_max[:max_pad].data_ptr(), v_eids_max[:valid_m].data_ptr(),
            v_npad.data_ptr(), v_skip.data_ptr(),
            M, topk, K, num_experts, bs, max_pad, s,
        )
        if use_fused_epilogue:
            lib.cuda_vault_launch_mul_sum_pack_and_signal_v2(
                v_down_max[:M].data_ptr(), v_weights_max[:M].data_ptr(),
                v_topk_max[:M].data_ptr(), vmb_dev, v_layer_idx.data_ptr(),
                v_skip.data_ptr(), M, topk, K, s,
            )
        else:
            lib.cuda_vault_launch_pack_and_signal_v2(
                v_x_max[:M].data_ptr(), v_tok_counts_max[:M].data_ptr(),
                vmb_dev, v_layer_idx.data_ptr(), v_skip.data_ptr(), M, K, s,
            )
    with torch.cuda.stream(ext_stream):
        _step()
        _step()
    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=ext_stream):
        _step()
    graphs[M] = g
    lib.cuda_vault_register_exec(M, int(g.raw_cuda_graph_exec()))
    lib.cuda_vault_register_prequeue_capable(M, 1)

def write_and_ring(seq, M, layer_idx, val_u16):
    ctypes.c_int32.from_address(vmb_host + OFF_LAYER_IDX).value = layer_idx
    ctypes.c_int32.from_address(vmb_host + OFF_M).value = M
    ctypes.c_int32.from_address(vmb_host + OFF_TOPK).value = topk
    ctypes.c_int32.from_address(vmb_host + OFF_N_ROUTES).value = M * topk
    for i in range(M * topk):
        eid = (i + layer_idx) % num_experts
        ctypes.c_int32.from_address(vmb_host + OFF_TOPK_IDS + i * 4).value = eid
        ctypes.c_float.from_address(vmb_host + OFF_WEIGHTS + i * 4).value = 1.0
    for i in range(M * K):
        v = (val_u16 + (i & 7)) & 0xFFFF
        ctypes.c_uint16.from_address(vmb_host + OFF_X_BF16 + i * 2).value = v
    ctypes.c_uint32.from_address(vmb_host + OFF_DOORBELL).value = seq

def wait_done(seq, timeout_s=2.0):
    t0 = time.monotonic()
    while ctypes.c_uint32.from_address(vmb_host + OFF_DONE).value != seq:
        got = ctypes.c_uint32.from_address(vmb_host + OFF_DONE).value
        assert time.monotonic() - t0 < timeout_s, (
            f"Timed out waiting for done={{seq}}, got {{got}}"
        )
        time.sleep(0.0001)

def verify_echo(M, layer_idx, val_u16):
    dl = ctypes.c_int32.from_address(vmb_host + OFF_DONE_LAYER).value
    rm = ctypes.c_uint32.from_address(vmb_host + OFF_ROW_MASK).value
    assert dl == layer_idx
    assert rm == ((1 << M) - 1)
    for i in range(M * K):
        got = ctypes.c_uint16.from_address(vmb_host + OFF_Y_BF16 + i * 2).value
        exp = (val_u16 + (i & 7)) & 0xFFFF
        assert got == exp, f"Mismatch at i={{i}}: got={{got}} exp={{exp}}"

if scenario == "rollback_off":
    os.environ["VLLM_HUMMING_VAULT_PREQUEUE"] = "0"
else:
    os.environ["VLLM_HUMMING_VAULT_PREQUEUE"] = "1"
    abort_us = "1000" if scenario == "idle_abort" else "50000"
    os.environ["VLLM_HUMMING_VAULT_PREQUEUE_ABORT_US"] = abort_us
os.environ["VLLM_HUMMING_NUM_LAYERS"] = "28"

lib.cuda_vault_watcher_start(vmb_host, 0, stream_ptr)
try:
    if scenario == "full_28_layers":
        for l in range(28):
            seq = l + 1
            write_and_ring(seq, 4, l, 0x3F80 + l)
            wait_done(seq)
            verify_echo(4, l, 0x3F80 + l)
            time.sleep(0.00015)
        ack = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack == 0, f"Expected 0 aborts, got {{ack}}"
        print("OK full_28_layers ack=0")

    elif scenario == "fused_epilogue_28_layers":
        # Default production mul_sum_pack_and_signal_v2:
        # ones * weight=1.0 * topk=4 -> bf16(4.0) = 0x4080.
        for l in range(28):
            seq = l + 1
            write_and_ring(seq, 4, l, 0x3F80)
            wait_done(seq)
            assert ctypes.c_int32.from_address(vmb_host + OFF_DONE_LAYER).value == l
            assert ctypes.c_uint32.from_address(vmb_host + OFF_ROW_MASK).value == 0xF
            got0 = ctypes.c_uint16.from_address(vmb_host + OFF_Y_BF16).value
            assert got0 == 0x4080, f"Expected bf16(4.0)=0x4080, got {{hex(got0)}}"
            time.sleep(0.00015)
        ack = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack == 0, f"Expected 0 aborts on fused epilogue, got {{ack}}"
        # Trigger M-mismatch on fused epilogue to verify skip -> prequeue_ack
        write_and_ring(29, 4, 0, 0x3F80)
        wait_done(29)
        time.sleep(0.0002)
        write_and_ring(30, 1, 1, 0x3F80)
        wait_done(30)
        assert ctypes.c_uint32.from_address(vmb_host + OFF_ROW_MASK).value == 0x1
        ack2 = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack2 >= 1, f"Expected ack>=1 on fused epilogue mismatch, got {{ack2}}"
        print(f"OK fused_epilogue_28_layers ack={{ack2}}")

    elif scenario == "concurrent_abort_stress":
        import threading
        stop_ev = threading.Event()
        def _aborter():
            while not stop_ev.is_set():
                lib.cuda_vault_abort_prequeue(vmb_host)
                time.sleep(0.0003)
        t = threading.Thread(target=_aborter, daemon=True)
        t.start()
        try:
            for s_idx in range(56):
                seq = s_idx + 1
                l = s_idx % 28
                val = 0x3F80 + l
                write_and_ring(seq, 4, l, val)
                wait_done(seq)
                verify_echo(4, l, val)
        finally:
            stop_ev.set()
            t.join(timeout=2.0)
        print("OK concurrent_abort_stress")

    elif scenario == "m_mismatch":
        for l in range(4):
            write_and_ring(l + 1, 4, l, 0x4000 + l)
            wait_done(l + 1)
            verify_echo(4, l, 0x4000 + l)
        time.sleep(0.0002)
        write_and_ring(5, 1, 4, 0x4120)
        wait_done(5)
        verify_echo(1, 4, 0x4120)
        ack = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack >= 1, f"Expected >=1 ack on M-mismatch, got {{ack}}"
        print(f"OK m_mismatch ack={{ack}}")

    elif scenario == "idle_abort":
        write_and_ring(1, 4, 0, 0x3C00)
        wait_done(1)
        verify_echo(4, 0, 0x3C00)
        time.sleep(0.015)
        ack = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack >= 1, f"Expected idle auto-abort ack>=1, got {{ack}}"
        write_and_ring(2, 4, 1, 0x3D00)
        wait_done(2)
        verify_echo(4, 1, 0x3D00)
        print(f"OK idle_abort ack={{ack}}")

    elif scenario == "host_cancel_and_stop":
        write_and_ring(1, 4, 5, 0x3E00)
        wait_done(1)
        verify_echo(4, 5, 0x3E00)
        time.sleep(0.0002)
        t0 = time.monotonic()
        lib.cuda_vault_abort_prequeue(vmb_host)
        dt_ms = (time.monotonic() - t0) * 1000.0
        assert dt_ms < 50.0, f"abort_prequeue too slow: {{dt_ms:.2f}} ms"
        ack = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack >= 1, f"Expected host cancel ack>=1, got {{ack}}"
        write_and_ring(2, 4, 6, 0x3E10)
        wait_done(2)
        verify_echo(4, 6, 0x3E10)
        time.sleep(0.0002)
        print(f"OK host_cancel dt={{dt_ms:.2f}}ms ack={{ack}}")

    elif scenario == "seq24_wrap":
        for seq, l, val in ((0x00FFFFFE, 0, 0x3F00),
                            (0x00FFFFFF, 1, 0x3F10),
                            (1, 2, 0x3F20)):
            write_and_ring(seq, 4, l, val)
            wait_done(seq)
            verify_echo(4, l, val)
            time.sleep(0.0002)
        ack = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack == 0, f"Expected 0 aborts across SEQ24 wrap, got {{ack}}"
        print("OK seq24_wrap ack=0")

    elif scenario == "rollback_off":
        for l in range(6):
            write_and_ring(l + 1, 4, l, 0x3F80 + l)
            wait_done(l + 1)
            verify_echo(4, l, 0x3F80 + l)
        ack = ctypes.c_uint32.from_address(vmb_host + OFF_PQ_ACK).value
        assert ack == 0
        print("OK rollback_off ack=0")
finally:
    t0 = time.monotonic()
    lib.cuda_vault_watcher_stop()
    stop_ms = (time.monotonic() - t0) * 1000.0
    assert stop_ms < 250.0, f"watcher_stop took {{stop_ms:.1f}} ms"
    graphs.clear()
    lib.cuda_vault_destroy_stream(0, stream_ptr)
    lib.cuda_vault_free_mailbox(vmb_host)
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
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
        "full_28_layers",
        "fused_epilogue_28_layers",
        "concurrent_abort_stress",
        "m_mismatch",
        "idle_abort",
        "host_cancel_and_stop",
        "seq24_wrap",
        "rollback_off",
    ],
)
def test_vault_prequeue_scenarios(scenario: str) -> None:
    out = _run_watcher_subprocess(scenario)
    assert "OK " in out
