"""Unit tests for W6-6B-2 zero-VRAM GPU0<->GPU1 Vault swap."""

from __future__ import annotations

import ctypes
import types

import torch

from vllm.models.mistral.mistral_large5.nvidia.humming_remote_vault import (
    HummingRemoteVault,
    _bind_vault_lib,
)


def _make_fake_vault(monkeypatch, n_layers=2, n_experts=8, n_slots=4):
    v = object.__new__(HummingRemoteVault)
    v._closed = False
    v._swap_registered = False
    v._swap_host_refs = None
    v.num_layers = n_layers
    v.num_experts = n_experts
    v.n_slots = n_slots
    v.device0 = torch.device("cpu")
    v.vmb_host = 0x1000
    v.vmb_dev0 = 0x2000
    v.pool_w13 = torch.zeros((n_slots, 16), dtype=torch.int32)
    v.pool_w2 = torch.zeros((n_slots, 8), dtype=torch.int32)
    v.pool_s13 = torch.zeros((n_slots, 32), dtype=torch.uint8)
    v.pool_s2 = torch.zeros((n_slots, 16), dtype=torch.uint8)
    v.vault_slot_of_dev0 = torch.full(
        (n_layers * n_experts,), -1, dtype=torch.int32
    )
    v.vault_slot_of_dev1 = torch.full(
        (n_layers * n_experts,), -1, dtype=torch.int32
    )
    calls = {"register": [], "drain": []}

    class _FakeLib:
        def cuda_vault_register_swap(self, *args):
            calls["register"].append(args)
            return 0

        def cuda_vault_drain_swaps(self, *args):
            calls["drain"].append(args)

    v.lib = _FakeLib()
    return v, calls


def _make_host_banks(n_layers=2, n_experts=8):
    w13 = [torch.zeros((n_experts * 16,), dtype=torch.int32) for _ in range(n_layers)]
    w2 = [torch.zeros((n_experts * 8,), dtype=torch.int32) for _ in range(n_layers)]
    s13 = [torch.zeros((n_experts * 32,), dtype=torch.uint8) for _ in range(n_layers)]
    s2 = [torch.zeros((n_experts * 16,), dtype=torch.uint8) for _ in range(n_layers)]
    return w13, w2, s13, s2


def test_register_swap_sources_happy_path_and_gc_pin(monkeypatch):
    monkeypatch.delenv("VLLM_HUMMING_VAULT_SWAP", raising=False)
    v, calls = _make_fake_vault(monkeypatch)
    w13, w2, s13, s2 = _make_host_banks()
    ok = v.register_swap_sources(
        host_w13=w13,
        host_w2=w2,
        host_s13=s13,
        host_s2=s2,
        w13_slot_bytes=64,
        w2_slot_bytes=32,
        s13_slot_bytes=32,
        s2_slot_bytes=16,
    )
    assert ok is True
    assert v._swap_registered is True
    assert v._swap_host_refs == (w13, w2, s13, s2)
    assert len(calls["register"]) == 1
    args = calls["register"][0]
    assert args[0] == 0x1000
    assert args[1:4] == (2, 8, 4)
    assert args[4:8] == (64, 32, 32, 16)


def test_register_swap_sources_env_disable_and_stride_guard(monkeypatch):
    v, calls = _make_fake_vault(monkeypatch)
    w13, w2, s13, s2 = _make_host_banks()

    monkeypatch.setenv("VLLM_HUMMING_VAULT_SWAP", "0")
    assert (
        v.register_swap_sources(
            w13, w2, s13, s2, 64, 32, 32, 16
        )
        is False
    )
    assert v._swap_registered is False
    assert len(calls["register"]) == 0

    monkeypatch.setenv("VLLM_HUMMING_VAULT_SWAP", "1")
    # Wrong s2_slot_bytes must refuse registration cleanly.
    assert (
        v.register_swap_sources(
            w13, w2, s13, s2, 64, 32, 32, 999
        )
        is False
    )
    assert v._swap_registered is False
    assert len(calls["register"]) == 0


def test_drain_swaps_forwarding_and_noop_when_unregistered(monkeypatch):
    v, calls = _make_fake_vault(monkeypatch)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _dev: types.SimpleNamespace(cuda_stream=0xDEAD),
    )
    # No-op before registration.
    v.drain_swaps(sync_dev0=True)
    assert len(calls["drain"]) == 0

    v._swap_registered = True
    v.drain_swaps(sync_dev0=True)
    v.drain_swaps(sync_dev0=False)
    assert calls["drain"] == [
        (0x1000, 0x2000, 0xDEAD, 1),
        (0x1000, 0x2000, 0xDEAD, 0),
    ]


def test_bind_vault_lib_registers_swap_argtypes():
    class _Fn:
        argtypes = None
        restype = None

    class _DummyLib:
        def __getattr__(self, name):
            fn = _Fn()
            setattr(self, name, fn)
            return fn

    lib = _DummyLib()
    _bind_vault_lib(lib)
    assert len(lib.cuda_vault_register_swap.argtypes) == 18
    assert lib.cuda_vault_register_swap.restype is ctypes.c_int
    assert lib.cuda_vault_drain_swaps.argtypes == [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    assert lib.cuda_vault_drain_swaps.restype is None
