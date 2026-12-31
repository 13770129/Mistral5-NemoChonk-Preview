# SPDX-License-Identifier: Apache-2.0
"""W10-38 tests: 1-CTA C++ remap_eids_const and Vault prefill CHUNK=2048."""

from __future__ import annotations

import types

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import (
    _load_or_build_lib,
)
from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
    HummingExpertCache,
)
from vllm.models.mistral.mistral5.nvidia.humming_remote_vault import (
    HummingRemoteVault,
)


def _ref_remap(
    slot_of: torch.Tensor, layer_idx: int, num_experts: int, eids: torch.Tensor
) -> torch.Tensor:
    base = layer_idx * num_experts
    layer_slots = slot_of[base : base + num_experts]
    valid = (eids >= 0) & (eids < num_experts)
    safe_idx = eids.clamp(0, num_experts - 1).long()
    mapped = layer_slots[safe_idx].clamp_min(0)
    return torch.where(valid, mapped, eids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_eids", [0, 1, 7, 256, 2049, 16384])
@pytest.mark.parametrize("inplace", [False, True])
def test_remap_eids_const_kernel_bit_exact(
    num_eids: int, inplace: bool
) -> None:
    """cuda_vault_launch_remap_eids_const must match PyTorch bit-exact."""
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    torch.manual_seed(3800 + num_eids + int(inplace))
    num_layers, num_experts = 4, 512
    slot_of = torch.randint(
        -2, 4000, (num_layers * num_experts,), dtype=torch.int32, device=dev
    )
    eids_orig = torch.randint(
        -10, num_experts + 10, (num_eids,), dtype=torch.int32, device=dev
    )
    for layer_idx in (0, 3):
        ref = _ref_remap(slot_of, layer_idx, num_experts, eids_orig)
        src = eids_orig.clone()
        dst = src if inplace else torch.full_like(src, -999)
        st = int(torch.cuda.current_stream(dev).cuda_stream)
        lib.cuda_vault_launch_remap_eids_const(
            src.data_ptr(),
            dst.data_ptr(),
            slot_of.data_ptr(),
            layer_idx * num_experts,
            num_eids,
            num_experts,
            st,
        )
        torch.accelerator.synchronize()
        assert torch.equal(dst, ref)
        if not inplace:
            assert torch.equal(src, eids_orig)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fast_env", ["1", "0"])
def test_expert_cache_remap_expert_ids_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch, fast_env: str
) -> None:
    """Verify HummingExpertCache.remap_expert_ids non-aliasing, rollback & graph."""
    monkeypatch.setenv("VLLM_HUMMING_FAST_REMAP_EIDS", fast_env)
    dev = torch.device("cuda:0")
    lib = _load_or_build_lib()
    cache = HummingExpertCache.__new__(HummingExpertCache)
    cache.num_experts = 512
    cache._cpu_moe = types.SimpleNamespace(lib=lib)
    torch.manual_seed(3838)
    cache.slot_of = torch.randint(
        -1, 4928, (2 * 512,), dtype=torch.int32, device=dev
    )
    eids = torch.randint(-4, 520, (1024,), dtype=torch.int32, device=dev)
    eids_copy = eids.clone()

    ref = _ref_remap(cache.slot_of, 1, 512, eids)
    out = cache.remap_expert_ids(1, eids)
    torch.accelerator.synchronize()
    assert torch.equal(out, ref)
    # Out-of-place guarantee: caller's input tensor must remain untouched
    assert torch.equal(eids, eids_copy)

    # CUDA graph capture + replay safety
    g_out = torch.empty_like(eids)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out.copy_(cache.remap_expert_ids(1, eids))
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(g_out, ref)


def test_resolve_prefill_pipe_chunk_vram_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vault CHUNK defaults to 2048 when free VRAM permits, else falls back to 1024."""
    v = HummingRemoteVault.__new__(HummingRemoteVault)
    v.vault_device = torch.device("cuda:0")
    v._c_dtype = torch.bfloat16
    v._down_dtype = torch.bfloat16
    v._topk = 10
    v._N_gate = 4096
    v._down_w = 4096
    v._K = 768

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # Plenty of free VRAM (850 MiB): default 2048 selected (~362+256 <= 850 MiB)
    monkeypatch.delenv("VLLM_HUMMING_VAULT_PREFILL_CHUNK", raising=False)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev: (850 << 20, 24576 << 20)
    )
    assert v._resolve_prefill_pipe_chunk() == 2048

    # Tight VRAM (500 MiB): auto-falls back to 1024
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev: (500 << 20, 24576 << 20)
    )
    assert v._resolve_prefill_pipe_chunk() == 1024

    # Explicit rollback via env var = 1024
    monkeypatch.setenv("VLLM_HUMMING_VAULT_PREFILL_CHUNK", "1024")
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev: (2048 << 20, 24576 << 20)
    )
    assert v._resolve_prefill_pipe_chunk() == 1024
