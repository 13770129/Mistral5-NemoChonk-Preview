# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W10-44 chunked multi-stream hybrid CUDA-graph decode."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingIndexedExperts,
)
from vllm.models.mistral.mistral5.nvidia.humming_expert_cache import (
    HummingExpertCache,
)


def _make_stub_cache(
    *,
    max_m: int = 8,
    k1: int = 768,
    vault_slots: int = 1000,
    chunk_max: int = 32,
) -> HummingExpertCache:
    cache = HummingExpertCache.__new__(HummingExpertCache)
    cache._cpu_moe = SimpleNamespace(MAX_M=max_m, k1=k1, max_promote=2)
    cache._remote_vault = (
        SimpleNamespace(vault_n_slots=vault_slots) if vault_slots >= 0 else None
    )
    cache._hybrid_chunk_max_m = chunk_max
    cache._defer_promo_join = True
    cache._async_promo_enabled = True
    cache._deferred_promo_layers = set()
    return cache


def test_w10_44_can_chunked_hybrid_decode_gates() -> None:
    c = _make_stub_cache(max_m=8, k1=768, vault_slots=7384, chunk_max=32)
    for m in (0, 1, 4, 8):
        assert not c.can_chunked_hybrid_decode(m, 768)
    for m in (9, 12, 16, 24, 32):
        assert c.can_chunked_hybrid_decode(m, 768)
    assert not c.can_chunked_hybrid_decode(33, 768)
    assert not c.can_chunked_hybrid_decode(16, 512)
    assert c.hybrid_max_m == 8

    # Rollback (=0) and custom cap (=16)
    c._hybrid_chunk_max_m = 0
    assert not c.can_chunked_hybrid_decode(16, 768)
    c._hybrid_chunk_max_m = 16
    assert c.can_chunked_hybrid_decode(16, 768)
    assert not c.can_chunked_hybrid_decode(17, 768)

    # Disabled when no active remote vault or no cpu_moe
    c_novault = _make_stub_cache(vault_slots=-1)
    assert not c_novault.can_chunked_hybrid_decode(16, 768)
    c_emptyvault = _make_stub_cache(vault_slots=0)
    assert not c_emptyvault.can_chunked_hybrid_decode(16, 768)
    c_nocpu = _make_stub_cache()
    c_nocpu._cpu_moe = None
    assert not c_nocpu.can_chunked_hybrid_decode(16, 768)
    assert c_nocpu.hybrid_max_m == 0


@pytest.mark.parametrize(
    ("m_total", "expected_chunks"),
    [
        (9, [5, 4]),
        (10, [5, 5]),
        (12, [6, 6]),
        (14, [7, 7]),
        (16, [8, 8]),
        (20, [7, 7, 6]),
        (24, [8, 8, 8]),
        (32, [8, 8, 8, 8]),
    ],
)
def test_w10_44_balanced_chunk_apply_and_promo_sync(
    m_total: int, expected_chunks: list[int]
) -> None:
    """Verify HummingIndexedExperts.apply splits M into balanced <=8 slices,
    syncs deferred promo strictly between slices, preserves a1q_scale slicing,
    and writes bit-exact output."""
    k_dim, top_k = 768, 4
    cache = _make_stub_cache(max_m=8, k1=k_dim, vault_slots=7384, chunk_max=32)
    events: list[tuple[str, int]] = []

    def _sync_promo(layer_idx: int) -> None:
        events.append(("sync", layer_idx))

    cache.sync_layer_deferred_promo = _sync_promo  # type: ignore[method-assign]

    fe = HummingIndexedExperts.__new__(HummingIndexedExperts)
    fe._lora_context = None
    fe._expert_cache = cache
    fe._cache_layer_idx = 7
    fe._pre_dispatched_hit_topk_ids = torch.zeros(1)
    fe.post_gemm2_hook = None

    orig_apply = HummingIndexedExperts.apply
    slice_sizes: list[int] = []
    seen_scales: list[tuple[int, ...]] = []

    def _wrapped_apply(
        self: HummingIndexedExperts,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: object | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        m = topk_ids.shape[0]
        if m > 8:
            orig_apply(
                self,
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
            return
        events.append(("slice", m))
        slice_sizes.append(m)
        if a1q_scale is not None:
            seen_scales.append(tuple(a1q_scale.shape))
        # Deterministic synthetic per-token output: hidden * sum(weights) + scale
        w_sum = topk_weights.sum(dim=-1, keepdim=True).to(hidden_states.dtype)
        sc = a1q_scale.to(hidden_states.dtype) if a1q_scale is not None else 0
        output.copy_(hidden_states * w_sum + sc)

    fe.apply = _wrapped_apply.__get__(fe, HummingIndexedExperts)  # type: ignore[method-assign]

    torch.manual_seed(100 + m_total)
    x = torch.randn((m_total, k_dim), dtype=torch.bfloat16)
    tw = torch.rand((m_total, top_k), dtype=torch.float32)
    tids = torch.randint(0, 512, (m_total, top_k), dtype=torch.int32)
    sc_per_tok = torch.rand((m_total, 1), dtype=torch.float32)
    out = torch.empty((m_total, k_dim), dtype=torch.bfloat16)
    dummy = torch.empty(0)

    fe.apply(
        output=out,
        hidden_states=x,
        w1=dummy,
        w2=dummy,
        topk_weights=tw,
        topk_ids=tids,
        activation=MoEActivation.SILU,
        global_num_experts=512,
        expert_map=None,
        a1q_scale=sc_per_tok,
        a2_scale=None,
        workspace13=dummy,
        workspace2=dummy,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    assert slice_sizes == expected_chunks
    assert seen_scales == [(cm, 1) for cm in expected_chunks]
    assert fe._pre_dispatched_hit_topk_ids is None

    # Strictly interleaved: slice, sync, slice, sync, ..., slice
    expected_events: list[tuple[str, int]] = []
    for idx, cm in enumerate(expected_chunks):
        if idx > 0:
            expected_events.append(("sync", 7))
        expected_events.append(("slice", cm))
    assert events == expected_events

    ref = x * tw.sum(dim=-1, keepdim=True).to(x.dtype) + sc_per_tok.to(x.dtype)
    assert torch.equal(out, ref)

    # Also verify scalar / 1-elem per-tensor a1q_scale is NOT sliced.
    seen_scales.clear()
    out2 = torch.empty((m_total, k_dim), dtype=torch.bfloat16)
    sc_scalar = torch.tensor([0.25], dtype=torch.float32)
    fe.apply(
        output=out2,
        hidden_states=x,
        w1=dummy,
        w2=dummy,
        topk_weights=tw,
        topk_ids=tids,
        activation=MoEActivation.SILU,
        global_num_experts=512,
        expert_map=None,
        a1q_scale=sc_scalar,
        a2_scale=None,
        workspace13=dummy,
        workspace2=dummy,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert seen_scales == [(1,) for _ in expected_chunks]
    ref2 = x * tw.sum(dim=-1, keepdim=True).to(x.dtype) + sc_scalar.to(x.dtype)
    assert torch.equal(out2, ref2)


def test_w10_44_output_aliases_workspace13_and_3d_shape() -> None:
    """Verify chunked recursion never clobbers earlier chunks when output
    aliases workspace13 (e.g. 3D (B, S, K) output from modular_kernel)."""
    b_dim, s_dim, k_dim, top_k = 4, 4, 768, 4
    m_total = b_dim * s_dim
    cache = _make_stub_cache(max_m=8, k1=k_dim, vault_slots=7384, chunk_max=32)

    fe = HummingIndexedExperts.__new__(HummingIndexedExperts)
    fe._lora_context = None
    fe._expert_cache = cache
    fe._cache_layer_idx = 3
    fe._pre_dispatched_hit_topk_ids = None
    fe.post_gemm2_hook = None

    orig_apply = HummingIndexedExperts.apply
    seen_ws13_ptrs: list[int] = []

    def _wrapped_apply(
        self: HummingIndexedExperts,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: object | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        m = topk_ids.shape[0]
        if m > 8:
            orig_apply(
                self,
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
            return
        seen_ws13_ptrs.append(workspace13.data_ptr())
        # Simulate prepare_buffers writing quanted_down_input at ws13 offset 0!
        workspace13[: m * k_dim].fill_(-999.0)
        w_sum = topk_weights.sum(dim=-1, keepdim=True).to(hidden_states.dtype)
        output.copy_(hidden_states * w_sum)

    fe.apply = _wrapped_apply.__get__(fe, HummingIndexedExperts)  # type: ignore[method-assign]

    torch.manual_seed(999)
    x = torch.randn((b_dim, s_dim, k_dim), dtype=torch.bfloat16)
    tw = torch.rand((m_total, top_k), dtype=torch.float32)
    tids = torch.randint(0, 512, (m_total, top_k), dtype=torch.int32)

    # Alias output (3D) directly onto workspace13 storage at byte offset 0.
    common = torch.empty((m_total * k_dim * 2,), dtype=torch.bfloat16)
    ws13 = common[: m_total * k_dim * 2]
    out_3d = common[: m_total * k_dim].view(b_dim, s_dim, k_dim)
    dummy = torch.empty(0)

    fe.apply(
        output=out_3d,
        hidden_states=x,
        w1=dummy,
        w2=dummy,
        topk_weights=tw,
        topk_ids=tids,
        activation=MoEActivation.SILU,
        global_num_experts=512,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=ws13,
        workspace2=dummy,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    assert len(seen_ws13_ptrs) == 2
    assert all(p != out_3d.data_ptr() for p in seen_ws13_ptrs)
    ref = (x.view(m_total, k_dim) * tw.sum(dim=-1, keepdim=True).to(x.dtype)).view(
        b_dim, s_dim, k_dim
    )
    assert torch.equal(out_3d, ref)
