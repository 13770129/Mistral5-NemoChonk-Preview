"""Correctness and CUDA-graph tests for W7-1 SM86 CUDA GDP decode."""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.sm86_gdp_fused import (
    gdp_decode_fused,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def _make_inputs(
    num_seqs: int,
    width: int,
    H: int = 24,
    K: int = 128,
    V: int = 64,
    U: int = 3,
    io_dtype: torch.dtype = torch.bfloat16,
    is_spec: bool = True,
    ragged: bool = False,
    zero_slot: bool = False,
    seed: int = 1234,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = num_seqs * width
    mixed_dim = H * K + H * U * K + H * U * V
    mixed_qkv = (
        torch.randn((T, mixed_dim), device="cuda", dtype=io_dtype, generator=g)
        * 0.5
    )
    decay = torch.randn((T, H), device="cuda", dtype=io_dtype, generator=g)
    beta_logits = torch.randn(
        (T, H, U), device="cuda", dtype=io_dtype, generator=g
    )
    a_log = (
        torch.randn((H,), device="cuda", dtype=torch.float32, generator=g) * 0.3
    )
    dt_bias = (
        torch.randn((H,), device="cuda", dtype=torch.float32, generator=g) * 0.5
    )
    num_slots = num_seqs * width + 4
    ssm_state = (
        torch.randn(
            (num_slots, H, V, K),
            device="cuda",
            dtype=torch.float32,
            generator=g,
        )
        * 0.2
    )
    state_indices = torch.arange(
        1, num_seqs * width + 1, device="cuda", dtype=torch.int32
    ).view(num_seqs, width)
    if zero_slot:
        state_indices[0, 0] = 0
        if width > 1:
            state_indices[-1, -1] = 0
    if ragged and num_seqs > 1:
        qsl_list = [0]
        for s in range(num_seqs):
            step = max(1, width - (s % width))
            qsl_list.append(min(T, qsl_list[-1] + step))
        query_start_loc = torch.tensor(
            qsl_list, device="cuda", dtype=torch.int32
        )
    else:
        query_start_loc = torch.arange(
            0, T + 1, width, device="cuda", dtype=torch.int32
        )
    num_accepted = (
        torch.randint(
            1,
            width + 1,
            (num_seqs,),
            device="cuda",
            dtype=torch.int32,
            generator=g,
        )
        if is_spec
        else None
    )
    output = torch.empty((T, H * V), device="cuda", dtype=io_dtype)
    return (
        mixed_qkv,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        ssm_state,
        state_indices,
        query_start_loc,
        num_accepted,
        output,
    )


@pytest.mark.parametrize(
    "num_seqs,width,is_spec,ragged,lb,io_dtype,zero_slot,v_per_cta",
    [
        (1, 4, True, False, None, torch.bfloat16, False, "8"),
        (1, 4, True, False, -2.0, torch.bfloat16, False, "8"),
        (1, 4, True, False, None, torch.bfloat16, False, "4"),
        (2, 4, True, True, -2.0, torch.bfloat16, False, "8"),
        (4, 1, False, False, None, torch.bfloat16, False, "8"),
        (2, 3, True, False, -1.5, torch.float16, True, "8"),
    ],
)
def test_cuda_gdp_matches_triton(
    monkeypatch,
    num_seqs,
    width,
    is_spec,
    ragged,
    lb,
    io_dtype,
    zero_slot,
    v_per_cta,
):
    inp = _make_inputs(
        num_seqs,
        width,
        is_spec=is_spec,
        ragged=ragged,
        io_dtype=io_dtype,
        zero_slot=zero_slot,
    )
    mixed, decay, beta, alog, dtb, state0, sidx, qsl, nat, _ = inp

    state_triton = state0.clone()
    out_triton = torch.zeros_like(inp[-1])
    monkeypatch.setenv("VLLM_SM86_GDP_CUDA", "0")
    gdp_decode_fused(
        mixed, decay, beta, alog, dtb, lb, state_triton, sidx, qsl, nat, out_triton
    )

    state_cuda = state0.clone()
    out_cuda = torch.zeros_like(inp[-1])
    monkeypatch.setenv("VLLM_SM86_GDP_CUDA", "1")
    monkeypatch.setenv("VLLM_SM86_GDP_V_PER_CTA", v_per_cta)
    gdp_decode_fused(
        mixed, decay, beta, alog, dtb, lb, state_cuda, sidx, qsl, nat, out_cuda
    )
    torch.accelerator.synchronize()

    out_diff = (out_cuda.float() - out_triton.float()).abs().max().item()
    st_diff = (state_cuda - state_triton).abs().max().item()
    # FP32 reduction order differs only at ~1e-6; BF16/FP16 matches within 1 ULP.
    assert st_diff < 2e-5, f"state max_diff={st_diff}"
    assert out_diff <= 1e-2, f"out max_diff={out_diff}"


def test_cuda_gdp_cudagraph_capture_and_replay(monkeypatch):
    monkeypatch.setenv("VLLM_SM86_GDP_CUDA", "1")
    inp = _make_inputs(1, 4, is_spec=True)
    mixed, decay, beta, alog, dtb, state0, sidx, qsl, nat, out_ref = inp

    state_ref = state0.clone()
    out_ref = torch.zeros_like(out_ref)
    gdp_decode_fused(
        mixed, decay, beta, alog, dtb, -2.0, state_ref, sidx, qsl, nat, out_ref
    )
    torch.accelerator.synchronize()

    state_g = state0.clone()
    out_g = torch.zeros_like(out_ref)
    gdp_decode_fused(
        mixed, decay, beta, alog, dtb, -2.0, state_g, sidx, qsl, nat, out_g
    )
    torch.accelerator.synchronize()

    state_g.copy_(state0)
    out_g.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gdp_decode_fused(
            mixed, decay, beta, alog, dtb, -2.0, state_g, sidx, qsl, nat, out_g
        )
    state_g.copy_(state0)
    out_g.zero_()
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out_g, out_ref)
    assert torch.equal(state_g, state_ref)
