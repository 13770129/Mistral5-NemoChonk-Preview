# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU unit & bit-parity tests for W10-1: native SM86 CUDA RMSNormGated (g=64)
used across all 32 Mistral5 GDP layers."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("m", [0, 1, 4, 17, 257])
def test_sm86_rmsnorm_gated_matches_fla(
    dtype: torch.dtype, norm_before_gate: bool, m: int
):
    from vllm.model_executor.layers import layernorm  # noqa: F401
    from vllm.models.mistral.mistral5.nvidia import sm86_gdp_fused  # noqa: F401

    dev = torch.device("cuda:0")
    torch.manual_seed(42 + m + (100 if norm_before_gate else 0))
    ngroups, g = 24, 64
    dim = ngroups * g
    x = torch.randn(m, dim, dtype=dtype, device=dev)
    # Non-contiguous gate slice matching gdp.py's qkv_gate_db.split(...)!
    qkv_gate = torch.randn(m, dim + 1024, dtype=dtype, device=dev)
    z = qkv_gate[:, 512 : 512 + dim]
    assert z.stride(0) != dim and z.stride(1) == 1
    w = torch.randn(dim, dtype=dtype, device=dev) * 0.5 + 1.0

    ref = torch.ops.vllm.fla_rms_norm_gated(
        x, z, w, 1e-5, g, norm_before_gate, "silu"
    )
    got = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(
        x, z, w, 1e-5, g, norm_before_gate
    )
    assert got.shape == ref.shape and got.dtype == ref.dtype
    if m > 0:
        max_ulp = (
            got.view(torch.int16).int() - ref.view(torch.int16).int()
        ).abs().max().item()
        assert max_ulp <= 1, (
            f"ULP mismatch ({dtype}, nbg={norm_before_gate}, m={m}): "
            f"max_ulp={max_ulp}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm86_rmsnorm_gated_shared_weight_and_unaligned_slice():
    from vllm.model_executor.layers import layernorm  # noqa: F401
    from vllm.models.mistral.mistral5.nvidia import sm86_gdp_fused  # noqa: F401

    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    m, dim = 5, 1536
    # Odd element offset -> 2-byte aligned (not 4-byte aligned) tests fallback!
    buf = torch.randn(m, dim + 3, dtype=torch.bfloat16, device=dev)
    x = buf[:, 1 : 1 + dim]
    z = buf[:, 2 : 2 + dim]
    w_shared = torch.randn(64, dtype=torch.bfloat16, device=dev) + 1.0

    ref = torch.ops.vllm.fla_rms_norm_gated(
        x, z, w_shared.repeat(dim // 64), 1e-5, 64, False, "silu"
    )
    got = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(
        x, z, w_shared, 1e-5, 64, False
    )
    max_ulp = (
        got.view(torch.int16).int() - ref.view(torch.int16).int()
    ).abs().max().item()
    assert max_ulp <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm86_rmsnorm_gated_env_disable_fallback(monkeypatch):
    from vllm.model_executor.layers import layernorm  # noqa: F401
    from vllm.models.mistral.mistral5.nvidia import sm86_gdp_fused

    monkeypatch.setenv("VLLM_SM86_RMSNORM_GATED_CUDA", "0")
    assert not sm86_gdp_fused.use_sm86_rmsnorm_gated_cuda()
    dev = torch.device("cuda:0")
    x = torch.randn(4, 1536, dtype=torch.bfloat16, device=dev)
    z = torch.randn(4, 1536, dtype=torch.bfloat16, device=dev)
    w = torch.randn(1536, dtype=torch.bfloat16, device=dev) + 1.0
    ref = torch.ops.vllm.fla_rms_norm_gated(x, z, w, 1e-5, 64, False, "silu")
    got = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(x, z, w, 1e-5, 64, False)
    assert torch.equal(got, ref)

    # Also verify 1D shared-weight (group_size,) expands cleanly on fallback.
    w_shared = torch.randn(64, dtype=torch.bfloat16, device=dev) + 1.0
    ref_s = torch.ops.vllm.fla_rms_norm_gated(
        x, z, w_shared.repeat(1536 // 64), 1e-5, 64, False, "silu"
    )
    got_s = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(
        x, z, w_shared, 1e-5, 64, False
    )
    assert torch.equal(got_s, ref_s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_sm86_rmsnorm_gated_extreme_z_and_m1_stride(norm_before_gate: bool):
    from vllm.model_executor.layers import layernorm  # noqa: F401
    from vllm.models.mistral.mistral5.nvidia import sm86_gdp_fused  # noqa: F401

    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    dim = 1536
    # Extreme z values (-100, +100, 0) must stay finite and <= 1 ULP vs FLA.
    x = torch.randn(3, dim, dtype=torch.bfloat16, device=dev)
    z = torch.empty(3, dim, dtype=torch.bfloat16, device=dev)
    z[0].fill_(-100.0)
    z[1].fill_(100.0)
    z[2].fill_(0.0)
    w = torch.randn(dim, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    ref = torch.ops.vllm.fla_rms_norm_gated(
        x, z, w, 1e-5, 64, norm_before_gate, "silu"
    )
    got = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(
        x, z, w, 1e-5, 64, norm_before_gate
    )
    assert torch.isfinite(got).all()
    max_ulp = (
        got.view(torch.int16).int() - ref.view(torch.int16).int()
    ).abs().max().item()
    assert max_ulp <= 1

    # M==1 strided slice: output must have canonical (dim, 1) stride matching fake_impl.
    buf = torch.randn(1, dim + 64, dtype=torch.bfloat16, device=dev)
    x1 = buf[:, :dim]
    z1 = buf[:, 64 : 64 + dim]
    assert x1.stride() == (dim + 64, 1)
    ref1 = torch.ops.vllm.fla_rms_norm_gated(
        x1, z1, w, 1e-5, 64, norm_before_gate, "silu"
    )
    got1 = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(
        x1, z1, w, 1e-5, 64, norm_before_gate
    )
    assert got1.stride() == (dim, 1)
    max_ulp1 = (
        got1.view(torch.int16).int() - ref1.view(torch.int16).int()
    ).abs().max().item()
    assert max_ulp1 <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm86_rmsnorm_gated_cudagraph_capture_and_replay():
    from vllm.model_executor.layers import layernorm  # noqa: F401
    from vllm.models.mistral.mistral5.nvidia import sm86_gdp_fused  # noqa: F401

    dev = torch.device("cuda:0")
    torch.manual_seed(99)
    m, dim = 4, 1536
    x = torch.randn(m, dim, dtype=torch.bfloat16, device=dev)
    z = torch.randn(m, dim, dtype=torch.bfloat16, device=dev)
    w = torch.randn(dim, dtype=torch.bfloat16, device=dev) + 1.0

    # Warmup
    _ = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(x, z, w, 1e-5, 64, False)
    torch.accelerator.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(x, z, w, 1e-5, 64, False)
    g.replay()
    torch.accelerator.synchronize()

    ref = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(x, z, w, 1e-5, 64, False)
    assert torch.equal(y, ref)
