# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 tests for W10-6 SM86 MoE DF12 GEMV v2 kernels (M=1..8, CSR escapes,
odd-N tails, FP32/BF16 gate, and CUDA-graph capture/replay)."""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import compress_bf16_to_df12
from vllm.models.mistral.mistral5.nvidia.sm86_gemv import (
    fused_rmsnorm_up_proj_df12,
    fused_routed_prologue_df12,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for SM86 GEMV tests"
)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("gate_bf16", [True, False])
@pytest.mark.parametrize("odd_n", [False, True])
def test_prologue_df12_v2_matches_legacy_and_ref(
    monkeypatch: pytest.MonkeyPatch, m: int, gate_bf16: bool, odd_n: bool
):
    torch.manual_seed(100 + m * 7 + int(gate_bf16) * 3 + int(odd_n))
    k = 3072
    n_down = 769 if odd_n else 768
    n_gate = 513 if odd_n else 512

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    w_down = torch.randn(n_down, k, device="cuda", dtype=torch.bfloat16) * 0.02
    # Force sparse CSR escapes on even, odd, and tail rows.
    w_down[0, 17] = 12.5
    w_down[1, 3055] = -9.25
    w_down[n_down - 1, 511] = 14.0
    df_down = compress_bf16_to_df12(w_down)
    assert df_down.esc_col_idx.numel() >= 3

    gate_dtype = torch.bfloat16 if gate_bf16 else torch.float32
    w_gate = torch.randn(n_gate, k, device="cuda", dtype=gate_dtype) * 0.02

    monkeypatch.setenv("VLLM_SM86_GEMV_V2", "0")
    out_d0, out_g0 = fused_routed_prologue_df12(x, df_down, w_gate, gate_bf16)
    monkeypatch.setenv("VLLM_SM86_GEMV_V2", "1")
    out_d1, out_g1 = fused_routed_prologue_df12(x, df_down, w_gate, gate_bf16)

    assert out_d1.shape == (m, n_down) and out_d1.dtype == torch.bfloat16
    assert out_g1.shape == (m, n_gate) and out_g1.dtype == torch.float32

    # 16-col vs 8-col FMA order is identical modulo FP32 rounding (<= 1 BF16 ULP).
    ref_d = (x.float() @ w_down.float().T).to(torch.bfloat16)
    ref_g = x.float() @ w_gate.float().T
    torch.testing.assert_close(out_d1, out_d0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_d1, ref_d, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_g1, out_g0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_g1, ref_g, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("odd_n", [False, True])
def test_rmsnorm_up_proj_df12_v2_matches_legacy_and_ref(
    monkeypatch: pytest.MonkeyPatch, m: int, odd_n: bool
):
    torch.manual_seed(200 + m * 11 + int(odd_n))
    k = 768
    n_up = 3073 if odd_n else 3072
    eps = 1e-5

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.7
    w_norm = torch.randn(k, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    w_up = torch.randn(n_up, k, device="cuda", dtype=torch.bfloat16) * 0.02
    w_up[0, 5] = 15.0
    w_up[1, 767] = -11.0
    w_up[n_up - 1, 255] = 13.5
    df_up = compress_bf16_to_df12(w_up)
    assert df_up.esc_col_idx.numel() >= 3

    monkeypatch.setenv("VLLM_SM86_GEMV_V2", "0")
    u0 = fused_rmsnorm_up_proj_df12(x, w_norm, df_up, eps)
    monkeypatch.setenv("VLLM_SM86_GEMV_V2", "1")
    u1 = fused_rmsnorm_up_proj_df12(x, w_norm, df_up, eps)

    assert u1.shape == (m, n_up) and u1.dtype == torch.bfloat16
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = (xf * rms * w_norm.float()).to(torch.bfloat16)
    ref_u = (x_norm.float() @ w_up.float().T).to(torch.bfloat16)

    torch.testing.assert_close(u1, u0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(u1, ref_u, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("m", [4, 8])
def test_gemv_v2_cudagraph_capture_and_replay(monkeypatch: pytest.MonkeyPatch, m: int):
    monkeypatch.setenv("VLLM_SM86_GEMV_V2", "1")
    torch.manual_seed(300 + m)
    x_pro = torch.randn(m, 3072, device="cuda", dtype=torch.bfloat16)
    w_down = torch.randn(768, 3072, device="cuda", dtype=torch.bfloat16) * 0.02
    df_down = compress_bf16_to_df12(w_down)
    w_gate = torch.randn(512, 3072, device="cuda", dtype=torch.bfloat16) * 0.02

    x_up = torch.randn(m, 768, device="cuda", dtype=torch.bfloat16)
    w_norm = torch.ones(768, device="cuda", dtype=torch.bfloat16)
    w_up = torch.randn(3072, 768, device="cuda", dtype=torch.bfloat16) * 0.02
    df_up = compress_bf16_to_df12(w_up)

    # Warmup before capture
    d_eager, g_eager = fused_routed_prologue_df12(x_pro, df_down, w_gate, True)
    u_eager = fused_rmsnorm_up_proj_df12(x_up, w_norm, df_up, 1e-5)
    torch.accelerator.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        d_cg, g_cg = fused_routed_prologue_df12(x_pro, df_down, w_gate, True)
        u_cg = fused_rmsnorm_up_proj_df12(x_up, w_norm, df_up, 1e-5)
    d_cg.zero_()
    g_cg.zero_()
    u_cg.zero_()
    g.replay()
    torch.accelerator.synchronize()

    assert torch.equal(d_cg, d_eager)
    assert torch.equal(g_cg, g_eager)
    assert torch.equal(u_cg, u_eager)


def test_prologue_df12_v2_k_mod_16_fallback(monkeypatch: pytest.MonkeyPatch):
    """K % 16 != 0 (e.g. K=3064) must fall back cleanly to the legacy kernel."""
    torch.manual_seed(401)
    m, k, n_down, n_gate = 4, 3064, 128, 64
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    w_down = torch.randn(n_down, k, device="cuda", dtype=torch.bfloat16) * 0.02
    df_down = compress_bf16_to_df12(w_down)
    w_gate = torch.randn(n_gate, k, device="cuda", dtype=torch.bfloat16) * 0.02

    monkeypatch.setenv("VLLM_SM86_GEMV_V2", "0")
    d0, g0 = fused_routed_prologue_df12(x, df_down, w_gate, True)
    monkeypatch.setenv("VLLM_SM86_GEMV_V2", "1")
    d1, g1 = fused_routed_prologue_df12(x, df_down, w_gate, True)
    assert torch.equal(d1, d0)
    assert torch.equal(g1, g0)
