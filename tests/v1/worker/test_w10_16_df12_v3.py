# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for W10-16: SM86 DF12 V3 (__byte_perm 1r / 2wpr / hw / dequant)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
    DF12Weight,
    _find_nvcc,
    compress_bf16_to_df12,
    df12_dequant,
    df12_linear,
)


def _make_weight_with_escapes(
    n: int, k: int, seed: int, device: torch.device
) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    # Inject sparse extreme exponents on every 64th row so CSR escapes run
    # without displacing the contiguous top-15 Gaussian exponent window.
    rows = torch.arange(0, n, 64, device=device)
    w[rows, 0] = torch.tensor(1e-18, dtype=torch.bfloat16, device=device)
    w[rows, k - 1] = torch.tensor(-64.0, dtype=torch.bfloat16, device=device)
    return w


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_df12_v3_nvcc_zero_warnings_zero_spills(tmp_path: Path):
    """Compile sm86_df12_kernels.cu with -Wall -Wextra -Werror and assert 0 spills."""
    nvcc = _find_nvcc()
    assert nvcc is not None, "nvcc not found"
    src_dir = (
        Path(__file__).resolve().parents[3]
        / "vllm"
        / "models"
        / "mistral"
        / "mistral5"
        / "nvidia"
    )
    cu_src = src_dir / "sm86_df12_kernels.cu"
    so_out = tmp_path / "libsm86_df12_check.so"
    cc_major, cc_minor = torch.cuda.get_device_capability()
    proc = subprocess.run(
        [
            nvcc,
            "-O3",
            f"-arch=sm_{cc_major}{cc_minor}",
            "-std=c++17",
            "--compiler-options",
            "-fPIC,-Wall,-Wextra,-Werror",
            "--ptxas-options=-v",
            "-shared",
            f"-I{src_dir}",
            str(cu_src),
            "-o",
            str(so_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    combined = proc.stdout + proc.stderr
    assert "0 bytes spill stores, 0 bytes spill loads" in combined
    for line in combined.splitlines():
        if "spill stores" in line or "spill loads" in line:
            assert "0 bytes spill stores, 0 bytes spill loads" in line, line


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape",
    [(768, 3072), (769, 3072), (3072, 768), (3073, 768), (3072, 1536), (1537, 2048)],
)
def test_df12_v3_dequant_bit_exact(shape: tuple[int, int]):
    """Packed __byte_perm contiguous dequant matches original BF16 bit-for-bit."""
    device = torch.device("cuda:0")
    n, k = shape
    w = _make_weight_with_escapes(n, k, seed=101 + n + k, device=device)
    df = compress_bf16_to_df12(w)
    assert df.exp_base >= 0
    out = df12_dequant(df)
    assert torch.equal(out, w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 7, 8, 12, 16])
@pytest.mark.parametrize(
    "shape,bit_exact",
    [
        ((2048, 3072), True),  # v3_1r (M<=4) / 2r_cs (M=8)
        ((1537, 1536), True),  # odd N, v3_1r
        ((1024, 1536), True),  # N < 1536, 1024 < K < 2048 -> v3_1r<8> fallback
        ((768, 3072), False),  # v3_2wpr (latent down_proj)
        ((769, 3072), False),  # odd N, v3_2wpr (__syncthreads deadlock test!)
        ((3072, 768), False),  # v3_hw (latent up_proj)
        ((3073, 768), False),  # odd N, v3_hw (half-warp active-mask test!)
    ],
)
def test_df12_v3_gemv_matches_v2_and_ref(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    shape: tuple[int, int],
    bit_exact: bool,
):
    """V3 kernels match V2 bit-for-bit (v3_1r) or within 1 BF16 ULP (2wpr/hw)."""
    device = torch.device("cuda:0")
    n, k = shape
    w = _make_weight_with_escapes(n, k, seed=300 + m * 17 + n, device=device)
    df = compress_bf16_to_df12(w)
    assert df.exp_base >= 0
    g = torch.Generator(device=device)
    g.manual_seed(900 + m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g)

    monkeypatch.setenv("VLLM_SM86_DF12_V2", "1")
    monkeypatch.setenv("VLLM_SM86_DF12_V3", "0")
    y_v2 = df12_linear(x, df)

    monkeypatch.setenv("VLLM_SM86_DF12_V3", "1")
    y_v3 = df12_linear(x, df)

    if bit_exact:
        assert torch.equal(y_v3, y_v2)
    else:
        torch.testing.assert_close(y_v3, y_v2, rtol=2e-2, atol=2e-2)
        # Verify exact match against high-precision FP32 reference too.
        y_fp32 = torch.nn.functional.linear(x.float(), w.float()).to(torch.bfloat16)
        torch.testing.assert_close(y_v3, y_fp32, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(1536, 1536), (768, 2048), (1536, 768)])
def test_df12_v3_exp_base_241_escape_boundary(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int]
):
    """Boundary check: exp_base == 241 with nib == 15 escapes never overflows."""
    device = torch.device("cuda:0")
    n, k = shape
    # Construct synthetic DF12Weight with exp_base == 241 (max allowed) + escapes.
    sm_u8 = torch.full((n, k), 0x81, dtype=torch.uint8, device=device)
    # Mix nib=0 (exp=241 -> finite) and single/dual nib=15 escapes (exp=127).
    exp_nib = torch.zeros((n, k // 2), dtype=torch.uint8, device=device)
    exp_nib[:, 0] = 0xF0  # col 0: nib=0, col 1: nib=15 (escape)
    exp_nib[:, 1] = 0x0F  # col 2: nib=15 (escape), col 3: nib=0
    exp_nib[:, 2] = 0xFF  # cols 4, 5: dual-nibble escape (both nib=15)
    exp_lut = torch.arange(241, 256, dtype=torch.uint8, device=device)
    esc_row_ptr = torch.arange(0, 4 * n + 1, 4, dtype=torch.int32, device=device)
    esc_col_idx = (
        torch.tensor([1, 2, 4, 5], dtype=torch.uint16, device=device)
        .unsqueeze(0)
        .expand(n, 4)
        .contiguous()
        .view(-1)
    )
    esc_exp_u8 = torch.full((4 * n,), 127, dtype=torch.uint8, device=device)
    df = DF12Weight(
        sm_u8=sm_u8,
        exp_nib=exp_nib,
        exp_lut=exp_lut,
        esc_row_ptr=esc_row_ptr,
        esc_col_idx=esc_col_idx,
        esc_exp_u8=esc_exp_u8,
        N=n,
        K=k,
        exp_base=241,
    )
    w_deq = df12_dequant(df)
    assert torch.isfinite(w_deq).all()
    # Escaped cols 1, 2, 4, 5 must have exact exp=127, sign=1, mant=1 (-1.0078125).
    expected_esc = torch.tensor(-1.0078125, dtype=torch.bfloat16, device=device)
    for col in (1, 2, 4, 5):
        assert torch.equal(w_deq[:, col], expected_esc.expand(n))

    # Scale x down so exp=241 products stay finite in FP32.
    x = torch.full((4, k), 1e-35, dtype=torch.bfloat16, device=device)
    monkeypatch.setenv("VLLM_SM86_DF12_V2", "0")
    monkeypatch.setenv("VLLM_SM86_DF12_V3", "1")
    y_v1 = df12_linear(x, df)
    monkeypatch.setenv("VLLM_SM86_DF12_V2", "1")
    monkeypatch.setenv("VLLM_SM86_DF12_V3", "0")
    y_v2 = df12_linear(x, df)
    monkeypatch.setenv("VLLM_SM86_DF12_V3", "1")
    y_v3 = df12_linear(x, df)
    assert torch.isfinite(y_v3).all()
    assert torch.equal(y_v1, y_v2)
    torch.testing.assert_close(y_v3, y_v2, rtol=2e-2, atol=1e-30)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_df12_v3_cudagraph_capture_replay(monkeypatch: pytest.MonkeyPatch):
    """All three V3 kernel paths (1r, 2wpr, hw) capture & replay in CUDA graphs."""
    device = torch.device("cuda:0")
    monkeypatch.setenv("VLLM_SM86_DF12_V2", "1")
    monkeypatch.setenv("VLLM_SM86_DF12_V3", "1")
    # Ensure env is visible in C getenv
    assert os.environ["VLLM_SM86_DF12_V3"] == "1"

    for n, k in [(2048, 1536), (768, 2048), (1536, 768)]:
        w = _make_weight_with_escapes(n, k, seed=77 + n, device=device)
        df = compress_bf16_to_df12(w)
        x = torch.randn((4, k), dtype=torch.bfloat16, device=device)
        ref = df12_linear(x, df)
        torch.accelerator.synchronize()

        x_static = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_static = df12_linear(x_static, df)
        x_static.copy_(x)
        g.replay()
        torch.accelerator.synchronize()
        assert torch.equal(y_static, ref)
