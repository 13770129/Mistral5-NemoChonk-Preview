# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exactness and CUDA-graph tests for SM86 DF12 V2 __ldcs 2-row GEMV."""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
    compress_bf16_to_df12,
    df12_dequant,
    df12_linear,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("n", "k"),
    [
        (768, 3072),  # 1-row/warp path (N < 1536)
        (1535, 3072),  # odd boundary below 1536
        (1537, 3072),  # odd boundary above 1536 (tests has1 == False tail row!)
        (3072, 1536),  # o_proj
        (3072, 768),  # latent up_proj
        (18528, 3072),  # fused GDP wqkv_gate + w_decay_beta
    ],
)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 9, 16])
def test_sm86_df12_v2_bit_exact_vs_legacy(
    monkeypatch: pytest.MonkeyPatch, n: int, k: int, m: int
) -> None:
    torch.manual_seed(n * 31 + k + m)
    device = torch.device("cuda:0")
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02
    # Inject sparse extreme outliers to exercise CSR escape accumulation on
    # both row0 and row1 (including the last odd row when n is odd).
    w[0, 17] = torch.tensor(128.0, dtype=torch.bfloat16, device=device)
    w[n - 1, k - 3] = torch.tensor(-64.0, dtype=torch.bfloat16, device=device)
    df12 = compress_bf16_to_df12(w)
    assert df12.exp_base >= 0

    deq = df12_dequant(df12)
    assert torch.equal(deq.view(torch.int16), w.view(torch.int16))

    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    monkeypatch.setenv("VLLM_SM86_DF12_V2", "0")
    ref = df12_linear(x, df12)
    monkeypatch.setenv("VLLM_SM86_DF12_V2", "1")
    got = df12_linear(x, df12)
    torch.accelerator.synchronize()
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm86_df12_v2_cuda_graph_capture_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(123)
    device = torch.device("cuda:0")
    w = torch.randn(18528, 3072, dtype=torch.bfloat16, device=device) * 0.02
    df12 = compress_bf16_to_df12(w)
    x = torch.randn(4, 3072, dtype=torch.bfloat16, device=device)

    monkeypatch.setenv("VLLM_SM86_DF12_V2", "1")
    ref = df12_linear(x, df12)

    out_buf = torch.empty_like(ref)
    for _ in range(3):
        out_buf.copy_(df12_linear(x, df12))
    torch.accelerator.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf.copy_(df12_linear(x, df12))
    out_buf.zero_()
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out_buf.view(torch.int16), ref.view(torch.int16))
