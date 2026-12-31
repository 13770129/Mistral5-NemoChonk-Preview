# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 unit tests for W10-42 BF16 Tensor Core INT4-g128 draft lm_head."""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
    decode_ordered_i32_to_f32,
    dequantize_int4_g128,
    int4_g128_linear,
    quantize_bf16_to_int4_g128,
)


def _need_cuda0() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 7, 8, 9, 10])
@pytest.mark.parametrize("n", [1, 17, 63, 64, 65, 1025, 4096])
@pytest.mark.parametrize("k", [128, 256, 384, 3072])
def test_w10_42_int4_tc_gemm_accuracy_rowmax_and_rollback(
    monkeypatch: pytest.MonkeyPatch, m: int, n: int, k: int
) -> None:
    _need_cuda0()
    torch.manual_seed(1000 + m * 13 + n * 7 + k)
    dev = torch.device("cuda:0")
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.05
    if n >= 2:
        w_bf16[0].zero_()
    iw = quantize_bf16_to_int4_g128(w_bf16)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=dev)

    w_deq = dequantize_int4_g128(iw)
    ref = (x.float() @ w_deq.T).to(torch.bfloat16)

    monkeypatch.setenv("VLLM_SM86_INT4_TC_GEMM", "1")
    out_tc = int4_g128_linear(x, iw)
    out_tc_rm, rm_ord = int4_g128_linear(x, iw, return_row_max_ordered=True)
    assert isinstance(out_tc, torch.Tensor)
    assert out_tc.shape == (m, n)
    assert torch.equal(out_tc, out_tc_rm)
    assert torch.allclose(out_tc.float(), ref.float(), atol=2e-2, rtol=1e-2)
    # Row max must be 100% bit-exact with out_tc.float().max(dim=-1).
    assert torch.equal(
        decode_ordered_i32_to_f32(rm_ord),
        out_tc_rm.float().max(dim=-1).values,
    )

    # Verify rollback knob VLLM_SM86_INT4_TC_GEMM=0 matches within 1 BF16 ULP.
    monkeypatch.setenv("VLLM_SM86_INT4_TC_GEMM", "0")
    out_fb, rm_fb = int4_g128_linear(x, iw, return_row_max_ordered=True)
    assert torch.allclose(out_tc.float(), out_fb.float(), atol=2e-2, rtol=1e-2)
    assert torch.equal(
        decode_ordered_i32_to_f32(rm_fb),
        out_fb.float().max(dim=-1).values,
    )
    if m == 1:
        assert torch.equal(out_tc, out_fb)


def test_w10_42_int4_tc_gemm_cudagraph_capture_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _need_cuda0()
    monkeypatch.setenv("VLLM_SM86_INT4_TC_GEMM", "1")
    torch.manual_seed(77)
    dev = torch.device("cuda:0")
    m, n, k = 4, 4097, 3072
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.05
    iw = quantize_bf16_to_int4_g128(w_bf16)
    x_buf = torch.randn(m, k, dtype=torch.bfloat16, device=dev)

    # Warmup
    out_ref, rm_ref = int4_g128_linear(x_buf, iw, return_row_max_ordered=True)
    torch.accelerator.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g, rm_g = int4_g128_linear(x_buf, iw, return_row_max_ordered=True)
    for _ in range(5):
        out_g.zero_()
        rm_g.zero_()
        g.replay()
    torch.accelerator.synchronize()

    assert torch.equal(out_g, out_ref)
    assert torch.equal(rm_g, rm_ref)
    assert torch.equal(
        decode_ordered_i32_to_f32(rm_g),
        out_g.float().max(dim=-1).values,
    )
