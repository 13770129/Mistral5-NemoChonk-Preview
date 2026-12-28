# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SM86 draft-only INT4-g128 lm_head (W7-3B)."""

from __future__ import annotations

import torch

from vllm.models.mistral.mistral_large5.nvidia.sm86_int4_lm_head import (
    decode_ordered_i32_to_f32,
    dequantize_int4_g128,
    encode_f32_to_ordered_i32,
    int4_g128_linear,
    quantize_bf16_to_int4_g128,
)


def test_quantize_dequantize_roundtrip_accuracy_and_zero_rows() -> None:
    torch.manual_seed(13)
    w = torch.randn(256, 384, dtype=torch.bfloat16) * 0.05
    w[0].zero_()  # All-zero row must stay exact 0.0 (no NaN/Inf).
    w[1, :128] = 1e-6  # Tiny non-zero group must not underflow fp16 scale.

    q = quantize_bf16_to_int4_g128(w, chunk_rows=64)
    assert q.qweight.shape == (256, 48)
    assert q.scales.shape == (256, 3)
    assert q.scales.dtype == torch.float16
    assert q.nbytes == 256 * 48 * 4 + 256 * 3 * 2

    dq = dequantize_int4_g128(q)
    assert torch.isfinite(dq).all()
    assert (dq[0] == 0.0).all()
    # Cosine similarity of symmetric INT4-g128 on Gaussian weights > 0.992.
    cos = torch.nn.functional.cosine_similarity(
        w[2:].float().reshape(1, -1), dq[2:].reshape(1, -1)
    ).item()
    assert cos > 0.992, f"unexpectedly low INT4-g128 cosine sim: {cos:.5f}"


def test_int4_g128_linear_cpu_matches_dequant_and_prefix_slice() -> None:
    torch.manual_seed(42)
    w = torch.randn(31, 256, dtype=torch.bfloat16) * 0.1  # Odd N
    q = quantize_bf16_to_int4_g128(w)
    dq = dequantize_int4_g128(q)
    for m in (1, 2, 3, 4, 7, 9):
        x = torch.randn(m, 256, dtype=torch.bfloat16)
        out = int4_g128_linear(x, q)
        ref = (x.float() @ dq.T).to(torch.bfloat16)
        assert torch.equal(out, ref)
        # Prefix slice (n_rows < N)
        out_sub = int4_g128_linear(x, q, n_rows=17)
        assert torch.equal(out_sub, ref[:, :17])


def test_exact_nbytes_for_131072_x_3072_budget() -> None:
    # Verify exact 198.00 MiB VRAM formula without allocating 131K rows.
    n, k = 131072, 3072
    q_bytes = n * (k // 8) * 4
    s_bytes = n * (k // 128) * 2
    assert (q_bytes + s_bytes) == 198 * 1024 * 1024


def test_mtp_compute_logits_dispatches_draft_int4_and_soft_cap() -> None:
    import types

    from vllm.models.mistral.mistral_large5.nvidia.mtp import MistralLarge5MTP

    torch.manual_seed(99)
    w = torch.randn(64, 256, dtype=torch.bfloat16) * 0.1
    int4_w = quantize_bf16_to_int4_g128(w)
    x = torch.randn(2, 256, dtype=torch.bfloat16)

    mtp = object.__new__(MistralLarge5MTP)
    mtp.lm_head = types.SimpleNamespace(_draft_int4_weight=int4_w)
    mtp.draft_vocab_cap = 48
    mtp.logits_processor = types.SimpleNamespace(
        soft_cap=30.0, head_dtype=torch.bfloat16
    )

    out = mtp.compute_logits(x)
    ref = int4_g128_linear(x, int4_w, n_rows=48)
    ref = (30.0 * torch.tanh(ref / 30.0)).to(torch.bfloat16)
    assert out is not None and out.shape == (2, 48)
    assert torch.equal(out, ref)

    # With soft_cap set, compute_logits_with_row_max must NOT return raw row_max.
    out_sc, rm_sc = mtp.compute_logits_with_row_max(x)
    assert out_sc is not None and rm_sc is None
    assert torch.equal(out_sc, ref)

    # Without soft_cap, compute_logits_with_row_max returns fused ordered row_max.
    mtp.logits_processor.soft_cap = None
    out_no_sc, rm_ord = mtp.compute_logits_with_row_max(x)
    assert out_no_sc is not None and rm_ord is not None
    assert rm_ord.dtype == torch.int32 and rm_ord.shape == (2,)
    assert torch.equal(
        decode_ordered_i32_to_f32(rm_ord),
        out_no_sc.float().max(dim=-1).values,
    )


def test_ordered_i32_bijection_and_monotonicity() -> None:
    vals = torch.tensor(
        [
            float("-inf"),
            -3.3895314e38,  # most negative finite BF16
            -100.5,
            -1.0,
            -1e-6,
            -0.0,
            0.0,
            1e-6,
            1.0,
            100.5,
            3.3895314e38,
            float("inf"),
        ],
        dtype=torch.float32,
    )
    enc = encode_f32_to_ordered_i32(vals)
    # Strictly increasing in signed int32 across the entire float32 line.
    assert (enc[1:] > enc[:-1]).all()
    dec = decode_ordered_i32_to_f32(enc)
    assert torch.equal(dec.view(torch.int32), vals.view(torch.int32))
    # 0x80808080 memset sentinel is strictly below most negative finite BF16.
    sentinel = torch.tensor([-2139062144], dtype=torch.int32)
    assert sentinel.item() < enc[1].item()
    # NaN encodes above +inf so atomicMax propagates NaN.
    nan_enc = encode_f32_to_ordered_i32(torch.tensor([float("nan")]))
    assert nan_enc.item() > enc[-1].item()


def test_int4_g128_linear_return_row_max_ordered_cpu() -> None:
    torch.manual_seed(7)
    w = torch.randn(31, 256, dtype=torch.bfloat16) * 0.1
    q = quantize_bf16_to_int4_g128(w)
    for m in (1, 2, 4, 7):
        x = torch.randn(m, 256, dtype=torch.bfloat16)
        out, rm_ord = int4_g128_linear(x, q, return_row_max_ordered=True)
        assert rm_ord.dtype == torch.int32 and rm_ord.shape == (m,)
        assert torch.equal(
            decode_ordered_i32_to_f32(rm_ord),
            out.float().max(dim=-1).values,
        )
