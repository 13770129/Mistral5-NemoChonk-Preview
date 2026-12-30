# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exactness & parity tests for W10-18 MoE + Eager Decode Runner Fast-Path.

Runs exclusively on GPU 0 (<= 150 MiB VRAM; never touches GPU 1 / live Vault):
1. sm86_gemv_kernels.cu V3 (`v3_2wpr` fused routed prologue) across M=1..8,
   FP32/BF16 gates, odd N, CSR escapes, and CUDA graph replay.
2. fused_decode_input_prep vs expand_idx_mapping + prepare_pos_seq_lens +
   combine_sampled_and_draft_tokens (`torch.equal` on all 6 output tensors).
3. count_drafted_and_verified vs 6-op PyTorch baseline (`torch.equal`).
4. _exact_ze_verify_and_count_kernel vs _exact_ze_verify_kernel +
   get_num_sampled_and_rejected (`torch.equal` on sampled, num_sampled,
   num_rejected across decode + chunked prefill).
"""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import compress_bf16_to_df12
from vllm.models.mistral.mistral5.nvidia.sm86_gemv import (
    fused_routed_prologue_df12,
)
from vllm.v1.worker.gpu.input_batch import (
    combine_sampled_and_draft_tokens,
    count_drafted_and_verified,
    expand_idx_mapping,
    fused_decode_input_prep,
    get_num_sampled_and_rejected,
    prepare_pos_seq_lens,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _exact_ze_verify_and_count_kernel,
    _exact_ze_verify_kernel,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("gate_bf16", [False, True])
def test_sm86_gemv_v3_prologue_parity(
    m: int, gate_bf16: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(100 + m * 7 + int(gate_bf16))
    k, n_down, n_gate = 3072, 768, 512
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev, generator=gen)
    w_down = torch.randn((n_down, k), dtype=torch.bfloat16, device=dev, generator=gen)
    rows = torch.arange(0, n_down, 64, device=dev)
    w_down[rows, (rows * 5) % k] = torch.tensor(
        2048.0, dtype=torch.bfloat16, device=dev
    )
    df12_down = compress_bf16_to_df12(w_down)
    assert df12_down.exp_base >= 0
    w_gate = torch.randn(
        (n_gate, k),
        dtype=torch.bfloat16 if gate_bf16 else torch.float32,
        device=dev,
        generator=gen,
    )

    monkeypatch.setenv("VLLM_SM86_GEMV_V3", "0")
    d_v2, g_v2 = fused_routed_prologue_df12(x, df12_down, w_gate, gate_bf16)
    monkeypatch.setenv("VLLM_SM86_GEMV_V3", "1")
    d_v3, g_v3 = fused_routed_prologue_df12(x, df12_down, w_gate, gate_bf16)
    torch.accelerator.synchronize()

    torch.testing.assert_close(d_v3.float(), d_v2.float(), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(g_v3, g_v2, rtol=1e-4, atol=1e-3)


def test_sm86_gemv_v3_prologue_odd_n(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(202)
    m, k, n_down, n_gate = 4, 2048, 769, 513
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev, generator=gen)
    w_down = torch.randn((n_down, k), dtype=torch.bfloat16, device=dev, generator=gen)
    df12_down = compress_bf16_to_df12(w_down)
    w_gate = torch.randn((n_gate, k), dtype=torch.float32, device=dev, generator=gen)

    monkeypatch.setenv("VLLM_SM86_GEMV_V3", "0")
    d_v2, g_v2 = fused_routed_prologue_df12(x, df12_down, w_gate, False)
    monkeypatch.setenv("VLLM_SM86_GEMV_V3", "1")
    d_v3, g_v3 = fused_routed_prologue_df12(x, df12_down, w_gate, False)
    torch.accelerator.synchronize()

    torch.testing.assert_close(d_v3.float(), d_v2.float(), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(g_v3, g_v2, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("num_reqs", [1, 2, 4])
@pytest.mark.parametrize("num_spec", [3, 7])
def test_fused_decode_input_prep_bit_exact(num_reqs: int, num_spec: int) -> None:
    dev = torch.device("cuda:0")
    max_reqs = 16
    num_reqs_padded = 8
    lens = [min(num_spec + 1, 1 + (i % (num_spec + 1))) for i in range(num_reqs)]
    total_tokens = sum(lens)

    qsl_list = [0]
    for q in lens:
        qsl_list.append(qsl_list[-1] + q)
    while len(qsl_list) < num_reqs_padded + 1:
        qsl_list.append(total_tokens)
    query_start_loc = torch.tensor(qsl_list, dtype=torch.int32, device=dev)
    cu_num_logits = query_start_loc[: num_reqs + 1]
    idx_mapping = torch.tensor(
        [(i * 3 + 1) % max_reqs for i in range(num_reqs)],
        dtype=torch.int32,
        device=dev,
    )
    num_computed = torch.randint(5, 100, (max_reqs,), dtype=torch.int32, device=dev)
    prefill_len = torch.randint(1, 50, (max_reqs,), dtype=torch.int32, device=dev)
    # Include a boundary case where num_computed == prefill_len - 1.
    prefill_len[idx_mapping[0]] = num_computed[idx_mapping[0]] + 1
    last_sampled = torch.randint(10, 50000, (max_reqs,), dtype=torch.int32, device=dev)
    draft_tokens = torch.randint(
        10, 50000, (max_reqs, num_spec), dtype=torch.int32, device=dev
    )

    in_ids_ref = torch.full((64,), -7, dtype=torch.int32, device=dev)
    pos_ref = torch.full((64,), -3, dtype=torch.int64, device=dev)
    seq_ref = torch.full((num_reqs_padded,), -9, dtype=torch.int32, device=dev)
    exp_ref, lpos_ref = expand_idx_mapping(
        idx_mapping, total_tokens, cu_num_logits, num_spec + 1
    )
    prepare_pos_seq_lens(idx_mapping, query_start_loc, num_computed, pos_ref, seq_ref)
    lidx_ref = combine_sampled_and_draft_tokens(
        in_ids_ref,
        idx_mapping,
        last_sampled,
        query_start_loc,
        seq_ref,
        prefill_len,
        draft_tokens,
        cu_num_logits,
        total_tokens,
        1,
    )

    in_ids_f = torch.full((64,), -7, dtype=torch.int32, device=dev)
    pos_f = torch.full((64,), -3, dtype=torch.int64, device=dev)
    seq_f = torch.full((num_reqs_padded,), -9, dtype=torch.int32, device=dev)
    exp_f, lpos_f, lidx_f = fused_decode_input_prep(
        in_ids_f,
        pos_f,
        seq_f,
        idx_mapping,
        query_start_loc,
        num_computed,
        last_sampled,
        prefill_len,
        draft_tokens,
        total_tokens,
        num_spec + 1,
        1,
    )
    torch.accelerator.synchronize()

    assert torch.equal(exp_f, exp_ref)
    assert torch.equal(lpos_f, lpos_ref)
    assert torch.equal(pos_f, pos_ref)
    assert torch.equal(seq_f, seq_ref)
    assert torch.equal(in_ids_f, in_ids_ref)
    assert torch.equal(lidx_f, lidx_ref)
    assert torch.equal(
        lidx_f, torch.arange(total_tokens, dtype=torch.int64, device=dev)
    )


@pytest.mark.parametrize("num_reqs", [1, 4, 8])
@pytest.mark.parametrize("num_spec", [3, 7])
def test_count_drafted_and_verified_bit_exact(num_reqs: int, num_spec: int) -> None:
    dev = torch.device("cuda:0")
    max_reqs = 16
    draft_tokens = torch.randint(
        -1, 5, (max_reqs, num_spec), dtype=torch.int32, device=dev
    )
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=dev)
    q_lens = torch.randint(1, num_spec + 2, (num_reqs,), dtype=torch.int32, device=dev)
    cu_num_logits = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=dev),
            q_lens.cumsum(0).to(torch.int32),
        ]
    )

    dt_ref = draft_tokens[idx_mapping]
    d_ref = (dt_ref != -1).sum(dim=-1)
    v_ref = torch.minimum(cu_num_logits.diff() - 1, d_ref)

    d_f, v_f = count_drafted_and_verified(draft_tokens, idx_mapping, cu_num_logits, 1)
    torch.accelerator.synchronize()

    assert d_f.dtype == d_ref.dtype and v_f.dtype == v_ref.dtype
    assert torch.equal(d_f, d_ref)
    assert torch.equal(v_f, v_ref)


def test_exact_ze_verify_and_count_bit_exact() -> None:
    dev = torch.device("cuda:0")
    num_reqs, num_spec = 4, 3
    cu = torch.tensor([0, 4, 8, 9, 13], dtype=torch.int32, device=dev)
    m = int(cu[-1].item())
    draft_sampled = torch.tensor(
        [0, 10, 20, 30, 0, 40, 50, -1, 0, 0, 60, 70, 80],
        dtype=torch.int32,
        device=dev,
    )
    best_tok = torch.tensor(
        [10, 20, 99, 100, 40, 50, 51, 52, 77, 60, 70, 80, 81],
        dtype=torch.int64,
        device=dev,
    )
    best_val = torch.linspace(1.0, 2.0, m, dtype=torch.float32, device=dev)
    idx_mapping = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([20, 20, 5, 20], dtype=torch.int32, device=dev)
    # Req 2 (state idx 3) is chunked-prefilling (seq_len 5 < prefill_len 10).
    prefill_len = torch.tensor([10, 10, 10, 10], dtype=torch.int32, device=dev)

    s_ref = torch.full((num_reqs, num_spec + 1), -5, dtype=torch.int64, device=dev)
    ns_ref = torch.empty((num_reqs,), dtype=torch.int32, device=dev)
    _exact_ze_verify_kernel[(num_reqs,)](
        s_ref,
        s_ref.stride(0),
        ns_ref,
        draft_sampled,
        best_val.view(m, 1),
        1,
        best_tok.view(m, 1),
        1,
        cu,
        1,
        PADDED_VOCAB_NUM_BLOCKS=1,
    )
    ns_ref, nr_ref = get_num_sampled_and_rejected(
        ns_ref, seq_lens, cu, idx_mapping, prefill_len
    )

    s_f = torch.full((num_reqs, num_spec + 1), -5, dtype=torch.int64, device=dev)
    ns_f = torch.empty((num_reqs,), dtype=torch.int32, device=dev)
    nr_f = torch.empty((num_reqs,), dtype=torch.int32, device=dev)
    _exact_ze_verify_and_count_kernel[(num_reqs,)](
        s_f,
        s_f.stride(0),
        ns_f,
        nr_f,
        draft_sampled,
        best_val.view(m, 1),
        1,
        best_tok.view(m, 1),
        1,
        cu,
        seq_lens,
        idx_mapping,
        prefill_len,
        1,
        PADDED_VOCAB_NUM_BLOCKS=1,
        num_warps=1,
    )
    torch.accelerator.synchronize()

    assert torch.equal(s_f, s_ref)
    assert torch.equal(ns_f, ns_ref)
    assert torch.equal(nr_f, nr_ref)


def test_sm86_gemv_v3_prologue_high_exp_base_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exp_base == 241 + nibble-15 escape safety and CUDA graph replay."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(303)
    m, k, n_down, n_gate = 4, 2048, 256, 128
    # Build a real DF12Weight with contiguous exp_base == 240 (15 finite
    # exponents [240..254]) plus nibble-15 CSR escapes, then also verify the
    # extreme exp_base == 241 + nibble-15 edge (241 + 15 == 256 uint8 wrap
    # guarded by safe_n0 / safe_n1), scaling x down so outputs stay O(1).
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev, generator=gen) * 1e-35
    exps = torch.randint(
        240, 255, (n_down, k), dtype=torch.int32, device=dev, generator=gen
    )
    mant = torch.randint(
        0, 128, (n_down, k), dtype=torch.int32, device=dev, generator=gen
    )
    sign = torch.randint(
        0, 2, (n_down, k), dtype=torch.int32, device=dev, generator=gen
    )
    bits = ((sign << 15) | (exps << 7) | mant).to(torch.uint16)
    w_down = bits.view(torch.bfloat16)
    w_down[0, 0] = 0.0
    w_down[0, 1] = torch.tensor(1.0, dtype=torch.bfloat16, device=dev)
    w_down[1, 6] = torch.tensor(4.0, dtype=torch.bfloat16, device=dev)
    df12_down = compress_bf16_to_df12(w_down)
    assert df12_down.exp_base == 240, (
        f"expected exp_base==240, got {df12_down.exp_base}"
    )
    assert df12_down.esc_col_idx.numel() >= 3
    # Also exercise exp_base == 241 (max legal contiguous base) with nibble 15:
    # replace any nibble 14 with 13 so all non-escape exponents stay <= 254.
    n_lo = df12_down.exp_nib & 0x0F
    n_hi = (df12_down.exp_nib >> 4) & 0x0F
    n_lo = torch.where(n_lo == 14, torch.full_like(n_lo, 13), n_lo)
    n_hi = torch.where(n_hi == 14, torch.full_like(n_hi, 13), n_hi)
    df12_down.exp_nib = (n_lo | (n_hi << 4)).to(torch.uint8)
    df12_down.exp_base = 241
    w_gate = torch.randn((n_gate, k), dtype=torch.float32, device=dev, generator=gen)

    monkeypatch.setenv("VLLM_SM86_GEMV_V3", "0")
    d_v2, g_v2 = fused_routed_prologue_df12(x, df12_down, w_gate, False)
    monkeypatch.setenv("VLLM_SM86_GEMV_V3", "1")
    d_v3, g_v3 = fused_routed_prologue_df12(x, df12_down, w_gate, False)
    torch.accelerator.synchronize()
    assert torch.isfinite(d_v3).all() and torch.isfinite(g_v3).all()
    torch.testing.assert_close(d_v3.float(), d_v2.float(), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(g_v3, g_v2, rtol=1e-4, atol=1e-3)

    # CUDA graph capture + replay parity (bit-exact vs eager V3).
    x_buf = x.clone()
    # Warmup once on side stream before capture.
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        _ = fused_routed_prologue_df12(x_buf, df12_down, w_gate, False)
    s.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        d_cap, g_cap = fused_routed_prologue_df12(x_buf, df12_down, w_gate, False)
    x_new = torch.randn((m, k), dtype=torch.bfloat16, device=dev, generator=gen) * 1e-35
    x_buf.copy_(x_new)
    g.replay()
    torch.accelerator.synchronize()
    d_eager, g_eager = fused_routed_prologue_df12(x_new, df12_down, w_gate, False)
    torch.accelerator.synchronize()
    assert torch.equal(d_cap, d_eager)
    assert torch.equal(g_cap, g_eager)


def test_fused_decode_input_prep_zero_new_sampled() -> None:
    """Verify bit-exactness when num_new_sampled_tokens == 0."""
    dev = torch.device("cuda:0")
    max_reqs, num_reqs, num_spec = 8, 2, 4
    query_start_loc = torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32, device=dev)
    cu_num_logits = query_start_loc[: num_reqs + 1]
    idx_mapping = torch.tensor([1, 4], dtype=torch.int32, device=dev)
    num_computed = torch.tensor(
        [10, 12, 8, 9, 15, 7, 6, 5], dtype=torch.int32, device=dev
    )
    prefill_len = torch.tensor([4, 4, 4, 4, 4, 4, 4, 4], dtype=torch.int32, device=dev)
    last_sampled = torch.randint(10, 50000, (max_reqs,), dtype=torch.int32, device=dev)
    draft_tokens = torch.randint(
        10, 50000, (max_reqs, num_spec), dtype=torch.int32, device=dev
    )

    in_ref = torch.full((16,), -7, dtype=torch.int32, device=dev)
    pos_ref = torch.full((16,), -3, dtype=torch.int64, device=dev)
    seq_ref = torch.full((4,), -9, dtype=torch.int32, device=dev)
    exp_ref, lpos_ref = expand_idx_mapping(idx_mapping, 8, cu_num_logits, num_spec + 1)
    prepare_pos_seq_lens(idx_mapping, query_start_loc, num_computed, pos_ref, seq_ref)
    lidx_ref = combine_sampled_and_draft_tokens(
        in_ref, idx_mapping, last_sampled, query_start_loc, seq_ref, prefill_len,
        draft_tokens, cu_num_logits, 8, 0,
    )

    in_f = torch.full((16,), -7, dtype=torch.int32, device=dev)
    pos_f = torch.full((16,), -3, dtype=torch.int64, device=dev)
    seq_f = torch.full((4,), -9, dtype=torch.int32, device=dev)
    exp_f, lpos_f, lidx_f = fused_decode_input_prep(
        in_f, pos_f, seq_f, idx_mapping, query_start_loc, num_computed,
        last_sampled, prefill_len, draft_tokens, 8, num_spec + 1, 0,
    )
    torch.accelerator.synchronize()
    assert torch.equal(in_f, in_ref)
    assert torch.equal(pos_f, pos_ref)
    assert torch.equal(seq_f, seq_ref)
    assert torch.equal(exp_f, exp_ref)
    assert torch.equal(lpos_f, lpos_ref)
    assert torch.equal(lidx_f, lidx_ref)
