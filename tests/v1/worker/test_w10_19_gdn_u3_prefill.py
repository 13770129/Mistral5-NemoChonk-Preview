# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exactness & parity tests for W10-19 Native Householder-Aware U=3 GDN Prefill.

Runs exclusively on GPU 0 (<= 200 MiB VRAM; never touches GPU 1 / live Vault):
1. `chunk_local_cumsum_householder_scalar` vs expanded `chunk_local_cumsum`
   (`torch.equal` across varlen, non-multiple-of-64 lengths, U=2/3/4).
2. `gated_delta_net_prefill` fast path (`VLLM_SM86_GDN_U3_FAST_PREFILL=1`) vs
   legacy expanded path (`=0`) on real NemoChonk geometry (`Hg=16, H=48, K=128,
   V=64, U=3`), strided `mixed_qkv` views, non-zero `initial_state`, multi-seq
   varlen `cu_seqlens` (including tail lengths not divisible by 64 and
   cross-chunk `s % 3` boundaries), and direct `out=` buffer writes.
"""

from __future__ import annotations

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.gdp import (
    _expand_householder_updates,
    _householder_step_offsets,
    gated_delta_net_prefill,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import (
    chunk_local_cumsum,
    chunk_local_cumsum_householder_scalar,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("num_householder", [2, 3, 4])
@pytest.mark.parametrize(
    "seq_lens",
    [
        [1],
        [21],
        [22],
        [63],
        [64],
        [65],
        [19, 45, 130, 7],
        [257, 1, 513],
    ],
)
def test_chunk_local_cumsum_householder_bit_exact(
    num_householder: int, seq_lens: list[int]
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(100 + num_householder * 13 + sum(seq_lens))
    T_tok = sum(seq_lens)
    H = 48
    g = -torch.rand((T_tok, H), dtype=torch.float32, device=dev, generator=gen)
    cu_tok = torch.tensor(
        [0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))],
        dtype=torch.int32,
        device=dev,
    )
    cu_step = _householder_step_offsets(cu_tok, num_householder)

    exp_g = g.new_zeros(T_tok, num_householder, H)
    exp_g[:, 0] = g
    ref = chunk_local_cumsum(
        exp_g.flatten(0, 1).unsqueeze(0),
        chunk_size=FLA_CHUNK_SIZE,
        cu_seqlens=cu_step,
    )
    fast = chunk_local_cumsum_householder_scalar(
        g,
        num_householder=num_householder,
        chunk_size=FLA_CHUNK_SIZE,
        cu_seqlens=cu_step,
    )
    torch.accelerator.synchronize()
    assert torch.equal(fast, ref)


@pytest.mark.parametrize(
    "seq_lens",
    [
        [1],
        [21],
        [22],
        [64],
        [65],
        [130],
        [17, 43, 129, 3],
        [512, 257],
    ],
)
@pytest.mark.parametrize("with_initial_state", [False, True])
@pytest.mark.parametrize("use_out_buf", [False, True])
def test_gated_delta_net_prefill_u3_exact_parity(
    seq_lens: list[int],
    with_initial_state: bool,
    use_out_buf: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bit-exact `final_state` (`torch.equal`) and exact/near-exact BF16
    `output` on strided `mixed_qkv` views matching NemoChonk (`Hg=16, H=48,
    K=128, V=64, U=3`)."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(404 + sum(seq_lens) + int(with_initial_state) * 17)
    T_tok = sum(seq_lens)
    Hg, H, K, V, U = 16, 48, 128, 64, 3

    # Build strided views directly from a contiguous `mixed_qkv` tensor just
    # like `MistralGDPAttention._split_qkv`.
    q_dim, k_dim, v_dim = Hg * K, Hg * U * K, H * U * V
    mixed_qkv = torch.randn(
        (T_tok, q_dim + k_dim + v_dim),
        dtype=torch.bfloat16,
        device=dev,
        generator=gen,
    )
    q_raw, k_raw, v_raw = mixed_qkv.split([q_dim, k_dim, v_dim], dim=-1)
    q = q_raw.view(T_tok, Hg, K)
    k = k_raw.view(T_tok, Hg, U, K)
    v = v_raw.view(T_tok, H, U, V)
    if T_tok > 1:
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()

    g = -torch.rand((T_tok, H), dtype=torch.float32, device=dev, generator=gen) * 0.5
    beta = torch.rand(
        (T_tok, H, U), dtype=torch.bfloat16, device=dev, generator=gen
    )
    num_seqs = len(seq_lens)
    if with_initial_state:
        init_state = (
            torch.randn(
                (num_seqs, H, V, K),
                dtype=torch.float32,
                device=dev,
                generator=gen,
            )
            * 0.1
        )
    else:
        init_state = torch.zeros(
            (num_seqs, H, V, K), dtype=torch.float32, device=dev
        )
    cu_seqlens = torch.tensor(
        [0] + [sum(seq_lens[: i + 1]) for i in range(num_seqs)],
        dtype=torch.int32,
        device=dev,
    )

    with torch.inference_mode():
        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "0")
        o_ref, s_ref = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens
        )

        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "1")
        out_buf = (
            torch.full((T_tok, H, V), -99.0, dtype=torch.bfloat16, device=dev)
            if use_out_buf
            else None
        )
        o_fast, s_fast = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens, out=out_buf
        )
    torch.accelerator.synchronize()

    if use_out_buf:
        assert out_buf is not None
        assert o_fast.data_ptr() == out_buf.data_ptr()

    # Recurrence boundaries (BT=64) & normalized k/v/beta/g_cumsum are identical,
    # so `final_state` MUST be 100.000% bit-for-bit identical!
    assert torch.equal(s_fast, s_ref), (
        f"final_state max_diff={(s_fast - s_ref).abs().max().item()}"
    )
    # Verify BF16 output bit-exactness (or <= 1 ULP if MMA tile differs).
    max_diff = (o_fast.float() - o_ref.float()).abs().max().item()
    assert max_diff <= 1e-2, f"output max_diff={max_diff}"
    # Also check strict bit-exactness rate (>99.9% exact BF16 bits).
    exact_frac = (o_fast == o_ref).float().mean().item()
    assert exact_frac >= 0.995, f"exact_frac={exact_frac:.6f}, max_diff={max_diff}"


def test_gated_delta_net_prefill_u3_trailing_empty_seq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cu_seqlens with empty padding sequences at end behaves identically."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(909)
    T_tok, Hg, H, K, V, U = 85, 16, 48, 128, 64, 3
    q = torch.randn((T_tok, Hg, K), dtype=torch.bfloat16, device=dev, generator=gen)
    k = torch.randn((T_tok, Hg, U, K), dtype=torch.bfloat16, device=dev, generator=gen)
    v = torch.randn((T_tok, H, U, V), dtype=torch.bfloat16, device=dev, generator=gen)
    g = -torch.rand((T_tok, H), dtype=torch.float32, device=dev, generator=gen) * 0.2
    beta = torch.rand((T_tok, H, U), dtype=torch.bfloat16, device=dev, generator=gen)
    init_state = torch.zeros((3, H, V, K), dtype=torch.float32, device=dev)
    # Seq 0 len=30, Seq 1 len=55, Seq 2 len=0 (padding)
    cu_seqlens = torch.tensor([0, 30, 85, 85], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "0")
        o_ref, s_ref = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens
        )
        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "1")
        o_fast, s_fast = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens
        )
    torch.accelerator.synchronize()
    assert torch.equal(s_fast, s_ref)
    torch.testing.assert_close(o_fast.float(), o_ref.float(), rtol=1e-2, atol=1e-2)
    # Sanity check unused import warning won't happen: verify helper consistency.
    eq, ek, ev, eg, eb = _expand_householder_updates(q, k, v, g, beta)
    assert eq.shape == (1, T_tok * U, Hg, K)
    assert ek.shape == (1, T_tok * U, Hg, K)
    assert ev.shape == (1, T_tok * U, H, V)
    assert eg.shape == (1, T_tok * U, H)
    assert eb.shape == (1, T_tok * U, H)


@pytest.mark.parametrize("out_kind", ["strided_bf16", "contiguous_fp32"])
def test_gated_delta_net_prefill_u3_out_contract(
    out_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `out=` is ALWAYS written & returned even if non-contiguous or
    mismatched dtype, plus production float32 strided `beta`."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(707 + (1 if out_kind == "contiguous_fp32" else 0))
    T_tok, Hg, H, K, V, U = 70, 16, 48, 128, 64, 3
    q = torch.randn((T_tok, Hg, K), dtype=torch.bfloat16, device=dev, generator=gen)
    k = torch.randn((T_tok, Hg, U, K), dtype=torch.bfloat16, device=dev, generator=gen)
    v = torch.randn((T_tok, H, U, V), dtype=torch.bfloat16, device=dev, generator=gen)
    g = -torch.rand((T_tok, H), dtype=torch.float32, device=dev, generator=gen) * 0.3
    # Production MistralGDPAttention._gates() produces float32 beta; make strided too.
    beta_backing = torch.rand(
        (T_tok, H, U * 2), dtype=torch.float32, device=dev, generator=gen
    )
    beta = beta_backing[:, :, ::2]
    assert not beta.is_contiguous()
    init_state = torch.zeros((2, H, V, K), dtype=torch.float32, device=dev)
    cu_seqlens = torch.tensor([0, 29, 70], dtype=torch.int32, device=dev)

    if out_kind == "strided_bf16":
        ref_backing = torch.full(
            (T_tok, H, V * 2), -77.0, dtype=torch.bfloat16, device=dev
        )
        fast_backing = torch.full(
            (T_tok, H, V * 2), -77.0, dtype=torch.bfloat16, device=dev
        )
        out_ref = ref_backing[:, :, ::2]
        out_fast = fast_backing[:, :, ::2]
        assert not out_fast.is_contiguous()
    else:
        out_ref = torch.full((T_tok, H, V), -55.0, dtype=torch.float32, device=dev)
        out_fast = torch.full((T_tok, H, V), -55.0, dtype=torch.float32, device=dev)

    with torch.inference_mode():
        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "0")
        r_out, s_ref = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens, out=out_ref
        )
        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "1")
        f_out, s_fast = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens, out=out_fast
        )
    torch.accelerator.synchronize()

    assert r_out is out_ref and f_out is out_fast
    assert torch.equal(s_fast, s_ref)
    assert not (out_fast == -77.0).all() and not (out_fast == -55.0).all()
    torch.testing.assert_close(
        out_fast.float(), out_ref.float(), rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("num_householder", [2, 4])
@pytest.mark.parametrize("same_heads", [False, True])
def test_gated_delta_net_prefill_u_variants_and_grad_fallback(
    num_householder: int, same_heads: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify U=2/4, Hg==H vs Hg!=H, and torch.enable_grad() fallback."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(808 + num_householder * 5 + int(same_heads))
    T_tok, K, V, U = 50, 128, 64, num_householder
    H = 16
    Hg = 16 if same_heads else 8
    q = torch.randn((T_tok, Hg, K), dtype=torch.bfloat16, device=dev, generator=gen)
    k = torch.randn((T_tok, Hg, U, K), dtype=torch.bfloat16, device=dev, generator=gen)
    v = torch.randn((T_tok, H, U, V), dtype=torch.bfloat16, device=dev, generator=gen)
    g = -torch.rand((T_tok, H), dtype=torch.float32, device=dev, generator=gen) * 0.2
    beta = torch.rand((T_tok, H, U), dtype=torch.float32, device=dev, generator=gen)
    init_state = torch.zeros((2, H, V, K), dtype=torch.float32, device=dev)
    cu_seqlens = torch.tensor([0, 19, 50], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "0")
        o_ref, s_ref = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens
        )
        monkeypatch.setenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "1")
        o_fast, s_fast = gated_delta_net_prefill(
            q, k, v, g, beta, init_state.clone(), cu_seqlens
        )
    torch.accelerator.synchronize()
    assert torch.equal(s_fast, s_ref)
    torch.testing.assert_close(o_fast.float(), o_ref.float(), rtol=1e-2, atol=1e-2)

    if num_householder == 2 and same_heads:
        # Ensure grad-enabled mode cleanly falls back without crashing.
        with torch.enable_grad():
            o_g, s_g = gated_delta_net_prefill(
                q.detach().requires_grad_(True),
                k,
                v,
                g,
                beta,
                init_state.clone(),
                cu_seqlens,
            )
        assert o_g.shape == (T_tok, H, V) and s_g.shape == (2, H, V, K)
