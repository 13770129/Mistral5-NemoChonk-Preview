# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused sm86 Gated DeltaProduct decode kernel for Mistral5."""

import torch

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _gdp_decode_fused_kernel(
    mixed_qkv,
    decay,
    beta_logits,
    a_log,
    dt_bias,
    output,
    ssm_state,
    state_indices,
    query_start_loc,
    num_accepted_tokens,
    lower_bound,
    scale,
    stride_mixed_tok,
    stride_decay_tok,
    stride_beta_tok,
    stride_out_tok,
    stride_state_slot,
    stride_indices_seq,
    stride_indices_tok,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    U: tl.constexpr,
    BV: tl.constexpr,
    IS_SPEC: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_h = tl.program_id(1)
    i_n = tl.program_id(2)

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    tok_start = tl.load(query_start_loc + i_n).to(tl.int64)
    tok_end = tl.load(query_start_loc + i_n + 1).to(tl.int64)
    if tok_end <= tok_start:
        return

    i_t = 0
    if IS_SPEC:
        i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    state_idx = tl.load(
        state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok
    ).to(tl.int64)
    if state_idx <= 0:
        return

    p_state = (
        ssm_state
        + state_idx * stride_state_slot
        + i_h * V * K
        + o_v[:, None] * K
        + o_k[None, :]
    )
    b_h = tl.zeros([BV, K], dtype=tl.float32)
    b_h += tl.load(p_state, mask=mask_h, other=0).to(tl.float32)

    a_log_val = tl.load(a_log + i_h).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_h).to(tl.float32)

    for tok in range(tok_start, tok_end):
        p_mixed = mixed_qkv + tok * stride_mixed_tok

        b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale

        x = tl.load(decay + tok * stride_decay_tok + i_h).to(tl.float32) + dt_bias_val
        sp = tl.where(x > 20.0, x, tldevice.log1p(tldevice.exp(x)))
        b_g = -tldevice.exp(a_log_val) * sp
        if HAS_LOWER_BOUND:
            b_g = tl.maximum(b_g, lower_bound)
        b_h *= tl.exp(b_g)

        for u in tl.static_range(U):
            b_k = tl.load(
                p_mixed + H * K + (i_h * U + u) * K + o_k,
                mask=mask_k,
                other=0,
            ).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_v = tl.load(
                p_mixed + H * K + H * U * K + (i_h * U + u) * V + o_v,
                mask=mask_v,
                other=0,
            ).to(tl.float32)
            b_beta = tldevice.div_rn(
                tl.full([], 1.0, tl.float32),
                1.0
                + tldevice.exp(
                    -tl.load(beta_logits + tok * stride_beta_tok + i_h * U + u).to(
                        tl.float32
                    )
                ),
            )
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= b_beta
            b_h += b_v[:, None] * b_k[None, :]

        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(
            output + tok * stride_out_tok + i_h * V + o_v,
            b_o.to(output.dtype.element_ty),
            mask=mask_v,
        )

        dst = tl.load(
            state_indices
            + i_n * stride_indices_seq
            + (tok - tok_start) * stride_indices_tok
        ).to(tl.int64)
        if dst > 0:
            p_store = (
                ssm_state
                + dst * stride_state_slot
                + i_h * V * K
                + o_v[:, None] * K
                + o_k[None, :]
            )
            tl.store(p_store, b_h.to(ssm_state.dtype.element_ty), mask=mask_h)


def gdp_decode_fused(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
) -> None:
    """Fused delta-rule decode over the batch's windows."""
    num_sequences = query_start_loc.numel() - 1
    num_heads = ssm_state.shape[1]
    key_dim = ssm_state.shape[3]
    value_dim = ssm_state.shape[2]
    num_householder = beta_logits.shape[2]
    bv = min(triton.next_power_of_2(value_dim), 32)
    grid = (triton.cdiv(value_dim, bv), num_heads, num_sequences)
    _gdp_decode_fused_kernel[grid](
        mixed_qkv=mixed_qkv,
        decay=decay,
        beta_logits=beta_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        output=output,
        ssm_state=ssm_state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=(
            num_accepted_tokens if num_accepted_tokens is not None else query_start_loc
        ),
        lower_bound=decay_lower_bound if decay_lower_bound is not None else 0.0,
        scale=key_dim**-0.5,
        stride_mixed_tok=mixed_qkv.stride(0),
        stride_decay_tok=decay.stride(0),
        stride_beta_tok=beta_logits.stride(0),
        stride_out_tok=output.stride(0),
        stride_state_slot=ssm_state.stride(0),
        stride_indices_seq=state_indices.stride(0),
        stride_indices_tok=state_indices.stride(1),
        H=num_heads,
        K=key_dim,
        V=value_dim,
        U=num_householder,
        BV=bv,
        IS_SPEC=num_accepted_tokens is not None,
        HAS_LOWER_BOUND=decay_lower_bound is not None,
        num_warps=1,
        num_stages=3,
    )
