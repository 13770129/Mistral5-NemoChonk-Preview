# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral's Gated DeltaNet layer.

It covers one delta-rule update per token (GDN) and several Householder updates
per token (Gated DeltaProduct, `linear_num_householder > 1`): the linear-attention
mixer of Mistral 5 and of native trunks whose ragged_attention has GDP layers.
KDA is in `mistral_kda_linear_attn`."""

import functools
import inspect
import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig
from vllm.config.model import ModelDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
    is_available as is_ll_bf16_gemm_available,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_prefill_checkpoint_alignment,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.mistral.mistral5.nvidia.gdp_decode_prep import (
    MAX_NUM_LOGITS,
    gdn_decode_prep,
)
from vllm.models.mistral.mistral5.nvidia.gdp_log_decay import (
    bounded_log_decay,
)
from vllm.models.mistral.mistral5.nvidia.layer_major_prefill import (
    is_layer_major_prefill_enabled,
    layer_major_chunk_size,
)
from vllm.models.mistral.mistral5.nvidia.sm86_gdp_fused import (
    gdp_decode_fused,
)
from vllm.models.mistral.mistral5.nvidia.sp_residual import call_row_parallel
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.chunk_o import (
    chunk_fwd_o_householder,
)
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import (
    chunk_local_cumsum_householder_scalar,
)
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    _LAYER_NORM_FWD_KERNEL,
)
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    async_tensor_h2d,
    current_stream,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

# Largest decode batch whose decay/beta projection runs on ll_bf16_gemm rather
# than cuBLAS (split-K wins up to 32 rows for Mistral 5's K >= 2048 shapes).
LL_BF16_DISPATCH_MAX_TOKENS = 32

# Optional GPU-only kernels: CPU-only environments may lack cuDNN's frontend or
# FlashInfer.
try:
    from cudnn.linear_attention.ops import gdp as cudnn_gdp
    from cudnn.linear_attention.ops.common import (
        execute_graph,
        get_handle,
    )
except ImportError:
    _HAS_CUDNN_GDP = False
else:
    _HAS_CUDNN_GDP = True
try:
    from flashinfer.cake_gdp import (
        cake_gated_delta_product_mtp,
        is_cake_gdp_supported,
    )
except ImportError:
    _HAS_CAKE_GDP = False
    _CAKE_HAS_DECAY_LOWER_BOUND = False
else:
    _HAS_CAKE_GDP = True
    # Released FlashInfer cannot clamp the log decay in-kernel; layers with a
    # decay lower bound then run FLA's recurrent kernel instead.
    _CAKE_HAS_DECAY_LOWER_BOUND = (
        "decay_lower_bound"
        in inspect.signature(cake_gated_delta_product_mtp).parameters
    )


def _expand_householder_updates(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lay out each token's Householder updates as consecutive steps of the gated
    delta rule, in the kernels' [1, steps, heads, dim] layout.

    Only the first step applies the token's decay: the others get a zero
    log-decay, which is what the native model's -inf decay logits become after
    softplus. Only the last step reads the state with q.
    """
    num_tokens, _, num_householder, _ = k.shape
    expanded_q = q.new_zeros(num_tokens, num_householder, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(num_tokens, num_householder, g.shape[1])
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


@tensor_cache
def _householder_step_offsets(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    """Step offsets of the sequences once their tokens are expanded into
    num_householder steps.
    """
    return cu_seqlens * num_householder


def _sm86_gdn_u3_fast_prefill_enabled() -> bool:
    return os.getenv("VLLM_SM86_GDN_U3_FAST_PREFILL", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


@triton.jit(do_not_specialize=["T"])
def _gdn_householder_l2norm_qk_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    T,
    q_st,
    q_sh,
    k_st,
    k_sh,
    k_su,
    eps,
    Hg: tl.constexpr,
    U: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BT_TOK: tl.constexpr,
):
    """Single-pass strided read of `q` `[T, Hg, K]` and `k` `[T, Hg, U, K]`
    with exact `rsqrt(sum(x^2) + eps)` L2-norm, writing contiguous unexpanded
    `q_out` `[1, T, Hg, K]` and expanded `k_out` `[1, T*U, Hg, K]`."""
    pid_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    o_t = pid_t * BT_TOK + tl.arange(0, BT_TOK)
    m_t = o_t < T
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    mask = m_t[:, None] & m_k[None, :]

    pq = q_ptr + o_t[:, None] * q_st + i_h * q_sh + o_k[None, :]
    xq = tl.load(pq, mask=mask, other=0.0).to(tl.float32)
    sq = tl.sum(tl.where(m_t[:, None], xq * xq, 0.0), axis=1)[:, None]
    rq = tl.rsqrt(sq + eps)
    pq_out = q_out_ptr + (o_t[:, None] * Hg + i_h) * K + o_k[None, :]
    tl.store(pq_out, xq * rq, mask=mask)

    for u in tl.static_range(U):
        pk = k_ptr + o_t[:, None] * k_st + i_h * k_sh + u * k_su + o_k[None, :]
        xk = tl.load(pk, mask=mask, other=0.0).to(tl.float32)
        sk = tl.sum(tl.where(m_t[:, None], xk * xk, 0.0), axis=1)[:, None]
        rk = tl.rsqrt(sk + eps)
        pk_out = k_out_ptr + ((o_t[:, None] * U + u) * Hg + i_h) * K + o_k[None, :]
        tl.store(pk_out, xk * rk, mask=mask)


@triton.jit(do_not_specialize=["T"])
def _gdn_householder_pack_v_beta_kernel(
    v_ptr,
    b_ptr,
    v_out_ptr,
    b_out_ptr,
    T,
    v_st,
    v_sh,
    v_su,
    b_st,
    b_sh,
    b_su,
    H: tl.constexpr,
    U: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT_TOK: tl.constexpr,
):
    """Single-pass strided pack of `v` `[T, H, U, V]` and `beta` `[T, H, U]`
    into contiguous `[1, T*U, H, V]` and `[1, T*U, H]`."""
    pid_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    o_t = pid_t * BT_TOK + tl.arange(0, BT_TOK)
    m_t = o_t < T
    o_v = tl.arange(0, BV)
    m_v = o_v < V
    mask_v = m_t[:, None] & m_v[None, :]

    for u in tl.static_range(U):
        pv = v_ptr + o_t[:, None] * v_st + i_h * v_sh + u * v_su + o_v[None, :]
        xv = tl.load(pv, mask=mask_v, other=0.0)
        pv_out = v_out_ptr + ((o_t[:, None] * U + u) * H + i_h) * V + o_v[None, :]
        tl.store(pv_out, xv, mask=mask_v)

        pb = b_ptr + o_t * b_st + i_h * b_sh + u * b_su
        xb = tl.load(pb, mask=m_t, other=0.0)
        pb_out = b_out_ptr + (o_t * U + u) * H + i_h
        tl.store(pb_out, xb, mask=m_t)


@torch.compiler.disable
def _gated_delta_net_prefill_householder_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native Householder-aware FLA prefill (W10-19):
    - Eliminates `expanded_q` and `expanded_g` (66.7% zeros at U=3)
    - Fuses strided Q/K L2-norm + K transpose and V/beta transpose
    - Computes only `s % U == U - 1` query rows in `chunk_fwd_o_householder`
      (`BQ=32` vs `BT=64`) directly into unexpanded `out` `[T, H, V]`
    - Preserves `BT=64` recurrence boundaries so `h`, `v_new`, `final_state`
      are bit-identical to the legacy expanded path."""
    with torch.accelerator.device_index(q.device.index):
        num_tokens, Hg, K = q.shape
        num_householder = k.shape[2]
        H, V = v.shape[1], v.shape[3]
        T_step = num_tokens * num_householder

        q_norm = torch.empty((1, num_tokens, Hg, K), device=q.device, dtype=q.dtype)
        k_norm = torch.empty((1, T_step, Hg, K), device=k.device, dtype=k.dtype)
        BK = triton.next_power_of_2(K)
        BT_TOK = 8
        _gdn_householder_l2norm_qk_kernel[(triton.cdiv(num_tokens, BT_TOK), Hg)](
            q,
            k,
            q_norm,
            k_norm,
            T=num_tokens,
            q_st=q.stride(0),
            q_sh=q.stride(1),
            k_st=k.stride(0),
            k_sh=k.stride(1),
            k_su=k.stride(2),
            eps=1e-6,
            Hg=Hg,
            U=num_householder,
            K=K,
            BK=BK,
            BT_TOK=BT_TOK,
            num_warps=4,
        )

        v_exp = torch.empty((1, T_step, H, V), device=v.device, dtype=v.dtype)
        beta_exp = torch.empty((1, T_step, H), device=beta.device, dtype=beta.dtype)
        BV = triton.next_power_of_2(V)
        _gdn_householder_pack_v_beta_kernel[(triton.cdiv(num_tokens, BT_TOK), H)](
            v,
            beta,
            v_exp,
            beta_exp,
            T=num_tokens,
            v_st=v.stride(0),
            v_sh=v.stride(1),
            v_su=v.stride(2),
            b_st=beta.stride(0),
            b_sh=beta.stride(1),
            b_su=beta.stride(2),
            H=H,
            U=num_householder,
            V=V,
            BV=BV,
            BT_TOK=BT_TOK,
            num_warps=4,
        )

        step_cu_seqlens = _householder_step_offsets(cu_seqlens, num_householder)
        chunk_indices = prepare_chunk_indices(step_cu_seqlens, FLA_CHUNK_SIZE)
        chunk_offsets = prepare_chunk_offsets(step_cu_seqlens, FLA_CHUNK_SIZE)

        g_cumsum = chunk_local_cumsum_householder_scalar(
            g,
            num_householder=num_householder,
            chunk_size=FLA_CHUNK_SIZE,
            cu_seqlens=step_cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )
        A = chunk_scaled_dot_kkt_fwd(
            k=k_norm,
            beta=beta_exp,
            g=g_cumsum,
            cu_seqlens=step_cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )
        A = solve_tril(
            A=A,
            cu_seqlens=step_cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k_norm.dtype,
        )
        w, u = recompute_w_u_fwd(
            k=k_norm,
            v=v_exp,
            beta=beta_exp,
            A=A,
            g_cumsum=g_cumsum,
            cu_seqlens=step_cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k_norm,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=initial_state.contiguous(),
            output_final_state=True,
            cu_seqlens=step_cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        assert final_state is not None, "GDN kernel did not return its final state"
        core_out = (
            out
            if (
                out is not None
                and out.is_contiguous()
                and out.dtype == q.dtype
                and out.device == q.device
                and out.shape == (num_tokens, H, V)
            )
            else None
        )
        o = chunk_fwd_o_householder(
            q=q_norm,
            k=k_norm,
            v=v_new,
            h=h,
            num_householder=num_householder,
            g=g_cumsum,
            scale=K**-0.5,
            cu_seqlens=step_cu_seqlens,
            chunk_indices=chunk_indices,
            core_attn_out=core_out,
        )
        if out is not None and core_out is None:
            out.copy_(o[0])
            return out, final_state
        return o[0], final_state


def gated_delta_net_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated DeltaNet over packed sequences: each token applies its decay, then
    its num_householder delta-rule updates, then reads the state with q.

    Runs each token's updates as consecutive steps of the vendored chunked gated
    delta rule kernel, on devices without `gated_delta_net_prefill_cudnn_in_pool`.

    Args:
        q: [tokens, heads, key_dim].
        k: [tokens, heads, num_householder, key_dim].
        v: [tokens, value_heads, num_householder, value_dim].
        g: [tokens, value_heads] log decays, in float32.
        beta: [tokens, value_heads, num_householder] update strengths.
        initial_state: [sequences, value_heads, value_dim, key_dim].
        cu_seqlens: [sequences + 1] token offsets of the sequences.
        out: optional contiguous `[tokens, value_heads, value_dim]` output buffer.

    Returns:
        The outputs, [tokens, value_heads, value_dim], and the final states,
        [sequences, value_heads, value_dim, key_dim] in float32.

    """
    num_householder = k.shape[2]
    if (
        _sm86_gdn_u3_fast_prefill_enabled()
        and not torch.is_grad_enabled()
        and num_householder >= 2
        and q.shape[0] > 0
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and g.is_cuda
        and beta.is_cuda
        and initial_state.is_cuda
        and cu_seqlens.is_cuda
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and q.shape[-1] <= 256
        and triton.next_power_of_2(v.shape[-1]) <= 512
    ):
        return _gated_delta_net_prefill_householder_fast(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            out=out,
        )
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    output, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=True,
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    res = output[0].unflatten(0, (-1, num_householder))[:, -1]
    if out is not None:
        out.copy_(res)
        return out, final_state
    return res, final_state


@tensor_cache
def _fresh_state_rows(
    state_indices: torch.Tensor, has_initial_state: torch.Tensor
) -> torch.Tensor:
    """The pool rows of the sequences without a cached state, as int64 for
    `index_fill_`. The others point at the null block, row 0, which no request
    owns. Cached: the layers of a step share their metadata tensors."""
    return torch.where(has_initial_state, 0, state_indices).long()


@tensor_cache
def _contiguous_state_indices(state_indices: torch.Tensor) -> torch.Tensor:
    """`state_indices` with the stride-1 layout cuDNN needs. With a draft model the
    GDN metadata gives column 0 of a block table with `num_spec + 1` columns, a
    strided view. Cached: the layers of a step share their metadata tensors."""
    return state_indices.contiguous()


@tensor_cache
def _gdn_prefill_chunk_plan(
    prefill_starts: torch.Tensor,
    prefill_starts_cpu: torch.Tensor,
    prefill_indices: torch.Tensor,
) -> list[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Split each prefill sequence at multiples of FLA_CHUNK_SIZE and pack the
    pieces greedily into calls of at most `layer_major_chunk_size()` tokens.
    Cached: the layers of a step share their metadata tensors."""
    chunk_size = max(
        FLA_CHUNK_SIZE,
        layer_major_chunk_size() // FLA_CHUNK_SIZE * FLA_CHUNK_SIZE,
    )
    offsets = prefill_starts_cpu.tolist()
    pieces: list[tuple[int, int, int]] = []
    for seq_idx, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for piece_start in range(start, end, chunk_size):
            pieces.append((seq_idx, piece_start, min(piece_start + chunk_size, end)))

    calls: list[list[tuple[int, int, int]]] = []
    call_pieces: list[tuple[int, int, int]] = []
    call_tokens = 0
    for seq_idx, start, end in pieces:
        if call_pieces and call_tokens + end - start > chunk_size:
            calls.append(call_pieces)
            call_pieces = []
            call_tokens = 0
        call_pieces.append((seq_idx, start, end))
        call_tokens += end - start
    if call_pieces:
        calls.append(call_pieces)

    plan: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
    for call_pieces in calls:
        seq_idxs: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        cu_seqlens = [0]
        for seq_idx, start, end in call_pieces:
            seq_idxs.append(seq_idx)
            starts.append(start)
            ends.append(end)
            cu_seqlens.append(cu_seqlens[-1] + end - start)
        device = prefill_indices.device
        plan.append(
            (
                starts[0],
                ends[-1],
                torch.tensor(cu_seqlens, dtype=prefill_starts.dtype, device=device),
                prefill_indices.index_select(
                    0,
                    torch.tensor(seq_idxs, dtype=prefill_indices.dtype, device=device),
                ),
            )
        )
    return plan


# cuDNN graphs of `gated_delta_net_prefill_cudnn_in_pool` with their tensors and
# workspace size, keyed by the tensor layouts that select them.
_GDP_IN_POOL_GRAPHS: dict[tuple, tuple] = {}


def gated_delta_net_prefill_cudnn_in_pool(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    state_checkpoints: torch.Tensor | None = None,
) -> torch.Tensor:
    """`gated_delta_net_prefill` in cuDNN's native Gated DeltaProduct kernel (the
    Frost engine of nvidia-cudnn-frontend), which applies a token's updates
    without expanding them into steps. Frost runs on SM100, SM103 and SM107 only.

    It reads the raw projections and the states in the pool: cuDNN computes the
    log decays and update strengths in-kernel, and sequence `i` starts from and
    leaves its state in row `state_indices[i]` of `ssm_state`. The caller zeroes
    the rows of sequences without a cached state. cuDNN's in-kernel log decays
    have no lower bound: with one, it reads those of `bounded_log_decay`.

    Skips the host work of cuDNN's torch.library op, of `run_gdp_fwd` (argument
    checks, cache key) and of `make_execution_resources` (stream lookups and
    context managers): the first call of a shape goes through `run_gdp_fwd`, which
    builds the graph, and the graph it added to cuDNN's cache is then executed
    directly. A graph another caller built first is not found, and those calls
    stay on `run_gdp_fwd`.

    Args:
        q: [tokens, heads, key_dim].
        k: [tokens, heads, num_householder, key_dim].
        v: [tokens, value_heads, num_householder, value_dim].
        decay: [tokens, value_heads] decay logits.
        beta_logits: [tokens, value_heads, num_householder] update logits.
        a_log: [value_heads] log decay base parameter.
        dt_bias: [value_heads] decay bias parameter.
        lower_bound: optional minimum log decay clamp.
        ssm_state: [pool_rows, value_heads, value_dim, key_dim] state pool.
        state_indices: [sequences] int32 pool rows.
        cu_seqlens: [sequences + 1] token offsets of the sequences.
        out: contiguous [tokens, value_heads, value_dim] buffer that cuDNN
            writes the outputs to.
        checkpoint_every_n_tokens: if set, cuDNN also writes each sequence's
            states every that many tokens to `state_checkpoints`, laid out as
            `cudnn_checkpoint_rows` reads.
        state_checkpoints: [tokens // checkpoint_every_n_tokens + sequences,
            value_heads, value_dim, key_dim] buffer in `ssm_state`'s dtype.

    Returns:
        The outputs, [tokens, value_heads, value_dim]: `out` if given.

    """
    state_indices = _contiguous_state_indices(state_indices)
    # The kernel takes the updates token-major: [tokens, updates, heads, dim].
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    # [tokens, updates, value_heads]: the kernel needs a stride-1 head dim.
    # Cast to FP32 before cuDNN's in-kernel sigmoid: cuDNN rounds beta to
    # `beta_logits`'s dtype, so BF16 snaps beta > 0.998 to 1.0.
    beta_logits = beta_logits.transpose(1, 2).float().contiguous()
    if beta_logits.data_ptr() % 16 != 0:
        beta_logits = beta_logits.clone(memory_format=torch.contiguous_format)
    in_kernel_decay = lower_bound is None
    if lower_bound is not None:
        decay = bounded_log_decay(a_log, decay, dt_bias, lower_bound)
    elif decay.data_ptr() % 16 != 0:
        # cuDNN requires 16-byte-aligned gate pointers; an odd decode-token
        # offset into an unpadded w_decay_beta projection (e.g. N=20 bf16 =
        # 40 B/row) leaves data_ptr() % 16 == 8. Use clone() rather than
        # contiguous(), which is a no-op for 1-token prefills.
        decay = decay.clone(memory_format=torch.contiguous_format)
    gate_a_log = a_log if in_kernel_decay else None
    gate_dt_bias = dt_bias if in_kernel_decay else None
    if checkpoint_every_n_tokens:
        assert state_checkpoints is not None
        assert state_checkpoints.shape[0] == (
            q.shape[0] // checkpoint_every_n_tokens + cu_seqlens.shape[0] - 1
        ), (tuple(state_checkpoints.shape), q.shape[0], cu_seqlens.shape[0])
    key = (
        q.shape,
        q.stride(),
        k.shape,
        k.stride(),
        v.stride(),
        beta_logits.stride(),
        decay.stride(),
        decay.dtype,
        state_indices.dtype,
        cu_seqlens.shape,
        cu_seqlens.dtype,
        ssm_state.shape,
        ssm_state.stride(),
        ssm_state.dtype,
        in_kernel_decay,
        a_log.dtype,
        dt_bias.dtype,
        q.device,
        checkpoint_every_n_tokens,
    )
    graph_and_tensors = _GDP_IN_POOL_GRAPHS.get(key)
    if graph_and_tensors is None:
        known = set(cudnn_gdp.fprop_cache)
        fwd = cudnn_gdp.run_gdp_fwd(
            q,
            k,
            v,
            decay,
            beta_logits,
            cu_seqlens,
            k.shape[1],
            scale=q.shape[-1] ** -0.5,
            initial_state=ssm_state,
            final_state_out=ssm_state,
            state_indices=state_indices,
            a_log=gate_a_log,
            dt_bias=gate_dt_bias,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            # cuDNN's name for computing the log decays from the logits.
            safe_gate=in_kernel_decay,
            # cuDNN counts the expanded updates, `k.shape[1]` per token.
            checkpoint_every_n_tokens=checkpoint_every_n_tokens * k.shape[1],
            checkpoint_dtype=ssm_state.dtype if checkpoint_every_n_tokens else None,
        )
        if checkpoint_every_n_tokens:
            assert state_checkpoints is not None
            state_checkpoints.copy_(fwd[2])
        output = fwd[0]
        built = set(cudnn_gdp.fprop_cache) - known
        if len(built) == 1:
            graph, tensors = cudnn_gdp.fprop_cache[built.pop()]
            workspace_size = max(graph.get_workspace_size(), 1)
            _GDP_IN_POOL_GRAPHS[key] = graph, tensors, workspace_size
        if out is None:
            return output
        return out.copy_(output)
    graph, tensors, workspace_size = graph_and_tensors
    output = q.new_empty(q.shape[0], v.shape[-2], v.shape[-1]) if out is None else out
    variant_pack = {
        tensors["q"]: q,
        tensors["k"]: k,
        tensors["v"]: v,
        tensors["g"]: decay,
        tensors["beta"]: beta_logits,
        tensors["cu"]: cu_seqlens,
        tensors["O"]: output,
        tensors["state0"]: ssm_state,
        tensors["state_indices"]: state_indices,
        tensors["fs"]: ssm_state,
    }
    if in_kernel_decay:
        variant_pack[tensors["a_log"]] = a_log
        variant_pack[tensors["dt_bias"]] = dt_bias
    if checkpoint_every_n_tokens:
        assert state_checkpoints is not None
        variant_pack[tensors["state_checkpoints"]] = state_checkpoints
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=q.device)
    handle = get_handle(q.device, current_stream())
    execute_graph(graph, variant_pack, workspace, handle)
    return output


def cudnn_checkpoint_rows(
    offsets: list[int], query_lens: list[int], every_n_tokens: int
) -> list[int]:
    """Each checkpoint row's state among those cuDNN's prefill emits every
    `every_n_tokens` tokens: sequence `b` emits `cdiv(query_lens[b],
    every_n_tokens)` states, those after 0, `every_n_tokens`, ... of its tokens.

    Args:
        offsets: Checkpoint offset into each checkpoint row's query, a multiple
            of `every_n_tokens`, 0 for none. The last `len(query_lens)` rows are
            the prefill's.
        query_lens: Query length of each sequence the prefill runs.
        every_n_tokens: Token stride between emitted cuDNN state checkpoints.

    """
    first = len(offsets) - len(query_lens)
    rows = [0] * len(offsets)
    start = 0
    for i, query_len in enumerate(query_lens):
        offset = offsets[first + i]
        if offset:
            assert offset % every_n_tokens == 0 and offset < query_len
            rows[first + i] = start + offset // every_n_tokens
        start += cdiv(query_len, every_n_tokens)
    return rows


def new_state_checkpoints(
    ssm_state: torch.Tensor, num_tokens: int, num_sequences: int, every_n_tokens: int
) -> torch.Tensor | None:
    """The buffer of the states that `gated_delta_net_prefill_cudnn_in_pool`
    emits every `every_n_tokens` of `num_tokens` tokens, in `ssm_state`'s row
    shape and dtype; None without checkpoints."""
    if not every_n_tokens:
        return None
    return ssm_state.new_empty(
        num_tokens // every_n_tokens + num_sequences, *ssm_state.shape[1:]
    )


def gdp_prefill_checkpoint_alignment(
    vllm_config: VllmConfig, prefills_in_cudnn: bool
) -> int | None:
    """The token alignment of the align-mode prefix-cache checkpoints that the
    layer's prefill emits, or None to leave the scheduler splitting prefills at
    them. It is also the stride of the states the prefill emits: one chunk, as
    cuDNN's stride must be a whole number of its 64-update chunks for any
    Householder count.

    It is not `get_mamba_prefill_checkpoint_grid`'s Mamba block: checkpoints sit
    on hash-block boundaries, which the chunk divides. A checkpoint off this
    grid is not taken, and the scheduler splits that prefill as before."""
    if not vllm_config.cache_config.enable_prefix_caching or not prefills_in_cudnn:
        return None
    return FLA_CHUNK_SIZE


def gated_delta_net_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """`gated_delta_net_prefill` for windows of tokens whose states live in
    `ssm_state` [slots, value_heads, value_dim, key_dim]. Updates those states in
    place and returns the outputs.

    For bfloat16 states, and for float32 states that
    `gated_delta_net_decode_fp32_state` doesn't support.

    Args:
        q: [tokens, heads, key_dim] queries.
        k: [tokens, heads, num_householder, key_dim] keys.
        v: [tokens, value_heads, num_householder, value_dim] values.
        g: [tokens, value_heads] log decays.
        beta: [tokens, value_heads, num_householder] update strengths.
        ssm_state: [slots, value_heads, value_dim, key_dim] recurrent states.
        state_indices: [sequences, window]: token `t` of a sequence stores its
            state in column `t`.
        query_start_loc: [sequences + 1] token offsets; a window may hold fewer
            tokens than `window`.
        num_accepted_tokens: [sequences]: each sequence starts from column
            `num_accepted_tokens - 1`, the state after the previous step's last
            accepted token. None starts from column 0.

    """
    num_householder = k.shape[2]
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    # The recurrent kernel stores the state after every step, at the step's index:
    # repeat each token's slot over its Householder steps so that the slot ends
    # with the state after the token's last update.
    output, _ = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=query_start_loc * num_householder,
        ssm_state_indices=state_indices.repeat_interleave(num_householder, dim=1),
        # In steps: the last Householder step of the last accepted token.
        num_accepted_tokens=(
            None
            if num_accepted_tokens is None
            else num_accepted_tokens * num_householder
        ),
        use_qk_l2norm_in_kernel=True,
    )
    return output[0].unflatten(0, (-1, num_householder))[:, -1]


def cake_window_slots(
    state_indices: torch.Tensor, num_accepted_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cake's snapshot slots and read slots of [windows, width] `state_indices`."""
    snapshot_slots = state_indices.to(torch.int32).masked_fill(
        state_indices == NULL_BLOCK_ID, -1
    )
    last_accepted = num_accepted_tokens.long()[:, None] - 1
    return snapshot_slots, snapshot_slots.gather(1, last_accepted)[:, 0]


_GroupWindowSlots = tuple[
    torch.Tensor, torch.Tensor, int, tuple[torch.Tensor, torch.Tensor]
]
_WINDOW_SLOTS: tuple[object, list[_GroupWindowSlots]] | None = None


def group_window_slots(
    metadata: GDNAttentionMetadata,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `cake_window_slots` once per KV-cache group per forward."""
    global _WINDOW_SLOTS
    context = get_forward_context()
    if _WINDOW_SLOTS is None or _WINDOW_SLOTS[0] is not context:
        _WINDOW_SLOTS = (context, [])
    group_indices = metadata.spec_state_indices_tensor
    accepted = metadata.num_accepted_tokens
    assert group_indices is not None and accepted is not None, (
        f"Speculative windows need slots and accepted counts, got {group_indices=} "
        f"{accepted=}"
    )
    num_windows = state_indices.shape[0]
    for key_indices, key_accepted, key_windows, slots in _WINDOW_SLOTS[1]:
        if (
            key_indices is group_indices
            and key_accepted is accepted
            and key_windows == num_windows
        ):
            return slots
    slots = cake_window_slots(state_indices, num_accepted_tokens)
    _WINDOW_SLOTS[1].append((group_indices, accepted, num_windows, slots))
    return slots


def gated_delta_net_decode_fp32_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
    window_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """`gated_delta_net_decode` over a float32 `ssm_state`, in FlashInfer's Cake
    Gated DeltaProduct kernel, which applies each token's updates without
    expanding them into steps and computes the log decay (as `compute_log_decay`
    does, lower bound included) and the beta sigmoid itself, in float32.

    Args:
        q: [tokens, heads, key_dim].
        k: [tokens, heads, num_householder, key_dim].
        v: [tokens, heads, num_householder, value_dim]: the kernel needs as many
            value heads as query/key heads.
        decay: [tokens, heads] decay logits, as for `compute_log_decay`.
        beta_logits: [tokens, heads, num_householder] pre-sigmoid strengths.
        a_log: [heads] log decay base parameter.
        dt_bias: [heads] decay bias parameter.
        decay_lower_bound: optional minimum log decay clamp.
        ssm_state: [slots, heads, value_dim, key_dim] float32 recurrent states.
        state_indices: [sequences, window] state pool slots; NULL_BLOCK_ID and
            negative slots are skipped.
        num_accepted_tokens: [sequences] accepted token counts per window, or None.
        output: [tokens, heads, value_dim], written in place.
        window_slots: optional precomputed (snapshot_slots, read_slots) from
            `group_window_slots`, skipping the per-call `cake_window_slots`.

    """
    num_tokens, num_heads, key_dim = q.shape
    num_householder, value_dim = v.shape[2], v.shape[3]
    batch, width = state_indices.shape
    assert num_tokens == batch * width, (
        f"Expected full windows, got {num_tokens=} for {batch=} and {width=}"
    )
    if width == 1:
        # Decodes update their slot in place, without snapshots.
        read_slots, snapshot_slots = state_indices[:, 0], None
    elif window_slots is not None:
        snapshot_slots, read_slots = window_slots
    else:
        assert num_accepted_tokens is not None, "Windows need their accepted counts"
        snapshot_slots, read_slots = cake_window_slots(
            state_indices, num_accepted_tokens
        )
    # Cake needs a stride-1 head dim: `gdn_decode_prep`'s update-major betas have
    # one, the projection's head-major ones need a copy.
    beta_updates = beta_logits.transpose(1, 2)
    if beta_updates.stride(-1) != 1:
        beta_updates = beta_updates.contiguous()
    cake_gated_delta_product_mtp(
        # The kernel takes [windows, tokens, (updates,) heads, dim] views.
        q.reshape(batch, width, num_heads, key_dim),
        k.transpose(1, 2).reshape(batch, width, num_householder, num_heads, key_dim),
        v.transpose(1, 2).reshape(batch, width, num_householder, num_heads, value_dim),
        ssm_state,
        read_slots,
        a_log,
        decay.reshape(batch, width, num_heads),
        dt_bias,
        beta_updates.reshape(batch, width, num_householder, num_heads),
        ssm_state_indices=snapshot_slots,
        disable_state_update=False,
        output=output.view(batch, width, num_heads, value_dim),
        **(
            {}
            if decay_lower_bound is None
            else {"decay_lower_bound": decay_lower_bound}
        ),
    )


_WARMED_UP_PREFILLS: set[tuple[object, ...]] = set()
"""The (layer dimensions and dtypes, sequences, sequence length) prefills that a
profile run already ran in this process."""


_CHECKPOINT_ROWS: tuple[MambaPrefillCheckpointMetadata, torch.Tensor] | None = None
"""The last batch's checkpoint metadata and its `cudnn_checkpoint_rows`, shared
by the layers of the batch."""


def _warmup_prefill_shapes(
    num_tokens: int, max_sequences: int
) -> list[tuple[int, int]]:
    """The (sequences, sequence length) batches that reach every kernel scheme of
    cuDNN's prefill within `num_tokens` tokens: powers of two of sequences, each
    with powers of four of tokens or all the tokens they can share."""
    shapes = []
    num_sequences = 1
    while num_sequences <= min(max_sequences, num_tokens):
        max_length = num_tokens // num_sequences
        lengths = {max_length}
        length = 1
        while length < max_length:
            lengths.add(length)
            length *= 4
        shapes += [(num_sequences, length) for length in sorted(lengths)]
        num_sequences *= 2
    return shapes


def compute_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias)
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


class MistralGDPAttention(GatedDeltaNetAttention):
    """Gated DeltaNet with Householder products (Gated DeltaProduct)."""

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str, reduce_results: bool = True
    ) -> None:
        config = vllm_config.model_config.hf_text_config
        super().__init__(config, vllm_config, prefix)
        self.config = config
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs

        tp_size = get_tensor_model_parallel_world_size()
        self.local_k_heads = self.num_k_heads // tp_size
        self.local_v_heads = self.num_v_heads // tp_size
        self.prefills_in_cudnn = (
            _HAS_CUDNN_GDP and current_platform.is_device_capability_family(100)
        )
        # Decodes are windows of one token, speculative ones of 1 + num_spec,
        # verified with a state slot per token as vLLM's other linear-attention
        # mixers do. FLA's recurrent kernel runs the widths Cake doesn't.
        self.cake_windows = {
            width
            for width in {1, 1 + self.num_spec}
            if self._cake_supports_windows(width)
        }
        self.vllm_config = vllm_config
        self._checkpoint_alignment = gdp_prefill_checkpoint_alignment(
            vllm_config, self.prefills_in_cudnn
        )
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_kernel_size - 1
        )
        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim
        hidden_size = config.hidden_size

        # q, k, v and the output gate read the same input, and so do the decay and
        # beta logits: one GEMM per group quantizes and reads the input once.
        self.wqkv_gate = MergedColumnParallelLinear(
            hidden_size,
            [self.q_dim, self.k_dim, self.v_dim, self.output_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wqkv_gate",
        )
        # Per-head decay/beta projections stay BF16: a few dozen outputs per rank
        # are below quantized GEMM minimums (MXFP8 needs N >= 128) and too small
        # to gain from quantization.
        self.w_decay_beta = MergedColumnParallelLinear(
            hidden_size,
            [self.num_v_heads, self.num_v_heads * self.num_householder],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.w_decay_beta",
        )
        # Small batches take ll_bf16_gemm through a custom op, as the
        # MoE router does, with GateLinear's platform and batch-invariance gates.
        self.ll_bf16_decay_beta = (
            LL_BF16_DISPATCH_MAX_TOKENS > 0
            and not envs.VLLM_BATCH_INVARIANT
            and current_platform.is_cuda()
            and (
                current_platform.is_device_capability((9, 0))
                or current_platform.is_device_capability_family(100)
            )
            and is_ll_bf16_gemm_available()
            and self.w_decay_beta.weight.dtype == torch.bfloat16
            and hidden_size % 8 == 0
        )
        self.o_proj = RowParallelLinear(
            self.output_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=None,
            prefix=f"{prefix}.o_proj",
        )

        # The checkpoint's q_conv1d, k_conv1d and v_conv1d, stacked like the q, k
        # and v that the convolution runs over.
        self.conv1d = MergedColumnParallelLinear(
            self.conv_kernel_size,
            [self.q_dim, self.k_dim, self.v_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.conv1d",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=torch.float32)
        )
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        self.o_norm = RMSNormGated(
            self.output_dim // tp_size,
            eps=config.rms_norm_eps,
            group_size=self.head_v_dim,
            norm_before_gate=False,
            activation="silu",
        )
        set_weight_attrs(
            self.o_norm.weight, {"weight_loader": sharded_weight_loader(0)}
        )
        self._use_sm86_o_norm = (
            current_platform.is_cuda()
            and self.o_norm.enabled()
            and self.o_norm.group_size == 64
            and self.o_norm.activation in ("silu", "swish")
            and self.o_norm.bias is None
        )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        if vllm_config.kernel_config.enable_jit_warmup:
            self._register_jit_warmup(vllm_config)

    def _register_jit_warmup(self, vllm_config: VllmConfig) -> None:
        """Warm `o_norm`'s Triton keys for every prefill size: the profile run
        and the decode captures leave them to compile on the first requests."""
        _LAYER_NORM_FWD_KERNEL.register_warmup(
            max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            # o_norm runs over [tokens, local_v_heads * head_v_dim] rows: one
            # group of head_v_dim per local value head.
            rows_per_token=1,
            groups_per_row=self.local_v_heads,
            group_size=self.head_v_dim,
            x_dtype=vllm_config.model_config.dtype,
            weight_dtype=self.o_norm.weight.dtype,
            device=vllm_config.device_config.device,
            norm_before_gate=False,
            is_rms_norm=True,
            activation="silu",
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return self._checkpoint_alignment

    @functools.cached_property
    def _exports_checkpoints(self) -> bool:
        # Known only once every layer is built: the scheduler takes the
        # checkpoints only if every Mamba layer can export them.
        exports = (
            self._checkpoint_alignment is not None
            and get_mamba_prefill_checkpoint_alignment(self.vllm_config) is not None
        )
        if exports:
            logger.info_once(
                "GDP prefill emits align-mode checkpoints on a %d-token grid",
                FLA_CHUNK_SIZE,
            )
        return exports

    def _checkpoint_rows(
        self, checkpoint: MambaPrefillCheckpointMetadata, num_prefills: int
    ) -> torch.Tensor:
        """`cudnn_checkpoint_rows` on the device, copied once per batch."""
        global _CHECKPOINT_ROWS
        if _CHECKPOINT_ROWS is None or _CHECKPOINT_ROWS[0] is not checkpoint:
            assert checkpoint.offsets is not None
            assert checkpoint.query_lens is not None
            rows = cudnn_checkpoint_rows(
                checkpoint.offsets,
                checkpoint.query_lens[-num_prefills:],
                FLA_CHUNK_SIZE,
            )
            _CHECKPOINT_ROWS = (
                checkpoint,
                async_tensor_h2d(
                    rows, checkpoint.checkpoint_offsets.device, torch.int64
                ),
            )
        return _CHECKPOINT_ROWS[1]

    @classmethod
    def state_shape(
        cls, config: PreTrainedConfig, tp_size: int, num_spec: int
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        """Per-rank shapes of a Gated DeltaNet layer's convolution and recurrent
        states. The convolution runs over q and the num_householder keys and values
        of each token, and keeps `num_spec` more inputs so that a speculative step
        can roll back to its accepted prefix."""
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = key_dim + config.linear_num_householder * (key_dim + value_dim)
        conv_len = config.linear_conv_kernel_dim - 1 + num_spec
        if is_conv_state_dim_first():
            conv_shape = (conv_dim // tp_size, conv_len)
        else:
            conv_shape = (conv_len, conv_dim // tp_size)
        recurrent_shape = (
            config.linear_num_value_heads // tp_size,
            config.linear_value_head_dim,
            config.linear_key_head_dim,
        )
        return conv_shape, recurrent_shape

    @classmethod
    def state_dtype(
        cls, model_dtype: ModelDType | torch.dtype, cache_config: CacheConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        """The convolution state in the cache dtype; the recurrent state in float32
        unless mamba_ssm_cache_dtype says otherwise, as the trainer keeps it."""
        ssm_cache_dtype = cache_config.mamba_ssm_cache_dtype
        conv_dtype, ssm_dtype = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            model_dtype,
            cache_config.mamba_cache_dtype,
            "float32" if ssm_cache_dtype == "auto" else ssm_cache_dtype,
        )
        return conv_dtype, ssm_dtype

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.state_shape(self.config, self.tp_size, self.num_spec)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self.state_dtype(self.model_config.dtype, self.cache_config)

    def _cake_supports_windows(self, num_tokens: int) -> bool:
        """Whether `gated_delta_net_decode_fp32_state` runs this layer's windows of
        `num_tokens` tokens: Cake keeps float32 states only and supports 128-dim
        keys, 64-dim values and as many value heads as query/key heads."""
        _, ssm_dtype = self.get_state_dtype()
        return (
            _HAS_CAKE_GDP
            and (self.decay_lower_bound is None or _CAKE_HAS_DECAY_LOWER_BOUND)
            and current_platform.is_cuda()
            and ssm_dtype == torch.float32
            and self.head_k_dim == 128
            and self.head_v_dim == 64
            and self.local_k_heads == self.local_v_heads
            and is_cake_gdp_supported(
                torch.device("cuda", torch.accelerator.current_device_index()),
                self.num_householder,
                num_tokens,
            )
        )

    def _gates(
        self, decay: torch.Tensor, beta_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The log decays and update strengths of the FLA and cuDNN kernels."""
        g = compute_log_decay(self.A_log, decay, self.dt_bias, self.decay_lower_bound)
        # In float32 as in training: in bf16, any beta above ~0.998 rounds to 1.
        return g, beta_logits.float().sigmoid()

    def _use_fused_sm86_gdp(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        output: torch.Tensor,
        kv_out: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> bool:
        """Whether `gdp_decode_fused` runs this decode batch."""
        if os.environ.get("VLLM_SM86_FUSED_GDP", "0").lower() not in (
            "1",
            "true",
            "yes",
        ):
            return False
        if kv_out is not None:
            return False
        if not current_platform.is_device_capability((8, 6)):
            return False
        if not 1 <= mixed_qkv.shape[0] <= 8:
            return False
        if self.local_k_heads != self.local_v_heads:
            return False
        if self.head_k_dim != 128 or self.head_v_dim != 64:
            return False
        if self.num_householder != 3:
            return False
        if self.decay_lower_bound is not None and not isinstance(
            self.decay_lower_bound, float
        ):
            return False
        if mixed_qkv.stride(-1) != 1:
            return False
        if decay.stride(-1) != 1:
            return False
        if (
            beta_logits.stride(-1) != 1
            or beta_logits.stride(-2) != self.num_householder
        ):
            return False
        if output.stride(-1) != 1:
            return False
        ssm_state = self.kv_cache[1]
        if (
            ssm_state.ndim != 4
            or ssm_state.shape[1] != self.local_v_heads
            or ssm_state.shape[2] != self.head_v_dim
            or ssm_state.shape[3] != self.head_k_dim
            or ssm_state.dtype != torch.float32
        ):
            return False
        if state_indices.ndim != 2:
            return False
        if query_start_loc.numel() != state_indices.shape[0] + 1:
            return False
        if mixed_qkv.dtype not in (torch.bfloat16, torch.float16):
            return False
        return output.dtype in (torch.bfloat16, torch.float16)

    def _split_qkv(
        self, mixed_qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Views of the per-head q, k and v of the batch's tokens."""
        num_tokens = mixed_qkv.shape[0]
        q, k, v = mixed_qkv.split(
            [
                self.q_dim // self.tp_size,
                self.k_dim // self.tp_size,
                self.v_dim // self.tp_size,
            ],
            dim=-1,
        )
        return (
            q.view(num_tokens, self.local_k_heads, self.head_k_dim),
            k.view(
                num_tokens, self.local_k_heads, self.num_householder, self.head_k_dim
            ),
            v.view(
                num_tokens, self.local_v_heads, self.num_householder, self.head_v_dim
            ),
        )

    def _beta_logits(self, beta: torch.Tensor) -> torch.Tensor:
        """The projection's [tokens, heads * householder] beta logits as
        [tokens, heads, householder]."""
        return beta.unflatten(-1, (self.local_v_heads, self.num_householder))

    def _warm_up_ll_bf16_decay_beta(self) -> None:
        """Compile `w_decay_beta`'s ll_bf16 kernels in the profile run, not on
        first use. kernel_warmup warms only GateLinear's fp32-output shapes; this
        GEMM outputs bf16. Only split-K shapes (K >= 2048, as in Mistral 5) are warmed:
        dot-product shapes compile a kernel per M, which would add boot time for
        small test models, so they compile on first use."""
        if not self.ll_bf16_decay_beta:
            return
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
            ll_bf16_gemm_c1_pdl_kernel,
            ll_bf16_gemm_kernel,
        )

        weight = self.w_decay_beta.weight
        assert isinstance(weight, torch.Tensor)
        n, k = weight.shape
        if ll_bf16_gemm_kernel.dispatch(M=17, K=k, N=n).backend != "splitk":
            return
        # ll_bf16_gemm runs M = 1 on its own kernel instance.
        ll_bf16_gemm_c1_pdl_kernel.warmup(
            shapes=((k, n),), m_values=(1,), output_dtype=torch.bfloat16
        )
        ll_bf16_gemm_kernel.warmup(
            shapes=((k, n),),
            m_values=range(2, LL_BF16_DISPATCH_MAX_TOKENS + 1),
            output_dtype=torch.bfloat16,
        )

    def _warm_up_prefill(
        self, mixed_qkv: torch.Tensor, decay: torch.Tensor, beta: torch.Tensor
    ) -> None:
        """Run cuDNN's prefill over the profile run's tokens, split into batches
        of `_warmup_prefill_shapes`. The FLA prefill needs no warmup.

        cuDNN compiles a kernel per scheme that it picks from a batch's shape. The
        first prefill of a process with few long sequences ("chain") and the first
        with many sequences ("split") take 5-7 s each, which would otherwise stall
        the first requests. The kernels are shared by layers of the same
        dimensions, so only the first such layer runs the batches. The runs also
        put the prefill's memory in the profile.

        cuDNN's graphs, about 1 ms to build per (tokens, sequences), are not
        warmed up: they are keyed by the number of rows of the state pool, which
        is allocated after the profile run.

        The q, k and v are views of `mixed_qkv` as in `_forward_core`: the strides
        are part of cuDNN's graph.
        """
        if not self.prefills_in_cudnn:
            return
        num_tokens = mixed_qkv.shape[0]
        _, state_dtype = self.get_state_dtype()
        layer_key = (
            self.local_k_heads,
            self.local_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.num_householder,
            mixed_qkv.dtype,
            state_dtype,
        )
        # A prefill that emits checkpoints runs other kernels.
        strides = (0, FLA_CHUNK_SIZE) if self._exports_checkpoints else (0,)
        shapes = [
            (*shape, every_n_tokens)
            for shape in _warmup_prefill_shapes(num_tokens, self.max_num_seqs)
            for every_n_tokens in strides
            if (layer_key, *shape, every_n_tokens) not in _WARMED_UP_PREFILLS
        ]
        if not shapes:
            return
        q, k, v = self._split_qkv(mixed_qkv)
        beta_logits = self._beta_logits(beta)
        for num_sequences, length, every_n_tokens in shapes:
            tokens = slice(0, num_sequences * length)
            ssm_state = q.new_zeros(
                num_sequences,
                self.local_v_heads,
                self.head_v_dim,
                self.head_k_dim,
                dtype=state_dtype,
            )
            gated_delta_net_prefill_cudnn_in_pool(
                q[tokens],
                k[tokens],
                v[tokens],
                decay[tokens],
                beta_logits[tokens],
                self.A_log,
                self.dt_bias,
                self.decay_lower_bound,
                ssm_state,
                torch.arange(num_sequences, dtype=torch.int32, device=q.device),
                torch.arange(
                    0,
                    num_sequences * length + 1,
                    length,
                    dtype=torch.int32,
                    device=q.device,
                ),
                checkpoint_every_n_tokens=every_n_tokens,
                state_checkpoints=new_state_checkpoints(
                    ssm_state, num_sequences * length, num_sequences, every_n_tokens
                ),
            )
            _WARMED_UP_PREFILLS.add((layer_key, num_sequences, length, every_n_tokens))

    def _metadata(self) -> GDNAttentionMetadata | None:
        metadata_map = get_forward_context().attn_metadata
        if metadata_map is None:
            return None
        assert isinstance(metadata_map, dict)
        # FlashInfer autotuning runs the model without metadata for this layer.
        if self.prefix not in metadata_map:
            return None
        metadata = metadata_map[self.prefix]
        assert isinstance(metadata, GDNAttentionMetadata), (
            f"Expected GDN metadata for {self.prefix}, got {type(metadata)}"
        )
        return metadata

    def _use_fused_decode_prep(
        self, metadata: GDNAttentionMetadata | None = None
    ) -> bool:
        """True for pure decode or spec-verify batches eligible for
        `gdn_decode_prep`. Piecewise CUDA graphs stay unfused because they
        capture `mistral_gdn_decay_beta` while running `mistral_gdn_attention`
        eagerly."""
        if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return False
        metadata = self._metadata() if metadata is None else metadata
        if (
            metadata is None
            or metadata.num_prefills
            or bool(metadata.num_spec_decodes) != bool(self.num_spec)
            or not (metadata.num_decodes or metadata.num_spec_decodes)
        ):
            return False
        return (
            self.conv_kernel_size == 4
            and (1 + self.num_spec) in self.cake_windows
            and self.local_v_heads * (1 + self.num_householder) <= MAX_NUM_LOGITS
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
            and not envs.VLLM_BATCH_INVARIANT
        )

    def _decay_beta(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._use_fused_decode_prep():
            return hidden_states.new_empty(
                hidden_states.shape[0],
                self.local_v_heads * (1 + self.num_householder),
            )
        if (
            self.ll_bf16_decay_beta
            and hidden_states.dtype == torch.bfloat16
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
        ):
            weight = self.w_decay_beta.weight
            assert isinstance(weight, torch.Tensor), (
                f"Expected an unquantized decay/beta weight, got {type(weight)}"
            )
            return _ll_bf16_linear(hidden_states, weight, LL_BF16_DISPATCH_MAX_TOKENS)
        decay_beta, _ = self.w_decay_beta(hidden_states)
        return decay_beta

    def _forward_fused_decodes(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if metadata.num_spec_decodes:
            num_seqs = metadata.num_spec_decodes
            num_tokens = metadata.num_spec_decode_tokens
            state_indices = metadata.spec_state_indices_tensor
            query_start_loc = metadata.spec_query_start_loc
            num_accepted = metadata.num_accepted_tokens
            assert (
                state_indices is not None
                and query_start_loc is not None
                and num_accepted is not None
            ), "Speculative windows need their slots, offsets and accepted counts"
            state_indices = state_indices[:num_seqs]
            conv_slots = state_indices[:, 0]
            query_start_loc = query_start_loc[: num_seqs + 1]
            num_accepted = num_accepted[:num_seqs]
            conv_qsl: torch.Tensor | None = query_start_loc
        else:
            num_seqs = num_tokens = metadata.num_decodes
            slots = metadata.non_spec_state_indices_tensor
            query_start_loc = metadata.non_spec_query_start_loc
            assert slots is not None and query_start_loc is not None, (
                "Decodes need their slots and offsets"
            )
            conv_slots = slots[:num_seqs]
            state_indices = conv_slots[:, None]
            query_start_loc = query_start_loc[: num_seqs + 1]
            num_accepted = conv_qsl = None

        mixed_qkv = mixed_qkv[:num_tokens]
        conv_state, conv_weight = self._conv_state_and_weight()
        weight = self.w_decay_beta.weight
        assert isinstance(weight, torch.Tensor), (
            f"Expected an unquantized decay/beta weight, got {type(weight)}"
        )
        kv_out = window_slots = None
        if (
            num_accepted is not None
            and state_indices.shape[1] in self.cake_windows
            and num_tokens == state_indices.numel()
        ):
            k_out = mixed_qkv.new_empty(
                num_tokens, self.num_householder, self.local_k_heads, self.head_k_dim
            )
            v_out = mixed_qkv.new_empty(
                num_tokens, self.num_householder, self.local_v_heads, self.head_v_dim
            )
            kv_out = (k_out, v_out)
            window_slots = group_window_slots(metadata, state_indices, num_accepted)
        decay, beta_logits = gdn_decode_prep(
            mixed_qkv,
            conv_state,
            conv_weight,
            conv_slots,
            hidden_states,
            weight,
            self.local_v_heads,
            self.num_householder,
            NULL_BLOCK_ID,
            query_start_loc=conv_qsl,
            num_accepted_tokens=num_accepted,
            kv_out=kv_out,
        )
        self._decode(
            mixed_qkv,
            decay,
            beta_logits,
            state_indices,
            query_start_loc,
            num_accepted,
            output[:num_tokens],
            kv_out,
            window_slots,
        )

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Write the delta-rule output of the batch's tokens to `output` and
        zero any unwritten CUDA-graph padding rows."""
        if get_forward_context().attn_metadata is None:
            self._warm_up_ll_bf16_decay_beta()
            self._warm_up_prefill(mixed_qkv, decay, beta)
            output.zero_()
            return
        metadata = self._metadata()
        if metadata is None:
            output.zero_()
            return

        num_tokens = metadata.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_tokens]
        core_output = output[:num_tokens].unflatten(
            -1, (self.local_v_heads, self.head_v_dim)
        )
        num_written = (
            metadata.num_prefill_tokens
            + metadata.num_decode_tokens
            + metadata.num_spec_decode_tokens
        )
        if self._use_fused_decode_prep(metadata):
            self._forward_fused_decodes(metadata, mixed_qkv, hidden_states, core_output)
        else:
            decay, beta = decay[:num_tokens], beta[:num_tokens]
            has_non_spec = bool(metadata.num_prefills or metadata.num_decodes)
            if not metadata.num_spec_decodes:
                if has_non_spec:
                    self._forward_non_spec(
                        metadata, mixed_qkv, decay, beta, core_output
                    )
            else:
                # Without other tokens, the windows lead and any rest is
                # CUDA-graph padding.
                spec_rows = (
                    metadata.spec_token_indx
                    if has_non_spec
                    else slice(metadata.num_spec_decode_tokens)
                )
                assert spec_rows is not None, "A mixed batch needs its token indices"
                core_output[spec_rows] = self._forward_spec(
                    metadata, mixed_qkv[spec_rows], decay[spec_rows], beta[spec_rows]
                )
                if has_non_spec:
                    rows = metadata.non_spec_token_indx
                    assert rows is not None, "A mixed batch needs its token indices"
                    non_spec_output = core_output.new_empty(core_output[rows].shape)
                    self._forward_non_spec(
                        metadata,
                        mixed_qkv[rows],
                        decay[rows],
                        beta[rows],
                        non_spec_output,
                    )
                    core_output[rows] = non_spec_output
        if num_written < output.shape[0]:
            output[num_written:].zero_()

    def _conv_state_and_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The convolution state as [slots, dim, inputs], and the filter."""
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weight = self.conv1d.weight
        assert isinstance(conv_weight, torch.Tensor), (
            f"Expected the conv1d weight to be a tensor, got {type(conv_weight)}"
        )
        return conv_state, conv_weight

    def _forward_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Verify the speculative windows: each starts from the state after the
        previous step's last accepted token and stores its state after every
        token in that token's slot. Returns their outputs."""
        state_indices = metadata.spec_state_indices_tensor
        query_start_loc = metadata.spec_query_start_loc
        num_accepted_tokens = metadata.num_accepted_tokens
        assert (
            state_indices is not None
            and query_start_loc is not None
            and num_accepted_tokens is not None
        ), "Speculative windows need their slots, offsets and accepted counts"
        # The CUDA-graph buffers have rows past the batch's windows.
        num_windows = metadata.num_spec_decodes
        state_indices = state_indices[:num_windows]
        query_start_loc = query_start_loc[: num_windows + 1]
        num_accepted_tokens = num_accepted_tokens[:num_windows]

        conv_state, conv_weight = self._conv_state_and_weight()
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weight,
            None,
            "silu",
            conv_state_indices=state_indices[:, 0],
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=state_indices.shape[1],
            validate_data=False,
        )
        output = mixed_qkv.new_empty(
            mixed_qkv.shape[0], self.local_v_heads, self.head_v_dim
        )
        self._decode(
            mixed_qkv,
            decay,
            self._beta_logits(beta),
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            output,
        )
        return output

    def _decode(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None,
        output: torch.Tensor,
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        window_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """The delta rule over convolved windows of tokens, in Cake when it runs
        their width and every window is full. Ragged windows, where a proposer
        drafted fewer tokens, take FLA, which reads them from `query_start_loc`.
        Updates their slots and writes their outputs in place. `beta_logits` are
        [tokens, heads, householder]. `kv_out` holds `gdn_decode_prep`'s
        update-major k and v instead of `mixed_qkv`; `window_slots` are the
        windows' `cake_window_slots`."""
        if self._use_fused_sm86_gdp(
            mixed_qkv,
            decay,
            beta_logits,
            state_indices,
            query_start_loc,
            output,
            kv_out,
        ):
            gdp_decode_fused(
                mixed_qkv,
                decay,
                beta_logits,
                self.A_log,
                self.dt_bias,
                self.decay_lower_bound,
                self.kv_cache[1],
                state_indices,
                query_start_loc,
                num_accepted_tokens,
                output,
            )
            return
        q, k, v = self._split_qkv(mixed_qkv)
        if kv_out is not None:
            k, v = kv_out[0].transpose(1, 2), kv_out[1].transpose(1, 2)
        ssm_state = self.kv_cache[1]
        if (
            state_indices.shape[1] in self.cake_windows
            and mixed_qkv.shape[0] == state_indices.numel()
        ):
            gated_delta_net_decode_fp32_state(
                q,
                k,
                v,
                decay,
                beta_logits,
                self.A_log,
                self.dt_bias,
                self.decay_lower_bound,
                ssm_state,
                state_indices,
                num_accepted_tokens,
                output,
                window_slots,
            )
            return
        g, beta = self._gates(decay, beta_logits)
        output.copy_(
            gated_delta_net_decode(
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                state_indices,
                query_start_loc,
                num_accepted_tokens,
            )
        )

    def _forward_non_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Prefills and one-token decodes, which update their slots in place.
        Writes their outputs to `output` [tokens, value_heads, value_dim]."""
        num_tokens = mixed_qkv.shape[0]
        # The checkpoints' conv windows are the inputs of the convolution.
        conv_input = mixed_qkv
        conv_state, conv_weight = self._conv_state_and_weight()
        ssm_state = self.kv_cache[1]
        state_indices = metadata.non_spec_state_indices_tensor
        query_start_loc = metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None

        if metadata.num_prefills:
            mixed_qkv = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                conv_weight,
                None,
                activation="silu",
                conv_states=conv_state,
                has_initial_state=metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=metadata,
            ).transpose(0, 1)
        else:
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weight,
                None,
                "silu",
                conv_state_indices=state_indices[:num_tokens],
                validate_data=True,
            )

        num_decode_tokens = metadata.num_decode_tokens
        if num_decode_tokens:
            num_decodes = metadata.num_decodes
            assert num_decode_tokens == num_decodes, (
                f"Expected one token per decode, got {num_decode_tokens=} for "
                f"{num_decodes=}"
            )
            # Written in place: one-token windows need no copy around Cake.
            self._decode(
                mixed_qkv[:num_decodes],
                decay[:num_decodes],
                self._beta_logits(beta[:num_decodes]),
                state_indices[:num_decodes, None],
                query_start_loc[: num_decodes + 1],
                None,
                output[:num_decodes],
            )
        if metadata.num_prefills:
            prefill_indices = metadata.prefill_state_indices
            prefill_has_state = metadata.prefill_has_initial_state
            prefill_starts = metadata.prefill_query_start_loc
            assert (
                prefill_indices is not None
                and prefill_has_state is not None
                and prefill_starts is not None
            )
            q, k, v = self._split_qkv(mixed_qkv)
            beta_logits = self._beta_logits(beta)
            if self.prefills_in_cudnn:
                ssm_state.index_fill_(
                    0, _fresh_state_rows(prefill_indices, prefill_has_state), 0
                )
                checkpoint = metadata.checkpoint if self._exports_checkpoints else None
                every_n_tokens = FLA_CHUNK_SIZE if checkpoint else 0
                state_checkpoints = new_state_checkpoints(
                    ssm_state,
                    num_tokens - num_decode_tokens,
                    # With trailing zero-length padding rows, which emit none.
                    prefill_starts.shape[0] - 1,
                    every_n_tokens,
                )
                gated_delta_net_prefill_cudnn_in_pool(
                    q[num_decode_tokens:],
                    k[num_decode_tokens:],
                    v[num_decode_tokens:],
                    decay[num_decode_tokens:],
                    beta_logits[num_decode_tokens:],
                    self.A_log,
                    self.dt_bias,
                    self.decay_lower_bound,
                    ssm_state,
                    prefill_indices,
                    prefill_starts,
                    out=output[num_decode_tokens:],
                    checkpoint_every_n_tokens=every_n_tokens,
                    state_checkpoints=state_checkpoints,
                )
                if checkpoint is not None:
                    self._checkpoint_exporter.export(
                        checkpoint,
                        raw_qkv=conv_input,
                        conv_state=conv_state,
                        cu_seqlens=query_start_loc,
                        recurrent_checkpoint=state_checkpoints,
                        recurrent_state=ssm_state,
                        recurrent_rows=self._checkpoint_rows(
                            checkpoint, metadata.num_prefills
                        ),
                    )
                return
            g, beta = self._gates(
                decay[num_decode_tokens:], beta_logits[num_decode_tokens:]
            )
            prefill_starts_cpu = metadata.prefill_query_start_loc_cpu
            if (
                is_layer_major_prefill_enabled()
                and not self._exports_checkpoints
                and prefill_starts_cpu is not None
            ):
                ssm_state.index_fill_(
                    0, _fresh_state_rows(prefill_indices, prefill_has_state), 0
                )
                for t0, t1, cu_seqlens, chunk_state_indices in _gdn_prefill_chunk_plan(
                    prefill_starts, prefill_starts_cpu, prefill_indices
                ):
                    piece_dst = output[num_decode_tokens + t0 : num_decode_tokens + t1]
                    piece_out, final_state = gated_delta_net_prefill(
                        q[num_decode_tokens + t0 : num_decode_tokens + t1],
                        k[num_decode_tokens + t0 : num_decode_tokens + t1],
                        v[num_decode_tokens + t0 : num_decode_tokens + t1],
                        g[t0:t1],
                        beta[t0:t1],
                        ssm_state[chunk_state_indices],
                        cu_seqlens,
                        out=piece_dst,
                    )
                    if piece_out.data_ptr() != piece_dst.data_ptr():
                        piece_dst.copy_(piece_out)
                    ssm_state[chunk_state_indices] = final_state.to(ssm_state.dtype)
            else:
                initial_state = ssm_state[prefill_indices]
                initial_state[~prefill_has_state] = 0
                prefill_dst = output[num_decode_tokens:]
                prefill_output, final_state = gated_delta_net_prefill(
                    q[num_decode_tokens:],
                    k[num_decode_tokens:],
                    v[num_decode_tokens:],
                    g,
                    beta,
                    initial_state,
                    prefill_starts,
                    out=prefill_dst,
                )
                if prefill_output.data_ptr() != prefill_dst.data_ptr():
                    prefill_dst.copy_(prefill_output)
                ssm_state[prefill_indices] = final_state.to(ssm_state.dtype)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        """Gated DeltaNet reads no positions. `qkv_gate_input` is wqkv_gate's input:
        hidden_states, or the same tensor pre-quantized."""
        del positions
        layer_name = _encode_layer_name(self.prefix)
        fused_df12 = getattr(self, "_df12_wqkv_gate_decay_beta", None)
        if (
            fused_df12 is not None
            and isinstance(qkv_gate_input, torch.Tensor)
            and qkv_gate_input is hidden_states
            and not self._use_fused_decode_prep()
        ):
            from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
                df12_linear,
            )

            qkv_gate_db = df12_linear(qkv_gate_input, fused_df12)
            mixed_qkv, gate, decay, beta = qkv_gate_db.split(
                [
                    (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                    self.output_dim // self.tp_size,
                    self.local_v_heads,
                    self.local_v_heads * self.num_householder,
                ],
                dim=-1,
            )
        else:
            df12_w = getattr(self.wqkv_gate, "_df12_weight", None)
            if df12_w is not None and isinstance(qkv_gate_input, torch.Tensor):
                from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
                    df12_linear,
                )

                qkv_gate = df12_linear(qkv_gate_input, df12_w)
            else:
                qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
            mixed_qkv, gate = qkv_gate.split(
                [
                    (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                    self.output_dim // self.tp_size,
                ],
                dim=-1,
            )
            decay_beta = (
                torch.ops.vllm.mistral5_gdp_decay_beta(
                    hidden_states,
                    layer_name=layer_name,
                    num_outputs=self.local_v_heads * (1 + self.num_householder),
                )
                if torch.compiler.is_compiling()
                else self._decay_beta(hidden_states)
            )
            decay, beta = decay_beta.split(
                [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
            )
        # `new_empty` avoids inserting a memset between `wqkv_gate` and
        # `gdn_decode_prep` (which would block PDL overlap); `_forward_core`
        # zeroes any unwritten trailing rows.
        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        torch.ops.vllm.mistral5_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            output,
            layer_name=layer_name,
        )
        # In the compiled graph: the norm's custom op still picks its launch
        # configuration from the batch size at run time.
        if self._use_sm86_o_norm and output.is_cuda:
            o_normed = torch.ops.vllm.mistral5_sm86_rmsnorm_gated(
                output,
                gate,
                self.o_norm.weight,
                float(self.o_norm.eps),
                int(self.o_norm.group_size),
                bool(self.o_norm.norm_before_gate),
            )
        else:
            o_normed = self.o_norm(output, gate)
        df12_o = getattr(self.o_proj, "_df12_weight", None)
        if df12_o is not None:
            from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
                df12_linear,
            )

            output = df12_linear(o_normed, df12_o)
        else:
            output, _ = call_row_parallel(self.o_proj, o_normed)
        return output


def mistral5_gdp_decay_beta(
    hidden_states: torch.Tensor, layer_name: LayerNameType, num_outputs: int
) -> torch.Tensor:
    """A Gated DeltaNet layer's [tokens, num_outputs] decay and beta logits, in
    the compiled graph: unwritten when `mistral_gdn_attention` projects them
    itself, which reads the batch's attention metadata."""
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    decay_beta = layer._decay_beta(hidden_states)
    assert decay_beta.shape == (hidden_states.shape[0], num_outputs), (
        f"Expected {num_outputs} logits per token, got {decay_beta.shape=}"
    )
    return decay_beta


def _mistral5_gdp_decay_beta_fake(
    hidden_states: torch.Tensor, layer_name: LayerNameType, num_outputs: int
) -> torch.Tensor:
    return hidden_states.new_empty(hidden_states.shape[0], num_outputs)


direct_register_custom_op(
    op_name="mistral5_gdp_decay_beta",
    op_func=mistral5_gdp_decay_beta,
    fake_impl=_mistral5_gdp_decay_beta_fake,
)


@eager_break_during_capture
def mistral5_gdp_attention(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run a Gated DeltaNet layer's convolution and delta rule outside the
    compiled graph: they read the batch's attention metadata."""
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer._forward_core(mixed_qkv, decay, beta, hidden_states, output)


direct_register_custom_op(
    op_name="mistral5_gdp_attention",
    op_func=mistral5_gdp_attention,
    mutates_args=["output"],
)


def _ll_bf16_linear(
    x: torch.Tensor, weight: torch.Tensor, max_tokens: int
) -> torch.Tensor:
    """bf16 x @ weight.T: ll_bf16_gemm for 0 < num_tokens <= max_tokens, else
    cuBLAS. Called from `_decay_beta` (behind `mistral_gdn_decay_beta` when
    compiling), so the token-count branch runs per batch."""
    m = x.shape[0]
    if 0 < m <= max_tokens:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

        return ll_bf16_gemm(x.contiguous(), weight, torch.bfloat16)
    return torch.mm(x, weight.T)
