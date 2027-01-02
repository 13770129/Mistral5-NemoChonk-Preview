# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent shortcut MoE with clamped squared-ReLU activation for Mistral 5."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, assert_never

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedConfig

from vllm import ir
from vllm.config import VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    _AR_RESIDUAL_RMS_NORM,
    _can_use_flashinfer,
    flashinfer_trtllm_fused_allreduce_norm,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.sm86_gemv import (
    fused_rmsnorm_up_proj,
    fused_rmsnorm_up_proj_df12,
    fused_routed_prologue,
    fused_routed_prologue_df12,
    sm86_gemv_enabled,
)
from vllm.models.mistral.mistral5.nvidia.sp_residual import local_router_logits
from vllm.models.mistral.mistral5.nvidia.wide_residual import WideResidualReadout
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

RouterBiasSpace = Literal["logit", "score"]

_INT64_MIN = tl.constexpr(-(2**63))


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _sigmoid_bias_topk_kernel(
    logits_ptr: tl.tensor,
    bias_ptr: tl.tensor,
    topk_weights_ptr: tl.tensor,
    topk_ids_ptr: tl.tensor,
    is_padding_ptr: tl.tensor,
    logits_stride: tl.tensor,
    routed_scale: tl.tensor,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    # W8-7 S2: `CAP_TOPK` < TOPK enables the fused Pass-2 top-k cap: a
    # second-stage top-`CAP_TOPK` selection by unbiased sigmoid weight within
    # the `TOPK` bias-ranked candidates, renormalized over the survivors.
    # This replaces the ~15-op `apply_loop_pass2_topk_cap` PyTorch chain and
    # emits tight `[M, CAP_TOPK]` outputs (no `-1` padding slots). When
    # `CAP_TOPK == TOPK` the branch compiles away and the kernel is
    # bit-identical to the W8-4 single-stage kernel (Pass 1 untouched).
    CAP_TOPK: tl.constexpr,
    CAPK: tl.constexpr,
    OUTK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    if CAP_TOPK < TOPK:
        # W8-7 S2 fused `pass2_top_k` cap. Semantics match
        # `apply_loop_pass2_topk_cap(topk_weights, topk_ids, p2k)` exactly:
        # keep the top-`CAP_TOPK` candidates ranked by *unbiased* sigmoid
        # weight (bias-free) among the `TOPK` bias-ranked winners, renormalize
        # the kept weights to `routed_scale` total, and emit tight
        # `[M, CAP_TOPK]` ids/weights (kept lanes are weight-descending).
        w_sel = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0)
        w_sel = tl.where(k_mask, tl.sigmoid(w_sel), 0.0)
        # Monotone packed keys: positive float bit patterns order correctly,
        # low 32 bits carry the expert id (encoded) for direct recovery (no
        # gather).
        w_bits = w_sel.to(tl.int32, bitcast=True)
        # Low 32 bits carry `BLOCK_E - 1 - id` so ties on identical weights
        # resolve to the LOWER expert id — same parity as stage 1.
        packed2 = (w_bits.to(tl.int64) << 32) | (
            BLOCK_E - 1 - topk_ids
        ).to(tl.int64)
        packed2 = tl.where(k_mask, packed2, _INT64_MIN)
        c_cols = tl.arange(0, CAPK)
        if BITONIC:
            top2 = tl.topk(packed2, CAPK)
            cap_ids = ((BLOCK_E - 1) - (top2 & 0x7FFFFFFF)).to(tl.int32)
        else:
            cap_ids = tl.zeros((CAPK,), dtype=tl.int32)
            packed2p = packed2
            for k2 in tl.static_range(CAPK):
                best2 = tl.max(packed2p, axis=0)
                packed2p = tl.where(packed2p == best2, _INT64_MIN, packed2p)
                cap_ids = tl.where(
                    c_cols == k2,
                    ((BLOCK_E - 1) - (best2 & 0x7FFFFFFF)).to(tl.int32),
                    cap_ids,
                )
        c_mask = c_cols < OUTK
        weights = tl.load(row_ptr + cap_ids, mask=c_mask, other=0.0)
        weights = tl.where(c_mask, tl.sigmoid(weights), 0.0)
        weights = weights / tl.sum(weights, axis=0) * routed_scale
        if HAS_PADDING:
            is_padding = tl.load(is_padding_ptr + row)
            cap_ids = tl.where(is_padding, -1, cap_ids)
            weights = tl.where(is_padding, 0.0, weights)
        tl.store(topk_ids_ptr + row * OUTK + c_cols, cap_ids, mask=c_mask)
        tl.store(topk_weights_ptr + row * OUTK + c_cols, weights, mask=c_mask)
    else:
        weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0)
        weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
        weights = weights / tl.sum(weights, axis=0) * routed_scale
        if HAS_PADDING:
            is_padding = tl.load(is_padding_ptr + row)
            topk_ids = tl.where(is_padding, -1, topk_ids)
            weights = tl.where(is_padding, 0.0, weights)
        tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
        tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
    cap_topk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid routing with load-balancing bias (logit or score space).

    W8-7 S2: when `0 < cap_topk < topk`, the kernel additionally keeps only
    the top-`cap_topk` candidates by unbiased sigmoid weight and renormalizes
    over them, emitting tight `[M, cap_topk]` tensors (fused equivalent of
    `loop_core.apply_loop_pass2_topk_cap`)."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    fused_cap = cap_topk is not None and 0 < cap_topk < topk
    out_k = cap_topk if fused_cap else topk
    topk_weights = torch.empty(
        num_tokens, out_k, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(
        num_tokens, out_k, dtype=torch.int32, device=logits.device
    )
    match bias_space:
        case "logit":
            bias_on_logits = True
        case "score":
            bias_on_logits = False
        case _:
            assert_never(bias_space)
    if num_tokens > 0:
        bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
        _sigmoid_bias_topk_kernel[(num_tokens,)](
            logits,
            bias,
            topk_weights,
            topk_ids,
            is_padding,
            logits.stride(0),
            routed_scale,
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            BIAS_ON_LOGITS=bias_on_logits,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=max(triton.next_power_of_2(topk), 2),
            BITONIC=bitonic,
            HAS_PADDING=is_padding is not None,
            CAP_TOPK=out_k,
            CAPK=max(triton.next_power_of_2(out_k), 2),
            OUTK=out_k,
            num_warps=num_warps,
        )
    return topk_weights, topk_ids


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
    pass2_top_k: int | None = None,
    fused_cap_ok: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom routing function for `FusedMoEFactory` matching Mistral 5 training.

    W8-7 S2: `pass2_top_k` (when `0 < pass2_top_k < topk`) fuses the Pass-2
    route cap into the Triton kernel on CUDA when the downstream MoE accepts
    tight `[M, pass2_top_k]` outputs (`fused_cap_ok=True`, i.e. the Humming
    hybrid backend), eliminating the ~15-op `apply_loop_pass2_topk_cap`
    chain. Otherwise the cap is still applied via the padded
    `apply_loop_pass2_topk_cap` reference path (keeps `[M, topk]` shapes),
    so CPU tests and non-Humming backends stay bit-exact with W8-5."""
    del hidden_states
    assert renormalize, "Mistral 5 sigmoid routing always renormalizes top-k weights"
    cap_topk = (
        pass2_top_k
        if (pass2_top_k is not None and 0 < pass2_top_k < topk)
        else None
    )
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if router_biases is not None and gating_output.is_cuda and (
        cap_topk is None or fused_cap_ok
    ):
        return sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
            cap_topk=cap_topk,
        )
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    if is_padding is not None:
        topk_ids = topk_ids.masked_fill(is_padding[:, None], -1)
        topk_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    if cap_topk is not None:
        from vllm.models.mistral.mistral5.nvidia.loop_core import (
            apply_loop_pass2_topk_cap,  # noqa: E501
        )

        topk_weights, topk_ids = apply_loop_pass2_topk_cap(
            topk_weights, topk_ids, cap_topk
        )
    return topk_weights, topk_ids


def _routed_allreduce_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Compute `rms_norm(tp_all_reduce(hidden_states))`, fused with FlashInfer
    when supported and falling back to plain all_reduce + rms_norm otherwise."""
    group = get_tp_group()
    ok, max_token_num = _can_use_flashinfer(hidden_states, group.world_size)
    if not ok:
        return ir.ops.rms_norm(group.all_reduce(hidden_states), weight, epsilon)
    assert flashinfer_trtllm_fused_allreduce_norm is not None, (
        "_can_use_flashinfer returned ok but flashinfer fused "
        "allreduce-rmsnorm is missing"
    )
    norm_out = torch.empty_like(hidden_states)
    flashinfer_trtllm_fused_allreduce_norm(
        allreduce_in=hidden_states,
        residual=residual,
        rms_gamma=weight,
        rms_eps=epsilon,
        world_size=group.world_size,
        launch_with_pdl=True,
        fp32_acc=True,
        max_token_num=max_token_num,
        pattern_code=_AR_RESIDUAL_RMS_NORM,
        norm_out=norm_out,
    )
    return norm_out


def _routed_allreduce_rms_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="mistral5_allreduce_rms_norm",
    op_func=_routed_allreduce_rms_norm,
    mutates_args=["hidden_states", "residual"],
    fake_impl=_routed_allreduce_rms_norm_fake,
)


def _router_logits(gate: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = getattr(gate, "weight", None)
    if w is not None and w.dtype == torch.bfloat16:
        return F.linear(
            x.to(torch.float32), w.to(torch.float32), getattr(gate, "bias", None)
        )
    logits, _ = gate(x)
    return logits


def _latent_down(
    lin: nn.Module, x: torch.Tensor | QuantizedActivation
) -> torch.Tensor:
    df12 = getattr(lin, "_df12_weight", None)
    if df12 is not None:
        assert isinstance(x, torch.Tensor)
        from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
            df12_linear,
        )

        return df12_linear(x, df12)
    out, _ = lin(x)
    return out


def _is_row_selectable_activation(
    x: torch.Tensor | QuantizedActivation,
) -> bool:
    """Whether `x` can be safely row-gathered via `index_select`.

    Plain tensors are always row-selectable. `QuantizedActivation` is only
    safe when its scale travels with the rows: either a per-tensor scalar
    scale, or a row-major `[M, ...]` scale on a non-MXFP8 layout. Swizzled
    (1D 128-row-padded) MXFP8 scales emitted by the fused wide-read kernel
    cannot be row-selected — gathering them would pair token `i`'s FP8 data
    with the wrong row's exponents.
    """
    if not isinstance(x, QuantizedActivation):
        return True
    scale = x.scale
    if scale.dim() == 0:
        return True
    return (
        x.scale_layout is None
        and scale.dim() >= 1
        and scale.shape[0] == x.data.shape[0]
        and x.quant_key != kMxfp8Dynamic
    )


def _select_activation_rows(
    x: torch.Tensor | QuantizedActivation, idx: torch.Tensor
) -> torch.Tensor | QuantizedActivation:
    """Row-gather activations for the W8-5 Pass-2 compact-gather path
    (only the `k` selected tokens of an `M`-token decode batch), preserving
    `QuantizedActivation` metadata (per-row scales gather with the data).
    Swizzled/non-row-major scales (e.g. 1D-padded `kMxfp8Dynamic` scales from
    the fused wide-read kernel) cannot be gathered row-safely and raise."""
    if isinstance(x, QuantizedActivation):
        scale = x.scale
        if scale.dim() == 0:
            pass
        elif (
            x.scale_layout is None
            and scale.shape[0] == x.data.shape[0]
            and x.quant_key != kMxfp8Dynamic
        ):
            scale = scale.index_select(0, idx)
        else:
            raise ValueError(
                "Cannot row-select QuantizedActivation with "
                "non-row-major/swizzled scale"
            )
        return QuantizedActivation(
            data=x.data.index_select(0, idx),
            scale=scale,
            orig_dtype=x.orig_dtype,
            orig_shape=torch.Size((idx.shape[0], *x.orig_shape[1:])),
            quant_key=x.quant_key,
            scale_layout=x.scale_layout,
        )
    return x.index_select(0, idx)


def _latent_up(lin: nn.Module, x: torch.Tensor) -> torch.Tensor:
    df12 = getattr(lin, "_df12_weight", None)
    if df12 is not None:
        assert isinstance(x, torch.Tensor)
        from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
            df12_linear,
        )

        return df12_linear(x, df12)
    out, _ = lin(x)
    return out


def _loop_skip_shared_zeros(
    ffn_input: torch.Tensor | QuantizedActivation,
) -> torch.Tensor:
    """Routed-only shared-experts contribution for the W9-2 Pass-2
    `skip_shared_pass2` knob: `[M, H]` zeros matching the dtype/shape/device
    that `shared_experts(ffn_input)` would return, so callers can add it into
    the wide-residual streams bit-exactly without launching any GEMMs."""
    if isinstance(ffn_input, QuantizedActivation):
        return torch.zeros(
            ffn_input.orig_shape,
            dtype=ffn_input.orig_dtype,
            device=ffn_input.data.device,
        )
    return torch.zeros_like(ffn_input)


@dataclass
class _HummingAutoMoEConfig(FusedMoEConfig):
    """Select the Humming backend by default for MXFP4 Mistral 5 on SM80/SM90."""

    def __post_init__(self) -> None:
        if self.moe_backend == "auto":
            self.moe_backend = "humming"
        super().__post_init__()


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed & shared experts."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        self.latent_size = latent_size
        num_experts = config.n_routed_experts
        num_shared = config.n_shared_experts
        clamp_scale = config.activation_tanh_clamp_scale

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        self._loop_pass2_active: bool = False
        self._loop_pass2_moe_spec: bool = False
        self._loop_pass2_allow_vault: bool = False
        self._loop_pass2_vault0_only: bool = False
        # W9-2 Pass-2 dense shared-experts skip (set/cleared by the loop
        # core's `_set_pass2_flags` on Core MoE layers only).
        self._loop_pass2_skip_shared: bool = False
        self._loop_pass2_top_k: int | None = None
        self._loop_pass2_router_bias: torch.Tensor | None = None
        # W8-7 S2: when the loop-aware router owns the Pass-2 bias+mask
        # (sigmoid scoring, both bias spaces), `apply_loop_pass2_moe_spec`
        # becomes a no-op so the GPU0-residency mask is computed exactly
        # ONCE per layer per forward instead of twice.
        self._loop_pass2_fused_route: bool = False
        # W8-5 Design C1 compact-gather: set by the loop core only on
        # Skip-GDP Pass 2 (see `Mistral5LoopCoreController._set_pass2_flags`).
        self._loop_pass2_compact_idx: torch.Tensor | None = None
        if scoring_func == "sigmoid":
            score_bias = None
            base_routing = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
            if os.getenv("VLLM_MISTRAL5_LOOP_CORE", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                # W8-7 S2 P1-7: the loop-aware router owns the Pass-2 bias+
                # mask for BOTH bias spaces, so `apply_loop_pass2_moe_spec`
                # is a no-op and the GPU0-residency mask is computed exactly
                # ONCE per layer per forward (never double-executed).
                self._loop_pass2_fused_route = True

                def _loop_aware_routing(
                    hidden_states: torch.Tensor,
                    gating_output: torch.Tensor,
                    topk: int,
                    renormalize: bool,
                    is_padding: torch.Tensor | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    biases = self.router_biases
                    p2b = self._loop_pass2_router_bias
                    # W8-7 S2 P1-7: single Pass-2 router-bias application in
                    # BOTH bias spaces, matching the W8-5 training semantics
                    # `sigmoid(logits + p2b)` (logit space keys are then
                    # `logits + p2b + bias`; score space `sigmoid(logits +
                    # p2b) + bias` — exactly one p2b, never two).
                    if p2b is not None:
                        gating_output = gating_output + p2b.unsqueeze(0)
                    if self._loop_pass2_moe_spec:
                        from vllm.models.mistral.mistral5.nvidia.loop_core import (  # noqa: E501
                            get_loop_pass2_moe_spec_mask,
                        )

                        mask_out = get_loop_pass2_moe_spec_mask(self)
                        if mask_out is not None:
                            if biases is not None:
                                # Fold into the router bias (BOTH bias
                                # spaces): a disallowed expert can never
                                # enter top-k (`keys = logits + bias` resp.
                                # `sigmoid(logits) + bias` both go to -1e9)
                                # while the unbiased sigmoid weight of every
                                # SELECTED expert stays exact. Masking
                                # `gating_output` alone would NOT exclude in
                                # score space (`sigmoid(-1e9) == 0.0 + bias`
                                # can beat a weak unmasked expert).
                                biases = biases.masked_fill(mask_out, -1e9)
                            else:
                                # `router_biases is None`: mask the logits
                                # directly so the GPU0-residency spec is
                                # NEVER dropped.
                                gating_output = gating_output.masked_fill(
                                    mask_out.unsqueeze(0), -1e9
                                )
                    p2k = self._loop_pass2_top_k
                    # Tight `[M, p2k]` fused-cap output is only verified
                    # against the Humming hybrid kernels; without the
                    # Humming expert-cache backend the cap still applies via
                    # the padded `[M, topk]` reference path.
                    fused_cap_ok = (
                        p2k is not None and self._get_humming_fe() is not None
                    )
                    return sigmoid_bias_routing(
                        hidden_states,
                        gating_output,
                        topk,
                        renormalize,
                        router_biases=biases,
                        routed_scale=routed_scale,
                        bias_space=bias_space,
                        is_padding=is_padding,
                        pass2_top_k=p2k,
                        fused_cap_ok=fused_cap_ok,
                    )

                routing_function = _loop_aware_routing
            else:
                routing_function = base_routing
        else:
            assert bias_space == "score", f"{bias_space=} needs sigmoid scores"
            score_bias, routing_function = self.router_biases, None

        parallel_config = vllm_config.parallel_config
        self.fuse_routed_ar_norm = (
            parallel_config.tensor_parallel_size > 1
            and not parallel_config.enable_expert_parallel
            and not parallel_config.use_sequence_parallel_moe
            and bool(vllm_config.compilation_config.pass_config.fuse_allreduce_rms)
        )
        use_humming_auto = (
            quant_config is not None
            and current_platform.is_cuda()
            and (
                current_platform.is_device_capability(90)
                or current_platform.is_device_capability_family(80)
            )
        )
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=routing_function,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            reduce_results=not self.fuse_routed_ar_norm,
            moe_config_cls=_HummingAutoMoEConfig if use_humming_auto else None,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * num_shared,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results,
        )
        self._early_cpu_doorbell_enabled = os.getenv(
            "VLLM_HUMMING_CPU_EARLY_DOORBELL", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._dedup_early_topk_enabled = os.getenv(
            "VLLM_MISTRAL5_DEDUP_EARLY_TOPK", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._cached_humming_fe: Any = False
        self._sm86_gemv_enabled = sm86_gemv_enabled()
        self._precomputed_early_routing: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None
        if self._early_cpu_doorbell_enabled and self._dedup_early_topk_enabled:
            orig_select = self.experts.router.select_experts

            def _dedup_select_experts(
                hidden_states: torch.Tensor,
                router_logits: torch.Tensor,
                topk_indices_dtype: torch.dtype | None = None,
                input_ids: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                cached = self._precomputed_early_routing
                if cached is not None:
                    self._precomputed_early_routing = None
                    exp_logits, w, ids = cached
                    if router_logits is exp_logits and (
                        topk_indices_dtype is None or ids.dtype == topk_indices_dtype
                    ):
                        if w.is_cuda:
                            cur_stream = torch.cuda.current_stream(w.device)
                            w.record_stream(cur_stream)
                            if ids.is_cuda:
                                ids.record_stream(cur_stream)
                        return w, ids
                return orig_select(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=topk_indices_dtype,
                    input_ids=input_ids,
                )

            self.experts.router.select_experts = _dedup_select_experts  # type: ignore[method-assign]

    def _get_humming_fe(self):
        """Resolve the humming fused-experts module, caching once its cache exists."""
        if self._cached_humming_fe is not False:
            return self._cached_humming_fe
        qm = getattr(self.experts.routed_experts, "quant_method", None)
        mk = getattr(qm, "moe_kernel", None) if qm is not None else None
        fe = getattr(mk, "fused_experts", None) if mk is not None else None
        if getattr(fe, "_expert_cache", None) is not None:
            self._cached_humming_fe = fe
        return fe

    def _can_sm86_prologue(self, x: torch.Tensor) -> bool:
        down = self.routed_expert_down_proj
        return (
            self._sm86_gemv_enabled
            and isinstance(x, torch.Tensor)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= 8
            and x.shape[1] % 8 == 0
            and getattr(self.gate, "bias", None) is None
            and getattr(down, "bias", None) is None
            and hasattr(self.gate, "weight")
            and self.gate.weight.dtype in (torch.float32, torch.bfloat16)
            and hasattr(down, "weight")
            and (
                getattr(down, "_df12_weight", None) is not None
                or down.weight.dtype == torch.bfloat16
            )
        )

    def _can_sm86_epilogue(self, x: torch.Tensor) -> bool:
        up = self.routed_expert_up_proj
        return (
            self._sm86_gemv_enabled
            and isinstance(x, torch.Tensor)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= 8
            and x.shape[1] % 8 == 0
            and x.shape[1] <= 1024
            and getattr(up, "bias", None) is None
            and hasattr(up, "weight")
            and (
                getattr(up, "_df12_weight", None) is not None
                or up.weight.dtype == torch.bfloat16
            )
            and self.routed_expert_norm.weight.dtype == torch.bfloat16
        )

    def _sm86_prologue(self, x: torch.Tensor):
        df12_down = getattr(self.routed_expert_down_proj, "_df12_weight", None)
        if df12_down is not None and df12_down.exp_base >= 0:
            return fused_routed_prologue_df12(
                x,
                df12_down,
                self.gate.weight,
                self.gate.weight.dtype == torch.bfloat16,
            )
        if (
            df12_down is None
            and self.gate.weight.dtype == torch.float32
            and self.routed_expert_down_proj.weight.dtype == torch.bfloat16
        ):
            return fused_routed_prologue(
                x,
                self.routed_expert_down_proj.weight,
                self.gate.weight,
            )
        return None

    def _sm86_epilogue(self, x: torch.Tensor):
        df12_up = getattr(self.routed_expert_up_proj, "_df12_weight", None)
        if df12_up is not None and df12_up.exp_base >= 0:
            return fused_rmsnorm_up_proj_df12(
                x,
                self.routed_expert_norm.weight,
                df12_up,
                self.routed_expert_norm.variance_epsilon,
            )
        if (
            df12_up is None
            and self.routed_expert_up_proj.weight.dtype == torch.bfloat16
        ):
            return fused_rmsnorm_up_proj(
                x,
                self.routed_expert_norm.weight,
                self.routed_expert_up_proj.weight,
                self.routed_expert_norm.variance_epsilon,
            )
        return None

    def maybe_early_cpu_doorbell(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Pre-run gate/down-proj so CPU expert-cache misses overlap shared experts."""
        if not self._early_cpu_doorbell_enabled:
            return None
        fe = self._get_humming_fe()
        cache = getattr(fe, "_expert_cache", None) if fe is not None else None
        num_tokens = router_input.shape[0]
        if (
            cache is None
            or not cache.can_hybrid_decode(num_tokens, self.latent_size)
            or fe._uses_post_gemm2_hook(num_tokens)
            or getattr(fe, "_lora_context", None) is not None
            or self.experts.routed_experts.expert_map is not None
            or self.experts.moe_config.dp_size > 1
        ):
            return None
        if getattr(self.experts.routed_experts.quant_method, "is_monolithic", False):
            return None
        if down_proj_input is router_input and self._can_sm86_prologue(router_input):
            fused = self._sm86_prologue(router_input)
            if fused is not None:
                routed_input, router_logits = fused
            else:
                router_logits = _router_logits(self.gate, router_input)
                routed_input = _latent_down(
                    self.routed_expert_down_proj, router_input
                )
        else:
            router_logits = _router_logits(self.gate, router_input)
            routed_input = _latent_down(
                self.routed_expert_down_proj, down_proj_input
            )
        if getattr(self, "_loop_pass2_active", False):
            from vllm.models.mistral.mistral5.nvidia.loop_core import (
                apply_loop_pass2_moe_spec,
            )

            router_logits = apply_loop_pass2_moe_spec(router_logits, self)
        self._precomputed_early_routing = None
        topk_weights, topk_ids = self.experts.router.select_experts(
            hidden_states=routed_input,
            router_logits=router_logits,
            topk_indices_dtype=self.experts._quant_method.topk_indices_dtype,
        )
        valid_shape_m = fe.estimate_local_valid_shape_m(topk_ids)
        moe_block_size, w2_block_size = fe._moe_block_sizes(valid_shape_m)
        hit_topk_ids = cache.prepare_layer_hybrid(
            fe._cache_layer_idx,
            routed_input,
            topk_ids,
            topk_weights,
            moe_block_size=moe_block_size,
            w2_block_size=w2_block_size,
        )
        fe._pre_dispatched_hit_topk_ids = hit_topk_ids
        if self._dedup_early_topk_enabled:
            self._precomputed_early_routing = (
                router_logits,
                topk_weights,
                hit_topk_ids,
            )
        return routed_input, router_logits

    def routed_prologue(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(routed_input, router_logits)` from the normed shortcut."""
        if quantized is None and self._can_sm86_prologue(shortcut):
            fused = self._sm86_prologue(shortcut)
            if fused is not None:
                routed_input, router_logits = fused
                if getattr(self, "_loop_pass2_active", False):
                    from vllm.models.mistral.mistral5.nvidia.loop_core import (
                        apply_loop_pass2_moe_spec,
                    )

                    router_logits = apply_loop_pass2_moe_spec(router_logits, self)
                return routed_input, router_logits
        router_logits = _router_logits(self.gate, shortcut)
        down_in: torch.Tensor | QuantizedActivation
        if quantized is not None:
            data, scale = quantized
            down_in = QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=shortcut.dtype,
                orig_shape=shortcut.shape,
                quant_key=kMxfp8Dynamic,
            )
        else:
            down_in = shortcut
        routed_input = _latent_down(self.routed_expert_down_proj, down_in)
        if getattr(self, "_loop_pass2_active", False):
            from vllm.models.mistral.mistral5.nvidia.loop_core import (
                apply_loop_pass2_moe_spec,
            )

            router_logits = apply_loop_pass2_moe_spec(router_logits, self)
        return routed_input, router_logits

    def sp_routed_prologue(
        self,
        local_shortcut: torch.Tensor,
        gather: Callable[[torch.Tensor], torch.Tensor],
        local_moe: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(routed_input, router_logits)` on an SP-residual step."""
        if local_moe:
            router_logits = local_router_logits(self.gate, local_shortcut)
            routed_input = _latent_down(self.routed_expert_down_proj, local_shortcut)
            return gather(routed_input), router_logits
        shortcut = gather(local_shortcut)
        router_logits = _router_logits(self.gate, shortcut)
        routed_input = _latent_down(self.routed_expert_down_proj, shortcut)
        return routed_input, router_logits

    def routed_epilogue(
        self, routed_output: torch.Tensor, reduced: bool
    ) -> torch.Tensor:
        """All-reduce if needed, apply latent norm, and project back to hidden_size."""
        if not reduced:
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        if self._can_sm86_epilogue(routed_output):
            fused_up = self._sm86_epilogue(routed_output)
            if fused_up is None:
                fused_up = _latent_up(
                    self.routed_expert_up_proj,
                    self.routed_expert_norm(routed_output),
                )
            routed_output = fused_up
        else:
            routed_output = self.routed_expert_norm(routed_output)
            routed_output = _latent_up(self.routed_expert_up_proj, routed_output)
        return routed_output

    def _run_shared_experts(
        self, ffn_input: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        if getattr(self, "_loop_pass2_skip_shared", False):
            # W9-2 Pass-2 shared-experts skip: return the routed-only
            # contribution without launching the dense w1/w2 GEMMs. The flag
            # lives ONLY on Core MoE layers during Pass 2 (`_set_pass2_flags`),
            # so Pass 1 and the Coda layers always run the GEMMs exactly as
            # before.
            return _loop_skip_shared_zeros(ffn_input)
        q = isinstance(ffn_input, QuantizedActivation)
        n = ffn_input.data.shape[0] if q else ffn_input.shape[0]
        if n <= 4096:
            return self.shared_experts(ffn_input)
        out = []
        for i in range(0, n, 4096):
            j = min(n, i + 4096)
            if q:
                sub = QuantizedActivation(
                    data=ffn_input.data[i:j],
                    scale=ffn_input.scale[i:j],
                    orig_dtype=ffn_input.orig_dtype,
                    orig_shape=(j - i, *ffn_input.orig_shape[1:]),
                    quant_key=ffn_input.quant_key,
                )
            else:
                sub = ffn_input[i:j]
            out.append(self.shared_experts(sub))
        return torch.cat(out, dim=0)

    def _apply_routed_epilogue(
        self,
        routed_output: torch.Tensor,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        if scatter is not None:
            routed_output = scatter(routed_output)
            if self._can_sm86_epilogue(routed_output):
                fused_up = self._sm86_epilogue(routed_output)
                if fused_up is not None:
                    return fused_up
            routed_output = self.routed_expert_norm(routed_output)
            return _latent_up(self.routed_expert_up_proj, routed_output)
        if self.fuse_routed_ar_norm:
            routed_output = torch.ops.vllm.mistral5_allreduce_rms_norm(
                routed_output,
                torch.zeros_like(routed_output),
                self.routed_expert_norm.weight,
                self.routed_expert_norm.variance_epsilon,
            )
            return _latent_up(self.routed_expert_up_proj, routed_output)
        if self._can_sm86_epilogue(routed_output):
            fused_up = self._sm86_epilogue(routed_output)
            if fused_up is not None:
                return fused_up
        routed_output = self.routed_expert_norm(routed_output)
        return _latent_up(self.routed_expert_up_proj, routed_output)

    def _forward_plain(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plain (non-early, non-SP) routed+shared forward on the given rows."""
        if down_proj_input is router_input and self._can_sm86_prologue(router_input):
            fused = self._sm86_prologue(router_input)
            if fused is not None:
                routed_input, router_logits = fused
            else:
                router_logits = _router_logits(self.gate, router_input)
                routed_input = _latent_down(self.routed_expert_down_proj, router_input)
        else:
            router_logits = _router_logits(self.gate, router_input)
            routed_input = _latent_down(self.routed_expert_down_proj, down_proj_input)
        if getattr(self, "_loop_pass2_active", False):
            from vllm.models.mistral.mistral5.nvidia.loop_core import (
                apply_loop_pass2_moe_spec,
            )

            router_logits = apply_loop_pass2_moe_spec(router_logits, self)
        routed_output = self.experts(routed_input, router_logits)
        routed_output = self._apply_routed_epilogue(routed_output, scatter)
        shared_output = self._run_shared_experts(ffn_input)
        return routed_output, shared_output

    def _forward_compact_gather(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        compact_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """W8-5 Design C1 (`M_p2=k` Static Compact-Gather): run the routed
        AND shared experts on ONLY the `k` selected Pass-2 tokens, scattering
        their outputs back into zero-filled `[M, H]` tensors. Unselected rows
        stay exactly zero — `run_pass2` reverts those tokens to their
        bit-exact Pass-1 streams at the merge, so the MoE streams only the
        experts the `k` rows actually hit (~2.5x-3.5x less MoE HBM bandwidth
        at `k in {1, 2}` on M=4 MTP-3 decode). All ops are shape-static and
        host-sync-free (CUDA-graph capture safe)."""
        orig_m = router_input.shape[0]
        router_c = router_input.index_select(0, compact_idx)
        down_c = (
            router_c
            if down_proj_input is router_input
            else _select_activation_rows(down_proj_input, compact_idx)
        )
        ffn_c = _select_activation_rows(ffn_input, compact_idx)
        routed_c, shared_c = self._forward_plain(ffn_c, router_c, down_c)
        routed_out = routed_c.new_zeros((orig_m, *routed_c.shape[1:]))
        shared_out = shared_c.new_zeros((orig_m, *shared_c.shape[1:]))
        routed_out.index_copy_(0, compact_idx, routed_c)
        shared_out.index_copy_(0, compact_idx, shared_c)
        return routed_out, shared_out

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        early_routed: tuple[torch.Tensor, torch.Tensor] | None = None,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # W8-5 Design C1 compact-gather: check `_loop_pass2_active` FIRST so
        # the lossless Pass-1 path never even touches `_loop_pass2_compact_idx`.
        if getattr(self, "_loop_pass2_active", False):
            compact_idx = getattr(self, "_loop_pass2_compact_idx", None)
            if (
                compact_idx is not None
                and early_routed is None
                and scatter is None
                and gather_routed is None
                and router_input.shape[0] > compact_idx.shape[0]
                # Swizzled/non-row-major scales cannot be row-gathered safely;
                # fall back to the plain (full-M) path rather than pairing token
                # `i`'s FP8 data with the wrong row's exponents.
                and _is_row_selectable_activation(ffn_input)
                and _is_row_selectable_activation(down_proj_input)
            ):
                return self._forward_compact_gather(
                    ffn_input, router_input, down_proj_input, compact_idx
                )
        if early_routed is not None:
            shared_output = self._run_shared_experts(ffn_input)
            routed_input, router_logits = early_routed
            try:
                routed_output = self.experts(routed_input, router_logits)
            finally:
                self._precomputed_early_routing = None
            routed_output = self._apply_routed_epilogue(routed_output, scatter)
            return routed_output, shared_output
        if gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input = _latent_down(self.routed_expert_down_proj, down_proj_input)
            routed_input = gather_routed(routed_input)
            if getattr(self, "_loop_pass2_active", False):
                from vllm.models.mistral.mistral5.nvidia.loop_core import (
                    apply_loop_pass2_moe_spec,
                )

                router_logits = apply_loop_pass2_moe_spec(router_logits, self)
            routed_output = self.experts(routed_input, router_logits)
            routed_output = self._apply_routed_epilogue(routed_output, scatter)
            shared_output = self._run_shared_experts(ffn_input)
            return routed_output, shared_output
        return self._forward_plain(ffn_input, router_input, down_proj_input, scatter)
