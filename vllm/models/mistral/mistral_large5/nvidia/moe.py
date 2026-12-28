# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent shortcut MoE with clamped squared-ReLU activation for Mistral Large 5."""

import os
from collections.abc import Callable
from functools import partial
from typing import Any, Literal, assert_never

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import local_router_logits
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import WideResidualReadout
from vllm.models.mistral.mistral_large5.nvidia.sm86_gemv import (
    fused_rmsnorm_up_proj,
    fused_rmsnorm_up_proj_df12,
    fused_routed_prologue,
    fused_routed_prologue_df12,
    sm86_gemv_enabled,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid routing with load-balancing bias (logit or score space)."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom routing function for `FusedMoEFactory` matching ML5 training."""
    del hidden_states
    assert renormalize, "ML5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if router_biases is not None and gating_output.is_cuda:
        return sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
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
    return topk_weights, topk_ids


def clamped_relu2(input: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Apply ML5's tanh-clamped squared ReLU with its BF16 rounding point."""
    clamped = clamp_scale * torch.tanh(input.float() / clamp_scale)
    clamped = clamped.to(input.dtype)
    return torch.relu(clamped).square()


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
        from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
            df12_linear,
        )
        return df12_linear(x, df12)
    out, _ = lin(x)
    return out


def _latent_up(lin: nn.Module, x: torch.Tensor) -> torch.Tensor:
    df12 = getattr(lin, "_df12_weight", None)
    if df12 is not None:
        assert isinstance(x, torch.Tensor)
        from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
            df12_linear,
        )
        return df12_linear(x, df12)
    out, _ = lin(x)
    return out


class ClampedReLU2TritonExperts(TritonExperts):
    """Triton experts fallback for ML5 on pre-Blackwell CUDA GPUs."""

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            or TritonExperts._supports_activation(activation)
        )

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs: object,
    ) -> None:
        if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
            clamp_scale = self.moe_config.activation_clamped_relu2_limit
            assert clamp_scale is not None, (
                "clamped_relu2_no_mul needs activation_clamped_relu2_limit"
            )
            output.copy_(clamped_relu2(input, clamp_scale))
            return
        super().activation(activation, output, input, **kwargs)


class ClampedReLU2UnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    def __init__(self, moe: FusedMoEConfig) -> None:
        supported, reason = ClampedReLU2TritonExperts.is_supported_config(
            ClampedReLU2TritonExperts,
            moe,
            None,
            None,
            moe.activation_format,
        )
        if not supported:
            raise NotImplementedError(
                "ML5 MoE Triton fallback does not support this deployment "
                f"configuration: {reason or 'unknown reason'}"
            )
        if moe.moe_backend not in ("auto", "triton"):
            raise NotImplementedError(
                "ML5 MoE Triton fallback cannot honor "
                f"moe_backend={moe.moe_backend!r}; use 'auto' or 'triton'"
            )
        FusedMoEMethodBase.__init__(self, moe)
        self.unquantized_backend = UnquantizedMoeBackend.TRITON
        self.experts_cls = ClampedReLU2TritonExperts
        self.supports_pre_processed_weights = True


class ClampedReLU2RoutedExperts(RoutedExperts):
    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        if (
            quant_config is not None
            and moe_config.moe_backend == "auto"
            and current_platform.is_cuda()
            and (
                current_platform.is_device_capability(90)
                or current_platform.is_device_capability_family(80)
            )
        ):
            moe_config.moe_backend = "humming"
        if (
            quant_config is not None
            or not current_platform.is_cuda()
            or current_platform.is_device_capability_family(100)
        ):
            return super()._get_quant_method(prefix, quant_config, moe_config)
        return ClampedReLU2UnquantizedFusedMoEMethod(moe_config)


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
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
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
        self._loop_pass2_top_k: int | None = None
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
                def _loop_aware_routing(
                    hidden_states: torch.Tensor,
                    gating_output: torch.Tensor,
                    topk: int,
                    renormalize: bool,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    biases = self.router_biases
                    if self._loop_pass2_moe_spec:
                        from vllm.models.mistral.mistral_large5.nvidia.loop_core import (  # noqa: E501
                            get_loop_pass2_moe_spec_mask,
                        )

                        mask_out = get_loop_pass2_moe_spec_mask(self)
                        if mask_out is not None and biases is not None:
                            biases = biases.masked_fill(mask_out, -1e9)
                    w, ids = sigmoid_bias_routing(
                        hidden_states,
                        gating_output,
                        topk,
                        renormalize,
                        router_biases=biases,
                        routed_scale=routed_scale,
                        bias_space=bias_space,
                    )
                    p2k = self._loop_pass2_top_k
                    if p2k is not None:
                        from vllm.models.mistral.mistral_large5.nvidia.loop_core import (  # noqa: E501
                            apply_loop_pass2_topk_cap,
                        )

                        w, ids = apply_loop_pass2_topk_cap(w, ids, p2k)
                    return w, ids

                routing_function = _loop_aware_routing
            else:
                routing_function = base_routing
        else:
            assert bias_space == "score", f"{bias_space=} needs sigmoid scores"
            score_bias, routing_function = self.router_biases, None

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
            routed_experts_cls=ClampedReLU2RoutedExperts,
            reduce_results=True,
        )
        self.latent_size = latent_size
        self.hidden_size = hidden_size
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
        self._cached_humming_fe: Any = False
        self._sm86_gemv_enabled = sm86_gemv_enabled()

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
        df12_down = getattr(
            self.routed_expert_down_proj, "_df12_weight", None
        )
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
        df12_up = getattr(
            self.routed_expert_up_proj, "_df12_weight", None
        )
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
        ):
            return None
        if getattr(self.experts.routed_experts.quant_method, "is_monolithic", False):
            return None
        if (
            down_proj_input is router_input
            and self._can_sm86_prologue(router_input)
        ):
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
            from vllm.models.mistral.mistral_large5.nvidia.loop_core import (
                apply_loop_pass2_moe_spec,
            )

            router_logits = apply_loop_pass2_moe_spec(router_logits, self)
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
                    from vllm.models.mistral.mistral_large5.nvidia.loop_core import (
                        apply_loop_pass2_moe_spec,
                    )

                    router_logits = apply_loop_pass2_moe_spec(
                        router_logits, self
                    )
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
            from vllm.models.mistral.mistral_large5.nvidia.loop_core import (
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
            routed_input = _latent_down(
                self.routed_expert_down_proj, local_shortcut
            )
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

    def _run_shared_experts(self, ffn_input):
        q = isinstance(ffn_input, QuantizedActivation)
        n = ffn_input.data.shape[0] if q else ffn_input.shape[0]
        if n <= 4096:
            return self.shared_experts(ffn_input)
        out = []
        for i in range(0, n, 4096):
            j = min(n, i + 4096)
            if q:
                sub = QuantizedActivation(
                    data=ffn_input.data[i:j], scale=ffn_input.scale[i:j],
                    orig_dtype=ffn_input.orig_dtype,
                    orig_shape=(j - i, *ffn_input.orig_shape[1:]),
                    quant_key=ffn_input.quant_key,
                )
            else:
                sub = ffn_input[i:j]
            out.append(self.shared_experts(sub))
        return torch.cat(out, dim=0)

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
        if early_routed is not None:
            shared_output = self._run_shared_experts(ffn_input)
            routed_input, router_logits = early_routed
            routed_output = self.experts(routed_input, router_logits)
            if scatter is not None:
                routed_output = scatter(routed_output)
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
                routed_output = _latent_up(
                    self.routed_expert_up_proj, routed_output
                )
            return routed_output, shared_output
        if gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input = _latent_down(
                self.routed_expert_down_proj, down_proj_input
            )
            routed_input = gather_routed(routed_input)
        else:
            if (
                down_proj_input is router_input
                and self._can_sm86_prologue(router_input)
            ):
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
            from vllm.models.mistral.mistral_large5.nvidia.loop_core import (
                apply_loop_pass2_moe_spec,
            )

            router_logits = apply_loop_pass2_moe_spec(router_logits, self)
        routed_output = self.experts(routed_input, router_logits)
        if scatter is not None:
            routed_output = scatter(routed_output)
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
            routed_output = _latent_up(
                self.routed_expert_up_proj, routed_output
            )
        shared_output = self._run_shared_experts(ffn_input)
        return routed_output, shared_output
