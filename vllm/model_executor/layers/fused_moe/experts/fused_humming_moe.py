# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for Humming."""

import json
import math
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
import vllm.utils.humming as _hm
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import (
    LoRAExpertsMixin,
)
from vllm.model_executor.layers.fused_moe.fused_globalize_align_block_size import (
    fused_globalize_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.model_executor.layers.fused_moe.moe_output import (
    permuted_moe_output,
    route_major_moe_output,
)
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    MoEPermuteScratch,
    get_moe_permute_scratch,
    moe_permute,
    moe_permute_unpermute_supported,
    moe_prepare_scatter,
    moe_unpermute,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    INT4_DTYPE,
    INT8_DTYPE,
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt8DynamicTokenSym,
    kInt8Static,
    kInt8StaticChannelSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E2M3Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4Static,
    kStaticTensorScale,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming
from vllm.utils.platform_utils import num_compute_units

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.utils.humming import (
        HummingMoEQuantConfig,
    )
    from vllm.utils.humming import (
        GemmType as HummingGemmType,
    )
    from vllm.utils.humming import (
        LayerConfig as HummingLayerConfig,
    )


logger = init_logger(__name__)


def _layer_major_prefill_enabled() -> bool:
    return os.getenv("VLLM_HUMMING_LAYER_MAJOR_PREFILL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _is_humming_quant_method() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    return (
        vllm_config is not None
        and vllm_config.model_config is not None
        and vllm_config.model_config.quantization == "humming"
    )


def _is_supported_wna16_weight_key(weight_key: QuantKey | None) -> bool:
    if weight_key is None or weight_key.scale2 is not None:
        return False

    group_shape = weight_key.scale.group_shape
    if not (
        group_shape == GroupShape.PER_CHANNEL
        or (group_shape.row == 1 and group_shape.col > 0)
    ):
        return False

    dtype = weight_key.dtype
    if dtype in (INT4_DTYPE, INT8_DTYPE, torch.uint8):
        return True

    return (
        isinstance(dtype, ScalarType)
        and dtype.is_integer()
        and not dtype.is_signed()
        and 2 <= dtype.size_bits <= 8
    )


def get_humming_moe_gemm_type(moe_config: FusedMoEConfig | None = None) -> str:
    env_gemm_type: str | None = envs.VLLM_HUMMING_MOE_GEMM_TYPE
    if env_gemm_type is not None and env_gemm_type.lower() != "auto":
        env_gemm_type = env_gemm_type.lower()
        if env_gemm_type == "grouped":
            gemm_type = "grouped_contiguous"
        else:
            gemm_type = env_gemm_type
    elif (
        moe_config is not None
        and moe_config.moe_parallel_config.use_ep
        # Only the indexed experts implement LoRA.
        and not moe_config.is_lora_enabled
    ):
        gemm_type = "grouped_contiguous"
    else:
        gemm_type = "indexed"

    logger.info_once(f"Using {gemm_type} gemm for humming moe")  # noqa
    return gemm_type


def _humming_fp8_weight_schema(
    layer: "RoutedExperts", weight: torch.Tensor, weight_scale: torch.Tensor
) -> dict[str, Any]:
    """Build the humming weight schema from the canonical on-device fp8/mxfp8
    tensors (scale dtype/shape, block size), not the producing quant method."""
    # mxfp8: e8m0 group-32 scales (stored as uint8 bytes or e8m0). humming has
    # no compressed-tensors mxfp8 loader; its modelopt schema fits both sources.
    if weight_scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        return {"quant_method": "modelopt", "quant_algo": "mxfp8"}

    if hasattr(layer, "w13_weight_scale_inv"):
        assert hasattr(layer, "weight_block_size")
        return {"quant_method": "fp8", "weight_block_size": layer.weight_block_size}

    # fp8 (e4m3): recover the strategy from the scale layout (block from
    # weight_block_size, else channel vs tensor by per-expert scale count).
    config: dict[str, Any] = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "type": "float",
        "num_bits": 8,
        "symmetric": True,
    }
    weight_block_size = getattr(layer, "weight_block_size", None)
    num_experts, num_output = weight.shape[0], weight.shape[-2]
    if weight_block_size is not None:
        config["strategy"] = "block"
        config["block_structure"] = list(weight_block_size)
    elif weight_scale.numel() >= num_experts * num_output:
        config["strategy"] = "channel"
    else:
        config["strategy"] = "tensor"
    return config


class HummingExpertsBase(mk.FusedMoEExpertsModular):
    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            humming_moe_input_schema,
            stage_moe_weights_for_humming,
        )

        stage_moe_weights_for_humming(
            layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale
        )
        convert_to_humming_moe_kernel_format(
            layer,
            quant_config={"quant_method": "mxfp4"},
            input_schema=humming_moe_input_schema(activation_key),
            allow_input_schema_fallback=False,
        )
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            getattr(layer, "w13_bias", None),
            getattr(layer, "w2_bias", None),
        )

    quant_config: "HummingMoEQuantConfig"

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            stage_moe_weights_for_humming,
        )
        from vllm.model_executor.utils import move_parameter, set_kernel_parameter

        scale_name = stage_moe_weights_for_humming(
            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
        )
        convert_to_humming_moe_kernel_format(
            layer, quant_config=_humming_fp8_weight_schema(layer, w13, w13_scale)
        )
        if scale_name == "weight_scale_inv":
            # One param under both names: the loaded `_inv` holds the runtime scale.
            for prefix in ("w13", "w2"):
                scale = layer._parameters.pop(f"{prefix}_weight_scale").data
                move_parameter(
                    layer, f"{prefix}_{scale_name}", f"{prefix}_weight_scale"
                )
                set_kernel_parameter(layer, f"{prefix}_weight_scale", scale)
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )

    supports_chunked_large_m = False

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        humming_quant_config = cast("HummingMoEQuantConfig", quant_config)
        self.humming_configs: dict[str, HummingLayerConfig] = {
            "w13": humming_quant_config.w1_humming_config,
            "w2": humming_quant_config.w2_humming_config,
        }
        self.locks = create_humming_locks(moe_config.device)
        self.num_experts = moe_config.num_local_experts
        self.global_num_experts = moe_config.num_experts
        self.quant_config = humming_quant_config
        self._expert_cache: Any = None
        self._cache_layer_idx: int = -1
        self._pre_dispatched_hit_topk_ids: torch.Tensor | None = None
        self.init_humming_moe()

        if self.is_batched():
            assert max_num_tokens is not None and num_dispatchers is not None

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    def init_humming_moe(self):
        from vllm.utils.humming import get_heuristics_config

        self._init_buffer_layout()

        self.compute_config = {
            "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "use_f16_accum": envs.VLLM_HUMMING_USE_F16_ACCUM,
            "gemm_type": self.humming_gemm_type().value,
        }
        self.w13_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w13"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        self.w2_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w2"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        self.compute_config_str = json.dumps(self.compute_config)
        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)
        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)

    def _init_buffer_layout(self) -> None:
        """Precompute the M-independent part of `get_buffer_metas`."""
        dtypes = _hm.dtypes
        w13_config = self.humming_configs["w13"]
        w2_config = self.humming_configs["w2"]
        gate_up_dim = w13_config.shape_n - w13_config.pad_shape_n
        intermediate_dim = w2_config.shape_k - w2_config.pad_shape_k
        hidden_dim = w13_config.shape_k - w13_config.pad_shape_k
        assert isinstance(self.num_experts, int)
        assert isinstance(gate_up_dim, int)
        assert isinstance(intermediate_dim, int)
        assert isinstance(hidden_dim, int)

        torch_dtype_map = {
            dtypes.float16: torch.float16,
            dtypes.bfloat16: torch.bfloat16,
            dtypes.float32: torch.float32,
            dtypes.float8e3m4: torch.uint8,
            dtypes.float8e4m3: torch.float8_e4m3fn,
            dtypes.float8e5m2: torch.float8_e5m2,
            dtypes.int8: torch.int8,
            dtypes.int4: torch.uint8,
            dtypes.float4e0m3: torch.uint8,
            dtypes.float4e2m1: torch.uint8,
        }

        def packed_width(key: str, width: int, num_bits: int) -> int:
            if num_bits != 4:
                return width
            if width % 2 != 0:
                raise ValueError(
                    f"Int4 packing requires last dimension to be even, "
                    f"got {width} for buffer '{key}'"
                )
            return width // 2

        self._gate_up_dim = gate_up_dim
        self._intermediate_dim = intermediate_dim
        self._hidden_dim = hidden_dim
        self._indexed_input = self.humming_gemm_type() == _hm.GemmType.INDEXED
        self._gate_up_input_width = packed_width(
            "quanted_gate_up_input", hidden_dim, w13_config.a_dtype.num_bits
        )
        self._down_input_width = packed_width(
            "quanted_down_input", intermediate_dim, w2_config.a_dtype.num_bits
        )
        self._a_torch_dtype = torch_dtype_map[w13_config.a_dtype]
        self._c_torch_dtype = torch_dtype_map[w13_config.c_dtype]
        self._down_a_torch_dtype = torch_dtype_map[w2_config.a_dtype]

    def process_input(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        quanted_input: torch.Tensor | None,
        input_scale: torch.Tensor | None = None,
        expert_tokens: torch.Tensor | None = None,
        activation: MoEActivation | None = None,
        scatter_idx: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        from vllm.model_executor.layers.quantization.utils.humming.activation import (
            get_humming_activation,
        )

        if input_scale is not None:
            assert scatter_idx is None
            if activation is not None:
                raise ValueError("Cannot apply activation to prequantized input")
            return inputs, input_scale, None

        quant_config = self.quant_config
        config = self.humming_configs[sublayer_name]
        prefix = "w1" if sublayer_name == "w13" else "w2"
        mode = config.input_quant_mode
        hadamard_block_size = getattr(quant_config, f"{prefix}_hadamard_block_size")
        has_input_processing = (
            mode.should_quantize
            or (hadamard_block_size is not None and hadamard_block_size > 1)
            or activation is not None
            or scatter_idx is not None
            or num_valid_tokens is not None
        )
        if not has_input_processing:
            # may_process_input would return the inputs unchanged, without scales.
            return inputs, None, None

        activation_kwargs = {}
        if activation is not None:
            activation_kwargs = get_humming_activation(
                activation, self.activation_config
            )

        scale = getattr(quant_config, f"{prefix}_input_scale")
        scale2 = getattr(quant_config, f"{prefix}_input_scale_2")
        layout = "grouped_mask" if self.is_batched() else "normal"
        if scatter_idx is not None:
            layout = "scatter"

        # Module attribute, not a function-level import: importing from the lazy
        # facade inside a hot function costs a failed `__path__` lookup per call.
        inputs, group_scales, token_scales = _hm.may_process_input(
            config,
            inputs=inputs,
            outputs=quanted_input,
            token_scales=scale2 if mode.has_secondary_scale else scale,
            hadamard_block_size=hadamard_block_size,
            layout=layout,
            expert_tokens=expert_tokens if layout == "grouped_mask" else None,
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
            **activation_kwargs,
        )
        input_scale = group_scales if mode.has_group_scale else token_scales
        input_scale_2 = token_scales if mode.has_secondary_scale else None
        return inputs, input_scale, input_scale_2

    def humming_forward(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor | None,
        outputs: torch.Tensor,
        input_scale_2: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        index = 1 if sublayer_name == "w13" else 2
        return _hm.humming_forward(
            self.humming_configs[sublayer_name],
            inputs=inputs,
            weight=weight,
            weight_scale=(
                self._expert_cache.pool_s13
                if sublayer_name == "w13"
                else self._expert_cache.pool_s2
            )
            if self._expert_cache is not None
            else getattr(self.quant_config, f"w{index}_scale"),
            zero_point=getattr(self.quant_config, f"w{index}_zp"),
            bias=getattr(self.quant_config, f"w{index}_bias"),
            weight_scale_2=getattr(self.quant_config, f"g{index}_alphas"),
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=outputs,
            locks=self.locks,
            **kwargs,
        )

    def _get_permute_scratch(self) -> MoEPermuteScratch | None:
        if not moe_permute_unpermute_supported():
            return None

        return get_moe_permute_scratch(
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
            device=torch.device(self.moe_config.device),
        )

    def get_global_valid_shape_m(self, topk_ids: torch.Tensor):
        ctx = get_forward_context()
        if ctx.dp_metadata is not None:
            num_tokens = ctx.dp_metadata.num_tokens_across_dp_cpu.sum().item()
            return num_tokens * self.moe_config.experts_per_token

        return topk_ids.size(0) * topk_ids.size(1)

    def estimate_local_valid_shape_m(self, topk_ids: torch.Tensor):
        # estimate shape_m for kernel tuning
        global_valid_shape_m = self.get_global_valid_shape_m(topk_ids)
        num_experts = self.num_experts
        global_num_experts = self.global_num_experts
        return math.ceil(global_valid_shape_m * num_experts / global_num_experts)

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        raise NotImplementedError

    @classmethod
    def is_batched(cls) -> bool:
        return cls.activation_format().is_batched

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        # Humming runs the input schema its weights are converted with. The
        # Humming quant method, VLLM_HUMMING_INPUT_QUANT_CONFIG and the W4A8
        # (INT4), MXFP4 and MXFP6 paths supply one; the FP8/NVFP4/MXFP8/INT8 oracles
        # convert checkpoint weights for unquantized activations.
        if (
            envs.VLLM_HUMMING_INPUT_QUANT_CONFIG
            or weight_key in (kInt4Static, kMxfp4Static, kMxfp6E2M3Static)
            or _is_supported_wna16_weight_key(weight_key)
            or _is_humming_quant_method()
        ):
            return activation_key
        return None

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if (
            activation_key is not None
            and activation_key.scale == kNvfp4Dynamic.scale
            and activation_key.dtype == kNvfp4Dynamic.dtype
            and activation_key.scale2 is not None
            and not activation_key.scale2.static
            and activation_key.scale2.group_shape == GroupShape.PER_TOKEN
            and activation_key.scale2.dtype == torch.float32
        ):
            activation_key = replace(activation_key, scale2=kStaticTensorScale)
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp4Dynamic),
            (kMxfp4Static, kMxfp8Dynamic),
            (kMxfp4Static, kFp8DynamicTokenSym),
            # MXFP4 weight (group-32 e8m0) with block-FP8 activation
            # (group-128 float32). Runs via WGMMA software dequant, so it
            # works on Hopper (SM90/H200) as well as Blackwell.
            (kMxfp4Static, kFp8Dynamic128Sym),
            # Packed MXFP6 E2M3 weight (compressed-tensors mxfp6-pack-quantized).
            (kMxfp6E2M3Static, None),
            (kMxfp6E2M3Static, kMxfp8Dynamic),
            (kNvfp4Static, None),
            (kNvfp4Static, kFp8DynamicTokenSym),
            (kMxfp8Static, None),
            (kMxfp8Static, kFp8DynamicTokenSym),
            (kFp8StaticChannelSym, None),
            (kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (kFp8Static128BlockSym, None),
            (kFp8Static128BlockSym, kFp8DynamicTokenSym),
            (kInt4Static, None),
            (kInt4Static, kFp8DynamicTokenSym),
            (kInt8Static, None),
            (kInt8Static, kFp8DynamicTokenSym),
            # Checkpoint-driven (weight, activation) pairs the dense/MoE oracles
            # pass. Humming defers input quant (see expects_unquantized_inputs),
            # so the activation key does not constrain support.
            # fp8 (compressed-tensors / native / modelopt)
            (kFp8StaticChannelSym, kFp8StaticTensorSym),
            (kFp8StaticChannelSym, kFp8Dynamic128Sym),
            (kFp8StaticTensorSym, None),
            (kFp8StaticTensorSym, kFp8DynamicTokenSym),
            (kFp8StaticTensorSym, kFp8StaticTensorSym),
            (kFp8StaticTensorSym, kFp8Dynamic128Sym),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            # int8 (compressed-tensors w8a8 / experts_int8)
            (kInt8StaticChannelSym, None),
            (kInt8StaticChannelSym, kInt8DynamicTokenSym),
            # nvfp4 (compressed-tensors / modelopt / quark)
            (kNvfp4Static, kNvfp4Dynamic),
            # mxfp8 (compressed-tensors / modelopt / online)
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A or (
            activation_key in (None, kFp8DynamicTokenSym, kInt8DynamicTokenSym)
            and _is_supported_wna16_weight_key(weight_key)
        )

    def _prequantizes_dispatch_activation(self) -> bool:
        """Whether the prepare/finalize step should quantize activations before
        the (EP all-to-all) dispatch instead of leaving it to Humming.

        This is enabled only for block-FP8 (group-128) activations: quantizing
        to FP8 before dispatch sends FP8 rather than BF16 over the interconnect,
        and Humming then consumes the pre-quantized FP8 + scale directly (see
        the apply() methods, which forward the dispatch scale into
        HummingExpertsBase.process_input, which is a
        no-op when an input scale is already supplied). The scale layout
        produced by vLLM's block-FP8 quantization ([M, K // 128] float32,
        row-major) matches what the Humming WGMMA grouped GEMM expects.
        """
        quant_config = self.quant_config
        return (
            quant_config.is_block_quantized
            and quant_config.quant_dtype == current_platform.fp8_dtype()
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        """Whether the prepare/finalize step should defer input quantization to
        the experts (by setting defer_input_quant=True and passing unquantized
        inputs).

        Humming normally quantizes inputs internally via
        HummingExpertsBase.process_input() in apply(), so we defer quantization
        (return True) to avoid quantizing twice -- once in prepare and once in
        Humming's apply().

        The exception is block-FP8 (group-128) activations, which are quantized
        before the dispatch to save interconnect bandwidth (see
        _prequantizes_dispatch_activation): for those we must NOT defer.
        """
        return not self._prequantizes_dispatch_activation()

    @staticmethod
    def _supports_current_device() -> bool:
        platform = current_platform
        return (
            has_humming()
            and platform.is_cuda()
            and platform.has_device_capability((7, 5))
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        meta1 = self.humming_configs["w13"]
        meta2 = self.humming_configs["w2"]

        assert meta1.num_experts == meta2.num_experts

        num_experts = (
            self.num_experts
            if self._expert_cache is not None
            else meta1.num_experts
        )
        top_k = topk_ids.size(1)
        assert w1.size(0) == num_experts
        assert w2.size(0) == num_experts

        if not self.is_batched():
            num_tokens = a1.size(0)
            assert topk_ids.size(0) == num_tokens
        else:
            assert a1.dim() == 3
            assert a1.size(0) == num_experts
            num_tokens = a1.size(1)

        intermediate_dim = meta2.shape_k - meta2.pad_shape_k
        hidden_dim = meta1.shape_k - meta1.pad_shape_k
        return num_experts, num_tokens, intermediate_dim, hidden_dim, top_k

    def get_buffer_metas(self, M: int, topk: int, activation: MoEActivation):
        num_experts = self.num_experts
        gate_up_dim = self._gate_up_dim
        intermediate_dim = self._intermediate_dim
        K = self._hidden_dim
        assert intermediate_dim == self.adjust_N_for_activation(gate_up_dim, activation)

        # hidden_states
        # -> quanted_gate_up_input (Hadamard + optional quantization)
        # -> gate_up_output
        # -> quanted_down_input (activation + Hadamard + optional quantization)
        # -> down_output
        # (-> output) (if not is_batched)
        # Neighboring nodes are required to utilize distinct workspaces.
        # The final output buffer is supplied by the modular kernel and may
        # alias workspace1.

        output_shape: tuple[int, ...]
        down_output_shape: tuple[int, ...]
        is_batched = self.is_batched()
        if is_batched:
            max_num_tokens = self.max_num_tokens
            num_dispatchers = self.num_dispatchers
            assert max_num_tokens is not None and num_dispatchers is not None
            real_shape_m = num_experts * max_num_tokens * num_dispatchers
            input_shape_m = real_shape_m
            output_shape = (num_experts, max_num_tokens * num_dispatchers, K)
            down_output_shape = output_shape
        else:
            real_shape_m = M * topk
            input_shape_m = M if self._indexed_input else real_shape_m
            output_shape = (M, K)
            down_output_shape = (real_shape_m, K)

        c_dtype = self._c_torch_dtype
        buffer_metas = {
            "quanted_gate_up_input": {
                "shape": (input_shape_m, self._gate_up_input_width),
                "dtype": self._a_torch_dtype,
            },
            "gate_up_output": {
                "shape": (real_shape_m, gate_up_dim),
                "dtype": c_dtype,
            },
            "quanted_down_input": {
                "shape": (real_shape_m, self._down_input_width),
                "dtype": self._down_a_torch_dtype,
            },
            "down_output": {"shape": down_output_shape, "dtype": c_dtype},
            "output": {"shape": output_shape, "dtype": c_dtype},
        }

        required_buffers = [
            "quanted_gate_up_input",
            "gate_up_output",
            "quanted_down_input",
            "down_output",
        ]

        # batched moe use down_output as output
        if not is_batched:
            required_buffers.append("output")

        return buffer_metas, required_buffers

    def _workspace_shapes(self, M: int, topk: int, activation: MoEActivation):
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)

        workspace1_nbytes = 0
        workspace2_nbytes = 0

        for index, name in enumerate(required_buffers[::-1]):
            buffer_meta = buffer_metas[name]
            nelement = math.prod(buffer_meta["shape"])
            nbytes = nelement * buffer_meta["dtype"].itemsize
            if index % 2 == 0:
                workspace1_nbytes = max(workspace1_nbytes, nbytes)
            else:
                workspace2_nbytes = max(workspace2_nbytes, nbytes)

        output_key = "down_output" if self.is_batched() else "output"
        output_shape = buffer_metas[output_key]["shape"]
        elem_size = self.moe_config.in_dtype.itemsize

        return (
            (workspace1_nbytes // elem_size,),
            (workspace2_nbytes // elem_size,),
            output_shape,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        if (
            not self.is_batched()
            and M > 4096
            and global_num_experts == local_num_experts
            and getattr(self, "_lora_context", None) is None
            and not self._uses_post_gemm2_hook(M)
            and (
                self._expert_cache is not None
                or (
                    self.supports_chunked_large_m
                    and _layer_major_prefill_enabled()
                )
            )
        ):
            ws1, ws2, _ = self._workspace_shapes(4096, topk, activation)
            return (ws1, ws2, (M, self._hidden_dim))
        return self._workspace_shapes(M, topk, activation)

    def prepare_buffers(
        self,
        workspace1: torch.Tensor,
        workspace2: torch.Tensor,
        M: int,
        topk: int,
        activation: MoEActivation,
    ) -> dict[str, torch.Tensor]:
        """Views of the intermediate buffers in the workspaces. The final
        output (`output`, or `down_output` when batched) is supplied by the
        modular kernel, so no view is made for it."""
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)
        buffers = {}
        for index, name in enumerate(required_buffers[::-1]):
            if index == 0:
                continue
            buffer_meta = buffer_metas[name]
            workspace = workspace1 if index % 2 == 0 else workspace2
            workspace = workspace.view(buffer_meta["dtype"])
            buffers[name] = _resize_cache(workspace, buffer_meta["shape"])

        return buffers

    # Note: apply method is implemented by subclasses following the
    # standard FusedMoEExpertsModular.apply signature

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        # Check the gemm type first: the base check warns about activation
        # quantization fallbacks of kernels it accepts.
        if cls._supports_current_device():
            assert hasattr(cls, "humming_gemm_type")
            gemm_type = cls.humming_gemm_type().value.lower()
            preferred_gemm_type = get_humming_moe_gemm_type(moe_config)
            if preferred_gemm_type.lower() != gemm_type:
                return False, (
                    f"preferred gemm type {preferred_gemm_type} != "
                    f"supported gemm type {gemm_type}"
                )
        return mk.FusedMoEExpertsModular.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )

    def apply_activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        valid_token_counts: torch.Tensor | None = None,
    ) -> None:
        activation_kwargs: dict[str, Any] = dict(
            activation=activation,
            input=input,
            output=output,
        )
        if valid_token_counts is not None:
            activation_kwargs["valid_token_counts"] = valid_token_counts
        self.activation(**activation_kwargs)


class HummingIndexedExperts(LoRAExpertsMixin, HummingExpertsBase):
    supports_chunked_large_m = True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @property
    def expects_unquantized_inputs(self) -> bool:
        # The w13 LoRA delta needs the unquantized input.
        return self._lora_context is not None or super().expects_unquantized_inputs

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.INDEXED

    def _moe_block_sizes(self, valid_shape_m: int) -> tuple[int, int]:
        moe_block_size = None
        for min_shape_m, max_shape_m, config in self.w13_tuning_config:
            if valid_shape_m > min_shape_m and valid_shape_m <= max_shape_m:
                moe_block_size = config["block_shape"][0]
                break
        if moe_block_size is None:
            logger.warning_once(
                "No tuning config found for shape %s, using default block_size=64",
                valid_shape_m,
            )
            moe_block_size = 64
        w2_block_size = 64
        for lower, upper, config in self.w2_tuning_config:
            if lower < valid_shape_m <= upper:
                w2_block_size = config["block_shape"][0]
                break
        return moe_block_size, w2_block_size

    def prepare_humming_moe_kwargs(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        fused_alignment: tuple | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], torch.Tensor | None]:
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        moe_block_size, w2_block_size = self._moe_block_sizes(valid_shape_m)

        use_scatter = False
        if expert_map is not None:
            num_sms = num_compute_units(topk_ids.get_device())
            use_scatter = topk_ids.numel() > 2 * num_sms

        # When DeepEP-v2 deferred globalization, fuse globalize + align + sort
        # into one launch (topk_ids globalized in place); else align only.
        rank_expert_offset = (
            expert_tokens_meta.rank_expert_offset
            if expert_tokens_meta is not None
            else None
        )
        psum = (
            expert_tokens_meta.psum_recv_per_rank
            if expert_tokens_meta is not None
            else None
        )
        if fused_alignment is not None:
            sorted_ids, expert_ids, num_tokens_padded = fused_alignment[:3]
            scatter_idx = None
        elif (
            current_platform.is_cuda()
            and rank_expert_offset is not None
            and psum is not None
        ):
            alignment = fused_globalize_align_block_size(
                recv_topk_idx=topk_ids,
                psum_recv_per_rank=psum,
                rank_expert_offset=rank_expert_offset,
                global_num_experts=self.global_num_experts,
                local_num_experts=self.num_experts,
                block_size=moe_block_size,
                return_scatter_idx=use_scatter,
            )
            _, sorted_ids, expert_ids, num_tokens_padded = alignment[:4]
            scatter_idx = alignment[4] if use_scatter else None
        else:
            alignment = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=moe_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
                return_scatter_idx=use_scatter,
            )
            sorted_ids, expert_ids, num_tokens_padded = alignment[:3]
            scatter_idx = alignment[3] if len(alignment) == 4 else None

        moe_common_kwargs = {
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": num_tokens_padded,
            "compute_config": self.compute_config_str,
            "valid_shape_m": valid_shape_m,
        }

        top_k = topk_ids.size(1)
        moe_kwargs1 = {"top_k": top_k, "tuning_config": self.w13_tuning_config_str}
        moe_kwargs2 = {"top_k": 1, "tuning_config": self.w2_tuning_config_str}
        moe_kwargs1.update(moe_common_kwargs)
        moe_kwargs2.update(moe_common_kwargs)

        if w2_block_size != moe_block_size:
            if fused_alignment is None:
                sorted_ids2, expert_ids2, num_tokens_padded2 = moe_align_block_size(
                    topk_ids=topk_ids,
                    block_size=w2_block_size,
                    num_experts=self.global_num_experts,
                    expert_map=expert_map,
                    ignore_invalid_experts=True,
                )
            else:
                sorted_ids2, expert_ids2, num_tokens_padded2 = fused_alignment[3:6]
            moe_kwargs2.update(
                sorted_ids=sorted_ids2,
                expert_ids=expert_ids2,
                num_tokens_padded=num_tokens_padded2,
            )
        self._w2_block_size = w2_block_size

        return moe_kwargs1, moe_kwargs2, scatter_idx

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming indexed experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into the `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input
        lora_context = self._lora_context

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        num_tokens, top_k = topk_ids.shape
        M = num_tokens

        # W10-44: Chunked multi-stream hybrid CUDA-graph decode (9 <= M <= 32).
        # Splits M into balanced <=MAX_M slices (e.g. 12->6+6, 16->8+8) so
        # M=12/16 decode graphs stay on GPU0+Vault hybrid kernels (zero PCIe
        # expert fetches/evictions, 100% Vault 0 prequeue M-match).
        if (
            lora_context is None
            and self._expert_cache is not None
            and expert_map is None
            and expert_tokens_meta is None
            and not self._uses_post_gemm2_hook(M)
            and self._expert_cache.can_chunked_hybrid_decode(
                M, hidden_states.size(-1)
            )
        ):
            max_m = self._expert_cache.hybrid_max_m
            n_chunks = (M + max_m - 1) // max_m
            base_m, rem_m = divmod(M, n_chunks)
            out_2d = output.view(M, -1)
            # Guard against modular_kernel's output-aliases-workspace contract:
            # if out_2d overlaps workspace13 (or workspace2), chunk ci>0 would
            # clobber earlier chunks' outputs at offset 0.
            out_ptr = out_2d.data_ptr()
            out_end = out_ptr + out_2d.numel() * out_2d.element_size()
            ws13 = workspace13
            ws13_nbytes = ws13.numel() * ws13.element_size()
            if (
                out_end > out_ptr
                and ws13_nbytes > 0
                and out_2d.device == ws13.device
                and out_ptr < ws13.data_ptr() + ws13_nbytes
                and ws13.data_ptr() < out_end
            ):
                ws13 = torch.empty_like(ws13)
            ws2 = workspace2
            ws2_nbytes = ws2.numel() * ws2.element_size()
            if (
                out_end > out_ptr
                and ws2_nbytes > 0
                and out_2d.device == ws2.device
                and out_ptr < ws2.data_ptr() + ws2_nbytes
                and ws2.data_ptr() < out_end
            ):
                ws2 = torch.empty_like(ws2)
            slice_a1q = (
                a1q_scale is not None
                and a1q_scale.ndim >= 1
                and a1q_scale.shape[0] == M
            )
            self._pre_dispatched_hit_topk_ids = None
            s = 0
            for ci in range(n_chunks):
                cm = base_m + (1 if ci < rem_m else 0)
                e = s + cm
                if ci > 0:
                    self._expert_cache.sync_layer_deferred_promo(
                        self._cache_layer_idx
                    )
                self.apply(
                    output=out_2d[s:e],
                    hidden_states=hidden_states[s:e],
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights[s:e],
                    topk_ids=topk_ids[s:e],
                    activation=activation,
                    global_num_experts=global_num_experts,
                    expert_map=None,
                    a1q_scale=a1q_scale[s:e] if slice_a1q else a1q_scale,
                    a2_scale=a2_scale,
                    workspace13=ws13,
                    workspace2=ws2,
                    expert_tokens_meta=None,
                    apply_router_weight_on_input=False,
                )
                s = e
            return

        use_hybrid_cpu = (
            lora_context is None
            and self._expert_cache is not None
            and expert_map is None
            and not self._uses_post_gemm2_hook(M)
            and self._expert_cache.can_hybrid_decode(
                M, hidden_states.size(-1)
            )
        )
        use_vault_prefill = (
            not use_hybrid_cpu
            and lora_context is None
            and self._expert_cache is not None
            and expert_map is None
            and not self._uses_post_gemm2_hook(M)
            and self._expert_cache.can_vault_prefill(M)
        )
        fused_alignment = None
        use_split_w2 = (
            not use_hybrid_cpu
            and self._expert_cache is not None
            and self._expert_cache.should_split_w2_fetch(M)
        )
        if use_hybrid_cpu:
            if self._pre_dispatched_hit_topk_ids is not None:
                topk_ids = self._pre_dispatched_hit_topk_ids
                self._pre_dispatched_hit_topk_ids = None
            else:
                valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
                moe_block_size, w2_block_size = self._moe_block_sizes(
                    valid_shape_m
                )
                topk_ids = self._expert_cache.prepare_layer_hybrid(
                    self._cache_layer_idx,
                    hidden_states,
                    topk_ids,
                    topk_weights,
                    moe_block_size=moe_block_size,
                    w2_block_size=w2_block_size,
                )
            fused_alignment = self._expert_cache.take_fused_alignment()
        elif use_vault_prefill:
            topk_ids = self._expert_cache.prepare_layer_prefill_with_vault(
                self._cache_layer_idx,
                hidden_states,
                topk_ids,
                topk_weights,
                defer_w2=use_split_w2,
            )
        else:
            self._pre_dispatched_hit_topk_ids = None
            if self._expert_cache is not None:
                self._expert_cache.prepare_layer(
                    self._cache_layer_idx, topk_ids, defer_w2=use_split_w2
                )

        if (
            not use_hybrid_cpu
            and lora_context is None
            and (
                self._expert_cache is not None
                or _layer_major_prefill_enabled()
            )
            and expert_map is None
            and not self._uses_post_gemm2_hook(M)
            and M > 4096
        ):
            # Chunked prefill: reuse the 4096-token workspaces per block.
            if not use_split_w2 and self._expert_cache is not None:
                self._expert_cache.maybe_prefetch_next_layer(
                    self._cache_layer_idx, M
                )
            if use_vault_prefill:
                output.zero_()
            for s in range(0, M, 4096):
                e = min(M, s + 4096)
                sub_bufs = self.prepare_buffers(
                    workspace13,
                    workspace2,
                    e - s,
                    top_k,
                    activation,
                )
                moe_kwargs1, moe_kwargs2, scatter_idx = (
                    self.prepare_humming_moe_kwargs(
                        topk_ids=topk_ids[s:e],
                        expert_map=None,
                        expert_tokens_meta=None,
                    )
                )
                if self._expert_cache is not None:
                    e1 = moe_kwargs1["expert_ids"]
                    e2 = moe_kwargs2["expert_ids"]
                    re1 = self._expert_cache.remap_expert_ids(
                        self._cache_layer_idx, e1
                    )
                    moe_kwargs1["expert_ids"] = re1
                    moe_kwargs2["expert_ids"] = (
                        re1
                        if e2 is e1
                        else self._expert_cache.remap_expert_ids(
                            self._cache_layer_idx, e2
                        )
                    )
                    sub_w1 = self._expert_cache.pool_w13
                    sub_w2 = self._expert_cache.pool_w2
                else:
                    sub_w1, sub_w2 = w1, w2
                inputs, input_scale, input_scale_2 = self.process_input(
                    "w13",
                    inputs=hidden_states[s:e],
                    input_scale=(
                        a1q_scale[s:e]
                        if a1q_scale is not None
                        else None
                    ),
                    quanted_input=sub_bufs.get(
                        "quanted_gate_up_input", None
                    ),
                )
                self.humming_forward(
                    "w13",
                    inputs=inputs,
                    weight=sub_w1,
                    input_scale=input_scale,
                    input_scale_2=input_scale_2,
                    outputs=sub_bufs["gate_up_output"],
                    **moe_kwargs1,
                )
                inputs, input_scale, input_scale_2 = self.process_input(
                    "w2",
                    inputs=sub_bufs["gate_up_output"],
                    quanted_input=sub_bufs["quanted_down_input"],
                    activation=activation,
                    scatter_idx=scatter_idx,
                )
                if s == 0 and use_split_w2 and self._expert_cache is not None:
                    self._expert_cache.wait_w2_ready()
                    self._expert_cache.maybe_prefetch_next_layer(
                        self._cache_layer_idx, M
                    )
                self.humming_forward(
                    "w2",
                    inputs=inputs,
                    weight=sub_w2,
                    input_scale=input_scale,
                    input_scale_2=input_scale_2,
                    outputs=sub_bufs["down_output"].view(
                        -1, hidden_states.size(-1)
                    ),
                    **moe_kwargs2,
                )
                moe_fused_mul_sum(
                    inputs=sub_bufs["down_output"].view(
                        e - s, top_k, -1
                    ),
                    topk_weights=topk_weights[s:e],
                    topk_ids=topk_ids[s:e],
                    expert_map=None,
                    outputs=output[s:e],
                )
            if use_vault_prefill:
                self._expert_cache.finish_layer_prefill_with_vault(
                    output, M
                )
            return

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            num_tokens,
            top_k,
            activation,
        )

        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
            topk_ids=topk_ids,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
            fused_alignment=fused_alignment,
        )

        if self._expert_cache is not None:
            if fused_alignment is None:
                e1 = moe_kwargs1["expert_ids"]
                e2 = moe_kwargs2["expert_ids"]
                re1 = self._expert_cache.remap_expert_ids(
                    self._cache_layer_idx, e1
                )
                moe_kwargs1["expert_ids"] = re1
                moe_kwargs2["expert_ids"] = (
                    re1
                    if e2 is e1
                    else self._expert_cache.remap_expert_ids(
                        self._cache_layer_idx, e2
                    )
                )
            w1 = self._expert_cache.pool_w13
            w2 = self._expert_cache.pool_w2

        if (
            not use_split_w2
            and not use_hybrid_cpu
            and self._expert_cache is not None
        ):
            self._expert_cache.maybe_prefetch_next_layer(
                self._cache_layer_idx, M
            )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
        )

        gate_up_output = buffers["gate_up_output"]
        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=gate_up_output,
            **moe_kwargs1,
        )

        down_input, down_activation = gate_up_output, activation
        if lora_context is not None:
            lora_meta = self.apply_w13_lora(
                lora_context,
                y=gate_up_output,
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_map=expert_map,
                num_tokens=num_tokens,
                top_k_num=top_k,
            )
            # The w2 LoRA reads the activation, which Humming would otherwise
            # fuse with quantizing the w2 input.
            down_input = gate_up_output.new_empty(
                (gate_up_output.size(0), self._intermediate_dim)
            )
            self.apply_activation(activation, down_input, gate_up_output)
            down_activation = scatter_idx = None

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=down_input,
            quanted_input=buffers["quanted_down_input"],
            activation=down_activation,
            scatter_idx=scatter_idx,
        )
        if use_split_w2 and not use_hybrid_cpu and self._expert_cache is not None:
            self._expert_cache.wait_w2_ready()
            self._expert_cache.maybe_prefetch_next_layer(
                self._cache_layer_idx, M
            )

        down_output = buffers["down_output"].view(num_tokens, top_k, -1)
        w2_out = down_output.view(-1, hidden_states.size(-1))
        sparse_w2_done = False
        w2_hcfg = self.humming_configs.get("w2")
        if (
            use_hybrid_cpu
            and lora_context is None
            and input_scale is None
            and input_scale_2 is None
            and self._expert_cache is not None
        ):
            from vllm.models.mistral.mistral5.nvidia.sm86_sparse_w2 import (
                is_mxfp4_w2_config,
                sparse_w2_forward,
            )

            w2_block_size = getattr(self, "_w2_block_size", 0)
            sparse_w2_done = (
                is_mxfp4_w2_config(w2_hcfg, self.quant_config)
                and w2_block_size > 0
                and sparse_w2_forward(
                    inputs,
                    moe_kwargs2["sorted_ids"],
                    moe_kwargs2["expert_ids"],
                    moe_kwargs2["num_tokens_padded"],
                    w2,
                    self._expert_cache.pool_s2,
                    w2_out,
                    M * top_k,
                    w2_block_size,
                )
            )
        if not sparse_w2_done:
            self.humming_forward(
                "w2",
                inputs=inputs,
                weight=w2,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=w2_out,
                **moe_kwargs2,
            )

        if lora_context is not None:
            sorted_ids, expert_ids, num_tokens_padded, token_lora_mapping = lora_meta
            self.apply_w2_lora(
                lora_context,
                y=down_output,
                x=down_input,
                # The router weights are applied to base and LoRA rows below.
                topk_weights=torch.ones_like(topk_weights),
                sorted_token_ids_lora=sorted_ids,
                expert_ids_lora=expert_ids,
                num_tokens_post_padded_lora=num_tokens_padded,
                token_lora_mapping=token_lora_mapping,
                num_tokens=num_tokens,
                top_k_num=top_k,
            )

        # expert_map masks any non-local id; num_valid_tokens bounds the
        # persistent kernel to the real token rows [0, num_recv) so the padding
        # tail is never iterated (CUDA-graph-safe device scalar).
        valid_tokens = None
        if expert_tokens_meta and expert_tokens_meta.psum_recv_per_rank is not None:
            valid_tokens = expert_tokens_meta.psum_recv_per_rank[-1:]

        if self._uses_post_gemm2_hook(M):
            if valid_tokens is not None:
                raise NotImplementedError(
                    "post_gemm2_hook does not support deferred-globalization dispatch."
                )
            self._run_post_gemm2_hook(
                route_major_moe_output(
                    buffers["down_output"], topk_weights, topk_ids, expert_map
                ),
                output,
            )
            return

        if use_vault_prefill:
            output.zero_()

        use_fused_hybrid_epilogue = (
            use_hybrid_cpu
            and not use_vault_prefill
            and expert_map is None
            and valid_tokens is None
            and M <= 4
            and top_k <= 16
            and down_output.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and topk_weights.dtype == torch.float32
            and topk_ids.dtype == torch.int32
            and down_output.is_contiguous()
            and output.is_contiguous()
            and topk_weights.is_contiguous()
            and topk_ids.is_contiguous()
            and os.getenv("VLLM_HUMMING_FUSED_EPILOGUE", "1").strip().lower()
            in ("1", "true", "yes")
        )
        if use_fused_hybrid_epilogue:
            self._expert_cache.finish_layer_hybrid_fused(
                self._cache_layer_idx,
                down_output,
                topk_weights,
                topk_ids,
                output,
                M,
            )
        else:
            moe_fused_mul_sum(
                inputs=down_output,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                expert_map=expert_map,
                outputs=output,
                num_valid_tokens=valid_tokens,
            )

            if use_vault_prefill:
                self._expert_cache.finish_layer_prefill_with_vault(output, M)

            if use_hybrid_cpu:
                self._expert_cache.finish_layer_hybrid(
                    self._cache_layer_idx, output, M
                )


class HummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_CONTIGUOUS

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch. It is permuted alongside
        the tokens by moe_permute and forwarded to may_quant_input so Humming
        skips the redundant w13 quantization. The output is written into the
        `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input

        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        scratch = self._get_permute_scratch()
        if a1q_scale is None:
            assert scratch is not None
            scatter_metadata = moe_prepare_scatter(topk_ids, expert_map, scratch)
            expert_offsets, scatter_idx = scatter_metadata
            inv_perm = scatter_idx.flatten()
            # Bound the dynamic input quantization to the valid routes. Rows
            # past expert_offsets[-1] belong to non-local experts or to invalid
            # routes (e.g. -1 for padding tokens), with or without expert_map.
            num_valid_tokens = expert_offsets[-1:]
        else:
            # Prequantized inputs skip w13 quantization, so its buffer is free
            # to hold the permuted hidden states.
            permuted_hidden_states = buffers["quanted_gate_up_input"]
            assert permuted_hidden_states.dtype == hidden_states.dtype
            hidden_states, a1q_scale, expert_offsets, inv_perm, _ = moe_permute(
                hidden_states=hidden_states,
                a1q_scale=a1q_scale,
                topk_ids=topk_ids,
                n_expert=global_num_experts,
                n_local_expert=self.num_experts,
                expert_map=expert_map,
                permuted_hidden_states=permuted_hidden_states,
                scratch=scratch,
            )
            scatter_idx = None
            num_valid_tokens = None

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            activation=activation,
            num_valid_tokens=expert_offsets[-1:],
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=self.w2_tuning_config_str,
        )

        if self._uses_post_gemm2_hook(topk_ids.size(0)):
            self._run_post_gemm2_hook(
                permuted_moe_output(
                    buffers["down_output"], topk_weights, topk_ids, expert_map, inv_perm
                ),
                output,
            )
            return

        moe_unpermute(
            out=output,
            permuted_hidden_states=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            inv_permuted_idx=inv_perm,
            expert_first_token_offset=expert_offsets,
        )


class BatchedHummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_MASKED

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming batched grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into the `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input
        assert expert_tokens_meta is not None

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        # Keep the (batched) block-FP8 scale row-aligned with the flattened
        # [num_experts * max_tokens, K] hidden states above.
        if a1q_scale is not None and a1q_scale.dim() == 3:
            a1q_scale = a1q_scale.view(-1, a1q_scale.size(-1))
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        expert_num_tokens = expert_tokens_meta.expert_num_tokens

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            expert_tokens=expert_num_tokens,
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            expert_tokens=expert_num_tokens,
            activation=activation,
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=output.view(-1, hidden_states.size(-1)),
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w2_tuning_config_str,
        )
