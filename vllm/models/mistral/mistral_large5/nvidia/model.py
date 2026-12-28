# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native Mistral Large 5 (ML5) model implementation for NVIDIA GPUs.

Implements ML5's hybrid architecture purely on vLLM's modeling, attention,
linear-attention, MoE, and quantization stacks:

- 3-stream wide residual connections (`WideResidualConnection` / `WideResidualReadout`)
  with fused write + next-read + RMSNorm + MXFP8 input quantization.
- Hybrid GDP linear-attention (`MistralGDPAttention`) and DSA sparse MQA
  (`MistralSparseMQAAttention` + `MistralLarge5Indexer`) blocks.
- Clamped squared-ReLU dense FFNs (`ClampedReLU2FeedForward`) and shortcut
  latent MoE (`MistralLatentMoE`) blocks.
- Consolidated Mistral sublayer weight loading with on-the-fly BF16 +
  `qscale_weight` -> MXFP8 + UE8M0 conversion.
- Multimodal Pixtral wrapper (`MistralLarge5ForConditionalGeneration`).
"""

from collections.abc import Callable, Iterable, Sequence
from typing import ClassVar, cast

import regex as re
import os
import numpy as np
import torch
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs

from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import VllmConfig
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.distributed import (
    get_pp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsMambaPrefixCaching,
    SupportsPP,
)
from vllm.model_executor.models.pixtral import (
    PixtralDummyInputsBuilder,
    PixtralForConditionalGeneration,
    PixtralMultiModalProcessor,
    PixtralProcessingInfo,
    VisionLanguageAdapter,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_layers,
    maybe_prefix,
)
from vllm.models.mistral.common.layer_pattern import (
    MistralLarge5LayerSpec,
    blocks_of_sublayers,
    get_ml5_layer_specs,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    is_fused_allreduce_wide_residual_enabled,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.indexer import (
    packed_hybrid_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.moe import (
    MistralLatentMoE,
    _latent_up,
)
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_MXFP4_MOE_METHODS,
)
from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
    RoutedMoEOverlap,
    make_routed_moe_stream,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    LocalPrologue,
    SPResidual,
    gather_mxfp8,
    make_sp_residual,
    maybe_scatter_sublayer,
    sp_residual_ops,
    sp_shard,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.models.mistral.mistral_large5.nvidia.freeweights import (
    apply_freeweights,
    get_freeweights_config,
    load_freeweights_layer_basis,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
    wide_reads,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name

logger = init_logger(__name__)

_SUBLAYER_WEIGHT = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_VISION_ONLY_PREFIXES = (
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert power-of-two FP32 MXFP8 scales into E8M0 uint8 exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if scale_f32.device.type == "cpu":
        # Positive normal power-of-two IEEE-754 float32 has sign=0, mantissa=0,
        # and biased exponent in [1, 254].
        assert torch.all((bits & 0x807FFFFF) == 0).item(), (
            "MXFP8 weight scales must be positive powers of 2"
        )
        exp = (bits >> 23) & 0xFF
        assert torch.all((exp >= 1) & (exp <= 254)).item(), (
            "MXFP8 scale exponent out of E8M0 range"
        )
        return exp.to(torch.uint8)
    # On accelerator, avoid per-tensor host syncs during 77k-tensor loads.
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight using its FP32 or E8M0 uint8 block scale."""
    m, n = scale.shape
    assert weight.shape[0] % m == 0 and weight.shape[1] % n == 0, (
        f"Weight shape {tuple(weight.shape)} is not divisible by scale shape "
        f"{tuple(scale.shape)}"
    )
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(MXFP8_VALUE_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    return qweight, e8m0


def dequantize_fp8_weight_to_bf16(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize an FP8 weight + block/tensor scale (FP32 or E8M0) to BF16."""
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def _make_empty_wide_residual_intermediate_tensors_factory(
    hidden_size: int,
    num_residual_streams: int,
    residual_in_fp32: bool,
):
    width = hidden_size * num_residual_streams

    def make_empty_intermediate_tensors(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        stream_dtype = torch.float32 if residual_in_fp32 else dtype
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, width), dtype=stream_dtype, device=device
                )
            }
        )

    return make_empty_intermediate_tensors


def _map_ml5_layer_subname(rest: str) -> str:
    """Map a Mistral consolidated per-sublayer parameter path to vLLM-native names."""
    conn_match = _CONNECTION_LOGIT.match(rest)
    if conn_match is not None:
        branch, kind = conn_match.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"
    return rest


def map_ml5_weight_name(name: str, sublayer_blocks: Sequence[int]) -> str | None:
    """Map a Mistral consolidated ML5 weight name to `MistralLarge5ForCausalLM`."""
    if name.startswith("mtp_") or ".image_tokens_fake_quantizer" in name:
        return None
    if name.startswith(_VISION_ONLY_PREFIXES):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    match = _SUBLAYER_WEIGHT.match(name)
    if match is not None:
        sublayer_idx = int(match.group(1))
        if sublayer_idx >= len(sublayer_blocks):
            raise ValueError(
                f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                f"length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sublayer_idx]
        mapped_rest = _map_ml5_layer_subname(match.group(2))
        return f"model.layers.{block_idx}.{mapped_rest}"

    return name


class MistralLarge5DecoderLayer(nn.Module):
    """One fused ML5 wide-residual block: mixer (GDP or DSA) + optional FFN/MoE."""

    # Attached by `make_sp_residual` when local prologue is active.
    sp_residual_local_prologue: LocalPrologue | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        spec: MistralLarge5LayerSpec,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor | None,
        fuse_wide_ar: bool,
        moe_side_stream: torch.cuda.Stream | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        _, self._fw_strength, self._fw_mode = get_freeweights_config()
        fw_dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
        fw_basis = load_freeweights_layer_basis(layer_idx, device=fw_dev)
        if fw_basis is not None:
            self.register_buffer("_fw_basis", fw_basis, persistent=False)
        else:
            self._fw_basis = None
        self._fw_strength_buf: torch.Tensor | None = None
        self.hidden_size = config.hidden_size
        self.fuse_wide_ar = fuse_wide_ar
        self.routed_moe_overlap: RoutedMoEOverlap | None = None
        num_streams = config.num_residual_streams
        max_forget = config.wide_residual_max_forget

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(num_streams, max_forget)

        self.post_attention_layernorm: RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward | None = None
        if spec.has_ffn:
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(num_streams, max_forget)
            if spec.is_moe:
                self.mlp = MistralLatentMoE(
                    vllm_config=vllm_config,
                    config=config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )
                if moe_side_stream is not None:
                    self.routed_moe_overlap = RoutedMoEOverlap.register(
                        self.mlp.experts,
                        moe_side_stream,
                        prefix,
                        vllm_config.compilation_config,
                        self.mlp.routed_prologue,
                        self.mlp.routed_epilogue,
                        self.mlp.latent_size,
                    )
                    if self.routed_moe_overlap is not None:
                        self.mlp.shared_experts.w2.reduce_results = False
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )

        mixer_reduce = self.routed_moe_overlap is None and not self.fuse_wide_ar
        self.self_attn: MistralGDPAttention | MistralSparseMQAAttention
        if spec.is_linear_attention:
            self.self_attn = MistralGDPAttention(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )
        else:
            assert topk_indices_buffer is not None, (
                "Sparse MQA layer requires a shared topk_indices_buffer"
            )
            self.self_attn = MistralSparseMQAAttention(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                has_indexer=spec.has_indexer,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )

        # Populated by MistralLarge5Model to fuse this block's final write with
        # the next block's reads (or the final readout on the last block).
        self.next_wide_reads: Callable[[], tuple[WideRead, ...]] | None = None

    def sp_residual_mxfp8_readers(
        self,
    ) -> tuple[nn.Module | None, nn.Module | None]:
        """Single-reader MXFP8 projections for `sp_residual`'s local prologue."""
        mixer: nn.Module | None = None
        if (
            isinstance(self.self_attn, MistralSparseMQAAttention)
            and self.self_attn.indexer is None
        ):
            mixer = self.self_attn.qkv_proj
        ffn: nn.Module | None = None
        if isinstance(self.mlp, MistralLatentMoE):
            ffn = self.mlp.shared_experts.w1
        elif isinstance(self.mlp, ClampedReLU2FeedForward):
            ffn = self.mlp.w1
        return mixer, ffn

    def input_reads(self) -> tuple[WideRead, ...]:
        """Wide-residual reads consumed at the start of this block."""
        if isinstance(self.self_attn, MistralGDPAttention):
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.wqkv_gate,
            )
        elif self.self_attn.indexer is None:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.qkv_proj,
                store_normed=False,
            )
        else:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
            )

        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            shortcut_read = WideRead(
                self.mlp.shortcut_wide_residual,
                self.mlp.shortcut_norm,
                self.mlp.routed_expert_down_proj,
            )
            return (mixer_read, shortcut_read)
        return (mixer_read,)

    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None = None,
        *,
        sp_residual: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        num_tokens = positions.shape[-1]
        gather: Callable[[torch.Tensor], torch.Tensor] | None = None
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None
        local: LocalPrologue | None = None
        if sp_residual:
            gather, scatter = sp_residual_ops(num_tokens)
            local = self.sp_residual_local_prologue
            if local is not None and num_tokens < local.min_tokens:
                local = None
        reduce_update = self.fuse_wide_ar and not sp_residual
        overlap = self.routed_moe_overlap

        def reads_for(reads: tuple[WideRead, ...]) -> tuple[WideRead, ...]:
            if gather is None:
                return reads
            return tuple(WideRead(read.readout, read.norm) for read in reads)

        def stored_normed(result: WideReadResult) -> torch.Tensor:
            assert result[0] is not None, "SP residual reads store the normed rows"
            return result[0]

        if block_input is None:
            _, block_input = wide_reads(residual_streams, reads_for(self.input_reads()))

        normed: torch.Tensor | None
        linear_input: torch.Tensor | QuantizedActivation
        if gather is not None:
            normed_mixer = stored_normed(block_input[0])
            if local is not None and local.mxfp8_mixer:
                normed = None
                linear_input = gather_mxfp8(normed_mixer, num_tokens)
            else:
                gathered = gather(normed_mixer)
                normed = gathered
                linear_input = gathered
        else:
            normed, linear_input = block_input[0]

        quant_data: torch.Tensor | None = None
        quant_scale: torch.Tensor | None = None
        if overlap is not None and gather is not None:
            assert isinstance(self.mlp, MistralLatentMoE)
            layer_name = _encode_layer_name(overlap.name)
            overlap_shortcut, router_logits = self.mlp.sp_routed_prologue(
                stored_normed(block_input[1]),
                gather,
                local is not None and local.local_moe,
            )
            token = torch.ops.vllm.mistral_large5_routed_moe_fork_routed(
                overlap_shortcut, router_logits, layer_name
            )
        elif overlap is not None:
            layer_name = _encode_layer_name(overlap.name)
            normed_shortcut, overlap_down_proj_input = block_input[1]
            assert normed_shortcut is not None, "The router reads the normed shortcut"
            overlap_shortcut = normed_shortcut
            if isinstance(overlap_down_proj_input, QuantizedActivation):
                quant_data = overlap_down_proj_input.data
                quant_scale = overlap_down_proj_input.scale
            # Run the tiny prologue/topk/doorbell on the high-priority main
            # stream before the mixer, so the CPU pool starts on missed
            # experts during attention; the expert kernels stay on the side
            # stream.
            early_routed = None
            if (isinstance(self.mlp, MistralLatentMoE) and
                    not in_piecewise_cudagraph() and
                    not torch.compiler.is_compiling() and
                    not BreakableCUDAGraphCapture.is_active()):
                early_routed = self.mlp.maybe_early_cpu_doorbell(
                    normed_shortcut, overlap_down_proj_input
                )
            if early_routed is not None:
                routed_input, router_logits = early_routed
                token = torch.ops.vllm.mistral_large5_routed_moe_fork_routed(
                    routed_input, router_logits, layer_name
                )
            else:
                token = torch.ops.vllm.mistral_large5_routed_moe_fork(
                    overlap_shortcut,
                    linear_input.data
                    if isinstance(linear_input, QuantizedActivation)
                    else linear_input,
                    quant_data,
                    quant_scale,
                    layer_name,
                )

        early_routed: tuple[torch.Tensor, torch.Tensor] | None = None
        if (
            overlap is None
            and gather is None
            and isinstance(self.mlp, MistralLatentMoE)
        ):
            early_shortcut, early_down_in = block_input[1]
            assert early_shortcut is not None
            early_routed = self.mlp.maybe_early_cpu_doorbell(
                early_shortcut, early_down_in
            )

        if isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            mixer_output = self.self_attn(
                positions, normed, qkv_gate_input=linear_input
            )
        else:
            mixer_output = self.self_attn(linear_input, normed_hidden_states=normed)

        connection = self.attention_wide_residual
        update = (
            maybe_scatter_sublayer(self.self_attn, mixer_output, scatter)
            if scatter is not None
            else mixer_output
        )
        if self._fw_basis is not None and not getattr(
            self, "_loop_pass2_active", False
        ):
            if self._fw_basis.device != update.device or self._fw_basis.dtype != update.dtype:
                self._fw_basis = self._fw_basis.to(device=update.device, dtype=update.dtype)
            update = apply_freeweights(
                update,
                self._fw_basis,
                self._fw_strength,
                self._fw_mode,
                strength_buf=self._fw_strength_buf,
            )
        if overlap is not None:
            torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                overlap_shortcut, mixer_output, layer_name, 1
            )
            if not reduce_update and scatter is None:
                update = tensor_model_parallel_all_reduce(update)
                if overlap.runs_side_all_reduce:
                    torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                        overlap_shortcut, update, layer_name, 2
                    )

        extra_update: torch.Tensor | None = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            if gather is not None:
                ffn_read = WideRead(
                    self.ffn_wide_residual, self.post_attention_layernorm
                )
            else:
                ffn_w1 = (
                    self.mlp.shared_experts.w1
                    if isinstance(self.mlp, MistralLatentMoE)
                    else self.mlp.w1
                )
                ffn_read = WideRead(
                    self.ffn_wide_residual,
                    self.post_attention_layernorm,
                    ffn_w1,
                    store_normed=False,
                )
            residual_streams, (ffn_result,) = connection.write_and_read(
                residual_streams,
                update,
                None,
                (ffn_read,),
                reduce_update=reduce_update,
            )
            if overlap is not None and reduce_update and overlap.runs_side_all_reduce:
                torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                    overlap_shortcut, residual_streams, layer_name, 2
                )
            if gather is not None:
                normed_ffn = stored_normed(ffn_result)
                ffn_input: torch.Tensor | QuantizedActivation = (
                    gather_mxfp8(normed_ffn, num_tokens)
                    if local is not None and local.mxfp8_ffn
                    else gather(normed_ffn)
                )
            else:
                ffn_input = ffn_result[1]
            connection = self.ffn_wide_residual
            if isinstance(self.mlp, MistralLatentMoE):
                if overlap is not None:
                    shared_output = self.mlp.shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            None,
                            None,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_expert_norm(
                            scatter(routed_output)
                        )
                        routed_output = _latent_up(
                            self.mlp.routed_expert_up_proj, routed_output
                        )
                    elif overlap.runs_side_all_reduce:
                        routed_output, shared_output = (
                            torch.ops.vllm.mistral_large5_routed_moe_join_ordered(
                                token,
                                overlap_shortcut,
                                quant_data,
                                quant_scale,
                                shared_output,
                                layer_name,
                                self.hidden_size,
                                not reduce_update,
                            )
                        )
                    else:
                        if not reduce_update:
                            shared_output = tensor_model_parallel_all_reduce(
                                shared_output
                            )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            quant_data,
                            quant_scale,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_epilogue(
                            routed_output, reduced=False
                        )
                else:
                    use_local_moe = (
                        gather is not None and local is not None and local.local_moe
                    )
                    if gather is not None:
                        shortcut = stored_normed(block_input[1])
                        if not use_local_moe:
                            shortcut = gather(shortcut)
                        down_proj_input: torch.Tensor | QuantizedActivation = shortcut
                    else:
                        shortcut_opt, down_proj_input = block_input[1]
                        assert shortcut_opt is not None
                        shortcut = shortcut_opt
                    routed_output, shared_output = self.mlp(
                        ffn_input,
                        shortcut,
                        down_proj_input,
                        scatter=scatter,
                        gather_routed=gather if use_local_moe else None,
                        early_routed=early_routed,
                    )
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                if reduce_update:
                    update, extra_update = shared_output, routed_output
                else:
                    update, extra_update = routed_output, shared_output
            else:
                update = self.mlp(ffn_input)
                if scatter is not None:
                    update = maybe_scatter_sublayer(self.mlp, update, scatter)

        if (
            self._fw_basis is not None
            and self.mlp is not None
            and not getattr(self, "_loop_pass2_active", False)
        ):
            if self._fw_basis.device != update.device or self._fw_basis.dtype != update.dtype:
                self._fw_basis = self._fw_basis.to(device=update.device, dtype=update.dtype)
            update = apply_freeweights(
                update,
                self._fw_basis,
                self._fw_strength,
                self._fw_mode,
                strength_buf=self._fw_strength_buf,
            )
            if extra_update is not None:
                extra_update = apply_freeweights(
                    extra_update,
                    self._fw_basis,
                    self._fw_strength,
                    self._fw_mode,
                    strength_buf=self._fw_strength_buf,
                )
        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        return connection.write_and_read(
            residual_streams,
            update,
            extra_update,
            reads_for(self.next_wide_reads()),
            reduce_update=reduce_update,
        )


@support_torch_compile
class MistralLarge5Model(nn.Module, EagleModelMixin):
    """ML5 decoder trunk with wide-residual streams and hybrid GDP/DSA blocks."""

    sp_residual: SPResidual | None = None
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layer_specs = get_ml5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))
        self._aux_dtype = vllm_config.model_config.dtype
        self._aux_tap_mode = os.environ.get(
            "VLLM_ML5_AUX_TAP_MODE", "readout"
        ).strip().lower()

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.topk_indices_buffer: torch.Tensor | None = None
        if any(spec.use_sparse for spec in self.layer_specs):
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.topk_indices_buffer = torch.empty(
                max_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )

        parallel_config = vllm_config.parallel_config
        fuse_wide_ar = is_fused_allreduce_wide_residual_enabled(
            config.hidden_size,
            tp_size=parallel_config.tensor_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
        )
        if fuse_wide_ar:
            fuse_wide_ar = warmup_fused_allreduce_wide_residual(
                hidden_size=config.hidden_size,
                num_streams=self.num_residual_streams,
                has_mxfp8=vllm_config.quant_config is not None,
            )
        moe_side_stream = make_routed_moe_stream(vllm_config)

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs),
            lambda prefix: MistralLarge5DecoderLayer(
                vllm_config=vllm_config,
                config=config,
                spec=self.layer_specs[int(prefix.rsplit(".", 1)[-1])],
                layer_idx=int(prefix.rsplit(".", 1)[-1]),
                topk_indices_buffer=self.topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                moe_side_stream=moe_side_stream,
                prefix=prefix,
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )

        if get_pp_group().is_last_rank or (
            vllm_config.speculative_config is not None
            and vllm_config.speculative_config.uses_aux_hidden_states
        ):
            self.wide_residual_readout = WideResidualReadout(
                self.num_residual_streams
            )
        else:
            self.wide_residual_readout = PPMissingLayer()

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        # Wire cross-block wide-residual write+read fusion.
        for idx in range(self.start_layer, self.end_layer - 1):
            cur_layer = cast(MistralLarge5DecoderLayer, self.layers[idx])
            next_layer = cast(MistralLarge5DecoderLayer, self.layers[idx + 1])
            cur_layer.next_wide_reads = next_layer.input_reads
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            last_layer = cast(
                MistralLarge5DecoderLayer, self.layers[self.end_layer - 1]
            )
            last_layer.next_wide_reads = lambda: (
                WideRead(self.wide_residual_readout, self.norm),
            )

        self.sp_residual = make_sp_residual(vllm_config, self)

        from vllm.models.mistral.mistral_large5.nvidia.loop_core import (
            LoopCoreConfig,
            Mistral5LoopCoreController,
        )

        loop_cfg = LoopCoreConfig.from_env(len(self.layer_specs))
        if (
            loop_cfg.enabled
            and loop_cfg.start_layer >= self.start_layer
            and loop_cfg.end_layer <= self.end_layer
        ):
            num_routed = getattr(
                config,
                "num_routed_experts",
                getattr(config, "n_routed_experts", 512),
            )
            self._loop_core: Mistral5LoopCoreController | None = (
                Mistral5LoopCoreController(
                    loop_cfg,
                    hidden_size=config.hidden_size,
                    num_residual_streams=self.num_residual_streams,
                    device=current_platform.device_type,
                    num_experts=int(num_routed) if num_routed else 512,
                )
            )
            self._loop_core.preallocate_buffers(self.layers)
        else:
            self._loop_core = None

        self.make_empty_intermediate_tensors = (
            _make_empty_wide_residual_intermediate_tensors_factory(
                config.hidden_size,
                self.num_residual_streams,
                self.residual_in_fp32,
            )
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _read_aux_hidden_state(
        self,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None,
    ) -> torch.Tensor:
        mode = self._aux_tap_mode
        if mode == "mean":
            return (
                residual_streams.unflatten(-1, (self.num_residual_streams, -1))
                .mean(dim=-2)
                .to(self._aux_dtype)
            )
        if mode == "sum":
            return (
                residual_streams.unflatten(-1, (self.num_residual_streams, -1))
                .sum(dim=-2)
                .to(self._aux_dtype)
            )
        if (
            mode == "readout_normed"
            and block_input is not None
            and block_input[0][0] is not None
        ):
            return block_input[0][0].to(self._aux_dtype)
        return self.wide_residual_readout.read(residual_streams).to(self._aux_dtype)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> (
        torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]
    ):
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            if self.residual_in_fp32:
                hidden_states = hidden_states.float()
            residual_streams = hidden_states.repeat(1, self.num_residual_streams)
        else:
            assert intermediate_tensors is not None
            residual_streams = intermediate_tensors["hidden_states"]

        num_tokens = positions.shape[-1]
        if self.sp_residual is not None and self.sp_residual.applies(num_tokens):
            residual_streams = sp_shard(residual_streams)
            with self.sp_residual.active():
                block_input: tuple[WideReadResult, ...] | None = None
                for idx in range(self.start_layer, self.end_layer):
                    layer = self.layers[idx]
                    residual_streams, block_input = layer(
                        positions, residual_streams, block_input, sp_residual=True
                    )
            assert block_input is not None and block_input[0][0] is not None
            gather, _ = sp_residual_ops(num_tokens)
            return gather(block_input[0][0])

        aux_hidden_states: list[torch.Tensor] = []
        block_input = None
        loop_core = getattr(self, "_loop_core", None)
        loop_active = loop_core is not None and loop_core.should_loop_batch(
            num_tokens
        )
        loop_pass1_only = (
            loop_active
            and getattr(loop_core, "_force_pass2_mode", None) == "pass1"
        )
        loop_entry_streams: torch.Tensor | None = None
        loop_mid_streams: torch.Tensor | None = None
        if loop_active and not loop_pass1_only:
            assert loop_core is not None
            loop_core.attach_pass1_topk_capture(self.layers, num_tokens)
        try:
            for idx in range(self.start_layer, self.end_layer):
                if (
                    loop_active
                    and not loop_pass1_only
                    and idx == loop_core.start_layer
                ):
                    loop_entry_streams = residual_streams.clone()
                layer = self.layers[idx]
                residual_streams, block_input = layer(
                    positions, residual_streams, block_input
                )
                if (
                    loop_active
                    and not loop_pass1_only
                    and idx == loop_core.midpoint_layer
                ):
                    loop_mid_streams = residual_streams.clone()
                if loop_active and idx == loop_core.end_layer - 1:
                    if loop_pass1_only:
                        assert loop_core is not None
                        if loop_core.cfg.conditional:
                            loop_core.record_halt_prob(residual_streams)
                    else:
                        assert loop_entry_streams is not None
                        loop_core.clear_pass1_topk_capture(self.layers)
                        residual_streams, block_input = loop_core.run_pass2(
                            self.layers,
                            positions,
                            loop_entry_streams,
                            residual_streams,
                            block_input,
                            pass1_mid_streams=loop_mid_streams,
                        )
                elif (
                    loop_core is not None
                    and not loop_active
                    and loop_core.cfg.conditional
                    and idx == loop_core.end_layer - 1
                ):
                    loop_core.observe_prefill_exit(residual_streams[-1:])
                if (
                    self.aux_hidden_state_layers
                    and (idx + 1) >= self._aux_first_local_layer
                    and (idx + 1) in self.aux_hidden_state_layers
                ):
                    aux_hidden_states.append(
                        self._read_aux_hidden_state(
                            residual_streams, block_input
                        )
                    )
        finally:
            if loop_active:
                assert loop_core is not None
                loop_core.clear_pass1_topk_capture(self.layers)

        if not get_pp_group().is_last_rank:
            if self.aux_hidden_state_layers:
                return IntermediateTensors(
                    {
                        "hidden_states": residual_streams,
                        **self.pack_local_aux_hidden_states(aux_hidden_states),
                    }
                )
            return IntermediateTensors({"hidden_states": residual_streams})

        if block_input is not None:
            output = block_input[0][0]
            assert output is not None
        else:
            output = self.wide_residual_readout.read_normed(
                residual_streams, self.norm
            )

        if self.aux_hidden_state_layers:
            return output, aux_hidden_states
        return output


class MistralLarge5HybridState(HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    """Linear-attention state layout & hybrid block packing for ML5."""

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MistralGDPAttention.state_dtype(
            cast(torch.dtype, vllm_config.model_config.dtype),
            vllm_config.cache_config,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return MistralGDPAttention.state_shape(
            vllm_config.model_config.hf_text_config,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.num_speculative_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        return packed_hybrid_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )


def _linear_precision_sets_for_module(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Classify checkpoint-expanded layer paths by target weight precision."""
    mxfp8_linears: set[str] = set()
    bf16_linears: set[str] = set()
    mxfp8_moe_prefixes: set[str] = set()
    mxfp4_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase):
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            expanded = [f"{parent}{dot}{shard}" for shard in shards]
            if isinstance(module.quant_method, UnquantizedLinearMethod):
                bf16_linears.update(expanded)
            elif hasattr(module, "weight") and module.weight.dtype == MXFP8_VALUE_DTYPE:
                mxfp8_linears.update(expanded)
        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):
            mxfp4_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp4_moe_prefixes.add(name.removesuffix("routed_experts"))
        elif (
            hasattr(module, "w13_weight")
            and module.w13_weight.dtype == MXFP8_VALUE_DTYPE
        ):
            mxfp8_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp8_moe_prefixes.add(name.removesuffix("routed_experts"))
    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears


def prepare_ml5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Convert BF16 + FP32 `qscale_weight` pairs on the fly with CPU staging."""
    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)

    pending_bf16: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    already_fp8: set[str] = set()
    already_bf16: set[str] = set()
    pending_bf16_fp8_weights: dict[str, torch.Tensor] = {}
    pending_bf16_scales: dict[str, torch.Tensor] = {}

    for raw_name, tensor in weights:
        mapped_name = map_name(raw_name)
        if mapped_name is None:
            continue

        layer, _, leaf = mapped_name.rpartition(".")
        is_mxfp8_target = layer in mxfp8_linears or (
            bool(mxfp8_moe_prefix_tuple) and layer.startswith(mxfp8_moe_prefix_tuple)
        )

        if is_mxfp8_target:
            if leaf == "qscale_act":
                continue
            if leaf == "qscale_weight":
                if layer in pending_bf16:
                    bf16_w = pending_bf16.pop(layer)
                    qweight, qscale = quantize_weight_to_mxfp8(bf16_w, tensor)
                    yield f"{layer}.weight", qweight
                    yield f"{layer}.weight_scale", qscale
                elif layer in already_fp8:
                    already_fp8.remove(layer)
                    yield f"{layer}.weight_scale", mxfp8_scale_exponents(tensor)
                else:
                    pending_scales[layer] = (
                        mxfp8_scale_exponents(tensor).detach().to("cpu", copy=True)
                    )
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    yield mapped_name, tensor
                    if layer in pending_scales:
                        yield f"{layer}.weight_scale", pending_scales.pop(layer)
                    else:
                        already_fp8.add(layer)
                else:
                    if layer in pending_scales:
                        scale = pending_scales.pop(layer)
                        qweight, qscale = quantize_weight_to_mxfp8(tensor, scale)
                        yield mapped_name, qweight
                        yield f"{layer}.weight_scale", qscale
                    else:
                        pending_bf16[layer] = tensor.detach().to("cpu", copy=True)
                continue
            yield mapped_name, tensor
            continue

        is_mxfp4_moe_target = bool(mxfp4_moe_prefix_tuple) and layer.startswith(
            mxfp4_moe_prefix_tuple
        )
        if is_mxfp4_moe_target:
            if leaf in ("qscale_act", "qscale_weight"):
                continue
            yield mapped_name, tensor
            continue

        if layer in bf16_linears:
            if leaf == "qscale_act":
                continue
            if leaf in ("qscale_weight", "weight_scale"):
                if layer in already_bf16:
                    continue
                if layer in pending_bf16_fp8_weights:
                    fp8_w = pending_bf16_fp8_weights.pop(layer)
                    yield (
                        f"{layer}.weight",
                        dequantize_fp8_weight_to_bf16(fp8_w, tensor),
                    )
                else:
                    pending_bf16_scales[layer] = tensor.detach().to("cpu", copy=True)
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    if layer in pending_bf16_scales:
                        scale = pending_bf16_scales.pop(layer)
                        yield (
                            f"{layer}.weight",
                            dequantize_fp8_weight_to_bf16(tensor, scale),
                        )
                    else:
                        pending_bf16_fp8_weights[layer] = tensor.detach().to(
                            "cpu", copy=True
                        )
                    continue
                pending_bf16_scales.pop(layer, None)
                already_bf16.add(layer)
                yield mapped_name, tensor
                continue

        yield mapped_name, tensor

    assert not pending_bf16, (
        f"MXFP8 target layers missing qscale_weight: {sorted(pending_bf16)[:8]}"
    )
    assert not pending_scales, (
        f"MXFP8 qscale_weight missing paired weight: {sorted(pending_scales)[:8]}"
    )
    assert not pending_bf16_fp8_weights, (
        f"Unpaired FP8 weights on BF16 layers: {sorted(pending_bf16_fp8_weights)[:8]}"
    )


class MistralLarge5ForCausalLM(
    nn.Module,
    MistralLarge5HybridState,
    SupportsPP,
    MixtureOfExperts,
    SupportsEagle3,
):
    """vLLM-native text CausalLM for Mistral Large 5."""

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wqkv_gate": ["wq", "wk", "wv", "wo_gate"],
        "w_decay_beta": ["w_decay", "w_beta"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self._split_lm_head = None
        self._use_fp64_gumbel = bool(
            vllm_config.model_config.use_fp64_gumbel
        )
        self._max_num_reqs = int(
            vllm_config.scheduler_config.max_num_seqs
        )
        self.model = MistralLarge5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                soft_cap=getattr(config, "softmax_tanh_gating", None),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._init_moe_metadata()
        if get_freeweights_config()[0]:

            def get_model_state_cls() -> type:
                from vllm.models.mistral.mistral_large5.nvidia.freeweights import (
                    MistralLarge5FreeweightsModelState,
                )

                return MistralLarge5FreeweightsModelState

            self.get_model_state_cls = get_model_state_cls

    def _init_moe_metadata(self) -> None:
        self.expert_weights = []
        self.moe_layers = []
        example_moe: MistralLatentMoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, MistralLarge5DecoderLayer) and isinstance(
                layer.mlp, MistralLatentMoE
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = int(getattr(self.config, "n_group", 1))
        self.num_shared_experts = int(getattr(self.config, "n_shared_experts", 0))
        if example_moe is not None:
            moe_cfg = example_moe.experts.moe_config
            num_experts = int(getattr(self.config, "n_routed_experts", 0))
            redundant = int(
                getattr(
                    example_moe.experts.expert_map_manager,
                    "num_redundant_experts",
                    0,
                )
            )
            self.num_routed_experts = num_experts
            self.num_logical_experts = num_experts
            self.num_physical_experts = moe_cfg.num_experts
            self.num_local_physical_experts = moe_cfg.num_local_experts
            self.num_redundant_experts = redundant
        else:
            self.num_routed_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_redundant_experts = 0

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.expert_weights = []
        for layer_idx, layer in enumerate(self.moe_layers):
            self.expert_weights.append(
                [
                    w.view(torch.uint8) if w.element_size() == 1 else w
                    for w in layer.get_expert_weights()
                ]
            )
            layer.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            layer.moe_config.num_local_experts = num_local_physical_experts
            layer.moe_config.num_experts = num_physical_experts
            layer.expert_map_manager.num_redundant_experts = self.num_redundant_experts
            layer.update_expert_map()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model._set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return (
            1,
            len(self.model.layer_specs) // 2,
            len(self.model.layer_specs) - 1,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> (
        torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]
    ):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self._split_lm_head is not None:
            logits = self._split_lm_head.forward_full(hidden_states)
            sc = self.logits_processor.soft_cap
            if sc is not None:
                logits = sc * torch.tanh(logits / sc)
            return logits
        df12_w = getattr(self.lm_head, "_df12_weight", None)
        if df12_w is not None:
            from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
                df12_linear,
            )
            logits = df12_linear(hidden_states, df12_w)
            sc = self.logits_processor.soft_cap
            if sc is not None:
                logits = sc * torch.tanh(logits / sc)
            return logits
        return self.logits_processor(self.lm_head, hidden_states)

    def try_split_lm_head_sample(
        self,
        hidden_states: torch.Tensor,
        input_batch,
        sampler,
        rejection_sampler,
        speculator,
        grammar_output=None,
    ):
        if (
            self._split_lm_head is None
            or rejection_sampler is None
            or speculator is None
        ):
            return None
        if self.logits_processor.soft_cap is not None:
            return None
        if input_batch.num_reqs == 0 or input_batch.num_draft_tokens == 0:
            return None
        if (
            not rejection_sampler.use_exact_ze
            or rejection_sampler.watermark_key is not None
            or rejection_sampler.synthetic_conditional_rates is not None
            or rejection_sampler.fly_window_size != 0
        ):
            return None
        if (
            sampler is None
            or sampler.compute_nans
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
        ):
            return None
        idx_mapping_np = input_batch.idx_mapping_np
        if sampler.get_logprobs_dims(idx_mapping_np) is not None:
            return None
        if np.any(sampler.has_extra_logits_proc[idx_mapping_np]):
            return None
        if (
            envs.VLLM_BATCH_INVARIANT
            and sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
        ):
            return None
        if input_batch.expanded_idx_mapping.shape[0] != hidden_states.shape[0]:
            return None
        m = hidden_states.shape[0]
        if m <= 0 or m > self._split_lm_head.max_rows:
            return None
        if hidden_states.shape[1] != self._split_lm_head.K:
            return None
        from vllm.v1.worker.gpu.input_batch import (
            get_num_sampled_and_rejected,
        )
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            gather_draft_sampled,
        )
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            _exact_ze_verify_kernel,
        )

        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
        )
        min_p_np = sampler.sampling_states.min_p.np[idx_mapping_np]
        temp_np = sampler.sampling_states.temperature.np[idx_mapping_np]
        has_min_p = bool(np.any((min_p_np > 0.0) & (temp_np != 0.0)))
        min_p = sampler.sampling_states.min_p.gpu if has_min_p else None
        logger.info_once(
            "VLLM_SPLIT_VOCAB_LM_HEAD fast compact decode path active "
            "(M=%d, max_rows=%d)",
            m,
            self._split_lm_head.max_rows,
        )
        grammar_mask = None
        if grammar_output is not None:
            if not self._split_lm_head._mask_ok:
                return None
            if grammar_output.structured_output_request_ids:
                from vllm.models.mistral.mistral_large5.nvidia.split_lm_head import (
                    build_grammar_logit_mask,
                )
                grammar_mask = build_grammar_logit_mask(
                    grammar_output,
                    input_batch,
                    m,
                    2 * self._split_lm_head.half,
                    adaptive=getattr(
                        rejection_sampler, "enable_adaptive_verification", False
                    ),
                )
                if grammar_mask is None:
                    return None
        best_tok, best_val = self._split_lm_head.exact_ze_argmax(
            hidden_states,
            input_batch.expanded_idx_mapping,
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            pos,
            min_p,
            has_min_p,
            sampler.use_fp64_gumbel,
            grammar_mask=grammar_mask,
        )
        sampled = draft_sampled.new_empty(
            input_batch.num_reqs,
            rejection_sampler.num_speculative_steps + 1,
            dtype=torch.int64,
        )
        num_sampled = sampled.new_empty(
            input_batch.num_reqs, dtype=torch.int32
        )
        best_tok_col = best_tok.view(m, 1)
        best_val_col = best_val.view(m, 1)
        _exact_ze_verify_kernel[(input_batch.num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            draft_sampled,
            best_val_col,
            best_val_col.stride(0),
            best_tok_col,
            best_tok_col.stride(0),
            input_batch.cu_num_logits,
            1,
            PADDED_VOCAB_NUM_BLOCKS=1,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for idx, spec in enumerate(self.model.layer_specs):
            attn = f"model.layers.{idx}.self_attn"
            if spec.is_linear_attention:
                stacked[f"{attn}.wq."] = (f"{attn}.wqkv_gate.", 0)
                stacked[f"{attn}.wk."] = (f"{attn}.wqkv_gate.", 1)
                stacked[f"{attn}.wv."] = (f"{attn}.wqkv_gate.", 2)
                stacked[f"{attn}.wo_gate."] = (f"{attn}.wqkv_gate.", 3)
                stacked[f"{attn}.w_decay."] = (f"{attn}.w_decay_beta.", 0)
                stacked[f"{attn}.w_beta."] = (f"{attn}.w_decay_beta.", 1)
                stacked[f"{attn}.q_conv1d."] = (f"{attn}.conv1d.", 0)
                stacked[f"{attn}.k_conv1d."] = (f"{attn}.conv1d.", 1)
                stacked[f"{attn}.v_conv1d."] = (f"{attn}.conv1d.", 2)
            else:
                stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
                stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
                stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
                stacked[f"{attn}.indexer.wk."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    0,
                )
                stacked[f"{attn}.indexer.weights_proj."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    1,
                )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def _prepare_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        sublayer_blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        return prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            weights,
            lambda raw_name: map_ml5_weight_name(raw_name, sublayer_blocks),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(
            self._prepare_weights(weights),
            mapper=self._packed_weights_mapper(),
        )
        if (
            os.environ.get("VLLM_MTP_DRAFT_INT4_LM_HEAD", "0")
            .strip()
            .lower()
            in ("1", "true", "yes")
            and isinstance(self.lm_head, ParallelLMHead)
            and self.lm_head.tp_size == 1
            and self.lm_head.weight.dtype == torch.bfloat16
            and self.lm_head.weight.shape[1] % 128 == 0
        ):
            from vllm.models.mistral.mistral_large5.nvidia.sm86_int4_lm_head import (  # noqa: E501
                quantize_bf16_to_int4_g128,
            )

            w_head = self.lm_head.weight.data
            split_env_i4 = (
                os.environ.get("VLLM_SPLIT_VOCAB_LM_HEAD", "").strip().lower()
            )
            is_split_i4 = (
                os.environ.get("VLLM_DFLOAT11_LM_HEAD") == "1"
                and split_env_i4 in ("1", "true", "yes")
                and torch.accelerator.device_count() >= 2
                and w_head.shape[0] % 2 == 0
                and (w_head.shape[0] // 2) % 8192 == 0
            )
            max_int4 = w_head.shape[0] // 2 if is_split_i4 else w_head.shape[0]
            raw_cap = os.environ.get("VLLM_MTP_DRAFT_VOCAB_CAP", "").strip()
            cap_val = int(raw_cap) if raw_cap.isdigit() else 0
            n_int4 = (
                min(cap_val, max_int4)
                if cap_val > 0
                else min(131072, max_int4)
            )
            if n_int4 >= 1256:
                int4_w = quantize_bf16_to_int4_g128(w_head[:n_int4])
                self.lm_head._draft_int4_weight = int4_w
                logger.info(
                    "VLLM_MTP_DRAFT_INT4_LM_HEAD=1: draft-only INT4-g128 "
                    "lm_head [0..%d) %.1f MiB GPU0 (target stays bit-exact)",
                    n_int4,
                    int4_w.nbytes / (1024 * 1024),
                )
        if (
            os.environ.get("VLLM_DFLOAT11_LM_HEAD") == "1"
            and isinstance(self.lm_head, ParallelLMHead)
            and self.lm_head.tp_size == 1
            and self.lm_head.weight.dtype == torch.bfloat16
            and self.lm_head.weight.shape[1] % 16 == 0
        ):
            from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
                compress_bf16_to_df12,
            )
            w = self.lm_head.weight.data
            orig_mb = w.numel() * 2 / (1024 * 1024)
            split_env = os.environ.get(
                "VLLM_SPLIT_VOCAB_LM_HEAD", ""
            ).strip().lower()
            if (
                split_env in ("1", "true", "yes")
                and torch.accelerator.device_count() >= 2
                and w.shape[0] % 2 == 0
                and (w.shape[0] // 2) % 8192 == 0
            ):
                from vllm.models.mistral.mistral_large5.nvidia.split_lm_head import (
                    SplitDF12LMHead,
                    split_df12_weight,
                )
                half = w.shape[0] // 2
                max_rows = int(
                    os.environ.get(
                        "VLLM_SPLIT_VOCAB_LM_HEAD_MAX_ROWS", "16"
                    )
                )
                lo, hi = split_df12_weight(w, torch.device("cuda", 1))
                self._split_lm_head = SplitDF12LMHead(
                    lo,
                    hi,
                    w.device,
                    torch.device("cuda", 1),
                    self._use_fp64_gumbel,
                    max_rows,
                    self._max_num_reqs,
                )
                self.lm_head._df12_weight = lo
                self.lm_head._df12_split = self._split_lm_head
                self.lm_head.weight = nn.Parameter(
                    torch.empty((0, w.shape[1]), dtype=w.dtype,
                               device=w.device),
                    requires_grad=False,
                )
                del w
                torch.accelerator.empty_cache()
                logger.info(
                    "VLLM_SPLIT_VOCAB_LM_HEAD=1: bit-exact DF12 lm_head "
                    "split [0..%d) lo %.1f MiB GPU0 + [%d..%d) hi "
                    "%.1f MiB GPU1 (saved %.1f MiB GPU0)",
                    half,
                    lo.nbytes / (1024 * 1024),
                    half,
                    2 * half,
                    hi.nbytes / (1024 * 1024),
                    orig_mb - lo.nbytes / (1024 * 1024),
                )
            else:
                df12_w = compress_bf16_to_df12(w)
                self.lm_head._df12_weight = df12_w
                self.lm_head.weight = nn.Parameter(
                    torch.empty((0, w.shape[1]), dtype=w.dtype,
                               device=w.device),
                    requires_grad=False,
                )
                del w
                torch.accelerator.empty_cache()
                logger.info(
                    "VLLM_DFLOAT11_LM_HEAD=1: bit-exact DF12 lm_head "
                    "%.1f MiB -> %.1f MiB (saved %.1f MiB)",
                    orig_mb,
                    df12_w.nbytes / (1024 * 1024),
                    orig_mb - df12_w.nbytes / (1024 * 1024),
                )
        df12_trunk = os.environ.get('VLLM_DFLOAT11_TRUNK', '').strip().lower()
        if df12_trunk in ('1', 'true', 'all', 'wqkv'):
            compress_gdp_trunk_df12(self.model.layers, df12_trunk)
        if os.environ.get('VLLM_DFLOAT11_LATENT', '').strip().lower() in (
            '1', 'true', 'yes'
        ):
            from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
                compress_bf16_to_df12,
            )
            orig_bytes = 0
            comp_bytes = 0
            n_comp = 0
            for layer in self.model.layers:
                mlp = getattr(layer, 'mlp', None)
                targets = (
                    getattr(mlp, 'routed_expert_down_proj', None),
                    getattr(mlp, 'routed_expert_up_proj', None),
                )
                for lin in targets:
                    if (
                        lin is None
                        or not hasattr(lin, 'weight')
                        or lin.weight.dtype != torch.bfloat16
                        or lin.weight.ndim != 2
                        or not lin.weight.is_cuda
                        or lin.weight.shape[0] <= 0
                        or lin.weight.shape[1] % 16 != 0
                    ):
                        continue
                    w = lin.weight.data
                    df12_w = compress_bf16_to_df12(w)
                    if df12_w.exp_base < 0:
                        del df12_w
                        continue
                    orig_bytes += w.numel() * 2
                    comp_bytes += df12_w.nbytes
                    lin._df12_weight = df12_w
                    lin.weight = nn.Parameter(
                        torch.empty((0, w.shape[1]), dtype=w.dtype,
                                   device=w.device),
                        requires_grad=False,
                    )
                    del w
                    n_comp += 1
            if n_comp:
                torch.accelerator.empty_cache()
                logger.info(
                    'VLLM_DFLOAT11_LATENT=1: bit-exact DF12 compressed %d '
                    'latent MoE projections %.1f MiB -> %.1f MiB '
                    '(saved %.1f MiB)',
                    n_comp,
                    orig_bytes / (1024 * 1024),
                    comp_bytes / (1024 * 1024),
                    (orig_bytes - comp_bytes) / (1024 * 1024),
                )
        if os.environ.get('VLLM_BF16_ROUTER_WEIGHT', '').strip().lower() in (
            '1', 'true', 'yes'
        ):
            n_conv = 0
            saved_bytes = 0
            for layer in self.model.layers:
                gate = getattr(getattr(layer, 'mlp', None), 'gate', None)
                if (
                    gate is None
                    or not hasattr(gate, 'weight')
                    or gate.weight.dtype != torch.float32
                    or gate.weight.ndim != 2
                ):
                    continue
                w = gate.weight.data
                w_bf16 = w.to(torch.bfloat16)
                if torch.equal(w, w_bf16.to(torch.float32)):
                    gate.weight.data = w_bf16.data
                    saved_bytes += w.numel() * 2
                    n_conv += 1
                else:
                    logger.warning_once(
                        'VLLM_BF16_ROUTER_WEIGHT=1: layer %s gate weight is '
                        'not representable in BF16; keeping FP32',
                        layer.layer_idx,
                    )
            if n_conv:
                logger.info(
                    'VLLM_BF16_ROUTER_WEIGHT=1: converted %d router weights to '
                    'BF16 (saved %.1f MiB)',
                    n_conv,
                    saved_bytes / (1024 * 1024),
                )
        if getattr(self.model, "_loop_core", None) is not None:
            loaded.update(
                f"model._loop_core.{name}"
                for name, _ in self.model._loop_core.named_parameters()
            )
        return loaded


def compress_gdp_trunk_df12(
    layers: Iterable[nn.Module],
    df12_trunk: str,
    *,
    fuse_decay_beta: bool | None = None,
) -> tuple[int, int]:
    """Compress eligible GDP trunk BF16 linears into bit-exact DF12 format.

    When `fuse_decay_beta` is active (default via
    `VLLM_DFLOAT11_TRUNK_FUSE_DECAY_BETA=1`), merges each eligible GDP layer's
    `wqkv_gate` and `w_decay_beta` into one contiguous DF12 linear to eliminate
    32 small-N GEMM launches and 32 redundant `hidden_states` HBM reads/round.
    Returns `(n_comp, n_fused_db)`.
    """
    from vllm.lora.layers import BaseLayerWithLoRA
    from vllm.models.mistral.mistral_large5.nvidia.sm86_df12 import (
        compress_bf16_to_df12,
    )

    if fuse_decay_beta is None:
        fuse_decay_beta = os.environ.get(
            "VLLM_DFLOAT11_TRUNK_FUSE_DECAY_BETA", "1"
        ).strip().lower() not in ("0", "false", "no")

    orig_bytes = 0
    comp_bytes = 0
    n_comp = 0
    n_fused_db = 0
    any_cuda = False

    def _is_df12_linear_eligible(lin: nn.Module) -> bool:
        return (
            not isinstance(lin, BaseLayerWithLoRA)
            and getattr(lin, "tp_size", 1) == 1
            and getattr(lin, "bias", None) is None
            and hasattr(lin, "weight")
            and isinstance(lin.weight, torch.Tensor)
            and lin.weight.dtype == torch.bfloat16
            and lin.weight.ndim == 2
            and lin.weight.shape[0] > 0
            and lin.weight.shape[1] % 16 == 0
        )

    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if not isinstance(attn, MistralGDPAttention):
            continue

        wqkv = attn.wqkv_gate
        wdb = attn.w_decay_beta
        expected_qkv_rows = (
            attn.q_dim + attn.k_dim + attn.v_dim + attn.output_dim
        )
        expected_db_rows = attn.local_v_heads * (1 + attn.num_householder)
        can_fuse_db = (
            fuse_decay_beta
            and not getattr(attn, "ll_bf16_decay_beta", False)
            and not getattr(attn, "cake_windows", ())
            and _is_df12_linear_eligible(wqkv)
            and _is_df12_linear_eligible(wdb)
            and isinstance(
                getattr(wqkv, "quant_method", None), UnquantizedLinearMethod
            )
            and isinstance(
                getattr(wdb, "quant_method", None), UnquantizedLinearMethod
            )
            and wqkv.weight.device == wdb.weight.device
            and wqkv.weight.shape[0] == expected_qkv_rows
            and wdb.weight.shape[0] == expected_db_rows
            and wqkv.weight.shape[1] == wdb.weight.shape[1]
        )

        if can_fuse_db:
            w_qkv = wqkv.weight.data
            w_db = wdb.weight.data
            any_cuda = any_cuda or w_qkv.is_cuda
            w_cat = torch.cat((w_qkv, w_db), dim=0)
            orig_bytes += (w_qkv.numel() + w_db.numel()) * 2
            df12_w = compress_bf16_to_df12(w_cat)
            comp_bytes += df12_w.nbytes
            attn._df12_wqkv_gate_decay_beta = df12_w
            wqkv.weight = nn.Parameter(
                torch.empty(
                    (0, w_qkv.shape[1]),
                    dtype=w_qkv.dtype,
                    device=w_qkv.device,
                ),
                requires_grad=False,
            )
            wdb.weight = nn.Parameter(
                torch.empty(
                    (0, w_db.shape[1]),
                    dtype=w_db.dtype,
                    device=w_db.device,
                ),
                requires_grad=False,
            )
            del w_cat, w_qkv, w_db
            n_comp += 1
            n_fused_db += 1
            rem_targets: tuple[nn.Module, ...] = (
                () if df12_trunk == "wqkv" else (attn.o_proj,)
            )
        else:
            rem_targets = (
                (wqkv,) if df12_trunk == "wqkv" else (wqkv, attn.o_proj)
            )

        for lin in rem_targets:
            if _is_df12_linear_eligible(lin):
                w = lin.weight.data
                any_cuda = any_cuda or w.is_cuda
                orig_bytes += w.numel() * 2
                df12_w = compress_bf16_to_df12(w)
                comp_bytes += df12_w.nbytes
                lin._df12_weight = df12_w
                lin.weight = nn.Parameter(
                    torch.empty(
                        (0, w.shape[1]), dtype=w.dtype, device=w.device
                    ),
                    requires_grad=False,
                )
                del w
                n_comp += 1

    if n_comp:
        if any_cuda:
            torch.accelerator.empty_cache()
        logger.info(
            "VLLM_DFLOAT11_TRUNK=%s: bit-exact DF12 compressed %d GDN linears "
            "(%d fused wqkv_gate+w_decay_beta) %.1f MiB -> %.1f MiB "
            "(saved %.1f MiB)",
            df12_trunk,
            n_comp,
            n_fused_db,
            orig_bytes / (1024 * 1024),
            comp_bytes / (1024 * 1024),
            (orig_bytes - comp_bytes) / (1024 * 1024),
        )
    return n_comp, n_fused_db


@MULTIMODAL_REGISTRY.register_processor(
    PixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class MistralLarge5ForConditionalGeneration(
    PixtralForConditionalGeneration,
    MistralLarge5HybridState,
    MixtureOfExperts,
):
    """Pixtral multimodal wrapper around vLLM-native `MistralLarge5ForCausalLM`."""

    language_model: MistralLarge5ForCausalLM

    _trainer_vision_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(r"(^|\.)image_tokens_fake_quantizer(\.|$)"): None
        },
        orig_to_new_substr={
            "vision_language_projection.0.": "vision_language_adapter.w_in.",
            "vision_language_projection.2": "vision_language_adapter.w_out",
        },
        orig_to_new_prefix={"mm_embeddings.": "", "mtp_": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if isinstance(self.vision_language_adapter, VisionLanguageAdapter):
            self.vision_language_adapter.gelu.approximate = (
                "tanh"
                if getattr(
                    self.config.vision_config,
                    "projector_gelu_tanh_approximate",
                    False,
                )
                else "none"
            )
        if isinstance(self.pre_mm_projector_norm, RMSNorm):
            self.pre_mm_projector_norm.variance_epsilon = (
                vllm_config.model_config.hf_text_config.rms_norm_eps
            )
        self._sync_moe_metadata_from_language_model()
        self._vco_enabled = os.environ.get("VLLM_MISTRAL_VISION_CPU_OFFLOAD") == "1"
        self._vco = None
        if self._vco_enabled:
            from vllm.models.mistral.mistral_large5.nvidia.vision_cpu_offload import (
                VisionStreamingOffload,
            )
            self._vco = VisionStreamingOffload(self)
            if vllm_config.compilation_config.compile_mm_encoder:
                vllm_config.compilation_config.compile_mm_encoder = False

    def _sync_moe_metadata_from_language_model(self) -> None:
        lm = self.language_model
        self.expert_weights = lm.expert_weights
        self.moe_layers = lm.moe_layers
        self.num_moe_layers = lm.num_moe_layers
        self.num_expert_groups = lm.num_expert_groups
        self.num_shared_experts = lm.num_shared_experts
        self.num_routed_experts = lm.num_routed_experts
        self.num_logical_experts = lm.num_logical_experts
        self.num_physical_experts = lm.num_physical_experts
        self.num_local_physical_experts = lm.num_local_physical_experts
        self.num_redundant_experts = lm.num_redundant_experts

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.language_model.set_eplb_state(
            expert_load_view, logical_to_physical_map, logical_replica_count
        )
        self._sync_moe_metadata_from_language_model()

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        self.language_model.update_physical_experts_metadata(
            num_physical_experts, num_local_physical_experts
        )
        self._sync_moe_metadata_from_language_model()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(self._trainer_vision_mapper.apply(weights))
        if self._vco is not None:
            self._vco.offload()
        return loaded

    def embed_multimodal(self, **kwargs: object):
        if self._vco is not None and self._vco.active:
            return self._vco.encode(super().embed_multimodal, **kwargs)
        return super().embed_multimodal(**kwargs)

    def get_encoder_cudagraph_config(self):
        if self._vco is not None and self._vco.active:
            from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

            return EncoderCudaGraphConfig(
                modalities=[],
                buffer_keys=[],
                out_hidden_size=self.config.text_config.hidden_size,
            )
        return super().get_encoder_cudagraph_config()
