# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native Mistral 5 model implementation for NVIDIA GPUs.

Implements Mistral 5's hybrid architecture purely on vLLM's modeling, attention,
linear-attention, MoE, and quantization stacks:

- 3-stream wide residual connections (`WideResidualConnection` / `WideResidualReadout`)
  with fused write + next-read + RMSNorm + MXFP8 input quantization.
- Hybrid GDP linear-attention (`MistralGDPAttention`) and DSA sparse MQA
  (`MistralSparseMQAAttention` + `Mistral5Indexer`) blocks.
- Clamped squared-ReLU dense FFNs (`ClampedReLU2FeedForward`) and shortcut
  latent MoE (`MistralLatentMoE`) blocks.
- Consolidated Mistral sublayer weight loading with on-the-fly BF16 +
  `qscale_weight` -> MXFP8 + UE8M0 conversion.
- Multimodal Pixtral wrapper (`Mistral5ForConditionalGeneration`).
"""

import os
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.distributed import (
    get_pp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import in_piecewise_cudagraph
from vllm.logger import init_logger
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
    Mistral5LayerSpec,
    blocks_of_sublayers,
    get_mistral5_layer_specs,
)
from vllm.models.mistral.mistral5.nvidia.all_reduce_wide_residual import (
    is_fused_allreduce_wide_residual_enabled,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral5.nvidia.freeweights import (
    _freeweights_fast_enabled,
    apply_freeweights,
    apply_freeweights_pair,
    get_freeweights_config,
    load_freeweights_layer_basis,
)
from vllm.models.mistral.mistral5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral5.nvidia.indexer import (
    packed_hybrid_block_size,
)
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.moe import (
    MistralLatentMoE,
    _latent_up,
)
from vllm.models.mistral.mistral5.nvidia.routed_moe_overlap import (
    RoutedMoEOverlap,
    make_routed_moe_stream,
)
from vllm.models.mistral.mistral5.nvidia.sp_residual import (
    LocalPrologue,
    SPResidual,
    gather_mxfp8,
    make_sp_residual,
    maybe_scatter_sublayer,
    sp_residual_ops,
    sp_shard,
)

if TYPE_CHECKING:
    from vllm.models.mistral.mistral5.nvidia.loop_core import LoopCoreConfig
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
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
    """Quantize a BF16 weight using its FP32 block scale."""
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
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(MXFP8_VALUE_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    return qweight, mxfp8_scale_exponents(scale)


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


def _map_mistral5_layer_subname(rest: str) -> str:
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


def map_mistral5_weight_name(name: str, sublayer_blocks: Sequence[int]) -> str | None:
    """Map a consolidated Mistral 5 weight name to `Mistral5ForCausalLM`."""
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
        mapped_rest = _map_mistral5_layer_subname(match.group(2))
        return f"model.layers.{block_idx}.{mapped_rest}"

    return name


class Mistral5DecoderLayer(nn.Module):
    """One fused Mistral 5 wide-residual block: GDP or DSA mixer + optional FFN/MoE."""

    # Attached by `make_sp_residual` when local prologue is active.
    sp_residual_local_prologue: LocalPrologue | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        spec: Mistral5LayerSpec,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor | None,
        fuse_wide_ar: bool,
        moe_side_stream: torch.cuda.Stream | None = None,
        prefix: str,
        loop_cfg: "LoopCoreConfig | None" = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        _, self._fw_strength, self._fw_mode = get_freeweights_config()
        fw_dev = (
            torch.device("cuda", torch.accelerator.current_device_index())
            if torch.cuda.is_available()
            else None
        )
        fw_basis = load_freeweights_layer_basis(layer_idx, device=fw_dev)
        if fw_basis is not None:
            self.register_buffer("_fw_basis", fw_basis, persistent=False)
        else:
            self._fw_basis = None
        self._fw_strength_buf: torch.Tensor | None = None
        self._fw_all_zero_ref: list[bool] | None = None
        self.hidden_size = config.hidden_size
        self.fuse_wide_ar = fuse_wide_ar
        self._tp_size = vllm_config.parallel_config.tensor_parallel_size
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
                # W8-5 FIX 3 (TP > 1): on Core layers with Skip-GDP or
                # compact-gather looping, Pass 2 can bypass the overlap join
                # (`overlap = None` / `_forward_pass2_mlp_only`), which would
                # skip the all-reduces the join performs — fatal with the
                # nonlinear `routed_expert_norm` (it must see fully-reduced
                # routed output). Keep the standard reduce paths instead:
                # `self_attn`/`shared_experts.w2` `reduce_results=True`,
                # `skip_final_all_reduce=False`. On TP = 1 the overlap stays
                # 100% untouched (the bypass is a mathematical no-op there).
                # W9-2 `skip_shared_pass2` joins the same list: the Pass-2
                # join would carry an all-zero shared output (the dense
                # shared GEMMs are skipped on Core layers), so keep the
                # standard reduce paths instead.
                skip_overlap = (
                    loop_cfg is not None
                    and loop_cfg.enabled
                    and (
                        loop_cfg.skip_gdp
                        or loop_cfg.pass2_compact_k > 0
                        or loop_cfg.skip_shared_pass2
                    )
                    and loop_cfg.start_layer <= layer_idx < loop_cfg.end_layer
                    and self._tp_size > 1
                )
                if moe_side_stream is not None and not skip_overlap:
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

        # Populated by Mistral5Model to fuse this block's final write with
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

    def _can_skip_freeweights_eager(self, is_cuda: bool) -> bool:
        if torch.compiler.is_compiling():
            return False
        if self._fw_all_zero_ref is None or not self._fw_all_zero_ref[0]:
            return False
        if (
            in_piecewise_cudagraph()
            or BreakableCUDAGraphCapture.is_active()
            or not _freeweights_fast_enabled()
        ):
            return False
        return not (is_cuda and torch.cuda.is_current_stream_capturing())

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
        if (
            overlap is not None
            and self.mlp is not None
            and getattr(self.mlp, "_loop_pass2_compact_idx", None) is not None
        ):
            # W8-5 Compact-Gather Pass-2 (Design C1): `routed_moe_overlap`
            # forks ALL M tokens onto the side stream before attention,
            # whereas compact-gather runs only the `k` selected tokens
            # cleanly after attention — the two are mutually exclusive.
            # Belt-and-suspenders: bypassing the join skips the all-reduces
            # it performs (fatal before the nonlinear `routed_expert_norm`
            # on TP > 1). The constructor never attaches the overlap on Core
            # layers under this configuration, so this can only fire if the
            # loop config was changed after construction.
            assert not (self._tp_size > 1), (
                "routed_moe_overlap bypass on TP > 1 would skip the "
                "all-reduce before routed_expert_norm; overlap must not be "
                "attached on Core layers with Skip-GDP/compact-gather looping"
            )
            overlap = None

        # W8-5 Skip-GDP (opt-in Pass-2 looping): GDP sublayers never re-run on
        # Pass 2, so the GDP attention sublayer is skipped entirely — no
        # `self_attn` call, no conv_state/ssm_state mutation, no
        # `attention_wide_residual` write. SparseMQA layers are unaffected.
        skip_gdp_mixer = (
            getattr(self, "_loop_pass2_skip_gdp", False)
            and isinstance(self.self_attn, MistralGDPAttention)
        )
        if skip_gdp_mixer and self.mlp is None:
            # GDP + None block (e.g. L16/L21): nothing runs on Pass 2. Return
            # block_input=None so the next block re-reads cleanly from the
            # unchanged residual streams.
            return residual_streams, None

        def reads_for(reads: tuple[WideRead, ...]) -> tuple[WideRead, ...]:
            if gather is None:
                return reads
            return tuple(WideRead(read.readout, read.norm) for read in reads)

        def stored_normed(result: WideReadResult) -> torch.Tensor:
            assert result[0] is not None, "SP residual reads store the normed rows"
            return result[0]

        # W8-5 FIX 4: Skip-GDP short-circuits BEFORE the input wide-read so we
        # never pay the dead GDP `mixer_read` (`_forward_pass2_mlp_only`
        # handles `block_input=None` and reads only what the MLP needs).
        if skip_gdp_mixer:
            assert not sp_residual, "skip_gdp applies to Pass-2 looping only"
            return self._forward_pass2_mlp_only(
                residual_streams, block_input, reduce_update
            )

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
            token = torch.ops.vllm.mistral5_routed_moe_fork_routed(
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
            early_routed_ov = None
            if (
                isinstance(self.mlp, MistralLatentMoE)
                and not in_piecewise_cudagraph()
                and not torch.compiler.is_compiling()
                and not BreakableCUDAGraphCapture.is_active()
            ):
                early_routed_ov = self.mlp.maybe_early_cpu_doorbell(
                    normed_shortcut, overlap_down_proj_input
                )
            if early_routed_ov is not None:
                routed_input, router_logits = early_routed_ov
                token = torch.ops.vllm.mistral5_routed_moe_fork_routed(
                    routed_input, router_logits, layer_name
                )
            else:
                token = torch.ops.vllm.mistral5_routed_moe_fork(
                    overlap_shortcut,
                    linear_input.data
                    if isinstance(linear_input, QuantizedActivation)
                    else linear_input,
                    quant_data,
                    quant_scale,
                    layer_name,
                )

        # W8-5 Compact-Gather (Design C1): skip the early CPU doorbell when
        # compact-gather is active — `early_routed` would hold all M rows
        # instead of the `k` compact rows.
        early_routed: tuple[torch.Tensor, torch.Tensor] | None = None
        if (
            overlap is None
            and gather is None
            and isinstance(self.mlp, MistralLatentMoE)
            and getattr(self.mlp, "_loop_pass2_compact_idx", None) is None
            and not in_piecewise_cudagraph()
            and not torch.compiler.is_compiling()
            and not BreakableCUDAGraphCapture.is_active()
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
        if (
            self._fw_basis is not None
            and not getattr(self, "_loop_pass2_active", False)
            and not self._can_skip_freeweights_eager(update.is_cuda)
        ):
            if (
                self._fw_basis.device != update.device
                or self._fw_basis.dtype != update.dtype
            ):
                self._fw_basis = (
                    self._fw_basis.t()
                    .to(device=update.device, dtype=update.dtype)
                    .contiguous()
                    .t()
                )
            update = apply_freeweights(
                update,
                self._fw_basis,
                self._fw_strength,
                self._fw_mode,
                strength_buf=self._fw_strength_buf,
                inplace=True,
            )
        if overlap is not None:
            torch.ops.vllm.mistral5_routed_moe_late_fork(
                overlap_shortcut, mixer_output, layer_name, 1
            )
            if not reduce_update and scatter is None:
                update = tensor_model_parallel_all_reduce(update)
                if overlap.runs_side_all_reduce:
                    torch.ops.vllm.mistral5_routed_moe_late_fork(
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
                torch.ops.vllm.mistral5_routed_moe_late_fork(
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
                    shared_output = self.mlp._run_shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral5_routed_moe_join(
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
                            torch.ops.vllm.mistral5_routed_moe_join_ordered(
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
                        routed_output = torch.ops.vllm.mistral5_routed_moe_join(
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
            and not self._can_skip_freeweights_eager(update.is_cuda)
        ):
            if (
                self._fw_basis.device != update.device
                or self._fw_basis.dtype != update.dtype
            ):
                self._fw_basis = (
                    self._fw_basis.t()
                    .to(device=update.device, dtype=update.dtype)
                    .contiguous()
                    .t()
                )
            if extra_update is not None:
                update, extra_update = apply_freeweights_pair(
                    update,
                    extra_update,
                    self._fw_basis,
                    self._fw_strength,
                    self._fw_mode,
                    strength_buf=self._fw_strength_buf,
                    inplace=True,
                )
            else:
                update = apply_freeweights(
                    update,
                    self._fw_basis,
                    self._fw_strength,
                    self._fw_mode,
                    strength_buf=self._fw_strength_buf,
                    inplace=True,
                )
        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        if getattr(self, "_loop_pass2_skip_next_reads", False):
            # W8-7 S3: on Skip-GDP Pass 2, `run_pass2` discards this layer's
            # returned `block_input` (adapter/mixer reset, GDP+None early
            # return, or Core exit) — the fused next-layer wide read would be
            # 100% dead work. Issue a pure write instead; the consumer
            # recomputes its reads from the fresh streams. Zero cost on
            # Pass 1 (the flag is always False there).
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

    def _forward_pass2_mlp_only(
        self,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None,
        reduce_update: bool,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        """W8-5 Skip-GDP Pass-2: run ONLY the MLP/MoE sublayer of a GDP block.

        Bit-for-bit mirrors `forward`'s MLP sublayer (same FFN `WideRead`,
        same routed-MoE early-doorbell conditions, same freeweights
        invariant, same final write/read) with the GDP attention
        contribution removed: the FFN inputs are read straight from the
        *unchanged* incoming `residual_streams` (exactly what the precomputed
        `block_input[1]` shortcut read holds), and the routed-MoE overlap
        fork/join machinery is bypassed since there is no mixer work left to
        overlap with. Never touches GDP `conv_state`/`ssm_state`.
        """
        assert self.mlp is not None
        assert self.ffn_wide_residual is not None
        assert self.post_attention_layernorm is not None
        # W8-5 FIX 3 (belt-and-suspenders): this Pass-2 path bypasses the
        # routed-MoE overlap join entirely. On TP > 1 the join's all-reduce
        # (before the nonlinear `routed_expert_norm`) would be lost — the
        # constructor never attaches `routed_moe_overlap` on Core layers
        # under Skip-GDP/compact-gather looping, so fail loud if it ever is.
        assert not (self.routed_moe_overlap is not None and self._tp_size > 1), (
            "Skip-GDP Pass-2 bypasses routed_moe_overlap, whose join "
            "all-reduce is required before routed_expert_norm on TP > 1"
        )
        # W8-5 FIX 4: never call `input_reads()` here — with Skip-GDP the GDP
        # `mixer_read` is dead. Read only what the MLP sublayer consumes.
        shortcut_pre: WideReadResult | None = None
        if (
            block_input is not None
            and len(block_input) > 1
            and block_input[1][0] is not None
        ):
            shortcut_pre = block_input[1]

        # FFN read from the unchanged residual streams: identical `WideRead`
        # to `forward`'s MLP sublayer, minus the preceding attention-update
        # write (there is none — the attention sublayer never ran).
        ffn_w1 = (
            self.mlp.shared_experts.w1
            if isinstance(self.mlp, MistralLatentMoE)
            else self.mlp.w1
        )
        if isinstance(self.mlp, MistralLatentMoE) and shortcut_pre is None:
            # MLP shortcut read not precomputed: fuse the FFN read AND the
            # shortcut read into a SINGLE `wide_reads` kernel call.
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            _, (ffn_result, shortcut_result) = wide_reads(
                residual_streams,
                (
                    WideRead(
                        self.ffn_wide_residual,
                        self.post_attention_layernorm,
                        ffn_w1,
                        store_normed=False,
                    ),
                    WideRead(
                        self.mlp.shortcut_wide_residual,
                        self.mlp.shortcut_norm,
                        self.mlp.routed_expert_down_proj,
                    ),
                ),
            )
            shortcut_opt, down_proj_input = shortcut_result
        else:
            _, (ffn_result,) = wide_reads(
                residual_streams,
                (
                    WideRead(
                        self.ffn_wide_residual,
                        self.post_attention_layernorm,
                        ffn_w1,
                        store_normed=False,
                    ),
                ),
            )
        ffn_input: torch.Tensor | QuantizedActivation = ffn_result[1]
        connection = self.ffn_wide_residual
        extra_update: torch.Tensor | None = None
        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            if shortcut_pre is not None:
                shortcut_opt, down_proj_input = shortcut_pre
            else:
                # Fused path above already produced the shortcut read.
                assert shortcut_opt is not None
            assert shortcut_opt is not None, "The router reads the normed shortcut"
            # W8-5 Compact-Gather (Design C1): skip the early CPU doorbell
            # when compact-gather is active — `early_routed` would hold all
            # M rows instead of the `k` compact rows.
            early_routed: tuple[torch.Tensor, torch.Tensor] | None = None
            if (
                getattr(self.mlp, "_loop_pass2_compact_idx", None) is None
                and not in_piecewise_cudagraph()
                and not torch.compiler.is_compiling()
                and not BreakableCUDAGraphCapture.is_active()
            ):
                early_routed = self.mlp.maybe_early_cpu_doorbell(
                    shortcut_opt, down_proj_input
                )
            routed_output, shared_output = self.mlp(
                ffn_input,
                shortcut_opt,
                down_proj_input,
                early_routed=early_routed,
            )
            if reduce_update:
                update, extra_update = shared_output, routed_output
            else:
                update, extra_update = routed_output, shared_output
        else:
            update = self.mlp(ffn_input)

        if (
            self._fw_basis is not None
            and not getattr(self, "_loop_pass2_active", False)
            and not self._can_skip_freeweights_eager(update.is_cuda)
        ):
            if (
                self._fw_basis.device != update.device
                or self._fw_basis.dtype != update.dtype
            ):
                self._fw_basis = (
                    self._fw_basis.t()
                    .to(device=update.device, dtype=update.dtype)
                    .contiguous()
                    .t()
                )
            if extra_update is not None:
                update, extra_update = apply_freeweights_pair(
                    update,
                    extra_update,
                    self._fw_basis,
                    self._fw_strength,
                    self._fw_mode,
                    strength_buf=self._fw_strength_buf,
                    inplace=True,
                )
            else:
                update = apply_freeweights(
                    update,
                    self._fw_basis,
                    self._fw_strength,
                    self._fw_mode,
                    strength_buf=self._fw_strength_buf,
                    inplace=True,
                )
        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        if getattr(self, "_loop_pass2_skip_next_reads", False):
            # W8-7 S3: pure write — see the same branch in `forward` above
            # (this Skip-GDP Pass-2 path never has a consumer for the dead
            # next-layer wide read).
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        return connection.write_and_read(
            residual_streams,
            update,
            extra_update,
            self.next_wide_reads(),
            reduce_update=reduce_update,
        )


@support_torch_compile
class Mistral5Model(nn.Module, EagleModelMixin):
    """Mistral 5 decoder trunk with wide-residual streams and hybrid GDP/DSA blocks."""

    sp_residual: SPResidual | None = None
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layer_specs = get_mistral5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))
        self._aux_dtype = vllm_config.model_config.dtype
        self._aux_tap_mode = (
            os.environ.get("VLLM_ML5_AUX_TAP_MODE", "readout").strip().lower()
        )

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
                stream_dtype=torch.float32
                if self.residual_in_fp32
                else vllm_config.model_config.dtype,
                has_mxfp8=getattr(vllm_config.quant_config, "mxfp8_linears", False),
            )
        moe_side_stream = make_routed_moe_stream(vllm_config)

        from vllm.models.mistral.mistral5.nvidia.loop_core import LoopCoreConfig

        # Parsed BEFORE layer construction so Core layers can opt out of the
        # routed-MoE overlap when Skip-GDP/compact-gather looping would bypass
        # its join all-reduce (see `Mistral5DecoderLayer.__init__`).
        loop_cfg = LoopCoreConfig.from_env(len(self.layer_specs))

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs),
            lambda prefix: Mistral5DecoderLayer(
                vllm_config=vllm_config,
                config=config,
                spec=self.layer_specs[int(prefix.rsplit(".", 1)[-1])],
                layer_idx=int(prefix.rsplit(".", 1)[-1]),
                topk_indices_buffer=self.topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                moe_side_stream=moe_side_stream,
                prefix=prefix,
                loop_cfg=loop_cfg,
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
            cur_layer = cast(Mistral5DecoderLayer, self.layers[idx])
            next_layer = cast(Mistral5DecoderLayer, self.layers[idx + 1])
            cur_layer.next_wide_reads = next_layer.input_reads
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            last_layer = cast(Mistral5DecoderLayer, self.layers[self.end_layer - 1])
            last_layer.next_wide_reads = lambda: (
                WideRead(self.wide_residual_readout, self.norm),
            )

        # W8-8: Native opt-in Engram-L1 Graft V3. Default OFF
        # (`VLLM_MISTRAL5_ENGRAM_GRAFT=0`): `_engram_graft` stays `None` and
        # `layers[0].next_wide_reads` above stays 100% untouched -> ZERO
        # extra VRAM / GPU ops / host syncs, 144/144 bit-exact parity. The
        # env fast-gate keeps even the module import off the lossless path.
        self._engram_graft = None
        if os.getenv("VLLM_MISTRAL5_ENGRAM_GRAFT", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            from vllm.models.mistral.mistral5.nvidia.engram_graft import (
                EngramGraftConfig,
                Mistral5EngramGraft,
            )

            engram_cfg = EngramGraftConfig.from_env(
                model_path=vllm_config.model_config.model
            )
            if engram_cfg.enabled and self.start_layer <= 0 < self.end_layer:
                engraft = Mistral5EngramGraft(
                    engram_cfg, device=current_platform.device_type
                )
                # Bypass `nn.Module.__setattr__` so the graft (and its
                # adapter buffers) never enters the module tree / state dict
                # consumed by the weight loader.
                object.__setattr__(self, "_engram_graft", engraft)
                # Kill the L0 -> L1 `write_and_read` fusion: with the graft
                # active, `layers[1]` must read the POST-Engram residual
                # written by `connection.write` instead of a stale
                # pre-Engram `block_input` snapshot (bit-exact vs. the
                # fused kernel: identical FP32 FMA + store + load).
                cast(Mistral5DecoderLayer, self.layers[0]).next_wide_reads = None

        self.sp_residual = make_sp_residual(vllm_config, self)

        from vllm.models.mistral.mistral5.nvidia.loop_core import (
            Mistral5LoopCoreController,
        )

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
            self._loop_core.attach_layers(self.layers)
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
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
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
            if getattr(self, "_engram_graft", None) is not None:
                # W8-8 belt-and-suspenders: SP is unused on TP=1; never let
                # the Engraft injection silently skip the s2 stream there.
                raise NotImplementedError(
                    "W8-8 Engram-L1 graft does not support the "
                    "sequence-parallel residual path"
                )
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
        engram_graft = getattr(self, "_engram_graft", None)
        loop_core = getattr(self, "_loop_core", None)
        loop_active = loop_core is not None and loop_core.should_loop_batch(num_tokens)
        loop_pass1_only = (
            loop_active and getattr(loop_core, "_force_pass2_mode", None) == "pass1"
        )
        loop_entry_streams: torch.Tensor | None = None
        loop_saved_states: dict[int, torch.Tensor] = {}
        loop_capture_indices = (
            loop_core.capture_layer_indices
            if (loop_active and not loop_pass1_only and loop_core is not None)
            else frozenset()
        )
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
                    # W8-7 S3: alias instead of `.clone()`. Wide-residual
                    # writes are strictly out-of-place (`connection.write`
                    # returns a fresh tensor; the fused wide-write-read op
                    # emits a new `new_streams` buffer), so the Pass-1 tensor
                    # captured here is immutable for the rest of the round —
                    # the clone was pure dead memory traffic (3 streams x H
                    # x M bytes copied per decode round). Same below for the
                    # cross-pass saved states, which Pass 2 only ever reads.
                    loop_entry_streams = residual_streams
                layer = self.layers[idx]
                residual_streams, block_input = layer(
                    positions, residual_streams, block_input
                )
                if engram_graft is not None and idx == 0:
                    # W8-8: inject the Layer-1 Engram delta into residual
                    # stream s2 AFTER L0 completes and BEFORE `layers[1]`
                    # reads its input. With the graft enabled,
                    # `layers[0].next_wide_reads` is `None`, so `block_input`
                    # carries no stale pre-Engram snapshot here.
                    residual_streams = engram_graft.apply_after_layer0(
                        residual_streams
                    )
                if idx in loop_capture_indices:
                    loop_saved_states[idx] = residual_streams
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
                            pass1_saved_states=loop_saved_states,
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
                        self._read_aux_hidden_state(residual_streams, block_input)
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


class Mistral5HybridState(HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    """Linear-attention state layout & hybrid block packing for Mistral 5."""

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


def prepare_mistral5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Map checkpoint names and quantize the weights of MXFP8 layers, which are
    stored in BF16 next to their `qscale_weight`."""
    mxfp8_layers: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase) and module.weight.dtype == MXFP8_VALUE_DTYPE:
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            mxfp8_layers.update(f"{parent}{dot}{shard}" for shard in shards)

    pending: dict[str, dict[str, torch.Tensor]] = {}
    for raw_name, tensor in weights:
        mapped_name = map_name(raw_name)
        if mapped_name is None:
            continue
        layer, _, leaf = mapped_name.rpartition(".")
        if layer not in mxfp8_layers:
            yield mapped_name, tensor
        elif layer not in pending:
            # The loader may reuse the tensor's memory once it yields the next one.
            pending[layer] = {leaf: tensor.detach().to("cpu", copy=True)}
        else:
            pair = {leaf: tensor, **pending.pop(layer)}
            qweight, qscale = quantize_weight_to_mxfp8(
                pair["weight"], pair["qscale_weight"]
            )
            yield f"{layer}.weight", qweight
            yield f"{layer}.weight_scale", qscale

    assert not pending, (
        f"MXFP8 layers missing a weight or qscale_weight: {sorted(pending)[:8]}"
    )


class Mistral5ForCausalLM(
    nn.Module,
    Mistral5HybridState,
    SupportsPP,
    MixtureOfExperts,
    SupportsEagle3,
):
    """vLLM-native text CausalLM for Mistral 5."""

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
        self._model_dir = vllm_config.model_config.model
        self._tokenizer_dir = vllm_config.model_config.tokenizer
        self._spec_config = vllm_config.speculative_config
        self._watermark_config = getattr(vllm_config, "watermark_config", None)
        self._split_lm_head = None
        self._use_fp64_gumbel = bool(
            getattr(vllm_config.model_config, "use_fp64_gumbel", False)
        )
        self._max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self._num_spec_tokens = int(vllm_config.num_speculative_tokens)
        self.model = Mistral5Model(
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
                from vllm.models.mistral.mistral5.nvidia.freeweights import (
                    MistralLarge5FreeweightsModelState,
                )

                return MistralLarge5FreeweightsModelState

            self.get_model_state_cls = get_model_state_cls

    def _init_moe_metadata(self) -> None:
        self.expert_weights = []
        self.moe_layers = []
        example_moe: MistralLatentMoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, Mistral5DecoderLayer) and isinstance(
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
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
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
            from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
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
        # W8-7 P1-6: a mixed prefill+decode batch containing a request that
        # still awaits its step-0 round with a `[THINK]` ban armed — bail for
        # this single round so `Sampler` / `RejectionSampler` can mask
        # `[THINK]` BEFORE `apply_min_p` (0.1% of rounds; `exact_ze_argmax`
        # has no pre-min_p masking hook). Host-only check.
        autothink = getattr(sampler, "autothink", None)
        if (
            autothink is not None
            and autothink.any_ban
            and autothink.any_awaiting_step0(idx_mapping_np)
        ):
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
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            gather_draft_sampled,
        )
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            _exact_ze_verify_and_count_kernel,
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
                from vllm.models.mistral.mistral5.nvidia.split_lm_head import (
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
        # W8-7 AutoThink: zero-overhead budget-forcing hook that keeps the
        # `SplitDF12LMHead` fast path 100% active (NO `has_extra_logits_proc`
        # flip, NO LogitsProcessor). On 99.8% of rounds `any_forced_end` is
        # False -> zero GPU ops (single attribute check). On the ONE round
        # where AutoThink closes `[/THINK]` (budget reached or DEER/CORE
        # early-exit), ONLY row `start_idx + 0` of the flagged request is
        # forced to the end marker — rows `1..7` stay untouched, so MTP-7
        # drafts after `[/THINK]` are rejected losslessly by
        # `_exact_ze_verify_and_count_kernel` with NO `[/THINK][/THINK]`
        # double emission.
        if autothink is not None and autothink.any_forced_end:
            force_action = autothink.force_action.gpu
            per_row_action = force_action.index_select(
                0, input_batch.expanded_idx_mapping
            )
            row0_hit = (per_row_action > 0) & (
                input_batch.expanded_local_pos == 0
            )
            best_tok = torch.where(
                row0_hit, per_row_action.to(best_tok.dtype), best_tok
            )
        sampled = draft_sampled.new_empty(
            input_batch.num_reqs,
            rejection_sampler.num_speculative_steps + 1,
            dtype=torch.int64,
        )
        num_sampled = sampled.new_empty(input_batch.num_reqs, dtype=torch.int32)
        num_rejected = sampled.new_empty(input_batch.num_reqs, dtype=torch.int32)
        best_tok_col = best_tok.view(m, 1)
        best_val_col = best_val.view(m, 1)
        _exact_ze_verify_and_count_kernel[(input_batch.num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            num_rejected,
            draft_sampled,
            best_val_col,
            best_val_col.stride(0),
            best_tok_col,
            best_tok_col.stride(0),
            input_batch.cu_num_logits,
            input_batch.seq_lens,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
            1,
            PADDED_VOCAB_NUM_BLOCKS=1,
            num_warps=1,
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
        return prepare_mistral5_weights(
            self,
            self.packed_modules_mapping,
            weights,
            lambda raw_name: map_mistral5_weight_name(raw_name, sublayer_blocks),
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
            from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
                build_tekken_ranked_vocab_ids,
                quantize_bf16_to_int4_g128,
            )

            w_head = self.lm_head.weight.data
            max_int4 = w_head.shape[0]
            raw_cap = os.environ.get("VLLM_MTP_DRAFT_VOCAB_CAP", "").strip()
            cap_val = int(raw_cap) if raw_cap.isdigit() else 0
            default_cap = min(131072, w_head.shape[0] // 2)
            n_int4 = (
                min(cap_val, max_int4)
                if cap_val > 0
                else min(default_cap, max_int4)
            )
            if n_int4 >= 1256:
                use_ranked = (
                    os.environ.get("VLLM_MTP_DRAFT_RANKED_VOCAB", "0")
                    .strip()
                    .lower()
                    in ("1", "true", "yes")
                )
                rej_method = (
                    getattr(self._spec_config, "rejection_sample_method", None)
                    if self._spec_config is not None
                    else None
                )
                exact_ze_on = (
                    os.environ.get("VLLM_EXACT_ZE", "0").strip().lower()
                    in ("1", "true", "yes")
                    and self._watermark_config is None
                    and rej_method not in ("block", "fly", "synthetic")
                )
                draft_prob = (
                    self._spec_config is not None
                    and getattr(self._spec_config, "draft_sample_method", None)
                    == "probabilistic"
                )
                ranked_ids: torch.Tensor | None = None
                if use_ranked and n_int4 < w_head.shape[0] and (
                    exact_ze_on or not draft_prob
                ):
                    ranked_ids = build_tekken_ranked_vocab_ids(
                        self._tokenizer_dir or self._model_dir,
                        n_int4,
                        w_head.shape[0],
                    )
                    if ranked_ids is None and self._model_dir != self._tokenizer_dir:
                        ranked_ids = build_tekken_ranked_vocab_ids(
                            self._model_dir, n_int4, w_head.shape[0]
                        )
                    if ranked_ids is None:
                        logger.warning(
                            "VLLM_MTP_DRAFT_RANKED_VOCAB=1 requested but "
                            "tekken.json could not be loaded for %s; falling "
                            "back to contiguous [0..%d).",
                            self._tokenizer_dir or self._model_dir,
                            n_int4,
                        )
                elif use_ranked and n_int4 < w_head.shape[0]:
                    logger.warning(
                        "VLLM_MTP_DRAFT_RANKED_VOCAB=1 skipped because "
                        "probabilistic DraftLogitsCache is active without "
                        "compatible VLLM_EXACT_ZE=1 (rej_method=%s, "
                        "watermark=%s).",
                        rej_method,
                        self._watermark_config is not None,
                    )
                if ranked_ids is not None:
                    int4_w = quantize_bf16_to_int4_g128(
                        w_head, row_indices=ranked_ids
                    )
                    self.lm_head._draft_int4_weight = int4_w
                    logger.info(
                        "VLLM_MTP_DRAFT_INT4_LM_HEAD=1 + RANKED_VOCAB=1: "
                        "draft-only INT4-g128 lm_head %d/%d ranked Tekken rows "
                        "%.1f MiB GPU0 (target stays bit-exact)",
                        n_int4,
                        w_head.shape[0],
                        int4_w.nbytes / (1024 * 1024),
                    )
                else:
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
            from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
                compress_bf16_to_df12,
            )

            w = self.lm_head.weight.data
            orig_mb = w.numel() * 2 / (1024 * 1024)
            split_env = (
                os.environ.get("VLLM_SPLIT_VOCAB_LM_HEAD", "").strip().lower()
            )
            if (
                split_env in ("1", "true", "yes")
                and torch.accelerator.device_count() >= 2
                and w.shape[0] % 2 == 0
                and (w.shape[0] // 2) % 8192 == 0
            ):
                from vllm.models.mistral.mistral5.nvidia.split_lm_head import (
                    SplitDF12LMHead,
                    split_df12_weight,
                )

                half = w.shape[0] // 2
                default_max_rows = max(
                    16, self._max_num_reqs * (self._num_spec_tokens + 1)
                )
                max_rows = int(
                    os.environ.get(
                        "VLLM_SPLIT_VOCAB_LM_HEAD_MAX_ROWS",
                        str(default_max_rows),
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
                    torch.empty((0, w.shape[1]), dtype=w.dtype, device=w.device),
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
                    torch.empty((0, w.shape[1]), dtype=w.dtype, device=w.device),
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
        df12_trunk = os.environ.get("VLLM_DFLOAT11_TRUNK", "").strip().lower()
        if df12_trunk in ("1", "true", "all", "wqkv"):
            compress_gdp_trunk_df12(self.model.layers, df12_trunk)
        if os.environ.get("VLLM_DFLOAT11_LATENT", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
                compress_bf16_to_df12,
            )

            orig_bytes = 0
            comp_bytes = 0
            n_comp = 0
            for layer in self.model.layers:
                mlp = getattr(layer, "mlp", None)
                targets = (
                    getattr(mlp, "routed_expert_down_proj", None),
                    getattr(mlp, "routed_expert_up_proj", None),
                )
                for lin in targets:
                    if (
                        lin is None
                        or not hasattr(lin, "weight")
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
                        torch.empty(
                            (0, w.shape[1]), dtype=w.dtype, device=w.device
                        ),
                        requires_grad=False,
                    )
                    del w
                    n_comp += 1
            if n_comp:
                torch.accelerator.empty_cache()
                logger.info(
                    "VLLM_DFLOAT11_LATENT=1: bit-exact DF12 compressed %d "
                    "latent MoE projections %.1f MiB -> %.1f MiB "
                    "(saved %.1f MiB)",
                    n_comp,
                    orig_bytes / (1024 * 1024),
                    comp_bytes / (1024 * 1024),
                    (orig_bytes - comp_bytes) / (1024 * 1024),
                )
        if os.environ.get("VLLM_BF16_ROUTER_WEIGHT", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            n_conv = 0
            saved_bytes = 0
            for layer in self.model.layers:
                gate = getattr(getattr(layer, "mlp", None), "gate", None)
                if (
                    gate is None
                    or not hasattr(gate, "weight")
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
                        "VLLM_BF16_ROUTER_WEIGHT=1: layer %s gate weight is "
                        "not representable in BF16; keeping FP32",
                        layer.layer_idx,
                    )
            if n_conv:
                logger.info(
                    "VLLM_BF16_ROUTER_WEIGHT=1: converted %d router weights to "
                    "BF16 (saved %.1f MiB)",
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
    from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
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
class Mistral5ForConditionalGeneration(
    PixtralForConditionalGeneration,
    Mistral5HybridState,
    MixtureOfExperts,
):
    """Pixtral multimodal wrapper around vLLM-native `Mistral5ForCausalLM`."""

    supports_encoder_tp_data = True
    language_model: Mistral5ForCausalLM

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
        self._vco_enabled = (
            os.environ.get("VLLM_MISTRAL_VISION_CPU_OFFLOAD") == "1"
        )
        self._vco = None
        if self._vco_enabled:
            from vllm.models.mistral.mistral5.nvidia.vision_cpu_offload import (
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
            from vllm.v1.worker.encoder_cudagraph_defs import (
                EncoderCudaGraphConfig,
            )

            return EncoderCudaGraphConfig(
                modalities=[],
                buffer_keys=[],
                out_hidden_size=self.config.text_config.hidden_size,
            )
        return super().get_encoder_cudagraph_config()
