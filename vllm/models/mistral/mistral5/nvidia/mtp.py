# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`Mistral5MTP`) for Mistral 5."""

import copy
import os
from collections import deque
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
    VocabParallelEmbeddingShardIndices,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.model import (
    _map_mistral5_layer_subname,
    prepare_mistral5_weights,
)
from vllm.models.mistral.mistral5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")


def map_mistral5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `Mistral5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_mistral5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


def _draft_vocab_cap() -> int:
    """Return `VLLM_MTP_DRAFT_VOCAB_CAP`, or 0 when disabled."""
    return int(os.environ.get("VLLM_MTP_DRAFT_VOCAB_CAP", "0"))


class _CappedParallelLMHead(nn.Module):
    """Full-vocab lm_head view restricted to the Tekken v15 identity prefix.

    Tekken v15 assigns IDs 0..999 to special tokens and 1000..1255 to the
    256 bytes, followed by BPE merges in frequency order, so the capped
    head can reuse token IDs verbatim -- no index remapping. LogitsProcessor
    only needs `weight`, `quant_method`, `tp_size`, `shard_indices`, and
    `bias`; the shared head itself is left untouched.
    """

    def __init__(self, base: VocabParallelEmbedding, cap: int) -> None:
        super().__init__()
        assert isinstance(base, VocabParallelEmbedding), type(base)
        assert base.tp_size == 1, (
            "VLLM_MTP_DRAFT_VOCAB_CAP needs a full-vocab lm_head "
            f"(tp_size=1), got tp_size={base.tp_size}"
        )
        if not isinstance(
            base.quant_method,
            (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
        ):
            raise ValueError("VLLM_MTP_DRAFT_VOCAB_CAP needs an unquantized lm_head")
        self.base = base
        self.cap = cap

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight[: self.cap]

    @property
    def quant_method(self):
        return self.base.quant_method

    @property
    def tp_size(self) -> int:
        return 1

    @property
    def shard_indices(self) -> VocabParallelEmbeddingShardIndices:
        # The capped head owns rows [0, cap) with no padding, so the
        # LogitsProcessor's outside-vocab masking is a no-op.
        return VocabParallelEmbedding._get_indices(
            self.cap, self.cap, self.cap, self.cap, 0, 1
        )

    @property
    def bias(self) -> torch.Tensor | None:
        bias = getattr(self.base, "bias", None)
        return None if bias is None else bias[: self.cap]


class Mistral5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # ty: ignore[incompatible-method-override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class Mistral5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for Mistral 5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError("Mistral5MTP requires mtp.dsa with index_topk configured")
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def set_kv_only_final_rows(self, indices: torch.Tensor | None) -> None:
        self._kv_only_final_rows = indices
        self.self_attn.set_kv_only_final_rows(indices)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        # The shortcut reads the pre-attention residual, which
        # post_attention_layernorm may update in place. Delay the clone until
        # after any final-row slicing (self_attn never mutates residual).
        attn_out = self.self_attn(normed_attn)
        indices = getattr(self, "_kv_only_final_rows", None)
        if indices is not None:
            residual = residual[indices]
            if indices.numel() == 0:
                return hidden_states[:0], residual
        shortcut_in = residual.clone() if self.has_shortcut else None
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class Mistral5MTPModel(nn.Module):
    """Inner model container for `Mistral5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(
                f"Unsupported Mistral 5 MTP norm_strategy={norm_strategy!r}"
            )

        self.eagle_linear = Mistral5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        topk_width = topk if topk is not None else 1
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        num_mtp_layers = config.num_hidden_layers
        if num_mtp_layers == 1:
            # Single-layer drafts share the target's buffer in
            # `load_eagle_model`, so allocate only that one buffer.
            self.topk_indices_buffer = torch.empty(
                max_tokens,
                topk_width,
                dtype=torch.int32,
                device=current_platform.device_type,
            )
            layer_buffers = [self.topk_indices_buffer]
        else:
            # Multi-layer drafts keep per-layer buffers, carved from one
            # contiguous slab, so draft steps read per-layer indices.
            slab = torch.empty(
                num_mtp_layers * max_tokens,
                topk_width,
                dtype=torch.int32,
                device=current_platform.device_type,
            )
            self.topk_indices_buffers = [
                slab[i * max_tokens : (i + 1) * max_tokens]
                for i in range(num_mtp_layers)
            ]
            self.topk_indices_buffer = self.topk_indices_buffers[0]
            layer_buffers = self.topk_indices_buffers

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): Mistral5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=layer_buffers[i],
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        # W8-5 Feature B: `WideMTPInputBridge` + its GPU scalar active flag,
        # attached by `Mistral5LoopCoreController.attach_mtp_model`. Both stay
        # None when looping is disabled -> single `is not None` check per
        # forward (zero overhead when LOOP_CORE=0 or mtp_bridge_rank=0).
        # W8-6 P1-3: non-owning references (`object.__setattr__`) so the
        # bridge never lands in `_modules` / `state_dict()`.
        object.__setattr__(self, "_loop_mtp_bridge", None)
        object.__setattr__(self, "_loop_mtp_bridge_flag", None)
        # W8-6 P1-2: the bridge applies to draft step 0 (`_prefill`) ONLY.
        # `on_prefill_begin` arms it, `on_prefill_end` /
        # `on_kv_only_prefill_end` disarm it so autoregressive draft steps
        # 1..K-1 stay bit-exact (bridge op completely absent).
        self._loop_mtp_bridge_step0_active: bool = True

    def set_skip_topk(self, skip: bool) -> None:
        for layer in self.layers.values():
            layer.self_attn.skip_topk = skip

    def set_loop_mtp_bridge_step0(self, active: bool) -> None:
        """Scope the `WideMTPInputBridge` to draft step 0 only."""
        self._loop_mtp_bridge_step0_active = bool(active)

    def set_kv_only_last_token_indices(
        self, indices: torch.Tensor | None
    ) -> None:
        self._kv_only_last_token_indices = indices
        self._layer_sliced = False
        if indices is None:
            for layer in self.layers.values():
                layer.set_kv_only_final_rows(None)
            return
        if self.config.num_hidden_layers == 1:
            layer = self.layers[str(self.layer_offset)]
            layer.set_kv_only_final_rows(indices)
            self._layer_sliced = True

    def compact_topk_indices(self, slot_ids: torch.Tensor) -> None:
        num_slots = slot_ids.numel()
        if num_slots == 0:
            return
        compacted: set[int] = set()
        for layer in self.layers.values():
            buf = getattr(layer.self_attn.attn, "topk_indices_buffer", None)
            if buf is None or id(buf) in compacted:
                continue
            compacted.add(id(buf))
            safe = slot_ids.clamp(0, buf.shape[0] - 1)
            buf[:num_slots] = buf[safe]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        # W8-5 Feature B: bridge the target hidden states into the draft with
        # a low-rank FP32 delta, gated by the GPU scalar flag (exact 0.0 on
        # Pass 1 -> bit-exact identity, CUDA-graph safe in a single graph).
        # W8-6 P1-2: only on draft step 0 (`_prefill`) — steps 1..K-1 take
        # the bit-exact passthrough (no bridge op at all).
        if self._loop_mtp_bridge is not None and self._loop_mtp_bridge_step0_active:
            hidden_states = self._loop_mtp_bridge(
                hidden_states, self._loop_mtp_bridge_flag
            )
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        residual: torch.Tensor | None = None
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
        indices = getattr(self, "_kv_only_last_token_indices", None)
        if (
            indices is not None
            and residual is not None
            and not getattr(self, "_layer_sliced", False)
        ):
            x = x[indices]
            residual = residual[indices]
        if x.shape[0] == 0:
            return x
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class Mistral5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for Mistral 5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, (
            "Mistral 5 MTP requires a speculative config"
        )
        assert speculative_config.draft_model_config is not None, (
            "Mistral 5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = Mistral5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.
        self.draft_vocab_cap = _draft_vocab_cap()
        if (
            self.draft_vocab_cap == 0
            and os.environ.get("VLLM_MTP_DRAFT_INT4_LM_HEAD", "0")
            .strip()
            .lower()
            in ("1", "true", "yes")
        ):
            self.draft_vocab_cap = min(131072, draft_hf_config.vocab_size // 2)
        if 0 < self.draft_vocab_cap < draft_hf_config.vocab_size:
            if self.draft_vocab_cap < 1256:
                raise ValueError(
                    "VLLM_MTP_DRAFT_VOCAB_CAP must be >= 1256 (1000 Tekken "
                    "special tokens + 256 bytes) so that rows 0..cap-1 map "
                    f"1:1 to token IDs, got {self.draft_vocab_cap}"
                )
        else:
            self.draft_vocab_cap = 0
        # Draft-half window: draft over rows [0, split.half) (GPU0-resident
        # rows only, no GPU1 PCIe sync) unless recent target-emitted ids
        # prove the tail vocabulary is hot, then fall back to the full
        # 131K draft head. The target verifier always sees the full vocab.
        self.half_window_ids = deque(maxlen=32)
        exact_ze = (
            os.environ.get("VLLM_EXACT_ZE", "0").strip().lower()
            in ("1", "true", "yes")
        )
        self.half_window_enabled = (
            os.environ.get("VLLM_MTP_DRAFT_HALF_WINDOW", "0") == "1"
            and not exact_ze
        )

        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            self.draft_vocab_cap or draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )
        self._capped_lm_head = None
        if self.draft_vocab_cap:
            logger.info_once(
                "VLLM_MTP_DRAFT_VOCAB_CAP=%d active: draft lm_head capped to "
                "the Tekken identity prefix; the target still verifies over "
                "the full %d-token vocabulary.",
                self.draft_vocab_cap,
                draft_hf_config.vocab_size,
            )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def set_kv_only_last_token_indices(
        self, indices: torch.Tensor | None
    ) -> None:
        self.model.set_kv_only_last_token_indices(indices)

    def set_loop_mtp_bridge_step0(self, active: bool) -> None:
        """Forward the step-0-only bridge scope to the inner model."""
        self.model.set_loop_mtp_bridge_step0(active)

    def _int4_draft_expected_n(self, int4_w) -> int | None:
        """Return `expected_n` iff `int4_w` can legally serve draft logits.

        Ranked INT4 weights (`vocab_id_map is not None`) require exact
        `expected_n == int4_w.N` so `compute_logits*` and `draft_vocab_id_map`
        stay in strict lockstep without truncating upper-vocab ranked entries.
        """
        cap = self.draft_vocab_cap
        expected_n = cap or getattr(
            self.logits_processor, "vocab_size", int4_w.N
        )
        if int4_w.vocab_id_map is not None:
            if (
                expected_n == int4_w.N
                and int4_w.vocab_id_map.shape[0] == expected_n
            ):
                return expected_n
            return None
        return expected_n if expected_n <= int4_w.N else None

    @property
    def draft_vocab_id_map(self) -> torch.Tensor | None:
        """Optional int32[N] map from draft logit col -> full vocab token ID."""
        int4_w = getattr(self.lm_head, "_draft_int4_weight", None)
        if int4_w is None or int4_w.vocab_id_map is None:
            return None
        if self._int4_draft_expected_n(int4_w) is not None:
            return int4_w.vocab_id_map
        return None

    def compute_logits_with_row_max(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute draft logits and optional fused ordered-int32 per-row max."""
        int4_w = getattr(self.lm_head, "_draft_int4_weight", None)
        if int4_w is not None:
            expected_n = self._int4_draft_expected_n(int4_w)
            sc = self.logits_processor.soft_cap
            head_dtype = self.logits_processor.head_dtype
            if (
                expected_n is not None
                and sc is None
                and (head_dtype is None or head_dtype == torch.bfloat16)
            ):
                from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
                    int4_g128_linear,
                )

                logits, row_max_ord = int4_g128_linear(
                    hidden_states,
                    int4_w,
                    n_rows=expected_n,
                    return_row_max_ordered=True,
                )
                return logits, row_max_ord
        return self.compute_logits(hidden_states), None

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        int4_w = getattr(self.lm_head, "_draft_int4_weight", None)
        if int4_w is not None:
            expected_n = self._int4_draft_expected_n(int4_w)
            if expected_n is not None:
                from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
                    int4_g128_linear,
                )

                logits = int4_g128_linear(
                    hidden_states, int4_w, n_rows=expected_n
                )
                sc = self.logits_processor.soft_cap
                if sc is not None:
                    logits = sc * torch.tanh(logits / sc)
                head_dtype = self.logits_processor.head_dtype
                if head_dtype is not None and logits.dtype != head_dtype:
                    logits = logits.to(head_dtype)
                return logits
        split = getattr(self.lm_head, "_df12_split", None)
        if split is not None:
            fast_cap = (
                self.draft_vocab_cap
                if self.draft_vocab_cap and self.draft_vocab_cap <= split.half
                else split.half
            )
            if self.half_window_enabled:
                rare = (
                    sum(1 for t in self.half_window_ids if t >= fast_cap) >= 2
                )
                logits = (
                    split.forward_full(hidden_states)
                    if rare
                    else split.draft_linear(hidden_states, fast_cap)
                )
            elif self.draft_vocab_cap and self.draft_vocab_cap <= split.half:
                logits = split.draft_linear(hidden_states, self.draft_vocab_cap)
            else:
                logits = split.forward_full(hidden_states)
            sc = self.logits_processor.soft_cap
            if sc is not None:
                logits = sc * torch.tanh(logits / sc)
            head_dtype = self.logits_processor.head_dtype
            if head_dtype is not None and logits.dtype != head_dtype:
                logits = logits.to(head_dtype)
            return logits
        df12_w = getattr(self.lm_head, "_df12_weight", None)
        if df12_w is not None:
            from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
                df12_linear,
            )

            # Fast path for the DF12-compressed lm_head.
            logits = df12_linear(
                hidden_states, df12_w, n_rows=self.draft_vocab_cap or None
            )
            sc = self.logits_processor.soft_cap
            if sc is not None:
                logits = sc * torch.tanh(logits / sc)
            head_dtype = self.logits_processor.head_dtype
            if head_dtype is not None and logits.dtype != head_dtype:
                logits = logits.to(head_dtype)
            return logits

        if self.draft_vocab_cap:
            # `share_target_lm_head` swaps in the target head after `__init__`,
            # so build/refresh the capped view lazily on the live head.
            if (
                self._capped_lm_head is None
                or self._capped_lm_head.base is not self.lm_head
            ):
                self._capped_lm_head = _CappedParallelLMHead(
                    self.lm_head, self.draft_vocab_cap
                )
            return self.logits_processor(self._capped_lm_head, hidden_states)
        return self.logits_processor(self.lm_head, hidden_states)

    def observe_draft_context_ids(self, ids: Iterable[int]) -> None:
        """Record target-emitted token ids (host-side values only) for the
        draft-half window toggle. Never reads device memory."""
        if not self.half_window_enabled:
            return
        for t in ids:
            ti = int(t)
            if ti >= 0:
                self.half_window_ids.append(ti)

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_")

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mtp_weights = (
            (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
        )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        prepared = prepare_mistral5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: map_mistral5_mtp_weight_name(
                raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
            ),
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}

    def process_weights_after_loading(self) -> None:
        from vllm.models.mistral.mistral5.nvidia.mtp_static_hot import (
            maybe_attach_mtp_route_counter,
            maybe_compact_mtp_hot_experts,
        )

        maybe_attach_mtp_route_counter(self)
        maybe_compact_mtp_hot_experts(self)

        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            HummingIndexedExperts,
        )
        from vllm.models.mistral.mistral5.nvidia.humming_df_scale import (
            enable_humming_df_scale,
            is_df_scale_enabled,
            pack_df2_w13_scale,
            pack_df4_w2_scale,
        )

        if is_df_scale_enabled():
            enable_humming_df_scale()
            layers_container = getattr(self, "layers", None)
            if layers_container is None:
                layers_container = getattr(
                    getattr(self, "model", None), "layers", None
                )
            if layers_container is not None:
                layers = (
                    layers_container.values()
                    if hasattr(layers_container, "values")
                    else layers_container
                )
                n_packed = 0
                for layer in layers:
                    mlp = getattr(layer, "mlp", None)
                    routed = getattr(
                        getattr(mlp, "experts", None), "routed_experts", None
                    )
                    if routed is None:
                        continue
                    qm = getattr(routed, "quant_method", None)
                    fe = None
                    if qm is not None:
                        mk = getattr(qm, "moe_kernel", None)
                        fe = (
                            getattr(mk, "fused_experts", None)
                            if mk is not None
                            else None
                        )
                    if not isinstance(fe, HummingIndexedExperts):
                        continue
                    s13 = getattr(routed, "w13_weight_scale", None)
                    s2 = getattr(routed, "w2_weight_scale", None)
                    packed = False
                    if isinstance(s13, torch.Tensor) and s13.ndim == 3 and tuple(
                        s13.shape[1:]
                    ) == (24, 4096):
                        routed.w13_weight_scale = torch.nn.Parameter(
                            pack_df2_w13_scale(s13.detach().view(torch.uint8)),
                            requires_grad=False,
                        )
                        packed = True
                    if isinstance(s2, torch.Tensor) and s2.ndim == 3 and tuple(
                        s2.shape[1:]
                    ) == (128, 768):
                        routed.w2_weight_scale = torch.nn.Parameter(
                            pack_df4_w2_scale(
                                s2.detach().view(torch.uint8),
                                ptr_device=s2.device,
                            ),
                            requires_grad=False,
                        )
                        packed = True
                    if not packed:
                        continue
                    if qm is not None:
                        new_qc = qm.get_fused_moe_quant_config(routed)
                        qm.moe_quant_config = new_qc
                        fe.quant_config = new_qc
                    n_packed += 1
                if n_packed:
                    logger.info(
                        "MTP DF-scale packing applied to %d layers",
                        n_packed,
                    )

        self._apply_mtp_latent_df12_and_bf16_router()

    def _apply_mtp_latent_df12_and_bf16_router(self) -> None:
        """Mirror target VLLM_DFLOAT11_LATENT and VLLM_BF16_ROUTER_WEIGHT on
        MTP layer(s) so all 3 draft steps unlock SMEM-free W10-6 sm86_gemv_v2
        with 100% bit-exact DF12/BF16 weights."""
        layers_container = getattr(self, "layers", None)
        if layers_container is None:
            layers_container = getattr(
                getattr(self, "model", None), "layers", None
            )
        if layers_container is None:
            return
        layers = (
            list(layers_container.values())
            if hasattr(layers_container, "values")
            else list(layers_container)
        )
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
            for layer in layers:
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
                    "MTP VLLM_DFLOAT11_LATENT=1: bit-exact DF12 compressed "
                    "%d latent MoE projections %.1f MiB -> %.1f MiB "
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
            for layer in layers:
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
                        "MTP VLLM_BF16_ROUTER_WEIGHT=1: MTP gate weight is "
                        "not representable in BF16; keeping FP32"
                    )
            if n_conv:
                logger.info(
                    "MTP VLLM_BF16_ROUTER_WEIGHT=1: converted %d MTP router "
                    "weights to BF16 (saved %.1f MiB)",
                    n_conv,
                    saved_bytes / (1024 * 1024),
                )
