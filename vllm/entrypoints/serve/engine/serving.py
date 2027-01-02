# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
import os
from collections.abc import Mapping
from http import HTTPStatus

from fastapi import Request

from vllm import PromptType, SamplingParams, envs
from vllm.config import ModelConfig
from vllm.entrypoints.openai.models.serving import (
    OpenAIModelRegistry,
    OpenAIServingModels,
)
from vllm.entrypoints.pooling.types import AnyPoolingRequest
from vllm.entrypoints.serve import create_error_response
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.engine.types import AnyRequest
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import VLLMNotFoundError
from vllm.inputs import EngineInput
from vllm.lora.request import LoRARequest
from vllm.renderers.inputs.preprocess import (
    extract_prompt_components,
    extract_prompt_len,
)
from vllm.sampling_params import BeamSearchParams
from vllm.tracing import contains_trace_headers, extract_trace_headers
from vllm.utils import random_uuid

# W8-8: prefix-cache salt for Engram-L1-Graft-V3 serving. Inlined here
# (NOT imported from `vllm.models.mistral.mistral5.nvidia.engram_graft`)
# so lossless / non-Mistral serving has zero extra import cost.
ENGRAM_SALT = "__engram_l1_v3__"

# Track-4 split-salt: stock base-alias salt (shared prefix partition) and
# the suffix-only uncensored freeweights isolation tag.
FW_BASE_SALT = "__fw_base__"
FW_UNCENS_SALT = "__fw_uncens__"

# Truthy values for the `VLLM_MISTRAL5_ENGRAM_GRAFT` master switch (kept
# in sync with `engram_graft._env_flag`).
_ENGRAM_GRAFT_FLAGS = ("1", "true", "yes", "on")


def _parse_valid_alpha(raw: object) -> float:
    """Parse an `engram_alpha` request value, rejecting bools and
    non-finite floats with a `ValueError` (P1-3).

    `True` / `False` are common JSON accidentals (a boolean is not an
    alpha), and `inf` / `nan` would poison both the graft equation and the
    per-alpha cache salt. Negative values are returned unchanged (callers
    treat `<= 0.0` as an explicit opt-out).
    """
    if isinstance(raw, bool):
        raise ValueError(f"Invalid engram_alpha (bool): {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid engram_alpha: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Invalid engram_alpha (non-finite): {raw!r}")
    return val


def _parse_suffix_start(raw: object) -> int:
    """Parse the optional per-request `engram_suffix_start_pos` value
    (mirrors `engram_graft._parse_suffix_start`, inlined here like
    `_parse_valid_alpha` so non-Mistral serving pays zero extra import
    cost): clamped to a non-negative int; invalid values fall back to `0`,
    which never alters the cache salt (P1-1).

    `True` / `False` are rejected BEFORE `int()` (a bool is not a
    position, and `int(True) == 1` would otherwise silently arm a bogus
    1-token suffix window); non-finite floats raise inside `int()`
    (`float("inf")` -> `OverflowError`, `nan` -> `ValueError`) and are
    absorbed into the same `0` fallback.
    """
    if isinstance(raw, bool):
        return 0
    try:
        val = int(raw)
    except (TypeError, ValueError, OverflowError):
        return 0
    return val if val > 0 else 0


def _env_flag_on(name: str, default: str = "0") -> bool:
    """Truthy-env parsing mirroring `engram_graft._env_flag`."""
    return os.getenv(name, default).strip().lower() in _ENGRAM_GRAFT_FLAGS


def _parse_suffix_only_opt(raw: object) -> bool | None:
    """Parse a per-request `engram_suffix_only` / `freeweights_suffix_only`
    override. `None` (absent) means "fall back to the env flag"; bools pass
    through; strings parse against `_ENGRAM_GRAFT_FLAGS`; any other object
    coerces via `bool()`.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in _ENGRAM_GRAFT_FLAGS
    return bool(raw)


def _split_salt_block_size() -> int:
    """Block size for the split-salt boundary `P` (default 1600, matching
    the Mistral-5 hybrid block size); clamped to >= 16."""
    try:
        block_size = int(os.getenv("VLLM_SPLIT_SALT_BLOCK_SIZE", "1600"))
    except ValueError:
        block_size = 1600
    return max(block_size, 16)


def _suffix_only_prefix_pos(engine_input: EngineInput) -> int:
    """Block-aligned split position `P = ((L - 1) // B) * B` for the prompt
    length `L` (0 when no prompt tokens are available or the prompt fits a
    single block, which falls back to the legacy full cache_salt path)."""
    if not isinstance(engine_input, dict):
        return 0
    prompt_token_ids = engine_input.get("prompt_token_ids")
    if prompt_token_ids is None:
        return 0
    prompt_len = len(prompt_token_ids)
    if prompt_len < 1:
        return 0
    block_size = _split_salt_block_size()
    return ((prompt_len - 1) // block_size) * block_size


def _seed_split_salt_base(engine_input: EngineInput) -> None:
    """Point the base `cache_salt` at the stock base-alias salt so blocks
    below the split position hash identically to Stock. Idempotent (a salt
    whose `|`-separated partition tags already carry `__fw_base__` is left
    untouched, keeping any user salt composition intact)."""
    if not isinstance(engine_input, dict):
        return
    salt = engine_input.get("cache_salt")
    # P2-2: exact partition-tag membership (`a|__fw_base__c` must NOT count).
    if salt and FW_BASE_SALT in salt.split("|"):
        return
    engine_input["cache_salt"] = f"{salt}|{FW_BASE_SALT}" if salt else FW_BASE_SALT


def _append_split_salt_suffix(engine_input: EngineInput, pos: int, tag: str) -> None:
    """Compose `suffix_cache_salt = (pos, tag)`; an existing suffix tag at
    the same position composes as `existing|tag` (e.g.
    `__fw_uncens__|__engram_l1_v3__`). A tag at a DIFFERENT position never
    silently overwrites the existing guard: the earlier (smaller) position
    wins - it masks strictly more rows - and both tags compose so both
    isolations survive."""
    if not isinstance(engine_input, dict):
        return
    current = engine_input.get("suffix_cache_salt")
    if current is not None:
        # P2-2: `min()` is a no-op when the positions already agree.
        pos = min(current[0], pos)
        tag = f"{current[1]}|{tag}"
    engine_input["suffix_cache_salt"] = (pos, tag)


class BaseServing:
    def __init__(
        self,
        models: OpenAIServingModels | OpenAIModelRegistry,
        model_config: ModelConfig,
        request_logger: RequestLogger | None = None,
    ):
        self.models = models
        self.model_config = model_config
        self.request_logger = request_logger

    async def _get_trace_headers(
        self, headers: Mapping[str, str]
    ) -> Mapping[str, str] | None:
        if not contains_trace_headers(headers):
            return None
        return extract_trace_headers(headers)

    async def _check_model(
        self,
        request: AnyRequest | AnyPoolingRequest,
    ) -> ErrorResponse | None:
        if self.request_logger is not None:
            self.request_logger.log_request_body(request)

        error_response = None

        if self._is_model_supported(request.model):
            return None
        if request.model in self.models.lora_requests:
            return None
        if (
            envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING
            and request.model
            and (load_result := await self.models.resolve_lora(request.model))
        ):
            if isinstance(load_result, LoRARequest):
                return None
            if (
                isinstance(load_result, ErrorResponse)
                and load_result.error.code == HTTPStatus.BAD_REQUEST.value
            ):
                error_response = load_result

        model_name = request.model
        if model_name and len(model_name) > 256:
            model_name = model_name[:256] + "..."
        served_names = ", ".join(model.name for model in self.models.base_model_paths)
        return error_response or self.create_error_response(
            message=(
                f"The model `{model_name}` does not exist. "
                f"Valid aliases: {served_names}."
            ),
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
            param="model",
        )

    def _is_model_supported(self, model_name: str | None) -> bool:
        if not model_name or self.models.skip_model_name_validation:
            return True
        return self.models.is_base_model(model_name)

    @staticmethod
    def create_error_response(
        message: str | Exception,
        err_type: str = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
        param: str | None = None,
    ) -> ErrorResponse:
        return create_error_response(message, err_type, status_code, param)

    def _extract_prompt_components(self, prompt: PromptType | EngineInput):
        return extract_prompt_components(self.model_config, prompt)

    def _extract_prompt_text(self, prompt: PromptType | EngineInput):
        return self._extract_prompt_components(prompt).text

    def _extract_prompt_len(self, prompt: EngineInput):
        return extract_prompt_len(self.model_config, prompt)

    def _log_inputs(
        self,
        request_id: str,
        inputs: PromptType | EngineInput,
        params: SamplingParams | BeamSearchParams | None,
        lora_request: LoRARequest | None,
    ) -> None:
        if self.request_logger is None:
            return

        components = self._extract_prompt_components(inputs)

        self.request_logger.log_inputs(
            request_id,
            components.text,
            components.token_ids,
            components.embeds,
            params=params,
            lora_request=lora_request,
        )

    @staticmethod
    def _base_request_id(
        raw_request: Request | None, default: str | None = None
    ) -> str | None:
        """Pulls the request id to use from a header, if provided."""
        if raw_request is not None and (
            (req_id := raw_request.headers.get("X-Request-Id")) is not None
        ):
            return req_id

        return random_uuid() if default is None else default

    @staticmethod
    def _get_data_parallel_rank(raw_request: Request | None) -> int | None:
        """Pulls the data parallel rank from a header, if provided."""
        if raw_request is None:
            return None

        rank_str = raw_request.headers.get("X-data-parallel-rank")
        if rank_str is None:
            return None

        try:
            return int(rank_str)
        except ValueError:
            return None

    def _get_message_types(self, request: AnyRequest | AnyPoolingRequest) -> set[str]:
        """Retrieve the set of types from message content dicts up
        until `_`; we use this to match potential multimodal data
        with default per modality loras.
        """
        message_types: set[str] = set()

        if not hasattr(request, "messages"):
            return message_types

        messages = request.messages
        if messages is None or isinstance(messages, (str, bytes)):
            return message_types

        for message in messages:
            if (
                isinstance(message, dict)
                and "content" in message
                and isinstance(message["content"], list)
            ):
                for content_dict in message["content"]:
                    if "type" in content_dict:
                        content_type = content_dict["type"]
                        if content_type.startswith("input_"):
                            message_types.add(content_type.removeprefix("input_"))
                        else:
                            message_types.add(content_type.split("_")[0])
        return message_types

    def _get_active_default_mm_loras(
        self, request: AnyRequest | AnyPoolingRequest
    ) -> LoRARequest | None:
        """Determine if there are any active default multimodal loras."""
        # TODO: Currently this is only enabled for chat completions
        # to be better aligned with only being enabled for .generate
        # when run offline. It would be nice to support additional
        # tasks types in the future.
        message_types = self._get_message_types(request)
        default_mm_loras = set()

        for lora in self.models.lora_requests.values():
            # Best effort match for default multimodal lora adapters;
            # There is probably a better way to do this, but currently
            # this matches against the set of 'types' in any content lists
            # up until '_', e.g., to match audio_url -> audio
            if lora.lora_name in message_types:
                default_mm_loras.add(lora)

        # Currently only support default modality specific loras if
        # we have exactly one lora matched on the request.
        if len(default_mm_loras) == 1:
            return default_mm_loras.pop()
        return None

    def _maybe_get_adapters(
        self,
        request: AnyRequest | AnyPoolingRequest,
        supports_default_mm_loras: bool = False,
    ) -> LoRARequest | None:
        if request.model in self.models.lora_requests:
            return self.models.lora_requests[request.model]

        # Currently only support default modality specific loras
        # if we have exactly one lora matched on the request.
        if supports_default_mm_loras:
            default_mm_lora = self._get_active_default_mm_loras(request)
            if default_mm_lora is not None:
                return default_mm_lora

        if self._is_model_supported(request.model):
            return None

        # if _check_model has been called earlier, this will be unreachable
        raise VLLMNotFoundError(f"The model `{request.model}` does not exist.")

    def _apply_freeweights_model_routing(
        self,
        request_model: str | None,
        engine_input: EngineInput,
        sampling_params: SamplingParams | BeamSearchParams,
    ) -> None:
        """Route base-alias requests to base freeweights (strength 0.0).

        Also isolates their prefix cache via the cache salt so routing cannot
        cross-contaminate the raw model's KV pool. Accepts a comma-separated
        alias list (e.g. `mistral-5-nano,mistral-5-nano-loop`) so BOTH the
        lossless and the looped base aliases share strength-0.0 freeweights
        while other aliases (e.g. `mistral-5-nano-uncensored`) keep theirs.

        Track-4 split-salt: on a non-base (uncensored) request with
        `freeweights_suffix_only` active (per-request `extra_args` or
        `VLLM_FREEWEIGHTS_SUFFIX_ONLY`), freeweights stay dormant on the
        stock-shared prefix and activate on the block-aligned suffix
        (worker-side masking via `freeweights_suffix_start_pos`). The base
        `cache_salt` seeds to `__fw_base__` so blocks below the split
        position share 100% with Stock, while the `__fw_uncens__`
        `suffix_cache_salt` isolates the mutated suffix blocks.

        With NO base aliases configured this is a 100% no-op (P0-2): the
        suffix-only split is only meaningful against a live `__fw_base__`
        stock partition, and seeding one would silently re-partition every
        variant's prefix KV.

        P1-2: on a NON-suffix-only request, a caller-armed manual
        `freeweights_suffix_start_pos > 0` masks prefill rows below that
        position worker-side, so the resulting prefix KV differs from
        full-graft KV. It is isolated via the full `cache_salt`
        (`__fw_uncens__|s=<pos>`), mirroring the Engram `|s=<pos>` guard.
        """
        base_aliases = {
            name.strip()
            for name in os.getenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "").split(",")
            if name.strip()
        }
        if not base_aliases:
            return
        if request_model in base_aliases:
            if isinstance(sampling_params, SamplingParams):
                extra = (
                    dict(sampling_params.extra_args)
                    if sampling_params.extra_args
                    else {}
                )
                extra.setdefault("freeweights_strength", 0.0)
                sampling_params.extra_args = extra
            if isinstance(engine_input, dict):
                salt = engine_input.get("cache_salt")
                engine_input["cache_salt"] = (
                    f"{salt}|{FW_BASE_SALT}" if salt else FW_BASE_SALT
                )
            return
        if not isinstance(sampling_params, SamplingParams):
            return
        extra = dict(sampling_params.extra_args) if sampling_params.extra_args else {}
        suffix_only = _parse_suffix_only_opt(extra.get("freeweights_suffix_only"))
        if suffix_only is None:
            suffix_only = _env_flag_on("VLLM_FREEWEIGHTS_SUFFIX_ONLY")
        if not suffix_only:
            # P1-2: manual worker-side suffix window WITHOUT the suffix-only
            # flag. Rows below the manual position stay lossless while the
            # rest gets freeweights, so that prefix KV differs from both
            # Stock and full-graft KV - isolate via the cache salt (same
            # `|s=<pos>` guard the Engram fallback path uses).
            manual_pos = _parse_suffix_start(extra.get("freeweights_suffix_start_pos"))
            if manual_pos > 0 and isinstance(engine_input, dict):
                salt = engine_input.get("cache_salt")
                tag = f"{FW_UNCENS_SALT}|s={manual_pos}"
                engine_input["cache_salt"] = f"{salt}|{tag}" if salt else tag
            return
        split_pos = _suffix_only_prefix_pos(engine_input)
        if split_pos <= 0:
            # Short prompt: no shared prefix to split; identical to today.
            return
        extra["freeweights_suffix_start_pos"] = split_pos
        sampling_params.extra_args = extra
        _seed_split_salt_base(engine_input)
        _append_split_salt_suffix(engine_input, split_pos, FW_UNCENS_SALT)

    def _apply_loop_core_model_routing(
        self,
        request_model: str | None,
        sampling_params: SamplingParams | BeamSearchParams,
    ) -> None:
        """Mark loop served-alias requests for per-request Pass-2 looping.

        `VLLM_MISTRAL5_LOOP_MODEL_NAMES` is a comma-separated alias list
        (default empty = feature fully off). Loop-alias requests set
        `extra_args["loop_core_enabled"]` (an explicit caller override in
        `extra_args` wins). NO `cache_salt` is added: the prefill KV cache is
        100% bit-exact shared between looped and unlooped aliases.
        """
        loop_aliases = {
            name.strip()
            for name in os.getenv("VLLM_MISTRAL5_LOOP_MODEL_NAMES", "").split(",")
            if name.strip()
        }
        if not loop_aliases or not isinstance(sampling_params, SamplingParams):
            return
        extra = dict(sampling_params.extra_args) if sampling_params.extra_args else {}
        extra.setdefault("loop_core_enabled", bool(request_model in loop_aliases))
        sampling_params.extra_args = extra

    def _apply_engram_model_routing(
        self,
        request_model: str | None,
        engine_input: EngineInput,
        sampling_params: SamplingParams | BeamSearchParams,
    ) -> None:
        """W8-8: mark Engram-L1-Graft-V3 served-alias requests as opt-in
        graft targets AND isolate their prefix cache.

        Active when EITHER `VLLM_MISTRAL5_ENGRAM_MODEL_NAMES` lists aliases
        OR the `VLLM_MISTRAL5_ENGRAM_GRAFT` master switch is on; when BOTH
        are empty/off this is a 100% default-OFF no-op. Engram-alias
        requests set `extra_args["engram_alpha"]` (an explicit caller
        override in `vllm_xargs` wins) and append the `__engram_l1_v3__`
        salt to `engine_input["cache_salt"]`: Layer-1 injection mutates the
        residual stream feeding ALL downstream layers (L1..L39), so sharing
        prefix KV blocks with lossless aliases would silently corrupt them.

        Track-4 split-salt: with `engram_suffix_only` active (per-request
        `extra_args` or `VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY`) and a prompt
        longer than one split-salt block, the salt stays OUT of the base
        `cache_salt` and moves to `engine_input["suffix_cache_salt"] =
        (P, tag)` while `extra_args["engram_suffix_start_pos"] = P` arms
        the worker-side suffix-only prefill window. Prompts within one
        block fall back to the legacy full-salt path below. The base
        partition tag (`__fw_base__`) is never seeded HERE (P0-1):
        `_apply_freeweights_model_routing` always runs first at every
        entrypoint, so `cache_salt` is already on the right prefix
        partition.

        The salt is also added when a caller explicitly passes
        `engram_alpha > 0` on a NON-engram alias via `vllm_xargs` (even
        with `VLLM_MISTRAL5_ENGRAM_MODEL_NAMES=""`, as long as the graft
        flag is on), and is NOT added when the caller explicitly opts out
        with `engram_alpha == 0.0`. Alphas other than 1.0 change the
        injection magnitude, so they get their own isolated
        `__engram_l1_v3__|a=<alpha>` salt suffix. Invalid values (bool /
        non-finite) raise `ValueError` (P1-3). A valid
        `engram_suffix_start_pos > 0` (suffix-only groundwork) additionally
        isolates under a `|s=<pos>` salt suffix (P1-1): suffix-only prefill
        KV keeps every row before `<pos>` bit-exact lossless, so those
        blocks must NEVER be shared with full-graft KV.
        """
        engram_aliases = {
            name.strip()
            for name in os.getenv("VLLM_MISTRAL5_ENGRAM_MODEL_NAMES", "").split(",")
            if name.strip()
        }
        graft_flag = (
            os.getenv("VLLM_MISTRAL5_ENGRAM_GRAFT", "0").strip().lower()
            in _ENGRAM_GRAFT_FLAGS
        )
        if not engram_aliases and not graft_flag:
            # 100% default-OFF no-op: touch nothing at all.
            return
        if not isinstance(sampling_params, SamplingParams):
            return
        extra = dict(sampling_params.extra_args) if sampling_params.extra_args else {}
        raw = extra.get("engram_alpha")
        explicit = raw is not None
        if explicit:
            # Caller-provided value: bool / non-finite are rejected loudly.
            alpha = _parse_valid_alpha(raw)
        else:
            try:
                alpha = _parse_valid_alpha(
                    os.getenv("VLLM_MISTRAL5_ENGRAM_ALPHA", "1.0")
                )
            except ValueError:
                alpha = 0.0
        is_alias = request_model in engram_aliases
        if not (alpha > 0.0 and (is_alias or explicit)):
            # Explicit opt-out (alpha == 0) or plain non-engram alias:
            # leave SamplingParams and the cache salt untouched.
            return
        if is_alias and not explicit:
            extra.setdefault("engram_alpha", alpha)
            sampling_params.extra_args = extra
        # Track-4 split-salt suffix-only: keep the Engram tag OUT of the
        # base `cache_salt` entirely and move it into `suffix_cache_salt`,
        # isolating only the mutated suffix blocks via the block-hash chain.
        # The base partition tag is NOT seeded here (P0-1):
        # `_apply_freeweights_model_routing` always runs BEFORE this hook at
        # every entrypoint, so `cache_salt` already sits on the exact right
        # prefix partition - `__fw_base__` when base aliases are configured
        # (Stock + suffix-only uncensored), `None` otherwise (freeweights
        # fully off: Stock and suffix-Engram share the un-salted pool).
        # `engram_suffix_start_pos` doubles as the worker-side prefill
        # store-suppression window (engram_graft suffix-only mode).
        suffix_only = _parse_suffix_only_opt(extra.get("engram_suffix_only"))
        if suffix_only is None:
            suffix_only = _env_flag_on("VLLM_MISTRAL5_ENGRAM_SUFFIX_ONLY")
        split_pos = _suffix_only_prefix_pos(engine_input) if suffix_only else 0
        if split_pos > 0:
            extra["engram_suffix_start_pos"] = split_pos
            sampling_params.extra_args = extra
            if abs(alpha - 1.0) < 1e-6:
                tag = ENGRAM_SALT
            else:
                tag = f"{ENGRAM_SALT}|a={alpha:.4g}"
            _append_split_salt_suffix(engine_input, split_pos, tag)
            return
        if isinstance(engine_input, dict):
            if abs(alpha - 1.0) < 1e-6:
                tag = ENGRAM_SALT
            else:
                tag = f"{ENGRAM_SALT}|a={alpha:.4g}"
            suffix_start = _parse_suffix_start(extra.get("engram_suffix_start_pos"))
            if suffix_start > 0:
                # P1-1: suffix-only prefill KV (rows before `<pos>` stay
                # lossless) differs from full-graft prefill KV - isolate
                # it under its own `|s=<pos>` salt suffix (mirroring
                # `|a=<alpha>`) so suffix-only and full-graft requests
                # can NEVER cross-contaminate prefix KV blocks.
                tag = f"{tag}|s={suffix_start}"
            salt = engine_input.get("cache_salt")
            engine_input["cache_salt"] = f"{salt}|{tag}" if salt else tag

    def _response_model_name(
        self, request_model: str | None, lora_request: LoRARequest | None
    ) -> str:
        """Report the requested alias for base-model requests."""
        if (
            lora_request is None
            and request_model
            and self.models.is_base_model(request_model)
        ):
            return request_model
        return self.models.model_name(lora_request)
