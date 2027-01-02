"""Runtime orthogonal subspace projection (freeweights-style) for Mistral Large 5.

Applies a compact (~1 MiB) per-layer orthonormal basis D_l [hidden_size, rank]
directly to residual-writing sublayer outputs at runtime without editing weights:
  - mode='project':     x <- x - s * ((x @ D_l) @ D_l^T)
  - mode='project-pos': x <- x - s * (relu(x @ D_l) @ D_l^T)

Configured via environment variables:
  - VLLM_FREEWEIGHTS_PATH:     path to .safetensors containing 'block.<idx>' tensors
  - VLLM_FREEWEIGHTS_STRENGTH: float scale (default 1.0; 0.0 disables)
  - VLLM_FREEWEIGHTS_MODE:     'project' (default) or 'project-pos'
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

logger = init_logger(__name__)

_LOADED_CACHE: dict[str, dict[int, torch.Tensor]] = {}


def _freeweights_fast_enabled() -> bool:
    return os.getenv("VLLM_FREEWEIGHTS_FAST", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _parse_fw_suffix_start(raw: Any) -> int:
    """Parse the optional per-request `freeweights_suffix_start_pos` value
    (split-salt suffix-only mode): clamped to a non-negative int; invalid
    values fall back to `0` (strength applied to every position - 100%
    identical to today).

    `True` / `False` are rejected BEFORE `int()` (a bool is not a position,
    and `int(True) == 1` would otherwise silently arm a bogus 1-token
    active window); non-finite floats raise inside `int()`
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


def get_freeweights_config() -> tuple[str, float, str]:
    path = os.getenv("VLLM_FREEWEIGHTS_PATH", "").strip()
    strength = float(os.getenv("VLLM_FREEWEIGHTS_STRENGTH", "1.0"))
    mode = os.getenv("VLLM_FREEWEIGHTS_MODE", "project").strip().lower()
    if mode not in ("project", "project-pos"):
        raise ValueError(
            f"Invalid VLLM_FREEWEIGHTS_MODE={mode!r}; "
            "expected 'project' or 'project-pos'"
        )
    return path, strength, mode


def get_freeweights_base_model_name() -> str:
    return os.getenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "").strip()


def get_freeweights_base_model_names() -> tuple[str, ...]:
    """Comma-separated base-alias list routed to strength-0.0 freeweights.

    e.g. `VLLM_FREEWEIGHTS_BASE_MODEL_NAME=mistral-5-nano,mistral-5-nano-loop`
    routes BOTH base aliases to `freeweights_strength=0.0` while other served
    aliases (e.g. `mistral-5-nano-uncensored`) keep their own freeweights.
    """
    raw = os.getenv("VLLM_FREEWEIGHTS_BASE_MODEL_NAME", "")
    return tuple(name.strip() for name in raw.split(",") if name.strip())


def load_freeweights_layer_basis(
    layer_idx: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor | None:
    """Return orthonormal basis [hidden_size, rank] for fused block , or None.

    Stored in column-major layout (contiguous [rank, hidden_size] transposed)
    with zero extra memory so Triton loads along hidden_size are stride-1
    coalesced while preserving logical shape [hidden_size, rank].
    """
    path, strength, _ = get_freeweights_config()
    if not path or (strength == 0.0 and not get_freeweights_base_model_names()):
        return None
    if path not in _LOADED_CACHE:
        from safetensors.torch import load_file

        raw = load_file(path, device="cpu")
        parsed: dict[int, torch.Tensor] = {}
        for k, v in raw.items():
            if k.startswith("block."):
                idx = int(k.split(".", 1)[1])
                q, _ = torch.linalg.qr(v.double(), mode="reduced")
                parsed[idx] = q.float().t().contiguous().t()
        _LOADED_CACHE[path] = parsed
        logger.info(
            "freeweights loaded %d layer bases from %s (strength=%.3f, mode=%s)",
            len(parsed),
            path,
            strength,
            get_freeweights_config()[2],
        )
    basis = _LOADED_CACHE[path].get(layer_idx)
    if basis is None:
        return None
    if device is not None:
        return basis.t().to(device=device, dtype=dtype).contiguous().t()
    return basis.t().to(dtype=dtype).contiguous().t()


@triton.jit
def _freeweights_proj_kernel(x_ptr, basis_ptr, out_ptr, strength_ptr,
                             stride_xm, stride_om, stride_bh, stride_br,
                             strength, H: tl.constexpr, R: tl.constexpr,
                             BLOCK_H: tl.constexpr, POS_ONLY: tl.constexpr,
                             HAS_STRENGTH_BUF: tl.constexpr,
                             INPLACE: tl.constexpr,
                             BASIS_COL_MAJOR: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    s = tl.load(strength_ptr + m).to(tl.float32) if HAS_STRENGTH_BUF else strength
    if INPLACE and s == 0.0:
        return
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(x_ptr + m * stride_xm + offs, mask=mask, other=0.0).to(
        tl.float32)
    y = x
    if s != 0.0:
        for r in tl.static_range(R):
            if BASIS_COL_MAJOR:
                d = tl.load(basis_ptr + r * stride_br + offs, mask=mask,
                            other=0.0).to(tl.float32)
            else:
                d = tl.load(basis_ptr + offs * stride_bh + r * stride_br,
                            mask=mask, other=0.0).to(tl.float32)
            p = tl.sum(x * d, axis=0)
            if POS_ONLY:
                p = tl.maximum(p, 0.0)
            y = y - (p * s) * d
    tl.store(out_ptr + m * stride_om + offs, y.to(out_ptr.dtype.element_ty),
             mask=mask)


@triton.jit
def _freeweights_proj_pair_kernel(x1_ptr, x2_ptr, basis_ptr, out1_ptr, out2_ptr,
                                  strength_ptr, stride_x1m, stride_x2m,
                                  stride_o1m, stride_o2m,
                                  stride_bh, stride_br, strength,
                                  H: tl.constexpr, R: tl.constexpr,
                                  BLOCK_H: tl.constexpr, POS_ONLY: tl.constexpr,
                                  HAS_STRENGTH_BUF: tl.constexpr,
                                  INPLACE: tl.constexpr,
                                  BASIS_COL_MAJOR: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    s = tl.load(strength_ptr + m).to(tl.float32) if HAS_STRENGTH_BUF else strength
    if INPLACE and s == 0.0:
        return
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x1 = tl.load(x1_ptr + m * stride_x1m + offs, mask=mask, other=0.0).to(
        tl.float32)
    x2 = tl.load(x2_ptr + m * stride_x2m + offs, mask=mask, other=0.0).to(
        tl.float32)
    y1 = x1
    y2 = x2
    if s != 0.0:
        for r in tl.static_range(R):
            if BASIS_COL_MAJOR:
                d = tl.load(basis_ptr + r * stride_br + offs, mask=mask,
                            other=0.0).to(tl.float32)
            else:
                d = tl.load(basis_ptr + offs * stride_bh + r * stride_br,
                            mask=mask, other=0.0).to(tl.float32)
            p1 = tl.sum(x1 * d, axis=0)
            p2 = tl.sum(x2 * d, axis=0)
            if POS_ONLY:
                p1 = tl.maximum(p1, 0.0)
                p2 = tl.maximum(p2, 0.0)
            y1 = y1 - (p1 * s) * d
            y2 = y2 - (p2 * s) * d
    tl.store(out1_ptr + m * stride_o1m + offs, y1.to(out1_ptr.dtype.element_ty),
             mask=mask)
    tl.store(out2_ptr + m * stride_o2m + offs, y2.to(out2_ptr.dtype.element_ty),
             mask=mask)


def apply_freeweights(
    x: torch.Tensor,
    basis: torch.Tensor | None,
    strength: float,
    mode: str = "project",
    strength_buf: torch.Tensor | None = None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply CUDA-graph-safe orthogonal projection along [H, R]."""
    if basis is None or x.shape[0] == 0 or (
        strength_buf is None and strength == 0.0
    ):
        return x
    if basis.device != x.device or basis.dtype != x.dtype:
        basis = basis.t().to(device=x.device, dtype=x.dtype).contiguous().t()
    if (x.is_cuda and x.dim() == 2 and x.stride(-1) == 1
            and basis.shape[1] <= 8 and basis.shape[0] <= 8192):
        use_buf = strength_buf is not None and strength_buf.numel() >= x.shape[0]
        use_inplace = (
            inplace
            and _freeweights_fast_enabled()
            and not torch.compiler.is_compiling()
        )
        out = x if use_inplace else torch.empty_like(x)
        basis_col_major = basis.stride(0) == 1
        _freeweights_proj_kernel[(x.shape[0],)](
            x, basis, out, strength_buf if use_buf else x, x.stride(0),
            out.stride(0), basis.stride(0), basis.stride(1), float(strength),
            H=x.shape[1], R=basis.shape[1],
            BLOCK_H=triton.next_power_of_2(x.shape[1]),
            POS_ONLY=(mode == "project-pos"), HAS_STRENGTH_BUF=use_buf,
            INPLACE=use_inplace, BASIS_COL_MAJOR=basis_col_major,
            num_warps=4)
        return out
    proj = x @ basis
    if mode == "project-pos":
        proj = torch.relu(proj)
    s = (
        strength_buf[:x.shape[0]].to(proj.dtype).unsqueeze(-1)
        if strength_buf is not None
        else strength
    )
    return x - (proj * s) @ basis.t()


def apply_freeweights_pair(
    x1: torch.Tensor,
    x2: torch.Tensor,
    basis: torch.Tensor | None,
    strength: float,
    mode: str = "project",
    strength_buf: torch.Tensor | None = None,
    *,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused bit-exact projection of two equal-shape [M, H] tensors in one launch."""
    if basis is None or (strength_buf is None and strength == 0.0):
        return x1, x2
    if x1.shape[0] == 0 and x2.shape[0] == 0:
        return x1, x2
    shared_storage = (
        x1.untyped_storage().data_ptr() == x2.untyped_storage().data_ptr()
    )
    if (
        not _freeweights_fast_enabled()
        or x1.shape != x2.shape
        or x1.dtype != x2.dtype
        or x1.device != x2.device
        or shared_storage
    ):
        fb_inplace = inplace and not shared_storage
        return (
            apply_freeweights(
                x1, basis, strength, mode, strength_buf=strength_buf,
                inplace=fb_inplace,
            ),
            apply_freeweights(
                x2, basis, strength, mode, strength_buf=strength_buf,
                inplace=fb_inplace,
            ),
        )
    if basis.device != x1.device or basis.dtype != x1.dtype:
        basis = basis.t().to(device=x1.device, dtype=x1.dtype).contiguous().t()
    if (x1.is_cuda and x1.dim() == 2 and x1.stride(-1) == 1
            and x2.stride(-1) == 1
            and basis.shape[1] <= 8 and basis.shape[0] <= 8192):
        use_buf = strength_buf is not None and strength_buf.numel() >= x1.shape[0]
        use_inplace = inplace and not torch.compiler.is_compiling()
        out1 = x1 if use_inplace else torch.empty_like(x1)
        out2 = x2 if use_inplace else torch.empty_like(x2)
        basis_col_major = basis.stride(0) == 1
        _freeweights_proj_pair_kernel[(x1.shape[0],)](
            x1, x2, basis, out1, out2, strength_buf if use_buf else x1,
            x1.stride(0), x2.stride(0), out1.stride(0), out2.stride(0),
            basis.stride(0), basis.stride(1),
            float(strength), H=x1.shape[1], R=basis.shape[1],
            BLOCK_H=triton.next_power_of_2(x1.shape[1]),
            POS_ONLY=(mode == "project-pos"), HAS_STRENGTH_BUF=use_buf,
            INPLACE=use_inplace, BASIS_COL_MAJOR=basis_col_major,
            num_warps=4)
        return out1, out2
    return (
        apply_freeweights(
            x1, basis, strength, mode, strength_buf=strength_buf,
            inplace=inplace,
        ),
        apply_freeweights(
            x2, basis, strength, mode, strength_buf=strength_buf,
            inplace=inplace,
        ),
    )


class MistralLarge5FreeweightsModelState(MambaHybridModelState):

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        _, self._fw_default_strength, _ = get_freeweights_config()
        self._req_fw_strength = np.full(self.max_num_reqs,
                                        self._fw_default_strength,
                                        dtype=np.float32)
        # Split-salt suffix-only mode: absolute prompt position where the
        # request's freeweights ACTIVATE (0 = unmasked / active everywhere
        # = today).
        self._req_fw_suffix_start = np.zeros(self.max_num_reqs, dtype=np.int64)
        buf_size = max(self.max_num_tokens, 64)
        self._fw_strength_buf = torch.full((buf_size,),
                                           self._fw_default_strength,
                                           dtype=torch.float32,
                                           device=device)
        self._fw_strength_cpu = torch.full((buf_size,),
                                           self._fw_default_strength,
                                           dtype=torch.float32,
                                           pin_memory=True)
        self._fw_strength_cpu_np = self._fw_strength_cpu.numpy()
        # Shared mutable 1-element flag read by eager (non-graphed) layers to
        # skip all-zero-strength freeweights kernel launches on prefill.
        self._fw_all_zero: list[bool] = [False]
        self._fw_last_state: tuple[Any, ...] | None = None
        for m in model.modules():
            if getattr(m, "_fw_basis", None) is not None:
                m._fw_strength_buf = self._fw_strength_buf
                m._fw_all_zero_ref = self._fw_all_zero

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        s = self._fw_default_strength
        sp = getattr(new_req_data, "sampling_params", None)
        extra = getattr(sp, "extra_args", None)
        if extra and extra.get("freeweights_strength") is not None:
            s = float(extra["freeweights_strength"])
        self._req_fw_strength[req_index] = s
        self._req_fw_suffix_start[req_index] = _parse_fw_suffix_start(
            extra.get("freeweights_suffix_start_pos") if extra else None
        )

    def prepare_dummy_inputs(self, *args: Any, **kwargs: Any) -> Any:
        # Ensure eager warmup runs prior to graph capture never skip kernels
        # due to a stale all-zero flag from a prior batch.
        self._fw_all_zero[0] = False
        return super().prepare_dummy_inputs(*args, **kwargs)

    @staticmethod
    def _fw_num_computed(
        input_batch: Any, req_states: Any, batch_idx: int, req_idx: int
    ) -> int:
        """Absolute number of tokens already computed for the request at
        `batch_idx` (so the first token of its local span sits at that
        prompt position). CPU sources only; `0` when unavailable."""
        arr = getattr(input_batch, "num_computed_tokens_np", None)
        if arr is not None and batch_idx < arr.shape[0]:
            return int(arr[batch_idx])
        for name in ("num_computed_tokens_cpu", "num_computed_tokens_np"):
            cand = getattr(req_states, name, None)
            if cand is not None and req_idx < cand.shape[0]:
                return int(cand[req_idx])
        return 0

    @staticmethod
    def _clamp_fw_suffix_start(
        req_states: Any, req_idx: int, suffix_start: int
    ) -> int:
        """Clamp `freeweights_suffix_start_pos` to the request's
        `prompt_len` (mirrors `engram_graft._clamp_suffix_start`).

        `suffix_start` is an absolute PROMPT position. On preemption-resume
        `prefill_len = prompt_len + generated`, so an unclamped
        `suffix_start > prompt_len` would also silence already-generated
        OUTPUT tokens replayed inside the resume prefill. Only vLLM's
        ground-truth `req_states.prompt_len.np` is consulted; when it is
        unavailable the value is returned unchanged (100% identical to
        today).
        """
        if suffix_start <= 0:
            return suffix_start
        pl = getattr(req_states, "prompt_len", None)
        np_view = getattr(pl, "np", None) if pl is not None else None
        if np_view is not None and req_idx < np_view.shape[0]:
            prompt_len = int(np_view[req_idx])
            if prompt_len > 0 and suffix_start > prompt_len:
                return prompt_len
        return suffix_start

    def _fw_suffix_spans(
        self,
        input_batch: Any,
        req_states: Any,
        batch_idx: int,
        req_idx: int,
        q0: int,
        q1: int,
        s: float,
    ) -> tuple[tuple[int, int, float], ...]:
        """Per-token strength spans for one scheduled local span `[q0, q1)`.

        Split-salt suffix-only mode: freeweights stay DORMANT (`0.0`) on
        tokens strictly below the request's `freeweights_suffix_start_pos`
        (the stock-shared prefix; its KV must stay bit-exact with the base
        alias) and stay ACTIVE (`s`) from that position onward (query
        suffix + all decode tokens). Existing kernels skip dormant rows via
        the per-row `s == 0.0` early-return, and a fully-dormant span keeps
        the eager `_fw_all_zero` skip. Requests without a suffix position
        return the exact single active span of today.
        """
        suffix = (
            int(self._req_fw_suffix_start[req_idx])
            if 0 <= req_idx < self.max_num_reqs
            else 0
        )
        if suffix <= 0:
            return ((q0, q1, s),)
        suffix = self._clamp_fw_suffix_start(req_states, req_idx, suffix)
        num_computed = self._fw_num_computed(
            input_batch, req_states, batch_idx, req_idx
        )
        split = q0 + (suffix - num_computed)
        if split <= q0:
            # Span starts at/after the activation position (suffix chunk
            # or decode): identical to the unsplitted active span.
            return ((q0, q1, s),)
        if split >= q1:
            # Whole span inside the shared stock prefix: fully dormant.
            return ((q0, q1, 0.0),)
        return ((q0, split, 0.0), (split, q1, s))

    def _fw_prepare_inputs_masked(
        self,
        res: dict[str, Any],
        input_batch: Any,
        req_states: Any,
        raw_n_pad: int,
        n_tok: int,
        n_pad: int,
        clamped: bool,
        masked_rows: list[tuple[int, int, int, int, float]],
        plain_spans: list[tuple[int, int, float]],
    ) -> dict[str, Any]:
        """Strength upload for batches containing at least one suffix-armed
        request (`masked_rows`), alongside the plain spans of the remaining
        requests (`plain_spans`). Mirrors the unmasked fast path's
        `_fw_last_state` caching; the state captures the exact masked layout
        (order-independent: spans are disjoint), so a cache hit implies
        identical buffer contents and identical CUDA-graph replay.
        """
        spans: list[tuple[int, int, float]] = []
        all_zero = not clamped
        for q0, q1, s in plain_spans:
            spans.append((q0, q1, s))
            if s != 0.0:
                all_zero = False
        for batch_idx, req_idx, q0, q1, s in masked_rows:
            for a, b, v in self._fw_suffix_spans(
                input_batch, req_states, batch_idx, req_idx, q0, q1, s
            ):
                spans.append((a, b, v))
                if v != 0.0:
                    all_zero = False
        state = (raw_n_pad, n_tok, frozenset(spans))
        self._fw_all_zero[0] = all_zero
        if state == self._fw_last_state:
            return res
        if n_pad > 0:
            self._fw_strength_cpu_np[:n_pad] = 0.0
            for a, b, v in spans:
                self._fw_strength_cpu_np[a:b] = v
            self._fw_strength_buf[:n_pad].copy_(
                self._fw_strength_cpu[:n_pad], non_blocking=True)
        self._fw_last_state = state
        return res

    def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
        res = super().prepare_inputs(input_batch, req_states)
        buf_size = self._fw_strength_buf.shape[0]
        raw_n_pad = int(input_batch.num_tokens_after_padding)
        n_pad = min(raw_n_pad, buf_size)
        n_tok = min(int(input_batch.num_tokens), n_pad)
        qsl = input_batch.query_start_loc_np
        idx_map = input_batch.idx_mapping_np
        num_reqs = int(input_batch.num_reqs)
        fast = _freeweights_fast_enabled()
        clamped = raw_n_pad > buf_size

        if fast:
            if num_reqs == 1:
                q0 = min(int(qsl[0]), n_tok)
                q1 = min(int(qsl[1]), n_tok)
                if q1 > q0:
                    ridx = int(idx_map[0])
                    s = (
                        float(self._req_fw_strength[ridx])
                        if 0 <= ridx < self.max_num_reqs
                        else self._fw_default_strength
                    )
                    suffix = (
                        int(self._req_fw_suffix_start[ridx])
                        if 0 <= ridx < self.max_num_reqs
                        else 0
                    )
                    if suffix > 0:
                        # Split-salt suffix-only: per-token masking.
                        return self._fw_prepare_inputs_masked(
                            res, input_batch, req_states, raw_n_pad, n_tok,
                            n_pad, clamped, [(0, ridx, q0, q1, s)], [])
                    all_zero = (not clamped) and (s == 0.0)
                    state: tuple[Any, ...] = (raw_n_pad, n_tok, q0, q1, s)
                else:
                    s = 0.0
                    all_zero = not clamped
                    state = (raw_n_pad, n_tok, 0, 0, 0.0)
                self._fw_all_zero[0] = all_zero
                if state == self._fw_last_state:
                    return res
                if n_pad > 0:
                    self._fw_strength_cpu_np[:n_pad] = 0.0
                    if q1 > q0:
                        self._fw_strength_cpu_np[q0:q1] = s
                    self._fw_strength_buf[:n_pad].copy_(
                        self._fw_strength_cpu[:n_pad], non_blocking=True)
                self._fw_last_state = state
                return res

            spans: list[tuple[int, int, float]] = []
            masked_rows: list[tuple[int, int, int, int, float]] = []
            all_zero = not clamped
            for i in range(num_reqs):
                q0 = min(int(qsl[i]), n_tok)
                q1 = min(int(qsl[i + 1]), n_tok)
                if q1 > q0:
                    ridx = int(idx_map[i])
                    s = (
                        float(self._req_fw_strength[ridx])
                        if 0 <= ridx < self.max_num_reqs
                        else self._fw_default_strength
                    )
                    suffix = (
                        int(self._req_fw_suffix_start[ridx])
                        if 0 <= ridx < self.max_num_reqs
                        else 0
                    )
                    if suffix > 0:
                        masked_rows.append((i, ridx, q0, q1, s))
                    else:
                        spans.append((q0, q1, s))
                        if s != 0.0:
                            all_zero = False
            if masked_rows:
                # Split-salt suffix-only: per-token masking (mixed batch).
                return self._fw_prepare_inputs_masked(
                    res, input_batch, req_states, raw_n_pad, n_tok,
                    n_pad, clamped, masked_rows, spans)
            state = (raw_n_pad, n_tok, tuple(spans))
            self._fw_all_zero[0] = all_zero
            if state == self._fw_last_state:
                return res
            if n_pad > 0:
                self._fw_strength_cpu_np[:n_pad] = 0.0
                for q0, q1, s in spans:
                    self._fw_strength_cpu_np[q0:q1] = s
                self._fw_strength_buf[:n_pad].copy_(
                    self._fw_strength_cpu[:n_pad], non_blocking=True)
            self._fw_last_state = state
            return res

        self._fw_all_zero[0] = False
        self._fw_last_state = None
        if n_pad > 0:
            self._fw_strength_cpu_np[:n_pad] = 0.0
        for i in range(num_reqs):
            q0 = min(int(qsl[i]), n_tok)
            q1 = min(int(qsl[i + 1]), n_tok)
            if q1 > q0:
                ridx = int(idx_map[i])
                s = (
                    self._req_fw_strength[ridx]
                    if 0 <= ridx < self.max_num_reqs
                    else self._fw_default_strength
                )
                for a, b, v in self._fw_suffix_spans(
                    input_batch, req_states, i, ridx, q0, q1, float(s)
                ):
                    self._fw_strength_cpu_np[a:b] = v
        if n_pad > 0:
            self._fw_strength_buf[:n_pad].copy_(
                self._fw_strength_cpu[:n_pad], non_blocking=True)
        return res
