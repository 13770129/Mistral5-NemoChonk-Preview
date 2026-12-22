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
from typing import Any, Optional

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridModelState)

logger = init_logger(__name__)

_LOADED_CACHE: dict[str, dict[int, torch.Tensor]] = {}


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


def load_freeweights_layer_basis(
    layer_idx: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Optional[torch.Tensor]:
    """Return orthonormal basis [hidden_size, rank] for fused block , or None."""
    path, strength, _ = get_freeweights_config()
    if not path or (strength == 0.0 and not get_freeweights_base_model_name()):
        return None
    if path not in _LOADED_CACHE:
        from safetensors.torch import load_file

        raw = load_file(path, device="cpu")
        parsed: dict[int, torch.Tensor] = {}
        for k, v in raw.items():
            if k.startswith("block."):
                idx = int(k.split(".", 1)[1])
                q, _ = torch.linalg.qr(v.double(), mode="reduced")
                parsed[idx] = q.float().contiguous()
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
        return basis.to(device=device, dtype=dtype).contiguous()
    return basis.to(dtype=dtype).contiguous()


@triton.jit
def _freeweights_proj_kernel(x_ptr, basis_ptr, out_ptr, strength_ptr,
                             stride_xm, stride_bh, strength,
                             H: tl.constexpr, R: tl.constexpr,
                             BLOCK_H: tl.constexpr, POS_ONLY: tl.constexpr,
                             HAS_STRENGTH_BUF: tl.constexpr):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(x_ptr + m * stride_xm + offs, mask=mask, other=0.0).to(
        tl.float32)
    s = tl.load(strength_ptr + m).to(tl.float32) if HAS_STRENGTH_BUF else strength
    y = x
    if s != 0.0:
        for r in tl.static_range(R):
            d = tl.load(basis_ptr + offs * stride_bh + r, mask=mask,
                        other=0.0).to(tl.float32)
            p = tl.sum(x * d, axis=0)
            if POS_ONLY:
                p = tl.maximum(p, 0.0)
            y = y - (p * s) * d
    tl.store(out_ptr + m * stride_xm + offs, y.to(out_ptr.dtype.element_ty),
             mask=mask)


def apply_freeweights(
    x: torch.Tensor,
    basis: Optional[torch.Tensor],
    strength: float,
    mode: str = "project",
    strength_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply CUDA-graph-safe orthogonal projection along  [H, R]."""
    if basis is None or (strength_buf is None and strength == 0.0):
        return x
    if basis.device != x.device or basis.dtype != x.dtype:
        basis = basis.to(device=x.device, dtype=x.dtype)
    if (x.is_cuda and x.dim() == 2 and x.stride(-1) == 1
            and basis.shape[1] <= 8 and basis.shape[0] <= 8192):
        use_buf = strength_buf is not None and strength_buf.numel() >= x.shape[0]
        out = torch.empty_like(x)
        _freeweights_proj_kernel[(x.shape[0],)](
            x, basis, out, strength_buf if use_buf else x, x.stride(0),
            basis.stride(0), float(strength), H=x.shape[1], R=basis.shape[1],
            BLOCK_H=triton.next_power_of_2(x.shape[1]),
            POS_ONLY=(mode == "project-pos"), HAS_STRENGTH_BUF=use_buf,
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


class MistralLarge5FreeweightsModelState(MambaHybridModelState):

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        _, self._fw_default_strength, _ = get_freeweights_config()
        self._req_fw_strength = np.full(self.max_num_reqs,
                                        self._fw_default_strength,
                                        dtype=np.float32)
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
        for m in model.modules():
            if getattr(m, "_fw_basis", None) is not None:
                m._fw_strength_buf = self._fw_strength_buf

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        s = self._fw_default_strength
        sp = getattr(new_req_data, "sampling_params", None)
        extra = getattr(sp, "extra_args", None)
        if extra and extra.get("freeweights_strength") is not None:
            s = float(extra["freeweights_strength"])
        self._req_fw_strength[req_index] = s

    def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
        res = super().prepare_inputs(input_batch, req_states)
        buf_size = self._fw_strength_buf.shape[0]
        n_pad = min(int(input_batch.num_tokens_after_padding), buf_size)
        n_tok = min(int(input_batch.num_tokens), n_pad)
        qsl = input_batch.query_start_loc_np
        idx_map = input_batch.idx_mapping_np
        for i in range(int(input_batch.num_reqs)):
            q0 = min(int(qsl[i]), n_tok)
            q1 = min(int(qsl[i + 1]), n_tok)
            if q1 > q0:
                ridx = int(idx_map[i])
                s = (
                    self._req_fw_strength[ridx]
                    if 0 <= ridx < self.max_num_reqs
                    else self._fw_default_strength
                )
                self._fw_strength_cpu_np[q0:q1] = s
        if n_pad > n_tok:
            self._fw_strength_cpu_np[n_tok:n_pad] = 0.0
        if n_pad > 0:
            self._fw_strength_buf[:n_pad].copy_(
                self._fw_strength_cpu[:n_pad], non_blocking=True)
        return res
