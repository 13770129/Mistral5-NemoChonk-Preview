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
from typing import Optional

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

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


def load_freeweights_layer_basis(
    layer_idx: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Optional[torch.Tensor]:
    """Return orthonormal basis [hidden_size, rank] for fused block , or None."""
    path, strength, _ = get_freeweights_config()
    if not path or strength == 0.0:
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
def _freeweights_proj_kernel(x_ptr, basis_ptr, out_ptr, stride_xm, stride_bh,
                             strength, H: tl.constexpr, R: tl.constexpr,
                             BLOCK_H: tl.constexpr, POS_ONLY: tl.constexpr):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(x_ptr + m * stride_xm + offs, mask=mask, other=0.0).to(
        tl.float32)
    y = x
    for r in tl.static_range(R):
        d = tl.load(basis_ptr + offs * stride_bh + r, mask=mask, other=0.0).to(
            tl.float32)
        p = tl.sum(x * d, axis=0)
        if POS_ONLY:
            p = tl.maximum(p, 0.0)
        y = y - (p * strength) * d
    tl.store(out_ptr + m * stride_xm + offs, y.to(out_ptr.dtype.element_ty),
             mask=mask)


def apply_freeweights(
    x: torch.Tensor,
    basis: Optional[torch.Tensor],
    strength: float,
    mode: str = "project",
) -> torch.Tensor:
    """Apply CUDA-graph-safe orthogonal projection along  [H, R]."""
    if basis is None or strength == 0.0:
        return x
    if basis.device != x.device or basis.dtype != x.dtype:
        basis = basis.to(device=x.device, dtype=x.dtype)
    if (x.is_cuda and x.dim() == 2 and x.stride(-1) == 1
            and basis.shape[1] <= 8 and basis.shape[0] <= 8192):
        out = torch.empty_like(x)
        _freeweights_proj_kernel[(x.shape[0],)](x, basis, out, x.stride(0),
                                                basis.stride(0),
                                                float(strength), H=x.shape[1],
                                                R=basis.shape[1],
                                                BLOCK_H=triton.next_power_of_2(
                                                    x.shape[1]),
                                                POS_ONLY=(mode == "project-pos"),
                                                num_warps=4)
        return out
    proj = x @ basis
    if mode == "project-pos":
        proj = torch.relu(proj)
    return x - (proj * strength) @ basis.t()
