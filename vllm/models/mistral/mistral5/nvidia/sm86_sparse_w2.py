"""Exact SM86 MXFP4 W4A16 W_down GEMM with clamped-ReLU2 zero-block skipping.

Compiles and caches sm86_sparse_w2_kernels.cu into ~/.cache/vllm/sm86_sparse_w2/
and exposes a CUDA-graph-safe launcher for the Humming repacked K=4096,N=768 layout.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import site
import subprocess
import sysconfig
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_LIB: ctypes.CDLL | None = None


def _find_nvcc() -> str | None:
    cuda_home = os.getenv("CUDA_HOME", "/usr/local/cuda")
    nvcc = os.path.join(cuda_home, "bin", "nvcc")
    if os.path.exists(nvcc):
        return nvcc
    bases: list[str] = []
    for key in ("purelib", "platlib"):
        base = sysconfig.get_paths().get(key)
        if base:
            bases.append(base)
    try:
        bases.extend(site.getsitepackages())
    except Exception:
        pass
    for base in dict.fromkeys(bases):
        nvidia_root = os.path.join(base, "nvidia")
        if not os.path.isdir(nvidia_root):
            continue
        try:
            entries = os.listdir(nvidia_root)
        except OSError:
            continue
        for entry in sorted(entries):
            if entry.startswith("cu"):
                cand = os.path.join(nvidia_root, entry, "bin", "nvcc")
                if os.path.exists(cand):
                    return cand
    return shutil.which("nvcc")


def _load_or_build_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    src_dir = Path(__file__).resolve().parent
    cu_src = src_dir / "sm86_sparse_w2_kernels.cu"
    digest = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
    cache_dir = (
        Path(os.getenv("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm")))
        / "sm86_sparse_w2"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libsm86_sparse_w2_{digest}.so"
    if not so_path.exists():
        nvcc = _find_nvcc()
        if nvcc is None:
            raise RuntimeError("nvcc not found; cannot build sm86_sparse_w2")
        cc_major, cc_minor = torch.cuda.get_device_capability()
        arch = f"sm_{cc_major}{cc_minor}"
        tmp_so = cache_dir / f"libsm86_sparse_w2_{digest}_{os.getpid()}.so"
        logger.info("Compiling SM86 sparse W2 extension (%s) -> %s", arch, so_path)
        subprocess.run(
            [
                nvcc, "-O3", f"-arch={arch}", "-std=c++17",
                "--compiler-options", "-fPIC", "-shared", str(cu_src),
                "-o", str(tmp_so),
            ],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.sm86_sparse_w2_grouped_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.sm86_sparse_w2_grouped_launch.restype = None
    _LIB = lib
    return lib


def is_mxfp4_w2_config(
    config: object, quant_config: object | None = None
) -> bool:
    """True for an MXFP4 (E2M1 weight, E8M0 group-32 scale, BF16) W2 config."""
    if config is None:
        return False
    a_dtype = getattr(config, "a_dtype", None)
    c_dtype = getattr(config, "c_dtype", None)
    if (
        str(getattr(config, "b_dtype", "")) != "float4e2m1"
        or str(getattr(config, "bs_dtype", "")) != "float8e8m0"
        or getattr(a_dtype, "num_bits", 0) != 16
        or getattr(c_dtype, "num_bits", 0) != 16
        or getattr(config, "weight_scale_group_size", 0) != 32
        or getattr(config, "weight_scale_group_size_n", 0) not in (0, 1)
        or getattr(config, "has_zero_point", False)
        or getattr(config, "has_bias", False)
        or getattr(
            getattr(config, "input_quant_mode", None), "should_quantize", False
        )
    ):
        return False
    if quant_config is not None:
        if getattr(quant_config, "w2_hadamard_block_size", 1) > 1:
            return False
        if any(
            getattr(quant_config, name, None) is not None
            for name in ("w2_zp", "w2_bias", "w2_gscale")
        ):
            return False
    return True


def _sm86_capable(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (8, 6)
    )


def sparse_w2_forward(
    x: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_padded: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    out: torch.Tensor,
    num_routes: int,
    block_size: int,
) -> bool:
    """Launch exact sparse W_down; returns False when unsupported."""
    if os.getenv("VLLM_SM86_SPARSE_W2", "0").strip().lower() not in (
        "1", "true", "yes",
    ):
        return False
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return False
    if not _sm86_capable(x.device):
        return False
    if (
        x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.ndim != 2
        or x.shape[1] != 4096
        or x.shape[0] < num_routes
    ):
        return False
    if (
        not out.is_cuda
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.shape != (num_routes, 768)
    ):
        return False
    if (
        w2.dtype != torch.int32
        or not w2.is_contiguous()
        or w2.ndim != 3
        or tuple(w2.shape[1:]) != (256, 1536)
    ):
        return False
    if s2.dtype == torch.uint8:
        s2_u8 = s2
    elif hasattr(torch, "float8_e8m0fnu") and s2.dtype == torch.float8_e8m0fnu:
        s2_u8 = s2.view(torch.uint8)
    else:
        return False
    if not s2_u8.is_contiguous():
        return False
    n_slots = int(w2.shape[0])
    if n_slots <= 0 or s2_u8.numel() // n_slots != 98304:
        return False
    for t in (sorted_ids, expert_ids, num_tokens_padded, w2, s2_u8, out):
        if t.device != x.device:
            return False
    if (
        sorted_ids.dtype != torch.int32
        or not sorted_ids.is_contiguous()
        or sorted_ids.ndim != 1
        or expert_ids.dtype != torch.int32
        or not expert_ids.is_contiguous()
        or expert_ids.ndim != 1
        or num_tokens_padded.dtype != torch.int32
        or not num_tokens_padded.is_contiguous()
        or num_tokens_padded.numel() != 1
        or not num_tokens_padded.is_cuda
    ):
        return False
    if block_size not in (8, 16, 32, 64, 128):
        return False
    if (
        num_routes <= 0
        or num_routes > 512
        or sorted_ids.numel() <= 0
        or sorted_ids.numel() < num_routes
        or sorted_ids.numel() % block_size != 0
    ):
        return False
    max_blocks = min(num_routes, sorted_ids.numel() // block_size)
    if expert_ids.numel() < max_blocks:
        return False
    lib = _load_or_build_lib()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib.sm86_sparse_w2_grouped_launch(
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(sorted_ids.data_ptr()),
        ctypes.c_void_p(expert_ids.data_ptr()),
        ctypes.c_void_p(num_tokens_padded.data_ptr()),
        ctypes.c_void_p(w2.data_ptr()),
        ctypes.c_void_p(s2_u8.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(num_routes),
        ctypes.c_int(block_size),
        ctypes.c_int(max_blocks),
    )
    return True
