"""Fused SM80/SM86/SM89 routed-prologue and RMSNorm+up-proj kernels.

Compiles and caches sm86_gemv_kernels.cu into ~/.cache/vllm/sm86_gemv/
and exposes thin PyTorch wrappers for the fused ops.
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
    """Locate nvcc under CUDA_HOME, nvidia site-packages, or PATH."""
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
    cu_src = src_dir / "sm86_gemv_kernels.cu"

    h = hashlib.sha256()
    h.update(cu_src.read_bytes())
    digest = h.hexdigest()[:12]

    cache_dir = (
        Path(os.getenv("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm")))
        / "sm86_gemv"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libsm86_gemv_{digest}.so"

    if not so_path.exists():
        nvcc = _find_nvcc()
        if nvcc is None:
            raise RuntimeError("nvcc not found; cannot build sm86_gemv")
        cc_major, cc_minor = torch.cuda.get_device_capability()
        arch = f"sm_{cc_major}{cc_minor}"
        tmp_so = cache_dir / f"libsm86_gemv_{digest}_{os.getpid()}.so"
        logger.info("Compiling SM86 GEMV extension (%s) -> %s", arch, so_path)
        subprocess.run(
            [
                nvcc, "-O3", f"-arch={arch}", "-std=c++17",
                "--compiler-options", "-fPIC", "-shared",
                f"-I{src_dir}", str(cu_src), "-o", str(tmp_so),
            ],
            check=True,
        )
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.sm86_launch_fused_routed_prologue.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.sm86_launch_fused_routed_prologue.restype = None

    lib.sm86_launch_fused_rmsnorm_up_proj.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float,
    ]
    lib.sm86_launch_fused_rmsnorm_up_proj.restype = None

    lib.sm86_launch_fused_routed_prologue_df12.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.sm86_launch_fused_routed_prologue_df12.restype = None

    lib.sm86_launch_fused_rmsnorm_up_proj_df12.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float,
    ]
    lib.sm86_launch_fused_rmsnorm_up_proj_df12.restype = None

    _LIB = lib
    return lib


def sm86_gemv_enabled() -> bool:
    """True unless disabled or not on an SM80/SM86/SM89 CUDA device."""
    flag = os.getenv("VLLM_MISTRAL_SM86_FUSED_GEMV")
    if flag is not None:
        return flag.lower() not in ("0", "false")
    if not torch.cuda.is_available():
        return False
    cc = torch.cuda.get_device_capability()
    return cc in ((8, 0), (8, 6), (8, 9))


def fused_routed_prologue(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused routed down/gate-projection prologue on x."""
    lib = _load_or_build_lib()
    m, k = x.shape
    n_down, n_gate = w_down.shape[0], w_gate.shape[0]
    out_down = torch.empty((m, n_down), dtype=torch.bfloat16, device=x.device)
    out_gate = torch.empty((m, n_gate), dtype=torch.float32, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib.sm86_launch_fused_routed_prologue(
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(w_down.data_ptr()),
        ctypes.c_void_p(w_gate.data_ptr()),
        ctypes.c_void_p(out_down.data_ptr()),
        ctypes.c_void_p(out_gate.data_ptr()),
        ctypes.c_int(m), ctypes.c_int(k),
        ctypes.c_int(n_down), ctypes.c_int(n_gate),
    )
    return out_down, out_gate


def fused_rmsnorm_up_proj(
    x: torch.Tensor,
    w_norm: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Launch fused RMSNorm + up projection on x."""
    lib = _load_or_build_lib()
    m, k = x.shape
    n_up = w_up.shape[0]
    out_up = torch.empty((m, n_up), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib.sm86_launch_fused_rmsnorm_up_proj(
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(w_norm.data_ptr()),
        ctypes.c_void_p(w_up.data_ptr()),
        ctypes.c_void_p(out_up.data_ptr()),
        ctypes.c_int(m), ctypes.c_int(k), ctypes.c_int(n_up),
        ctypes.c_float(float(eps)),
    )
    return out_up


def fused_routed_prologue_df12(
    x: torch.Tensor,
    df12_w,
    w_gate: torch.Tensor,
    gate_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Launch fused routed down/gate-projection prologue on DF12 weights."""
    if df12_w.exp_base < 0:
        return None
    lib = _load_or_build_lib()
    m, k = x.shape
    n_down = df12_w.N
    n_gate = w_gate.shape[0]
    out_down = torch.empty((m, n_down), dtype=torch.bfloat16, device=x.device)
    out_gate = torch.empty((m, n_gate), dtype=torch.float32, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib.sm86_launch_fused_routed_prologue_df12(
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df12_w.sm_u8.data_ptr()),
        ctypes.c_void_p(df12_w.exp_nib.data_ptr()),
        ctypes.c_void_p(df12_w.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12_w.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12_w.esc_exp_u8.data_ptr()),
        ctypes.c_int(int(df12_w.exp_base)),
        ctypes.c_void_p(w_gate.data_ptr()),
        ctypes.c_int(int(gate_bf16)),
        ctypes.c_void_p(out_down.data_ptr()),
        ctypes.c_void_p(out_gate.data_ptr()),
        ctypes.c_int(m), ctypes.c_int(k),
        ctypes.c_int(n_down), ctypes.c_int(n_gate),
    )
    return out_down, out_gate


def fused_rmsnorm_up_proj_df12(
    x: torch.Tensor,
    w_norm: torch.Tensor,
    df12_w,
    eps: float,
) -> torch.Tensor | None:
    """Launch fused RMSNorm + up projection on DF12 weights."""
    if df12_w.exp_base < 0:
        return None
    lib = _load_or_build_lib()
    m, k = x.shape
    n_up = df12_w.N
    out_up = torch.empty((m, n_up), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib.sm86_launch_fused_rmsnorm_up_proj_df12(
        ctypes.c_void_p(stream),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(w_norm.data_ptr()),
        ctypes.c_void_p(df12_w.sm_u8.data_ptr()),
        ctypes.c_void_p(df12_w.exp_nib.data_ptr()),
        ctypes.c_void_p(df12_w.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12_w.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12_w.esc_exp_u8.data_ptr()),
        ctypes.c_int(int(df12_w.exp_base)),
        ctypes.c_void_p(out_up.data_ptr()),
        ctypes.c_int(m), ctypes.c_int(k), ctypes.c_int(n_up),
        ctypes.c_float(float(eps)),
    )
    return out_up
