"""DF12 (exponent-compressed) BF16 kernels for SM86.

Compiles and caches sm86_df12_kernels.cu into ~/.cache/vllm/sm86_df12/
and exposes PyTorch wrappers for compression, dequantization, and GEMV.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import site
import subprocess
import sysconfig
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEQUANT_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _get_dequant_scratch(device: torch.device, min_elems: int) -> torch.Tensor:
    buf = _DEQUANT_SCRATCH.get(device)
    if buf is None or buf.numel() < min_elems:
        buf = torch.empty(min_elems, dtype=torch.bfloat16, device=device)
        _DEQUANT_SCRATCH[device] = buf
    return buf


_LIB: ctypes.CDLL | None = None


@dataclass
class DF12Weight:
    """Compressed DF12 weight with sparse exponent escapes."""

    sm_u8: torch.Tensor
    exp_nib: torch.Tensor
    exp_lut: torch.Tensor
    esc_row_ptr: torch.Tensor
    esc_col_idx: torch.Tensor
    esc_exp_u8: torch.Tensor
    N: int
    K: int
    exp_base: int

    @property
    def nbytes(self) -> int:
        return sum(
            t.nbytes
            for t in (
                self.sm_u8,
                self.exp_nib,
                self.exp_lut,
                self.esc_row_ptr,
                self.esc_col_idx,
                self.esc_exp_u8,
            )
        )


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
    with contextlib.suppress(Exception):
        bases.extend(site.getsitepackages())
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
    cu_src = src_dir / "sm86_df12_kernels.cu"

    h = hashlib.sha256()
    h.update(cu_src.read_bytes())
    digest = h.hexdigest()[:12]

    cache_dir = (
        Path(os.getenv("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm")))
        / "sm86_df12"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libsm86_df12_{digest}.so"

    if not so_path.exists():
        nvcc = _find_nvcc()
        if nvcc is None:
            raise RuntimeError("nvcc not found; cannot build sm86_df12")
        cc_major, cc_minor = torch.cuda.get_device_capability()
        arch = f"sm_{cc_major}{cc_minor}"
        tmp_so = cache_dir / f"libsm86_df12_{digest}_{os.getpid()}.so"
        logger.info("Compiling SM86 DF12 extension (%s) -> %s", arch, so_path)
        subprocess.run(
            [
                nvcc,
                "-O3",
                f"-arch={arch}",
                "-std=c++17",
                "--compiler-options",
                "-fPIC",
                "-shared",
                f"-I{src_dir}",
                str(cu_src),
                "-o",
                str(tmp_so),
            ],
            check=True,
        )
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.sm86_df12_dequant.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sm86_df12_dequant.restype = ctypes.c_int
    lib.sm86_df12_gemv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sm86_df12_gemv.restype = ctypes.c_int

    lib.sm86_split_pack_inputs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.sm86_split_pack_inputs.restype = ctypes.c_int

    lib.sm86_df12_gemv_rowmax.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sm86_df12_gemv_rowmax.restype = ctypes.c_int

    lib.sm86_df12_gemv_rowmax_masked.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sm86_df12_gemv_rowmax_masked.restype = ctypes.c_int

    lib.sm86_df12_gemv_ze_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.sm86_df12_gemv_ze_argmax.restype = ctypes.c_int

    lib.sm86_df12_gemv_ze_argmax_masked.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.sm86_df12_gemv_ze_argmax_masked.restype = ctypes.c_int

    lib.sm86_apply_mask_rowmax_i32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sm86_apply_mask_rowmax_i32.restype = ctypes.c_int

    lib.sm86_ze_argmax_from_logits.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sm86_ze_argmax_from_logits.restype = ctypes.c_int

    lib.sm86_combine_split_keys.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sm86_combine_split_keys.restype = ctypes.c_int

    _LIB = lib
    return lib


def compress_bf16_to_df12(w_bf16: torch.Tensor) -> DF12Weight:
    """Compress a BF16 [N, K] weight into DF12 format.

    Sign+mantissa bytes are kept verbatim; the 8-bit exponent becomes a
    4-bit index into a table of the 15 most frequent bins, with rare
    exponents stored as sparse CSR escapes.
    """
    n, k = w_bf16.shape
    w_bf16 = w_bf16.to(torch.bfloat16).contiguous()
    device = w_bf16.device

    # Chunk rows so peak temporary VRAM stays small for wide weights.
    chunk = 8192
    n_chunks = (n + chunk - 1) // chunk

    # Pass 1: exponent histogram across all rows.
    hist = torch.zeros(256, dtype=torch.int64, device=device)
    for i in range(n_chunks):
        rows = w_bf16[i * chunk : (i + 1) * chunk]
        u32 = rows.view(torch.int16).to(torch.int32) & 0xFFFF
        exp8 = ((u32 >> 7) & 0xFF).to(torch.uint8)
        hist += torch.bincount(exp8.flatten(), minlength=256)

    # Top-15 most frequent exponent bytes become the nibble lookup table.
    exp_lut = torch.topk(hist, 15).indices.sort().values.to(torch.uint8)
    lut_host = exp_lut.cpu().tolist()
    contiguous = all(lut_host[i] == lut_host[0] + i for i in range(15))
    exp_base = int(lut_host[0]) if contiguous else -1
    inv_lut = torch.full((256,), 15, dtype=torch.uint8, device=device)
    inv_lut[exp_lut.long()] = torch.arange(15, dtype=torch.uint8, device=device)

    # Pass 2: encode chunks and collect escape (nibble 15) entries.
    sm_parts: list[torch.Tensor] = []
    nib_parts: list[torch.Tensor] = []
    esc_rows: list[torch.Tensor] = []
    esc_cols: list[torch.Tensor] = []
    esc_exps: list[torch.Tensor] = []
    for i in range(n_chunks):
        start = i * chunk
        end = min(start + chunk, n)
        u32 = w_bf16[start:end].view(torch.int16).to(torch.int32) & 0xFFFF
        exp8 = ((u32 >> 7) & 0xFF).to(torch.uint8)
        sm_u8 = (((u32 >> 8) & 0x80) | (u32 & 0x7F)).to(torch.uint8)
        nib = inv_lut[exp8.long()]
        sm_parts.append(sm_u8)
        nib_parts.append(nib[:, 0::2] | (nib[:, 1::2] << 4))
        if (nib == 15).any():
            nz = (nib == 15).nonzero(as_tuple=False)
            esc_rows.append(nz[:, 0] + start)
            esc_cols.append(nz[:, 1])
            esc_exps.append(exp8[nz[:, 0], nz[:, 1]])

    sm_u8 = torch.cat(sm_parts)
    exp_nib = torch.cat(nib_parts)
    if esc_rows:
        esc_row = torch.cat(esc_rows)
        esc_col = torch.cat(esc_cols)
        esc_exp = torch.cat(esc_exps)
    else:
        esc_row = torch.empty(0, dtype=torch.int64, device=device)
        esc_col = torch.empty(0, dtype=torch.int64, device=device)
        esc_exp = torch.empty(0, dtype=torch.uint8, device=device)

    # Sparse CSR layout for escape exponents, sorted by (row, col).
    counts = torch.bincount(esc_row, minlength=n)
    esc_row_ptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int64, device=device),
            counts.cumsum(0),
        ]
    ).to(torch.int32)
    esc_col_idx = esc_col.to(torch.uint16)
    esc_exp_u8 = esc_exp
    if esc_col_idx.numel() == 0:
        # Keep a dummy element so data_ptr is never null.
        esc_col_idx = torch.zeros(1, dtype=torch.uint16, device=device)
        esc_exp_u8 = torch.zeros(1, dtype=torch.uint8, device=device)

    return DF12Weight(
        sm_u8=sm_u8,
        exp_nib=exp_nib,
        exp_lut=exp_lut,
        esc_row_ptr=esc_row_ptr,
        esc_col_idx=esc_col_idx,
        esc_exp_u8=esc_exp_u8,
        N=n,
        K=k,
        exp_base=exp_base,
    )


def df12_dequant(
    df12: DF12Weight,
    n_rows: int | None = None,
) -> torch.Tensor:
    """Dequantize rows [0, n) of a DF12 weight back to BF16."""
    lib = _load_or_build_lib()
    n = df12.N if n_rows is None else min(n_rows, df12.N)
    out = torch.empty((n, df12.K), dtype=torch.bfloat16, device=df12.sm_u8.device)
    stream = torch.cuda.current_stream(out.device).cuda_stream
    lib.sm86_df12_dequant(
        ctypes.c_void_p(df12.sm_u8.data_ptr()),
        ctypes.c_void_p(df12.exp_nib.data_ptr()),
        ctypes.c_void_p(df12.exp_lut.data_ptr()),
        ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(n),
        ctypes.c_int(df12.K),
        ctypes.c_int(df12.exp_base),
        ctypes.c_void_p(stream),
    )
    return out


def df12_linear_tiled(
    x2d: torch.Tensor,
    df12: DF12Weight,
    n: int,
    tile_rows: int = 4608,
) -> torch.Tensor:
    """Tiled dequant + GEMM for wide weights (rows > tile_rows)."""
    lib = _load_or_build_lib()
    out = torch.empty((x2d.shape[0], n), dtype=torch.bfloat16, device=x2d.device)
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    scratch = _get_dequant_scratch(x2d.device, min(tile_rows, n) * df12.K)

    for r0 in range(0, n, tile_rows):
        r1 = min(r0 + tile_rows, n)
        nr = r1 - r0
        buf = scratch[: nr * df12.K].view(nr, df12.K)
        lib.sm86_df12_dequant(
            ctypes.c_void_p(df12.sm_u8[r0:r1].data_ptr()),
            ctypes.c_void_p(df12.exp_nib[r0:r1].data_ptr()),
            ctypes.c_void_p(df12.exp_lut.data_ptr()),
            ctypes.c_void_p(df12.esc_row_ptr[r0:].data_ptr()),
            ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
            ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
            ctypes.c_void_p(buf.data_ptr()),
            ctypes.c_int(nr),
            ctypes.c_int(df12.K),
            ctypes.c_int(df12.exp_base),
            ctypes.c_void_p(stream),
        )
        torch.mm(x2d, buf.t(), out=out[:, r0:r1])

    return out


def df12_linear(
    x: torch.Tensor,
    df12: DF12Weight,
    n_rows: int | None = None,
    gemv_max_m: int = 16,
) -> torch.Tensor:
    """Compute y = x @ W^T for a DF12-compressed weight W."""
    n = df12.N if n_rows is None else min(n_rows, df12.N)
    x2d = x.reshape(-1, df12.K).contiguous()
    m = x2d.shape[0]

    # Fused GEMV kernel, zero scratch VRAM, CUDA-graph safe.
    if df12.K % 16 == 0 and m <= gemv_max_m:
        lib = _load_or_build_lib()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        lib.sm86_df12_gemv(
            ctypes.c_void_p(x2d.data_ptr()),
            ctypes.c_void_p(df12.sm_u8.data_ptr()),
            ctypes.c_void_p(df12.exp_nib.data_ptr()),
            ctypes.c_void_p(df12.exp_lut.data_ptr()),
            ctypes.c_void_p(df12.esc_row_ptr.data_ptr()),
            ctypes.c_void_p(df12.esc_col_idx.data_ptr()),
            ctypes.c_void_p(df12.esc_exp_u8.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(m),
            ctypes.c_int(n),
            ctypes.c_int(df12.K),
            ctypes.c_int(df12.exp_base),
            ctypes.c_void_p(stream),
        )
        return out.reshape(*x.shape[:-1], n)

    if df12.K % 16 == 0:
        return df12_linear_tiled(x2d, df12, n).reshape(*x.shape[:-1], n)

    return F.linear(x2d, df12_dequant(df12, n)).reshape(*x.shape[:-1], n)
