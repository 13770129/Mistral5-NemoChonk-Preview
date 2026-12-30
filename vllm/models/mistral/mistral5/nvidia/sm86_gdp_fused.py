# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused sm86 Gated DeltaProduct decode kernel for Mistral5."""

from __future__ import annotations

import contextlib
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
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_CUDA_LIB: ctypes.CDLL | None = None
_CUDA_LIB_FAILED = False

_DTYPE_CODE = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}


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


def _load_or_build_cuda_lib() -> ctypes.CDLL | None:
    global _CUDA_LIB, _CUDA_LIB_FAILED
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    if _CUDA_LIB_FAILED:
        return None
    try:
        src_dir = Path(__file__).resolve().parent
        cu_src = src_dir / "sm86_gdp_cuda_kernels.cu"
        digest = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
        cc_major, cc_minor = torch.cuda.get_device_capability()
        arch = f"sm_{cc_major}{cc_minor}"
        cache_dir = (
            Path(os.getenv("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm")))
            / "sm86_gdp_cuda"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libsm86_gdp_cuda_{arch}_{digest}.so"
        if not so_path.exists():
            nvcc = _find_nvcc()
            if nvcc is None:
                raise RuntimeError("nvcc not found; cannot build sm86_gdp_cuda")
            tmp_so = cache_dir / f"libsm86_gdp_cuda_{arch}_{digest}_{os.getpid()}.so"
            logger.info(
                "Compiling SM86 native CUDA GDP decode kernel (%s) -> %s",
                arch,
                so_path,
            )
            subprocess.run(
                [
                    nvcc,
                    "-O3",
                    f"-arch={arch}",
                    "-std=c++17",
                    "--compiler-options",
                    "-fPIC",
                    "-shared",
                    str(cu_src),
                    "-o",
                    str(tmp_so),
                ],
                check=True,
            )
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        lib.sm86_gdp_decode_launch.argtypes = [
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
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.sm86_gdp_decode_launch.restype = ctypes.c_int
        lib.sm86_rmsnorm_gated_g64_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.sm86_rmsnorm_gated_g64_launch.restype = ctypes.c_int
        _CUDA_LIB = lib
        return lib
    except Exception as exc:
        logger.warning(
            "sm86_gdp_cuda unavailable (%s); falling back to Triton GDP decode",
            exc,
        )
        _CUDA_LIB_FAILED = True
        return None


def _can_use_cuda_gdp(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
) -> bool:
    if os.environ.get("VLLM_SM86_GDP_CUDA", "1").strip().lower() in (
        "0",
        "false",
        "no",
    ):
        return False
    if (
        ssm_state.shape[3] != 128
        or ssm_state.shape[2] != 64
        or beta_logits.shape[2] != 3
        or ssm_state.dtype != torch.float32
    ):
        return False
    if (
        ssm_state.stride(3) != 1
        or ssm_state.stride(2) != 128
        or ssm_state.stride(1) != 64 * 128
        or (ssm_state.stride(0) & 3) != 0
        or (ssm_state.data_ptr() & 15) != 0
    ):
        return False
    if mixed_qkv.dtype != output.dtype or mixed_qkv.dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return False
    if (
        decay.dtype not in _DTYPE_CODE
        or beta_logits.dtype not in _DTYPE_CODE
        or a_log.dtype not in _DTYPE_CODE
        or dt_bias.dtype not in _DTYPE_CODE
    ):
        return False
    if (
        a_log.stride(0) != 1
        or dt_bias.stride(0) != 1
        or query_start_loc.stride(0) != 1
    ):
        return False
    if (
        num_accepted_tokens is not None
        and num_accepted_tokens.stride(0) != 1
    ):
        return False
    idx_dtypes = (torch.int32, torch.int64)
    if (
        state_indices.dtype not in idx_dtypes
        or query_start_loc.dtype not in idx_dtypes
    ):
        return False
    return not (
        num_accepted_tokens is not None
        and num_accepted_tokens.dtype not in idx_dtypes
    )


@triton.jit
def _gdp_decode_fused_kernel(
    mixed_qkv,
    decay,
    beta_logits,
    a_log,
    dt_bias,
    output,
    ssm_state,
    state_indices,
    query_start_loc,
    num_accepted_tokens,
    lower_bound,
    scale,
    stride_mixed_tok,
    stride_decay_tok,
    stride_beta_tok,
    stride_out_tok,
    stride_state_slot,
    stride_indices_seq,
    stride_indices_tok,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    U: tl.constexpr,
    BV: tl.constexpr,
    IS_SPEC: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_h = tl.program_id(1)
    i_n = tl.program_id(2)

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    tok_start = tl.load(query_start_loc + i_n).to(tl.int64)
    tok_end = tl.load(query_start_loc + i_n + 1).to(tl.int64)
    if tok_end <= tok_start:
        return

    i_t = 0
    if IS_SPEC:
        i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    state_idx = tl.load(
        state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok
    ).to(tl.int64)
    if state_idx <= 0:
        return

    p_state = (
        ssm_state
        + state_idx * stride_state_slot
        + i_h * V * K
        + o_v[:, None] * K
        + o_k[None, :]
    )
    b_h = tl.zeros([BV, K], dtype=tl.float32)
    b_h += tl.load(p_state, mask=mask_h, other=0).to(tl.float32)

    a_log_val = tl.load(a_log + i_h).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_h).to(tl.float32)

    for tok in range(tok_start, tok_end):
        p_mixed = mixed_qkv + tok * stride_mixed_tok

        b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale

        x = tl.load(decay + tok * stride_decay_tok + i_h).to(tl.float32) + dt_bias_val
        sp = tl.where(x > 20.0, x, tldevice.log1p(tldevice.exp(x)))
        b_g = -tldevice.exp(a_log_val) * sp
        if HAS_LOWER_BOUND:
            b_g = tl.maximum(b_g, lower_bound)
        b_h *= tl.exp(b_g)

        for u in tl.static_range(U):
            b_k = tl.load(
                p_mixed + H * K + (i_h * U + u) * K + o_k,
                mask=mask_k,
                other=0,
            ).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_v = tl.load(
                p_mixed + H * K + H * U * K + (i_h * U + u) * V + o_v,
                mask=mask_v,
                other=0,
            ).to(tl.float32)
            b_beta = tldevice.div_rn(
                tl.full([], 1.0, tl.float32),
                1.0
                + tldevice.exp(
                    -tl.load(beta_logits + tok * stride_beta_tok + i_h * U + u).to(
                        tl.float32
                    )
                ),
            )
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= b_beta
            b_h += b_v[:, None] * b_k[None, :]

        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(
            output + tok * stride_out_tok + i_h * V + o_v,
            b_o.to(output.dtype.element_ty),
            mask=mask_v,
        )

        dst = tl.load(
            state_indices
            + i_n * stride_indices_seq
            + (tok - tok_start) * stride_indices_tok
        ).to(tl.int64)
        if dst > 0:
            p_store = (
                ssm_state
                + dst * stride_state_slot
                + i_h * V * K
                + o_v[:, None] * K
                + o_k[None, :]
            )
            tl.store(p_store, b_h.to(ssm_state.dtype.element_ty), mask=mask_h)


def gdp_decode_fused(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
) -> None:
    """Fused delta-rule decode over the batch's windows."""
    num_sequences = query_start_loc.numel() - 1
    num_heads = ssm_state.shape[1]
    key_dim = ssm_state.shape[3]
    value_dim = ssm_state.shape[2]
    num_householder = beta_logits.shape[2]

    if _can_use_cuda_gdp(
        mixed_qkv,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        ssm_state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        output,
    ):
        lib = _load_or_build_cuda_lib()
        if lib is not None:
            v_per_cta = 8 if os.environ.get("VLLM_SM86_GDP_V_PER_CTA") == "8" else 4
            stream = torch.cuda.current_stream(ssm_state.device).cuda_stream
            rc = lib.sm86_gdp_decode_launch(
                mixed_qkv.data_ptr(),
                decay.data_ptr(),
                beta_logits.data_ptr(),
                a_log.data_ptr(),
                dt_bias.data_ptr(),
                output.data_ptr(),
                ssm_state.data_ptr(),
                state_indices.data_ptr(),
                query_start_loc.data_ptr(),
                (
                    num_accepted_tokens.data_ptr()
                    if num_accepted_tokens is not None
                    else query_start_loc.data_ptr()
                ),
                float(decay_lower_bound) if decay_lower_bound is not None else 0.0,
                float(key_dim**-0.5),
                int(mixed_qkv.stride(0)),
                int(decay.stride(0)),
                int(beta_logits.stride(0)),
                int(output.stride(0)),
                int(ssm_state.stride(0)),
                int(state_indices.stride(0)),
                int(state_indices.stride(1)),
                int(num_heads),
                int(num_sequences),
                1 if num_accepted_tokens is not None else 0,
                1 if decay_lower_bound is not None else 0,
                _DTYPE_CODE[mixed_qkv.dtype],
                _DTYPE_CODE[decay.dtype],
                _DTYPE_CODE[beta_logits.dtype],
                _DTYPE_CODE[a_log.dtype],
                _DTYPE_CODE[dt_bias.dtype],
                1 if state_indices.dtype == torch.int64 else 0,
                1 if query_start_loc.dtype == torch.int64 else 0,
                (
                    1
                    if (
                        num_accepted_tokens is not None
                        and num_accepted_tokens.dtype == torch.int64
                    )
                    else 0
                ),
                v_per_cta,
                stream,
            )
            if rc == 0:
                return
            raise RuntimeError(f"sm86_gdp_decode_launch failed with CUDA err={rc}")

    bv = min(triton.next_power_of_2(value_dim), 32)
    grid = (triton.cdiv(value_dim, bv), num_heads, num_sequences)
    _gdp_decode_fused_kernel[grid](
        mixed_qkv=mixed_qkv,
        decay=decay,
        beta_logits=beta_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        output=output,
        ssm_state=ssm_state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=(
            num_accepted_tokens if num_accepted_tokens is not None else query_start_loc
        ),
        lower_bound=decay_lower_bound if decay_lower_bound is not None else 0.0,
        scale=key_dim**-0.5,
        stride_mixed_tok=mixed_qkv.stride(0),
        stride_decay_tok=decay.stride(0),
        stride_beta_tok=beta_logits.stride(0),
        stride_out_tok=output.stride(0),
        stride_state_slot=ssm_state.stride(0),
        stride_indices_seq=state_indices.stride(0),
        stride_indices_tok=state_indices.stride(1),
        H=num_heads,
        K=key_dim,
        V=value_dim,
        U=num_householder,
        BV=bv,
        IS_SPEC=num_accepted_tokens is not None,
        HAS_LOWER_BOUND=decay_lower_bound is not None,
        num_warps=1,
        num_stages=3,
    )


def use_sm86_rmsnorm_gated_cuda() -> bool:
    return os.environ.get("VLLM_SM86_RMSNORM_GATED_CUDA", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _mistral5_sm86_rmsnorm_gated(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> torch.Tensor:
    if (
        use_sm86_rmsnorm_gated_cuda()
        and group_size == 64
        and x.is_cuda
        and z.is_cuda
        and weight.is_cuda
        and z.device == x.device
        and weight.device == x.device
        and x.ndim == 2
        and z.shape == x.shape
        and x.dtype == z.dtype == weight.dtype
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.stride(-1) == 1
        and z.stride(-1) == 1
        and weight.ndim == 1
        and weight.stride(0) == 1
        and x.shape[1] % 64 == 0
        and weight.numel() in (x.shape[1], 64)
    ):
        m, n = x.shape
        ngroups = n // 64
        if m == 0 or ngroups == 0:
            return x.new_empty(x.shape)
        if m <= 2_147_483_647 and ngroups <= 65535:
            with torch.accelerator.device_index(x.device.index):
                lib = _load_or_build_cuda_lib()
                if lib is not None:
                    out = x.new_empty(x.shape)
                    stride_w_group = 64 if weight.numel() == n else 0
                    stream = torch.cuda.current_stream(x.device).cuda_stream
                    rc = lib.sm86_rmsnorm_gated_g64_launch(
                        x.data_ptr(),
                        z.data_ptr(),
                        weight.data_ptr(),
                        out.data_ptr(),
                        int(x.stride(0)),
                        int(z.stride(0)),
                        int(out.stride(0)),
                        int(stride_w_group),
                        int(m),
                        int(ngroups),
                        float(eps),
                        _DTYPE_CODE[x.dtype],
                        1 if norm_before_gate else 0,
                        stream,
                    )
                    if rc == 0:
                        return out
                    raise RuntimeError(
                        f"sm86_rmsnorm_gated_g64_launch failed with CUDA err={rc}"
                    )
    from vllm.model_executor.layers import layernorm  # noqa: F401

    fb_weight = weight
    if (
        weight.ndim == 1
        and group_size > 0
        and weight.numel() == group_size
        and x.shape[-1] != group_size
        and x.shape[-1] % group_size == 0
    ):
        fb_weight = weight.unsqueeze(0).expand(x.shape[-1] // group_size, group_size)
    return torch.ops.vllm.fla_rms_norm_gated(
        x, z, fb_weight, eps, group_size, norm_before_gate, "silu"
    )


def _mistral5_sm86_rmsnorm_gated_fake(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> torch.Tensor:
    return x.new_empty(x.shape)


direct_register_custom_op(
    op_name="mistral5_sm86_rmsnorm_gated",
    op_func=_mistral5_sm86_rmsnorm_gated,
    fake_impl=_mistral5_sm86_rmsnorm_gated_fake,
)
