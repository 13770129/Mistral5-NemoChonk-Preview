# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in DF2/DF4 compressed e8m0 scale slots for Humming MXFP4 pools.

When ``VLLM_HUMMING_DF_SCALE=1``, per-expert scale tensors (Humming
layout ``(E, C, N)`` uint8) are packed at load time into compact uint8
slots (DF2 for w1, DF4 for w2) and the Humming JIT compiler is directed
to the repo-tracked overlay of ``g2s_loader/loader_bs.cuh`` which decodes
the slots inline in the GEMM's scale-load path. With the flag unset this
module is inert and upstream Humming behavior is byte-identical.
"""

import hashlib
import os
from pathlib import Path

import torch

_INCLUDE_DIR = Path(__file__).parent / "humming_df_scale_include"
_HEADER = _INCLUDE_DIR / "humming/memory/g2s_loader/loader_bs.cuh"

_W1_N = 4096
_W1_C = 24
_W1_SLOT_BYTES = 32768
_W2_N = 768
_W2_C = 128
_W2_SLOT_BYTES = 32768
_HEADER_BYTES = 16
_W2_RAW_BYTES = _W2_N * _W2_C  # 96 KiB per escaped expert
_W2_FULL_ESC_MAX_COLS = 51  # inline escape capacity (col-idx + 51x128 B)
_W2_MASK_OFFSET = (_HEADER_BYTES + _W2_N
                    + _W2_C * (_W2_N // 4))  # 25360: 48x uint16 masks
_W2_COL_IDX_OFFSET = _W2_MASK_OFFSET + 96  # 25456: 768-byte col-idx
_W2_INLINE_OFFSET = _W2_COL_IDX_OFFSET + _W2_N  # 26224: inline values

_enabled = False
_escaped_raw_keepalive: list[torch.Tensor] = []


def is_df_scale_enabled() -> bool:
    """True when VLLM_HUMMING_DF_SCALE=1 (default off)."""
    return os.environ.get("VLLM_HUMMING_DF_SCALE", "0") == "1"

def can_use_df_scale(s13, s2) -> bool:
    """True when both scale tensors match DF-packable shapes."""
    return (
        isinstance(s13, torch.Tensor)
        and s13.ndim == 3
        and tuple(s13.shape[-2:]) == (_W1_C, _W1_N)
        and isinstance(s2, torch.Tensor)
        and s2.ndim == 3
        and tuple(s2.shape[-2:]) == (_W2_C, _W2_N)
    )


def _overlay_rev() -> str:
    digest = hashlib.sha256(_HEADER.read_bytes()).hexdigest()
    return digest[:12]


def _wrap_launch_kernel(orig):
    """Bypass tensor-shape checks for uint8 scale slots.

    The upstream launcher validates tensor shapes/alignment before the
    C++ op is invoked. DF scale slots are packed uint8 buffers whose
    shapes intentionally differ from dense e8m0 scales, so the trailing
    ``should_check_tensor=False`` is appended directly to the torch op
    call. All other tensors keep the original checked path.
    """
    from humming.ops.utils import _prepare_output_arg, _select_output

    def wrapped(*args, **kwargs):
        if args:
            return orig(*args, **kwargs)
        scale = kwargs.get("weight_scale")
        if not (isinstance(scale, torch.Tensor)
                and scale.dtype == torch.uint8
                and scale.ndim == 2
                and scale.shape[1] in (_W1_SLOT_BYTES,
                                        _W2_SLOT_BYTES)):
            if (isinstance(scale, torch.Tensor) and scale.ndim == 3
                    and tuple(scale.shape[1:]) in (
                        (_W1_C, _W1_N), (_W2_C, _W2_N))):
                raise RuntimeError(
                    "raw scale reached DF-aware launcher; "
                    "weights were not packed")
            return orig(**kwargs)
        configs = kwargs["configs"]
        if isinstance(configs, list):
            configs = torch.tensor(configs, dtype=torch.int64,
                                   device="cpu")
        inputs = kwargs["inputs"]
        outputs = kwargs.get("outputs")
        if outputs is None:
            outputs = _prepare_output_arg(inputs, None, inputs.dtype)
        if outputs.nelement() > 0 and kwargs.get("locks") is None:
            kwargs["locks"] = inputs.new_empty((0,), dtype=torch.int32)
        launch_args = (
            configs,
            inputs,
            kwargs["weight"],
            scale,
            kwargs.get("weight_scale_2"),
            kwargs.get("input_scale"),
            kwargs.get("input_scale_2"),
            kwargs.get("zero_point"),
            kwargs.get("bias"),
            outputs if outputs.nelement() > 0 else None,
            kwargs.get("sorted_ids"),
            kwargs.get("expert_ids"),
            kwargs.get("num_tokens_padded"),
            kwargs.get("expert_layout"),
            kwargs.get("locks"),
            kwargs.get("top_k", 1),
            kwargs.get("valid_shape_m", 0),
        )
        if outputs.nelement() == 0:
            returned_outputs = torch.ops.humming.launch_kernel.default(
                *launch_args, False)
        else:
            torch.ops.humming.launch_kernel.out(*launch_args, False)
            returned_outputs = outputs.new_empty((0,))
        return _select_output(outputs, returned_outputs)

    return wrapped


def enable_humming_df_scale() -> None:
    """Idempotently activate the DF scale overlay for the Humming JIT.

    Prepend the repo-tracked include dir and append the DF guards to both
    the NVRTC and NVCC compiler flag lists (this changes the JIT cache
    key so DF cubins never collide with upstream ones), and wrap the
    Humming launchers so tensor-shape validation is skipped only for
    uint8 scale slots.
    """
    global _enabled
    if _enabled or not is_df_scale_enabled():
        return

    from humming.jit import compiler

    orig_inc = compiler.Compiler.include_dirs
    while isinstance(orig_inc, staticmethod):
        orig_inc = orig_inc.__func__

    def include_dirs_with_overlay():
        return [str(_INCLUDE_DIR)] + list(orig_inc())

    compiler.Compiler.include_dirs = staticmethod(include_dirs_with_overlay)

    df_flags = [
        "-DHUMMING_DF_SCALE=1",
        f"-DHUMMING_DF_SCALE_REV=0x{_overlay_rev()}",
    ]

    for name in ("NVRTCCompiler", "NVCCCompiler"):
        comp_cls = getattr(compiler, name, None)
        if comp_cls is None:
            continue
        src = comp_cls.get_flags
        if hasattr(src, "__func__"):
            src = src.__func__

        def wrapped(cls, *args, extra=df_flags,
                   _src=src, **kw):
            return list(_src(cls, *args, **kw)) + list(extra)

        comp_cls.get_flags = classmethod(wrapped)

    import humming.ops.gemm as hg
    import humming.ops.launcher as hl

    wrapped_launch = _wrap_launch_kernel(hl.launch_kernel)
    hl.launch_kernel = wrapped_launch
    hg.launch_kernel = wrapped_launch

    _enabled = True


def pack_df2_w13_scale(scale: torch.Tensor,
                       out_slot: torch.Tensor | None = None
                       ) -> torch.Tensor:
    """Pack (E, 24, 4096) uint8 into DF2 slots (E, 32768).

    Slot layout: header(16) + base[4096] + 2-bit code bytes. Code byte
    l of 16-channel word w holds the deltas of channels
    16w+l, 16w+4+l, 16w+8+l, 16w+12+l
    in bit lanes 2k (LSB-first). The real checkpoint has zero escape rows
    for w1 so the header stays zero.
    """
    assert scale.ndim == 3 and tuple(scale.shape[1:]) == (
        _W1_C, _W1_N), scale.shape
    scale_u8 = scale.view(torch.uint8)
    e = scale_u8.shape[0]
    if out_slot is None:
        out_slot = torch.zeros(e, _W1_SLOT_BYTES, dtype=torch.uint8,
                               device=scale.device)
    else:
        out_slot[:, :_HEADER_BYTES].zero_()
    if e == 0:
        return out_slot
    base = scale_u8.min(dim=1).values  # (E, N)
    delta = scale_u8 - base[:, None, :]  # (E, C, N)
    if e > 0 and int(delta.max()) > 3:
        raise ValueError(
            "DF2 deltas must fit 2 bits (max 3); got "
            f"{int(delta.max())}")
    g4 = delta.reshape(e, _W1_C, _W1_N // 16, 4, 4)
    codes = (g4[..., 0, :] | g4[..., 1, :] << 2
             | g4[..., 2, :] << 4
             | g4[..., 3, :] << 6).reshape(e, -1)
    off = _HEADER_BYTES + _W1_N
    out_slot[:, _HEADER_BYTES:off] = base
    out_slot[:, off:off + codes.shape[1]] = codes
    return out_slot


def pack_df4_w2_scale(scale: torch.Tensor,
                      out_slot: torch.Tensor | None = None,
                      ptr_device: torch.device | None = None
                      ) -> torch.Tensor:
    """Pack (E, 128, 768) uint8 into lossless DF2 slots (E, 32768).

    Slot layout: header(16) + base[768] + 24,576 B DF2 bitplane codes
    (identical 4B-load + 6-instruction SWAR decode as w1) + 48x uint16
    per-16-col escape masks + 768-byte column-idx table + inline escaped
    column values (up to 51 columns x 128 B). Header bit0 = full-expert
    raw_ptr escape (raw 96 KiB block on the same GPU, pointer at
    slot[8:16]); header bit1 = inline column escapes present.
    """
    assert scale.ndim == 3 and tuple(scale.shape[1:]) == (
        _W2_C, _W2_N), scale.shape
    scale_u8 = scale.view(torch.uint8)
    e = scale_u8.shape[0]
    if ptr_device is None:
        ptr_device = scale_u8.device
    if out_slot is None:
        out_slot = torch.zeros(e, _W2_SLOT_BYTES, dtype=torch.uint8,
                               device=scale.device)
    else:
        out_slot[:, :_HEADER_BYTES].zero_()
    if e == 0:
        return out_slot
    span = (scale_u8.max(dim=1).values
            - scale_u8.min(dim=1).values)  # (E, N)
    esc_mask = span > 3  # (E, N)
    esc_counts = esc_mask.sum(dim=1).tolist()
    base = scale_u8.min(dim=1).values  # (E, N)
    delta = scale_u8 - base[:, None, :]  # (E, C, N)
    g4 = (delta.reshape(
        e, _W2_C, _W2_N // 16, 4, 4)) & 3
    codes = (g4[..., 0, :] | g4[..., 1, :] << 2
             | g4[..., 2, :] << 4
             | g4[..., 3, :] << 6).reshape(e, -1)
    off = _HEADER_BYTES + _W2_N
    out_slot[:, _HEADER_BYTES:off] = base
    out_slot[:, off:off + codes.shape[1]] = codes
    for ei in range(e):
        n_esc = esc_counts[ei]
        if n_esc == 0:
            continue
        if n_esc > _W2_FULL_ESC_MAX_COLS:
            raw_gpu = scale_u8[ei].contiguous().to(
                device=ptr_device, dtype=torch.uint8)
            _escaped_raw_keepalive.append(raw_gpu)
            out_slot[ei, 0] = 1
            out_slot[ei, 8:16].view(torch.int64).fill_(raw_gpu.data_ptr())
            continue
        out_slot[ei, 0] = 2
        esc_cols = esc_mask[ei].nonzero(as_tuple=False).flatten()
        mask16 = torch.zeros(_W2_N // 16, dtype=torch.int32,
                             device=scale.device)
        mask16.index_put_((esc_cols // 16,),
                          (1 << (esc_cols % 16)).to(torch.int32),
                          accumulate=True)
        out_slot[ei, _W2_MASK_OFFSET:
                 _W2_MASK_OFFSET + 96] = (
            mask16.to(torch.uint16).view(torch.uint8))
        col_idx = torch.full(
            (_W2_N,), 255, dtype=torch.uint8, device=scale.device)
        col_idx[esc_cols] = torch.arange(
            n_esc, dtype=torch.uint8, device=scale.device)
        out_slot[ei, _W2_COL_IDX_OFFSET:
                 _W2_COL_IDX_OFFSET + _W2_N] = col_idx
        inline_vals = scale_u8[ei, :, esc_cols].t().contiguous()
        out_slot[ei, _W2_INLINE_OFFSET:
                 _W2_INLINE_OFFSET + int(n_esc) * _W2_C] = (
            inline_vals.reshape(-1))
    return out_slot


def unpack_slot(slot: torch.Tensor, bits: int, n: int, c: int
                ) -> torch.Tensor:
    """Reference slot decoder -> (E, C, N) uint8 (for tests)."""
    e = slot.shape[0]
    base = slot[:, _HEADER_BYTES:_HEADER_BYTES + n].to(torch.int16)
    if bits == 2:
        codes = slot[
            :, _HEADER_BYTES + n:_HEADER_BYTES + n + c * (n // 4)
        ].reshape(e, c, n // 4).to(torch.int16)
        nib = ((codes[..., None] >> (2 * torch.arange(
            4, device=slot.device))) & 3)
        tmp = nib.reshape(e, c, n // 16, 4, 4)
        rec = tmp.transpose(-1, -2).reshape(e, c, n)
    else:
        codes = slot[
            :, _HEADER_BYTES + n:_HEADER_BYTES + n + c * (n // 2)
        ].reshape(e, c, n // 2).to(torch.int16)
        cc = codes.reshape(e, c, n // 16, 8)
        rec = torch.cat([
            cc[..., 0:4] & 15,
            cc[..., 0:4] >> 4,
            cc[..., 4:8] & 15,
            cc[..., 4:8] >> 4,
        ], dim=-1).reshape(e, c, n)
    flags = slot[:, 0]
    full_esc = (flags & 1).bool()
    inline_esc = (flags & 2).bool()
    if full_esc.any():
        for ei in full_esc.nonzero(as_tuple=False).flatten().tolist():
            ptr = int(slot[ei, 8:16].view(torch.int64))
            raw = next((t for t in _escaped_raw_keepalive
                        if t.data_ptr() == ptr), None)
            if raw is None:
                raise RuntimeError(
                    "escaped w2 slot references missing raw block")
            rec[ei] = raw
        base = base.clone()
        base[full_esc] = 0
    if inline_esc.any() and n == _W2_N and c == _W2_C:
        col_idx = slot[:, _W2_COL_IDX_OFFSET:
                       _W2_COL_IDX_OFFSET + n]
        inline0 = _W2_INLINE_OFFSET
        base = base.clone()
        for ei in inline_esc.nonzero(as_tuple=False).flatten().tolist():
            idx = col_idx[ei]
            cols = (idx != 255).nonzero(
                as_tuple=False).flatten()
            for col in cols.tolist():
                ord_ = int(idx[col])
                rec[ei, :, col] = slot[
                    ei, inline0 + ord_ * c:inline0 + (ord_ + 1) * c]
            base[ei, cols] = 0
    return (rec + base[:, None, :]).to(torch.uint8)


if is_df_scale_enabled():
    enable_humming_df_scale()
