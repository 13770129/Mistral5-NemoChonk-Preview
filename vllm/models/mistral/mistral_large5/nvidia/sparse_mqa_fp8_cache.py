# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Writer of the FP8 sparse MQA KV cache (`kv_cache_dtype="fp8_ds_mla"`).

Each token is stored as a 528-byte row
`[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]`,
with one power-of-two scale per 128 values.
"""

import math

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _fp32_to_e4m3fn_u8(x: tl.tensor) -> tl.tensor:
    """Bit-exact IEEE-754 round-to-nearest-even FP32 -> FP8 E4M3FN as uint8."""
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    # NaN -> 0x7F
    is_nan = abs_bits > 0x7F800000
    # Clamp magnitude to max finite E4M3FN (448.0 = 0x43E00000)
    clamped = tl.minimum(abs_bits, 0x43E00000)
    # Normal E4M3FN threshold: 2^-6 = 0x3C800000
    is_sub = clamped < 0x3C800000
    # Normal path: rebias exp by -120, round 23-bit mantissa to 3 bits (RNE)
    norm_u = clamped - (120 << 23)
    # RNE rounding bias: 0x7FFFF + lsb_bit
    lsb = (norm_u >> 20) & 1
    norm_rounded = (norm_u + 0x7FFFF + lsb) >> 20
    norm_byte = tl.minimum(norm_rounded, 0x7E)
    # Subnormal path: scale by 2^9 = 512.0, round-to-nearest-even to integer [0..8]
    # Note: if rounds to 8, becomes smallest normal (exp=1, mant=0 -> 0x08), which
    # matches integer 8 in E4M3FN encoding!
    sub_f = clamped.to(tl.float32, bitcast=True) * 512.0
    sub_int = tl.extra.cuda.libdevice.rint(sub_f).to(tl.uint32)
    out = tl.where(is_sub, sub_int, norm_byte)
    out = tl.where(is_nan, 0x7F, out)
    return (sign | out).to(tl.uint8)

FP8_ROW_BYTES = 528
_HEAD_SIZE = 256
_GROUP = 128


@triton.jit
def _write_fp8_rows_kernel(
    key_ptr: tl.tensor,
    value_ptr: tl.tensor,
    key_stride: tl.tensor,
    value_stride: tl.tensor,
    cache_ptr: tl.tensor,
    block_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    block_size: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    USE_U8_FP8: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * ROW_BYTES
    )
    scales = (row + 2 * HEAD_SIZE).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    for part in tl.static_range(2):
        if part == 0:
            src = key_ptr + token * key_stride
        else:
            src = value_ptr + token * value_stride
        for group in tl.static_range(HEAD_SIZE // GROUP):
            x = tl.load(src + group * GROUP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor.to(tl.float32))
            scale = amax / 448.0
            tl.static_assert(scale.dtype == tl.float32)
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            clamped_x = tl.clamp(x * quant_scale, -448.0, 448.0)
            if USE_U8_FP8:
                quant_u8 = _fp32_to_e4m3fn_u8(clamped_x)
            else:
                quant_u8 = clamped_x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            tl.store(
                row + part * HEAD_SIZE + group * GROUP + cols,
                quant_u8,
            )
            tl.store(scales + part * (HEAD_SIZE // GROUP) + group, scale)


def write_fp8_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize `key` and `value` ([tokens, 256], 16-bit) into 528-byte rows."""
    if not torch.compiler.is_compiling():
        assert math.isfinite(scale_floor) and scale_floor >= 0.0, (
            f"Expected finite non-negative scale_floor, got {scale_floor!r}"
        )
    assert cache.dtype == torch.uint8 and cache.shape[-1] == FP8_ROW_BYTES, (
        f"Expected uint8 rows of {FP8_ROW_BYTES} bytes, got {cache.dtype} "
        f"{list(cache.shape)}"
    )
    assert cache.stride(1) == FP8_ROW_BYTES and cache.stride(2) == 1, (
        f"Rows of a block must be contiguous, got strides {cache.stride()}"
    )
    assert key.shape[-1] == value.shape[-1] == _HEAD_SIZE, (
        f"Expected K and V of {_HEAD_SIZE} values, got {key.shape} and {value.shape}"
    )
    key, value = key.reshape(-1, _HEAD_SIZE), value.reshape(-1, _HEAD_SIZE)
    assert key.stride(-1) == 1 and value.stride(-1) == 1, (
        "K and V rows must be contiguous"
    )
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    _write_fp8_rows_kernel[(num_tokens,)](
        key,
        value,
        key.stride(0),
        value.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        448.0 * float(scale_floor),
        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        USE_U8_FP8=not current_platform.has_device_capability((8, 9)),
        num_warps=1,
    )
