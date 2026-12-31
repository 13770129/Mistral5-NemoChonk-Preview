# SPDX-License-Identifier: Apache-2.0
"""W10-37 tests: bit-exact AVX2 F16C (vcvtph2ps) MXFP4 CPU MoE unpack."""

from __future__ import annotations

import ctypes

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.humming_cpu_moe import (
    _load_or_build_lib,
)


def _bind_v3(lib: ctypes.CDLL) -> None:
    lib.cpu_moe_has_f16c.argtypes = []
    lib.cpu_moe_has_f16c.restype = ctypes.c_int
    lib.cpu_moe_test_fused_chunk_v3.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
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
    ]
    lib.cpu_moe_test_fused_chunk_v3.restype = None


@pytest.mark.parametrize("m_pad", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("sparse_m2", [0, 1])
@pytest.mark.parametrize("use_v2", [0, 1])
def test_f16c_unpack_bit_exact_all_modes(
    m_pad: int, sparse_m2: int, use_v2: int
) -> None:
    """F16C unpack must match legacy vpmovsxbd+vcvtdq2ps bit-for-bit."""
    lib = _load_or_build_lib()
    _bind_v3(lib)
    assert lib.cpu_moe_has_f16c() in (0, 1)

    torch.manual_seed(1000 + m_pad * 17 + sparse_m2 * 3 + use_v2)
    n1, k1 = 512, 128
    nt_beg, nt_end = 0, n1 // 64
    x = torch.randn((m_pad, k1), dtype=torch.float32) * 0.5
    w13 = torch.randint(
        -(2**31), 2**31 - 1, (k1 // 16, 2 * n1), dtype=torch.int32
    ).contiguous()
    s13 = torch.randint(
        118, 134, (k1 // 32, n1), dtype=torch.uint8
    ).contiguous()
    w2 = torch.randint(
        -(2**31), 2**31 - 1, (n1 // 16, 2 * k1), dtype=torch.int32
    ).contiguous()
    s2 = torch.randint(
        118, 134, (n1 // 32, k1), dtype=torch.uint8
    ).contiguous()

    y_ref = torch.empty((m_pad, k1), dtype=torch.float32)
    y_f16 = torch.empty((m_pad, k1), dtype=torch.float32)

    lib.cpu_moe_test_fused_chunk_v3(
        m_pad, sparse_m2, use_v2, 0,
        x.data_ptr(), w13.data_ptr(), s13.data_ptr(),
        w2.data_ptr(), s2.data_ptr(), y_ref.data_ptr(),
        n1, k1, nt_beg, nt_end,
    )
    lib.cpu_moe_test_fused_chunk_v3(
        m_pad, sparse_m2, use_v2, 1,
        x.data_ptr(), w13.data_ptr(), s13.data_ptr(),
        w2.data_ptr(), s2.data_ptr(), y_f16.data_ptr(),
        n1, k1, nt_beg, nt_end,
    )
    # Exact bit-level equality including signed zeros
    assert torch.equal(y_ref.view(torch.int32), y_f16.view(torch.int32))


def test_f16c_unpack_all_16_nibble_codes_and_sparse_zeros() -> None:
    """Exhaustively exercise all 16 MXFP4 nibbles (incl. -0 -> +0) and sparse skip."""
    lib = _load_or_build_lib()
    _bind_v3(lib)
    assert lib.cpu_moe_has_f16c() == 1

    torch.manual_seed(2026)
    n1, k1 = 256, 64
    nt_beg, nt_end = 0, n1 // 64
    # Include exact 0, negative, positive, and large-magnitude inputs so clamped_relu2
    # exercises zero/sparse, linear, and tanh-saturated regions.
    x = torch.zeros((4, k1), dtype=torch.float32)
    x[0] = torch.linspace(-20.0, 20.0, k1)
    x[1] = -torch.abs(torch.randn(k1)) * 5.0  # forces mostly zero activations
    x[2] = torch.abs(torch.randn(k1)) * 5.0
    x[3] = 0.0

    # Pack every 4-bit nibble 0x0..0xF deterministically across all bytes
    pattern = torch.tensor(
        [0x10325476, -1985229329, 0x08192A3B, 0x4C5D6E7F], dtype=torch.int32
    )
    w13 = pattern.repeat((k1 // 16) * (2 * n1) // 4).view(k1 // 16, 2 * n1).contiguous()
    w2 = pattern.repeat((n1 // 16) * (2 * k1) // 4).view(n1 // 16, 2 * k1).contiguous()
    s13 = torch.full((k1 // 32, n1), 127, dtype=torch.uint8)
    s2 = torch.full((n1 // 32, k1), 127, dtype=torch.uint8)

    y_ref = torch.empty((4, k1), dtype=torch.float32)
    y_f16 = torch.empty((4, k1), dtype=torch.float32)
    lib.cpu_moe_test_fused_chunk_v3(
        4, 1, 1, 0,
        x.data_ptr(), w13.data_ptr(), s13.data_ptr(),
        w2.data_ptr(), s2.data_ptr(), y_ref.data_ptr(),
        n1, k1, nt_beg, nt_end,
    )
    lib.cpu_moe_test_fused_chunk_v3(
        4, 1, 1, 1,
        x.data_ptr(), w13.data_ptr(), s13.data_ptr(),
        w2.data_ptr(), s2.data_ptr(), y_f16.data_ptr(),
        n1, k1, nt_beg, nt_end,
    )
    assert torch.equal(y_ref.view(torch.int32), y_f16.view(torch.int32))
