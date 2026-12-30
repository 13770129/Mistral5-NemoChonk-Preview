# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only bit-exactness tests for W9-4: AVX2 adaptive sparsity-gated Phase B
(w2) in humming_cpu_moe_avx2.cpp for M=1..4."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest


def _build_avx2_so(tmp_path: Path) -> ctypes.CDLL:
    repo = Path(__file__).resolve().parents[4]
    src_dir = repo / "vllm/models/mistral/mistral5/nvidia"
    cpp_src = src_dir / "humming_cpu_moe_avx2.cpp"
    so_path = tmp_path / "libhumming_avx2_test.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{src_dir}",
            str(cpp_src),
            "-lpthread",
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.cpu_moe_test_fused_chunk.argtypes = [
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
    lib.cpu_moe_test_fused_chunk.restype = None
    return lib


@pytest.fixture(scope="module")
def avx2_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    return _build_avx2_so(tmp_path_factory.mktemp("avx2_w94"))


_MODE_SEEDS = {
    "all_zero": 1,
    "sparse": 2,
    "half": 3,
    "dense": 4,
    "mixed_zero_row": 5,
}


@pytest.mark.parametrize("m_pad", [1, 2, 3, 4, 8])
@pytest.mark.parametrize(
    "mode", ["all_zero", "sparse", "half", "dense", "mixed_zero_row"]
)
@pytest.mark.parametrize("chunk", [(0, 16), (3, 11)])
def test_avx2_sparse_w2_bit_exact(
    avx2_lib: ctypes.CDLL, m_pad: int, mode: str, chunk: tuple[int, int]
):
    """Adaptive AVX2 m32 sparse Phase B must match true dense Phase B
    bit-for-bit (0 ULP, identical IEEE-754 bit patterns) across all M
    (including M == 1 with NB = 16), sparsity regimes, and chunk slices."""
    lib = avx2_lib
    n1, k1 = 1024, 256
    rng = np.random.default_rng(1000 + m_pad * 17 + _MODE_SEEDS[mode] * 97)

    w13 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(k1 // 16, 2 * n1), dtype=np.int32
    )
    s13 = rng.integers(120, 130, size=(k1 // 32, n1), dtype=np.uint8)
    w2 = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(n1 // 16, 2 * k1), dtype=np.int32
    )
    s2 = rng.integers(120, 130, size=(n1 // 32, k1), dtype=np.uint8)

    if mode == "all_zero":
        x = np.zeros((m_pad, k1), dtype=np.float32)
    elif mode == "sparse":
        # Positive-biased w13 nibbles + negative-shifted x yields ~85-95%
        # ReLU^2 zeros across all M rows, heavily exercising ActiveQuad.
        w13 = (w13 & np.int32(0x77777777)).astype(np.int32)
        x = rng.normal(-0.025, 0.04, size=(m_pad, k1)).astype(np.float32)
    elif mode == "half":
        x = rng.normal(0.0, 0.06, size=(m_pad, k1)).astype(np.float32)
    elif mode == "dense":
        # Positive scales + aligned weights activate >20/32 lanes -> dense path.
        w13.fill(0x77777777)
        x = np.full((m_pad, k1), 0.15, dtype=np.float32)
    else:
        x = rng.normal(0.0, 0.06, size=(m_pad, k1)).astype(np.float32)
        if m_pad > 1:
            x[1:] = 0.0

    y_ref = np.full((m_pad, k1), -999.0, dtype=np.float32)
    y_opt = np.full((m_pad, k1), -999.0, dtype=np.float32)
    nt_beg, nt_end = chunk

    lib.cpu_moe_test_fused_chunk(
        m_pad, 0,
        x.ctypes.data, w13.ctypes.data, s13.ctypes.data,
        w2.ctypes.data, s2.ctypes.data, y_ref.ctypes.data,
        n1, k1, nt_beg, nt_end,
    )
    lib.cpu_moe_test_fused_chunk(
        m_pad, 1,
        x.ctypes.data, w13.ctypes.data, s13.ctypes.data,
        w2.ctypes.data, s2.ctypes.data, y_opt.ctypes.data,
        n1, k1, nt_beg, nt_end,
    )

    assert np.array_equal(y_opt.view(np.int32), y_ref.view(np.int32)), (
        f"Bit mismatch for m_pad={m_pad}, mode={mode}, chunk={chunk}: "
        f"max_abs={np.max(np.abs(y_opt - y_ref))}"
    )
