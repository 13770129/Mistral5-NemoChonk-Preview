"""Bit-exact tests & microbench for W10-40 masked DF12 v3_2r kernels."""

from __future__ import annotations

import ctypes
import os

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.sm86_df12 import (
    _load_or_build_lib,
    compress_bf16_to_df12,
)

_ODD_MASK = int.from_bytes(
    (0xAAAAAAAA).to_bytes(4, "little"), "little", signed=True
)


def _make_masks(M: int, N: int, mode: str, dev: torch.device) -> torch.Tensor:
    mw = (N + 31) // 32
    masks = torch.zeros((M, mw), dtype=torch.int32, device=dev)
    if mode == "all_zero":
        return masks
    if mode == "all_open":
        masks.fill_(-1)
        return masks
    if mode == "even_only":
        masks.fill_(0x55555555)
        return masks
    if mode == "odd_only":
        masks.fill_(_ODD_MASK)
        return masks
    if mode == "mixed_pairs":
        for m in range(M):
            masks[m, ::3] = 0x55555555 if (m % 2 == 0) else _ODD_MASK
            masks[m, 1::3] = -1
        return masks
    p = 0.05 if mode == "sparse_5pct" else (0.95 if mode == "open_95pct" else 0.5)
    r = torch.rand((M, N), device=dev) < p
    pad = mw * 32 - N
    if pad > 0:
        r = torch.cat(
            [r, torch.zeros((M, pad), dtype=torch.bool, device=dev)], dim=1
        )
    r32 = r.view(M, mw, 32).to(torch.int64)
    bits = (1 << torch.arange(32, dtype=torch.int64, device=dev)).view(1, 1, 32)
    return (r32 * bits).sum(dim=-1).to(torch.int32).contiguous()


def _run_rowmax(
    lib: ctypes.CDLL,
    st: ctypes.c_void_p,
    x: torch.Tensor,
    df,
    mask_w: torch.Tensor,
    m2r_val: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    os.environ["VLLM_SM86_DF12_MASKED_2R"] = str(m2r_val)
    M, K = x.shape
    N = df.N
    out = torch.full((M, N), -99.0, dtype=torch.bfloat16, device=x.device)
    rmax = torch.full((M,), -2147483648, dtype=torch.int32, device=x.device)
    rc = lib.sm86_df12_gemv_rowmax_masked(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df.sm_u8.data_ptr()),
        ctypes.c_void_p(df.exp_nib.data_ptr()),
        ctypes.c_void_p(df.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(rmax.data_ptr()),
        ctypes.c_void_p(mask_w.data_ptr()),
        mask_w.shape[1],
        M,
        N,
        K,
        df.exp_base,
        st,
    )
    assert rc == 0, f"rowmax rc={rc}"
    return out, rmax


def _run_ze(
    lib: ctypes.CDLL,
    st: ctypes.c_void_p,
    x: torch.Tensor,
    df,
    mask_w: torch.Tensor,
    exp_idx: torch.Tensor,
    temps: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    vocab_off: int,
    m2r_val: int,
) -> torch.Tensor:
    os.environ["VLLM_SM86_DF12_MASKED_2R"] = str(m2r_val)
    M, K = x.shape
    N = df.N
    bkey = torch.zeros((M,), dtype=torch.uint64, device=x.device)
    rc = lib.sm86_df12_gemv_ze_argmax_masked(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(df.sm_u8.data_ptr()),
        ctypes.c_void_p(df.exp_nib.data_ptr()),
        ctypes.c_void_p(df.esc_row_ptr.data_ptr()),
        ctypes.c_void_p(df.esc_col_idx.data_ptr()),
        ctypes.c_void_p(df.esc_exp_u8.data_ptr()),
        ctypes.c_void_p(exp_idx.data_ptr()),
        ctypes.c_void_p(temps.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(pos.data_ptr()),
        ctypes.c_void_p(bkey.data_ptr()),
        ctypes.c_void_p(mask_w.data_ptr()),
        mask_w.shape[1],
        M,
        N,
        K,
        df.exp_base,
        vocab_off,
        st,
    )
    assert rc == 0, f"ze rc={rc}"
    return bkey


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("N,K", [(1537, 512), (65536, 512)])
def test_w10_40_masked_df12_2r_bit_exact(N: int, K: int) -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(1234)
    lib = _load_or_build_lib()
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    w = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.25
    # Force CSR escapes on even, odd, and tail rows.
    w[0, 17] = torch.tensor(1e-20, dtype=torch.bfloat16, device=dev)
    w[1, 33] = torch.tensor(1e20, dtype=torch.bfloat16, device=dev)
    w[N - 1, 5] = torch.tensor(1e-20, dtype=torch.bfloat16, device=dev)
    df = compress_bf16_to_df12(w)
    assert df.exp_base >= 0

    modes = (
        (
            "all_zero",
            "even_only",
            "odd_only",
            "mixed_pairs",
            "sparse_5pct",
            "open_95pct",
            "all_open",
        )
        if N == 1537
        else ("mixed_pairs", "open_95pct", "all_open")
    )
    prev = os.environ.get("VLLM_SM86_DF12_MASKED_2R")
    try:
        for M in (1, 2, 3, 4, 5, 7, 8, 9):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
            exp_idx = torch.arange(M, dtype=torch.int32, device=dev)
            temps = torch.tensor(
                [(0.0, 0.7, 1.0)[i % 3] for i in range(M)],
                dtype=torch.float32,
                device=dev,
            )
            seeds = torch.arange(100, 100 + M, dtype=torch.int64, device=dev)
            pos = torch.arange(10, 10 + M, dtype=torch.int32, device=dev)
            for mode in modes:
                mw = _make_masks(M, N, mode, dev)
                o0, r0 = _run_rowmax(lib, st, x, df, mw, 0)
                o1, r1 = _run_rowmax(lib, st, x, df, mw, 1)
                k0 = _run_ze(
                    lib, st, x, df, mw, exp_idx, temps, seeds, pos, 131072, 0
                )
                k1 = _run_ze(
                    lib, st, x, df, mw, exp_idx, temps, seeds, pos, 131072, 1
                )
                torch.accelerator.synchronize()
                assert torch.equal(o0, o1), f"rowmax out N={N} M={M} {mode}"
                assert torch.equal(r0, r1), f"rowmax max N={N} M={M} {mode}"
                assert torch.equal(k0, k1), f"ze key N={N} M={M} {mode}"
    finally:
        if prev is None:
            os.environ.pop("VLLM_SM86_DF12_MASKED_2R", None)
        else:
            os.environ["VLLM_SM86_DF12_MASKED_2R"] = prev
