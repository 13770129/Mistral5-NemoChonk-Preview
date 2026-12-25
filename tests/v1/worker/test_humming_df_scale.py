# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Round-trip tests for the DF2/DF4 scale slot packers."""

import os

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.humming_df_scale import (
    _W2_COL_IDX_OFFSET,
    _W2_INLINE_OFFSET,
    can_use_df_scale,
    enable_humming_df_scale,
    is_df_scale_enabled,
    pack_df2_w13_scale,
    pack_df4_w2_scale,
    unpack_slot,
)

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def test_df2_w13_roundtrip():
    torch.manual_seed(0)
    e = 16
    scale = torch.randint(0, 4, (e, 24, 4096), dtype=torch.uint8,
                          device=DEV)
    slot = pack_df2_w13_scale(scale)
    assert slot.shape == (e, 32768)
    rec = unpack_slot(slot, 2, 4096, 24)
    assert torch.equal(rec, scale)


def test_df4_w2_roundtrip_no_escape():
    torch.manual_seed(1)
    e = 16
    # DF2: per-column span <= 3 everywhere -> no escapes at all.
    scale = torch.randint(0, 4, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 32768)
    assert (slot[:, 0] & 3).sum().item() == 0
    rec = unpack_slot(slot, 2, 768, 128)
    assert torch.equal(rec, scale)


def test_df4_w2_roundtrip_with_escape():
    torch.manual_seed(2)
    e = 16
    scale = torch.randint(0, 4, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    # Force two experts to have 768 escaped columns (span > 3 in every
    # column) -> full-expert raw_ptr fallback (bit0).
    scale[3, 0, :] = torch.linspace(0, 200, 768,
                                     dtype=torch.uint8, device=DEV)
    scale[7, 5, :] = torch.linspace(0, 200, 768,
                                     dtype=torch.uint8, device=DEV)
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 32768)
    assert int(slot[3, 0]) == 1
    assert int(slot[7, 0]) == 1
    assert int(slot[0, 0]) == 0
    rec = unpack_slot(slot, 2, 768, 128)
    assert torch.equal(rec, scale)


def test_df4_w2_roundtrip_inline_escape():
    torch.manual_seed(4)
    e = 8
    scale = torch.randint(0, 4, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    # 5 scattered columns with span > 3 (each in its own 16-col group)
    # -> inline escape table (bit1), well below the 51-col threshold.
    for col in (0, 13, 100, 511, 767):
        scale[0, 0, col] = 250
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 32768)
    assert int(slot[0, 0]) == 2
    rec = unpack_slot(slot, 2, 768, 128)
    assert torch.equal(rec, scale)


def test_df4_w2_roundtrip_full_escape():
    torch.manual_seed(5)
    e = 4
    scale = torch.randint(0, 4, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    # 52 escaped columns > 51-col inline threshold -> full-expert raw_ptr.
    scale[1, 0, :52] = 200
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 32768)
    assert int(slot[1, 0]) == 1
    rec = unpack_slot(slot, 2, 768, 128)
    assert torch.equal(rec, scale)


def test_df4_w2_swar_parity():
    torch.manual_seed(6)
    e = 8
    scale = torch.randint(0, 4, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    scale[0, :, 14] = 220
    slot = pack_df4_w2_scale(scale)
    # Python mirror of the CUDA SWAR decode: 4B load per 16-col group,
    # 2-bit lanes in the same order as the device kernel.
    n, c = 768, 128
    rec = base = None
    base = slot[:, 16:16 + n].to(torch.int16)
    codes = slot[:, 16 + n:16 + n + c * (n // 4)].reshape(
        e, c, n // 4).to(torch.int16)
    nib = ((codes[..., None] >> (2 * torch.arange(
        4, device=DEV))) & 3)
    rec = nib.reshape(e, c, n // 16, 4, 4).transpose(
        -1, -2).reshape(e, c, n)
    out = (rec + base[:, None, :]).to(torch.uint8)
    col_idx = slot[:, _W2_COL_IDX_OFFSET:
                   _W2_COL_IDX_OFFSET + n]
    inline0 = _W2_INLINE_OFFSET
    for ei in range(e):
        if int(slot[ei, 0]) & 2:
            idx = col_idx[ei]
            for col in (idx != 255).nonzero(
                    as_tuple=False).flatten().tolist():
                o = int(idx[col])
                out[ei, :, col] = slot[
                    ei, inline0 + o * c:inline0 + (o + 1) * c]
    assert torch.equal(out, scale)
    assert torch.equal(out, unpack_slot(slot, 2, 768, 128))


def test_df2_pack_asserts_shape():
    with pytest.raises(AssertionError):
        pack_df2_w13_scale(torch.zeros(4, 4096, 24,
                                       dtype=torch.uint8,
                                       device=DEV))


def test_df4_pack_asserts_shape():
    with pytest.raises(AssertionError):
        pack_df4_w2_scale(torch.zeros(4, 768, 128,
                                       dtype=torch.uint8,
                                       device=DEV))


def test_df2_w13_rejects_span_gt_3():
    scale = torch.randint(0, 8, (2, 24, 4096),
                          dtype=torch.uint8, device=DEV)
    with pytest.raises(ValueError):
        pack_df2_w13_scale(scale)


def test_df2_w13_roundtrip_nonzero_base():
    torch.manual_seed(0)
    e = 16
    # Bases span 0..252, deltas 0..3, so values stay <= 255.
    base = torch.randint(0, 253, (e, 1, 1), dtype=torch.uint8,
                         device=DEV)
    delta = torch.randint(0, 4, (e, 24, 4096), dtype=torch.uint8,
                          device=DEV)
    scale = (base + delta).to(torch.uint8)
    # Expert 0: non-zero base 252 with deltas 0..3 across channels,
    # touching the 255 boundary while staying within the 2-bit span.
    scale[0, :, :] = (
        252 + (torch.arange(24, device=DEV)[:, None] % 4)
    ).to(torch.uint8)
    slot = pack_df2_w13_scale(scale)
    rec = unpack_slot(slot, 2, 4096, 24)
    assert torch.equal(rec, scale)


def test_df4_w2_roundtrip_no_escape_nonzero_base():
    torch.manual_seed(1)
    e = 16
    # Bases span 0..252, deltas 0..3 → values stay <= 255 with
    # per-column spans <= 3, so no escapes occur.
    base = torch.randint(0, 253, (e, 1, 1), dtype=torch.uint8,
                         device=DEV)
    delta = torch.randint(0, 4, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    scale = (base + delta).to(torch.uint8)
    # Expert 0: non-zero base 252 with deltas 0..3 across channels,
    # touching the 255 boundary while staying within the 2-bit span.
    scale[0, :, :] = (
        252 + (torch.arange(128, device=DEV)[:, None] % 4)
    ).to(torch.uint8)
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 32768)
    assert (slot[:, 0] & 3).sum().item() == 0
    rec = unpack_slot(slot, 2, 768, 128)
    assert torch.equal(rec, scale)


def test_empty_batch_packing():
    slot2 = pack_df2_w13_scale(
        torch.zeros(0, 24, 4096, dtype=torch.uint8, device=DEV))
    assert slot2.shape == (0, 32768)
    assert slot2.dtype == torch.uint8
    slot4 = pack_df4_w2_scale(
        torch.zeros(0, 128, 768, dtype=torch.uint8, device=DEV))
    assert slot4.shape == (0, 32768)
    assert slot4.dtype == torch.uint8
    # Caller-provided empty output slots are also accepted.
    out2 = torch.zeros(0, 32768, dtype=torch.uint8, device=DEV)
    out4 = torch.zeros(0, 32768, dtype=torch.uint8, device=DEV)
    assert pack_df2_w13_scale(
        torch.zeros(0, 24, 4096, dtype=torch.uint8, device=DEV),
        out_slot=out2) is out2
    assert pack_df4_w2_scale(
        torch.zeros(0, 128, 768, dtype=torch.uint8, device=DEV),
        out_slot=out4) is out4


def test_flag_off_inertness():
    saved = os.environ.get("VLLM_HUMMING_DF_SCALE")
    try:
        os.environ.pop("VLLM_HUMMING_DF_SCALE", None)
        assert not is_df_scale_enabled()
        os.environ["VLLM_HUMMING_DF_SCALE"] = "0"
        assert not is_df_scale_enabled()
        enable_humming_df_scale()  # no-op while disabled
        assert not is_df_scale_enabled()
    finally:
        if saved is None:
            os.environ.pop("VLLM_HUMMING_DF_SCALE", None)
        else:
            os.environ["VLLM_HUMMING_DF_SCALE"] = saved


def test_can_use_df_scale_shapes_and_types():
    ok13 = torch.zeros(2, 24, 4096, dtype=torch.uint8)
    ok2 = torch.zeros(2, 128, 768, dtype=torch.uint8)
    assert can_use_df_scale(ok13, ok2)
    assert not can_use_df_scale(
        torch.zeros(2, 23, 4096, dtype=torch.uint8), ok2)
    assert not can_use_df_scale(
        ok13, torch.zeros(2, 128, 769, dtype=torch.uint8))
    assert not can_use_df_scale(ok13, torch.zeros(128, 768))
    assert not can_use_df_scale(None, ok2)
    assert not can_use_df_scale(ok13, None)
    assert not can_use_df_scale("not-a-tensor", ok2)


def test_df4_w2_realdata_geometry_inline_escape():
    # Mirrors real Layer-12 w2 scale geometry ((128, 768), values ~120):
    # sparse per-row outliers must trigger inline escapes (flag 2) and the
    # slot must reconstruct the original tensor exactly (0.0 diff).
    torch.manual_seed(19)
    e = 1
    scale = 120 + torch.randint(0, 4, (e, 128, 768),
                                dtype=torch.uint8, device=DEV)
    for r, c in ((0, 10), (1, 100), (64, 400), (127, 767), (0, 11)):
        scale[0, r, c] = 254 if c == 767 else 250
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 32768)
    assert int(slot[0, 0]) == 2  # inline-escape mode (not full-escape)
    col_idx = slot[0, _W2_COL_IDX_OFFSET:_W2_COL_IDX_OFFSET + 768]
    escaped_cols = (col_idx != 255).nonzero(as_tuple=False).flatten().tolist()
    assert sorted(escaped_cols) == [10, 11, 100, 400, 767]
    rec = unpack_slot(slot, 2, 768, 128)
    assert torch.equal(rec, scale)


def test_df4_w2_real_geometry_escaped_columns_ge_16():
    # Regression for loader BUG2: escaped columns >= 16 must map through
    # n0 + lane (not n0&15 + lane). Uses the real Layer-12 geometry
    # (128,768) with escapes across multiple 16-column groups.
    torch.manual_seed(23)
    e = 1
    scale = 120 + torch.randint(0, 4, (e, 128, 768),
                                dtype=torch.uint8, device=DEV)
    forced_cols = [0, 15, 16, 17, 31, 32, 63, 64, 255, 256, 511, 512, 767]
    for c in forced_cols:
        scale[0, 0, c] = 250
        scale[0, 1, c] = 180
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 32768)
    assert int(slot[0, 0]) == 2
    col_idx = slot[0, _W2_COL_IDX_OFFSET:_W2_COL_IDX_OFFSET + 768]
    escaped_cols = (col_idx != 255).nonzero(as_tuple=False).flatten().tolist()
    assert escaped_cols == forced_cols
    rec = unpack_slot(slot, 2, 768, 128)
    assert torch.equal(rec, scale)
