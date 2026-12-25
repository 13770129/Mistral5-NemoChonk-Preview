# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Round-trip tests for the DF2/DF4 scale slot packers."""

import os

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.humming_df_scale import (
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
    scale = torch.randint(0, 40, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    # Force row spans <= 15 so no expert escapes.
    scale = (scale % 16).to(torch.uint8)
    slot = pack_df4_w2_scale(scale)
    assert slot.shape == (e, 65536)
    rec = unpack_slot(slot, 4, 768, 128)
    assert torch.equal(rec, scale)


def test_df4_w2_roundtrip_with_escape():
    torch.manual_seed(2)
    e = 16
    scale = torch.randint(0, 4, (e, 128, 768), dtype=torch.uint8,
                          device=DEV)
    # Force two experts to have a large-span row -> escape.
    scale[3, 0, :] = torch.linspace(0, 200, 768,
                                     dtype=torch.uint8, device=DEV)
    scale[7, 5, :] = torch.linspace(0, 200, 768,
                                     dtype=torch.uint8, device=DEV)
    slot = pack_df4_w2_scale(scale)
    assert int(slot[3, 0]) == 1
    assert int(slot[7, 0]) == 1
    assert int(slot[0, 0]) == 0
    rec = unpack_slot(slot, 4, 768, 128)
    assert torch.equal(rec, scale)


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
    # Bases span 0..240, deltas 0..15, so values stay <= 255.
    base = torch.randint(0, 241, (e, 1, 1), dtype=torch.uint8,
                         device=DEV)
    delta = (torch.randint(0, 40, (e, 128, 768),
                           dtype=torch.uint8, device=DEV) % 16)
    scale = (base + delta).to(torch.uint8)
    # Expert 0: non-zero base 240 with deltas 0..15 across channels,
    # spanning 240..255 but never escaping DF4's 4-bit delta range.
    scale[0, :, :] = (
        240 + (torch.arange(128, device=DEV)[:, None] % 16)
    ).to(torch.uint8)
    slot = pack_df4_w2_scale(scale)
    assert (slot[:, 0] & 1).sum().item() == 0
    rec = unpack_slot(slot, 4, 768, 128)
    assert torch.equal(rec, scale)


def test_empty_batch_packing():
    slot2 = pack_df2_w13_scale(
        torch.zeros(0, 24, 4096, dtype=torch.uint8, device=DEV))
    assert slot2.shape == (0, 32768)
    assert slot2.dtype == torch.uint8
    slot4 = pack_df4_w2_scale(
        torch.zeros(0, 128, 768, dtype=torch.uint8, device=DEV))
    assert slot4.shape == (0, 65536)
    assert slot4.dtype == torch.uint8
    # Caller-provided empty output slots are also accepted.
    out2 = torch.zeros(0, 32768, dtype=torch.uint8, device=DEV)
    out4 = torch.zeros(0, 65536, dtype=torch.uint8, device=DEV)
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
