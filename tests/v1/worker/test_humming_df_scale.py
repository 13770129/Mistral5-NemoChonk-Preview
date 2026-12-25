# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Round-trip tests for the DF2/DF4 scale slot packers."""

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.humming_df_scale import (
    pack_df2_w13_scale,
    pack_df4_w2_scale,
    unpack_slot,
)

DEV = torch.device("cuda:0")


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
