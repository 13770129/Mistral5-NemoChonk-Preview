# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-0 unit tests for W10-45 unscaled draft min_p & full-vocab INT4 cap."""

from __future__ import annotations

import math

import pytest
import torch

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w10_45_draft_min_p_uses_unscaled_temperature() -> None:
    """Verify temp_scale (VLLM_MTP_RHEO_ALPHA < 1) scales Gumbel temperature
    WITHOUT tightening the min_p survival threshold relative to target min_p."""
    dev = torch.device("cuda:0")
    vocab = 16384
    temp_val = 1.0
    min_p_val = 0.05  # ln(0.05) = -2.9957
    alpha_t = 0.8  # scaled thresh = 7.603, unscaled thresh = 7.004

    # Put token 0 at max=10.0, token 1 at 7.3 (strictly between unscaled thresh
    # 7.004 and over-tightened scaled thresh 7.603!), and all other tokens at
    # -100.0 so only {0, 1} can ever survive unscaled min_p.
    logits = torch.full((1, vocab), -100.0, dtype=torch.bfloat16, device=dev)
    logits[0, 0] = 10.0
    logits[0, 1] = 7.3

    idx_map = torch.zeros((1,), dtype=torch.int32, device=dev)
    temperature = torch.tensor([temp_val], dtype=torch.float32, device=dev)
    min_p = torch.tensor([min_p_val], dtype=torch.float32, device=dev)
    seeds = torch.tensor([12345], dtype=torch.int64, device=dev)

    assert 10.0 + temp_val * math.log(min_p_val) < 7.3
    assert 10.0 + (temp_val * alpha_t) * math.log(min_p_val) > 7.3

    hits_tok1 = 0
    for pos_i in range(256):
        pos = torch.tensor([pos_i], dtype=torch.int64, device=dev)
        out = gumbel_sample(
            logits,
            idx_map,
            temperature,
            seeds,
            pos,
            apply_temperature=True,
            is_drafting=False,
            min_p=min_p,
            temp_scale=alpha_t,
        )
        tok = int(out.item())
        assert tok in (0, 1)
        if tok == 1:
            hits_tok1 += 1

    # With unscaled min_p, token 1 survives with prob ~1/(1+exp(2.7/0.8)) ≈ 3.3%
    # (~8.5 expected hits in 256 trials; with the old bug, hits_tok1 == 0!).
    assert hits_tok1 >= 1, (
        "Token 1 was never sampled — draft min_p was still over-tightened by temp_scale"
    )

    # And a token strictly below unscaled thresh (6.5 < 7.004) must NEVER win.
    logits[0, 1] = 6.5
    for pos_i in range(64):
        pos = torch.tensor([pos_i], dtype=torch.int64, device=dev)
        out = gumbel_sample(
            logits,
            idx_map,
            temperature,
            seeds,
            pos,
            apply_temperature=True,
            is_drafting=False,
            min_p=min_p,
            temp_scale=alpha_t,
        )
        assert int(out.item()) == 0


def test_w10_45_int4_draft_expected_n_full_262k() -> None:
    """Verify full-vocab 262144 INT4 draft passes _int4_draft_expected_n."""
    from types import SimpleNamespace

    from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTP

    mtp = Mistral5MTP.__new__(Mistral5MTP)
    mtp.draft_vocab_cap = 0
    mtp.logits_processor = SimpleNamespace(vocab_size=262144)

    full_w = SimpleNamespace(N=262144, vocab_id_map=None)
    half_w = SimpleNamespace(N=131072, vocab_id_map=None)
    assert mtp._int4_draft_expected_n(full_w) == 262144
    assert mtp._int4_draft_expected_n(half_w) is None
