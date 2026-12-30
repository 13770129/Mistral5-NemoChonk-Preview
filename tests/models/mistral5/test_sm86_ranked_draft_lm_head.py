# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W9-2: ASCII-first ranked Tekken INT4 draft lm_head +
shared-Gumbel `vocab_id_map` coupling."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

TEKKEN_MODEL_DIR = Path("/models/NemoChonk-Nano-95B-A7B-Preview")


def test_build_tekken_ranked_vocab_ids_synthetic_and_edge_cases(tmp_path: Path):
    from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
        build_tekken_ranked_vocab_ids,
    )

    # Missing / non-json / corrupt / empty / vocab-size mismatch -> None.
    assert build_tekken_ranked_vocab_ids(tmp_path / "missing", 300, 512) is None
    bin_f = tmp_path / "tokenizer.model"
    bin_f.write_bytes(b"\x80\x81\x82")
    assert build_tekken_ranked_vocab_ids(bin_f, 300, 512) is None

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json")
    assert build_tekken_ranked_vocab_ids(bad_json, 300, 512) is None

    # Synthetic Tekken JSON with out-of-order ranks, duplicates, None token_str,
    # non-ASCII early ranks, and ASCII late ranks.
    shift = 16
    vocab_size = 512
    entries = []
    # Ranks 0..255 = mandatory bytes; 256..495 = mixed scripts in reverse order.
    for r in range(256):
        entries.append({"rank": r, "token_str": chr(r) if r < 128 else None})
    for r in reversed(range(256, 360)):
        entries.append({"rank": r, "token_str": "日本語"})
    for r in reversed(range(360, 440)):
        entries.append({"rank": r, "token_str": f"tok_{r}"})  # ASCII in upper half
    for r in range(440, 496):
        entries.append({"rank": r, "token_str": "café"})  # Latin
    entries.append({"rank": 360, "token_str": "dup"})  # duplicate rank

    tk_path = tmp_path / "tekken.json"
    tk_path.write_text(
        json.dumps(
            {
                "config": {
                    "default_vocab_size": vocab_size,
                    "default_num_special_tokens": shift,
                },
                "vocab": entries,
            }
        )
    )

    # Mismatched vocab_size -> None; n_rows >= vocab_size -> None.
    assert build_tekken_ranked_vocab_ids(tk_path, 360, 1024) is None
    assert build_tekken_ranked_vocab_ids(tk_path, vocab_size, vocab_size) is None

    # Select shift+256 (272) mandatory + 80 ASCII = 352 + 8 Latin = 360 rows.
    ids = build_tekken_ranked_vocab_ids(tmp_path, 360, vocab_size)
    assert ids is not None
    assert ids.shape == (360,)
    assert bool((ids[1:] > ids[:-1]).all())
    id_set = set(ids.tolist())
    # All 80 upper-half ASCII tokens (shift + 360 .. shift + 439) must be included!
    for r in range(360, 440):
        assert (shift + r) in id_set
    # Top 8 Latin tokens (lowest rank 440..447) included despite unsorted JSON.
    for r in range(440, 448):
        assert (shift + r) in id_set
    assert (shift + 256) not in id_set  # CJK displaced by ASCII + Latin


@pytest.mark.skipif(
    not (TEKKEN_MODEL_DIR / "tekken.json").is_file(),
    reason="NemoChonk tekken.json not present in container",
)
def test_build_tekken_ranked_vocab_ids_invariants():
    from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
        build_tekken_ranked_vocab_ids,
    )

    ids = build_tekken_ranked_vocab_ids(TEKKEN_MODEL_DIR, 131072, 262144)
    assert ids is not None
    assert ids.dtype == torch.int32
    assert ids.shape == (131072,)
    assert bool((ids[1:] > ids[:-1]).all())
    assert int(ids[0]) == 0
    assert int(ids[1255]) == 1255
    assert int(ids[-1]) < 262144
    assert int((ids >= 131072).sum().item()) > 50000


def test_quantize_bf16_to_int4_g128_row_indices_exact():
    from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
        dequantize_int4_g128,
        quantize_bf16_to_int4_g128,
    )

    torch.manual_seed(42)
    w = torch.randn(512, 256, dtype=torch.bfloat16)
    row_indices = torch.tensor([0, 3, 17, 128, 300, 511], dtype=torch.int32)
    q_sub = quantize_bf16_to_int4_g128(w, row_indices=row_indices, chunk_rows=4)
    q_ref = quantize_bf16_to_int4_g128(w[row_indices.long()], chunk_rows=4)

    assert q_sub.N == 6 and q_sub.K == 256
    assert q_sub.vocab_id_map is not None
    assert torch.equal(q_sub.vocab_id_map, row_indices)
    assert torch.equal(q_sub.qweight, q_ref.qweight)
    assert torch.equal(q_sub.scales, q_ref.scales)
    assert torch.equal(dequantize_int4_g128(q_sub), dequantize_int4_g128(q_ref))


def test_mtp_draft_vocab_id_map_lockstep():
    """`draft_vocab_id_map` and `_int4_draft_expected_n` must stay in lockstep
    so `compute_logits*` never slices a ranked weight without returning its map."""
    from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTP
    from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
        quantize_bf16_to_int4_g128,
    )

    w = torch.randn(64, 128, dtype=torch.bfloat16)
    idx = torch.tensor([0, 5, 10, 20, 40, 60], dtype=torch.int32)
    int4_ranked = quantize_bf16_to_int4_g128(w, row_indices=idx)

    dummy = object.__new__(Mistral5MTP)
    dummy.lm_head = SimpleNamespace(_draft_int4_weight=int4_ranked)
    dummy.logits_processor = SimpleNamespace(
        vocab_size=6, soft_cap=None, head_dtype=torch.bfloat16
    )

    # Exact match: both active.
    dummy.draft_vocab_cap = 6
    assert dummy._int4_draft_expected_n(int4_ranked) == 6
    assert dummy.draft_vocab_id_map is int4_ranked.vocab_id_map

    # expected_n < N: MUST reject both so ranked rows aren't silently unmapped!
    dummy.draft_vocab_cap = 4
    assert dummy._int4_draft_expected_n(int4_ranked) is None
    assert dummy.draft_vocab_id_map is None

    # expected_n > N: both None.
    dummy.draft_vocab_cap = 10
    assert dummy._int4_draft_expected_n(int4_ranked) is None
    assert dummy.draft_vocab_id_map is None

    # soft_cap != None: compute_logits still uses int4_w when expected_n == N,
    # so draft_vocab_id_map remains active in lockstep.
    dummy.draft_vocab_cap = 6
    dummy.logits_processor.soft_cap = 30.0
    assert dummy._int4_draft_expected_n(int4_ranked) == 6
    assert dummy.draft_vocab_id_map is int4_ranked.vocab_id_map


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gumbel_sample_vocab_id_map_matches_full_vocab_gumbel_stream():
    """Shared-Gumbel coupling proof across greedy, temp>0, min_p + ordered
    row_max, temp_scale, use_fp64, non-multiple BLOCK_SIZE tail, NaN/all-inf
    guard, and greedy tie-breaking."""
    from vllm.models.mistral.mistral5.nvidia.sm86_int4_lm_head import (
        encode_f32_to_ordered_i32,
    )
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    v_full = 16384
    # Non-multiple of BLOCK_SIZE (2048 / 1024) to exercise partial tail blocks!
    n_sub = 4099
    m = 5
    vocab_id_map = torch.sort(torch.randperm(v_full, device=device)[:n_sub]).values.to(
        torch.int32
    )
    sub_logits = torch.randn(m, n_sub, dtype=torch.bfloat16, device=device) * 2.0
    # Force an exact tie on row 4 (greedy) across two different blocks.
    sub_logits[4].fill_(-5.0)
    sub_logits[4, 17] = 7.5
    sub_logits[4, 3000] = 7.5

    full_logits = torch.full(
        (m, v_full), float("-inf"), dtype=torch.bfloat16, device=device
    )
    full_logits.scatter_(1, vocab_id_map.long().unsqueeze(0).expand(m, -1), sub_logits)

    idx_mapping = torch.arange(m, dtype=torch.int64, device=device)
    temps = torch.tensor([0.0, 0.7, 1.0, 1.2, 0.0], dtype=torch.float32, device=device)
    seeds = torch.tensor([11, 22, 33, 44, 55], dtype=torch.int64, device=device)
    pos = torch.tensor([5, 19, 1024, 99999, 7], dtype=torch.int64, device=device)
    min_p = torch.tensor([0.0, 0.05, 0.0, 0.1, 0.0], dtype=torch.float32, device=device)
    row_max_ord = encode_f32_to_ordered_i32(sub_logits.float().max(dim=-1).values)

    for use_fp64 in (False, True):
        for use_min_p in (False, True):
            for temp_scale in (1.0, 0.8):
                ref = gumbel_sample(
                    full_logits,
                    idx_mapping,
                    temps,
                    seeds,
                    pos,
                    apply_temperature=True,
                    is_drafting=False,
                    use_fp64=use_fp64,
                    min_p=min_p if use_min_p else None,
                    temp_scale=temp_scale,
                )
                got = gumbel_sample(
                    sub_logits,
                    idx_mapping,
                    temps,
                    seeds,
                    pos,
                    apply_temperature=True,
                    is_drafting=False,
                    use_fp64=use_fp64,
                    min_p=min_p if use_min_p else None,
                    temp_scale=temp_scale,
                    row_max=row_max_ord if use_min_p else None,
                    row_max_is_ordered=use_min_p,
                    vocab_id_map=vocab_id_map,
                )
                assert torch.equal(got, ref), (
                    f"Shared-Gumbel mismatch (fp64={use_fp64}, min_p={use_min_p}, "
                    f"scale={temp_scale}): {got.tolist()} vs {ref.tolist()}"
                )
                # Row 4 tie must pick the lower full-vocab ID (index 17).
                assert int(got[4]) == int(vocab_id_map[17])

    # Partial tail block with NaN must not trigger CUDA OOB IMA.
    nan_logits = torch.full(
        (1, n_sub), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_nan = gumbel_sample(
        nan_logits,
        idx_mapping[:1],
        temps[:1],
        seeds[:1],
        pos[:1],
        apply_temperature=True,
        is_drafting=False,
        vocab_id_map=vocab_id_map,
    )
    torch.accelerator.synchronize()
    assert out_nan.shape == (1,)
