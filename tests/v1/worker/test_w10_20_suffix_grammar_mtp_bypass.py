# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for W10-20: Zero-sync conditional CUDA-graph suffix & grammar MTP bypass."""

from __future__ import annotations

import pytest
import torch

from vllm.triton_utils import triton
from vllm.v1.worker.gpu.cudagraph_utils import capture_if_body
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import (
    MTPSpeculator,
    _merge_suffix_drafts_inplace_kernel,
    _set_suffix_mtp_bypass_preds_kernel,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
    _set_unified_const_preds_kernel,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


@requires_cuda
@pytest.mark.parametrize("num_reqs", [0, 1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("threshold", [4, 6])
@pytest.mark.parametrize("min_valid", [2, 3])
def test_suffix_mtp_bypass_preds_kernel_exact(
    num_reqs: int, threshold: int, min_valid: int
):
    device = torch.device("cuda:0")
    cap = max(16, num_reqs + 2)
    run_full = torch.zeros((), dtype=torch.bool, device=device)
    run_kv = torch.zeros((), dtype=torch.bool, device=device)
    block_r = triton.next_power_of_2(max(1, num_reqs))

    # Case 1: all active reqs covered, trailing inactive slots have 0 (must be ignored).
    ml = torch.zeros(cap, dtype=torch.int32, device=device)
    nv = torch.zeros(cap, dtype=torch.int32, device=device)
    if num_reqs > 0:
        ml[:num_reqs] = threshold
        nv[:num_reqs] = min_valid
    _set_suffix_mtp_bypass_preds_kernel[(1,)](
        ml, nv, run_full, run_kv, num_reqs, threshold, min_valid, BLOCK_R=block_r
    )
    expect_bypass = num_reqs > 0
    assert bool(run_kv.item()) is expect_bypass
    assert bool(run_full.item()) is (not expect_bypass)

    if num_reqs == 0:
        return

    # Case 2: single req drops below threshold -> full branch must run.
    for bad_idx in (0, num_reqs - 1):
        ml[:num_reqs] = threshold + 2
        nv[:num_reqs] = min_valid + 4
        ml[bad_idx] = threshold - 1
        _set_suffix_mtp_bypass_preds_kernel[(1,)](
            ml,
            nv,
            run_full,
            run_kv,
            num_reqs,
            threshold,
            min_valid,
            BLOCK_R=block_r,
        )
        assert bool(run_full.item()) is True
        assert bool(run_kv.item()) is False

    # Case 3: single req drops below min_valid -> full branch must run.
    for bad_idx in (0, num_reqs - 1):
        ml[:num_reqs] = threshold + 5
        nv[:num_reqs] = min_valid + 2
        nv[bad_idx] = min_valid - 1
        _set_suffix_mtp_bypass_preds_kernel[(1,)](
            ml,
            nv,
            run_full,
            run_kv,
            num_reqs,
            threshold,
            min_valid,
            BLOCK_R=block_r,
        )
        assert bool(run_full.item()) is True
        assert bool(run_kv.item()) is False


@requires_cuda
def test_unified_const_preds_kernel():
    device = torch.device("cuda:0")
    run_full = torch.zeros((), dtype=torch.bool, device=device)
    run_kv = torch.zeros((), dtype=torch.bool, device=device)

    _set_unified_const_preds_kernel[(1,)](run_full, run_kv, RUN_FULL=True)
    assert bool(run_full.item()) is True
    assert bool(run_kv.item()) is False

    _set_unified_const_preds_kernel[(1,)](run_full, run_kv, RUN_FULL=False)
    assert bool(run_full.item()) is False
    assert bool(run_kv.item()) is True


@requires_cuda
@pytest.mark.parametrize("num_reqs,n_total,n_mtp", [(1, 3, 3), (1, 7, 3), (4, 3, 3)])
def test_capture_if_body_dual_branch_bitexact_with_suffix_merge(
    num_reqs: int, n_total: int, n_mtp: int
):
    if not hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node"):
        pytest.skip("PyTorch CUDAGraph.begin_capture_to_if_node unavailable")

    device = torch.device("cuda:0")
    threshold = 4
    run_full = torch.ones((), dtype=torch.bool, device=device)
    run_kv = torch.zeros((), dtype=torch.bool, device=device)

    # Counters verify which branch actually executed on GPU!
    full_count = torch.zeros((), dtype=torch.int32, device=device)
    kv_count = torch.zeros((), dtype=torch.int32, device=device)
    kv_cache = torch.zeros((num_reqs, 4), dtype=torch.float32, device=device)
    step_val = torch.tensor(1.0, dtype=torch.float32, device=device)

    # MTP draft tokens output buffer and mock MTP tokens (distinct from suffix).
    mtp_mock = torch.arange(
        100, 100 + num_reqs * n_mtp, dtype=torch.int64, device=device
    ).view(num_reqs, n_mtp)
    draft_tokens = torch.zeros((num_reqs, n_total), dtype=torch.int64, device=device)
    ref_drafts = torch.zeros((num_reqs, n_total), dtype=torch.int64, device=device)

    suffix_drafts = torch.arange(
        500, 500 + num_reqs * n_total, dtype=torch.int64, device=device
    ).view(num_reqs, n_total)
    match_lens = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    num_valid = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    use_suffix = torch.zeros(num_reqs, dtype=torch.bool, device=device)
    use_suffix_ref = torch.zeros(num_reqs, dtype=torch.bool, device=device)

    def full_branch():
        kv_cache.add_(step_val)
        draft_tokens[:, :n_mtp].copy_(mtp_mock)
        full_count.add_(1)

    def kv_only_branch():
        kv_cache.add_(step_val)
        draft_tokens[:, :n_mtp].zero_()
        kv_count.add_(1)

    # Warmup on side stream before CUDA graph capture.
    cap_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(cap_stream):
        kv_only_branch()
        full_branch()
        _set_suffix_mtp_bypass_preds_kernel[(1,)](
            match_lens,
            num_valid,
            run_full,
            run_kv,
            num_reqs,
            threshold,
            n_mtp,
            BLOCK_R=triton.next_power_of_2(num_reqs),
        )
    cap_stream.synchronize()
    full_count.zero_()
    kv_count.zero_()
    kv_cache.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        with capture_if_body(run_full):
            full_branch()
        with capture_if_body(run_kv):
            kv_only_branch()

    scenarios = [
        # (match_lens_list, num_valid_list, expect_kv_only)
        ([4] * num_reqs, [n_mtp] * num_reqs, True),
        ([8] * num_reqs, [n_total] * num_reqs, True),
        ([3] + [8] * (num_reqs - 1), [n_total] * num_reqs, False),
        ([8] * num_reqs, [n_mtp - 1] + [n_total] * (num_reqs - 1), False),
        ([0] * num_reqs, [0] * num_reqs, False),
    ]
    exp_full = 0
    exp_kv = 0
    for step_idx, (ml_list, nv_list, expect_kv_only) in enumerate(scenarios, start=1):
        match_lens.copy_(torch.tensor(ml_list, dtype=torch.int32, device=device))
        num_valid.copy_(torch.tensor(nv_list, dtype=torch.int32, device=device))
        # Seed dirty values to ensure graph + merge completely overwrite output.
        draft_tokens.fill_(9999)
        ref_drafts.fill_(9999)

        _set_suffix_mtp_bypass_preds_kernel[(1,)](
            match_lens,
            num_valid,
            run_full,
            run_kv,
            num_reqs,
            threshold,
            n_mtp,
            BLOCK_R=triton.next_power_of_2(num_reqs),
        )
        graph.replay()
        if n_mtp < n_total:
            draft_tokens[:, n_mtp:n_total] = 0
        _merge_suffix_drafts_inplace_kernel[(num_reqs,)](
            draft_tokens,
            draft_tokens.stride(0),
            suffix_drafts,
            suffix_drafts.stride(0),
            match_lens,
            num_valid,
            use_suffix,
            None,
            threshold,
            n_total,
        )

        # Reference: always run full MTP + suffix merge.
        ref_drafts[:, :n_mtp].copy_(mtp_mock)
        if n_mtp < n_total:
            ref_drafts[:, n_mtp:n_total] = 0
        _merge_suffix_drafts_inplace_kernel[(num_reqs,)](
            ref_drafts,
            ref_drafts.stride(0),
            suffix_drafts,
            suffix_drafts.stride(0),
            match_lens,
            num_valid,
            use_suffix_ref,
            None,
            threshold,
            n_total,
        )

        torch.accelerator.synchronize()
        assert torch.equal(draft_tokens, ref_drafts), (
            f"Bit-exact mismatch on scenario {step_idx}: "
            f"{draft_tokens.tolist()} vs {ref_drafts.tolist()}"
        )
        if expect_kv_only:
            exp_kv += 1
        else:
            exp_full += 1
        assert int(full_count.item()) == exp_full
        assert int(kv_count.item()) == exp_kv
        # KV cache updated identically on every step regardless of branch!
        assert torch.all(kv_cache == float(step_idx))

    # Grammar-forced bypass (num_speculative_tokens == 0 -> RUN_FULL=False).
    _set_unified_const_preds_kernel[(1,)](run_full, run_kv, RUN_FULL=False)
    graph.replay()
    torch.accelerator.synchronize()
    assert int(kv_count.item()) == exp_kv + 1
    assert int(full_count.item()) == exp_full
    assert torch.all(kv_cache == float(len(scenarios) + 1))


def test_mtp_wants_conditional_env_gates(monkeypatch: pytest.MonkeyPatch):
    dummy = MTPSpeculator.__new__(MTPSpeculator)
    dummy._suffix_mtp_bypass_enabled = True
    dummy.suffix_speculator = object()
    # Both off -> False
    monkeypatch.setenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", "0")
    dummy._suffix_mtp_bypass_enabled = False
    assert dummy._wants_unified_conditional_kv_only() is False

    # Grammar on, suffix off -> True
    monkeypatch.setenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", "1")
    assert dummy._wants_unified_conditional_kv_only() is True

    # Grammar off, suffix on + suffix_speculator present -> True
    monkeypatch.setenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", "0")
    dummy._suffix_mtp_bypass_enabled = True
    assert dummy._wants_unified_conditional_kv_only() is True

    # Grammar off, suffix on, but no suffix_speculator -> False
    dummy.suffix_speculator = None
    assert dummy._wants_unified_conditional_kv_only() is False

    # TargetDependentARSpeculator base respects VLLM_GRAMMAR_FORCED_MTP_BYPASS
    assert (
        TargetDependentARSpeculator._wants_unified_conditional_kv_only(dummy)
        is False
    )
    monkeypatch.setenv("VLLM_GRAMMAR_FORCED_MTP_BYPASS", "1")
    assert (
        TargetDependentARSpeculator._wants_unified_conditional_kv_only(dummy)
        is True
    )
