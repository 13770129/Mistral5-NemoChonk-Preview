# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Wave 10-3: scheduler-side dynamic wide suffix escalation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from vllm.config.compilation import CUDAGraphMode
from vllm.config.vllm import VllmConfig
from vllm.v1.core.sched.wide_suffix_probe import (
    WideSuffixProbe,
    get_dynamic_wide_suffix_base_k,
    is_dynamic_wide_suffix_enabled,
)
from vllm.v1.utils import ConstantList
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)


def _req(
    toks,
    num_out: int = 5,
    max_tokens: int = 256,
    is_prefill_chunk: bool = False,
    use_structured_output: bool = False,
    num_output_placeholders: int = 0,
):
    return SimpleNamespace(
        all_token_ids=toks,
        num_output_tokens=num_out,
        max_tokens=max_tokens,
        is_prefill_chunk=is_prefill_chunk,
        use_structured_output=use_structured_output,
        num_output_placeholders=num_output_placeholders,
    )


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_DYNAMIC_WIDE_SUFFIX", raising=False)
    assert not is_dynamic_wide_suffix_enabled()
    assert get_dynamic_wide_suffix_base_k() == 3
    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_SUFFIX", "1")
    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_SUFFIX_BASE_K", "4")
    assert is_dynamic_wide_suffix_enabled()
    assert get_dynamic_wide_suffix_base_k() == 4
    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_SUFFIX", "0")
    assert not is_dynamic_wide_suffix_enabled()


def test_escalates_on_exact_suffix_match_and_snaps_back():
    probe = WideSuffixProbe(base_k=3, min_match=4, window=1024)
    prompt = list(range(10, 30))
    reqs = {"r1": _req(ConstantList(prompt + [99, 10, 11, 12, 13]), num_out=5)}

    # Matches earlier 4-gram ending at pos=4 with 25-4=21 continuation tokens >= 4.
    assert probe.choose_spec_tokens({"r1": 4}, reqs, wide_k=7) == 7
    # Idempotent under AsyncScheduler 1-step lag (same token length called twice).
    assert probe.choose_spec_tokens({"r1": 8}, reqs, wide_k=7) == 7

    # Advance onto novel tokens not seen before -> snaps back to base_k=3!
    reqs["r1"].all_token_ids = ConstantList(
        prompt + [99, 10, 11, 12, 13, 501, 502, 503, 504]
    )
    reqs["r1"].num_output_tokens = 9
    assert probe.choose_spec_tokens({"r1": 8}, reqs, wide_k=7) == 3

    # Re-enter a repeated span [15, 16, 17, 18] -> escalates back to 7!
    reqs["r1"].all_token_ids = ConstantList(
        prompt + [99, 10, 11, 12, 13, 501, 502, 503, 504, 15, 16, 17, 18]
    )
    reqs["r1"].num_output_tokens = 13
    assert probe.choose_spec_tokens({"r1": 4}, reqs, wide_k=7) == 7


def test_guards_multireq_prefill_grammar_placeholders_and_truncation():
    probe = WideSuffixProbe(base_k=3, min_match=4, window=1024)
    toks = list(range(10, 30)) + [99, 10, 11, 12, 13]

    # Prefill chunk -> stays at base_k
    assert (
        probe.choose_spec_tokens(
            {"r1": 4}, {"r1": _req(toks, is_prefill_chunk=True)}, wide_k=7
        )
        == 3
    )
    # Zero output tokens (first step / prefill) -> stays at base_k
    assert (
        probe.choose_spec_tokens(
            {"r1": 25}, {"r1": _req(toks, num_out=0)}, wide_k=7
        )
        == 3
    )
    # Structured output -> stays at base_k
    assert (
        probe.choose_spec_tokens(
            {"r1": 4},
            {"r1": _req(toks, use_structured_output=True)},
            wide_k=7,
        )
        == 3
    )
    # Near max_tokens including AsyncScheduler placeholders -> stays at base_k
    assert (
        probe.choose_spec_tokens(
            {"r1": 4},
            {
                "r1": _req(
                    toks, num_out=249, max_tokens=256, num_output_placeholders=4
                )
            },
            wide_k=7,
        )
        == 3
    )
    # Multi-request batch (BS >= 2) -> stays at base_k
    assert (
        probe.choose_spec_tokens(
            {"r1": 4, "r2": 4},
            {"r1": _req(toks), "r2": _req(toks)},
            wide_k=7,
        )
        == 3
    )
    # Streaming session truncation (len shrinks below indexed_upto) re-indexes cleanly
    r_trunc = _req(list(toks))
    assert probe.choose_spec_tokens({"rt": 4}, {"rt": r_trunc}, wide_k=7) == 7
    r_trunc.all_token_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4]
    assert probe.choose_spec_tokens({"rt": 4}, {"rt": r_trunc}, wide_k=7) == 7


def test_min_match_gt_4_discard_window_and_rewindowing():
    probe = WideSuffixProbe(
        base_k=3, min_match=6, window=256, max_entries_per_req=256
    )
    toks4 = [1, 2, 10, 11, 12, 13, 20, 21, 22, 23, 24, 99, 98, 10, 11, 12, 13]
    assert probe.choose_spec_tokens({"r1": 4}, {"r1": _req(toks4)}, wide_k=7) == 3

    toks6 = [1, 2, 10, 11, 12, 13, 20, 21, 22, 23, 24, 1, 2, 10, 11, 12, 13]
    assert probe.choose_spec_tokens({"r2": 4}, {"r2": _req(toks6)}, wide_k=7) == 7

    probe.discard(["r1", "r2"])
    assert len(probe._reqs) == 0

    # Long prompt + long output triggers max_entries_per_req re-windowing cleanly
    long_toks = list(range(100_000)) + [99_900, 99_901, 99_902, 99_903, 99_904, 99_905]
    r_long = _req(long_toks)
    assert probe.choose_spec_tokens({"r_long": 4}, {"r_long": r_long}, wide_k=7) == 7
    assert len(probe._reqs["r_long"].index) <= 300
    r_long.all_token_ids = long_toks + list(range(200_000, 200_400)) + [
        200_300,
        200_301,
        200_302,
        200_303,
        200_304,
        200_305,
    ]
    assert probe.choose_spec_tokens({"r_long": 4}, {"r_long": r_long}, wide_k=7) == 7
    assert len(probe._reqs["r_long"].index) <= 300


def test_decode_cudagraph_query_lens_and_spec_depth_guard(monkeypatch):
    # Verify get_decode_cudagraph_query_lens includes {4: max_num_seqs, 8: 1}
    # when VLLM_DYNAMIC_WIDE_SUFFIX=1 with K=7, base_k=3, DP=1.
    dummy_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        parallel_config=SimpleNamespace(data_parallel_size=1),
        speculative_config=SimpleNamespace(
            uses_dynamic_speculative_decoding=lambda: False
        ),
        num_speculative_tokens=7,
    )
    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_SUFFIX", "0")
    assert VllmConfig.get_decode_cudagraph_query_lens(dummy_cfg, 8) == {8: 4}

    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_SUFFIX", "1")
    monkeypatch.setenv("VLLM_DYNAMIC_WIDE_SUFFIX_BASE_K", "3")
    assert VllmConfig.get_decode_cudagraph_query_lens(dummy_cfg, 8) == {4: 4, 8: 1}

    # DP > 1 stays disabled
    dummy_cfg.parallel_config.data_parallel_size = 2
    assert VllmConfig.get_decode_cudagraph_query_lens(dummy_cfg, 8) == {8: 4}

    # Verify SpeculatorCudaGraphManager.specialize_spec_tokens rejects mismatched
    # single-width captured FULL graph depths.
    mgr = SpeculatorCudaGraphManager.__new__(SpeculatorCudaGraphManager)
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
    )
    mgr.graphs = {desc: object()}
    mgr._captured_spec_steps = 3
    assert mgr.specialize_spec_tokens(desc, 3) == desc
    assert mgr.specialize_spec_tokens(desc, 2) == replace(
        desc, cg_mode=CUDAGraphMode.NONE
    )
    assert mgr.specialize_spec_tokens(desc, 7) == replace(
        desc, cg_mode=CUDAGraphMode.NONE
    )
