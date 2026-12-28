# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for W7-4 upstream Mistral5 fixes & lossless cleanup."""

from __future__ import annotations

import types

import torch
from torch import nn

from vllm.models.mistral.mistral_large5.nvidia.loop_core import (
    LoopCoreConfig,
    Mistral5LoopCoreController,
)
from vllm.models.mistral.mistral_large5.nvidia.mtp import MistralLarge5MTPDecoderLayer
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    SparseMQAMetadata,
    SparseMQAMetadataBuilder,
)


def test_mtp_shortcut_reads_pre_attention_residual_under_inplace_norm() -> None:
    """Upstream #75718: post_attention_layernorm mutating residual in place must
    NOT corrupt shortcut_in passed to MistralLatentMoE."""
    layer = object.__new__(MistralLarge5MTPDecoderLayer)
    nn.Module.__init__(layer)
    layer.has_shortcut = True

    seen_shortcut: list[torch.Tensor] = []

    def _input_ln(x, r=None):
        return x, r

    def _self_attn(x):
        return torch.full_like(x, 10.0)

    def _post_attn_ln(attn_out, residual):
        # Mutate residual in place (as vLLM's fused_add_rms_norm does on CUDA).
        residual.add_(attn_out)
        return residual * 0.5, residual

    from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE

    class _SubLatentMoE(MistralLatentMoE):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.shortcut_norm = lambda t: t.clone()

        def forward(self, normed_ffn, routed_in, down_in):
            seen_shortcut.append(routed_in.clone())
            return routed_in, normed_ffn

    layer.input_layernorm = _input_ln
    layer.self_attn = _self_attn
    layer.post_attention_layernorm = _post_attn_ln
    layer.mlp = _SubLatentMoE()

    hidden = torch.ones((2, 8), dtype=torch.float32)
    residual = torch.full((2, 8), 3.0, dtype=torch.float32)
    ffn_out, out_res = layer.forward(hidden, residual)

    # Residual was updated in place to 3 + 10 = 13, but shortcut saw pre-attn 3!
    assert torch.allclose(out_res, torch.full((2, 8), 13.0))
    assert len(seen_shortcut) == 1
    assert torch.allclose(seen_shortcut[0], torch.full((2, 8), 3.0))
    assert torch.allclose(ffn_out, torch.full((2, 8), 3.0 + 6.5))


def test_loop_core_sets_layer_pass2_flag_for_freeweights_guard(
    monkeypatch,
) -> None:
    """_set_pass2_flags sets and clears layer._loop_pass2_active cleanly (even
    on exception), and MistralLarge5DecoderLayer skips apply_freeweights on
    Pass 2 while still applying it on Pass 1."""
    from vllm.models.mistral.mistral_large5.nvidia import model as ml5_model

    fw_calls: list[bool] = []

    def _spy_fw(update, basis, strength, mode, strength_buf=None):
        fw_calls.append(True)
        return update

    monkeypatch.setattr(ml5_model, "apply_freeweights", _spy_fw)

    layer = object.__new__(ml5_model.MistralLarge5DecoderLayer)
    nn.Module.__init__(layer)
    layer._fw_basis = torch.ones((3, 4), dtype=torch.float32)
    layer._fw_strength = 1.0
    layer._fw_mode = "project"
    layer._fw_strength_buf = None
    layer.fuse_wide_ar = False
    layer.routed_moe_overlap = None
    layer.mlp = None
    layer.next_wide_reads = None
    layer.self_attn = lambda linear_input, normed_hidden_states=None: linear_input

    class _Conn:
        def write(self, streams, update):
            return streams + update

    layer.attention_wide_residual = _Conn()
    x = torch.ones((2, 4), dtype=torch.float32)
    pos = torch.arange(2)

    # Pass 1: apply_freeweights MUST run
    layer._loop_pass2_active = False
    layer.forward(pos, x, block_input=((x, x),))
    assert len(fw_calls) == 1

    # Pass 2: apply_freeweights MUST be skipped
    layers = nn.ModuleList([layer])
    cfg = LoopCoreConfig(enabled=True, start_layer=0, end_layer=1, midpoint_layer=0)
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=4, num_residual_streams=1)
    ctrl._set_pass2_flags(layers, True)
    assert getattr(layer, "_loop_pass2_active", False) is True
    layer.forward(pos, x, block_input=((x, x),))
    assert len(fw_calls) == 1
    ctrl._set_pass2_flags(layers, False)
    assert getattr(layer, "_loop_pass2_active", True) is False


def test_sparse_mqa_update_draft_decode_metadata_calls_device_refresh(
    monkeypatch,
) -> None:
    """PR #38: update_draft_decode_metadata refreshes token_to_req from device
    query_start_loc with num_mapped_tokens=None, and skips when None."""
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as smqa

    calls: list[tuple] = []

    def _fake_compute(qsl, out, num_mapped_tokens, num_tokens):
        calls.append((qsl, out, num_mapped_tokens, num_tokens))
        return out[:num_tokens]

    monkeypatch.setattr(smqa, "compute_token_to_req_indices", _fake_compute)

    builder = object.__new__(SparseMQAMetadataBuilder)
    qsl = torch.arange(5, dtype=torch.int32)
    t2r = torch.zeros(4, dtype=torch.int32)
    meta = SparseMQAMetadata(
        num_actual_tokens=4,
        block_table=torch.zeros((4, 1), dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int32),
        token_to_req=t2r,
        query_start_loc=qsl,
    )
    builder.update_draft_decode_metadata(meta)
    assert len(calls) == 1
    assert calls[0][2] is None and calls[0][3] == 4

    meta_none = SparseMQAMetadata(
        num_actual_tokens=4,
        block_table=meta.block_table,
        slot_mapping=meta.slot_mapping,
        token_to_req=t2r,
        query_start_loc=None,
    )
    builder.update_draft_decode_metadata(meta_none)
    assert len(calls) == 1


def test_mistral_parser_skips_grammar_for_plain_text_without_tools(
    monkeypatch,
) -> None:
    """PR #37: plain text request without tools returns before grammar_factory."""
    from vllm.parser import mistral as mistral_parser

    monkeypatch.setattr(mistral_parser, "is_mistral_tokenizer", lambda _t: True)
    parser = object.__new__(mistral_parser.MistralParser)
    called = False

    class _BoomTokenizer:
        supports_grammar = True

        @property
        def grammar_factory(self):
            nonlocal called
            called = True
            raise AssertionError("grammar_factory must not be accessed for plain text")

    parser.model_tokenizer = _BoomTokenizer()

    for rf in (
        None,
        types.SimpleNamespace(
            type="text", model_dump=lambda **_kw: {"type": "text"}
        ),
    ):
        req = types.SimpleNamespace(
            _grammar_from_parser=False,
            tools=None,
            tool_choice="none",
            response_format=rf,
            structured_outputs=None,
        )
        out = parser.adjust_request(req)
        assert out is req
        assert out.response_format is None
        assert not called
