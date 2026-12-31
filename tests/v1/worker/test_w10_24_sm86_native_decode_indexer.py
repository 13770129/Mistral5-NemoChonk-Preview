# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for W10-24: Unlock SM86 native packed FP8 decode indexer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer_metadata import (
    AmpereIndexerMetadataBuilder,
)
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla import indexer as indexer_mod
from vllm.v1.attention.backends.utils import split_decodes_and_prefills


def _make_cfg(*, num_spec: int = 7, adaptive: bool = False):
    return SimpleNamespace(
        num_speculative_tokens=num_spec,
        speculative_config=SimpleNamespace(enable_adaptive_verification=adaptive),
        model_config=SimpleNamespace(architectures=["Mistral5ForCausalLM"]),
    )


class TestSM86NativeDecodeGating:
    @pytest.mark.parametrize("has_dg", [True, False])
    def test_sm86_enables_native_decode_with_or_without_deep_gemm(
        self, monkeypatch, has_dg
    ):
        monkeypatch.delenv("VLLM_SM86_INDEXER_NATIVE_DECODE", raising=False)
        monkeypatch.setattr(indexer_mod.current_platform, "is_cuda", lambda: True)
        monkeypatch.setattr(indexer_mod.current_platform, "is_xpu", lambda: False)
        monkeypatch.setattr(indexer_mod.current_platform, "is_rocm", lambda: False)
        monkeypatch.setattr(indexer_mod, "has_deep_gemm", lambda: has_dg)
        monkeypatch.setattr(
            indexer_mod.current_platform,
            "has_device_capability",
            lambda cap: False,  # SM86 < (8, 9)
        )
        monkeypatch.setattr(
            indexer_mod.current_platform,
            "is_device_capability_family",
            lambda fam: fam == 80,
        )

        assert indexer_mod._supports_native_decode(1) is True
        assert indexer_mod._supports_native_decode(4) is True
        assert indexer_mod._supports_native_decode(8) is True
        assert indexer_mod._supports_native_decode(16) is True
        assert indexer_mod._supports_native_decode(17) is False

        cfg = _make_cfg(num_spec=7, adaptive=False)
        assert indexer_mod._use_flattening(cfg) is False
        assert (
            indexer_mod.DeepseekV32IndexerMetadataBuilder.get_cudagraph_support(
                cfg, None
            )
            == AttentionCGSupport.UNIFORM_BATCH
        )
        # AmpereIndexerMetadataBuilder (DeepSeek-V4.1) keeps ALWAYS support.
        assert (
            AmpereIndexerMetadataBuilder.get_cudagraph_support(cfg, None)
            == AttentionCGSupport.ALWAYS
        )

        # Adaptive verification still forces flattening & ALWAYS support.
        cfg_adapt = _make_cfg(num_spec=7, adaptive=True)
        assert indexer_mod._use_flattening(cfg_adapt) is True
        assert (
            indexer_mod.DeepseekV32IndexerMetadataBuilder.get_cudagraph_support(
                cfg_adapt, None
            )
            == AttentionCGSupport.ALWAYS
        )

    def test_sm86_env_zero_restores_flattening(self, monkeypatch):
        monkeypatch.setenv("VLLM_SM86_INDEXER_NATIVE_DECODE", "0")
        monkeypatch.setattr(indexer_mod.current_platform, "is_cuda", lambda: True)
        monkeypatch.setattr(indexer_mod.current_platform, "is_xpu", lambda: False)
        monkeypatch.setattr(indexer_mod.current_platform, "is_rocm", lambda: False)
        monkeypatch.setattr(indexer_mod, "has_deep_gemm", lambda: True)
        monkeypatch.setattr(
            indexer_mod.current_platform,
            "has_device_capability",
            lambda cap: False,
        )
        monkeypatch.setattr(
            indexer_mod.current_platform,
            "is_device_capability_family",
            lambda fam: fam == 80,
        )

        assert indexer_mod._supports_native_decode(2) is True
        assert indexer_mod._supports_native_decode(4) is False
        assert indexer_mod._supports_native_decode(8) is False
        assert indexer_mod._use_flattening(_make_cfg(num_spec=7)) is True

    @pytest.mark.parametrize("family,ge89", [(70, False), (80, True), (90, True)])
    def test_non_sm80_86_architectures_unchanged(self, monkeypatch, family, ge89):
        monkeypatch.delenv("VLLM_SM86_INDEXER_NATIVE_DECODE", raising=False)
        monkeypatch.setattr(indexer_mod.current_platform, "is_cuda", lambda: True)
        monkeypatch.setattr(indexer_mod.current_platform, "is_xpu", lambda: False)
        monkeypatch.setattr(indexer_mod.current_platform, "is_rocm", lambda: False)
        monkeypatch.setattr(indexer_mod, "has_deep_gemm", lambda: False)
        monkeypatch.setattr(
            indexer_mod.current_platform,
            "has_device_capability",
            lambda cap: ge89,
        )
        monkeypatch.setattr(
            indexer_mod.current_platform,
            "is_device_capability_family",
            lambda fam: fam == family,
        )

        assert indexer_mod._supports_sm86_native_decode(4) is False
        assert indexer_mod._supports_native_decode(4) is False
        assert indexer_mod._supports_native_decode(8) is False

    def test_padded_uniform_and_heterogeneous_splits(self):
        # Padded uniform [4, 0] and [4, 4, 4, 0] stay all-decode for FULL CG.
        for qsl, n_reqs, n_toks in [([0, 4, 4], 2, 4), ([0, 4, 8, 12, 12], 4, 12)]:
            cam = SimpleNamespace(
                max_query_len=4,
                num_reqs=n_reqs,
                num_actual_tokens=n_toks,
                query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32),
                is_prefilling=None,
            )
            nd, npf, ndt, npt = split_decodes_and_prefills(
                cam, decode_threshold=8, require_uniform=True
            )
            assert (nd, npf, ndt, npt) == (n_reqs, 0, n_toks, 0)

        # Heterogeneous [4, 1] splits second request to prefill cleanly.
        cam_het = SimpleNamespace(
            max_query_len=4,
            num_reqs=2,
            num_actual_tokens=5,
            query_start_loc_cpu=torch.tensor([0, 4, 5], dtype=torch.int32),
            is_prefilling=None,
        )
        nd, npf, ndt, npt = split_decodes_and_prefills(
            cam_het, decode_threshold=8, require_uniform=True
        )
        assert (nd, npf, ndt, npt) == (1, 1, 4, 1)

    def test_update_draft_decode_metadata_alias_and_distinct(self, monkeypatch):
        monkeypatch.setattr(indexer_mod, "has_deep_gemm", lambda: False)
        builder = object.__new__(indexer_mod.DeepseekV32IndexerMetadataBuilder)
        builder.dcp_world_size = 1
        builder.compress_ratio = 1
        builder.decode_seq_lens_buffer = torch.zeros(8, dtype=torch.int32)
        builder.expanded_block_table_buffer = torch.zeros((8, 4), dtype=torch.int32)

        bt_full = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32)
        # Case 1: aliased view (native path) -> skips copy_
        copy_called = False
        orig_copy = torch.Tensor.copy_

        class SpyTensor(torch.Tensor):
            def copy_(self, src, non_blocking=False):
                nonlocal copy_called
                copy_called = True
                return orig_copy(self, src, non_blocking=non_blocking)

        aliased_bt = bt_full[:2].as_subclass(SpyTensor)
        dec_alias = SimpleNamespace(
            block_table=aliased_bt,
            indices=None,
            per_req_decode_lens=None,
            seq_lens=torch.zeros((2, 1), dtype=torch.int32),
            decode_lens=torch.zeros(2, dtype=torch.int32),
        )
        md_alias = SimpleNamespace(
            decode=dec_alias,
            num_prefills=0,
            num_decodes=2,
            num_decode_tokens=2,
            block_table=bt_full,
            seq_lens=torch.tensor([100, 200], dtype=torch.int32),
        )
        builder.update_draft_decode_metadata(md_alias)
        assert copy_called is False
        assert torch.equal(dec_alias.seq_lens.view(-1), md_alias.seq_lens)
        assert torch.equal(dec_alias.decode_lens, torch.ones(2, dtype=torch.int32))

        # Case 2: distinct buffer (flattened path) -> copies block_table
        distinct_bt = torch.zeros((2, 4), dtype=torch.int32)
        dec_dist = SimpleNamespace(
            block_table=distinct_bt,
            indices=None,
            per_req_decode_lens=None,
            seq_lens=torch.zeros((2, 1), dtype=torch.int32),
            decode_lens=torch.zeros(2, dtype=torch.int32),
        )
        md_dist = SimpleNamespace(
            decode=dec_dist,
            num_prefills=0,
            num_decodes=2,
            num_decode_tokens=2,
            block_table=bt_full,
            seq_lens=torch.tensor([100, 200], dtype=torch.int32),
        )
        builder.update_draft_decode_metadata(md_dist)
        assert torch.equal(distinct_bt, bt_full[:2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestPackedFP8DecodeIndexerCUDA:
    @staticmethod
    def _make_kv_cache(dev, num_blocks=512, block_size=64, head_dim=128):
        kv_flat = torch.empty(
            (num_blocks, block_size * (head_dim + 4)), dtype=torch.uint8, device=dev
        )
        kv_flat[:, : block_size * head_dim] = torch.randint(
            0, 120, (num_blocks, block_size * head_dim), dtype=torch.uint8, device=dev
        )
        scales = torch.empty(
            (num_blocks, block_size), dtype=torch.float32, device=dev
        ).uniform_(0.01, 0.2)
        kv_flat[:, block_size * head_dim :].copy_(
            scales.view(torch.uint8).view(num_blocks, block_size * 4)
        )
        return kv_flat.view(num_blocks, block_size, head_dim + 4)

    @pytest.mark.parametrize(
        "batch_size,next_n,seq_len",
        [(1, 4, 256), (1, 8, 256), (1, 4, 4096), (2, 4, 8192), (1, 8, 16384)],
    )
    def test_packed_matches_flattened_logits_and_topk(
        self, batch_size, next_n, seq_len
    ):
        from vllm.models.mistral.mistral5.nvidia.bf16_indexer_triton import (
            triton_fp8_indexer_decode_topk,
            triton_fp8_paged_mqa_logits,
        )

        torch.manual_seed(123)
        dev = torch.device("cuda:0")
        head_dim, num_heads, block_size, topk_tokens = 128, 4, 64, 2048
        num_blocks = 512
        kv_3d = self._make_kv_cache(dev, num_blocks, block_size, head_dim)

        max_blocks = (seq_len + block_size - 1) // block_size
        bt = torch.randint(
            0, num_blocks, (batch_size, max_blocks), dtype=torch.int32, device=dev
        )
        q_nat = torch.randn(
            (batch_size, next_n, num_heads, head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        w_nat = torch.randn(
            (batch_size, next_n, num_heads), dtype=torch.float32, device=dev
        )
        base_sl = torch.tensor(
            [seq_len - b * 13 for b in range(batch_size)],
            dtype=torch.int32,
            device=dev,
        )
        sl_2d = (
            base_sl.unsqueeze(1)
            - next_n
            + 1
            + torch.arange(next_n, dtype=torch.int32, device=dev)
        ).clamp_(min=0)

        q_flat = q_nat.reshape(batch_size * next_n, 1, num_heads, head_dim)
        w_flat = w_nat.reshape(batch_size * next_n, 1, num_heads)
        bt_flat = bt.repeat_interleave(next_n, dim=0)
        sl_flat = sl_2d.reshape(batch_size * next_n, 1)

        l_flat = triton_fp8_paged_mqa_logits(
            q_flat, kv_3d, w_flat, bt_flat, sl_flat, seq_len, skip_tail_store=False
        )
        l_pack = triton_fp8_paged_mqa_logits(
            q_nat, kv_3d, w_nat, bt, sl_2d, seq_len, skip_tail_store=False
        )
        finite = torch.isfinite(l_flat)
        assert torch.equal(finite, torch.isfinite(l_pack))
        assert (l_flat[finite] - l_pack[finite]).abs().max().item() < 5e-4

        out_flat = torch.full(
            (batch_size * next_n, topk_tokens), -1, dtype=torch.int32, device=dev
        )
        out_pack = torch.full(
            (batch_size * next_n, topk_tokens), -1, dtype=torch.int32, device=dev
        )
        triton_fp8_indexer_decode_topk(
            q_flat,
            kv_3d,
            w_flat,
            bt_flat,
            sl_flat,
            seq_len,
            out_flat,
            batch_size * next_n,
            topk_tokens,
        )
        triton_fp8_indexer_decode_topk(
            q_nat,
            kv_3d,
            w_nat,
            bt,
            sl_2d,
            seq_len,
            out_pack,
            batch_size * next_n,
            topk_tokens,
        )
        torch.accelerator.synchronize()
        if seq_len <= topk_tokens:
            # Every active token must be selected identically when L <= topk.
            assert torch.equal(
                out_flat.sort(dim=-1).values, out_pack.sort(dim=-1).values
            )
        else:
            # Active rows select valid distinct in-range token indices.
            for r in range(batch_size * next_n):
                row_end = int(sl_flat[r].item())
                assert (out_pack[r] >= 0).all()
                assert (out_pack[r] < row_end).all()

    def test_cudagraph_capture_replay_with_padded_zero_row(self):
        from vllm.models.mistral.mistral5.nvidia.bf16_indexer_triton import (
            triton_fp8_indexer_decode_topk,
        )

        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        head_dim, num_heads, block_size, topk_tokens = 128, 4, 64, 2048
        num_blocks = 256
        kv_3d = self._make_kv_cache(dev, num_blocks, block_size, head_dim)

        # BS=2, next_n=4 with row 1 padded to seq_len=0 (FULL_DECODE_ONLY replay).
        batch_size, next_n, max_active = 2, 4, 4096
        max_blocks = max_active // block_size
        bt = torch.randint(
            0, num_blocks, (batch_size, max_blocks), dtype=torch.int32, device=dev
        )
        q_nat = torch.randn(
            (batch_size, next_n, num_heads, head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        w_nat = torch.randn(
            (batch_size, next_n, num_heads), dtype=torch.float32, device=dev
        )
        sl_2d = torch.tensor(
            [[253, 254, 255, 256], [0, 0, 0, 0]], dtype=torch.int32, device=dev
        )
        out = torch.full(
            (batch_size * next_n, topk_tokens), 999, dtype=torch.int32, device=dev
        )

        # Warmup, capture, and replay with updated live seq_lens.
        triton_fp8_indexer_decode_topk(
            q_nat,
            kv_3d,
            w_nat,
            bt,
            sl_2d,
            max_active,
            out,
            batch_size * next_n,
            topk_tokens,
        )
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            triton_fp8_indexer_decode_topk(
                q_nat,
                kv_3d,
                w_nat,
                bt,
                sl_2d,
                max_active,
                out,
                batch_size * next_n,
                topk_tokens,
            )
        out.fill_(999)
        sl_2d.copy_(
            torch.tensor(
                [[257, 258, 259, 260], [0, 0, 0, 0]], dtype=torch.int32, device=dev
            )
        )
        g.replay()
        torch.accelerator.synchronize()

        # Active req 0 rows have exact [0..row_end-1] + (-1) padding;
        # padded req 1 rows (seq_len=0) must be all -1.
        for j, row_end in enumerate((257, 258, 259, 260)):
            s = out[j].sort().values
            assert (s[: topk_tokens - row_end] == -1).all()
            assert torch.equal(
                s[topk_tokens - row_end :],
                torch.arange(row_end, dtype=torch.int32, device=dev),
            )
        assert (out[4:8] == -1).all()
