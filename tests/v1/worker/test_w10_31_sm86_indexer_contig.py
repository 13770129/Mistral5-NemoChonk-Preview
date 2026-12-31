# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W10-31 unit tests:
1. Bit-exact / <=0.5-ULP parity of _fp8_paged_mqa_logits_packed_contig_kernel
   vs _fp8_paged_mqa_logits_packed_kernel across:
   - Decode shapes (B in {1, 2}, next_n in {2, 4, 5, 8}, block_size in {64, 128})
   - Prefill shapes (next_n in {37}, causal per-row seq_lens)
   - Boundary max_active (1, 63, 64, 65, 255, 256, 257, 515), max_sl == 0,
     seq_len > max_active clamping, and shuffled non-monotonic block tables
   - skip_tail_store=False and skip_tail_store=True
   - CUDA Graph capture + replay (including 262,144-col split+merge decode topk
     and seq_len == 0)
   - VLLM_SM86_INDEXER_CONTIG=0 rollback
2. Direct _sparse_attn_indexer_bf16 full-overwrite topk_indices_buffer
   clear-skip & hoisted rs_zeros tests (poisoned buffer = 999999):
   - Pure decode full_overwrite=True (incl. seq_len=0) & full_overwrite=False
     (max_active < topk_tokens, padded n_dec_tok < n_hid, wider buffer)
   - Pure single-seq FP8 prefill full_overwrite=True (dense_bypass slen==topk,
     multi-row_step rs_zeros reuse slen>topk) & full_overwrite=False (slen<topk)
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.sparse_attn_indexer import (
    _sparse_attn_indexer_bf16,
)
from vllm.models.mistral.mistral5.nvidia.bf16_indexer_triton import (
    triton_fp8_indexer_decode_topk,
    triton_fp8_paged_mqa_logits,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_fp8_kv(n_blocks: int, block_size: int, head_dim: int, seed: int):
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(seed)
    kv_3d = torch.randint(
        0,
        125,
        (n_blocks, block_size, head_dim + 4),
        generator=gen,
        dtype=torch.uint8,
        device=dev,
    )
    # Valid power-of-two float32 scales per token in the trailing 4*block_size bytes.
    exps = torch.randint(-6, 5, (n_blocks, block_size), generator=gen, device=dev)
    scales = torch.pow(2.0, exps.float())
    kv_3d.view(n_blocks, -1)[:, block_size * head_dim :].copy_(
        scales.view(torch.uint8).reshape(n_blocks, block_size * 4)
    )
    return kv_3d


@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize(
    "batch_size,next_n", [(1, 2), (1, 4), (2, 4), (1, 5), (1, 8), (1, 37)]
)
@pytest.mark.parametrize("max_active", [1, 63, 64, 65, 255, 256, 257, 515])
@pytest.mark.parametrize("skip_tail_store", [False, True])
def test_contig_fp8_indexer_bit_exact_vs_packed(
    monkeypatch: pytest.MonkeyPatch,
    block_size: int,
    batch_size: int,
    next_n: int,
    max_active: int,
    skip_tail_store: bool,
) -> None:
    dev = torch.device("cuda:0")
    num_heads, head_dim = 4, 128
    n_blocks_needed = (max_active + block_size - 1) // block_size
    n_phys = max(n_blocks_needed * batch_size + 4, 32)
    kv_3d = _make_fp8_kv(n_phys, block_size, head_dim, seed=block_size + max_active)

    gen = torch.Generator(device=dev).manual_seed(77 + next_n + max_active)
    q = torch.randn(
        (batch_size, next_n, num_heads, head_dim),
        generator=gen,
        dtype=torch.bfloat16,
        device=dev,
    )
    w = torch.randn(
        (batch_size, next_n, num_heads),
        generator=gen,
        dtype=torch.float32,
        device=dev,
    )
    # Shuffled non-monotonic physical block table
    perm = torch.randperm(n_phys, generator=gen, device=dev, dtype=torch.int32)
    bt = torch.stack(
        [
            perm[b * n_blocks_needed : (b + 1) * n_blocks_needed]
            for b in range(batch_size)
        ],
        dim=0,
    ).contiguous()

    # Heterogeneous causal/staggered sequence lengths (incl. 0-length row)
    sl_rows = []
    for b in range(batch_size):
        base = max(0, max_active - next_n - b * 17)
        row = torch.clamp(
            torch.arange(base, base + next_n, dtype=torch.int32, device=dev),
            min=0,
            max=max_active,
        )
        if b == 1 and next_n >= 2:
            row[0] = 0
        sl_rows.append(row)
    sl = torch.stack(sl_rows, dim=0).contiguous()

    monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "1")
    monkeypatch.setenv("VLLM_SM86_INDEXER_CONTIG", "0")
    ref = triton_fp8_paged_mqa_logits(
        q, kv_3d, w, bt, sl, max_active, skip_tail_store=skip_tail_store
    )
    monkeypatch.setenv("VLLM_SM86_INDEXER_CONTIG", "1")
    got = triton_fp8_paged_mqa_logits(
        q, kv_3d, w, bt, sl, max_active, skip_tail_store=skip_tail_store
    )
    torch.accelerator.synchronize()

    if not skip_tail_store:
        assert torch.equal(got, ref), (
            f"mismatch bs={block_size} B={batch_size} N={next_n} L={max_active}"
        )
    else:
        flat_sl = sl.reshape(-1, 1)
        pos = torch.arange(max_active, device=dev).unsqueeze(0)
        valid = pos < flat_sl
        if next_n <= 8:
            # Same BLOCK_L=64 tile -> 100% bit-for-bit identical
            assert torch.equal(got[valid], ref[valid])
        else:
            # Prefill BLOCK_L=64 vs legacy BLOCK_L=128: <= 0.5 FP32 ULP in
            # 4-head tl.sum reduction order
            torch.testing.assert_close(got[valid], ref[valid], rtol=1e-5, atol=1e-4)


def test_contig_fp8_indexer_zero_and_overlen_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit edge cases: all-zero seq_lens (max_sl==0) with
    skip_tail_store=False, and seq_len > max_active clamping via limit_l."""
    dev = torch.device("cuda:0")
    bs, num_heads, head_dim = 64, 4, 128
    max_active = 300
    n_blk = (max_active + bs - 1) // bs
    kv_3d = _make_fp8_kv(16, bs, head_dim, seed=555)
    gen = torch.Generator(device=dev).manual_seed(556)
    q = torch.randn(
        (1, 4, num_heads, head_dim), generator=gen, dtype=torch.bfloat16, device=dev
    )
    w = torch.randn((1, 4, num_heads), generator=gen, dtype=torch.float32, device=dev)
    bt = torch.arange(n_blk, dtype=torch.int32, device=dev).unsqueeze(0)

    for sl_vals in ([0, 0, 0, 0], [max_active + 100, max_active + 101, 50, 0]):
        sl = torch.tensor([sl_vals], dtype=torch.int32, device=dev)
        monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "1")
        monkeypatch.setenv("VLLM_SM86_INDEXER_CONTIG", "0")
        ref = triton_fp8_paged_mqa_logits(
            q, kv_3d, w, bt, sl, max_active, skip_tail_store=False
        )
        monkeypatch.setenv("VLLM_SM86_INDEXER_CONTIG", "1")
        got = triton_fp8_paged_mqa_logits(
            q, kv_3d, w, bt, sl, max_active, skip_tail_store=False
        )
        torch.accelerator.synchronize()
        assert torch.equal(got, ref), f"edge mismatch sl={sl_vals}"


def test_contig_fp8_indexer_cudagraph_and_decode_topk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CUDA-graph capture+replay safety, poisoned-buffer top-k exactness,
    seq_len==0, and 262,144-col split+merge top_k_per_row_decode path."""
    dev = torch.device("cuda:0")
    block_size, num_heads, head_dim = 64, 4, 128
    topk_tokens = 2048
    max_active = 262144  # > 200,000 triggers 2-stage split+merge decode top-k
    n_phys = 64
    kv_3d = _make_fp8_kv(n_phys, block_size, head_dim, seed=901)

    gen = torch.Generator(device=dev).manual_seed(902)
    q = torch.randn(
        (1, 4, num_heads, head_dim),
        generator=gen,
        dtype=torch.bfloat16,
        device=dev,
    )
    w = torch.randn((1, 4, num_heads), generator=gen, dtype=torch.float32, device=dev)
    bt = (
        torch.arange(max_active // block_size, dtype=torch.int32, device=dev) % n_phys
    ).unsqueeze(0)
    sl = torch.tensor([[0, 100, 101, 102]], dtype=torch.int32, device=dev)

    buf_ref = torch.full((4, topk_tokens), -1, dtype=torch.int32, device=dev)
    buf_got = torch.full((4, topk_tokens), 999999, dtype=torch.int32, device=dev)

    monkeypatch.setenv("VLLM_SM86_PACKED_INDEXER", "1")
    monkeypatch.setenv("VLLM_SM86_INDEXER_CONTIG", "0")
    triton_fp8_indexer_decode_topk(
        q, kv_3d, w, bt, sl, max_active, buf_ref, 4, topk_tokens
    )

    monkeypatch.setenv("VLLM_SM86_INDEXER_CONTIG", "1")
    # Warmup before capture
    triton_fp8_indexer_decode_topk(
        q, kv_3d, w, bt, sl, max_active, buf_got, 4, topk_tokens
    )
    torch.accelerator.synchronize()

    # Capture + replay CUDA graph with poisoned output buffer
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        triton_fp8_indexer_decode_topk(
            q, kv_3d, w, bt, sl, max_active, buf_got, 4, topk_tokens
        )

    buf_got.fill_(999999)
    sl.copy_(torch.tensor([[0, 100, 101, 102]], dtype=torch.int32, device=dev))
    g.replay()
    torch.accelerator.synchronize()
    assert not bool((buf_got == 999999).any())
    assert torch.equal(buf_got.sort(dim=-1).values, buf_ref.sort(dim=-1).values)

    # Dynamic seq_len update across graph replay (> topk_tokens)
    buf_got.fill_(999999)
    sl.copy_(torch.tensor([[3000, 3001, 3002, 3003]], dtype=torch.int32, device=dev))
    g.replay()
    torch.accelerator.synchronize()
    assert not bool((buf_got == 999999).any())

    buf_ref2 = torch.full((4, topk_tokens), -1, dtype=torch.int32, device=dev)
    monkeypatch.setenv("VLLM_SM86_INDEXER_CONTIG", "0")
    triton_fp8_indexer_decode_topk(
        q, kv_3d, w, bt, sl, max_active, buf_ref2, 4, topk_tokens
    )
    torch.accelerator.synchronize()
    assert torch.equal(buf_got.sort(dim=-1).values, buf_ref2.sort(dim=-1).values)


def test_sparse_attn_indexer_bf16_clear_skip_and_rs_zeros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directly exercise _sparse_attn_indexer_bf16 full_overwrite clear-skip
    and hoisted rs_zeros across decode and single-seq FP8 prefill."""
    import vllm.model_executor.layers.sparse_attn_indexer as sai_mod

    dev = torch.device("cuda:0")
    block_size, num_heads, head_dim = 64, 4, 128
    topk_tokens = 2048
    n_phys = 64
    kv_3d = _make_fp8_kv(n_phys, block_size, head_dim, seed=707)
    prefix = "layer0.indexer.k_cache"

    @contextmanager
    def _mock_ctx(md: DeepseekV32IndexerMetadata):
        monkeypatch.setattr(
            sai_mod,
            "get_forward_context",
            lambda: SimpleNamespace(attn_metadata={prefix: md}),
        )
        yield

    gen = torch.Generator(device=dev).manual_seed(708)

    # --- 1. Pure decode full_overwrite=True (max_active=4096 >= topk_tokens) ---
    n_tok = 4
    hid = torch.empty((n_tok, head_dim), dtype=torch.bfloat16, device=dev)
    q = torch.randn(
        (n_tok, num_heads, head_dim), generator=gen, dtype=torch.bfloat16, device=dev
    )
    w = torch.randn((n_tok, num_heads), generator=gen, dtype=torch.float32, device=dev)
    bt = (torch.arange(64, dtype=torch.int32, device=dev) % n_phys).unsqueeze(0)
    sl = torch.tensor([[0, 12, 2047, 3000]], dtype=torch.int32, device=dev)
    dec_md = DeepSeekV32IndexerDecodeMetadata(
        block_table=bt,
        seq_lens=sl,
        decode_lens=torch.tensor([4], dtype=torch.int32, device=dev),
        requires_padding=False,
        schedule_metadata=torch.empty(0, dtype=torch.int32, device=dev),
    )
    md_dec_full = DeepseekV32IndexerMetadata(
        seq_lens=sl.reshape(-1),
        max_seq_len=4096,
        slot_mapping=torch.arange(4, dtype=torch.int64, device=dev),
        num_decodes=1,
        num_decode_tokens=4,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=dec_md,
    )
    buf_skip = torch.full((n_tok, topk_tokens), 999999, dtype=torch.int32, device=dev)
    buf_clr = torch.full((n_tok, topk_tokens), 999999, dtype=torch.int32, device=dev)
    with _mock_ctx(md_dec_full):
        monkeypatch.setenv("VLLM_SM86_INDEXER_SKIP_CLEAR", "1")
        _sparse_attn_indexer_bf16(
            hidden_states=hid,
            kv_cache=kv_3d,
            q=q,
            k=None,
            weights=w,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            topk_indices_buffer=buf_skip,
            k_cache_prefix=prefix,
            skip_k_cache_insert=True,
            skip_topk_buffer_clear=False,
        )
        monkeypatch.setenv("VLLM_SM86_INDEXER_SKIP_CLEAR", "0")
        _sparse_attn_indexer_bf16(
            hidden_states=hid,
            kv_cache=kv_3d,
            q=q,
            k=None,
            weights=w,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            topk_indices_buffer=buf_clr,
            k_cache_prefix=prefix,
            skip_k_cache_insert=True,
            skip_topk_buffer_clear=False,
        )
    torch.accelerator.synchronize()
    assert not bool((buf_skip == 999999).any())
    assert torch.equal(buf_skip.sort(dim=-1).values, buf_clr.sort(dim=-1).values)

    # --- 2. Pure decode full_overwrite=False cases (must still clear to -1) ---
    monkeypatch.setenv("VLLM_SM86_INDEXER_SKIP_CLEAR", "1")
    # (a) max_active < topk_tokens
    md_short = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([10, 11, 12, 13], dtype=torch.int32, device=dev),
        max_seq_len=256,
        slot_mapping=torch.arange(4, dtype=torch.int64, device=dev),
        num_decodes=1,
        num_decode_tokens=4,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=bt[:, :4],
            seq_lens=torch.tensor([[10, 11, 12, 13]], dtype=torch.int32, device=dev),
            decode_lens=torch.tensor([4], dtype=torch.int32, device=dev),
            requires_padding=False,
            schedule_metadata=torch.empty(0, dtype=torch.int32, device=dev),
        ),
    )
    buf_short = torch.full((4, topk_tokens), 999999, dtype=torch.int32, device=dev)
    with _mock_ctx(md_short):
        _sparse_attn_indexer_bf16(
            hidden_states=hid,
            kv_cache=kv_3d,
            q=q,
            k=None,
            weights=w,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            topk_indices_buffer=buf_short,
            k_cache_prefix=prefix,
            skip_k_cache_insert=True,
            skip_topk_buffer_clear=False,
        )
    torch.accelerator.synchronize()
    assert (buf_short[:, 256:] == -1).all()

    # (b) padded decode (hidden_states.shape[0] > num_decode_tokens)
    hid_pad = torch.empty((6, head_dim), dtype=torch.bfloat16, device=dev)
    buf_pad = torch.full((6, topk_tokens), 999999, dtype=torch.int32, device=dev)
    with _mock_ctx(md_dec_full):
        _sparse_attn_indexer_bf16(
            hidden_states=hid_pad,
            kv_cache=kv_3d,
            q=q,
            k=None,
            weights=w,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            topk_indices_buffer=buf_pad,
            k_cache_prefix=prefix,
            skip_k_cache_insert=True,
            skip_topk_buffer_clear=False,
        )
    torch.accelerator.synchronize()
    assert (buf_pad[4:] == -1).all()

    # (c) wider buffer (topk_indices_buffer.shape[1] > topk_tokens)
    buf_wide = torch.full((4, topk_tokens + 8), 999999, dtype=torch.int32, device=dev)
    with _mock_ctx(md_dec_full):
        _sparse_attn_indexer_bf16(
            hidden_states=hid,
            kv_cache=kv_3d,
            q=q,
            k=None,
            weights=w,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            topk_indices_buffer=buf_wide,
            k_cache_prefix=prefix,
            skip_k_cache_insert=True,
            skip_topk_buffer_clear=False,
        )
    torch.accelerator.synchronize()
    assert (buf_wide[:, topk_tokens:] == -1).all()

    # --- 3. Pure single-seq FP8 prefill: slen==topk (dense_bypass),
    #        slen>topk (multi-row_step rs_zeros reuse), and slen<topk (clear) ---
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
    for slen, expect_cleared_tail in ((topk_tokens, False), (3072, False), (512, True)):
        n_rows = 40  # forces multiple row_step=16 iterations at slen=3072, MAX_MB=1
        hid_p = torch.empty((n_rows, head_dim), dtype=torch.bfloat16, device=dev)
        q_p = torch.randn(
            (n_rows, num_heads, head_dim),
            generator=gen,
            dtype=torch.bfloat16,
            device=dev,
        )
        w_p = torch.randn(
            (n_rows, num_heads), generator=gen, dtype=torch.float32, device=dev
        )
        n_blk_p = (slen + block_size - 1) // block_size
        bt_p = (
            torch.arange(n_blk_p, dtype=torch.int32, device=dev) % n_phys
        ).unsqueeze(0)
        cu_ks = torch.zeros((n_rows,), dtype=torch.int32, device=dev)
        cu_ke = torch.clamp(
            torch.arange(slen - n_rows + 1, slen + 1, dtype=torch.int32, device=dev),
            min=1,
            max=slen,
        )
        chunk = DeepseekV32IndexerPrefillChunkMetadata(
            block_table=bt_p,
            cu_seqlen_ks=cu_ks,
            cu_seqlen_ke=cu_ke,
            cu_seq_lens=torch.tensor([0, slen], dtype=torch.int32, device=dev),
            token_to_seq=torch.zeros((n_rows,), dtype=torch.int32, device=dev),
            total_seq_lens=slen,
            max_seqlen_k=slen,
            token_start=0,
            token_end=n_rows,
            num_reqs=1,
            local_cu_seq_lens=torch.tensor([0, slen], dtype=torch.int32, device=dev),
            local_total_seq_lens=slen,
        )
        md_pf = DeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([slen], dtype=torch.int32, device=dev),
            max_seq_len=slen,
            slot_mapping=torch.arange(n_rows, dtype=torch.int64, device=dev),
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=1,
            num_prefill_tokens=n_rows,
            prefill=DeepseekV32IndexerPrefillMetadata(
                chunks=[chunk], max_prefill_seq_len=slen
            ),
            decode=None,
        )
        buf_p = torch.full((n_rows, topk_tokens), 999999, dtype=torch.int32, device=dev)
        with _mock_ctx(md_pf):
            _sparse_attn_indexer_bf16(
                hidden_states=hid_p,
                kv_cache=kv_3d,
                q=q_p,
                k=None,
                weights=w_p,
                topk_tokens=topk_tokens,
                head_dim=head_dim,
                topk_indices_buffer=buf_p,
                k_cache_prefix=prefix,
                skip_k_cache_insert=True,
                skip_topk_buffer_clear=False,
            )
        torch.accelerator.synchronize()
        assert not bool((buf_p == 999999).any()), f"stale entry slen={slen}"
        if expect_cleared_tail:
            assert (buf_p[:, slen:] == -1).all()
