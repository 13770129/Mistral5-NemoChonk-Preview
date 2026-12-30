# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _draft_bridge_kernel(
    draft_tokens_ptr,
    use_suffix_ptr,
    bridged_ptr,
    idx_mapping_ptr,
    total_len_ptr,
    token_ids_ptr,
    draft_stride,
    token_ids_stride,
    num_steps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per batch slot. Skip requests that already have a suffix
    # override scheduled, and skip requests whose history is too short to
    # contain (d0, d1) followed by num_steps - 2 bridge tokens.
    req_idx = tl.program_id(0)
    if bridged_ptr is not None:
        tl.store(bridged_ptr + req_idx, 0)
    if use_suffix_ptr is not None and tl.load(use_suffix_ptr + req_idx) != 0:
        return
    req = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    if seq_len < num_steps + 2:
        return

    base = req_idx.to(tl.int64) * draft_stride
    d0 = tl.load(draft_tokens_ptr + base)
    d1 = tl.load(draft_tokens_ptr + base + 1)
    row = token_ids_ptr + req * token_ids_stride

    # Search backwards over at most the last 4096 tokens for the newest pair
    # match, scanning 256-token blocks from newest to oldest. The first block
    # with a match yields the newest position.
    end = seq_len - num_steps
    start_block = tl.maximum(0, seq_len - 4096) // BLOCK
    end_block = end // BLOCK
    b = end_block
    found_pos = tl.full((), -1, tl.int64)
    while (b >= start_block) & (found_pos < 0):
        offsets = tl.arange(0, BLOCK)
        p = b * BLOCK + offsets
        mask = (p >= 0) & (p <= end)
        t0 = tl.load(row + p, mask=mask, other=0).to(tl.int64)
        t1 = tl.load(row + p + 1, mask=mask, other=0).to(tl.int64)
        match = mask & (t0 == d0) & (t1 == d1)
        best_pos = tl.max(tl.where(match, p, -1))
        found_pos = tl.maximum(found_pos, best_pos)
        b -= 1
    if found_pos >= 0:
        for s in tl.static_range(2, num_steps):
            tl.store(
                draft_tokens_ptr + base + s,
                tl.load(row + found_pos + s).to(
                    draft_tokens_ptr.dtype.element_ty
                ),
            )
        if bridged_ptr is not None:
            tl.store(bridged_ptr + req_idx, 1)


def _device_tensor(t: torch.Tensor):
    """Return the GPU tensor backing t (StagedWriteTensor/UvaBackedTensor
    expose .gpu; plain tensors are returned as-is)."""
    gpu = getattr(t, "gpu", None)
    return gpu if gpu is not None else t


def apply_draft_bridge(
    draft_tokens: torch.Tensor,
    use_suffix: torch.Tensor | None,
    req_states,
    idx_mapping: torch.Tensor,
    num_reqs: int,
    num_steps: int,
    overridden: torch.Tensor | None = None,
) -> None:
    """Fill the trailing draft tokens of each request with the token sequence
    following that request's newest occurrence of its first two draft tokens.
    Only requests with use_suffix == 0 and enough history participate."""
    if num_reqs <= 0 or num_steps < 3 or req_states is None:
        return

    token_ids = getattr(req_states, "all_token_ids", None)
    if token_ids is None:
        token_ids = req_states.token_ids
    seq_lens = getattr(req_states, "total_len", None)
    if seq_lens is None:
        seq_lens = getattr(req_states, "num_tokens", None)
    if seq_lens is None:
        seq_lens = req_states.num_computed_tokens

    token_ids = _device_tensor(token_ids).contiguous()
    seq_lens = _device_tensor(seq_lens).contiguous()
    assert draft_tokens.stride(1) == 1
    idx_mapping = idx_mapping.contiguous()
    if use_suffix is not None:
        if use_suffix.dtype not in (torch.bool, torch.int32):
            use_suffix = use_suffix.to(torch.int32)
        use_suffix = use_suffix.contiguous()
    if overridden is not None:
        overridden = overridden.to(torch.int32).contiguous()

    _draft_bridge_kernel[(num_reqs,)](
        draft_tokens,
        use_suffix,
        overridden,
        idx_mapping,
        seq_lens,
        token_ids,
        draft_tokens.stride(0),
        token_ids.stride(0),
        num_steps=num_steps,
        BLOCK=256,
        num_warps=1,
    )
