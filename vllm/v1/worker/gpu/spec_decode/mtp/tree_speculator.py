# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Confidence-gated small-tree MTP drafting and exact tree verification."""

import math
from dataclasses import dataclass

import torch

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample


@dataclass
class DraftTree:
    """Small drafted token tree ready for verification."""

    tokens: torch.Tensor
    parents: torch.Tensor
    depths: torch.Tensor
    attn_mask: torch.Tensor
    branch_factor: int


def build_tree_causal_mask(parents: torch.Tensor) -> torch.Tensor:
    """Bool ancestor mask: mask[i, j] iff j is ancestor of i (incl. self)."""
    n = parents.shape[0]
    mask = torch.zeros(n, n, dtype=torch.bool, device=parents.device)
    for i in range(n):
        j = i
        while j >= 0:
            mask[i, j] = True
            j = int(parents[j])
    return mask


def _target_logits_row(logits_row, temperature, min_p):
    """Apply temperature and min_p exactly as vLLM's sampling kernels do."""
    if temperature > 0 and temperature != 1.0:
        logits_row = logits_row / temperature
    if min_p > 0.0:
        threshold = logits_row.max() + math.log(min_p)
        logits_row = logits_row.clone()
        logits_row[logits_row < threshold] = float("-inf")
    return logits_row


def _target_dist(logits_row, temperature, min_p):
    """Target distribution at a row, after temperature and min_p."""
    return torch.softmax(_target_logits_row(logits_row, temperature, min_p),
                         dim=-1)


def build_confidence_gated_tree(
    root_token: int,
    step0_logits: torch.Tensor,
    next_step_fn,
    *,
    split_tau: float = 0.65,
    max_depth: int = 3,
    min_p: float = 0.0,
    temperature: float = 1.0,
) -> DraftTree:
    """Draft a confidence-gated tree: split if uncertain, else linear chain."""
    device = step0_logits.device
    p0 = _target_dist(step0_logits, temperature, min_p)
    if p0.max().item() < split_tau and max_depth >= 2:
        top2 = torch.topk(p0, 2).indices.tolist()
        tokens = [root_token, top2[0], top2[1]]
        parents = [-1, 0, 0]
        depths = [0, 1, 1]
        branch_factor = 2
        for target_node in (1, 2):
            node = target_node
            while len(tokens) < 6 and depths[node] < max_depth:
                nxt = next_step_fn(tokens[node], depths[node] + 1)
                if nxt is None:
                    break
                tokens.append(nxt)
                parents.append(node)
                depths.append(depths[node] + 1)
                node = len(tokens) - 1
    else:
        tokens = [root_token]
        parents = [-1]
        depths = [0]
        branch_factor = 1
        node = 0
        while len(tokens) <= max_depth:
            nxt = next_step_fn(tokens[node], depths[node] + 1)
            if nxt is None:
                break
            tokens.append(nxt)
            parents.append(node)
            depths.append(depths[node] + 1)
            node = len(tokens) - 1

    tokens_t = torch.tensor(tokens, dtype=torch.int64, device=device)
    parents_t = torch.tensor(parents, dtype=torch.int32, device=device)
    depths_t = torch.tensor(depths, dtype=torch.int32, device=device)
    return DraftTree(
        tokens_t,
        parents_t,
        depths_t,
        build_tree_causal_mask(parents_t),
        branch_factor,
    )


def _target_sample_exact_ze(logits_row, temperature, min_p, seed, pos):
    """Sample on [1, V] with vLLM's Exact-ZE Gumbel-max stream."""
    if temperature > 0:
        logits_row = _target_logits_row(logits_row, temperature, min_p)
    device = logits_row.device
    sampled = gumbel_sample(
        logits_row[None],
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.tensor([temperature], dtype=torch.float32, device=device),
        torch.tensor([seed], dtype=torch.int64, device=device),
        torch.tensor([pos], dtype=torch.int64, device=device),
        apply_temperature=False,
        is_drafting=False,
    )
    return int(sampled.item())


def exact_ze_tree_verify(
    target_logits: torch.Tensor,
    tree: DraftTree,
    *,
    temperature: float,
    min_p: float,
    seed: int,
    start_pos: int,
) -> list[int]:
    """Verify a draft tree in the exact Gumbel-max stream (lossless)."""
    node = 0
    pos = start_pos
    accepted = []
    while True:
        target_tok = _target_sample_exact_ze(
            target_logits[node], temperature, min_p, seed, pos
        )
        accepted.append(target_tok)
        child = None
        for c in range(1, tree.tokens.shape[0]):
            if tree.parents[c] == node and tree.tokens[c] == target_tok:
                child = c
                break
        if child is None:
            break
        node, pos = child, pos + 1
    return accepted


def specinfer_tree_verify(
    target_logits: torch.Tensor,
    draft_probs: dict[int, torch.Tensor],
    tree: DraftTree,
    *,
    temperature: float,
    min_p: float,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Multi-branch SpecInfer lossless tree verification."""
    node = 0
    accepted = []
    while True:
        p_res = _target_dist(target_logits[node], temperature, min_p)
        children = [
            c for c in range(1, tree.tokens.shape[0])
            if tree.parents[c] == node
        ]
        for c in children:
            tok_c = int(tree.tokens[c])
            q_c = draft_probs[c]
            accept_p = min(
                1.0,
                float(p_res[tok_c] / max(float(q_c[tok_c]), 1e-12)),
            )
            if torch.rand(1, device=target_logits.device, generator=generator).item() < accept_p:
                accepted.append(tok_c)
                node = c
                break
            p_res = p_res - q_c
            p_res.clamp_(min=0.0)
            if p_res.sum() == 0:
                p_res.fill_(1.0)
            p_res /= p_res.sum()
        else:
            token = torch.multinomial(p_res, 1, generator=generator)
            accepted.append(int(token.item()))
            break
    return accepted
