import torch
import triton

from vllm.models.mistral.mistral_large5.nvidia.humming_expert_cache_kernels import (
    _classify_and_evict_kernel,
    _mark_active_kernel,
)

NUM_EXPERTS = 64
BLOCK_R = 256
BLOCK_S = 128
SLOT_EXPERTS = (8, 16, 24, 32, 33, 40, 48, 56)


def _make_state():
    slot_of = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device="cuda")
    owner = torch.full((len(SLOT_EXPERTS),), -1, dtype=torch.int32, device="cuda")
    for s, e in enumerate(SLOT_EXPERTS):
        slot_of[e] = s
        owner[s] = e
    return {
        "slot_of": slot_of,
        "owner": owner,
        "usage": torch.zeros((len(SLOT_EXPERTS),), dtype=torch.int64, device="cuda"),
        "last_step": torch.zeros(
            (len(SLOT_EXPERTS),), dtype=torch.int64, device="cuda"
        ),
        "step": torch.tensor([1], dtype=torch.int64, device="cuda"),
        "active": torch.zeros((NUM_EXPERTS,), dtype=torch.int32, device="cuda"),
        "fetch_slots": torch.empty(
            (NUM_EXPERTS,), dtype=torch.int32, device="cuda"
        ),
        "fetch_experts": torch.empty(
            (NUM_EXPERTS,), dtype=torch.int32, device="cuda"
        ),
        "fetch_count": torch.zeros((1,), dtype=torch.int32, device="cuda"),
        "stats": torch.zeros((3,), dtype=torch.int64, device="cuda"),
        "active_n_slots": torch.tensor(
            [len(SLOT_EXPERTS)], dtype=torch.int32, device="cuda"
        ),
    }


def _mark_classify(state, ids, retain_min):
    flat_ids = ids.reshape(-1)
    _mark_active_kernel[(triton.cdiv(flat_ids.numel(), BLOCK_R),)](
        flat_ids,
        state["active"],
        flat_ids.numel(),
        NUM_EXPERTS=NUM_EXPERTS,
        BLOCK_R=BLOCK_R,
        num_warps=4,
    )
    _classify_and_evict_kernel[(1,)](
        state["active"],
        state["slot_of"],
        state["owner"],
        state["usage"],
        state["last_step"],
        state["step"],
        state["fetch_slots"],
        state["fetch_experts"],
        state["fetch_count"],
        state["stats"],
        0,
        state["active_n_slots"],
        state["stats"],
        NUM_EXPERTS=NUM_EXPERTS,
        BLOCK_S=BLOCK_S,
        DEMOTE=True,
        HIT_BONUS=64,
        MAX_BONUS=448,
        MIN_TOKENS=retain_min,
        num_warps=4,
    )
    # The kernel increments step internally; this extra bump keeps the
    # harness stepping at the same rate as the probe (cur_step 2, 4, ...).
    state["step"].add_(1)


def test_frequent_only_refresh_recency():
    st = _make_state()
    ids = torch.tensor(
        [8] * 8 + [16] * 8 + [24] * 8 + [33] * 7 + [32],
        dtype=torch.int32,
        device="cuda",
    )
    _mark_classify(st, ids, 8)
    # All hit slots are pinned (cur_step=2); only experts with >= 8 tokens
    # refresh usage. 32 and 33 are rare hits: pinned but usage stays 0.
    assert st["last_step"].tolist() == [2, 2, 2, 2, 2, 0, 0, 0]
    assert st["usage"].tolist() == [2, 2, 2, 0, 0, 0, 0, 0]
    assert st["active"].sum().item() == 0
    assert st["fetch_count"].item() == 0
    # Rare hit 32 stays pinned; rare miss 57 evicts the coldest eligible slot
    # (33, slot 4) with miss_score=1.
    _mark_classify(st, torch.tensor([32, 57], dtype=torch.int32,
                                    device="cuda"), 8)
    assert st["slot_of"][57].item() == 4
    assert st["slot_of"][33].item() == -1
    assert st["slot_of"][32].item() == 3
    assert st["last_step"].tolist() == [2, 2, 2, 4, 4, 0, 0, 0]
    assert st["usage"].tolist() == [2, 2, 2, 0, 1, 0, 0, 0]
    assert st["fetch_count"].item() == 1


def test_atomic_accumulation_across_programs():
    st = _make_state()
    ids = torch.tensor(
        [8] * 300 + [16] * 300 + [32] * 12 + [33] * 7,
        dtype=torch.int32,
        device="cuda",
    )
    _mark_classify(st, ids, 8)
    # 8/16 hit >= 8 tokens across programs; 32 has 12 (refreshed); 33 has 7
    # (pinned only). Slot 2 (expert 24) never receives tokens.
    assert st["last_step"].tolist() == [2, 2, 0, 2, 2, 0, 0, 0]
    assert st["usage"].tolist() == [2, 2, 0, 2, 0, 0, 0, 0]


def test_zero_min_tokens_keeps_binary_behavior():
    st = _make_state()
    _mark_classify(
        st,
        torch.tensor([8] * 3 + [32], dtype=torch.int32, device="cuda"),
        0,
    )
    assert st["last_step"].tolist() == [2, 0, 0, 2, 0, 0, 0, 0]
    assert st["usage"].tolist() == [0] * 8
    assert st["fetch_count"].item() == 0
    # Legacy demote miss: evicts the lowest key (usage*INF + slot), which is
    # slot 0 (expert 8), and lands with usage=1.
    _mark_classify(st, torch.tensor([57], dtype=torch.int32,
                                    device="cuda"), 0)
    assert st["slot_of"][57].item() == 0
    assert st["slot_of"][8].item() == -1
    assert st["usage"].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert st["last_step"].tolist() == [4, 0, 0, 2, 0, 0, 0, 0]
    assert st["fetch_count"].item() == 1
