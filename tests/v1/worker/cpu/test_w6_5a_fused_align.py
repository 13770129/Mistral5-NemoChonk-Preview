"""Fused hybrid-decode align+remap: bit-exact vs the reference path."""

import ctypes
import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

NUM_EXPERTS = 64
TOPK = 10
K = 128
BS1 = 64
BS2 = 32
LAYER_IDX = 0

P = ctypes.c_void_p
C_INT = ctypes.c_int


def _build_test_lib():
    here = pathlib.Path(__file__).resolve().parents[4] / (
        "vllm/models/mistral/mistral_large5/nvidia"
    )
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
    if not nvcc:
        cand = pathlib.Path(
            "/opt/nemochonk-venv/lib/python3.12/site-packages/"
            "nvidia/cu13/bin/nvcc"
        )
        if cand.exists():
            nvcc = str(cand)
    if not nvcc:
        pytest.skip("nvcc not found")
    digest = hashlib.sha256(
        (here / "humming_cpu_moe_cuda.cu").read_bytes()
    ).hexdigest()[:12]
    out = pathlib.Path(tempfile.gettempdir()) / (
        f"libhumming_w6a_{digest}.so"
    )
    if not out.exists():
        subprocess.run(
            [
                nvcc, "-O3", "-arch=sm_86", "-std=c++17", "-shared",
                "-Xcompiler", "-fPIC -Wall -Wextra -mavx2 -mfma",
                "-I", str(here),
                str(here / "humming_cpu_moe_avx2.cpp"),
                str(here / "humming_cpu_moe_cuda.cu"),
                "-o", str(out), "-lpthread",
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(out))
    lib.cuda_moe_launch_dispatch_fused.restype = None
    lib.cuda_moe_launch_dispatch_fused.argtypes = [
        P, P, P, P, P, P, P, P, P, P, P, P,
        C_INT, C_INT, C_INT, C_INT, C_INT,
        P, P, P, P, P, P, C_INT, C_INT,
        P, P, P, P, P, C_INT, C_INT,
        P, P, P, C_INT, C_INT, P, P, P, P,
    ]
    return lib


@pytest.fixture(scope="module")
def fused_lib():
    return _build_test_lib()


def _make_bufs(M, bs1=BS1, bs2=BS2):
    num_experts = NUM_EXPERTS
    dev = "cuda"
    num_routes = M * TOPK
    len1 = (
        num_routes * bs1
        if num_routes < num_experts
        else ((num_routes + num_experts * (bs1 - 1) + bs1 - 1) // bs1)
        * bs1
    )
    len2 = (
        num_routes * bs2
        if num_routes < num_experts
        else ((num_routes + num_experts * (bs2 - 1) + bs2 - 1) // bs2)
        * bs2
    )
    assert len1 % bs1 == 0 and len2 % bs2 == 0
    return (
        torch.empty(len1, dtype=torch.int32, device=dev),
        torch.empty(len1 // bs1, dtype=torch.int32, device=dev),
        torch.zeros(1, dtype=torch.int32, device=dev),
        torch.empty(len2, dtype=torch.int32, device=dev),
        torch.empty(len2 // bs2, dtype=torch.int32, device=dev),
        torch.zeros(1, dtype=torch.int32, device=dev),
    )


def _ref_align(topk_ids, slot_of, num_experts, block_size, layer_idx, topk):
    """Small-batch reference on hit-only ids (ignore_invalid_experts)."""
    M = topk_ids.shape[0]
    numel = M * topk
    raw = topk_ids.reshape(-1).tolist()
    base = layer_idx * num_experts
    ids = [
        e if (0 <= e < num_experts and slot_of[base + e] >= 0) else -1
        for e in raw
    ]
    cnt = [0] * num_experts
    for e in ids:
        if 0 <= e < num_experts:
            cnt[e] += 1
    start = [0] * num_experts
    total = 0
    for e in range(num_experts):
        start[e] = total
        total += ((cnt[e] + block_size - 1) // block_size) * block_size
    sorted_ids = [numel] * total
    expert_ids = [-1] * (total // block_size)
    per = [0] * num_experts
    for r, e in enumerate(ids):
        if 0 <= e < num_experts:
            sorted_ids[start[e] + per[e]] = r
            per[e] += 1
    for e in range(num_experts):
        if cnt[e] == 0:
            continue
        mapped = slot_of[base + e]
        if mapped < 0:
            mapped = 0
        first = start[e] // block_size
        last = (start[e] + cnt[e] + block_size - 1) // block_size
        for b in range(first, last):
            expert_ids[b] = mapped
    return (
        torch.tensor(sorted_ids, dtype=torch.int32, device="cuda"),
        torch.tensor(expert_ids, dtype=torch.int32, device="cuda"),
        total,
    )


def _run_fused(fused_lib, M, topk_ids_cpu, slot_of_cpu, vault_on, bs1, bs2,
               bufs=None):
    num_experts = NUM_EXPERTS
    dev = "cuda"
    slot_of = torch.tensor(slot_of_cpu, dtype=torch.int32, device=dev)
    topk_ids = torch.tensor(topk_ids_cpu, dtype=torch.int32, device=dev)
    topk_weights = torch.zeros((M, TOPK), dtype=torch.float32, device=dev)
    hit_topk_ids = torch.empty((M, TOPK), dtype=torch.int32, device=dev)
    tok_hit_counts = torch.zeros(M, dtype=torch.int32, device=dev)
    usage = torch.zeros(num_experts, dtype=torch.int64, device=dev)
    last_step = torch.zeros(num_experts, dtype=torch.int64, device=dev)
    step_ptr = torch.zeros(1, dtype=torch.int64, device=dev)
    dev_seq = torch.zeros(2, dtype=torch.uint32, device=dev)
    stats = torch.zeros(512, dtype=torch.int64, device=dev)
    mailbox = torch.empty(16384, dtype=torch.uint8, device=dev)
    owner = torch.zeros(num_experts, dtype=torch.int32, device=dev)
    miss_count = torch.zeros(num_experts, dtype=torch.int32, device=dev)
    fetch_slots = torch.zeros(512, dtype=torch.int32, device=dev)
    fetch_experts = torch.zeros(512, dtype=torch.int32, device=dev)
    fetch_count = torch.zeros(1, dtype=torch.int32, device=dev)
    active_n_slots = torch.tensor([num_experts], dtype=torch.int32,
                                  device=dev)
    vault_slot_of = vault_dev_seq = vmb = None
    if vault_on:
        vault_slot_of = torch.zeros(num_experts, dtype=torch.int32,
                                    device=dev) - 1
        vault_slot_of[3] = 5
        vault_dev_seq = torch.zeros(2, dtype=torch.uint32, device=dev)
        vmb = torch.empty(32768, dtype=torch.uint8, device=dev)
    route_counts = torch.zeros(num_experts, dtype=torch.int64, device=dev)
    x = torch.zeros((M, K), dtype=torch.bfloat16, device=dev)
    num_routes = M * TOPK
    len1 = (
        num_routes * bs1
        if num_routes < num_experts
        else ((num_routes + num_experts * (bs1 - 1) + bs1 - 1) // bs1)
        * bs1
    )
    len2 = (
        num_routes * bs2
        if num_routes < num_experts
        else ((num_routes + num_experts * (bs2 - 1) + bs2 - 1) // bs2)
        * bs2
    )
    if bufs is None:
        sorted1, expert1, n1, sorted2, expert2, n2 = _make_bufs(
            M, bs1, bs2
        )
    else:
        sorted1, expert1, n1, sorted2, expert2, n2 = bufs
        assert sorted1.numel() >= len1 and sorted2.numel() >= len2
    stream = torch.cuda.current_stream(dev).cuda_stream

    def dp(t):
        return t.data_ptr() if t is not None else 0

    fused_lib.cuda_moe_launch_dispatch_fused(
        dp(x), dp(topk_ids), dp(topk_weights),
        dp(hit_topk_ids), dp(tok_hit_counts),
        dp(slot_of), dp(usage), dp(last_step), dp(step_ptr),
        dp(dev_seq), dp(stats), dp(mailbox),
        LAYER_IDX, num_experts, M, TOPK, K,
        dp(owner), dp(miss_count), dp(fetch_slots), dp(fetch_experts),
        dp(fetch_count), dp(active_n_slots),
        0, 0,
        dp(vault_slot_of), dp(vault_dev_seq), dp(vmb),
        0, dp(route_counts),
        0, 0,
        dp(sorted1), dp(expert1), dp(n1),
        bs1, bs2,
        dp(sorted2), dp(expert2), dp(n2),
        stream,
    )
    torch.cuda.synchronize(dev)
    return (hit_topk_ids, tok_hit_counts, n1, n2, sorted1, expert1,
            sorted2, expert2)


def _slot_of():
    slots = list(range(NUM_EXPERTS))
    slots[7] = -1
    slots[31] = -1
    return slots


def _made_ids(M, pattern, seed):
    rng = torch.Generator().manual_seed(seed)
    if pattern == "all-hit":
        ids = torch.randint(0, 40, (M, TOPK), generator=rng)
    elif pattern == "all-miss":
        ids = torch.randint(40, NUM_EXPERTS, (M, TOPK), generator=rng)
    else:
        ids = torch.randint(0, NUM_EXPERTS, (M, TOPK), generator=rng)
        ids[0, 0] = -1
        if M > 1:
            ids[1, 1] = NUM_EXPERTS + 5
    return ids.tolist()


@pytest.mark.parametrize("M", [1, 2, 4, 8])
@pytest.mark.parametrize("pattern", ["all-hit", "all-miss", "mixed"])
@pytest.mark.parametrize("vault_on", [False, True])
def test_fused_outputs_bit_exact(fused_lib, M, pattern, vault_on):
    slot_of = _slot_of()
    ids = _made_ids(M, pattern, 1000 + M * 10 + len(pattern)
                    + (7 if vault_on else 3))
    _, thc, n1, n2, s1, e1, s2, e2 = _run_fused(
        fused_lib, M, ids, slot_of, vault_on, BS1, BS2
    )
    r1 = _ref_align(torch.tensor(ids, device="cuda"), slot_of,
                     NUM_EXPERTS, BS1, LAYER_IDX, TOPK)
    assert int(n1.item()) == r1[2]
    assert torch.equal(s1[:r1[2]], r1[0])
    assert torch.equal(e1[: r1[2] // BS1], r1[1])
    assert torch.equal(
        s1[r1[2]:],
        torch.full((s1.numel() - r1[2],), M * TOPK, dtype=torch.int32,
                   device="cuda"),
    )
    assert torch.equal(
        e1[r1[2] // BS1:],
        torch.full((e1.numel() - r1[2] // BS1,), -1, dtype=torch.int32,
                   device="cuda"),
    )
    r2 = _ref_align(torch.tensor(ids, device="cuda"), slot_of,
                     NUM_EXPERTS, BS2, LAYER_IDX, TOPK)
    assert int(n2.item()) == r2[2]
    assert torch.equal(s2[:r2[2]], r2[0])
    assert torch.equal(e2[: r2[2] // BS2], r2[1])
    assert torch.equal(
        s2[r2[2]:],
        torch.full((s2.numel() - r2[2],), M * TOPK, dtype=torch.int32,
                   device="cuda"),
    )
    assert torch.equal(
        e2[r2[2] // BS2:],
        torch.full((e2.numel() - r2[2] // BS2,), -1, dtype=torch.int32,
                   device="cuda"),
    )
    flat = [e for row in ids for e in row]
    hits = sum(1 for e in flat if 0 <= e < NUM_EXPERTS
               and slot_of[e] >= 0)
    assert hits == int(thc.sum().item())


def test_fused_stateful_stale_buffers(fused_lib):
    """All-hits then all-misses reusing the same GPU buffers back-to-back."""
    slot_of = _slot_of()
    M = 8
    ids_hit = _made_ids(M, "all-hit", 777)
    ids_miss = _made_ids(M, "all-miss", 888)
    bufs = _make_bufs(M)
    for _rep in range(3):
        for _pat, ids in (("all-hit", ids_hit), ("all-miss", ids_miss),
                         ("all-hit", ids_hit)):
            _, _, n1, _, s1, e1, s2, e2 = _run_fused(
                fused_lib, M, ids, slot_of, False, BS1, BS2, bufs=bufs
            )
            assert s1.numel() % BS1 == 0
            assert s2.numel() % BS2 == 0
            r = _ref_align(torch.tensor(ids, device="cuda"), slot_of,
                           NUM_EXPERTS, BS1, LAYER_IDX, TOPK)
            assert int(n1.item()) == r[2]
            assert torch.equal(s1[:r[2]], r[0])
            assert torch.equal(e1[: r[2] // BS1], r[1])
            assert torch.equal(
                s1[r[2]:],
                torch.full((s1.numel() - r[2],), M * TOPK,
                           dtype=torch.int32, device="cuda"),
            )
            assert torch.equal(
                e1[r[2] // BS1:],
                torch.full((e1.numel() - r[2] // BS1,), -1,
                           dtype=torch.int32, device="cuda"),
            )


def test_real_fused_argtypes_match_c_signature(fused_lib):
    """Production ctypes binding must match the 41-param C launcher."""
    from vllm.models.mistral.mistral_large5.nvidia.humming_cpu_moe import (
        _load_or_build_lib,
    )
    lib = _load_or_build_lib()
    at = lib.cuda_moe_launch_dispatch_fused.argtypes
    assert len(at) == 41
    assert sum(1 for t in at if t is ctypes.c_void_p) == 30
    assert sum(1 for t in at if t is ctypes.c_int) == 11
