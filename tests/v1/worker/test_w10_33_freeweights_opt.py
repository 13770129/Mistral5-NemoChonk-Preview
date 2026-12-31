# SPDX-License-Identifier: Apache-2.0
"""W10-33 bit-exactness, CUDA-graph, and state-cache tests for freeweights."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.models.mistral.mistral5.nvidia.freeweights import (
    MistralLarge5FreeweightsModelState,
    apply_freeweights,
    apply_freeweights_pair,
    load_freeweights_layer_basis,
)
from vllm.models.mistral.mistral5.nvidia.model import Mistral5DecoderLayer


def _make_orthonormal_basis(
    h: int, r: int, device: str, dtype: torch.dtype, col_major: bool = True
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(1234 + h * 7 + r)
    raw = torch.randn((h, r), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    if col_major:
        return q.float().t().to(device=device, dtype=dtype).contiguous().t()
    return q.float().to(device=device, dtype=dtype).contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["project", "project-pos"])
@pytest.mark.parametrize("col_major", [True, False])
@pytest.mark.parametrize("m", [1, 4, 8, 37, 256])
@pytest.mark.parametrize("r", [1, 3, 8])
def test_apply_freeweights_bit_exact_fast_vs_legacy(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    col_major: bool,
    m: int,
    r: int,
) -> None:
    torch.manual_seed(42 + m + r)
    h = 3072
    x = torch.randn((m, h), device="cuda", dtype=torch.bfloat16)
    basis_ref = _make_orthonormal_basis(h, r, "cuda", torch.bfloat16, col_major=False)
    basis_test = (
        basis_ref.t().contiguous().t() if col_major else basis_ref.clone()
    )
    if col_major:
        assert basis_test.shape == (h, r)
        assert basis_test.stride(0) == 1
        assert basis_test.stride(1) == h

    # Mixed strengths including 0.0, 1.0, fractional, negative
    pattern = [0.0, 1.0, 0.5, 0.0, -0.75, 1.0, 0.0, 0.25]
    s_buf = torch.tensor(
        [pattern[i % len(pattern)] for i in range(m)],
        device="cuda",
        dtype=torch.float32,
    )

    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "0")
    ref = apply_freeweights(
        x.clone(), basis_ref, 1.0, mode=mode, strength_buf=s_buf, inplace=True
    )

    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    x_in = x.clone()
    out_ip = apply_freeweights(
        x_in, basis_test, 1.0, mode=mode, strength_buf=s_buf, inplace=True
    )
    assert out_ip.data_ptr() == x_in.data_ptr()
    assert torch.equal(ref, out_ip)

    out_oop = apply_freeweights(
        x.clone(), basis_test, 1.0, mode=mode, strength_buf=s_buf, inplace=False
    )
    assert torch.equal(ref, out_oop)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["project", "project-pos"])
@pytest.mark.parametrize("col_major", [True, False])
@pytest.mark.parametrize("m", [1, 4, 8, 37, 64])
@pytest.mark.parametrize("r", [1, 3, 8])
@pytest.mark.parametrize("s_kind", ["all_zero", "all_one", "mixed"])
def test_apply_freeweights_pair_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    col_major: bool,
    m: int,
    r: int,
    s_kind: str,
) -> None:
    torch.manual_seed(99 + m + r)
    h = 3072
    x1 = torch.randn((m, h), device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn((m, h), device="cuda", dtype=torch.bfloat16)
    basis_ref = _make_orthonormal_basis(h, r, "cuda", torch.bfloat16, col_major=False)
    basis_test = (
        basis_ref.t().contiguous().t() if col_major else basis_ref.clone()
    )

    if s_kind == "all_zero":
        s_buf = torch.zeros((m,), device="cuda", dtype=torch.float32)
    elif s_kind == "all_one":
        s_buf = torch.ones((m,), device="cuda", dtype=torch.float32)
    else:
        s_buf = torch.tensor(
            [0.0 if i % 2 == 0 else 0.5 for i in range(m)],
            device="cuda",
            dtype=torch.float32,
        )

    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "0")
    ref1 = apply_freeweights(
        x1.clone(), basis_ref, 1.0, mode=mode, strength_buf=s_buf, inplace=False
    )
    ref2 = apply_freeweights(
        x2.clone(), basis_ref, 1.0, mode=mode, strength_buf=s_buf, inplace=False
    )

    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    a1, a2 = x1.clone(), x2.clone()
    o1, o2 = apply_freeweights_pair(
        a1, a2, basis_test, 1.0, mode=mode, strength_buf=s_buf, inplace=True
    )
    assert o1.data_ptr() == a1.data_ptr()
    assert o2.data_ptr() == a2.data_ptr()
    assert torch.equal(ref1, o1)
    assert torch.equal(ref2, o2)

    # Aliasing safety (x1 is x2) for BOTH inplace=False and inplace=True
    for ip in (False, True):
        aliased = x1.clone()
        ao1, ao2 = apply_freeweights_pair(
            aliased, aliased, basis_test, 1.0, mode=mode,
            strength_buf=s_buf, inplace=ip,
        )
        assert torch.equal(ref1, ao1)
        assert torch.equal(ref1, ao2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_apply_freeweights_overlapping_and_strided_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping slices and non-contiguous row strides must be bit-exact."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    torch.manual_seed(777)
    h, r = 3072, 3
    basis = _make_orthonormal_basis(h, r, "cuda", torch.bfloat16, col_major=True)

    # 1) Overlapping slices sharing storage with inplace=True & s=0.5
    buf = torch.randn((6, h), device="cuda", dtype=torch.bfloat16)
    s_half = torch.full((4,), 0.5, device="cuda", dtype=torch.float32)
    ref_v1 = apply_freeweights(buf[:4].clone(), basis, 1.0, strength_buf=s_half)
    ref_v2 = apply_freeweights(buf[2:6].clone(), basis, 1.0, strength_buf=s_half)
    ov1, ov2 = apply_freeweights_pair(
        buf[:4], buf[2:6], basis, 1.0, strength_buf=s_half, inplace=True
    )
    assert torch.equal(ref_v1, ov1)
    assert torch.equal(ref_v2, ov2)

    # 2) Mismatched empty x1 with non-empty x2 must still project x2
    x_empty = torch.empty((0, h), device="cuda", dtype=torch.bfloat16)
    x_nonempty = torch.randn((4, h), device="cuda", dtype=torch.bfloat16)
    ref_ne = apply_freeweights(x_nonempty.clone(), basis, 1.0, strength_buf=s_half)
    oe, one = apply_freeweights_pair(
        x_empty, x_nonempty.clone(), basis, 1.0, strength_buf=s_half, inplace=True
    )
    assert oe.shape == (0, h)
    assert torch.equal(ref_ne, one)

    # 3) Non-contiguous row stride (big[:, :H]) for inplace=False and inplace=True
    big1 = torch.randn((8, 2 * h), device="cuda", dtype=torch.bfloat16)
    big2 = torch.randn((8, 2 * h), device="cuda", dtype=torch.bfloat16)
    s8 = torch.tensor(
        [0.0, 1.0, 0.5, 0.0, 1.0, 0.25, 0.0, 1.0],
        device="cuda",
        dtype=torch.float32,
    )
    ref_s1 = apply_freeweights(big1[:, :h].contiguous(), basis, 1.0, strength_buf=s8)
    ref_s2 = apply_freeweights(big2[:, :h].contiguous(), basis, 1.0, strength_buf=s8)

    # Out-of-place on strided slices
    oop1 = apply_freeweights(big1[:, :h], basis, 1.0, strength_buf=s8, inplace=False)
    assert torch.equal(ref_s1, oop1)
    poop1, poop2 = apply_freeweights_pair(
        big1[:, :h], big2[:, :h], basis, 1.0, strength_buf=s8, inplace=False
    )
    assert torch.equal(ref_s1, poop1)
    assert torch.equal(ref_s2, poop2)

    # In-place on strided slices must not corrupt columns [H : 2*H]
    big1_ip = big1.clone()
    big2_ip = big2.clone()
    pip1, pip2 = apply_freeweights_pair(
        big1_ip[:, :h], big2_ip[:, :h], basis, 1.0, strength_buf=s8, inplace=True
    )
    assert torch.equal(ref_s1, pip1)
    assert torch.equal(ref_s2, pip2)
    assert torch.equal(big1[:, h:], big1_ip[:, h:])
    assert torch.equal(big2[:, h:], big2_ip[:, h:])

    # 4) Special floats (-0.0, inf, nan) preserved bit-identically in pair kernel
    x_spec1 = torch.tensor(
        [[-0.0, float("inf"), float("-inf"), float("nan")] + [1.5] * (h - 4)],
        device="cuda",
        dtype=torch.bfloat16,
    )
    x_spec2 = x_spec1.clone()
    bits1 = x_spec1.view(torch.int16).clone()
    bits2 = x_spec2.view(torch.int16).clone()
    s0 = torch.zeros((1,), device="cuda", dtype=torch.float32)
    ps1, ps2 = apply_freeweights_pair(
        x_spec1, x_spec2, basis, 1.0, strength_buf=s0, inplace=True
    )
    assert torch.equal(ps1.view(torch.int16), bits1)
    assert torch.equal(ps2.view(torch.int16), bits2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_apply_freeweights_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    h, r = 3072, 3
    basis = _make_orthonormal_basis(h, r, "cuda", torch.bfloat16, col_major=True)

    # Empty M=0
    x0 = torch.empty((0, h), device="cuda", dtype=torch.bfloat16)
    assert apply_freeweights(x0, basis, 1.0, inplace=True).shape == (0, h)
    p0, q0 = apply_freeweights_pair(x0, x0, basis, 1.0, inplace=True)
    assert p0.shape == (0, h) and q0.shape == (0, h)

    # Scalar strength=0.0 with no strength_buf -> exact no-op
    x = torch.randn((4, h), device="cuda", dtype=torch.bfloat16)
    x_orig = x.clone()
    out = apply_freeweights(x, basis, 0.0, strength_buf=None, inplace=True)
    assert torch.equal(out, x_orig)

    # Special values (-0.0, inf, nan) preserved bit-identically when s == 0.0
    x_spec = torch.tensor(
        [[-0.0, float("inf"), float("-inf"), float("nan")] + [1.5] * (h - 4)],
        device="cuda",
        dtype=torch.bfloat16,
    )
    x_spec_bits = x_spec.view(torch.int16).clone()
    s_zero = torch.zeros((1,), device="cuda", dtype=torch.float32)
    out_spec = apply_freeweights(
        x_spec, basis, 1.0, strength_buf=s_zero, inplace=True
    )
    assert torch.equal(out_spec.view(torch.int16), x_spec_bits)

    # Fallback path (H > 8192 or CPU)
    x_cpu = torch.randn((3, 64), dtype=torch.float32)
    b_cpu = _make_orthonormal_basis(64, 3, "cpu", torch.float32, col_major=True)
    out_cpu = apply_freeweights(x_cpu, b_cpu, 1.0, inplace=True)
    ref_cpu = x_cpu - (x_cpu @ b_cpu) @ b_cpu.t()
    assert torch.allclose(out_cpu, ref_cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cudagraph_capture_and_dynamic_strength_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Captured graph must dynamically obey strength_buf flips (0.0 <-> 1.0)."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    h, r, m = 3072, 3, 4
    basis = _make_orthonormal_basis(h, r, "cuda", torch.bfloat16, col_major=True)
    x0_src = torch.randn((m, h), device="cuda", dtype=torch.bfloat16)
    x1_src = torch.randn((m, h), device="cuda", dtype=torch.bfloat16)
    x2_src = torch.randn((m, h), device="cuda", dtype=torch.bfloat16)

    x0 = x0_src.clone()
    x1 = x1_src.clone()
    x2 = x2_src.clone()
    s_buf = torch.zeros((m,), device="cuda", dtype=torch.float32)

    # Verify _can_skip_freeweights_eager returns False during CUDA graph capture
    dummy_layer = Mistral5DecoderLayer.__new__(Mistral5DecoderLayer)
    dummy_layer._fw_all_zero_ref = [True]
    assert dummy_layer._can_skip_freeweights_eager(True) is True

    # Warmup
    apply_freeweights(x0.clone(), basis, 1.0, strength_buf=s_buf, inplace=True)
    apply_freeweights_pair(
        x1.clone(), x2.clone(), basis, 1.0, strength_buf=s_buf, inplace=True
    )
    torch.accelerator.synchronize()

    capture_skip_seen = []
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        capture_skip_seen.append(dummy_layer._can_skip_freeweights_eager(True))
        apply_freeweights(x0, basis, 1.0, strength_buf=s_buf, inplace=True)
        apply_freeweights_pair(
            x1, x2, basis, 1.0, strength_buf=s_buf, inplace=True
        )
    assert capture_skip_seen == [False]

    # Replay 1: all zeros -> exact identity
    x0.copy_(x0_src)
    x1.copy_(x1_src)
    x2.copy_(x2_src)
    s_buf.zero_()
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(x0, x0_src)
    assert torch.equal(x1, x1_src)
    assert torch.equal(x2, x2_src)

    # Replay 2: mixed [0.0, 1.0, 0.5, 0.0] -> exact match to eager reference
    s_mix = torch.tensor([0.0, 1.0, 0.5, 0.0], device="cuda", dtype=torch.float32)
    x0.copy_(x0_src)
    x1.copy_(x1_src)
    x2.copy_(x2_src)
    s_buf.copy_(s_mix)
    g.replay()
    torch.accelerator.synchronize()

    ref0 = apply_freeweights(x0_src.clone(), basis, 1.0, strength_buf=s_mix)
    ref1 = apply_freeweights(x1_src.clone(), basis, 1.0, strength_buf=s_mix)
    ref2 = apply_freeweights(x2_src.clone(), basis, 1.0, strength_buf=s_mix)
    assert torch.equal(x0, ref0)
    assert torch.equal(x1, ref1)
    assert torch.equal(x2, ref2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prepare_inputs_cache_and_all_zero_transitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify prepare_inputs version cache, H2D skip, invalidation, and all_zero."""
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state = MistralLarge5FreeweightsModelState.__new__(
        MistralLarge5FreeweightsModelState
    )
    state.max_num_reqs = 4
    state._fw_default_strength = 1.0
    state._req_fw_strength = np.full(4, 1.0, dtype=np.float32)
    state._fw_strength_buf = torch.full(
        (64,), 1.0, dtype=torch.float32, device="cuda"
    )
    state._fw_strength_cpu = torch.full(
        (64,), 1.0, dtype=torch.float32, pin_memory=True
    )
    state._fw_strength_cpu_np = state._fw_strength_cpu.numpy()
    state._fw_all_zero = [False]
    state._fw_last_state = None

    copy_calls = [0]
    orig_buf = state._fw_strength_buf

    class _CountingBuf:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        @property
        def shape(self):
            return self._t.shape

        def __getitem__(self, slc):
            sub = self._t[slc]

            class _Sub:
                def copy_(self, src, non_blocking=False):
                    copy_calls[0] += 1
                    return sub.copy_(src, non_blocking=non_blocking)

            return _Sub()

    state._fw_strength_buf = _CountingBuf(orig_buf)  # type: ignore[assignment]

    # Patch MambaHybridModelState.prepare_inputs to a simple no-op
    monkeypatch.setattr(
        MistralLarge5FreeweightsModelState.__bases__[0],
        "prepare_inputs",
        lambda self, ib, rs: {},
    )

    def _batch(n_pad: int, n_tok: int, qsl: list[int], idx: list[int]):
        return SimpleNamespace(
            num_tokens_after_padding=n_pad,
            num_tokens=n_tok,
            num_reqs=len(idx),
            query_start_loc_np=np.array(qsl, dtype=np.int32),
            idx_mapping_np=np.array(idx, dtype=np.int32),
        )

    # Req 0 = base (0.0), Req 1 = uncensored (1.0)
    state._req_fw_strength[0] = 0.0
    state._req_fw_strength[1] = 1.0

    # 1) First call: single base req -> cache miss, uploads 0.0, all_zero=True
    state.prepare_inputs(_batch(8, 4, [0, 4], [0]), None)
    assert copy_calls[0] == 1
    assert state._fw_all_zero == [True]
    assert torch.equal(orig_buf[:8].cpu(), torch.zeros(8))

    # 2) Identical decode round -> cache HIT, zero H2D copy!
    state.prepare_inputs(_batch(8, 4, [0, 4], [0]), None)
    assert copy_calls[0] == 1
    assert state._fw_all_zero == [True]

    # 3) Switch req_index 0 to uncensored (1.0) -> cache MISS, all_zero=False
    state._req_fw_strength[0] = 1.0
    state.prepare_inputs(_batch(8, 4, [0, 4], [0]), None)
    assert copy_calls[0] == 2
    assert state._fw_all_zero == [False]
    assert torch.equal(
        orig_buf[:8].cpu(), torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    )

    # 4) Mixed 2-req batch (req 0 = 0.0, req 1 = 1.0) -> cache MISS, all_zero=False
    state._req_fw_strength[0] = 0.0
    state.prepare_inputs(_batch(8, 6, [0, 4, 6], [0, 1]), None)
    assert copy_calls[0] == 3
    assert state._fw_all_zero == [False]
    assert torch.equal(
        orig_buf[:8].cpu(), torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    )

    # 5) Identical 2-req batch -> cache HIT
    state.prepare_inputs(_batch(8, 6, [0, 4, 6], [0, 1]), None)
    assert copy_calls[0] == 3

    # 6) Shrink then re-grow n_pad -> must re-upload both times
    state.prepare_inputs(_batch(4, 4, [0, 4], [0]), None)
    assert copy_calls[0] == 4
    assert state._fw_all_zero == [True]
    state.prepare_inputs(_batch(8, 6, [0, 4, 6], [0, 1]), None)
    assert copy_calls[0] == 5
    assert state._fw_all_zero == [False]

    # 7) Rollback VLLM_FREEWEIGHTS_FAST=0 -> always uploads and sets all_zero=False
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "0")
    state.prepare_inputs(_batch(4, 4, [0, 4], [0]), None)
    assert copy_calls[0] == 6
    assert state._fw_all_zero == [False]
    state.prepare_inputs(_batch(4, 4, [0, 4], [0]), None)
    assert copy_calls[0] == 7

    # 8) Round-trip back to FAST=1
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    state.prepare_inputs(_batch(4, 4, [0, 4], [0]), None)
    assert copy_calls[0] == 8
    assert state._fw_all_zero == [True]

    # 9) num_reqs == 0, q1 <= q0, and qsl gaps must zero uncovered slots cleanly
    state._req_fw_strength[0] = 1.0
    state.prepare_inputs(_batch(8, 8, [0, 8], [0]), None)
    assert torch.equal(orig_buf[:8].cpu(), torch.ones(8))

    state.prepare_inputs(_batch(8, 4, [0], []), None)
    assert state._fw_all_zero == [True]
    assert torch.equal(orig_buf[:8].cpu(), torch.zeros(8))

    state.prepare_inputs(_batch(8, 8, [0, 8], [0]), None)
    state.prepare_inputs(_batch(8, 4, [0, 0], [0]), None)
    assert state._fw_all_zero == [True]
    assert torch.equal(orig_buf[:8].cpu(), torch.zeros(8))

    state.prepare_inputs(_batch(8, 8, [0, 8], [0]), None)
    state._req_fw_strength[0] = 0.0
    state.prepare_inputs(_batch(8, 8, [2, 6], [0]), None)
    assert state._fw_all_zero == [True]
    assert torch.equal(orig_buf[:8].cpu(), torch.zeros(8))

    # 10) buf_size clamping (raw_n_pad > 64) must force all_zero=False
    state._req_fw_strength[0] = 0.0
    state.prepare_inputs(_batch(128, 64, [0, 64], [0]), None)
    assert state._fw_all_zero == [False]

    # 11) add_request & prepare_dummy_inputs
    monkeypatch.setattr(
        MistralLarge5FreeweightsModelState.__bases__[0],
        "add_request",
        lambda self, idx, data: None,
    )
    monkeypatch.setattr(
        MistralLarge5FreeweightsModelState.__bases__[0],
        "prepare_dummy_inputs",
        lambda self, *a, **kw: None,
    )
    req_data = SimpleNamespace(
        sampling_params=SimpleNamespace(extra_args={"freeweights_strength": 0.25})
    )
    state.add_request(2, req_data)
    assert float(state._req_fw_strength[2]) == pytest.approx(0.25)

    state._fw_all_zero[0] = True
    state.prepare_dummy_inputs(1, 4)
    assert state._fw_all_zero == [False]


def test_can_skip_freeweights_eager_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.models.mistral.mistral5.nvidia.model as m5_model

    layer = Mistral5DecoderLayer.__new__(Mistral5DecoderLayer)
    layer._fw_all_zero_ref = None
    assert layer._can_skip_freeweights_eager(False) is False

    layer._fw_all_zero_ref = [False]
    assert layer._can_skip_freeweights_eager(False) is False

    layer._fw_all_zero_ref = [True]
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")
    assert layer._can_skip_freeweights_eager(False) is True

    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "0")
    assert layer._can_skip_freeweights_eager(False) is False
    monkeypatch.setenv("VLLM_FREEWEIGHTS_FAST", "1")

    monkeypatch.setattr(m5_model, "in_piecewise_cudagraph", lambda: True)
    assert layer._can_skip_freeweights_eager(False) is False
    monkeypatch.setattr(m5_model, "in_piecewise_cudagraph", lambda: False)

    monkeypatch.setattr(
        m5_model.BreakableCUDAGraphCapture, "is_active", staticmethod(lambda: True)
    )
    assert layer._can_skip_freeweights_eager(False) is False
    monkeypatch.setattr(
        m5_model.BreakableCUDAGraphCapture, "is_active", staticmethod(lambda: False)
    )

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert layer._can_skip_freeweights_eager(False) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_load_freeweights_layer_basis_col_major(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from safetensors.torch import save_file

    sf_path = tmp_path / "fw_test.safetensors"
    torch.manual_seed(7)
    save_file({"block.8": torch.randn(3072, 3, dtype=torch.float32)}, str(sf_path))
    monkeypatch.setenv("VLLM_FREEWEIGHTS_PATH", str(sf_path))
    monkeypatch.setenv("VLLM_FREEWEIGHTS_STRENGTH", "1.0")
    monkeypatch.setenv("VLLM_FREEWEIGHTS_MODE", "project")

    b = load_freeweights_layer_basis(8, device="cuda", dtype=torch.bfloat16)
    assert b is not None
    assert b.shape == (3072, 3)
    assert b.stride(0) == 1
    assert b.stride(1) == 3072
    assert b.t().is_contiguous()
    # Orthonormality check
    gram = b.float().t() @ b.float()
    assert torch.allclose(gram, torch.eye(3, device="cuda"), atol=2e-2)
