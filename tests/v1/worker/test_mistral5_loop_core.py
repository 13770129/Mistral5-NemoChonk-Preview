# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit & integration tests for W8-1 opt-in Mistral-5-Nano cycle-aligned looping."""

from __future__ import annotations

import types

import torch
import torch.nn as nn

from vllm.models.mistral.mistral_large5.nvidia.loop_core import (
    LoopCoreConfig,
    Mistral5LoopCoreController,
    apply_loop_pass2_moe_spec,
    apply_loop_pass2_topk_cap,
    get_loop_pass2_moe_spec_mask,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    SparseMQAImpl,
)


class _DummyGDPLayer(nn.Module):
    """Simulates a Mistral-5-Nano GDP block mutating conv/ssm state in-place."""

    def __init__(self, idx: int, num_slots: int = 8, dim: int = 16) -> None:
        super().__init__()
        self.idx = idx
        self.seen_block_inputs: list[object] = []
        self.conv_state = torch.randn(num_slots, dim, 4)
        self.ssm_state = torch.randn(num_slots, 2, 4, 4)
        self._meta = types.SimpleNamespace(
            spec_state_indices_tensor=torch.tensor([[1, 2, -1, -1]], dtype=torch.int32),
            state_indices_tensor=torch.tensor([1], dtype=torch.int32),
        )
        self.self_attn = types.SimpleNamespace(
            kv_cache=(self.conv_state, self.ssm_state),
            _metadata=lambda: self._meta,
        )
        self.mlp = types.SimpleNamespace(experts=object())

    def forward(self, positions, residual_streams, block_input):
        self.seen_block_inputs.append(block_input)
        # Mutate active slots 1 and 2 to prove snapshot/restore isolates Pass 2.
        self.conv_state[1] += 1.5
        self.conv_state[2] += 2.5
        self.ssm_state[1] -= 0.75
        self.ssm_state[2] -= 1.25
        out = residual_streams * 0.95 + 0.05 * (self.idx + 1)
        return out, f"prefetched_for_{self.idx + 1}"


class _DummySparseMQALayer(nn.Module):
    """Simulates a Core SparseMQA layer (L17 / L22) with shared topk buffer."""

    def __init__(self, idx: int, shared_topk: torch.Tensor) -> None:
        super().__init__()
        self.idx = idx
        self.seen_block_inputs: list[object] = []
        self.readonly_seen: list[bool] = []
        self.reused_topk_seen: list[bool] = []
        self.attn = types.SimpleNamespace(
            topk_indices_buffer=shared_topk,
            _loop_pass2_readonly_kv=False,
        )
        self.self_attn = types.SimpleNamespace(
            attn=self.attn,
            indexer=types.SimpleNamespace(_loop_pass2_readonly_kv=False),
            _loop_pass2_readonly_kv=False,
            _loop_pass2_reuse_topk=None,
            _loop_save_topk_buf=None,
        )
        self.mlp = types.SimpleNamespace(experts=object())

    def forward(self, positions, residual_streams, block_input):
        self.seen_block_inputs.append(block_input)
        self.readonly_seen.append(bool(self.self_attn._loop_pass2_readonly_kv))
        n = positions.shape[-1]
        reuse = self.self_attn._loop_pass2_reuse_topk
        self.reused_topk_seen.append(reuse is not None)
        if reuse is not None:
            self.attn.topk_indices_buffer[:n].copy_(reuse[:n])
        else:
            self.attn.topk_indices_buffer[:n].fill_(self.idx * 100)
            save = self.self_attn._loop_save_topk_buf
            if save is not None:
                save[:n].copy_(self.attn.topk_indices_buffer[:n])
        return residual_streams + 0.1 * self.idx, f"prefetched_for_{self.idx + 1}"


def test_default_env_is_off(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_MISTRAL5_LOOP_CORE", raising=False)
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.enabled is False


def test_exact_40l_cycle_aligned_defaults(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_MISTRAL5_LOOP_CORE", "1")
    cfg = LoopCoreConfig.from_env(40)
    assert cfg.enabled is True
    assert cfg.start_layer == 16
    assert cfg.end_layer == 26
    assert cfg.midpoint_layer == 20


def test_step0_gated_identity_gdp_isolation_and_block_input_reset() -> None:
    torch.manual_seed(7)
    shared_topk = torch.zeros((8, 16), dtype=torch.int32)
    layers = nn.ModuleList(
        [
            _DummyGDPLayer(0),
            _DummySparseMQALayer(1, shared_topk),
            _DummyGDPLayer(2),
            _DummySparseMQALayer(3, shared_topk),
            _DummyGDPLayer(4),
            _DummyGDPLayer(5),
        ]
    )
    cfg = LoopCoreConfig(
        enabled=True,
        mode="gated",
        start_layer=1,
        end_layer=5,
        midpoint_layer=2,
        decode_only=True,
        max_decode_tokens=8,
        reuse_topk=True,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    positions = torch.arange(4, dtype=torch.int64)
    x0 = torch.randn(4, 32)

    # Pass 1 over Core L1..L4
    ctrl.attach_pass1_topk_capture(layers, 4)
    entry = x0.clone()
    h = x0
    blk = "from_L0"
    mid = None
    for idx in range(1, 5):
        h, blk = layers[idx](positions, h, blk)
        if idx == cfg.midpoint_layer:
            mid = h.clone()
    ctrl.clear_pass1_topk_capture(layers)

    # Record exact Pass-1 GDP states after Pass 1 finishes.
    gdp2_conv_p1 = layers[2].conv_state.clone()
    gdp2_ssm_p1 = layers[2].ssm_state.clone()
    gdp4_conv_p1 = layers[4].conv_state.clone()
    gdp4_ssm_p1 = layers[4].ssm_state.clone()

    merged, next_blk = ctrl.run_pass2(
        layers, positions, entry, h, blk, pass1_mid_streams=mid
    )

    # 1. Exact 0.0 step-0 identity (zero-init UpLoopOutputGate).
    assert torch.equal(merged, h)
    # 2. Wide-residual block_input=None on Pass-2 entry (L1), midpoint exit (L3),
    #    and Coda exit (next_blk).
    assert layers[1].seen_block_inputs == ["from_L0", None]
    assert layers[3].seen_block_inputs[1] is None
    assert next_blk is None
    # 3. GDP conv_state & ssm_state restored bit-for-bit to exact Pass-1 state!
    assert torch.equal(layers[2].conv_state, gdp2_conv_p1)
    assert torch.equal(layers[2].ssm_state, gdp2_ssm_p1)
    assert torch.equal(layers[4].conv_state, gdp4_conv_p1)
    assert torch.equal(layers[4].ssm_state, gdp4_ssm_p1)
    # 4. SparseMQA layers ran read-only KV + reused saved Pass-1 topk indices,
    #    and all Pass-2 flags were cleanly cleared afterwards!
    assert layers[1].readonly_seen == [False, True]
    assert layers[1].reused_topk_seen == [False, True]
    assert layers[3].readonly_seen == [False, True]
    assert layers[3].reused_topk_seen == [False, True]
    assert layers[1].self_attn._loop_pass2_readonly_kv is False
    assert layers[1].attn._loop_pass2_readonly_kv is False
    assert layers[2].mlp._loop_pass2_active is False


def test_prefill_batch_skips_pass2_when_decode_only() -> None:
    shared_topk = torch.zeros((16, 8), dtype=torch.int32)
    layers = nn.ModuleList([_DummyGDPLayer(0), _DummySparseMQALayer(1, shared_topk)])
    cfg = LoopCoreConfig(
        enabled=True, start_layer=0, end_layer=2, midpoint_layer=0,
        decode_only=True, max_decode_tokens=8,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    positions = torch.arange(16, dtype=torch.int64)
    x = torch.randn(16, 32)
    out, blk = ctrl.run_pass2(layers, positions, x, x, "keep_blk")
    assert out is x
    assert blk == "keep_blk"
    assert ctrl.total_pass2_runs == 0


def test_conditional_halting_skips_when_below_threshold() -> None:
    shared_topk = torch.zeros((8, 8), dtype=torch.int32)
    layers = nn.ModuleList([_DummyGDPLayer(0), _DummySparseMQALayer(1, shared_topk)])
    cfg = LoopCoreConfig(
        enabled=True, start_layer=0, end_layer=2, midpoint_layer=0,
        conditional=True, halt_threshold=0.5,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    positions = torch.arange(4, dtype=torch.int64)
    x = torch.randn(4, 32)
    # Default halting_router bias is -2.0 -> sigmoid(-2.0) ~ 0.119 < 0.5 -> skip!
    out, blk = ctrl.run_pass2(layers, positions, x, x, "keep_blk")
    assert out is x
    assert blk == "keep_blk"
    assert ctrl.total_decode_calls == 1
    assert ctrl.total_pass2_runs == 0


def test_sparse_mqa_readonly_kv_skips_cache_write() -> None:
    impl = object.__new__(SparseMQAImpl)
    impl.is_fp8 = True
    layer = types.SimpleNamespace(_loop_pass2_readonly_kv=True)
    # Passing None kv_cache would crash if do_kv_cache_update did not return early.
    impl.do_kv_cache_update(layer, None, None, None, None)


def test_moe_spec_mask_and_pass2_topk_cap() -> None:
    # 8 experts; only experts [1, 3, 5, 7] resident on GPU 0 (slot >= 0).
    slot_of = torch.tensor([-1, 0, -1, 1, -1, 2, -1, 3], dtype=torch.int32)
    cache = types.SimpleNamespace(num_experts=8, slot_of=slot_of, _remote_vault=None)
    fe = types.SimpleNamespace(_expert_cache=cache, _cache_layer_idx=0)
    mlp = types.SimpleNamespace(
        _loop_pass2_moe_spec=True,
        _loop_pass2_allow_vault=False,
        _get_humming_fe=lambda: fe,
        experts=types.SimpleNamespace(top_k=4),
    )
    logits = torch.zeros((2, 8), dtype=torch.float32)
    masked = apply_loop_pass2_moe_spec(logits, mlp)
    assert (masked[:, [0, 2, 4, 6]] == -1e9).all()
    assert (masked[:, [1, 3, 5, 7]] == 0.0).all()

    # Underfilled cache (< top_k GPU-resident experts) must NOT mask all logits
    # to -1e9 (prevents 0/0 NaNs during cold dummy warmup).
    empty_slot_of = torch.full((8,), -1, dtype=torch.int32)
    empty_cache = types.SimpleNamespace(
        num_experts=8, slot_of=empty_slot_of, _remote_vault=None
    )
    empty_fe = types.SimpleNamespace(_expert_cache=empty_cache, _cache_layer_idx=0)
    empty_mlp = types.SimpleNamespace(
        _loop_pass2_moe_spec=True,
        _loop_pass2_allow_vault=False,
        _get_humming_fe=lambda: empty_fe,
        experts=types.SimpleNamespace(top_k=4),
    )
    unmasked = apply_loop_pass2_moe_spec(logits, empty_mlp)
    assert torch.equal(unmasked, logits)

    # Pass-2 top-k cap: keep top-4 of 8, preserve shape & weight sum & pad rows.
    w = torch.tensor(
        [[0.1, 0.4, 0.2, 0.3, 0.05, 0.15, 0.25, 0.35], [0.0] * 8],
        dtype=torch.float32,
    )
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [-1] * 8], dtype=torch.int32)
    nw, nids = apply_loop_pass2_topk_cap(w, ids, pass2_top_k=4)
    assert nw.shape == w.shape and nids.shape == ids.shape
    assert set(nids[0, :4].tolist()) == {1, 7, 3, 6}
    assert (nids[0, 4:] == -1).all()
    assert torch.allclose(nw[0].sum(), w[0].sum(), atol=1e-5)
    assert (nids[1] == -1).all() and (nw[1] == 0.0).all()


def test_non_spec_decode_gdp_slots_snapshot_and_restore() -> None:
    gdp = _DummyGDPLayer(0)
    gdp._meta = types.SimpleNamespace(
        non_spec_state_indices_tensor=torch.tensor([1, 2, 5, 6], dtype=torch.int32),
        num_decodes=2,
    )
    layers = nn.ModuleList([gdp])
    cfg = LoopCoreConfig(enabled=True, start_layer=0, end_layer=1, midpoint_layer=0)
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    conv_before = gdp.conv_state.clone()
    ssm_before = gdp.ssm_state.clone()
    ctrl.run_pass2(
        layers, torch.arange(2), torch.randn(2, 32), torch.randn(2, 32), None
    )
    assert torch.equal(gdp.conv_state, conv_before)
    assert torch.equal(gdp.ssm_state, ssm_before)


def test_exception_in_pass2_still_restores_gdp_and_clears_flags() -> None:
    class _BoomLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = None
            self.mlp = None

        def forward(self, positions, residual_streams, block_input):
            raise RuntimeError("boom")

    gdp = _DummyGDPLayer(0)
    layers = nn.ModuleList([gdp, _BoomLayer()])
    cfg = LoopCoreConfig(enabled=True, start_layer=0, end_layer=2, midpoint_layer=0)
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    conv_before = gdp.conv_state.clone()
    ssm_before = gdp.ssm_state.clone()
    try:
        ctrl.run_pass2(
            layers, torch.arange(4), torch.randn(4, 32), torch.randn(4, 32), None
        )
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert torch.equal(gdp.conv_state, conv_before)
    assert torch.equal(gdp.ssm_state, ssm_before)
    assert gdp.mlp._loop_pass2_active is False


def test_adapter_save_load_roundtrip(tmp_path) -> None:
    cfg = LoopCoreConfig(enabled=True, start_layer=16, end_layer=26, midpoint_layer=20)
    c1 = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    with torch.no_grad():
        c1.output_gate.w_up.weight.fill_(0.25)
    p = str(tmp_path / "loop_adapters.safetensors")
    c1.save_adapters(p)

    c2 = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    assert (c2.output_gate.w_up.weight == 0.0).all()
    c2.load_adapters(p)
    assert torch.equal(c2.output_gate.w_up.weight, c1.output_gate.w_up.weight)


def test_moe_spec_score_space_blocks_positive_bias_disallowed_experts() -> None:
    # 8 experts; only [1, 3, 5, 7] are GPU0-resident. Disallowed experts [0, 2, 4, 6]
    # have huge positive router biases (+10.0) that would defeat logit-only masking
    # under router_bias_space="score" (keys = sigmoid(logits) + bias).
    slot_of = torch.tensor([-1, 0, -1, 1, -1, 2, -1, 3], dtype=torch.int32)
    cache = types.SimpleNamespace(num_experts=8, slot_of=slot_of, _remote_vault=None)
    fe = types.SimpleNamespace(_expert_cache=cache, _cache_layer_idx=0)
    mlp = types.SimpleNamespace(
        _loop_pass2_moe_spec=True,
        _loop_pass2_allow_vault=False,
        _get_humming_fe=lambda: fe,
        experts=types.SimpleNamespace(top_k=4),
    )
    logits = torch.full((2, 8), 0.1, dtype=torch.float32)
    biases = torch.tensor([10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0])
    mask_out = get_loop_pass2_moe_spec_mask(mlp)
    assert mask_out is not None
    masked_logits = apply_loop_pass2_moe_spec(logits, mlp)
    masked_biases = biases.masked_fill(mask_out, -1e9)
    _, topk_ids = sigmoid_bias_routing(
        torch.zeros((2, 4)),
        masked_logits,
        topk=4,
        renormalize=True,
        router_biases=masked_biases,
        routed_scale=1.0,
        bias_space="score",
    )
    assert set(topk_ids[0].tolist()) == {1, 3, 5, 7}
    assert set(topk_ids[1].tolist()) == {1, 3, 5, 7}


def test_collect_gdp_active_slots_skips_zero_counts_and_includes_prefill() -> None:
    # Pure spec-decode (num_decodes=0) with a large stale non_spec buffer must NOT
    # snapshot the unused non_spec buffer; prefill_state_indices must be included
    # when num_prefills > 0.
    meta = types.SimpleNamespace(
        num_spec_decodes=1,
        spec_state_indices_tensor=torch.tensor(
            [[2, 3, -1, -1], [99, 98, 97, 96]], dtype=torch.int32
        ),
        num_decodes=0,
        non_spec_state_indices_tensor=torch.arange(10, 42, dtype=torch.int32),
        num_prefills=2,
        prefill_state_indices=torch.tensor([5, 6, 77, 88], dtype=torch.int32),
    )
    gdp = types.SimpleNamespace(_metadata=lambda: meta)
    slots = Mistral5LoopCoreController._collect_gdp_active_slots(gdp)
    assert slots is not None
    # Expect spec row 0 ([2, 3, 0, 0] after clamp) + prefill[:2] ([5, 6]) only.
    assert slots.tolist() == [2, 3, 0, 0, 5, 6]


def test_indexer_readonly_flag_and_preallocate_buffers() -> None:
    shared_topk = torch.zeros((16, 8), dtype=torch.int32)
    idx_obj = types.SimpleNamespace(_loop_pass2_readonly_kv=False)
    layer = _DummySparseMQALayer(0, shared_topk)
    layer.self_attn.indexer = idx_obj
    layers = nn.ModuleList([layer])
    cfg = LoopCoreConfig(
        enabled=True,
        start_layer=0,
        end_layer=1,
        midpoint_layer=0,
        decode_only=True,
        max_decode_tokens=8,
        reuse_topk=True,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    ctrl.preallocate_buffers(layers)
    assert 0 in ctrl._saved_topk and ctrl._saved_topk[0].shape == (8, 8)
    ctrl._set_pass2_flags(layers, True)
    assert idx_obj._loop_pass2_readonly_kv is True
    ctrl._set_pass2_flags(layers, False)
    assert idx_obj._loop_pass2_readonly_kv is False


def test_load_weights_exempts_loop_core_parameters(monkeypatch) -> None:
    from vllm.models.mistral.mistral_large5.nvidia import model as ml5_model

    cfg = LoopCoreConfig(enabled=True, start_layer=16, end_layer=26, midpoint_layer=20)
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    expected = {f"model._loop_core.{k}" for k, _ in ctrl.named_parameters()}
    # 13 base gate/bridge/router params + 10*2 WidePass2LayerAdapter params.
    assert len(expected) == 33

    class _DummyLoader:
        def __init__(self, _model) -> None:
            pass

        def load_weights(self, _weights, mapper=None) -> set[str]:
            return {"model.embed_tokens.weight"}

    monkeypatch.setattr(ml5_model, "AutoWeightsLoader", _DummyLoader)
    monkeypatch.delenv("VLLM_DFLOAT11_LM_HEAD", raising=False)
    monkeypatch.delenv("VLLM_DFLOAT11_TRUNK", raising=False)
    monkeypatch.delenv("VLLM_DFLOAT11_LATENT", raising=False)
    monkeypatch.delenv("VLLM_BF16_ROUTER_WEIGHT", raising=False)

    stub = object.__new__(ml5_model.MistralLarge5ForCausalLM)
    stub.lm_head = object()
    stub.model = types.SimpleNamespace(_loop_core=ctrl, layers=[])
    stub._prepare_weights = lambda w: w
    stub._packed_weights_mapper = lambda: None
    loaded = stub.load_weights([])
    assert expected.issubset(loaded)


def test_set_pass2_flags_skips_wait_event_when_not_deferred_in_current_capture() -> (
    None
):
    # Regression for BreakableCUDAGraphCapture cudaErrorInvalidValue on
    # cuStreamWaitEvent: when _defer_promo_now() is False or c_idx is not in
    # _deferred_promo_layers, _set_pass2_flags must NOT touch wait_event.
    class _ForbiddenEvent:
        def wait(self, *_a, **_kw):
            raise AssertionError("wait_event must not be called outside FULL defer")

    cache = types.SimpleNamespace(
        _defer_promo_join=True,
        _defer_promo_now=lambda: False,
        _deferred_promo_layers=set(),
        _promo_ev_done_layers=[_ForbiddenEvent()],
        device=types.SimpleNamespace(type="cuda"),
    )
    fe = types.SimpleNamespace(_expert_cache=cache, _cache_layer_idx=0)
    class _StubLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = None
            self.mlp = types.SimpleNamespace(
                experts=object(), _get_humming_fe=lambda: fe
            )

    layers = nn.ModuleList([_StubLayer()])
    cfg = LoopCoreConfig(enabled=True, start_layer=0, end_layer=1, midpoint_layer=0)
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    ctrl._set_pass2_flags(layers, True)
    assert cache._loop_pass2_active is True
    ctrl._set_pass2_flags(layers, False)
    assert cache._loop_pass2_active is False


def test_w83_layer_adapters_and_router_bias_step0_and_trained() -> None:
    torch.manual_seed(17)
    cfg = LoopCoreConfig(
        enabled=True,
        start_layer=0,
        end_layer=2,
        midpoint_layer=0,
        adapter_rank=8,
        router_bias_enabled=True,
    )
    ctrl = Mistral5LoopCoreController(
        cfg, hidden_size=16, num_residual_streams=2, num_experts=8
    )

    class _StubMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = None
            self.mlp = types.SimpleNamespace(
                experts=types.SimpleNamespace(top_k=2),
                gate=types.SimpleNamespace(out_features=8),
                _loop_pass2_moe_spec=False,
                _loop_pass2_allow_vault=False,
                _loop_pass2_router_bias=None,
                _get_humming_fe=lambda: None,
            )

        def forward(self, positions, h, block_input):
            return h + 0.1, block_input

    layers = nn.ModuleList([_StubMoELayer(), _StubMoELayer()])
    ctrl.preallocate_buffers(layers)
    assert set(ctrl.router_biases.keys()) == {"0", "1"}

    # Step 0: layer adapter w_up == 0 and router_bias == 0 -> exact identity
    x = torch.randn(3, 32, dtype=torch.bfloat16)
    out_ad = ctrl.layer_adapters["0"](x, 2)
    assert torch.equal(out_ad, x)

    ctrl._set_pass2_flags(layers, True)
    logits = torch.zeros(2, 8, dtype=torch.float32)
    assert torch.equal(apply_loop_pass2_moe_spec(logits, layers[0].mlp), logits)

    # Non-zero trained router bias & layer adapter actively steer Pass 2
    with torch.no_grad():
        ctrl.router_biases["0"][3] = 5.0
        ctrl.layer_adapters["0"].w_up.weight.fill_(0.5)
    steered = apply_loop_pass2_moe_spec(logits, layers[0].mlp)
    assert steered[0, 3].item() == 5.0 and steered[0, 0].item() == 0.0
    assert not torch.equal(ctrl.layer_adapters["0"](x, 2), x)
    ctrl._set_pass2_flags(layers, False)
    assert layers[0].mlp._loop_pass2_router_bias is None


def test_w83_conditional_2graph_hysteresis_and_force_modes() -> None:
    cfg = LoopCoreConfig(
        enabled=True,
        start_layer=0,
        end_layer=1,
        midpoint_layer=0,
        conditional=True,
        halt_threshold=0.5,
        halt_threshold_off=0.35,
        min_loop_rounds=2,
        adapter_rank=4,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)

    # Below threshold -> stays Pass-1
    assert ctrl._update_hysteresis(0.20) is False
    # Crosses threshold -> activates Pass-2 with 2 sticky rounds
    assert ctrl._update_hysteresis(0.60) is True
    assert ctrl._update_hysteresis(0.10) is True  # sticky 1
    assert ctrl._update_hysteresis(0.10) is True  # sticky 2
    # Hysteresis band [0.35, 0.50) holds active
    assert ctrl._update_hysteresis(0.40) is True
    # Drops below halt_threshold_off -> returns to Pass-1
    assert ctrl._update_hysteresis(0.30) is False

    # _force_pass2_mode="pass1" skips Core layers and preserves block_input
    class _ForbiddenLayer(nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("pass1 mode must not re-run Core layers")

    layers = nn.ModuleList([_ForbiddenLayer()])
    pos = torch.arange(4)
    s1 = torch.randn(4, 32)
    sentinel_bi = ("keep_me",)
    ctrl._force_pass2_mode = "pass1"
    out_s, out_bi = ctrl.run_pass2(layers, pos, s1, s1, sentinel_bi)
    assert out_s is s1 and out_bi is sentinel_bi
    assert 0.0 < float(ctrl._halt_prob_gpu.item()) < 1.0
    ctrl._force_pass2_mode = None


def test_w83_observe_prefill_exit_overwrites_stale_pending_seed() -> None:
    cfg = LoopCoreConfig(
        enabled=True,
        start_layer=0,
        end_layer=1,
        midpoint_layer=0,
        conditional=True,
        halt_threshold=0.5,
        halt_threshold_off=0.35,
        min_loop_rounds=1,
        adapter_rank=4,
    )
    ctrl = Mistral5LoopCoreController(cfg, hidden_size=16, num_residual_streams=2)
    # Chunk 1 (low prob -> False) leaves _halt_d2h_pending=True.
    with torch.no_grad():
        ctrl.halting_router.fc2.bias.fill_(-4.0)
    ctrl.observe_prefill_exit(torch.zeros(1, 32))
    assert ctrl._halt_d2h_pending is True
    assert float(ctrl._halt_prob_cpu.item()) < 0.1

    # Chunk 2 (high prob -> True) must overwrite the pending seed via force=True.
    with torch.no_grad():
        ctrl.halting_router.fc2.bias.fill_(4.0)
    ctrl.observe_prefill_exit(torch.zeros(1, 32))
    assert ctrl.decide_next_pass2() is True
    assert ctrl._last_halt_prob > 0.9
