# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static hot-expert compaction and route-frequency dump helpers for ML5 MTP."""

from __future__ import annotations

import atexit
import dataclasses
import gc
import json
import os
import signal

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Module-level registry of active dumpers so atexit/SIGTERM can flush them all.
_active_dumpers: list = []
_term_handler_installed = False


def _dump_all() -> None:
    for dumper in _active_dumpers:
        try:
            dumper()
        except Exception:
            logger.exception("MTP hot-expert frequency dump failed")


def _install_term_dump() -> None:
    """Flush frequency dumps on SIGTERM, then re-raise with the default handler."""
    global _term_handler_installed
    if _term_handler_installed:
        return
    prev = signal.getsignal(signal.SIGTERM)
    if (
        prev is not signal.SIG_DFL
        and prev is not signal.default_int_handler
        and prev is not None
    ):
        return  # Someone else owns SIGTERM; don't clobber.

    def _handler(signum, frame):
        _dump_all()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, _handler)
    _term_handler_installed = True


def maybe_attach_mtp_route_counter(mtp) -> None:
    """Wrap each MTP MoE router to accumulate per-expert selection counts."""
    if getattr(mtp, "_mtp_route_counter_attached", False):
        return
    path = os.getenv("VLLM_MTP_HOT_FREQ_DUMP", "").strip()
    if not path:
        return
    if int(os.environ.get("VLLM_MTP_STATIC_HOT_EXPERTS", "0") or 0) > 0:
        return

    from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE

    counters: dict[int, torch.Tensor] = {}
    call_count = [0]

    def make_dumper() -> None:
        if len(counters) == 1:
            arr = next(iter(counters.values())).detach().cpu().numpy()
        else:
            arr = np.stack([c.detach().cpu().numpy() for c in counters.values()])
        tmp = f"{path}.{os.getpid()}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, path)

    def maybe_dump() -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        call_count[0] += 1
        if call_count[0] % 16 == 0:
            make_dumper()

    for i in range(mtp.config.num_hidden_layers):
        layer = mtp.model.layers[str(mtp.layer_offset + i)]
        if not isinstance(getattr(layer, "mlp", None), MistralLatentMoE):
            continue
        router = layer.mlp.experts.router
        e = int(layer.mlp.experts.routed_experts.w13_weight.shape[0])
        counts = torch.zeros(
            e,
            dtype=torch.int64,
            device=layer.mlp.experts.routed_experts.w13_weight.device,
        )
        orig = router.select_experts

        def wrapped(*args, _orig=orig, _counts=counts, **kwargs):
            w, ids = _orig(*args, **kwargs)
            flat = ids.reshape(-1).to(torch.int64)
            safe = flat.clamp(min=0)
            _counts.scatter_add_(0, safe, (flat >= 0).to(torch.int64))
            maybe_dump()
            return w, ids

        router.select_experts = wrapped
        counters[i] = counts

    _active_dumpers.append(make_dumper)
    atexit.register(make_dumper)
    _install_term_dump()
    mtp._mtp_route_counter_attached = True
    logger.info(
        "VLLM_MTP_HOT_FREQ_DUMP=%s: route counter attached to %d MTP layer(s)",
        path,
        len(counters),
    )


def _load_hot_profile(profile_path: str, layer_idx: int, num_layers: int, e: int):
    """Load a dumped frequency profile; 1-D per layer, or 2-D stacked by layer."""
    arr = np.load(profile_path)
    if arr.ndim == 1:
        scores = arr
    elif arr.ndim == 2 and arr.shape[0] == num_layers:
        scores = arr[layer_idx]
    else:
        raise ValueError(f"unexpected profile shape {arr.shape}")
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape[0] != e:
        raise ValueError(f"profile length {scores.shape[0]} != E={e}")
    return scores


def _calibrate_hot_scores(mlp, bias_space: str, e: int, topk: int):
    """Deterministic gate-based calibration of per-expert hotness scores."""
    w = mlp.gate.weight.detach().float()
    g = torch.Generator(device=w.device).manual_seed(0)
    x = torch.randn(
        (8192, w.shape[1]), generator=g, device=w.device, dtype=torch.float32
    )
    logits = x @ w.T
    bias = (
        mlp.router_biases.detach().float()
        if getattr(mlp, "router_biases", None) is not None
        else None
    )
    if bias_space == "logit" and bias is not None:
        keys = logits + bias
    else:
        keys = torch.sigmoid(logits) + (bias if bias is not None else 0)
    top = keys.topk(topk, dim=-1).indices
    counts = torch.bincount(top.reshape(-1), minlength=e).float()
    return counts.cpu().numpy()


def _hot_expert_scores(
    mlp, bias_space: str, e: int, topk: int, layer_idx: int, num_layers: int
):
    profile_path = os.getenv("VLLM_MTP_HOT_PROFILE", "").strip()
    if profile_path:
        try:
            return _load_hot_profile(profile_path, layer_idx, num_layers, e)
        except Exception:
            logger.warning(
                "VLLM_MTP_HOT_PROFILE=%s unusable for MTP layer %d; "
                "falling back to gate calibration",
                profile_path,
                layer_idx,
                exc_info=True,
            )
    return _calibrate_hot_scores(mlp, bias_space, e, topk)


def maybe_compact_mtp_hot_experts(mtp) -> None:
    """Compact each MTP MoE layer to the top-K hottest experts."""
    if getattr(mtp, "_mtp_hot_compacted", False):
        return
    k = int(os.environ.get("VLLM_MTP_STATIC_HOT_EXPERTS", "0") or 0)
    if k <= 0:
        return

    import vllm.utils.humming as _hm
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE

    num_layers = mtp.config.num_hidden_layers
    for i in range(num_layers):
        layer = mtp.model.layers[str(mtp.layer_offset + i)]
        if not isinstance(getattr(layer, "mlp", None), MistralLatentMoE):
            continue
        mlp = layer.mlp
        runner = mlp.experts
        routed = runner.routed_experts
        if routed.expert_map is not None:
            raise RuntimeError(
                "VLLM_MTP_STATIC_HOT_EXPERTS does not support expert parallelism"
            )
        qm = routed.quant_method
        fe = qm.moe_kernel.fused_experts
        if not isinstance(fe, HummingIndexedExperts):
            raise RuntimeError(
                "VLLM_MTP_STATIC_HOT_EXPERTS requires a HummingIndexedExperts "
                f"MTP expert kernel, got {type(fe).__name__}"
            )

        e = int(routed.w13_weight.shape[0])
        topk = int(runner.router.top_k)
        if k >= e:
            continue
        if k < topk:
            raise ValueError(
                f"VLLM_MTP_STATIC_HOT_EXPERTS={k} must satisfy "
                f"top_k={topk} <= K <= E={e}"
            )

        rf = getattr(runner.router, "custom_routing_function", None)
        bias_space = getattr(rf, "keywords", {}).get("bias_space", "logit")
        scores = _hot_expert_scores(mlp, bias_space, e, topk, i, num_layers)
        idx_np = np.lexsort((np.arange(e), -scores))[:k]
        idx = torch.as_tensor(idx_np, dtype=torch.long, device=mlp.gate.weight.device)

        names = ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
        for base in ("w13", "w2"):
            for suffix in ("weight_scale_2", "zero_point", "bias"):
                name = f"{base}_{suffix}"
                t = getattr(routed, name, None)
                if isinstance(t, torch.Tensor) and t.ndim > 0 and t.shape[0] == e:
                    names.append(name)
        old = [getattr(routed, n) for n in names]
        old_bytes = sum(t.nbytes for t in old)
        new = [t.detach().index_select(0, idx).contiguous() for t in old]
        new_bytes = sum(t.nbytes for t in new)
        for name, new_t in zip(names, new):
            setattr(routed, name, torch.nn.Parameter(new_t, requires_grad=False))
        del old

        mlp.gate.weight.data = mlp.gate.weight.data.index_select(0, idx).contiguous()
        if hasattr(mlp.gate, "output_size"):
            mlp.gate.output_size = k
        if hasattr(mlp.gate, "output_partition_sizes"):
            mlp.gate.output_partition_sizes = [k]
        if mlp.router_biases is not None:
            mlp.router_biases.data = mlp.router_biases.data.index_select(
                0, idx
            ).contiguous()

        for cfg in (runner.moe_config, routed.moe_config, fe.moe_config):
            cfg.num_experts = k
            cfg.num_local_experts = k
            cfg.num_logical_experts = k
        routed.global_num_experts = k
        routed.local_num_experts = k
        runner.router.global_num_experts = k
        fe.num_experts = k
        fe.global_num_experts = k

        new_hc = {
            n: dataclasses.replace(c, num_experts=k)
            for n, c in fe.humming_configs.items()
        }
        fe.humming_configs.clear()
        fe.humming_configs.update(new_hc)
        if getattr(routed, "humming_configs", None) is not None:
            routed.humming_configs.clear()
            routed.humming_configs.update(new_hc)

        qm_hc = getattr(qm, "humming_configs", None)
        if isinstance(qm_hc, dict):
            qm_hc.clear()
            qm_hc.update(new_hc)

        new_qc = qm.get_fused_moe_quant_config(routed)
        qm.moe_quant_config = new_qc
        fe.quant_config = new_qc

        cc = fe.compute_config
        fe.w13_tuning_config = _hm.get_heuristics_config(
            layer_config=new_hc["w13"],
            use_f16_accum=cc["use_f16_accum"],
            use_batch_invariant=cc["use_batch_invariant"],
            gemm_type=fe.humming_gemm_type(),
        )
        fe.w2_tuning_config = _hm.get_heuristics_config(
            layer_config=new_hc["w2"],
            use_f16_accum=cc["use_f16_accum"],
            use_batch_invariant=cc["use_batch_invariant"],
            gemm_type=fe.humming_gemm_type(),
        )
        fe.w13_tuning_config_str = json.dumps(fe.w13_tuning_config)
        fe.w2_tuning_config_str = json.dumps(fe.w2_tuning_config)

        logger.info(
            "VLLM_MTP_STATIC_HOT_EXPERTS=%d: compacted MTP layer %d experts "
            "%d -> %d (saved %.1f MiB), hot=%s",
            k,
            i,
            e,
            k,
            (old_bytes - new_bytes) / 1024**2,
            idx_np[:16].tolist(),
        )

    gc.collect()
    torch.accelerator.empty_cache()
    mtp._mtp_hot_compacted = True
