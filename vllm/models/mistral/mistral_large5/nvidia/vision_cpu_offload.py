# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in layer-by-layer pinned-RAM streaming offload for Pixtral Vision.

When `VLLM_MISTRAL_VISION_CPU_OFFLOAD=1` is set on CUDA, all parameters of
`vision_encoder`, `pre_mm_projector_norm`, `patch_merger`, and
`vision_language_adapter` (~3.11 GiB) are moved to pinned host RAM right after
`load_weights()` (before vLLM profiles available KV cache memory), permanently
freeing ~3.11 GiB of HBM for KV cache.

During `embed_multimodal()`, stages stream pinned-RAM -> GPU on a dedicated
CUDA copy stream double-buffered one stage ahead (~100 MiB/stage, ~200 MiB peak
transient VRAM, zero KV eviction, 100% bit-exact outputs).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)


class VisionStreamingOffload:
    """Double-buffered stage-wise pinned-RAM streaming for Pixtral Vision."""

    def __init__(self, model: nn.Module) -> None:
        self._model = model
        self._device: torch.device | None = None
        self._copy_stream: torch.cuda.Stream | None = None
        self._stages: list[list[nn.Module]] = []
        # Per-stage list of (module, attr_name, is_param, pinned_cpu_tensor)
        self._stage_tensors: list[list[tuple[nn.Module, str, bool, torch.Tensor]]] = []
        self._prefetched: dict[int, list[torch.Tensor]] = {}
        self._prefetch_events: dict[int, torch.cuda.Event] = {}
        self._wrapped: list[tuple[nn.Module, Any]] = []
        self._in_encode: bool = False
        self.active: bool = False

    def _collect_stages(self) -> list[list[nn.Module]]:
        m = self._model
        stages: list[list[nn.Module]] = []
        ve = getattr(m, "vision_encoder", None)
        if ve is None:
            return stages

        # Stage 0: patch_conv + ln_pre
        s0: list[nn.Module] = []
        for attr in ("patch_conv", "ln_pre"):
            sub = getattr(ve, attr, None)
            if isinstance(sub, nn.Module):
                s0.append(sub)
        if s0:
            stages.append(s0)

        # Stages 1..N: individual ViT transformer layers (~100 MiB each)
        transformer = getattr(ve, "transformer", None)
        layers = getattr(transformer, "layers", None) if transformer is not None else None
        if layers is not None:
            for layer in layers:
                stages.append([layer])

        # Final stage: pre_mm_projector_norm + patch_merger + vision_language_adapter
        tail: list[nn.Module] = []
        for attr in ("pre_mm_projector_norm", "patch_merger", "vision_language_adapter"):
            sub = getattr(m, attr, None)
            if isinstance(sub, nn.Module):
                tail.append(sub)
        if tail:
            stages.append(tail)

        return stages

    def _remove_hooks(self) -> None:
        for mod, orig_fwd in self._wrapped:
            mod.forward = orig_fwd
        self._wrapped.clear()

    def offload(self) -> None:
        """Move all Pixtral Vision weights to pinned CPU RAM and install hooks."""
        if not torch.cuda.is_available():
            return
        self._remove_hooks()
        self._stages = self._collect_stages()
        self._stage_tensors = []
        if not self._stages:
            self.active = False
            return

        total_bytes = 0
        dev: torch.device | None = None
        seen: set[int] = set()

        for mods in self._stages:
            entries: list[tuple[nn.Module, str, bool, torch.Tensor]] = []
            for root in mods:
                for sub in root.modules():
                    for pname, param in list(sub._parameters.items()):
                        if param is None or param.is_meta or id(param) in seen:
                            continue
                        seen.add(id(param))
                        if param.device.type == "cuda":
                            dev = param.device
                        total_bytes += param.numel() * param.element_size()
                        pinned = param.detach().to("cpu", non_blocking=False).pin_memory()
                        param.data = pinned
                        entries.append((sub, pname, True, pinned))
                    for bname, buf in list(sub._buffers.items()):
                        if buf is None or buf.is_meta or id(buf) in seen:
                            continue
                        seen.add(id(buf))
                        if buf.device.type == "cuda":
                            dev = buf.device
                        total_bytes += buf.numel() * buf.element_size()
                        pinned = buf.detach().to("cpu", non_blocking=False).pin_memory()
                        sub._buffers[bname] = pinned
                        entries.append((sub, bname, False, pinned))
            self._stage_tensors.append(entries)

        if total_bytes == 0:
            self._stages = []
            self._stage_tensors = []
            self.active = False
            logger.info(
                "VLLM_MISTRAL_VISION_CPU_OFFLOAD=1: no materialized vision weights on this rank; skipping."
            )
            return

        self._device = dev if dev is not None else torch.device("cuda", torch.cuda.current_device())
        self._copy_stream = torch.cuda.Stream(device=self._device)
        self._install_hooks()
        self.active = True
        torch.cuda.empty_cache()
        logger.info(
            "VLLM_MISTRAL_VISION_CPU_OFFLOAD=1 active: offloaded %.2f GiB across "
            "%d Pixtral Vision stages to pinned host RAM.",
            total_bytes / (1024**3),
            len(self._stages),
        )

    def _install_hooks(self) -> None:
        # Wrap .forward directly (bypasses @support_torch_compile __call__ overrides
        # that skip PyTorch forward_pre_hooks).
        for idx, mods in enumerate(self._stages):
            if idx == 0:
                # Stage 0 (~1.5 MiB: patch_conv + ln_pre) stays on GPU during encode()
                # so `vision_encoder.device` stays CUDA; restored in encode() finally.
                continue
            if len(mods) == 1:
                mod = mods[0]
                orig_fwd = mod.forward

                def _make_wrapped(stage_idx: int, orig: Any):
                    def _wrapped(*args: Any, **kwargs: Any) -> Any:
                        if not self._in_encode:
                            return orig(*args, **kwargs)
                        self._bind_stage_gpu(stage_idx)
                        self._start_prefetch(stage_idx + 1)
                        try:
                            return orig(*args, **kwargs)
                        finally:
                            self._restore_stage_cpu(stage_idx)

                    return _wrapped

                mod.forward = _make_wrapped(idx, orig_fwd)
                self._wrapped.append((mod, orig_fwd))
            else:
                # Multi-module tail stage (pre_mm_projector_norm, patch_merger, adapter):
                # bind on first module call, restore in encode() finally.
                for sub_i, mod in enumerate(mods):
                    orig_fwd = mod.forward

                    def _make_tail_wrapped(stage_idx: int, orig: Any):
                        def _wrapped(*args: Any, **kwargs: Any) -> Any:
                            if self._in_encode and not self._stage_is_bound(stage_idx):
                                self._bind_stage_gpu(stage_idx)
                                self._start_prefetch(stage_idx + 1)
                            return orig(*args, **kwargs)

                        return _wrapped

                    mod.forward = _make_tail_wrapped(idx, orig_fwd)
                    self._wrapped.append((mod, orig_fwd))

    def _start_prefetch(self, stage_idx: int) -> None:
        if stage_idx >= len(self._stage_tensors) or stage_idx in self._prefetched:
            return
        assert self._copy_stream is not None and self._device is not None
        gpu_tensors: list[torch.Tensor] = []
        with torch.cuda.stream(self._copy_stream):
            for _sub, _name, _is_param, pinned in self._stage_tensors[stage_idx]:
                gpu_tensors.append(pinned.to(self._device, non_blocking=True))
            ev = torch.cuda.Event()
            ev.record(self._copy_stream)
        self._prefetched[stage_idx] = gpu_tensors
        self._prefetch_events[stage_idx] = ev

    def _bind_stage_gpu(self, stage_idx: int) -> None:
        if stage_idx not in self._prefetched:
            self._start_prefetch(stage_idx)
        ev = self._prefetch_events.pop(stage_idx)
        torch.cuda.current_stream(self._device).wait_event(ev)
        gpu_tensors = self._prefetched.pop(stage_idx)
        for (sub, name, is_param, _pinned), g in zip(
            self._stage_tensors[stage_idx], gpu_tensors
        ):
            if is_param:
                sub._parameters[name].data = g
            else:
                sub._buffers[name] = g

    def _stage_is_bound(self, stage_idx: int) -> bool:
        entries = self._stage_tensors[stage_idx]
        if not entries:
            return True
        sub, name, is_param, _ = entries[0]
        t = sub._parameters[name] if is_param else sub._buffers[name]
        return t is not None and t.device.type == "cuda"

    def _restore_stage_cpu(self, stage_idx: int) -> None:
        for sub, name, is_param, pinned in self._stage_tensors[stage_idx]:
            if is_param:
                sub._parameters[name].data = pinned
            else:
                sub._buffers[name] = pinned

    def _make_pre_hook(self, stage_idx: int):
        def _pre(_mod: nn.Module, _inp: Any) -> None:
            if not self._in_encode:
                return
            self._bind_stage_gpu(stage_idx)
            # Double-buffer next stage H2D on copy_stream while compute runs
            self._start_prefetch(stage_idx + 1)

        return _pre

    def _make_post_hook(self, stage_idx: int):
        def _post(_mod: nn.Module, _inp: Any, _out: Any) -> None:
            if not self._in_encode:
                return
            self._restore_stage_cpu(stage_idx)

        return _post

    def encode(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Run `fn(*args, **kwargs)` with double-buffered stage streaming."""
        if not self.active:
            return fn(*args, **kwargs)
        self._in_encode = True
        try:
            # Stage 0 must be on GPU before VisionTransformer.forward checks self.device
            self._bind_stage_gpu(0)
            self._start_prefetch(1)
            return fn(*args, **kwargs)
        finally:
            self._in_encode = False
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
            for idx in range(len(self._stage_tensors)):
                self._restore_stage_cpu(idx)
            self._prefetched.clear()
            self._prefetch_events.clear()
