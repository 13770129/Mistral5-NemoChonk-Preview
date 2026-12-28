# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-pass layer-major MoE prefill engine (0 extra persistent VRAM)."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch


def is_layer_major_prefill_enabled() -> bool:
    return os.getenv(
        "VLLM_HUMMING_LAYER_MAJOR_PREFILL", "0"
    ).strip().lower() in ("1", "true", "yes")


def layer_major_chunk_size() -> int:
    return max(512, int(os.getenv("VLLM_HUMMING_LAYER_MAJOR_CHUNK", "4096")))


class LayerMajorMoEPrefill:
    """Stages long-prompt hidden states in pinned host RAM and marches
    1 MoE layer across all sub-chunks before advancing to layer L+1 so
    each non-vault offloaded expert streams over PCIe ONCE per layer."""

    def __init__(
        self,
        device: torch.device,
        chunk_size: int | None = None,
    ) -> None:
        self.device = device
        self.chunk_size = chunk_size or layer_major_chunk_size()

    def run(
        self,
        hidden_states: torch.Tensor,
        layer_fns: list[Callable[[torch.Tensor, int, int], torch.Tensor]],
        *,
        on_layer_start: Callable[[int], None] | None = None,
        on_layer_end: Callable[[int], None] | None = None,
    ) -> torch.Tensor:
        """Execute `layer_fns[l](x_chunk_gpu, start, end)` layer-major.

        Args:
            hidden_states: `[T, H]` tensor (CPU or GPU). Moved to pinned CPU
                buffer when `T > chunk_size` so peak GPU activation VRAM stays
                bounded to `chunk_size` rows.
            layer_fns: Per-layer callables transforming `[c, H]` GPU tensors.
        """
        t_total = hidden_states.shape[0]
        cs = self.chunk_size
        if t_total <= cs:
            x = hidden_states.to(self.device, non_blocking=True)
            for l_idx, fn in enumerate(layer_fns):
                if on_layer_start is not None:
                    on_layer_start(l_idx)
                x = fn(x, 0, t_total)
                if on_layer_end is not None:
                    on_layer_end(l_idx)
            return x

        host_buf = torch.empty(
            hidden_states.shape,
            dtype=hidden_states.dtype,
            pin_memory=True,
        )
        host_buf.copy_(hidden_states, non_blocking=False)

        for l_idx, fn in enumerate(layer_fns):
            if on_layer_start is not None:
                on_layer_start(l_idx)
            for start in range(0, t_total, cs):
                end = min(start + cs, t_total)
                x_gpu = host_buf[start:end].to(self.device, non_blocking=True)
                y_gpu = fn(x_gpu, start, end)
                host_buf[start:end].copy_(y_gpu, non_blocking=False)
            if on_layer_end is not None:
                on_layer_end(l_idx)

        return host_buf.to(self.device, non_blocking=False)
