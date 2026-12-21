# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elastic expert-slot pools backed by CUDA VMM reservations."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import torch

from vllm.utils.extensible_tensor import granule_size, uint8_tensor_from_ptr
from vllm.utils.vmm_driver import get_vmm_driver

_ELASTIC_REGISTRY: dict[int, Any] = {}


def register_elastic_cache(device_index: int, cache: Any) -> None:
    """Bind the process-local elastic cache for ``device_index``."""
    _ELASTIC_REGISTRY[device_index] = cache


def get_elastic_cache(device_index: int) -> Any | None:
    """Return the process-local elastic cache for ``device_index``, if any."""
    return _ELASTIC_REGISTRY.get(device_index)


class HummingVmmPool:
    """Four fixed-VA CUDA VMM reservations grown as exact-granule slabs.

    Templates are per-expert tensors (one expert's shape/dtype per buffer).
    Active slots are mapped in slabs of ``slab_slots`` experts, sized so that
    each buffer's slab chunk is a multiple of the driver granularity; the
    virtual address of each buffer never moves.
    """

    def __init__(
        self,
        templates: list[torch.Tensor],
        base_slots: int,
        max_slots: int,
        device: torch.device,
    ) -> None:
        self.device = device
        self.dev_idx = device.index or 0
        self._driver = get_vmm_driver()
        self._driver.ensure_context(self.dev_idx)
        self._freed = False

        granule = granule_size(self.dev_idx)
        slot_bytes = [int(t.nbytes) for t in templates]
        # Slab size: lcm of per-buffer slot counts that align each slab chunk
        # with the driver granularity, so every slab commits exact granules.
        self.slab_slots = math.lcm(
            *(granule // math.gcd(granule, sb) for sb in slot_bytes)
        )
        self._slab_bytes = [sb * self.slab_slots for sb in slot_bytes]
        self.bytes_per_slab = sum(self._slab_bytes)

        base_slots = max(
            self.slab_slots, (base_slots // self.slab_slots) * self.slab_slots
        )
        max_slots = max(
            base_slots, (max_slots // self.slab_slots) * self.slab_slots
        )
        self.base_slots = base_slots
        self.max_slots = max_slots
        self.base_slabs = base_slots // self.slab_slots
        self.max_slabs = max_slots // self.slab_slots

        # Reserve VA and create typed tensor views over the full reservation.
        self._vas: list[int] = []
        self.pools: list[torch.Tensor] = []
        for i, t in enumerate(templates):
            nbytes = self.max_slabs * self._slab_bytes[i]
            va = self._driver.reserve(nbytes)
            self._vas.append(va)
            self.pools.append(
                uint8_tensor_from_ptr(va, nbytes, self.dev_idx)
                .view(t.dtype)
                .reshape((self.max_slots, *t.shape))
            )
        self.pool_w13, self.pool_w2, self.pool_s13, self.pool_s2 = self.pools

        self._slab_handles: list[tuple[int, int, int, int]] = []
        self.grow_slabs(self.base_slabs)
        assert len(self._slab_handles) == self.base_slabs

    @property
    def active_slabs(self) -> int:
        """Number of currently mapped slabs."""
        return len(self._slab_handles)

    @property
    def active_slots(self) -> int:
        """Number of currently mapped expert slots in each buffer."""
        return self.active_slabs * self.slab_slots

    @property
    def physical_bytes(self) -> int:
        """Total physically mapped bytes across all four buffers."""
        return self.active_slabs * self.bytes_per_slab

    def grow_slabs(self, n_slabs: int) -> int:
        """Map up to ``n_slabs`` new slabs, capped at ``max_slabs``.

        Returns the new active slot count. If a slab fails mid-way, its
        partial handles are unmapped and released before growth stops.
        """
        target = min(self.active_slabs + n_slabs, self.max_slabs)
        while self.active_slabs < target:
            idx = self.active_slabs
            handles: list[int] = []
            mapped: list[tuple[int, int, int]] = []
            try:
                for i in range(4):
                    try:
                        handle = self._driver.create(
                            self._slab_bytes[i], self.dev_idx
                        )
                    except RuntimeError:
                        # The VMM allocator cannot reuse memory idling in
                        # torch's caching allocator; return it, retry once.
                        torch.cuda.empty_cache()
                        handle = self._driver.create(
                            self._slab_bytes[i], self.dev_idx
                        )
                    handles.append(handle)
                    addr = self._vas[i] + idx * self._slab_bytes[i]
                    self._driver.map(addr, self._slab_bytes[i], handle)
                    mapped.append((i, addr, handle))
                    self._driver.set_access(
                        self._vas[i],
                        (idx + 1) * self._slab_bytes[i],
                        self.dev_idx,
                    )
            except RuntimeError:
                for i, addr, handle in mapped:
                    self._driver.unmap(addr, self._slab_bytes[i])
                    self._driver.release(handle)
                for handle in handles[len(mapped):]:
                    self._driver.release(handle)
                break
            self._slab_handles.append(tuple(handles))
        return self.active_slots

    def shrink_slabs(
        self, n_slabs: int, on_before_unmap: Callable[[int, int], None]
    ) -> int:
        """Unmap up to ``n_slabs`` trailing slabs, but never below the base.

        Calls ``on_before_unmap(new_slots, old_slots)`` before syncing and
        releasing the tail slabs, so callers can invalidate host/device state
        covering the freed slots. Returns the new active slot count.
        """
        target_slabs = max(self.base_slabs, self.active_slabs - n_slabs)
        if target_slabs >= self.active_slabs:
            return self.active_slots
        old_slots = self.active_slots
        new_slots = target_slabs * self.slab_slots
        on_before_unmap(new_slots, old_slots)
        torch.cuda.synchronize(self.device)
        while self.active_slabs > target_slabs:
            idx = self.active_slabs - 1
            handles = self._slab_handles.pop()
            for i in range(4):
                self._driver.unmap(
                    self._vas[i] + idx * self._slab_bytes[i],
                    self._slab_bytes[i],
                )
                self._driver.release(handles[i])
        return self.active_slots

    def free(self) -> None:
        """Unmap and release all physical memory and free the reservations."""
        if self._freed:
            return
        self._freed = True
        self._driver.ensure_context(self.dev_idx)
        if self._slab_handles:
            torch.cuda.synchronize(self.device)
        while self._slab_handles:
            idx = self.active_slabs - 1
            handles = self._slab_handles.pop()
            for i in range(4):
                self._driver.unmap(
                    self._vas[i] + idx * self._slab_bytes[i],
                    self._slab_bytes[i],
                )
                self._driver.release(handles[i])
        for i in range(4):
            self._driver.free_reserved(
                self._vas[i], self.max_slabs * self._slab_bytes[i]
            )
        self._vas = []
        self.pools = []
        self.pool_w13 = self.pool_w2 = None
        self.pool_s13 = self.pool_s2 = None

    def __del__(
        self,
        _suppress: Any = suppress,
        _is_finalizing: Any = sys.is_finalizing,
    ) -> None:
        # Bound as defaults: module globals may be gone at interpreter exit.
        if _suppress is None or _is_finalizing():
            return
        with _suppress(Exception):
            self.free()
