# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from
# https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/utils/offloader.py
"""Base classes for model parameter offloading."""

import ctypes
import mmap
import os
import sys

from abc import ABC, abstractmethod
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.platform_utils import is_pin_memory_available

if TYPE_CHECKING:
    from vllm.config import OffloadConfig

logger = init_logger(__name__)


def should_pin_memory() -> bool:
    """Check if pinned memory should be used for weight offloading.

    Combines the platform capability check with the user override env var.
    On unified-memory systems (e.g. GH200) pinned memory eats into GPU
    memory, so users can disable it via VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY.
    """
    return (
        is_pin_memory_available() and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY
    )


class _ThpPinnedBacking:
    """Backing resources for a transparent-huge-page-pinned CPU tensor."""

    def __init__(self, cpu_tensor: torch.Tensor, mv: memoryview, mm: Any,
                 registered_chunks: list[tuple[int, int]]):
        self._cpu_tensor = cpu_tensor
        self._mv = mv
        self._mm = mm
        self._registered_chunks = registered_chunks

    def __del__(self):
        try:
            del self._cpu_tensor
        except Exception:
            pass
        try:
            del self._mv
        except Exception:
            pass
        try:
            cudart = torch.cuda.cudart()
            for addr, _ in self._registered_chunks:
                try:
                    cudart.cudaHostUnregister(addr)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            self._mm.close()
        except Exception:
            pass


def copy_to_pinned_cpu_tensor(
    src: torch.Tensor, pin_memory: bool
) -> tuple[torch.Tensor, Any | None]:
    """Copy ``src`` to a CPU tensor, optionally pinned.

    When possible, uses a 2 MiB-aligned anonymous mmap with MADV_HUGEPAGE so
    the copy faults in transparent huge pages, and pins the whole buffer with
    CUDA as one contiguous memobj. On any failure, falls back to torch's
    standard pinned allocation.
    """
    if (
        pin_memory
        and sys.platform == "linux"
        and src.nbytes >= 2 * 1024 * 1024
        and os.getenv("VLLM_OFFLOAD_HUGEPAGE", "1").strip().lower()
        not in ("0", "false", "no")
    ):
        mm = None
        mv = None
        cpu_tensor = None
        registered_chunks = []
        cudart = None
        try:
            mm = mmap.mmap(
                -1,
                src.nbytes + 2 * 1024 * 1024,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            offset = (-base) % (2 * 1024 * 1024)
            aligned_addr = base + offset
            ctypes.CDLL("libc.so.6").madvise(
                ctypes.c_void_p(aligned_addr),
                ctypes.c_size_t(src.nbytes),
                14,
            )
            mv = memoryview(mm)[offset:offset + src.nbytes]
            cpu_tensor = (
                torch.frombuffer(mv, dtype=torch.uint8)
                .view(src.dtype)
                .reshape(src.shape)
            )
            cpu_tensor.copy_(src)
            cudart = torch.cuda.cudart()
            if cudart.cudaHostRegister(aligned_addr, src.nbytes, 2) != 0:
                raise RuntimeError("cudaHostRegister failed")
            registered_chunks.append((aligned_addr, src.nbytes))
            return (
                cpu_tensor,
                _ThpPinnedBacking(cpu_tensor, mv, mm, registered_chunks),
            )
        except Exception:
            if cudart is not None:
                for addr, _ in registered_chunks:
                    try:
                        cudart.cudaHostUnregister(addr)
                    except Exception:
                        pass
            try:
                del cpu_tensor
            except Exception:
                pass
            try:
                del mv
            except Exception:
                pass
            try:
                mm.close()
            except Exception:
                pass
    return (
        torch.empty_like(src, device="cpu", pin_memory=pin_memory).copy_(src),
        None,
    )


"""
class relation:

BaseOffloader (ABC)
  * implemented by: UVAOffloader
  * implemented by: PrefetchOffloader
    * uses: _ModuleOffloader
        * uses: _BaseParamOffloader (ABC)
            * implemented by: _CpuParamOffloader
"""


class BaseOffloader(ABC):
    """Base class for model parameter offloading strategies.

    Offloaders control how model parameters are stored and loaded during
    inference. Different strategies trade memory for compute/transfer time.
    """

    supports_tower_offload: bool = False
    """Whether `wrap_modules` also accepts modules routed by
    `SupportsMultiModal._mark_tower_model`, outside the `make_layers` call.

    Offloaders whose `wrap_modules` may only be called on the decoder layer
    stack (e.g. `PrefetchOffloader`, which schedules prefetches over a
    circular layer stack) must keep this `False`.
    """

    @abstractmethod
    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
        prefix: str = "",
    ) -> list[nn.Module]:
        """Wrap modules with offloading logic.

        Args:
            modules_generator: Generator yielding modules to potentially offload.
            prefix: Name prefix prepended to parameter names before matching
                them against the offloading parameter set. Used when the
                modules are not the full model, so that name segments stay
                fully qualified (e.g. `visual` for a tower module).

        Returns:
            List of modules, potentially with offloading hooks installed.

        """
        pass

    def post_init(self):
        """Called after model construction completes.

        Offloaders can use this to:
        - Finalize parameter storage
        - Start initial prefetching
        - Allocate shared resources
        """
        return

    def sync_prev_onload(self) -> None:  # noqa: B027
        """Sync previous onload operations. Override in subclasses."""
        pass

    def join_after_forward(self) -> None:  # noqa: B027
        """Join streams after forward. Override in subclasses."""
        pass

    def _wait_for_layer(self, layer_idx: int) -> None:  # noqa: B027
        """Wait for layer prefetch. Override in subclasses."""
        pass

    def _start_prefetch(self, layer_idx: int) -> None:  # noqa: B027
        """Start layer prefetch. Override in subclasses."""
        pass


class NoopOffloader(BaseOffloader):
    """No-op offloader that returns modules as-is without any offloading."""

    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
        prefix: str = "",
    ) -> list[nn.Module]:
        """Return modules unchanged."""
        return list(modules_generator)


# Global singleton offloader instance (defaults to no-op).
_instance: BaseOffloader = NoopOffloader()


def get_offloader() -> BaseOffloader:
    """Get the global offloader instance."""
    return _instance


def set_offloader(instance: BaseOffloader | None) -> None:
    """Set or reset the global offloader instance."""
    global _instance
    _instance = NoopOffloader() if instance is None else instance
    if isinstance(_instance, NoopOffloader):
        logger.debug_once("Offloader set to NoopOffloader (no offloading).")
    else:
        logger.info_once("Offloader set to %s", type(_instance).__name__)


def create_offloader(offload_config: "OffloadConfig", vllm_config: Any = None) -> BaseOffloader:
    """Create an offloader based on the offload configuration.

    Uses the explicit `offload_backend` selector.  When set to `"auto"`,
    selects prefetch if `offload_group_size > 0`, UVA if
    `cpu_offload_gb > 0`, otherwise noop.

    Per-rank CPU offload overrides can be provided via environment variables:
    - VLLM_CPU_OFFLOAD_GB_PER_PP_RANK: comma-separated floats, one per PP rank.
    - VLLM_CPU_OFFLOAD_PARAMS_PER_PP_RANK: semicolon-separated groups of
      comma-separated parameter segments, one group per PP rank.
    """
    from vllm.distributed.parallel_state import (
        get_pp_group,
        model_parallel_is_initialized,
    )
    from vllm.model_executor.offloader.prefetch import PrefetchOffloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    backend = offload_config.offload_backend
    uva = offload_config.uva
    prefetch = offload_config.prefetch

    raw_gb = os.getenv("VLLM_CPU_OFFLOAD_GB_PER_PP_RANK")
    raw_params = os.getenv("VLLM_CPU_OFFLOAD_PARAMS_PER_PP_RANK")

    # Resolve the pipeline-parallel rank and size if parallel state is
    # initialized; otherwise default to rank 0 of a single-rank group.
    pp_rank = 0
    pp_size = 1
    if model_parallel_is_initialized():
        pp_group = get_pp_group()
        pp_rank = pp_group.rank_in_group
        pp_size = pp_group.world_size

    auto_mode = (
        os.getenv("VLLM_PP_LAYER_PARTITION", "").strip().lower() == "auto"
        or (raw_gb or "").strip().lower() == "auto"
    )
    cpu_offload_gb = uva.cpu_offload_gb
    cpu_offload_params = uva.cpu_offload_params
    if auto_mode and pp_size > 1 and vllm_config is not None:
        from vllm.distributed.pp_auto_topology import plan_pp_topology
        plan = plan_pp_topology(vllm_config)
        if raw_gb is None or raw_gb.strip().lower() == "auto":
            cpu_offload_gb = plan.offload_gb_per_rank[pp_rank]
            raw_gb = None
        if raw_params is None or raw_params.strip().lower() in ("", "auto"):
            cpu_offload_params = plan.offload_params_per_rank[pp_rank]
            raw_params = None

    if raw_gb:
        parts = [float(x.strip()) for x in raw_gb.split(",") if x.strip()]
        if len(parts) != pp_size:
            raise ValueError(
                "VLLM_CPU_OFFLOAD_GB_PER_PP_RANK must have one entry per PP "
                f"rank ({len(parts)} entries, pp_size={pp_size})"
            )
        cpu_offload_gb = parts[pp_rank]

    if raw_params is not None and raw_params.strip() != "":
        groups = raw_params.split(";")
        if len(groups) != pp_size:
            raise ValueError(
                "VLLM_CPU_OFFLOAD_PARAMS_PER_PP_RANK must have one group per "
                f"PP rank ({len(groups)} groups, pp_size={pp_size})"
            )
        cpu_offload_params = {
            p.strip() for p in groups[pp_rank].split(",") if p.strip()
        }

    raw_exclude = os.getenv("VLLM_CPU_OFFLOAD_EXCLUDE_PARAMS")
    cpu_offload_exclude_params: set[str] = set()
    if raw_exclude is not None and raw_exclude.strip() != "":
        if ";" in raw_exclude:
            groups = raw_exclude.split(";")
            if len(groups) != pp_size:
                raise ValueError(
                    "VLLM_CPU_OFFLOAD_EXCLUDE_PARAMS must have one group per "
                    f"PP rank ({len(groups)} groups, pp_size={pp_size})"
                )
            raw_exclude = groups[pp_rank]
        # Without ";", the single group applies to all ranks.
        cpu_offload_exclude_params = {
            p.strip() for p in raw_exclude.split(",") if p.strip()
        }

    if backend == "auto":
        if prefetch.offload_group_size > 0:
            backend = "prefetch"
        elif cpu_offload_gb > 0:
            backend = "uva"
        else:
            return NoopOffloader()

    if backend == "prefetch":
        return PrefetchOffloader(
            group_size=prefetch.offload_group_size,
            num_in_group=prefetch.offload_num_in_group,
            prefetch_step=prefetch.offload_prefetch_step,
            offload_params=prefetch.offload_params,
            mode="cpu",
        )
    elif backend == "uva":
        if cpu_offload_gb <= 0:
            return NoopOffloader()
        logger.info(
            "UVA offload: pp_rank=%s, cpu_offload_gb=%s, params=%s, "
            "exclude=%s",
            pp_rank,
            cpu_offload_gb,
            sorted(cpu_offload_params),
            sorted(cpu_offload_exclude_params),
        )
        return UVAOffloader(
            cpu_offload_max_bytes=int(cpu_offload_gb * 1024**3),
            cpu_offload_params=cpu_offload_params,
            cpu_offload_exclude_params=cpu_offload_exclude_params,
        )
    else:
        return NoopOffloader()
