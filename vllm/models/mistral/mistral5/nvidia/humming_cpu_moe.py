"""Zero-duplication hybrid CPU-GPU cold-expert decode engine for HummingExpertCache.

Compiles and loads the AVX2 persistent spin-pool + CUDA mapped-mailbox kernels
that execute cold decode expert misses directly from Humming's repacked UVA
host bank (0 GiB extra host RAM) concurrently with GPU cached-hit experts.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import shutil
import site
import subprocess
import sysconfig
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_LIB: ctypes.CDLL | None = None


class CpuMoeLayerDesc(ctypes.Structure):
    _fields_ = [
        ("w13", ctypes.c_void_p),
        ("s13", ctypes.c_void_p),
        ("w2", ctypes.c_void_p),
        ("s2", ctypes.c_void_p),
        ("N1", ctypes.c_int),
        ("K1", ctypes.c_int),
    ]


def _load_or_build_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    src_dir = Path(__file__).resolve().parent
    hdr = src_dir / "humming_cpu_moe_shared.h"
    cpp_src = src_dir / "humming_cpu_moe_avx2.cpp"
    cu_src = src_dir / "humming_cpu_moe_cuda.cu"

    h = hashlib.sha256()
    for p in (hdr, cpp_src, cu_src):
        h.update(p.read_bytes())
    digest = h.hexdigest()[:12]

    cache_dir = Path(os.getenv("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm"))) / "humming_cpu_moe"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libhumming_cpu_moe_{digest}.so"

    if not so_path.exists():
        tmp_cpp_o = cache_dir / f"avx2_{digest}_{os.getpid()}.o"
        tmp_cu_o = cache_dir / f"cuda_{digest}_{os.getpid()}.o"
        tmp_so = cache_dir / f"libhumming_cpu_moe_{digest}_{os.getpid()}.so"

        cuda_home = os.getenv("CUDA_HOME", "/usr/local/cuda")
        nvcc = os.path.join(cuda_home, "bin", "nvcc")
        cuda_incs: list[str] = []
        cuda_libs: list[str] = []

        def _collect_cuda_dirs(root: str) -> None:
            inc = os.path.join(root, "include")
            if os.path.isdir(inc):
                cuda_incs.append(inc)
            for lib_name in ("lib64", "lib"):
                lib_dir = os.path.join(root, lib_name)
                if os.path.isdir(lib_dir):
                    cuda_libs.append(lib_dir)

        _collect_cuda_dirs(cuda_home)
        if not os.path.exists(nvcc):
            nvcc = None
            bases: list[str] = []
            for key in ("purelib", "platlib"):
                base = sysconfig.get_paths().get(key)
                if base:
                    bases.append(base)
            try:
                bases.extend(site.getsitepackages())
            except Exception:
                pass
            seen_roots = set()
            for base in dict.fromkeys(bases):
                nvidia_root = os.path.join(base, "nvidia")
                if not os.path.isdir(nvidia_root):
                    continue
                try:
                    entries = os.listdir(nvidia_root)
                except OSError:
                    continue
                for entry in sorted(entries):
                    if not entry.startswith("cu"):
                        continue
                    root = os.path.join(nvidia_root, entry)
                    if root in seen_roots:
                        continue
                    seen_roots.add(root)
                    if nvcc is None:
                        cand = os.path.join(root, "bin", "nvcc")
                        if os.path.exists(cand):
                            nvcc = cand
                    _collect_cuda_dirs(root)
            if nvcc is None:
                nvcc = shutil.which("nvcc")
        cc_major, cc_minor = torch.cuda.get_device_capability()
        arch = f"sm_{cc_major}{cc_minor}"

        logger.info("Compiling HummingCpuMoe extension (%s) -> %s", arch, so_path)
        subprocess.run(
            [
                "g++", "-O3", "-march=native", "-fPIC", "-std=c++17",
                f"-I{src_dir}", "-c", str(cpp_src), "-o", str(tmp_cpp_o),
            ],
            check=True,
        )
        nvcc_cmd = [
            nvcc, "-O3", f"-arch={arch}", "-std=c++17",
            "--compiler-options", "-fPIC",
            f"-I{src_dir}",
        ]
        nvcc_cmd.extend(f"-I{inc}" for inc in cuda_incs)
        nvcc_cmd.extend(["-c", str(cu_src), "-o", str(tmp_cu_o)])
        subprocess.run(nvcc_cmd, check=True)
        link_cmd = [
            "g++", "-shared", "-fPIC",
            str(tmp_cpp_o), str(tmp_cu_o),
            "-lpthread",
        ]
        for lib_dir in dict.fromkeys(cuda_libs):
            link_cmd.extend([f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"])
        link_cmd.extend(["-lcudart", "-o", str(tmp_so)])
        subprocess.run(link_cmd, check=True)
        os.replace(tmp_so, so_path)
        for f in (tmp_cpp_o, tmp_cu_o):
            try:
                f.unlink()
            except OSError:
                pass

    lib = ctypes.CDLL(str(so_path))
    lib.cuda_moe_alloc_mailbox.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cuda_moe_alloc_mailbox.restype = ctypes.c_void_p
    lib.cuda_moe_free_mailbox.argtypes = [ctypes.c_void_p]
    lib.cuda_moe_free_mailbox.restype = None

    lib.cpu_moe_pool_start.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CpuMoeLayerDesc),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cpu_moe_pool_start.restype = None
    lib.cpu_moe_pool_stop.argtypes = []
    lib.cpu_moe_pool_stop.restype = None
    lib.cpu_moe_set_vault_x_ptr.argtypes = [ctypes.c_void_p]
    lib.cpu_moe_set_vault_x_ptr.restype = None
    lib.cuda_moe_set_vault_x_registered.argtypes = [ctypes.c_int]
    lib.cuda_moe_set_vault_x_registered.restype = None

    lib.cuda_moe_launch_dispatch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_moe_launch_dispatch.restype = None

    lib.cuda_moe_launch_dispatch_fused.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p,
]
    lib.cuda_moe_launch_dispatch_fused.restype = None

    lib.cuda_moe_launch_join.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.cuda_moe_launch_join.restype = None

    lib.cuda_moe_launch_mul_sum_join.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.cuda_moe_launch_mul_sum_join.restype = None

    lib.cuda_vault_launch_remap_eids_const.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cuda_vault_launch_remap_eids_const.restype = None

    _LIB = lib
    return lib


class HummingCpuMoe:
    """Manages pinned mapped mailbox + persistent 12C AVX2 worker pool."""

    MAX_M = 8

    def __init__(
        self,
        layers_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        n1: int,
        k1: int,
        device: torch.device,
        num_threads: int = 12,
        num_experts: int = 0,
    ) -> None:
        self.lib = _load_or_build_lib()
        self.device = device
        self.n1 = int(n1)
        self.k1 = int(k1)
        self.num_threads = int(num_threads)
        self.promote_thresh = int(os.getenv("VLLM_HUMMING_CPU_PROMOTE_THRESH", "2"))
        self.max_promote = int(os.getenv("VLLM_HUMMING_CPU_PROMOTE_MAX", "2"))
        self.hit_bonus = int(os.getenv('VLLM_HUMMING_HIT_BONUS', '64'))
        self.max_bonus = int(os.getenv('VLLM_HUMMING_MAX_BONUS', '448'))
        self.fused_align = os.getenv('VLLM_HUMMING_FUSED_ALIGN', '0') == '1'

        dev_ptr = ctypes.c_void_p()
        host_ptr = self.lib.cuda_moe_alloc_mailbox(ctypes.byref(dev_ptr))
        if not host_ptr:
            raise RuntimeError("cuda_moe_alloc_mailbox failed")
        self._mb_host = host_ptr
        self._mb_dev = dev_ptr.value

        descs = (CpuMoeLayerDesc * len(layers_data))()
        for i, (w13, w2, s13, s2) in enumerate(layers_data):
            descs[i] = CpuMoeLayerDesc(
                w13=w13.data_ptr(),
                s13=s13.data_ptr(),
                w2=w2.data_ptr(),
                s2=s2.data_ptr(),
                N1=self.n1,
                K1=self.k1,
            )
        self._descs = descs
        self.lib.cpu_moe_pool_start(
            self._mb_host, self._descs, len(layers_data), self.num_threads
        )
        atexit.register(self.close)

        self.dev_seq = torch.zeros((2,), dtype=torch.int32, device=device)
        self.tok_hit_counts = torch.zeros((self.MAX_M,), dtype=torch.int32, device=device)
        self.hit_topk_buf = torch.empty((self.MAX_M * 16,), dtype=torch.int32, device=device)
        self._last_fused = None
        self._fused_bufs = (
            self._alloc_fused_buffers(num_experts)
            if 0 < num_experts <= 1024
            else None
        )
        logger.info(
            "HummingCpuMoe active: %d layers (N1=%d, K1=%d), %d pinned AVX2 threads, 0 GiB extra RAM",
            len(layers_data), self.n1, self.k1, self.num_threads,
        )

    def set_vault_mailbox(self, vmb_host_ptr: int | None) -> None:
        ptr = int(vmb_host_ptr) if vmb_host_ptr else 0
        if ptr:
            self.lib.cpu_moe_set_vault_x_ptr(ptr)
            self.lib.cuda_moe_set_vault_x_registered(1)
        else:
            self.lib.cuda_moe_set_vault_x_registered(0)
            self.lib.cpu_moe_set_vault_x_ptr(0)

    def close(self) -> None:
        if getattr(self, "_mb_host", None):
            try:
                self.lib.cuda_moe_set_vault_x_registered(0)
            except Exception:
                pass
            try:
                self.lib.cpu_moe_pool_stop()
            except Exception:
                pass
            try:
                self.lib.cpu_moe_set_vault_x_ptr(0)
            except Exception:
                pass
            try:
                self.lib.cuda_moe_free_mailbox(self._mb_host)
            except Exception:
                pass
            self._mb_host = None

    def dispatch(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        slot_of: torch.Tensor,
        usage: torch.Tensor,
        last_step: torch.Tensor,
        step: torch.Tensor,
        stats: torch.Tensor,
        num_experts: int,
        owner: torch.Tensor,
        miss_count: torch.Tensor,
        fetch_slots: torch.Tensor,
        fetch_experts: torch.Tensor,
        fetch_count: torch.Tensor,
        active_n_slots_dev: torch.Tensor,
        vault_slot_of: torch.Tensor | None = None,
        vault_dev_seq: torch.Tensor | None = None,
        vmb_dev0: int | None = None,
        ghost_step: torch.Tensor | None = None,
        route_counts: torch.Tensor | None = None,
        moe_block_size: int = 0,
        w2_block_size: int = 0,
    ) -> torch.Tensor:
        M, topk = int(topk_ids.size(0)), int(topk_ids.size(1))
        x = hidden_states if (hidden_states.is_contiguous() and hidden_states.dtype == torch.bfloat16) else hidden_states.to(torch.bfloat16).contiguous()
        tids = topk_ids if (topk_ids.is_contiguous() and topk_ids.dtype == torch.int32) else topk_ids.to(torch.int32).contiguous()
        tw = topk_weights if (topk_weights.is_contiguous() and topk_weights.dtype == torch.float32) else topk_weights.to(torch.float32).contiguous()
        hit_ids = self.hit_topk_buf[: M * topk].view(M, topk)
        self._last_fused = None
        fused = None
        if self.fused_align and moe_block_size > 0 and num_experts <= 1024:
            fused = self._get_fused_bufs(
                num_experts, M, topk, moe_block_size, w2_block_size
            )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        launch = (
            self.lib.cuda_moe_launch_dispatch_fused
            if fused is not None and self.fused_align
            else self.lib.cuda_moe_launch_dispatch
        )
        launch(
            x.data_ptr(), tids.data_ptr(), tw.data_ptr(),
            hit_ids.data_ptr(), self.tok_hit_counts.data_ptr(),
            slot_of.data_ptr(), usage.data_ptr(), last_step.data_ptr(), step.data_ptr(),
            self.dev_seq.data_ptr(), stats.data_ptr(), self._mb_dev,
            int(layer_idx), int(num_experts), M, topk, self.k1,
            owner.data_ptr(), miss_count.data_ptr(), fetch_slots.data_ptr(),
            fetch_experts.data_ptr(), fetch_count.data_ptr(),
            ctypes.c_void_p(active_n_slots_dev.data_ptr()),
            self.promote_thresh, self.max_promote,
            ctypes.c_void_p(
                vault_slot_of.data_ptr() if vault_slot_of is not None else 0
            ),
            ctypes.c_void_p(
                vault_dev_seq.data_ptr() if vault_dev_seq is not None else 0
            ),
            ctypes.c_void_p(vmb_dev0 if vmb_dev0 is not None else 0),
            ctypes.c_void_p(ghost_step.data_ptr() if ghost_step is not None else 0),
            ctypes.c_void_p(route_counts.data_ptr() if route_counts is not None else 0),
            self.hit_bonus, self.max_bonus,
            *(
                (
                    fused[0].data_ptr(), fused[1].data_ptr(),
                    fused[2].data_ptr(), ctypes.c_int(moe_block_size),
                    ctypes.c_int(w2_block_size),
                    fused[3].data_ptr(), fused[4].data_ptr(),
                    fused[5].data_ptr(),
                )
                if fused is not None and self.fused_align
                else ()
            ),
            stream,
        )
        return hit_ids

    def _alloc_fused_buffers(self, num_experts: int):
        # Worst case: topk<=16, smallest supported block size is 8.
        max_routes = self.MAX_M * 16
        max_sorted = (
            max_routes * 128
            if max_routes < num_experts
            else ((max_routes + num_experts * 127 + 127) // 128) * 128
        )
        max_blocks = (
            max_routes
            if max_routes < num_experts
            else (max_routes + num_experts * 7 + 7) // 8
        )
        dev = self.device
        return (
            torch.empty((max_sorted,), dtype=torch.int32, device=dev),
            torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((max_sorted,), dtype=torch.int32, device=dev),
            torch.empty((max_blocks,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
        )

    def _get_fused_bufs(
        self, num_experts: int, M: int, topk: int,
        moe_block_size: int, w2_block_size: int,
    ):
        bufs = self._fused_bufs
        assert bufs is not None, "fused buffers not preallocated"
        bs1 = moe_block_size if moe_block_size > 0 else 64
        bs2 = w2_block_size if w2_block_size > 0 else 64
        num_routes = M * topk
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
        assert len1 <= bufs[0].numel(), (
            f"fused sorted1 len {len1} > {bufs[0].numel()}"
        )
        assert (len1 + bs1 - 1) // bs1 <= bufs[1].numel(), (
            "fused expert1 overflow"
        )
        assert len2 <= bufs[3].numel(), (
            f"fused sorted2 len {len2} > {bufs[3].numel()}"
        )
        assert (len2 + bs2 - 1) // bs2 <= bufs[4].numel(), (
            "fused expert2 overflow"
        )
        fused = (
            bufs[0][:len1],
            bufs[1][:(len1 + bs1 - 1) // bs1],
            bufs[2],
            bufs[3][:len2],
            bufs[4][:(len2 + bs2 - 1) // bs2],
            bufs[5],
        )
        self._last_fused = fused
        return fused

    def take_last_fused(self):
        fused = self._last_fused
        self._last_fused = None
        return fused

    def join(
        self,
        output: torch.Tensor,
        num_tokens: int,
        vault_dev_seq: torch.Tensor | None = None,
        vmb_dev0: int | None = None,
    ) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.cuda_moe_launch_join(
            output.data_ptr(), self.tok_hit_counts.data_ptr(), self.dev_seq.data_ptr(),
            self._mb_dev, int(num_tokens), self.k1,
            ctypes.c_void_p(
                vault_dev_seq.data_ptr() if vault_dev_seq is not None else 0
            ),
            ctypes.c_void_p(vmb_dev0 if vmb_dev0 is not None else 0),
            stream,
        )

    def join_fused(
        self,
        down_output: torch.Tensor,
        topk_weights: torch.Tensor,
        hit_topk_ids: torch.Tensor,
        output: torch.Tensor,
        num_tokens: int,
        vault_dev_seq: torch.Tensor | None = None,
        vmb_dev0: int | None = None,
    ) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.cuda_moe_launch_mul_sum_join(
            down_output.data_ptr(),
            topk_weights.data_ptr(),
            hit_topk_ids.data_ptr(),
            output.data_ptr(),
            self.dev_seq.data_ptr(),
            self._mb_dev,
            int(num_tokens),
            int(topk_weights.shape[1]),
            self.k1,
            ctypes.c_void_p(
                vault_dev_seq.data_ptr() if vault_dev_seq is not None else 0
            ),
            ctypes.c_void_p(vmb_dev0 if vmb_dev0 is not None else 0),
            stream,
        )
