# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for elastic KV reclaim + KV offloading transfer safety."""

from __future__ import annotations

import types

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
    _StoreJob,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.worker.gpu_worker import Worker


class _FakeOffloadBackend:
    def __init__(self, inflight_store_ids: set[int] | None = None) -> None:
        self.events: list[tuple[str, object]] = []
        self._store_handler = types.SimpleNamespace(
            _job_transfers={jid: object() for jid in (inflight_store_ids or set())}
        )

    def submit_store(self, job_id: int, device_ptrs, dst_spec) -> bool:
        self.events.append(("submit_store", job_id))
        return True

    def submit_load(
        self, job_id: int, src_spec, device_ptrs, expedited: bool = False
    ) -> bool:
        self.events.append(("submit_load", job_id))
        return True

    def wait(self, job_ids: set[int]) -> None:
        self.events.append(("wait", set(job_ids)))


def _make_worker(inflight_store_ids: set[int] | None = None):
    cw = object.__new__(OffloadingConnectorWorker)
    cw.worker = _FakeOffloadBackend(inflight_store_ids)
    cw._kv_caches = object()
    cw._is_store_writer = True
    cw._load_jobs = {}
    cw._failed_recving = set()
    cw._rejected_loads = set()
    cw._unsubmitted_store_jobs = []
    cw._connector_worker_meta = OffloadingWorkerMetadata()
    cw._on_gpu_block_ids = None
    return cw


def test_drain_pending_stores_flushes_and_waits_all(monkeypatch) -> None:
    import vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker as mod

    cw = _make_worker(inflight_store_ids={10})
    mapped_calls: list[list[int]] = []
    cw._on_gpu_block_ids = lambda groups: mapped_calls.append(list(groups[0]))
    monkeypatch.setattr(mod, "resolve_device_pointers", lambda spec, kv: "ptrs")

    spec = GPULoadStoreSpec(
        block_ids=np.array([33, 34], dtype=np.int64),
        group_sizes=(2,),
        block_indices=(0,),
    )
    cw._unsubmitted_store_jobs.append(_StoreJob(11, spec, object()))
    cw._load_jobs[12] = "req-1"

    cw.drain_pending_stores()

    assert cw._unsubmitted_store_jobs == []
    assert mapped_calls == [[33, 34]]
    assert cw.worker.events == [
        ("submit_store", 11),
        ("wait", {10, 11, 12}),
    ]


def test_start_kv_transfers_maps_load_blocks_before_submit(monkeypatch) -> None:
    import vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker as mod

    cw = _make_worker()
    order: list[str] = []

    def _on_blocks(groups: tuple[list[int], ...]) -> None:
        order.append(f"map:{groups[0]}")

    def _resolve(spec, kv):
        order.append("resolve")
        return "ptrs"

    cw._on_gpu_block_ids = _on_blocks
    monkeypatch.setattr(mod, "resolve_device_pointers", _resolve)

    dst_spec = GPULoadStoreSpec(
        block_ids=np.array([40, 41], dtype=np.int64),
        group_sizes=(2,),
        block_indices=(0,),
    )
    meta = OffloadingConnectorMetadata(
        offloading_enabled=True,
        store_jobs={},
        load_jobs={
            7: types.SimpleNamespace(
                req_id="req-load",
                src_spec=object(),
                dst_spec=dst_spec,
                sync=False,
            )
        },
    )

    cw.start_kv_transfers(meta)

    assert order == ["map:[40, 41]", "resolve"]
    assert cw.worker.events == [("submit_load", 7)]


def test_reclaim_elastic_kv_cache_drains_before_unmapping() -> None:
    order: list[str] = []
    cw = types.SimpleNamespace(
        drain_pending_stores=lambda: order.append("drain_pending_stores")
    )
    kv_cache = types.SimpleNamespace(
        reclaim_idle_and_expand=lambda: order.append("reclaim_idle_and_expand")
    )
    worker = object.__new__(Worker)
    worker.model_runner = types.SimpleNamespace(
        extensible_kv_cache=kv_cache,
        kv_connector=types.SimpleNamespace(
            kv_connector=types.SimpleNamespace(connector_worker=cw)
        ),
    )

    worker.reclaim_elastic_kv_cache()

    assert order == ["drain_pending_stores", "reclaim_idle_and_expand"]
