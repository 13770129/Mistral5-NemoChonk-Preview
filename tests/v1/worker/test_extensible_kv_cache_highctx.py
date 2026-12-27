# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for the high-context elastic-VMM headroom scaling."""


from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache

GIB = 1024**3


def make_cache(highctx_headroom: int, highctx_min_mapped: int):
    cache = object.__new__(ExtensibleKVCache)
    cache._highctx_headroom_bytes = highctx_headroom
    cache._highctx_min_mapped_bytes = highctx_min_mapped
    return cache


def test_headroom_base_when_disabled():
    cache = make_cache(0, 0)
    assert cache._effective_headroom(64 << 20, 2 * GIB) == 64 << 20
    assert cache._effective_headroom(64 << 20, 0) == 64 << 20


def test_headroom_base_below_threshold():
    cache = make_cache(int(2.8 * GIB), int(1.25 * GIB))
    assert cache._effective_headroom(1 << 20, 1 * GIB) == 1 << 20
    assert cache._effective_headroom(1 << 20, 0) == 1 << 20


def test_headroom_jumps_above_threshold():
    cache = make_cache(int(2.8 * GIB), int(1.25 * GIB))
    assert cache._effective_headroom(1 << 20, int(1.25 * GIB) + 1) == \
        int(2.8 * GIB)
    assert cache._effective_headroom(3 * GIB, 2 * GIB) == 3 * GIB


def test_headroom_threshold_boundary():
    cache = make_cache(int(2.8 * GIB), int(1.25 * GIB))
    assert cache._effective_headroom(1 << 20, int(1.25 * GIB)) == 1 << 20
    assert cache._effective_headroom(1 << 20,
                                    int(1.25 * GIB) + 1) == \
        int(2.8 * GIB)
