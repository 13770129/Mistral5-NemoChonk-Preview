import time

from vllm.v1.engine.core import EngineCore
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache


class FakeBuffer:

    def __init__(self):
        self.releases = 0
        self.mapped = []

    def release_physical(self):
        self.releases += 1

    def ensure_byte_range_mapped(self, start, end, zero_new=False):
        self.mapped.append((start, end, zero_new))


class FakeExpert:

    def __init__(self, current, peak):
        self.active_slots = current
        self._peak_active_slots = peak
        self._vram_target_b = 0
        self.grows = 0
        self.last_reserve_bytes = None
        self.last_max_vram_target_bytes = None

    def elastic_grow_to_available(self, reserve_bytes=None,
                                   max_vram_target_bytes=None):
        self.grows += 1
        self.active_slots = self._peak_active_slots
        self.last_reserve_bytes = reserve_bytes
        self.last_max_vram_target_bytes = max_vram_target_bytes


class TestKVCache(ExtensibleKVCache):

    # min_committed_blocks is a read-only property on the real class;
    # shadow it with a settable instance-backed property for the test.
    @property
    def min_committed_blocks(self):
        return self._test_min_committed_blocks


def make_cache(peak=4352, current=1728, mapped_len=4096):
    cache = object.__new__(TestKVCache)
    cache._elastic_block_mapped = bytearray(b"\x01" * mapped_len)
    cache._elastic_expert_cache = FakeExpert(current, peak)
    cache.buffer = FakeBuffer()
    cache.segment_offsets = [0]
    cache.segment_strides = [4096]
    cache._test_min_committed_blocks = 1
    cache.reserved_headroom_bytes = 0
    cache.torch_reserve_growth_bytes = 0
    cache.num_committed_blocks = 1024
    return cache


def test_should_reclaim_reflects_shrink():
    assert make_cache().should_reclaim_elastic_kv_cache() is True
    assert make_cache(
        current=4352, peak=4352
    ).should_reclaim_elastic_kv_cache() is False


def test_reclaim_unmaps_and_regrows():
    cache = make_cache()
    cache.reclaim_idle_and_expand()
    assert cache.buffer.releases == 1
    # initial = max(min_committed_blocks, 32) = 32 blocks at stride 4096
    assert cache.buffer.mapped == [(0, 32 * 4096, True)]
    assert cache._elastic_block_mapped[:32] == b"\x01" * 32
    assert cache._elastic_block_mapped[32:] == b"\x00" * (
        len(cache._elastic_block_mapped) - 32
    )
    assert cache._elastic_expert_cache.grows == 1
    assert cache._elastic_expert_cache.active_slots == 4352
    # Boot-mirrored VRAM policy: transient(0) + 512 MiB reserve.
    assert cache._elastic_expert_cache.last_reserve_bytes == 512 << 20
    assert cache._elastic_expert_cache.last_max_vram_target_bytes == 0


def test_reclaim_forwards_vram_policy():
    cache = make_cache()
    cache.reserved_headroom_bytes = 64 << 20
    cache.reclaim_idle_and_expand()
    assert cache._elastic_expert_cache.last_reserve_bytes == (
        (64 << 20) + (512 << 20)
    )
    assert cache._elastic_expert_cache.last_max_vram_target_bytes == 0


def test_noop_when_not_shrunk():
    cache = make_cache(current=4352, peak=4352)
    cache.reclaim_idle_and_expand()
    assert cache._elastic_expert_cache.grows == 0
    assert cache.buffer.releases == 0


def test_noop_without_elastic_expert():
    cache = make_cache()
    cache._elastic_expert_cache = None
    cache.reclaim_idle_and_expand()
    assert cache.buffer.releases == 0


class FakeScheduler:

    def __init__(self, has, reset_ok=True):
        self._has = has
        self.reset_ok = reset_ok
        self.resets = 0

    def has_requests(self):
        return self._has

    def reset_prefix_cache(self):
        self.resets += 1
        return self.reset_ok


class FakeExecutor:

    def __init__(self, shrunk=True):
        self.rpcs = []
        self.shrunk = shrunk

    def collective_rpc(self, method, args=None):
        self.rpcs.append((method, args))
        if method == "should_reclaim_elastic_kv_cache":
            return self.shrunk
        return None


def make_core(enabled=True, has_requests=False, reset_ok=True,
              shrunk=True, cooldown=-float("inf")):
    core = object.__new__(EngineCore)
    core._elastic_reexpand_enabled = enabled
    core._elastic_reexpand_last = cooldown
    core.scheduler = FakeScheduler(has_requests, reset_ok)
    core.model_executor = FakeExecutor(shrunk)
    core.is_sleeping = lambda: False
    return core


def test_engine_core_reclaims_on_drain():
    core = make_core()
    core._maybe_reclaim_elastic_kv_cache()
    assert core.model_executor.rpcs == [
        ("should_reclaim_elastic_kv_cache", None),
        ("reclaim_elastic_kv_cache", None),
    ]
    assert core.scheduler.resets == 1


def test_engine_core_skip_when_not_shrunk():
    core = make_core(shrunk=False)
    core._maybe_reclaim_elastic_kv_cache()
    assert core.model_executor.rpcs == [
        ("should_reclaim_elastic_kv_cache", None)
    ]
    assert core.scheduler.resets == 0


def test_engine_core_kill_switch():
    core = make_core(enabled=False)
    core._maybe_reclaim_elastic_kv_cache()
    assert core.model_executor.rpcs == []
    assert core.scheduler.resets == 0


def test_engine_core_cooldown_blocks():
    core = make_core(cooldown=time.monotonic())
    core._maybe_reclaim_elastic_kv_cache()
    assert core.model_executor.rpcs == []
    assert core.scheduler.resets == 0


def test_engine_core_reset_failure_skips_rpc():
    core = make_core(reset_ok=False)
    core._maybe_reclaim_elastic_kv_cache()
    assert core.model_executor.rpcs == [
        ("should_reclaim_elastic_kv_cache", None)
    ]
    assert core.scheduler.resets == 1


def test_engine_core_noop_does_not_burn_cooldown():
    core = make_core(shrunk=False)
    core._maybe_reclaim_elastic_kv_cache()
    assert core.model_executor.rpcs == [
        ("should_reclaim_elastic_kv_cache", None)
    ]
    assert core.scheduler.resets == 0
    core.model_executor.shrunk = True
    core._maybe_reclaim_elastic_kv_cache()
    assert core.model_executor.rpcs == [
        ("should_reclaim_elastic_kv_cache", None),
        ("should_reclaim_elastic_kv_cache", None),
        ("reclaim_elastic_kv_cache", None),
    ]
    assert core.scheduler.resets == 1
