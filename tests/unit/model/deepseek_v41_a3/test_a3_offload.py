# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 shared history, bounded replay, and completion boundaries."""

from collections import Counter
from concurrent.futures import wait
from queue import Queue
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from pypto_serving.model.deepseek_v41_a3.cache_offload import A3CacheOffload, history_regions
from pypto_serving.model.deepseek_v41_a3.cache_pools import A3CacheLayout
from pypto_serving.model.deepseek_v41_a3.pd_adapter import _history_score
from pypto_serving.model.deepseek_v41_a3.serving_config import configure
from pypto_serving.pd.scheduler import PrefillScheduler
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.memory.tiering.backend import SimplerBackend
from pypto_serving.serving.memory.tiering.cache import TieredCache
from pypto_serving.serving.sched.scheduler import SchedulerConfig
from tests.unit.model.deepseek_v41_a3.test_a3_runner import _options
from tests.unit.pd.test_load_balancing import owner
from tests.unit.pd.test_prefill_scheduler import add
from tests.unit.pd.test_service import warm
from tests.unit.serving.memory.test_cache_offload import Backend, evict
from tests.unit.serving.memory.test_offload_backend import Owner


class ReplayBackend(Backend):
    load_backlog = SimplerBackend.load_backlog

    def __init__(self):
        super().__init__()
        self.pending_bytes = Counter()
        self._last_batch = {}
        self.batch_bytes = dict.fromkeys(("store", "load"), 256 << 20)


def groups(role="prefill"):
    return configure(_options(pd_role=role, enable_prefix_caching=True)).runtime.kv_cache_groups


def layout(role="prefill", draft=False):
    return A3CacheLayout.from_groups({g.name: g for g in groups(role)}, request_slots=4,
                                     compact_history=role == "prefill", include_draft_cache=draft)


def test_one_extent_per_page_sixteen_lane_model_and_last_reader():
    owners = [Owner() for _ in range(16)]
    config = dict(groups=history_regions(layout()), tp=4, replicated=True)
    backend = SimplerBackend(owners, config, 4 << 20)
    entered, resume = Event(), Event()
    original = owners[11].call

    def delay(op, payload=None):
        if op == "copy_batch":
            entered.set()
            assert resume.wait(5)
        return original(op, payload)

    owners[11].call = delay
    try:
        copies = [(i + 1, ("c2a", 1, i)) for i in range(8)]
        assert all(backend.reserve(handle, page) for handle, page in copies)
        assert all(len(r.extents) == 1 for r in backend.records.values())
        stores = backend._submit("store", copies)
        assert sum(f.result(3)["bytes"] for f in stores) == 8 * 148992
        assert [len(o.calls[0][1][1]) for o in owners[4:8]] == [2] * 4
        loads = backend.load([(h, ("c2a", 2, 10 + h)) for h, _ in copies])
        assert entered.wait(3)
        assert backend.pending_bytes[2, "load"] == 8 * 148992
        assert not any(f.done() for f in loads)
        with pytest.raises(RuntimeError, match="native users"):
            backend.release(1)
        resume.set()
        assert not wait(loads, timeout=3).not_done
        assert all(f.result()["bytes"] == 4 * 148992 for f in loads)
        for owner in owners[8:12]:
            assert [row[1:3] for row in owner.calls[0][1][1]] == [s.extents[0] for s in backend.records.values()]
        for handle, _ in copies:
            backend.release(handle).result()
        assert backend.extents.free == [(0, backend.capacity)]
    finally:
        resume.set()
        backend.close()


@pytest.mark.parametrize("role,tp", [("prefill", 4), (None, 2), ("decode", 1)])
def test_history_registration_omits_private_tensors(role, tp):
    data = layout(role, draft=True)
    fields = {"compressed_cache", "compressed_scales", "index_cache", "index_scales"}
    pools = NS(layout=data, prefill_shards=dict.fromkeys(fields))
    offload = A3CacheOffload(NS(cache_pools=pools, tp_size=tp, worker=Mock(), device_ids=range(16)),
                             [], Queue(), {"nbytes": 1})
    offload.start, offload.register = Mock(), Mock()
    with pytest.raises(ValueError, match="complete history"):
        offload.model_ready()
    offload.start.assert_not_called()
    offload.pool["nbytes"] = 4 << 20
    offload.model_ready()
    tensors, spans, width = offload.register.call_args.args
    assert set(tensors) == fields and width == tp
    assert offload.register.call_args.kwargs["replicated"] == (tp == 4)
    assert spans.keys() == {"c1a", "c2a"}
    for c2a, c1a in zip(spans["c2a"], spans["c1a"], strict=True):
        name, layers, blocks, size, base = c2a
        assert (layers, blocks, base) == (3, data.history_pages, 0)
        assert c1a == (name, 1, data.c1a_pages, size, layers * blocks * size)


@pytest.mark.parametrize("hole,expected", [(None, 1024), ("c2a", 768), ("c1a", 768)])
def test_restore_to_joint_hit_then_replay_one_private_window(hole, expected):
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.init_groups(groups(), max_batch_size=16)
    cache.tiering = tier = TieredCache(cache, Backend(), 200000)
    tokens = list(range(1280))
    warm(cache, tokens, 1024)
    tier.progress()
    tier.progress()
    evict(cache)
    sched = PrefillScheduler(kv_cache_manager=cache, config=SchedulerConfig(
        max_num_running_reqs=16, max_num_scheduled_tokens=4096, max_num_scheduled_tokens_per_partition=1024,
        max_prefill_tokens_per_request=1024, speculative_prefix_cache_replay_tokens=128,
        prefix_cache_replay_before_hit=True, prefill_chunk_alignment=256))
    req = add(sched, "resume", tokens)
    if hole:
        tier.tier.pages[hole, req.group_block_hashes[hole][3 if hole == "c2a" else 6]].ready = False
    assert not sched.schedule().scheduled_requests
    assert len(tier.loads) == 3 * expected // 256
    tier.progress()
    step, = sched.schedule().scheduled_requests
    assert req.prefix_cache_hit_tokens == expected
    assert step.num_computed_tokens == expected - 128
    assert step.num_new_tokens == len(tokens) - expected + 128
    assert not tier.pending and not tier.loads


def test_backlog_includes_shared_readers_without_double_charging(monkeypatch):
    backend = ReplayBackend()
    monkeypatch.setattr("time.monotonic_ns", lambda: 1_300_000_000)
    backend._last_batch[1] = ("load", 256 << 20, 1_000_000_000)
    backend.pending_bytes[1, "load"] = 256 << 20
    backend.pending_bytes[1, "store"] = 512 << 20
    assert backend.load_backlog(1, 0) == (0, 0, "load", 256 << 20, 300)
    assert backend.load_backlog(1, 256 << 20)[:2] == (256 << 20, 256 << 20)
    assert _history_score(backend, 1, 2, 1, 1024, True, 0)[0] == 3
    assert _history_score(backend, 1, 0, 1, 1024, True, 0)[0] == 2


@pytest.mark.parametrize("work,queued,expected", [
    ([1], {}, 0),  # Same finish time: keep the local hit.
    ([3, 1, 2, 2], {}, 1),  # Copy behind one busy round, rather than wait for three.
    ([2], {(1, "load"): 2 << 30}, 2),
    ([2], {(dp, "load"): 2 << 30 for dp in (1, 2, 3)}, 0),
])
def test_prefill_compares_load_and_busy_time_for_the_same_prefix(work, queued, expected):
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.init_groups(groups(), max_batch_size=16)
    backend = ReplayBackend()
    backend.pending_bytes.update(queued)
    cache.tiering = tier = TieredCache(cache, backend, 200000)
    tokens = list(range(1280))
    warm(cache, tokens, 1024)
    tier.progress()
    tier.progress()
    sched = PrefillScheduler(kv_cache_manager=cache, tiered_score=_history_score, config=SchedulerConfig(
        max_num_running_reqs=16, max_num_scheduled_tokens=4096, max_num_scheduled_tokens_per_partition=1024,
        max_prefill_tokens_per_request=1024, speculative_prefix_cache_replay_tokens=128,
        prefix_cache_replay_before_hit=True, prefill_chunk_alignment=256))
    for dp, rounds in enumerate(work):
        owner(sched, f"busy-{dp}", (rounds + 1) * 1024, 1024, dp, scheduling_held=True)
    req = add(sched, "resume", tokens)
    assert not sched.schedule().scheduled_requests
    assert (req.cache_partition, req.prefix_cache_hit_tokens, req.num_computed_tokens) == (expected, 1024, 896)
    assert set(tier.pending) == ({"resume"} if expected else set())
    tier.progress()
    sched.abort_request("resume")
    assert not tier.loads and not tier.pending and "resume" not in cache._group_request_partitions
