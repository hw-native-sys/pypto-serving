# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PD placement must preserve cache value, progress, capacity and lease safety."""

import asyncio
from collections import deque
from time import monotonic
from types import SimpleNamespace

import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.pd.load_balancing import decode_prefix_score
from pypto_serving.pd.adapter import DeepSeekDSpark
from pypto_serving.pd.config import Config, Endpoint
from pypto_serving.pd.integration import PrefillCore, ReplicaEngineCore, _prefill_options
from pypto_serving.pd.scheduler import PrefillScheduler
from pypto_serving.pd.service import PREFILL_CHUNK_QUEUE_CAPACITY, Service
from pypto_serving.serving.engine.async_engine import EngineConfig
from pypto_serving.serving.memory.kv_cache import KVCacheBlock, KVCacheCapacityError, KvCacheManager
from pypto_serving.serving.memory.reservation import GroupReservationState
from pypto_serving.serving.memory.tiering.cache import TieredCache
from pypto_serving.serving.sched.scheduler import Request, RequestStatus, Scheduler, SchedulerConfig
from tests.unit.serving.memory.test_cache_offload import Backend


def cache(*, enabled=True, partitions=2, slots=8):
    manager = KvCacheManager(block_size=32, enable_dplb=enabled)
    manager.init_groups((KVCacheGroupSpec(
        "kv", (0,), KVCacheSpec(block_size=32, page_size_bytes=1), 2048,
        num_blocks=4096, num_partitions=partitions, max_requests_per_partition=slots,
    ),), max_batch_size=16)
    return manager


def scheduler(manager, *, batch_tokens=8192, **kwargs):
    engine = EngineConfig(enable_dplb=manager.enable_dplb, enable_prefix_cache=manager.enable_prefix_cache,
                          runtime_config=SimpleNamespace(kv_offload_bytes=int(manager.tiering is not None)))
    options, _ = _prefill_options(DeepSeekDSpark(), engine, Config((Endpoint("p", 1),), (Endpoint("d", 2),)))
    return PrefillScheduler(config=SchedulerConfig(
        max_num_running_reqs=16, max_num_scheduled_tokens=batch_tokens,
        max_prefill_tokens_per_request=8192, long_prefill_token_threshold=8192,
        max_seq_len=65536, **kwargs,
    ), kv_cache_manager=manager, **options)


def owner(sched, name, length, computed, partition, **kwargs):
    request = Request(name, list(range(100000, 100000 + length)), max_new_tokens=1,
                      status=RequestStatus.RUNNING, num_computed_tokens=computed,
                      cache_partition=partition, **kwargs)
    request.allocated_group_block_ids = sched.kv_cache_manager.ensure_group_blocks(
        name, max(1, computed), partition=partition, load_tokens=length)
    sched.requests[name] = request
    sched.running.append(request)
    return request


def warm(manager, tokens, length, partition):
    name = f"seed-{partition}"
    manager.ensure_group_blocks(name, length, partition=partition)
    manager.cache_group_blocks(name, manager.compute_group_block_hashes(tokens), length, {})
    manager.release_all_group_requests(name)


def apply(sched, output):
    tokens = {s.request.request_id: 7 for s in output.scheduled_requests
              if s.num_computed_tokens + s.num_new_tokens >= s.request.num_prefill_tokens}
    sched.update_from_output(output, tokens)


@pytest.mark.parametrize("enabled,available_hit,wait", [
    (False, 8192, False),  # With DDR, even an empty tier lets Prefill favor the idle group.
    (True, 8192, True),
    (True, 8224, False),
    (True, 16384, False),
])
def test_prefill_compares_available_prefix_with_busy_prefix(enabled, available_hit, wait):
    manager = cache(enabled=enabled)
    tokens = list(range(32769))
    if not enabled:
        manager.tiering = TieredCache(manager, Backend(), 200_000)
    warm(manager, tokens, available_hit, 0)
    warm(manager, tokens, 32736, 1)
    sched = scheduler(manager)
    owner(sched, "held", 129, 128, 1, scheduling_held=True)
    sched.held_with_inflight_chunk.add("held")
    incoming = Request("incoming", tokens, max_new_tokens=1)
    sched.add_request(incoming)

    first = sched.schedule()
    if wait:
        assert not first.scheduled_requests
        assert incoming.status == RequestStatus.WAITING
        assert incoming.request_id not in manager._group_request_partitions
        return
    step, = first.scheduled_requests

    assert step.request is incoming
    assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (0, available_hit, 8192)


@pytest.mark.parametrize("enabled", [False, True])
def test_prefill_preserves_busy_prefix_when_only_one_blocker_chunk_remains(enabled):
    manager = cache(enabled=enabled)
    tokens = list(range(32769))
    warm(manager, tokens, 32736, 1)
    sched = scheduler(manager, batch_tokens=16384)
    blocker = owner(sched, "blocker", 16704, 8192, 1)
    incoming = Request("incoming", tokens, max_new_tokens=1)
    sched.add_request(incoming)

    first = sched.schedule()
    assert first.scheduled_requests[0].request is blocker
    assert first.scheduled_requests[0].num_new_tokens == 8192
    assert len(first.scheduled_requests) == 1
    sched.prepare_after_dispatch()
    if enabled:
        assert incoming.request_id not in manager._group_request_partitions
    else:
        assert incoming.cache_partition == 1 and incoming.request_id in sched._prepared

    apply(sched, first)
    final_chunk, admitted = sched.schedule().scheduled_requests
    assert final_chunk.request is blocker and final_chunk.num_new_tokens == 320
    assert admitted.request is incoming
    assert (admitted.cache_partition, admitted.num_computed_tokens, admitted.num_new_tokens) == (1, 32736, 33)


def test_hbm_busy_prefix_allows_one_finishing_request_without_binding_the_head():
    manager = cache(enabled=False)
    tokens = list(range(32769))
    warm(manager, tokens, 32736, 1)
    sched = scheduler(manager, batch_tokens=16384)
    owner(sched, "busy", 24576, 8192, 1)
    for name, prompt in (("head", tokens), ("long", [3] * 8193), ("short", [4]), ("next", [5])):
        sched.add_request(Request(name, prompt, max_new_tokens=1))
    assert [s.request.request_id for s in sched.schedule().scheduled_requests] == ["busy", "short"]
    sched.prepare_after_dispatch()
    assert sched.waiting[0].request_id == "head" and sched.waiting[0].cache_partition is None
    assert sched._lookahead == 3
    sched.add_request(Request("retry", [6], max_new_tokens=1))
    sched.prioritize_new("retry")
    sched._track_waiting_head(sched.waiting[0])
    sched.abort_request("retry")
    sched._track_waiting_head(sched.waiting[0])
    assert sched._lookahead == 3


@pytest.mark.parametrize("tiered,limit", [(False, 8), (True, 16)])
def test_prefill_early_binding_limit(tiered, limit):
    manager = cache(enabled=False, partitions=4, slots=4)
    if tiered:
        manager.tiering = TieredCache(manager, Backend(), 200_000)
    sched = scheduler(manager, batch_tokens=32768)
    for i in range(17):
        sched.add_request(Request(str(i), [i] * 16384, max_new_tokens=1))
    assert len(sched.schedule().scheduled_requests) == 4
    sched.prepare_after_dispatch()
    assert len(sched.running) + len(sched._prepared) == len(manager._group_request_partitions) == limit


@pytest.mark.parametrize("in_flight,left,prefix_tokens,wait", [
    (True, 8192, 32736, True),
    (False, 8192, 32736, False),
    (True, 8193, 32736, False),
    (True, 8192, 24544, False),
])
def test_prefill_waits_for_inflight_progress_only_when_one_warm_chunk_can_finish(in_flight, left, prefix_tokens, wait):
    manager = cache()
    tokens = list(range(32769))
    warm(manager, tokens, prefix_tokens, 1)
    sched = scheduler(manager)
    blocker = owner(sched, "blocked", 8192 + left, 8192, 1, scheduling_held=True)
    if in_flight:
        sched.held_with_inflight_chunk.add(blocker.request_id)
    incoming = Request("incoming", tokens, max_new_tokens=1)
    sched.add_request(incoming)

    first = sched.schedule()
    if wait:
        assert not first.scheduled_requests
        assert incoming.request_id not in manager._group_request_partitions
        sched.held_with_inflight_chunk.clear()
        first = sched.schedule()
    step, = first.scheduled_requests
    assert step.request is incoming
    assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (0, 0, 8192)


@pytest.mark.parametrize("length,hit,expected", [
    (12000, 256, 0),   # Mandatory replay consumes the entire hit.
    (12000, 512, 0),   # Both groups need two chunks.
    (8320, 512, 1),    # Reuse saves a chunk.
    (16384, 8192, 1),  # Preserve long prefix affinity even when both need two chunks.
])
def test_hbm_first_balances_short_hits_after_replay(length, hit, expected):
    manager = cache(enabled=False)
    tokens = list(range(length))
    warm(manager, tokens, hit, 1)
    config = scheduler(manager, prefill_chunk_alignment=256, prefix_cache_replay_before_hit=True,
                       speculative_prefix_cache_replay_tokens=256).config
    sched = PrefillScheduler(config=config, kv_cache_manager=manager, prefer_hbm=True)
    owner(sched, "held", 16384, 8192, 1, scheduling_held=True)
    incoming = Request("new", tokens, max_new_tokens=1)
    sched.add_request(incoming)
    batch = sched.schedule()
    assert incoming.cache_partition == expected
    assert batch.is_empty == (expected == 1)


@pytest.mark.parametrize("length,expected", [
    (8319, [(7808, 511)]), (8320, [(8064, 256)]), (16256, [(8064, 8192)]),
    (16257, [(8064, 8064), (16128, 129)]), (24577, [(8064, 8064), (16128, 8192), (24320, 257)]),
])
def test_replay_aligns_publication_without_rounding_the_terminal_chunk(length, expected):
    manager = KvCacheManager(enable_prefix_cache=True)
    manager.init_groups((
        KVCacheGroupSpec("c1a", (20,), KVCacheSpec(128, 16), 512, num_blocks=512),
        KVCacheGroupSpec("c2a", (2,), KVCacheSpec(256, 16, 2), 256, num_blocks=256),
    ), max_batch_size=16)
    tokens = list(range(length))
    warm(manager, tokens, 8192, 0)
    sched = scheduler(manager, prefill_chunk_alignment=256, prefix_cache_replay_before_hit=True,
                      speculative_prefix_cache_replay_tokens=128)
    req = Request("hot", tokens, max_new_tokens=1)
    sched.add_request(req)
    for start, size in expected:
        out = sched.schedule()
        step, = out.scheduled_requests
        assert (step.num_computed_tokens, step.num_new_tokens) == (start, size)
        assert req.prefix_cache_hit_tokens == expected[0][0] + 128
        apply(sched, out)
    sched.finish_prefilled_request("hot")
    assert not sched.requests


@pytest.mark.parametrize("slots, expected", [(1, 0), (8, 1)])
def test_hbm_first_can_defer_a_busy_hit_but_never_exceeds_slots(slots, expected):
    manager = cache(enabled=False, slots=slots)
    tokens = list(range(32769))
    warm(manager, tokens, 32736, 1)
    sched = PrefillScheduler(config=scheduler(manager).config, kv_cache_manager=manager,
                             binding_limit=2, prefer_hbm=True)
    owner(sched, "held", 129, 128, 1, scheduling_held=True)
    incoming = Request("hot", tokens, max_new_tokens=1)
    sched.add_request(incoming)
    batch = sched.schedule()
    if expected:
        assert not batch.scheduled_requests and sched._prepared["hot"].request.cache_partition == 1
        sched.running[0].scheduling_held = False
        assert sched.schedule().scheduled_requests[0].request.request_id == "held"
    else:
        assert batch.scheduled_requests[0].cache_partition == 0


def test_prefill_preserves_warm_prefix_with_multiple_busy_partitions():
    manager = cache(partitions=4)
    tokens = list(range(32769))
    warm(manager, tokens, 32736, 2)
    sched = scheduler(manager)
    other = owner(sched, "other", 16512, 16384, 1, scheduling_held=True)
    warm_blocker = owner(sched, "warm-blocker", 16512, 16384, 2, scheduling_held=True)
    sched.held_with_inflight_chunk.update((other.request_id, warm_blocker.request_id))
    incoming = Request("incoming", tokens, max_new_tokens=1)
    sched.add_request(incoming)

    assert sched.schedule().is_empty
    assert list(sched.waiting) == [incoming]
    assert manager.group_request_partition(incoming.request_id) is None

    warm_blocker.scheduling_held = False
    sched.held_with_inflight_chunk.remove(warm_blocker.request_id)
    final, step = sched.schedule().scheduled_requests

    assert final.request is warm_blocker
    assert step.request is incoming
    assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (2, 32736, 33)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_prefill_busy_prefix_fallback_resumes_or_releases(enabled, cancel):
    manager = cache(enabled=enabled, partitions=1)
    tokens = list(range(32769))
    warm(manager, tokens, 32736, 0)
    sched = scheduler(manager)
    blocker = owner(sched, "blocker", 16512, 16384, 0, scheduling_held=True)
    sched.held_with_inflight_chunk.add(blocker.request_id)
    incoming = Request("incoming", tokens, max_new_tokens=1)
    sched.add_request(incoming)

    assert sched.schedule().is_empty
    assert (incoming.request_id in sched._prepared) is not enabled
    assert manager.group_request_partition(incoming.request_id) == (None if enabled else 0)

    if cancel:
        sched.abort_request(incoming.request_id)
        assert incoming.request_id not in sched._prepared
        assert manager.group_request_partition(incoming.request_id) is None
        assert not any(sched._ready.values())

    blocker.scheduling_held = False
    sched.held_with_inflight_chunk.clear()
    output = sched.schedule()
    assert [step.request for step in output.scheduled_requests] == ([blocker] if cancel else [blocker, incoming])
    if not cancel:
        step = output.scheduled_requests[-1]
        assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (0, 32736, 33)
    apply(sched, output)
    for request in tuple(sched.running):
        sched.finish_prefilled_request(request.request_id)
    assert not sched.has_work()
    assert not manager._group_request_partitions
    assert all(not block.ref_cnt for pool in manager._group_pools.values() for block in pool.blocks)


def test_prefill_capacity_fallback_scans_history_linearly(monkeypatch):
    manager = cache()
    for request_id in ("held-0", "held-1"):
        manager.ensure_group_blocks(request_id, 63488, partition=0)
    tokens = list(range(8193))
    manager.cache_group_blocks("held-0", manager.compute_group_block_hashes(tokens), 4096, {})
    sched = scheduler(manager)
    incoming = Request("incoming", tokens, max_new_tokens=1)
    sched.add_request(incoming)
    scans = []
    page_reads = 0
    select = manager.select_group_prefix_blocks
    ref_count = KVCacheBlock.ref_cnt

    def tracked(*args, **kwargs):
        scans.append(kwargs.get("partition"))
        return select(*args, **kwargs)

    def read_ref_count(block):
        nonlocal page_reads
        page_reads += 1
        return ref_count.__get__(block)

    monkeypatch.setattr(manager, "select_group_prefix_blocks", tracked)
    monkeypatch.setattr(KVCacheBlock, "ref_cnt", property(read_ref_count, ref_count.__set__))
    step, = sched.schedule().scheduled_requests

    assert step.request is incoming
    assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (1, 0, 8192)
    assert sorted(scans) == [0, 1]
    assert page_reads < 4 * (4096 // 32) + 3 * (8192 // 32)


def test_decode_fixed_prompt_capacity_failure_skips_shorter_boundaries():
    manager = KvCacheManager(enable_dplb=True)
    manager.init_groups((KVCacheGroupSpec(
        "kv", (0,), KVCacheSpec(128, 128, 1), 8192,
        num_blocks=8192, num_partitions=1, max_requests_per_partition=2,
    ),), max_batch_size=2)
    tokens = list(range(1_048_576))
    cached_tokens = 8191 * 128
    manager.ensure_group_blocks("occupied", cached_tokens, partition=0)
    hashes = manager.compute_group_block_hashes(tokens)
    manager.cache_group_blocks("occupied", hashes, cached_tokens, {})
    manager.ensure_group_blocks("full", 128, partition=0)
    calls = 0
    original = manager._prefix_fits_allocation

    def tracked(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    manager._prefix_fits_allocation = tracked
    started = monotonic()
    result = manager.select_group_prefix_blocks(
        hashes, max_cache_hit_tokens=len(tokens), partition=0,
        allocation_tokens=len(tokens),
    )
    elapsed = monotonic() - started
    assert result == ({}, 0, None)
    assert calls == 0
    assert elapsed < 1.0


def test_prefill_core_reuses_busy_prefix_after_inflight_chunk_drains(monkeypatch):
    manager = cache(partitions=4)
    tokens = list(range(32769))
    warm(manager, tokens, 32736, 1)
    sched = scheduler(manager, async_scheduling=True, prefill_chunk_alignment=128)
    owner(sched, "blocker", 16640, 8192, 1)
    pending = sched.schedule()
    sched.advance_after_schedule(pending)
    incoming = Request("incoming", tokens, max_new_tokens=1)
    sched.add_request(incoming)
    cold = Request("cold", list(range(200000, 261441)), max_new_tokens=1)
    short = Request("short", list(range(300000, 300064)), max_new_tokens=1)
    sched.add_request(cold)
    sched.add_request(short)

    chunks = asyncio.Queue(maxsize=PREFILL_CHUNK_QUEUE_CAPACITY)
    for _ in range(chunks.maxsize - 1):
        chunks.put_nowait(object())
    core = PrefillCore.__new__(PrefillCore)
    core.scheduler = sched
    core.service = SimpleNamespace(
        chunks={"blocker": chunks}, requests={"blocker": SimpleNamespace(cancelled=False, error=None)},
    )
    core._batch_queue = deque([(1, pending)])
    monkeypatch.setattr(ReplicaEngineCore, "_try_dispatch_step", lambda self: self.scheduler.schedule())

    first = core._try_dispatch_step()
    short_step, = first.scheduled_requests
    assert short_step.request is short and short_step.num_new_tokens == 64
    assert list(sched.waiting) == [incoming, cold]
    assert not set((incoming.request_id, cold.request_id)) & manager._group_request_partitions.keys()
    sched.advance_after_schedule(first)
    core._batch_queue.popleft()
    apply(sched, pending)
    chunks.get_nowait()
    final, warm_suffix, cold_start = core._try_dispatch_step().scheduled_requests

    assert final.request.request_id == "blocker" and final.num_new_tokens == 256
    assert warm_suffix.request is incoming
    assert (warm_suffix.cache_partition, warm_suffix.num_computed_tokens, warm_suffix.num_new_tokens) == (1, 32736, 33)
    assert cold_start.request is cold and cold_start.num_new_tokens > 0


@pytest.mark.parametrize("enabled", [False, True])
def test_prefill_long_requests_finish_in_order_within_shared_budget(enabled):
    manager = cache(enabled=enabled, partitions=4)
    sched = scheduler(manager)
    for index in range(4):
        start = index * 40000
        sched.add_request(Request(f"cold-{index}", list(range(start, start + 32768)), max_new_tokens=1))

    finished = []
    for dispatch in range(1, 17):
        output = sched.schedule()
        assert sum(step.num_new_tokens for step in output.scheduled_requests) == 8192
        apply(sched, output)
        for request in tuple(sched.running):
            if request.prefill_complete:
                finished.append((request.request_id, dispatch))
                sched.finish_prefilled_request(request.request_id)

    assert finished == [("cold-0", 4), ("cold-1", 8), ("cold-2", 12), ("cold-3", 16)]
    assert not sched.waiting and not sched.running
    assert not manager._group_request_partitions


def test_prefill_preserves_depth_two_pipeline_and_terminal_barriers():
    manager = cache(partitions=4)
    sched = scheduler(manager, async_scheduling=True, prefill_chunk_alignment=128)
    for i, length in enumerate((32768, 24577, 16391, 65)):
        sched.add_request(Request(str(i), list(range(i * 40000, i * 40000 + length)), max_new_tokens=1))
    pending = []
    depth_two = False
    for _ in range(64):
        output = sched.schedule()
        if output.scheduled_requests:
            assert sum(s.num_new_tokens for s in output.scheduled_requests) <= 8192
            sched.advance_after_schedule(output)
            pending.append(output)
        if pending and (len(pending) == 2 or output.is_empty):
            depth_two |= len(pending) == 2
            apply(sched, pending.pop(0))
        if all(r.prefill_complete for r in sched.running):
            break
    assert depth_two and not pending
    assert all(sched.requests[str(i)].prefill_complete for i in range(4))
    for i in range(4):
        sched.finish_prefilled_request(str(i))
    assert not manager._group_request_partitions


def test_after_dispatch_preparation_keeps_idle_partition_schedulable():
    sched = scheduler(cache(), async_scheduling=True)
    continuing = owner(sched, "continuing", 16384, 8192, 0)
    upcoming = Request("upcoming", list(range(40000, 40064)), max_new_tokens=1)
    sched.add_request(upcoming)

    first = sched.schedule()
    terminal, = first.scheduled_requests
    assert terminal.request is continuing and terminal.num_new_tokens == 8192
    sched.advance_after_schedule(first)
    sched.prepare_after_dispatch()

    second, = sched.schedule().scheduled_requests
    assert second.request is upcoming and second.cache_partition == 1


def test_blocked_new_admission_does_not_strand_continuation():
    manager = cache(slots=1)
    sched = scheduler(manager)
    sched.add_request(Request("long", list(range(32768)), max_new_tokens=1))
    apply(sched, sched.schedule())
    manager.ensure_group_blocks("retained", 32, partition=1)
    sched.add_request(Request("waiting", list(range(40000, 40064)), max_new_tokens=1))
    step, = sched.schedule().scheduled_requests
    assert step.request.request_id == "long"
    assert list(r.request_id for r in sched.waiting) == ["waiting"]
    assert manager.group_request_partition("waiting") is None


def decode_service(manager):
    return Service(SimpleNamespace(prefill=(0,), decode=(0,), capacity=32),
                   SimpleNamespace(node_id="d"), "decode", object(),
                   SimpleNamespace(kv_cache_manager=manager), None)


def ready(manager, request_id):
    manager.authorize_group_cache_write(request_id)
    manager.commit_group_cache(request_id)


def test_decode_handoff_progress_breaks_ties_between_equal_reservations():
    manager = cache()
    service = decode_service(manager)
    manager.reserve_group_cache("future", "future", 1024, prompt_token_count=512, partition=0)
    manager.reserve_group_cache("active", "active", 1024, prompt_token_count=512, partition=1)
    ready(manager, "active")
    manager.adopt_group_cache("active")
    service.requests["future"] = SimpleNamespace(end=0)
    assert manager.select_group_partition("probe", 1024) == 0
    assert manager._group_request_tokens["future"] == 512
    ready(manager, "future")
    assert manager.select_group_partition("probe", 1024) == 1


@pytest.mark.parametrize("incoming,selected", [(16, 1), (1536, 0)])
def test_decode_keeps_count_and_kv_axes_for_runnable_requests(incoming, selected):
    manager = cache()
    decode_service(manager)
    for name, length, partition in (("short", 32, 0), ("long", 2048, 1)):
        manager.reserve_group_cache(name, name, length + 1, prompt_token_count=length, partition=partition)
        ready(manager, name)
        manager.adopt_group_cache(name)
    assert manager.select_group_partition("probe", incoming) == selected


@pytest.mark.parametrize("length", [31, 32])
def test_cold_decode_scores_both_sides_of_page_boundary(length):
    manager = cache(enabled=False)
    manager.ensure_group_blocks("long", 1024, partition=0)
    manager.ensure_group_blocks("short", 32, partition=1)
    lease = manager.reserve_group_cache(
        "new", "new", length, partitions=(0, 1), shareable_group_names=("kv",),
        prefix_block_hashes=manager.compute_group_block_hashes(list(range(length))),
        placement_score=decode_prefix_score(manager, {}, 8192),
    )
    assert (lease.partition, lease.prefix_hit_tokens) == (1, 0)


def test_decode_confirmed_prefill_progress_changes_predicted_arrival_load():
    manager = cache()
    service = decode_service(manager)
    for p in range(2):
        name = f"receiving-{p}"
        manager.reserve_group_cache(name, name, 1024, prompt_token_count=512, partition=p)
        service.requests[name] = SimpleNamespace(end=0)
    service.requests["receiving-0"].end = 384
    service.requests["receiving-1"].end = 128
    assert manager.select_group_partition("probe", 32) == 1
    service.requests["receiving-0"].end = 0
    assert manager.select_group_partition("probe", 32) == 0
    manager.reserve_group_cache("busy", "busy", 256, partition=1)
    ready(manager, "busy")
    score = decode_prefix_score(manager, service.requests, 8192)
    assert score(1, 16384) < score(0, 0) < score(1, 256)


def test_decode_step_width_is_a_preference_and_context_breaks_ties():
    manager = cache()
    manager.iter_group_load = lambda: iter([("long", 0, 800000), ("short", 1, 1024), ("next", 1, 1024)])
    # Without a per-step cap, the existing TP1 policy still prefers fewer reservations.
    score = decode_prefix_score(manager, {}, 8192)
    assert score(0, 0) < score(1, 0)
    score = decode_prefix_score(manager, {}, 8192, soft_cap=12)
    assert score(1, 0) < score(0, 0)
    assert score(0, 16384) < score(1, 0)
    score = decode_prefix_score(manager, {}, 8192, soft_cap=2)
    assert score(0, 0) < score(1, 16384)
    score = decode_prefix_score(manager, {}, 8192, soft_cap=1)
    assert score(1, 16384) < score(0, 0)


def test_future_decode_owners_still_enforce_capacity_and_uncertain_write_safety():
    manager = cache(slots=1)
    decode_service(manager)
    for p in range(2):
        manager.reserve_group_cache(str(p), str(p), 128, prompt_token_count=64, partition=p)
    with pytest.raises(KVCacheCapacityError):
        manager.reserve_group_cache("overflow", "overflow", 128, prompt_token_count=64)
    manager.authorize_group_cache_write("0")
    result = manager.quarantine_group_cache("0")
    assert result.state is GroupReservationState.QUARANTINED
    with pytest.raises(RuntimeError, match="native writer"):
        manager.release_group_cache("0")
    assert manager.group_request_partition("0") == 0
    assert not manager.can_ensure_group_blocks("new", 32, partition=0)
    manager.release_group_cache("0", confirmed_stopped=True)
    assert manager.can_ensure_group_blocks("new", 32, partition=0)


def test_future_arrivals_spread_even_when_none_are_runnable():
    manager = cache(partitions=4)
    decode_service(manager)
    placements = [manager.reserve_group_cache(str(i), str(i), 128, prompt_token_count=64).partition
                  for i in range(8)]
    assert sorted(placements.count(p) for p in range(4)) == [2, 2, 2, 2]


def test_decode_reservations_spread_with_uneven_runnable_load():
    manager = cache(partitions=4)
    service = decode_service(manager)
    for partition in (1, 2, 3):
        request = f"active-{partition}"
        manager.reserve_group_cache(request, request, 2048, prompt_token_count=1024, partition=partition)
        ready(manager, request)
        manager.adopt_group_cache(request)

    arrivals = [f"arriving-{index}" for index in range(6)]
    for request in arrivals:
        service.requests[request] = SimpleNamespace(end=0)
        manager.reserve_group_cache(request, request, 2048, prompt_token_count=1024)

    for request in arrivals:
        ready(manager, request)
        manager.adopt_group_cache(request)
    runnable = [0] * 4
    for lease in manager.reservations._group_reservations.values():
        assert lease.state is GroupReservationState.IN_USE
        runnable[lease.partition] += 1
    assert sorted(runnable) == [2, 2, 2, 3]


def test_local_scheduler_retains_original_policy():
    manager = cache()
    Scheduler(SchedulerConfig(), manager)
    assert manager.dplb_partition_load is None


def test_a5_tiered_score_keeps_hot_hbm_local_and_beats_cold_miss():
    from pypto_serving.model.deepseek_v41.pd import _a5_tiered_score

    # Normal queue on resident HBM DP stays local instead of triggering cross-DP DDR restore.
    local_hbm = _a5_tiered_score(None, 0, work=10, chunks=1, hit=65536, needs_load=False, size=0)
    remote_ddr = _a5_tiered_score(None, 1, work=0, chunks=1, hit=65536, needs_load=True, size=200_000_000)
    assert local_hbm < remote_ddr

    # Massive queue on resident HBM DP sheds waiting request to an idle DP via DDR restore.
    trapped_hbm = _a5_tiered_score(None, 0, work=60, chunks=1, hit=65536, needs_load=False, size=0)
    assert remote_ddr < trapped_hbm

    # DDR-only hit still beats cold recompute (hit == 0) on an idle DP.
    cold_recompute = _a5_tiered_score(None, 2, work=0, chunks=17, hit=0, needs_load=False, size=0)
    assert remote_ddr < cold_recompute


def test_decode_soft_skew_score_prefers_resident_hbm_over_ddr_restore():
    from pypto_serving.pd.load_balancing import _DecodeSoftSkewScore

    # Partition 0 has slightly higher load (within soft skew) and resident HBM; partition 1 requires DDR load.
    score = _DecodeSoftSkewScore(
        loads=[[5.0, 20000.0, 5, 20000], [2.0, 8000.0, 2, 8000]],
        first=0,
        min_assigned=2,
        max_skew=4,
        penalty_tokens_per_excess=8192,
    )
    hbm_rank = score.with_restore(0, hit=32768, restore_bytes=0, fresh_bytes=0)
    ddr_rank = score.with_restore(1, hit=32768, restore_bytes=10_000_000, fresh_bytes=10_000_000)
    cold_rank = score.with_restore(1, hit=0, restore_bytes=0, fresh_bytes=0)
    assert hbm_rank < ddr_rank < cold_rank
