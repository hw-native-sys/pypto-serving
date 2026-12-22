# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from dataclasses import replace

import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.observability.dplb_dfx import DplbDfxConfig, DplbDfxRecorder
from pypto_serving.pd.scheduler import PrefillScheduler
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.memory.tiering.cache import TieredCache
from pypto_serving.serving.sched.scheduler import Request, SchedulerConfig
from pypto_serving.serving.sched.scheduler import RequestStatus
from tests.unit.serving.memory.test_cache_offload import Backend, evict, fixture, warm
from tests.unit.serving.test_dplb_dfx import records
from tests.unit.serving.test_grouped_prefix_cache import _prefill_scheduler, manager, prompt


def scheduler(cache, *, window=5):
    config = replace(_prefill_scheduler(cache).config, max_num_scheduled_tokens=128 * cache.group_partition_count,
                     max_num_scheduled_tokens_per_partition=128)
    return PrefillScheduler(config=config, kv_cache_manager=cache, waiting_window=window)


def add(sched, name, tokens):
    request = Request(name, tokens, max_new_tokens=16)
    sched.add_request(request)
    return request


def confirm(sched, output):
    sampled = {step.request.request_id: [11] for step in output.scheduled_requests
               if step.num_computed_tokens + step.num_new_tokens == step.request.num_prefill_tokens}
    sched.update_from_output(output, sampled)
    for name in sampled:
        sched.finish_prefilled_request(name)


@pytest.mark.parametrize("enable_chunk_prefill", [True, False])
def test_prefill_admission_stays_within_per_partition_budget(enable_chunk_prefill):
    cache = manager(enabled=False, partitions=1)
    config = replace(_prefill_scheduler(cache).config, max_num_scheduled_tokens=128,
                     max_num_scheduled_tokens_per_partition=64, enable_chunk_prefill=enable_chunk_prefill)
    sched = PrefillScheduler(config=config, kv_cache_manager=cache)
    first = add(sched, "first", [1] * 48)
    second = add(sched, "second", [2] * 48)
    for request in (first, second):
        output = sched.schedule()
        step, = output.scheduled_requests
        assert (step.request, step.num_new_tokens) == (request, 48)
        confirm(sched, output)


def test_prefill_waiting_uses_budget_remaining_after_running():
    cache = manager(enabled=False, partitions=1)
    config = replace(_prefill_scheduler(cache).config, max_num_scheduled_tokens=128,
                     max_num_scheduled_tokens_per_partition=64)
    sched = PrefillScheduler(config=config, kv_cache_manager=cache)
    running = add(sched, "running", [1] * 96)
    output = sched.schedule()
    assert output.num_prefill_tokens == 64
    confirm(sched, output)
    waiting = add(sched, "waiting", [2] * 48)

    assert [(step.request, step.num_new_tokens) for step in sched.schedule().scheduled_requests] == [
        (running, 32), (waiting, 32),
    ]


def test_single_dispatch_holds_binding_until_handoff():
    cache = manager(partitions=4, slots=8)
    config = replace(_prefill_scheduler(cache).config, max_num_running_reqs=32, enable_chunk_prefill=False)
    sched = PrefillScheduler(config=config, kv_cache_manager=cache, binding_limit=16)
    requests = [add(sched, str(i), [i]) for i in range(17)]
    output = sched.schedule()
    assert [step.request for step in output.scheduled_requests] == requests[:16]
    sched.update_from_output(output, {req.request_id: [11] for req in requests[:16]})
    assert sched.schedule().is_empty and requests[-1].cache_partition is None
    sched.finish_prefilled_request(requests[0].request_id)
    step, = sched.schedule().scheduled_requests
    assert step.request is requests[-1]


@pytest.mark.parametrize("capture", [False, True])
def test_binding_limit_applies_after_dispatch_and_releases_on_cancel(capture, tmp_path):
    cache = manager(enabled=False, partitions=1, slots=4)
    if capture:
        cache.dplb_dfx = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
        assert cache.dplb_dfx.start()
    config = replace(_prefill_scheduler(cache).config, max_num_running_reqs=4, max_num_scheduled_tokens=64,
                     max_num_scheduled_tokens_per_partition=64)
    sched = PrefillScheduler(config=config, kv_cache_manager=cache, binding_limit=2)
    first, second, third = [add(sched, str(i), [i] * 64) for i in range(3)]
    output = sched.schedule()
    sched.advance_after_schedule(output)
    sched.prepare_after_dispatch()
    assert sched.running == [first] and list(sched._prepared) == ["1"]
    assert list(sched.waiting) == [third] and "2" not in cache._group_request_partitions
    sched.abort_request(second.request_id)
    assert "1" not in cache._group_request_partitions
    confirm(sched, output)
    assert sched.schedule().scheduled_requests[0].request is third
    if capture:
        placement, = [row for row in records(cache.dplb_dfx)
                      if row["event"] == "placement_commit" and row["request_id"] == "1"]
        assert placement["placement_path"] == "deferred"
        assert placement["ranked"] == [placement["selected_group"]] == [0]
        assert placement["groups"][0]["feasible"]


@pytest.mark.parametrize("physical,limit", [(2, None), (4, 2)])
def test_wait_for_prefix_keeps_last_slot_for_queue_head(monkeypatch, physical, limit):
    cache = manager(enabled=True, partitions=1, slots=2)
    config = replace(_prefill_scheduler(cache).config, max_num_running_reqs=physical)
    sched = PrefillScheduler(config=config, kv_cache_manager=cache, binding_limit=limit)
    running = Request("running", [1] * 128, max_new_tokens=1,
                      status=RequestStatus.RUNNING, scheduling_held=True, cache_partition=0)
    sched.requests[running.request_id] = running
    sched.running.append(running)
    head = add(sched, "head", [2] * 128)
    later = add(sched, "later", [3] * 8)
    calls = []

    def assign(request, token_budget, *, join_batch, wait_for_prefix=(), finish_only=False):
        calls.append(request.request_id)
        if request is head:
            from pypto_serving.pd.scheduler import _Assignment
            return _Assignment.WAIT_FOR_PREFIX
        raise AssertionError("short bypass must preserve the final running slot")

    monkeypatch.setattr(sched, "_try_assign", assign)
    assert sched.schedule().is_empty
    assert list(sched.waiting) == [head, later]
    assert calls == [head.request_id]


@pytest.mark.parametrize("window", [1, 5])
def test_prefill_bypasses_once_per_round_until_head_leaves(monkeypatch, window):
    sched = scheduler(manager(enabled=False), window=window)
    head = add(sched, "head", prompt(0, 96))
    later = [add(sched, str(i), prompt(i + 1, 96)) for i in range(6)]
    blocked = {head.request_id}
    choose = sched._choose_placement
    monkeypatch.setattr(sched, "_choose_placement", lambda r, budget:
                        None if r.request_id in blocked else choose(r, budget))
    for request in later[:window - 1]:
        output = sched.schedule()
        assert [step.request for step in output.scheduled_requests] == [request]
        confirm(sched, output)
    assert sched.schedule().is_empty and sched.waiting[0] is head
    sched.abort_request(head.request_id)
    blocked.add(sched.waiting[0].request_id)
    assert len(sched.schedule().scheduled_requests) == int(window > 1)


def test_prefill_unrelated_busy_partition_does_not_block_restore_bypass():
    cache, tier, backend = fixture()
    cache.enable_dplb = True
    tokens = prompt(1, 512)
    assert warm(cache, tokens) > 0
    evict(cache)
    sched = scheduler(cache)
    running = add(sched, "running", prompt(2, 256))
    confirm(sched, sched.schedule())
    running.scheduling_held = True
    sched.held_with_inflight_chunk.add(running.request_id)
    head = add(sched, "head", prompt(3, 384))
    later = add(sched, "later", tokens)
    backend.hold = True

    assert sched.schedule().is_empty
    assert list(sched.waiting) == [head]
    assert set(tier.pending) == {later.request_id}


@pytest.mark.parametrize("cached_tokens", [64, 112])
def test_prefill_restores_shorter_ddr_prefix_with_first_step_capacity(cached_tokens):
    cache = KvCacheManager(enable_dplb=True)
    cache.init_groups((KVCacheGroupSpec(
        "kv", (0,), KVCacheSpec(16, 16, 1), 8, num_blocks=8,
    ),), max_batch_size=1)
    backend = Backend()
    cache.tiering = tier = TieredCache(cache, backend, 200_000)
    tokens = list(range(cached_tokens + 1))
    cache.ensure_group_blocks("seed", cached_tokens, partition=0)
    cache.cache_group_blocks("seed", cache.compute_group_block_hashes(tokens), cached_tokens, {})
    cache.release_all_group_requests("seed")
    tier.progress()
    tier.progress()
    evict(cache)
    cache.ensure_group_blocks("occupied", 64, partition=0)
    sched = PrefillScheduler(config=SchedulerConfig(
        max_num_scheduled_tokens=16, max_seq_len=128,
    ), kv_cache_manager=cache)
    incoming = add(sched, "incoming", tokens)
    backend.hold = True

    assert sched.schedule().is_empty
    assert tier.pending[incoming.request_id].boundary == 48
    assert len(tier.loads) == 3
    assert cache.group_request_partition(incoming.request_id) == 0
    for load in tier.loads.values():
        load.future.set_result(dict(bytes=1, stopped=True, native_completed=True))
    tier.progress()
    output = sched.schedule()
    step, = output.scheduled_requests
    assert (step.request, step.num_computed_tokens, step.num_new_tokens) == (incoming, 48, 16)
    confirm(sched, output)
    cache.release_all_group_requests("occupied")
    for _ in range((cached_tokens - 64) // 16 + 1):
        confirm(sched, sched.schedule())
    assert not sched.has_work() and not tier.loads and not tier.pending


def test_pd_tiered_prefix_hit_records_evaluated_group_as_hit(tmp_path):
    cache, tier, _ = fixture(1)
    cache.enable_dplb = False
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start()
    cache.dplb_dfx = recorder
    tokens = prompt(1, 512)
    assert warm(cache, tokens) > 0
    tier.progress()
    tier.progress()
    evict(cache)
    sched = scheduler(cache)
    add(sched, "incoming", tokens)

    assert sched.schedule().is_empty
    tier.progress()
    output = sched.schedule()
    assert output.scheduled_requests
    placement_events = [event for event in records(recorder) if event["event"] == "placement_commit"]
    assert placement_events
    group = placement_events[-1]["groups"][0]
    assert group["prefix_hit_tokens"] > 0
    assert group["prefix_status"] == "hit"
    assert recorder.close()


@pytest.mark.parametrize("partitions", [1, 2])
def test_prefill_starts_multiple_loads_and_admits_in_compute_ready_order(partitions, monkeypatch):
    cache, tier, backend = fixture(partitions)
    prompts = [prompt(i, 512) for i in (1, 2)]
    hits = {str(i): warm(cache, tokens, f"seed-{i}") for i, tokens in enumerate(prompts)}
    resident = scheduler(cache)
    add(resident, "resident", prompts[1])
    with monkeypatch.context() as patch:
        patch.setattr(tier, "matching_checkpoint_boundaries", lambda *_: pytest.fail("resident prefix scanned DDR"))
        output = resident.schedule()
        step, = output.scheduled_requests
        assert step.num_computed_tokens == hits["1"]
    confirm(resident, output)
    tier.progress()
    evict(cache)
    sched = scheduler(cache)
    if partitions == 1:
        old = add(sched, "old", prompt(3, 384))
        confirm(sched, sched.schedule())
    early, late = [add(sched, str(i), tokens) for i, tokens in enumerate(prompts)]
    backend.hold = True

    output = sched.schedule()
    if partitions == 1:
        assert not tier.pending and list(sched.waiting) == [early, late]
        sched.prepare_after_dispatch()
    assert not sched.waiting and set(tier.pending) == {"0", "1"}
    assert len({early.cache_partition, late.cache_partition}) == partitions
    assert [step.request.request_id for step in output.scheduled_requests] == (["old"] if partitions == 1 else [])
    confirm(sched, output)
    if partitions == 2:
        sched.abort_request(early.request_id)
        pending = [load for load in tier.loads.values() if load.request == early.request_id]
        assert pending and all(load.block.ref_cnt and load.page.readers for load in pending)
    for request in (late, early):
        for load in tier.loads.values():
            if load.request == request.request_id:
                load.future.set_result(dict(bytes=1, stopped=True, native_completed=True))
    tier.progress()

    for request in ([old, late, early] if partitions == 1 else [late]):
        output = sched.schedule()
        step, = output.scheduled_requests
        assert step.request is request and step.num_computed_tokens == hits.get(request.request_id, 256)
        confirm(sched, output)
    assert not sched.has_work() and not tier.loads and not tier.pending


def test_prefill_leaves_pages_for_existing_continuation():
    cache = KvCacheManager()
    cache.init_groups((KVCacheGroupSpec("history", (0,), KVCacheSpec(128, 1), 4),), max_batch_size=1)
    sched = scheduler(cache)
    old = add(sched, "old", prompt(0, 512))
    later = add(sched, "later", prompt(1, 128))
    for start in range(0, 512, 128):
        output = sched.schedule()
        step, = output.scheduled_requests
        assert (step.request, step.num_computed_tokens) == (old, start)
        assert later.cache_partition is None
        confirm(sched, output)
    step, = sched.schedule().scheduled_requests
    assert step.request is later
