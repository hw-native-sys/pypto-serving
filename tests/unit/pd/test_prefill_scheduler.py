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
from pypto_serving.pd.scheduler import PrefillScheduler
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Request
from tests.unit.serving.memory.test_cache_offload import evict, fixture, warm
from tests.unit.serving.test_grouped_prefix_cache import _prefill_scheduler, manager, prompt


def scheduler(cache, *, window=5):
    config = replace(_prefill_scheduler(cache).config, max_num_scheduled_tokens=128 * cache.group_partition_count)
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


@pytest.mark.parametrize("partitions", [1, 2])
def test_prefill_starts_multiple_loads_and_admits_in_compute_ready_order(partitions):
    cache, tier, backend = fixture(partitions)
    prompts = [prompt(i, 512) for i in (1, 2)]
    hits = {str(i): warm(cache, tokens, f"seed-{i}") for i, tokens in enumerate(prompts)}
    evict(cache)
    sched = scheduler(cache)
    if partitions == 1:
        old = add(sched, "old", prompt(3, 384))
        confirm(sched, sched.schedule())
    early, late = [add(sched, str(i), tokens) for i, tokens in enumerate(prompts)]
    backend.hold = True

    output = sched.schedule()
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
