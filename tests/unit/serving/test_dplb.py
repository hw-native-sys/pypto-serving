# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Grouped DP admission balances logical KV length and sequence count."""

import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.pd.scheduler import PrefillScheduler
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig


def cache(enabled=True):
    manager = KvCacheManager(enable_prefix_cache=True, enable_dplb=enabled)
    manager.init_groups((KVCacheGroupSpec(
        "kv", (0,), KVCacheSpec(16, 16, 1), 256,
        num_partitions=2,
    ),), max_batch_size=8)
    return manager


def allocate(manager, name, length, partition=None):
    manager.ensure_group_blocks(name, length, partition=partition)
    return manager.group_request_partition(name)


def test_short_request_fills_concurrency_gap_then_larger_kv_load():
    manager = cache()
    allocate(manager, "long", 2048, 1)
    allocate(manager, "short", 32, 0)
    assert allocate(manager, "incoming", 16) == 1
    assert allocate(manager, "next", 16) == 0


def test_chunked_prefill_counts_complete_prompt_and_keeps_owner():
    manager = cache()
    scheduler = Scheduler(SchedulerConfig(
        max_num_running_reqs=8, max_num_scheduled_tokens=32,
        max_prefill_tokens_per_request=16, long_prefill_token_threshold=16,
        max_seq_len=4096, enable_prefix_cache=False,
    ), manager)
    scheduler.add_request(Request("long", list(range(2048)), max_new_tokens=10))
    scheduler.add_request(Request("short", list(range(32)), max_new_tokens=10))
    scheduler.schedule()
    assert manager._group_request_tokens == {"long": 2048, "short": 32}
    assert allocate(manager, "incoming", 1536) == 1
    allocate(manager, "long", 2064)
    assert manager.group_request_partition("long") == 0
    manager.release_all_group_requests("long")
    assert "long" not in manager._group_request_tokens
    assert allocate(manager, "replacement", 1024) == 0


@pytest.mark.parametrize("role", ["local", "prefill"])
def test_equal_prefix_hits_use_dplb_and_longer_hit_still_wins(role):
    manager = cache()
    manager.dplb_role = role
    tokens = list(range(128))
    hashes = manager.compute_group_block_hashes(tokens)
    for partition in (0, 1):
        name = f"prefix-{partition}"
        allocate(manager, name, 128, partition)
        manager.cache_group_blocks(name, hashes, 128, {})
        manager.release_all_group_requests(name)
    allocate(manager, "long", 2048, 0)
    allocate(manager, "short", 32, 1)
    _, hit, partition = manager.acquire_group_prefix_blocks(
        "hit", hashes, max_cache_hit_tokens=128, load_tokens=1536,
    )
    assert (hit, partition) == (128, 1)
    manager.release_all_group_requests("hit")
    longer = list(range(256))
    allocate(manager, "longer-prefix", 256, 0)
    manager.cache_group_blocks("longer-prefix", manager.compute_group_block_hashes(longer), 256, {})
    manager.release_all_group_requests("longer-prefix")
    _, hit, partition = manager.acquire_group_prefix_blocks(
        "longer-hit", manager.compute_group_block_hashes(longer),
        max_cache_hit_tokens=256, load_tokens=1536,
    )
    assert (hit, partition) == (256, 0)


def test_prefill_cold_admission_balances_logical_work():
    manager = cache()
    manager.dplb_role = "prefill"
    allocate(manager, "long", 2048, 0)
    allocate(manager, "short", 32, 1)

    assert allocate(manager, "incoming", 1536) == 1


def test_decode_growth_updates_load_and_cancellation_removes_it():
    manager = cache()
    allocate(manager, "growing", 32, 0)
    allocate(manager, "steady", 512, 1)
    allocate(manager, "growing", 2048)
    assert allocate(manager, "incoming", 1536) == 1
    scheduler = Scheduler(SchedulerConfig(), manager)
    request = Request("growing", list(range(32)), max_new_tokens=10)
    scheduler.add_request(request)
    request.allocated_group_block_ids = manager.ensure_group_blocks("growing", 2048)
    request.cache_partition = manager.group_request_partition("growing")
    scheduler.abort_request("growing")
    assert "growing" not in manager._group_request_tokens
    assert allocate(manager, "replacement", 1536) == 0


def cache_with_equal_prefixes(tokens, *, first_has_room=True, request_limit=None):
    manager = KvCacheManager(enable_dplb=True)
    manager.init_groups((KVCacheGroupSpec(
        "kv", (0,), KVCacheSpec(16, 16, 1), 8, num_partitions=2, num_blocks=8,
        max_requests_per_partition=request_limit,
    ),), max_batch_size=1)
    hashes = manager.compute_group_block_hashes(tokens)
    first_length = 112 if first_has_room else 128
    for partition, length in enumerate((first_length, 128)):
        request = f"seed-{partition}"
        allocate(manager, request, length, partition)
        manager.cache_group_blocks(request, hashes, 32, {})
    assert manager.group_num_free_blocks("kv", 0) == int(first_has_room)
    assert manager.group_num_free_blocks("kv", 1) == 0
    return manager, hashes


def test_decode_reservation_skips_prefix_without_suffix_capacity():
    manager, hashes = cache_with_equal_prefixes(list(range(33)))

    reservation = manager.reserve_group_cache(
        "incoming", "incoming", 34, prompt_token_count=33,
        prefix_block_hashes=hashes, shareable_group_names=("kv",),
    )

    assert (reservation.partition, reservation.prefix_hit_tokens) == (0, 32)
    assert len(reservation.block_ids_by_group["kv"]) == 3


@pytest.mark.parametrize("scheduler_type", [Scheduler, PrefillScheduler], ids=["local", "pd"])
@pytest.mark.parametrize("prompt_length, budget, new_tokens", [(33, 64, 1), (65, 8, 8)])
def test_prefill_uses_prefix_with_capacity_for_this_step(scheduler_type, prompt_length, budget, new_tokens):
    tokens = list(range(prompt_length))
    manager, _ = cache_with_equal_prefixes(tokens)
    scheduler = scheduler_type(
        config=SchedulerConfig(max_num_scheduled_tokens=budget, max_seq_len=128),
        kv_cache_manager=manager,
    )
    scheduler.add_request(Request("incoming", tokens, max_new_tokens=1))

    step, = scheduler.schedule().scheduled_requests

    assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (0, 32, new_tokens)


@pytest.mark.parametrize("scheduler_type", [Scheduler, PrefillScheduler], ids=["local", "pd"])
def test_prefill_reuses_shorter_prefix_when_longest_does_not_fit(scheduler_type):
    manager = KvCacheManager(enable_dplb=True)
    manager.init_groups((KVCacheGroupSpec(
        "kv", (0,), KVCacheSpec(16, 16, 1), 8, num_blocks=8,
    ),), max_batch_size=1)
    tokens = list(range(65))
    allocate(manager, "occupied", 64, 0)
    allocate(manager, "seed", 64, 0)
    manager.cache_group_blocks("seed", manager.compute_group_block_hashes(tokens), 64, {})
    manager.release_all_group_requests("seed")
    scheduler = scheduler_type(
        config=SchedulerConfig(max_num_scheduled_tokens=16, max_seq_len=128),
        kv_cache_manager=manager,
    )
    scheduler.add_request(Request("incoming", tokens, max_new_tokens=1))

    step, = scheduler.schedule().scheduled_requests

    assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (0, 48, 16)


@pytest.mark.parametrize("scheduler_type", [Scheduler, PrefillScheduler], ids=["local", "pd"])
@pytest.mark.parametrize("enabled", [False, True], ids=["legacy", "dplb"])
@pytest.mark.parametrize("speculative", [False, True], ids=["no-chunking", "speculative"])
@pytest.mark.parametrize("per_partition", [False, True], ids=["global-budget", "partition-budget"])
def test_single_dispatch_prefill_defers_prefix_until_batch_budget_fits(
    scheduler_type, enabled, speculative, per_partition,
):
    manager = cache(enabled=enabled)
    tokens = list(range(35))
    allocate(manager, "seed", 32, 0)
    manager.cache_group_blocks("seed", manager.compute_group_block_hashes(tokens), 32, {})
    manager.release_all_group_requests("seed")
    scheduler = scheduler_type(
        config=SchedulerConfig(
            max_num_scheduled_tokens=8 if per_partition else 4,
            max_num_scheduled_tokens_per_partition=4 if per_partition else None,
            max_seq_len=128, enable_chunk_prefill=speculative,
            num_speculative_tokens=int(speculative), supports_chunked_prefill_with_speculation=False,
            speculative_prefix_cache_replay_tokens=int(speculative), prefix_cache_replay_before_hit=speculative,
        ),
        kv_cache_manager=manager,
    )
    short = Request("short", [100, 101], max_new_tokens=1)
    incoming = Request("incoming", tokens, max_new_tokens=1)
    cold = Request("cold", list(range(200, 235)), max_new_tokens=1)
    for request in (short, incoming, cold):
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert [step.request for step in output.scheduled_requests] == [short]
    assert set(output.rejected_requests) == {cold.request_id}
    assert list(scheduler.waiting) == [incoming]
    assert manager.group_request_partition(incoming.request_id) is None
    assert not incoming.single_prefill_prefix_retried
    scheduler.abort_request(short.request_id)

    step, = scheduler.schedule().scheduled_requests
    assert step.request is incoming
    assert (step.num_computed_tokens, step.num_new_tokens) == (32 - int(speculative), 3 + int(speculative))


@pytest.mark.parametrize("scheduler_type", [Scheduler, PrefillScheduler], ids=["local", "pd"])
@pytest.mark.parametrize("slots_full", [False, True], ids=["pages", "slots"])
@pytest.mark.parametrize("unblock", [True, False], ids=["unblocked", "still-blocked"])
@pytest.mark.parametrize("speculative", [False, True], ids=["no-chunking", "speculative"])
def test_single_dispatch_prefill_retries_blocked_prefix_once(scheduler_type, slots_full, unblock, speculative):
    tokens = list(range(33))
    manager, _ = cache_with_equal_prefixes(tokens, first_has_room=slots_full, request_limit=1 if slots_full else None)
    scheduler = scheduler_type(
        config=SchedulerConfig(
            max_num_scheduled_tokens=2, max_seq_len=128, enable_chunk_prefill=speculative,
            num_speculative_tokens=int(speculative), supports_chunked_prefill_with_speculation=False,
            speculative_prefix_cache_replay_tokens=int(speculative),
        ),
        kv_cache_manager=manager,
    )
    request = Request("incoming", tokens, max_new_tokens=1)
    scheduler.add_request(request)
    scheduler.add_request(Request("cold", list(range(100, 133)), max_new_tokens=1))

    blocked = scheduler.schedule()
    assert not blocked.scheduled_requests
    assert set(blocked.rejected_requests) == {"cold"}
    assert list(scheduler.waiting) == [request]
    assert manager.group_request_partition(request.request_id) is None

    if unblock:
        manager.release_all_group_requests("seed-0")
        step, = scheduler.schedule().scheduled_requests
        assert step.request is request
        assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (0, 32, 1)
    else:
        output = scheduler.schedule()
        assert "uncached prompt length 33" in output.rejected_requests[request.request_id]
        assert request.status.is_finished
        assert not scheduler.waiting


def test_single_dispatch_rejects_prefix_only_on_blocked_partition(monkeypatch):
    tokens = list(range(33))
    manager, hashes = cache_with_equal_prefixes(tokens)
    pool = manager._group_pools["kv"]
    for block_hash in hashes["kv"]:
        block = pool.hash_to_block.get((1, block_hash))
        if block is not None:
            manager._invalidate_group_block(pool, 1, block)
    scheduler = PrefillScheduler(
        config=SchedulerConfig(max_num_scheduled_tokens=1, max_seq_len=128, enable_chunk_prefill=False),
        kv_cache_manager=manager,
    )
    monkeypatch.setattr(scheduler, "_can_admit_waiting_partition", lambda partition: partition == 1)
    request = Request("incoming", tokens, max_new_tokens=1)
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert set(output.rejected_requests) == {request.request_id}
    assert not scheduler.waiting


def test_non_dplb_reservation_keeps_legacy_prefix_capacity_check(monkeypatch):
    tokens = list(range(33))
    manager, hashes = cache_with_equal_prefixes(tokens)
    manager.enable_dplb = False
    calls = []
    select = manager.select_group_prefix_blocks

    def tracked(*args, **kwargs):
        calls.append(kwargs)
        return select(*args, **kwargs)

    monkeypatch.setattr(manager, "select_group_prefix_blocks", tracked)
    reservation = manager.reserve_group_cache(
        "incoming", "incoming", 34, prompt_token_count=33,
        prefix_block_hashes=hashes, shareable_group_names=("kv",), partitions=(0, 1),
    )

    assert reservation.partition == 0
    assert calls[-1]["allocation_tokens"] is None
    assert calls[-1]["score"] is not None
