# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Real DSpark page/window geometry; metadata-only, no SDK/device allocation."""

import pytest
from dataclasses import replace

from pypto_serving.serving.sched.scheduler import ScheduledRequest, SchedulerOutput, RequestStatus
from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig


TARGET = ("ori", "cmp_c128", "cmp_c4", "idx")
HISTORY_BLOCKS = 128
MAX_SEQ_LEN = HISTORY_BLOCKS * 128
GEOMETRY = (
    ("ori", 32, 1, 9, 128), ("cmp_c128", 128, 128, HISTORY_BLOCKS, None),
    ("cmp_c4", 128, 4, HISTORY_BLOCKS, None), ("idx", 128, 4, HISTORY_BLOCKS, None),
    ("hca_state", 8, 1, 33, 128), ("csa_state", 2, 1, 69, 8),
    ("csa_inner_state", 2, 1, 69, 8),
)


def manager(enabled=True, slots=3, partitions=4, checkpoint_state=False):
    # Real DSpark 7-group ring/table geometry with compact history capacity
    # (128 * 128 = 16384 tokens) to avoid allocating millions of idle Block objects.
    groups = tuple(KVCacheGroupSpec(name, (0,), KVCacheSpec(tokens, tokens // ratio, ratio),
        blocks, num_partitions=partitions, sliding_window=window,
        is_checkpoint_state=checkpoint_state and name.endswith("state"))
        for name, tokens, ratio, blocks, window in GEOMETRY)
    cache = KvCacheManager(enable_prefix_cache=enabled)
    cache.init_groups(groups, max_batch_size=slots, primary_num_blocks=9 * slots)
    return cache


def prompt(group, length):
    return [1000000 + group] + list(range(1, length - 81)) + list(range(2000000, 2000081))


def query(cache, tokens, groups=None):
    _, hit, _ = cache.acquire_group_prefix_blocks("query", cache.compute_group_block_hashes(
        tokens, group_names=groups), max_cache_hit_tokens=len(tokens) - 1, shareable_group_names=groups)
    if hit:
        cache.release_all_group_requests("query")
    return hit


def commit(cache, request):
    cache.authorize_group_cache_write(request)
    cache.commit_group_cache(request)


def _prefill_scheduler(cache, *, speculative=0, asynchronous=False, replay=128):
    return Scheduler(SchedulerConfig(max_num_running_reqs=8, max_num_scheduled_tokens=8192,
        long_prefill_token_threshold=128, max_prefill_tokens_per_request=128, max_seq_len=MAX_SEQ_LEN,
        num_speculative_tokens=speculative, speculative_prefix_cache_replay_tokens=replay,
        enable_prefix_cache=cache.enable_prefix_cache, async_scheduling=asynchronous,
        stop_after_prefill=not asynchronous), cache)


def _finish_prefill(scheduler, request, *, expected_hit=None):
    if scheduler.config.async_scheduling:
        request.max_new_tokens = 1
    scheduler.add_request(request)
    boundary = max(0, len(request.prompt_token_ids)
        - max(1, scheduler.config.speculative_prefix_cache_replay_tokens)) // 128 * 128
    pending = []
    started = False
    for _ in range(4 * len(request.prompt_token_ids) // 128 + 12):
        output = scheduler.schedule()
        if output.scheduled_requests:
            step, = output.scheduled_requests
            if not started and expected_hit is not None:
                assert step.num_computed_tokens == expected_hit
            started = True
            end = step.num_computed_tokens + step.num_new_tokens
            tokens = {request.request_id: [11]} if end == request.num_prompt_tokens else {}
            if scheduler.config.async_scheduling:
                scheduler.advance_after_schedule(output)
            pending.append((output, tokens, end))
        if pending and (not scheduler.config.async_scheduling or len(pending) == 2
                        or not output.scheduled_requests):
            confirmed, tokens, end = pending.pop(0)
            scheduler.update_from_output(confirmed, tokens)
            if boundary and end >= boundary and scheduler.config.enable_prefix_cache:
                checkpoints = scheduler.kv_cache_manager._group_checkpoints
                identity = tuple(sorted((group.name,
                    request.group_block_hashes[group.name][boundary // group.spec.token_capacity - 1])
                    for group in scheduler.kv_cache_manager.group_specs))
                key = confirmed.scheduled_requests[0].cache_partition, boundary, identity
                assert key in checkpoints.checkpoints
                if not request.status.is_finished:
                    assert key in checkpoints.owners[request.request_id]
        if request.prefill_complete or request.status.is_finished:
            assert not pending
            if request.prefill_complete:
                scheduler.finish_prefilled_request(request.request_id)
            return boundary
    pytest.fail("bounded Prefill did not finish")


@pytest.mark.parametrize(
    ("partitions", "length", "speculative", "asynchronous", "checkpoint_state"),
    [
        (4, 8192, 0, False, False),
        (16, 8193, 0, False, True),
        (4, 8319, 0, False, True),
        (4, 8205, 7, False, False),
        (16, 8319, 7, False, True),
        (4, 8320, 7, True, False),
        (16, 8205, 7, True, True),
        (4, 8193, 7, True, True),
    ],
    ids=[
        "p4-8192-target-plain",
        "p16-8193-target-ckpt",
        "p4-8319-target-ckpt",
        "p4-8205-k7sync-plain",
        "p16-8319-k7sync-ckpt",
        "p4-8320-k7async-plain",
        "p16-8205-k7async-ckpt",
        "p4-8193-k7async-ckpt",
    ],
)
def test_request_checkpoint_matches_full_prompt_replay_boundary(
    partitions, length, speculative, asynchronous, checkpoint_state,
):
    cache = manager(partitions=partitions, checkpoint_state=checkpoint_state)
    scheduler = _prefill_scheduler(cache, speculative=speculative, asynchronous=asynchronous)
    for group in range(8):
        # Keep two documents per local partition, including in the larger topology.
        cache._next_group_partition = group % 4
        boundary = _finish_prefill(scheduler, Request(str(group), prompt(group, length), max_new_tokens=512))
    for group in range(8):
        request = Request(f"hot-{group}", prompt(group, length), max_new_tokens=512, observe_prefix_cache=True)
        scheduler.add_request(request)
        observed = cache.observe_group_prefix(
            request.group_block_hashes, max_cache_hit_tokens=request.group_checkpoint_boundary,
        )
        output = scheduler.schedule()
        assert output.prefix_cache_hits == boundary
        assert observed.cached_tokens == request.prefix_cache_observation.cached_tokens == boundary
        step, = output.scheduled_requests
        assert step.num_computed_tokens == boundary
        scheduler.abort_request(request.request_id)
        scheduler.discard_scheduled_request(step)
    assert not cache._group_checkpoints.owners
    assert all(b.ref_cnt == 0 for pool in cache._group_pools.values() for b in pool.blocks)


@pytest.mark.parametrize("chunk_tokens", [128, 8192])
@pytest.mark.parametrize("speculative", [0, 7])
def test_dspark_prefix_observation_matches_native_hit_without_pinning(chunk_tokens, speculative):
    from pypto_serving.model.deepseek_dspark.npu_runner import build_dspark_cache_group_specs

    groups = build_dspark_cache_group_specs(
        43, (0, 0) + (4,) * 21 + (128,) * 20,
        max_seq_len=310000, max_prefill_tokens=chunk_tokens, partitions=4,
    )
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.init_groups(groups, max_batch_size=4)
    scheduler = Scheduler(SchedulerConfig(
        max_seq_len=310000, max_num_running_reqs=4, max_num_scheduled_tokens=10240,
        max_prefill_tokens_per_request=chunk_tokens, long_prefill_token_threshold=chunk_tokens,
        num_speculative_tokens=speculative, speculative_prefix_cache_replay_tokens=128 if speculative else 0,
        async_scheduling=bool(speculative), stop_after_prefill=not speculative, enable_prefix_cache=True,
    ), cache)
    cache._next_group_partition = 3
    tokens = prompt(0, 16397)
    boundary = _finish_prefill(scheduler, Request("warm", tokens, max_new_tokens=1))
    hashes = cache.compute_group_block_hashes(tokens)

    def snapshot():
        return (
            cache._next_group_partition,
            dict(cache._group_request_partitions),
            tuple((
                tuple((
                    block.ref_cnt, block.block_hash,
                    block.prev_free.block_id if block.prev_free is not None else None,
                    block.next_free.block_id if block.next_free is not None else None,
                ) for block in pool.blocks),
                tuple((queue.count, queue.head, queue.tail) for queue in pool.free_queues),
                dict(pool.request_partitions),
                dict(pool.request_blocks),
            ) for pool in cache._group_pools.values()),
        )

    before = snapshot()
    observed = cache.observe_group_prefix(hashes, max_cache_hit_tokens=boundary)
    assert snapshot() == before
    assert observed.cached_tokens == boundary

    request = Request("hot", tokens, max_new_tokens=1, observe_prefix_cache=True)
    scheduler.add_request(request)
    output = scheduler.schedule()
    step, = output.scheduled_requests
    assert step.cache_partition == 3
    assert observed.cached_tokens == output.prefix_cache_hits == step.num_computed_tokens
    assert request.prefix_cache_observation.cached_tokens == boundary
    scheduler.abort_request(request.request_id)
    scheduler.discard_scheduled_request(step)


@pytest.mark.parametrize("name", ["ori", "hca_state", "csa_state", "csa_inner_state"])
def test_request_checkpoint_loses_joint_validity_when_a_member_is_evicted(name):
    cache = manager(partitions=1)
    scheduler = _prefill_scheduler(cache, speculative=7, asynchronous=True)
    tokens = prompt(0, 513)
    boundary = _finish_prefill(scheduler, Request("warm", tokens, max_new_tokens=512))
    checkpoints = cache._group_checkpoints
    key, members = next(iter(checkpoints.checkpoints.items()))
    block = next(block for group, block in members if group == name)
    pool = cache._group_pools[name]
    cache._invalidate_group_block(pool, key[0], pool.blocks[block])
    cache._maintain_group_checkpoints()
    assert key not in checkpoints.checkpoints
    hashes = cache.compute_group_block_hashes(tokens)
    observed = cache.observe_group_prefix(hashes, max_cache_hit_tokens=boundary)
    _, hit, _ = cache.acquire_group_prefix_blocks("query", hashes,
        max_cache_hit_tokens=boundary)
    assert observed.cached_tokens == hit
    if hit:
        cache.release_all_group_requests("query")
    assert hit < boundary
    assert cache._group_pools["cmp_c128"].hash_to_block


def paged_manager(partitions=4, enabled=True, compact_state=False):
    from pypto_serving.model.deepseek_dspark.cache_capacity import cache_pool_bytes, plan_cache_pages
    cache = manager(partitions=partitions)
    # Same real ring/table geometry, realistic per-page widths so 2 MiB huge-page
    # rounding does not inflate history pools to millions of idle Block objects.
    # Index data and scale bytes retain their actual 128:4 allocation ratio.
    groups = tuple(replace(g, spec=replace(g.spec, page_size_bytes=132 * 512 if g.name == "idx" else 128 * 512))
                   for g in cache.group_specs)
    if compact_state:
        pages = {"hca_state": 35, "csa_state": 77, "csa_inner_state": 77}
        groups = tuple(replace(g, max_blocks_per_seq=pages.get(g.name, g.max_blocks_per_seq),
                               is_checkpoint_state=g.name in pages) for g in groups)
    budget = cache_pool_bytes(groups, {g.name: g.max_blocks_per_seq for g in groups}, filler_pages=64) * 3 // 2
    counts = plan_cache_pages(groups, budget, active_requests=max(1, 8 // partitions), step_tokens=8,
                             filler_pages=64)
    cache = KvCacheManager(enable_prefix_cache=enabled)
    cache.init_groups(tuple(replace(g, num_blocks=counts[g.name]) for g in groups), max_batch_size=8)
    return cache


@pytest.mark.parametrize(
    ("partitions", "enabled", "compact_state"),
    [
        (4, False, False),
        (4, True, True),
        (16, False, True),
        (16, True, False),
    ],
    ids=["p4-prefix-off-full", "p4-prefix-on-compact", "p16-prefix-off-compact", "p16-prefix-on-full"],
)
def test_paged_decode_keeps_depth_two_and_eight_group_prefixes(partitions, enabled, compact_state):
    cache = paged_manager(partitions, enabled, compact_state)
    scheduler = Scheduler(SchedulerConfig(max_num_running_reqs=8, max_num_scheduled_tokens=8192,
        max_seq_len=MAX_SEQ_LEN, num_speculative_tokens=7, speculative_prefix_cache_replay_tokens=128,
        async_scheduling=True, enable_prefix_cache=enabled), cache)
    depth_two = 0
    for turn in range(3):
        length = 8205 + turn * 512
        requests = []
        for group in range(8):
            # Accumulated history preserves every previous input token. The
            # adversarial prompt() helper instead rewrites its last 81 tokens.
            rid = f"paged-{group}-{turn}"
            tokens = [1000000 + group] + list(range(1, length))
            # Reserve up to the compact table limit (MAX_SEQ_LEN) so logical decode
            # capacity exceeds prompt_token_count while only the prompt is backed.
            lease = cache.reserve_group_cache(rid, rid, MAX_SEQ_LEN, prompt_token_count=length,
                prefix_block_hashes=cache.compute_group_block_hashes(tokens, group_names=TARGET),
                shareable_group_names=TARGET)
            expected = (length - 512 - 1) // 128 * 128 if turn and enabled else 0
            assert lease.prefix_hit_tokens == expected
            commit(cache, rid)
            request, _ = scheduler.admit_prefilled(reservation_id=rid, request_id=rid,
                prompt_token_ids=tokens, first_token=11, max_new_tokens=512)
            requests.append(request)
        pending = []
        for _ in range(256):
            output = scheduler.schedule(allow_reject_stalled=not pending)
            assert not output.rejected_requests and not output.preempted_requests
            if output.scheduled_requests:
                scheduler.advance_after_schedule(output)
                pending.append(output)
            if len(pending) == 2:
                depth_two += 1
            if pending and (len(pending) == 2 or not output.scheduled_requests):
                confirmed = pending.pop(0)
                scheduler.update_from_output(confirmed,
                    {s.request.request_id: [11] * 8 for s in confirmed.scheduled_requests})
            if all(request.status.is_finished for request in requests):
                for confirmed in pending:
                    scheduler.update_from_output(confirmed, {})
                break
        else:
            pytest.fail("paged Decode did not drain")
        assert all(len(request.output_token_ids) == 512 for request in requests)
        for request in requests:
            cache.retire_group_cache_reservation(request.request_id)
        assert all(block.ref_cnt == 0 for pool in cache._group_pools.values() for block in pool.blocks)
    assert depth_two > 100


def test_external_decode_capacity_waits_for_snapshot_then_fails_without_local_prefill():
    cache = KvCacheManager(enable_prefix_cache=False)
    cache.init_groups((KVCacheGroupSpec("history", (0,), KVCacheSpec(1, 4), 32, num_blocks=32),),
                      max_batch_size=8)
    lease = cache.reserve_group_cache("external", "external", 32, prompt_token_count=2)
    commit(cache, "external")
    scheduler = Scheduler(SchedulerConfig(max_seq_len=32, async_scheduling=True, enable_prefix_cache=False), cache)
    request, _ = scheduler.admit_prefilled(reservation_id="external", request_id="external",
        prompt_token_ids=[1, 2], first_token=11, max_new_tokens=30)
    # A detached in-flight table occupies the last pages. No rejection until
    # its FIFO completion has had the opportunity to return those references.
    held = cache.ensure_group_blocks("inflight", 30)
    snapshot = cache.retain_group_block_snapshot(held, 0)
    cache.release_all_group_requests("inflight")
    waiting = scheduler.schedule(allow_reject_stalled=False)
    assert not waiting.rejected_requests and request in scheduler.running and not scheduler.waiting
    cache.release_group_block_snapshot(snapshot)
    resumed = scheduler.schedule()
    assert [s.request.request_id for s in resumed.scheduled_requests] == ["external"]
    scheduler.advance_after_schedule(resumed)
    scheduler.update_from_output(resumed, {"external": [11]})
    # Fill the last page with another admitted owner. The external request is
    # never a preemption/recompute candidate for a competing ordinary request.
    cache.ensure_group_blocks("holder", 29)
    failed = scheduler.schedule()
    assert "external Prefill" in failed.rejected_requests["external"]
    assert not failed.preempted_requests and not scheduler.waiting
    assert cache.group_cache_reservation("external").state.name == "RELEASED"
    cache.release_all_group_requests("holder")
    assert all(block.ref_cnt == 0 for pool in cache._group_pools.values() for block in pool.blocks)


@pytest.mark.parametrize("uncertain", [False, True], ids=["cancel", "unknown"])
@pytest.mark.parametrize("compact_state", [False, True])
def test_paged_receive_failure_keeps_healthy_shared_prefix(uncertain, compact_state):
    cache = paged_manager(16, compact_state=compact_state)
    tokens = list(range(8205))
    def receive(request, prompt):
        # Reserve up to MAX_SEQ_LEN so logical capacity stays within the compact
        # full-history table while leaving ample decode headroom above the prompt.
        return cache.reserve_group_cache(request, request, MAX_SEQ_LEN, prompt_token_count=len(prompt),
            prefix_block_hashes=cache.compute_group_block_hashes(prompt, group_names=TARGET),
            shareable_group_names=TARGET)
    receive("warm", tokens)
    commit(cache, "warm")
    cache.release_group_cache("warm")
    lease = receive("failed", tokens + [91] * 512)
    assert lease.prefix_hit_tokens == 8192
    for name in TARGET:
        assert set(lease.writable_block_ids_by_group[name]).isdisjoint(lease.shared_block_ids_by_group[name])
    if uncertain:
        cache.authorize_group_cache_write("failed")
        quarantined = cache.quarantine_group_cache("failed")
        assert quarantined.quarantined_block_ids_by_group == lease.writable_block_ids_by_group
        with pytest.raises(RuntimeError, match="native writer"):
            cache.release_group_cache("failed")
    assert query(cache, tokens, TARGET) == 8192
    cache.release_group_cache("failed", confirmed_stopped=uncertain)
    assert query(cache, tokens, TARGET) == 8192
    assert all(block.ref_cnt == 0 for pool in cache._group_pools.values() for block in pool.blocks)



def test_schedule_failure_releases_snapshot_not_running_allocation(monkeypatch):
    cache = manager(slots=2, checkpoint_state=True)
    scheduler = _prefill_scheduler(cache)
    tables = cache.ensure_group_blocks("running", 128)
    snapshot = cache.retain_group_block_snapshot(tables, 0)
    scheduled = ScheduledRequest(Request("running", prompt(0, 513), max_new_tokens=16), 128, True,
                                 group_read_snapshot=snapshot)
    def fail(output, **kwargs):
        output.scheduled_requests.append(scheduled)
        raise RuntimeError("next checkpoint failed")
    monkeypatch.setattr(scheduler, "_schedule", fail)
    with pytest.raises(RuntimeError, match="next checkpoint failed"):
        scheduler.schedule()
    assert snapshot._owner is None
    assert all(b.ref_cnt == 1 for pool in cache._group_pools.values()
               for b in pool.request_blocks['running'] if b is not None)
    cache.release_all_group_requests("running")


def test_overlapping_checkpoint_windows_share_worker_written_pages():
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.init_groups((KVCacheGroupSpec('kv', (0,), KVCacheSpec(128, 128), 8),
        KVCacheGroupSpec('state', (0,), KVCacheSpec(128, 128), 2,
                         sliding_window=256, is_checkpoint_state=True)), max_batch_size=4)
    tables = cache.ensure_group_blocks('r', 512)
    plan = cache.checkpoint_writer.prepare('r', 0, 512, 640, 512, None, 128, tables, {})
    written = {local: logical for logical, local in plan.publication_blocks['state'].items()}
    assert len(written) == 4
    for members in plan.records.values():
        assert all(written[local] == logical for logical, local in members['state'].items())
    hashes = cache.compute_group_block_hashes(prompt(0, 640))
    cache.cache_group_blocks('r', hashes, 512, {})
    cache.checkpoint_writer.complete('r', hashes, 512, plan)
    for logical, value in enumerate(hashes['state'][:4]):
        block = cache._group_pools['state'].hash_to_block[0, value]
        assert written[cache._group_pools['state'].local_block_id(block)] == logical
    cache.release_group_block_snapshot(plan.snapshot)
    cache.release_all_group_requests('r')
    assert all(b.ref_cnt == 0 for p in cache._group_pools.values() for b in p.blocks)


@pytest.mark.parametrize("enabled", [False, True])
def test_unavailable_optional_checkpoints_do_not_block_a_long_chunk(enabled):
    cache = manager(enabled=enabled, slots=4, partitions=1, checkpoint_state=True)
    tables = cache.ensure_group_blocks('r', 512)
    plan = cache.checkpoint_writer.prepare('r', 0, 512, 640, 384, None, 128, tables, {})
    if enabled:
        assert plan.boundaries == (384, 512)
        cache.release_group_block_snapshot(plan.snapshot)
    else:
        assert plan is None
    cache.release_all_group_requests('r')
    assert all(b.ref_cnt == 0 for p in cache._group_pools.values() for b in p.blocks)


def test_checkpoint_prepare_rejects_one_request_and_preserves_the_queue(monkeypatch):
    cache = manager(slots=4, partitions=1, checkpoint_state=True)
    scheduler = _prefill_scheduler(cache)
    requests = [Request(name, prompt(i, 513), max_new_tokens=16)
                for i, name in enumerate(('deferred', 'bad', 'good'))]
    for request in requests:
        scheduler.add_request(request)
    limit, prepare = scheduler._limit_scheduled_tokens, cache.checkpoint_writer.prepare
    monkeypatch.setattr(scheduler, '_limit_scheduled_tokens', lambda r, b: 0 if r.request_id == 'deferred' else limit(r, b))
    def fail(request, *args):
        if request == 'bad':
            raise RuntimeError('injected checkpoint failure')
        return prepare(request, *args)
    monkeypatch.setattr(cache.checkpoint_writer, 'prepare', fail)
    output = scheduler.schedule()
    assert list(output.rejected_requests) == ['bad'] and requests[1].status is RequestStatus.FINISHED_ABORTED
    assert [s.request.request_id for s in output.scheduled_requests] == ['good']
    assert [r.request_id for r in scheduler.waiting] == ['deferred'] and 'bad' not in scheduler.requests
    assert all('bad' not in p.request_blocks for p in cache._group_pools.values())
    scheduler.abort_request('good')


def test_failed_output_releases_the_entire_batch_without_freeing_owned_pages():
    cache = manager(slots=4, partitions=1, checkpoint_state=True)
    scheduler = _prefill_scheduler(cache)
    output, snapshots = SchedulerOutput(), []
    for i, name in enumerate(('stale', 'bad', 'later')):
        tables = cache.ensure_group_blocks(name, 128)
        snapshot = cache.retain_group_block_snapshot(tables, 0)
        snapshots.append(snapshot)
        request = Request(name, prompt(i, 513), max_new_tokens=16)
        if i == 0:
            request.status = RequestStatus.FINISHED_ABORTED
        output.scheduled_requests.append(ScheduledRequest(request, 1, False, group_read_snapshot=snapshot))
    with pytest.raises(TypeError):
        scheduler.update_from_output(output, {'bad': [object()]})
    assert all(s._owner is None for s in snapshots)
    assert all(b.ref_cnt == 1 for p in cache._group_pools.values() for blocks in p.request_blocks.values() for b in blocks)
    for name in ('stale', 'bad', 'later'):
        cache.release_all_group_requests(name)
