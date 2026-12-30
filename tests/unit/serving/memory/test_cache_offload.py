# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import asyncio
from collections import deque
from concurrent.futures import Future
import threading
from types import SimpleNamespace

import pytest
import msgspec

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.memory.tiering.archive import FilePage
from pypto_serving.serving.memory.tiering.cache import TieredCache
from pypto_serving.serving.memory.tiering.manager import CacheTier
from pypto_serving.serving.memory.tiering.integration import Session
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig
from tests.unit.serving.test_dplb import cache as dplb_cache
from tests.unit.serving.test_grouped_prefix_cache import _finish_prefill, _prefill_scheduler, manager, prompt


class Backend:
    def __init__(self):
        self.live, self.device, self.waiting = {}, {}, []
        self.completed = {op: deque() for op in ('store', 'load')}
        self.hold, self.notify = False, None

    def set_notify(self, notify):
        self.notify = notify

    def pop_completed(self, operation):
        while self.completed[operation]:
            yield self.completed[operation].popleft()

    def job(self, operation, handle, result):
        future = Future()
        def done(_):
            self.completed[operation].append(handle)
            if self.notify is not None:
                self.notify()
        future.add_done_callback(done)
        if self.hold:
            self.waiting.append(future)
        else:
            future.set_result(result)
        return future

    def size(self, source):
        return 1

    footprint = size

    def reserve(self, handle, source):
        return True

    def store(self, handle, source):
        self.live[handle] = self.device.setdefault(source, source)
        return self.job('store', handle, dict(bytes=1, stopped=True, native_completed=True))

    def load(self, copies, *, request=None):
        futures = []
        for handle, destination in copies:
            self.device[destination] = self.live[handle]
            futures.append(self.job('load', (handle, destination[1]),
                                    dict(bytes=1, stopped=True, native_completed=True)))
        return tuple(futures)

    def release(self, handle):
        del self.live[handle]
        future = Future()
        future.set_result(None)
        return future

    def close(self):
        self.live.clear()


def fixture(partitions=1):
    cache, backend = manager(slots=5, partitions=partitions, checkpoint_state=True), Backend()
    cache.tiering = TieredCache(cache, backend, 200_000)
    return cache, cache.tiering, backend


def warm(cache, tokens, request='warm'):
    scheduler = _prefill_scheduler(cache)
    schedule = scheduler.schedule
    def progress(**kwargs):
        cache.tiering.progress()
        cache.tiering.progress()
        return schedule(**kwargs)
    scheduler.schedule = progress
    boundary = _finish_prefill(scheduler, Request(request, tokens, max_new_tokens=512))
    cache.tiering.progress()
    cache.tiering.progress()
    return boundary


def evict(cache, names=None):
    for name, pool in cache._group_pools.items():
        if names is None or name in names:
            for (partition, _), block in tuple(pool.hash_to_block.items()):
                assert not block.ref_cnt
                cache._invalidate_group_block(pool, partition, block)
    if cache._group_checkpoints is not None:
        cache._group_checkpoints.prune(cache._group_pools)


def attach(cache):
    session = Session.__new__(Session)
    session.__dict__.update(cache=cache, trace=None, file_owner=None, _loop=asyncio.get_running_loop(),
        _failure=asyncio.get_running_loop().create_future(),
        _notify_lock=threading.Lock(), _notified=False,
        core=SimpleNamespace(_running=True, _request_contexts={}, kv_cache_manager=cache.cache),
        pool=SimpleNamespace(close=lambda: None), copy_library=SimpleNamespace(cleanup=lambda: None))
    cache.backend.set_notify(session._notify)
    cache.tier.notify = session._notify
    return session


async def until(condition):
    for _ in range(50):
        if condition():
            return
        await asyncio.sleep(0)
    pytest.fail('expected Host transition did not occur')


@pytest.mark.parametrize("length, target", [(129, 0), (513, 0), (513, 1), (8192, 0), (8205, 0), (8320, 0)])
def test_joint_checkpoint_restore_preserves_content_and_alignment(length, target):
    cache, tier, backend = fixture(target + 1)
    tokens = prompt(0, length)
    boundary = warm(cache, tokens)
    hashes = cache.compute_group_block_hashes(tokens)
    expected = {key: backend.live[page.handle] for key, page in tier.tier.pages.items()}
    evict(cache)
    backend.device.clear()
    assert cache.acquire_group_prefix_blocks('miss', hashes, max_cache_hit_tokens=boundary)[1] == 0
    if not boundary:
        return
    assert tier.prepare('restore', hashes, length, maximum=boundary, partition=target) == (False, None)
    tier.progress()
    assert tier.prepare('restore', hashes, length, maximum=boundary, partition=target) == (True, target)
    tables, hit, partition = cache.acquire_group_prefix_blocks('restore', hashes, max_cache_hit_tokens=boundary)
    assert hit == boundary and partition == target
    for name, ids in tables.items():
        for local in ids:
            block = cache._group_pools[name].block_from_local_id(partition, local)
            assert backend.device[name, partition, local] == expected[name, block.block_hash]
    cache.release_all_group_requests('restore')
    assert all(not b.ref_cnt for p in cache._group_pools.values() for b in p.blocks)


def publish_prefix(cache, hashes, partition):
    seed = f'prefix-{partition}'
    cache.ensure_group_blocks(seed, 32, partition=partition)
    cache.cache_group_blocks(seed, hashes, 32, {})
    cache.release_all_group_requests(seed)


def dplb_offload_fixture(offloaded):
    cache, backend = dplb_cache(), Backend()
    cache.tiering = tier = TieredCache(cache, backend, 200_000)
    hashes = cache.compute_group_block_hashes(list(range(33)))
    for partition in (0, 1):
        publish_prefix(cache, hashes, partition)
    tier.progress()
    tier.progress()
    pool = cache._group_pools['kv']
    for partition in offloaded:
        for value in hashes['kv']:
            assert tier.tier.lookup(('kv', value)) is not None
            cache._invalidate_group_block(pool, partition, pool.hash_to_block[partition, value])
    cache.ensure_group_blocks('heavy', 48, partition=0)
    cache.ensure_group_blocks('light', 16, partition=1)
    scheduler = _prefill_scheduler(cache, replay=0)
    backend.hold = True
    return cache, tier, backend, scheduler


def test_dplb_prefill_skips_ddr_restore_when_equal_prefix_is_resident():
    _, tier, backend, scheduler = dplb_offload_fixture((0,))
    scheduler.add_request(Request('incoming', list(range(33)), max_new_tokens=1))

    output = scheduler.schedule()

    assert not tier.pending
    assert not backend.waiting
    step, = output.scheduled_requests
    assert step.cache_partition == 1
    assert step.num_computed_tokens == 32


def test_single_dispatch_prefill_defers_ddr_restore_until_batch_budget_fits():
    cache, backend = dplb_cache(), Backend()
    cache.tiering = tier = TieredCache(cache, backend, 200_000)
    tokens = list(range(35))
    publish_prefix(cache, cache.compute_group_block_hashes(tokens), 0)
    tier.progress()
    tier.progress()
    evict(cache)
    scheduler = Scheduler(SchedulerConfig(max_num_scheduled_tokens=4, max_seq_len=128,
                                          enable_chunk_prefill=False), cache)
    scheduler.add_request(Request('short', [100, 101], max_new_tokens=1))
    incoming = Request('incoming', tokens, max_new_tokens=1)
    scheduler.add_request(incoming)

    output = scheduler.schedule()
    assert not output.rejected_requests
    assert list(scheduler.waiting) == [incoming]
    assert not tier.pending
    assert tier.tier.counters['loads'] == 0
    scheduler.abort_request('short')

    output = scheduler.schedule()
    assert not output.rejected_requests
    assert not output.scheduled_requests
    assert incoming.request_id in tier.pending
    tier.progress()

    step, = scheduler.schedule().scheduled_requests
    assert step.request is incoming
    assert (step.num_computed_tokens, step.num_new_tokens) == (32, 3)


def test_dplb_prefill_prefers_fewer_restore_bytes_for_equal_hits():
    cache, tier, backend, scheduler = dplb_offload_fixture((1,))
    hashes = cache.compute_group_block_hashes(list(range(33)))
    pool = cache._group_pools['kv']
    cache._invalidate_group_block(pool, 0, pool.hash_to_block[0, hashes['kv'][-1]])
    scheduler.add_request(Request('incoming', list(range(33)), max_new_tokens=1))

    assert not scheduler.schedule().scheduled_requests
    assert tier.pending['incoming'].partition == 0
    assert len(backend.waiting) == 1


@pytest.mark.parametrize('decode', [False, True], ids=['prefill', 'decode'])
@pytest.mark.parametrize('enabled', [False, True], ids=['legacy', 'dplb'])
def test_ssd_prefix_capacity_check(decode, enabled, monkeypatch):
    cache = dplb_cache(enabled=enabled)
    tier = TieredCache(cache, Backend(), 200_000)
    hashes = cache.compute_group_block_hashes(list(range(17)))
    key = ('kv', hashes['kv'][0])
    page = FilePage(key, handle=1, size=1, charge=1)
    entries = {key: page}
    tier.archive = SimpleNamespace(entries=entries, lookup=entries.get)
    options = {'token_count': 17} if decode else {'prefill_target': lambda _owner, _boundary: 17}
    checks = []
    check_capacity = cache.can_place_group_prefix

    def tracked(*args, **kwargs):
        checks.append(args[3])
        return check_capacity(*args, **kwargs)

    monkeypatch.setattr(cache, 'can_place_group_prefix', tracked)

    assert tier.match_prefix(hashes, 16, partition=0, **options) == ({'kv': [page]}, 16, 0)
    assert checks == ([17] if decode and not enabled else [])


@pytest.mark.parametrize('decode', [False, True], ids=['prefill', 'decode'])
def test_uses_feasible_ddr_prefix_when_equal_hbm_hit_cannot_grow(decode):
    cache, backend = KvCacheManager(enable_dplb=True), Backend()
    cache.init_groups((KVCacheGroupSpec(
        'kv', (0,), KVCacheSpec(16, 16, 1), 4, num_partitions=2, num_blocks=4,
    ),), max_batch_size=1)
    cache.tiering = tier = TieredCache(cache, backend, 200_000)
    hashes = cache.compute_group_block_hashes(list(range(33)))
    cache.ensure_group_blocks('full', 64, partition=0)
    cache.cache_group_blocks('full', hashes, 32, {})
    publish_prefix(cache, hashes, 1)
    tier.progress()
    tier.progress()
    pool = cache._group_pools['kv']
    for value in hashes['kv']:
        cache._invalidate_group_block(pool, 1, pool.hash_to_block[1, value])
    cache.ensure_group_blocks('light', 16, partition=1)
    assert [pool.num_free_blocks_in(partition) for partition in (0, 1)] == [0, 3]

    if decode:
        assert tier.prepare('incoming', hashes, 33, maximum=33, allocation_tokens=33) == (False, None)
        assert tier.pending['incoming'].partition == 1
        tier.progress()
        ready, partition = tier.prepare('incoming', hashes, 33, maximum=33, allocation_tokens=33)
        assert ready
        reservation = cache.reserve_group_cache('incoming', 'incoming', 34, prompt_token_count=33,
            prefix_block_hashes=hashes, shareable_group_names=('kv',), preferred_partition=partition)
        assert (reservation.partition, reservation.prefix_hit_tokens) == (1, 32)
    else:
        scheduler = _prefill_scheduler(cache, replay=0)
        scheduler.add_request(Request('incoming', list(range(33)), max_new_tokens=1))
        assert not scheduler.schedule().scheduled_requests
        assert tier.pending['incoming'].partition == 1
        tier.progress()
        step, = scheduler.schedule().scheduled_requests
        assert (step.cache_partition, step.num_computed_tokens, step.num_new_tokens) == (1, 32, 1)

    assert tier.tier.counters['loads'] == 2


def test_dplb_spreads_distinct_decode_restores_and_reuses_inflight_loads():
    from tests.unit.pd.test_load_balancing import decode_service

    cache, backend = dplb_cache(), Backend()
    decode_service(cache)
    cache.tiering = tier = TieredCache(cache, backend, 200_000)
    prompts = [list(range(start, start + 33)) for start in range(0, 600, 100)]
    hashes = [cache.compute_group_block_hashes(tokens) for tokens in prompts]
    for prefix in hashes:
        publish_prefix(cache, prefix, 0)
        tier.progress()
        tier.progress()
    evict(cache)
    backend.hold = True

    def prepare(request, prefix):
        assert tier.prepare(request, prefix, 33, maximum=32, partitions=(0, 1)) == (False, None)
        return tier.pending[request].partition

    destinations = [prepare(f"request-{index}", prefix) for index, prefix in enumerate(hashes)]
    assert [destinations.count(partition) for partition in (0, 1)] == [3, 3]
    load_count = len(backend.waiting)
    assert prepare("repeated-prefix", hashes[0]) == destinations[0]
    assert len(backend.waiting) == load_count

    for future in backend.waiting:
        future.set_result(dict(bytes=1, stopped=True, native_completed=True))
    tier.progress()
    for request in tuple(tier.pending):
        tier.cancel(request)
    assert not tier.loads


@pytest.mark.parametrize('outcome', ['shared', 'unknown'])
def test_async_shared_restore_cancel_and_unknown(outcome):
    async def run():
        cache, tier, backend = fixture()
        tokens = prompt(0, 513)
        boundary = warm(cache, tokens)
        evict(cache, ('ori', 'idx', 'csa_state'))
        backend.hold = True
        session = attach(tier)
        hashes = cache.compute_group_block_hashes(tokens)
        tasks = [asyncio.create_task(tier.restore(r, hashes, len(tokens), maximum=boundary)) for r in ('a', 'b')]
        await until(lambda: len(tier.pending) == 2)
        assert len(tier.loads) == len(backend.waiting)
        tier.cancel('a')
        with pytest.raises(ValueError, match='cancelled'):
            await tasks[0]
        assert all(load.block.ref_cnt and load.page.readers for load in tier.loads.values())
        proof = dict(bytes=1, stopped=outcome != 'unknown', native_completed=outcome != 'unknown')
        for future in backend.waiting[:-1]:
            future.set_result(proof)
        await until(lambda: tier.tier.error or all(load.ready for load in list(tier.loads.values())[:-1]))
        if outcome == 'unknown':
            with pytest.raises(RuntimeError, match='quarantined'):
                await tasks[1]
            assert not session.core._running
            assert all(load.block.ref_cnt and load.page.readers for load in tier.loads.values())
            backend.set_notify(None)
            return
        if outcome == 'shared':
            assert not tasks[1].done() and tier.pending['b'].remaining == 1
        backend.waiting[-1].set_result(proof)
        await until(lambda: not tier.loads)
        if outcome == 'shared':
            await tasks[1]
        assert not tier.pending
        await session.close()
        assert all(not b.ref_cnt for p in cache._group_pools.values() for b in p.blocks)
    asyncio.run(run())


def a3_history(tp, role=None):
    from pypto_serving.model.deepseek_v41_a3.serving_config import configure
    from tests.unit.model.deepseek_v41_a3.test_a3_runner import _options
    from tests.unit.pd.test_service import warm as warm_history

    runtime = configure(_options(tp=tp, dp=16 // tp, pd_role=role, enable_prefix_caching=True)).runtime
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.init_groups(runtime.kv_cache_groups, max_batch_size=runtime.max_batch_size)
    cache.tiering = TieredCache(cache, Backend(), 1 << 20)
    tokens = tuple(range(1025))
    warm_history(cache, tokens, 512)
    cache.tiering.progress()
    cache.tiering.progress()
    evict(cache)
    return cache, runtime, tokens


@pytest.mark.parametrize("cancelled", ["full", "half"])
def test_partial_join_only_keeps_the_requested_pages(cancelled):
    cache, _, tokens = a3_history(1, "decode")
    tier = cache.tiering
    hashes = cache.compute_group_block_hashes(tokens)
    tier.backend.hold = True
    for rid, boundary in (("full", 512), ("half", 256)):
        assert tier.prepare(rid, hashes, len(tokens), maximum=boundary, partition=0) == (False, None)
    assert len(tier.loads) == len(tier.backend.waiting) == 6
    half = set(tier.pending["half"].loads)
    assert len(half) == 3
    tier.cancel(cancelled)
    survivor = "half" if cancelled == "full" else "full"
    for key, load in tier.loads.items():
        assert load.waiters == ({survivor} if survivor == "full" or key in half else set())
        assert load.page.readers == 1 and load.block.ref_cnt
    for future in reversed(tier.backend.waiting):
        future.set_result(dict(bytes=1, stopped=True, native_completed=True))
    tier.progress()
    assert not tier.pending[survivor].remaining
    tier.cancel(survivor)
    assert not tier.loads and not tier.pending
    assert all(not page.readers for page in tier.tier.pages.values())
    assert all(not block.ref_cnt for pool in cache._group_pools.values() for block in pool.blocks)


def test_decode_equal_load_prefers_resident_then_shared_over_fresh_restore():
    from pypto_serving.pd.load_balancing import decode_prefix_score
    from tests.unit.pd.test_service import warm as warm_history

    cache, _, tokens = a3_history(1, "decode")
    tier = cache.tiering
    hashes = cache.compute_group_block_hashes(tokens)
    warm_history(cache, tokens, 512, partition=2)
    cache._next_group_partition = 0
    score = decode_prefix_score(cache, {}, 8192)  # Freeze equal load for the placement checks.
    assert score(2, 512) < score(0, 512, 6) < score(0, 0)
    tier.backend.hold = True
    assert tier.prepare("peer", hashes, len(tokens), maximum=512, partition=1) == (False, None)

    def choose(owners, policy=score):
        _, hit, selected = tier.match_prefix(hashes, 512, partitions=owners, token_count=len(tokens),
                                             placement_score=policy)
        assert hit == 512
        return selected

    assert choose((0, 1), lambda partition, hit: partition) == 0
    assert choose((0, 1)) == 1
    assert choose((0, 1, 2)) == 2
    tier.cancel("peer")
    for future in tier.backend.waiting:
        future.set_result(dict(bytes=1, stopped=True, native_completed=True))
    tier.progress()
    assert not tier.loads and not tier.pending


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_a3_ordinary_restore_replays_one_private_window(tp):
    cache, runtime, tokens = a3_history(tp)
    config = SchedulerConfig(prefill_chunk_alignment=runtime.prefill_chunk_alignment,
        speculative_prefix_cache_replay_tokens=runtime.speculative_prefix_cache_replay_tokens,
        prefix_cache_replay_before_hit=runtime.prefix_cache_replay_before_hit)
    sched = Scheduler(config, cache)
    req = Request("resume", list(tokens), max_new_tokens=2)
    sched.add_request(req)
    assert not sched.schedule().scheduled_requests and len(cache.tiering.loads) == 6
    cache.tiering.progress()
    output = sched.schedule()
    step, = output.scheduled_requests
    assert (req.prefix_cache_hit_tokens, step.num_computed_tokens, step.num_new_tokens) == (512, 384, 641)
    sched.update_from_output(output, {"resume": [42]})
    decode, = sched.schedule().scheduled_requests
    assert not decode.is_prefill and decode.cache_partition == step.cache_partition
    for name in ("c1a", "c2a"):
        ids = step.block_ids_by_group[name]
        assert decode.block_ids_by_group[name][:len(ids)] == ids


@pytest.mark.parametrize('cancelled', [False, True])
@pytest.mark.parametrize('v41', [False, True], ids=['v4', 'v41'])
def test_d_reserves_only_after_its_independent_history_restore(cancelled, v41):
    from pypto_serving.pd.adapter import DeepSeekDSpark
    from pypto_serving.pd.protocol import Binding, Continuation, RequestCancelled
    from tests.unit.pd.test_service import service, warm as warm_history

    async def run():
        tokens = prompt(0, 513)
        if v41:
            from pypto_serving.model.deepseek_v41.pd import V41Adapter
            from pypto_serving.serving.memory.kv_cache import KvCacheManager
            from tests.unit.pd.test_v41_handoff import geometry

            adapter, history = V41Adapter(), ("c2a", "c1a")
            cache, backend = KvCacheManager(enable_prefix_cache=True), Backend()
            cache.init_groups(geometry(2)[0], max_batch_size=8, primary_num_blocks=6)
            cache.tiering = tier = TieredCache(cache, backend, 1 << 20)
            warm_history(cache, tokens, 512, group_names=history)
            tier.progress()  # Submit the STOREs, then retire their completed copies.
            tier.progress()
        else:
            adapter, history = DeepSeekDSpark(), ("cmp_c128", "cmp_c4", "idx")
            cache, tier, backend = fixture(partitions=4)
            warm(cache, tokens)
        evict(cache)
        backend.hold = True
        session = attach(tier)
        node, source, destination = service()
        node.cache = node.core.kv_cache_manager = cache
        node.core.config = SimpleNamespace(max_num_running_reqs=8, runtime_config=SimpleNamespace(max_seq_len=655360))
        node.adapter, calls = adapter, []
        async def worker(operation, payload):
            calls.append(operation)
            if not v41:
                assert not tier.pending
            return {'compressor': 0} if v41 else {'bootstrap': 0}
        node.worker = worker
        entry = node.register_http(Binding.create(source, destination, {}), {})
        task = asyncio.create_task(node.control(source, (), 'begin', dict(binding=msgspec.to_builtins(entry.binding),
            continuation=msgspec.to_builtins(Continuation(tuple(tokens), {'max_new_tokens': 32}, None, None)))))
        await until(lambda: bool(tier.loads))
        if v41:
            assert (await task).hit == 512 and calls == ['reserve_state']
            assert entry.reservation is not None and entry.reservation.restore_pending
            assert {name for _, name, _ in tier.loads} == set(history)
            if cancelled:
                await node.abort(entry, stopped=True)
            for future in backend.waiting:
                future.set_result(dict(bytes=1, stopped=True, native_completed=True))
            await until(lambda: not tier.loads)
            if not cancelled:
                assert not cache.group_cache_reservation(entry.binding.request).restore_pending
                await node.abort(entry, stopped=True)
            node.finish(entry)
            await session.close()
            assert all(not block.ref_cnt for pool in cache._group_pools.values() for block in pool.blocks)
            return
        assert entry.reservation is None and not calls
        assert {name for _, name, _ in tier.loads} == set(history)
        if cancelled:
            await node.abort(entry, stopped=True)
            with pytest.raises(RequestCancelled, match='cancelled'):
                await task
        *early, last = backend.waiting
        done = dict(bytes=1, stopped=True, native_completed=True)
        for future in early:
            future.set_result(done)
        if not cancelled:
            await until(lambda: sum(load.ready for load in tier.loads.values()) == len(early))
            assert not task.done() and entry.reservation is None and not calls
        last.set_result(done)
        await until(lambda: not tier.loads)
        if not cancelled:
            assert (await task).hit == 512 and calls == ['reserve_state']
            await node.abort(entry, stopped=True)
        node.finish(entry)
        await session.close()
        assert all(not block.ref_cnt for pool in cache._group_pools.values() for block in pool.blocks)
    asyncio.run(run())


def test_lru_reclaims_a_whole_checkpoint_after_last_reader():
    backend = Backend()
    tier = CacheTier(2, backend, lambda pin: None)
    for key in ('kv', 'state'):
        tier.capture(key, key, 1, key)
    tier.pump()
    tier.pump()
    tier.publish('checkpoint', ('kv', 'state'))
    readers = tier.acquire(('kv',))
    tier.capture('next', 'next', 1, 'next')
    tier.pump()
    assert tier.queued and 'checkpoint' in tier.units
    tier.release(readers)
    tier.pump()
    tier.pump()
    assert not tier.units and set(tier.pages) == {'next'} and tier.used == 1


@pytest.mark.parametrize('fatal', [False, True])
def test_terminal_output_waits_for_real_ack_or_reports_ddr_failure(monkeypatch, fatal):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, TokenOutput, _RequestContext
    async def run():
        cache, tier, _ = fixture()
        session = attach(tier)
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core._running, core._step_timeout, core._cache_tiering = True, 60, session
        ctx = _RequestContext(Request('r', [1], max_new_tokens=1), terminal_output_queued=True)
        core._request_contexts = {'r': ctx}
        session.core = core
        ctx.queue.put_nowait(TokenOutput(token_id=2, finished=True))
        consumer = asyncio.create_task(anext(core._iterate_request_output(ctx)))
        for _ in range(4):
            await asyncio.sleep(0)
        assert not consumer.done()
        if fatal:
            def fail():
                raise RuntimeError('injected native uncertainty')
            monkeypatch.setattr(tier, 'progress', fail)
            session._consume()
            with pytest.raises(RuntimeError, match='DDR cache progress failed'):
                await asyncio.wait_for(consumer, .2)
            assert not ctx.worker_release_done.is_set() and not core._running
        else:
            ctx.worker_release_step = 1
            core._acknowledge_worker_frees(('r',), 1)
            assert (await asyncio.wait_for(consumer, .2)).finished
        assert not session._failure.cancelled() and not core._request_contexts
    asyncio.run(run())


def test_match_prefill_partitions_and_fast_decode_match_equivalence():
    from pypto_serving.pd.load_balancing import decode_soft_skew_score

    # V4.1-style full-history cache: window is non-prefix-cacheable; c2a/c1a are full-history.
    groups = (
        KVCacheGroupSpec("window", (0,), KVCacheSpec(16, 16, 1), 64, num_partitions=2,
                         sliding_window=128, prefix_cacheable=False),
        KVCacheGroupSpec("c2a", (1,), KVCacheSpec(64, 64, 1), 64, num_partitions=2),
        KVCacheGroupSpec("c1a", (2,), KVCacheSpec(128, 128, 1), 64, num_partitions=2),
    )
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.init_groups(groups, max_batch_size=6, primary_num_blocks=64)
    backend = Backend()
    cache.tiering = TieredCache(cache, backend, 200_000)
    tokens = prompt(0, 129)
    warm(cache, tokens)
    hashes = cache.compute_group_block_hashes(tokens)
    fast = cache.tiering.match_prefill_partitions(hashes, 128, (0, 1))
    assert fast is not None
    for part in (0, 1):
        (tables, hit, owner), fresh, size, needs_load = fast[part]
        ref_tables, ref_hit, ref_owner = cache.tiering.match_prefix(hashes, 128, partition=part)
        ref_fresh, ref_size, ref_needs_load = cache.tiering.restore_demand(ref_tables, part)
        assert (hit, owner, size, needs_load) == (ref_hit, ref_owner, ref_size, ref_needs_load)
        assert dict(fresh or {}) == dict(ref_fresh)
        assert {k: len(v) for k, v in tables.items()} == {k: len(v) for k, v in ref_tables.items()}
        assert "window" in tables and tables["window"] == []

    # Verify _fast_decode_match matches slow match_prefix with decode_soft_skew_score.
    score = decode_soft_skew_score(cache, {})
    fast_decode = cache.tiering._fast_decode_match(hashes, 128, groups=None, partitions=(0, 1),
                                                   placement_score=score)
    slow_decode = cache.tiering.match_prefix(hashes, 128, partitions=(0, 1), token_count=128,
                                             load_tokens=128, placement_score=score)
    assert fast_decode is not None
    assert fast_decode[1:] == slow_decode[1:] == (128, 0)

    # Unsupported geometry (sliding-window prefix-cacheable group) safely falls back to None.
    sliding_cache, sliding_tier, _ = fixture(partitions=2)
    assert sliding_tier.match_prefill_partitions(
        sliding_cache.compute_group_block_hashes(tokens), 128, (0, 1),
    ) is None


def test_cache_tier_pump_uses_store_many_batching():
    class BatchBackend(Backend):
        def __init__(self):
            super().__init__()
            self.store_many_calls = []

        def store_many(self, copies):
            self.store_many_calls.append(len(copies))
            return tuple(self.store(h, src) for h, src in copies)

    backend = BatchBackend()
    tier = CacheTier(10, backend, lambda pin: None)
    for idx in range(5):
        tier.capture(f"k{idx}", ("g", 0, idx), 1, f"p{idx}")
    tier.pump()
    assert backend.store_many_calls == [5]


def test_cache_tier_pump_bounds_reserve_per_tick_when_notify_set():
    class BatchBackend(Backend):
        def __init__(self):
            super().__init__()
            self.store_many_calls = []

        def store_many(self, copies):
            self.store_many_calls.append(len(copies))
            return tuple(self.store(h, src) for h, src in copies)

    backend = BatchBackend()
    notifies = 0

    def notify():
        nonlocal notifies
        notifies += 1

    tier = CacheTier(100, backend, lambda pin: None, notify=notify, max_reserve=4)
    for idx in range(10):
        tier.capture(f"k{idx}", ("g", 0, idx), 1, f"p{idx}")
    notifies = 0
    tier.pump()
    assert backend.store_many_calls == [4]
    assert len(tier.queued) == 6
    assert notifies == 1
    tier.pump()
    assert backend.store_many_calls == [4, 4]
    assert len(tier.queued) == 2
    assert notifies == 2
    tier.pump()
    assert backend.store_many_calls == [4, 4, 2]
    assert not tier.queued
    assert notifies == 2
