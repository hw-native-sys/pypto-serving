# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 shared history, bounded replay, and completion boundaries."""

import asyncio
from collections import Counter
from concurrent.futures import wait
from dataclasses import replace
from queue import Queue
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

import msgspec
import pytest

from pypto_serving.model.deepseek_v41_a3.cache_offload import A3CacheOffload, history_regions
from pypto_serving.model.deepseek_v41_a3.cache_pools import A3CacheLayout
from pypto_serving.model.deepseek_v41_a3.pd_adapter import _history_score
from pypto_serving.model.deepseek_v41_a3.serving_config import configure
from pypto_serving.pd.adapter import select_adapter
from pypto_serving.pd.integration import Chunk
from pypto_serving.pd.load_balancing import decode_prefix_score
from pypto_serving.pd.planner import plan_chunk
from pypto_serving.pd.protocol import Binding, Completion, Continuation, Node, RequestCancelled, Topology
from pypto_serving.pd.scheduler import PrefillScheduler
from pypto_serving.pd.service import Service
from pypto_serving.serving.engine.async_engine import EngineConfig, ReplicaEngineCore
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.memory.tiering.backend import SimplerBackend
from pypto_serving.serving.memory.tiering.cache import TieredCache
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig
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


@pytest.mark.parametrize("tp,k", [(1, 5), (2, 0), (4, 5)])
def test_ordinary_restore_replays_then_decodes_on_the_same_pages(tp, k):
    options = _options(tp=tp, dp=16 // tp, enable_prefix_caching=True)
    model = configure(replace(options, runtime=replace(options.runtime, num_speculative_tokens=k)))
    core = ReplicaEngineCore(EngineConfig(
        executor_cls=model.executor_cls, executor_kwargs=model.executor_kwargs, runtime_config=model.runtime,
        async_scheduling=model.supports_async_scheduling, max_num_running_reqs=model.runtime.max_batch_size,
    ), tokenizer=None)
    cache, sched = core.kv_cache_manager, core.scheduler
    assert type(sched) is Scheduler
    cache.init_groups(model.runtime.kv_cache_groups, max_batch_size=model.runtime.max_batch_size)
    cache.tiering = tier = TieredCache(cache, Backend(), 200000)
    for name, hit in (("cold", 0), ("restored", 1024)):
        req = Request(name, list(range(1153)), max_new_tokens=2)
        sched.add_request(req)
        if hit:
            assert not sched.schedule().scheduled_requests and name in tier.pending
            tier.progress()
        output = sched.schedule()
        step, = output.scheduled_requests
        assert step.is_prefill and req.prefix_cache_hit_tokens == hit
        assert step.num_computed_tokens == max(0, hit - 128)
        assert step.num_computed_tokens + step.num_new_tokens == 1153
        sched.advance_after_schedule(output)
        sched.update_from_output(output, {name: [42]})
        decode = sched.schedule()
        follow, = decode.scheduled_requests
        assert not follow.is_prefill and follow.cache_partition == step.cache_partition
        for group in ("c1a", "c2a"):
            ids = step.block_ids_by_group[group]
            assert follow.block_ids_by_group[group][:len(ids)] == ids
        sched.advance_after_schedule(decode)
        sched.update_from_output(decode, {name: [43]})
        tier.progress()
        tier.progress()
        assert not sched.requests and not tier.pending and not tier.loads
        assert all(not b.ref_cnt for p in cache._group_pools.values() for b in p.blocks)
        evict(cache)
    assert tier.tier.counters["loads"] == 12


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


def _receiver(draft, *, retry=False):
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    cache = KvCacheManager(enable_prefix_cache=True)
    groups = configure(_options(pd_role="decode", dp=16, tp=1, max_batch_size=64,
                                enable_prefix_caching=True)).runtime.kv_cache_groups
    cache.init_groups(groups, max_batch_size=64)
    geometry = A3CacheLayout.from_groups({g.name: g for g in groups}, request_slots=4,
                                         include_draft_cache=draft).pd_geometry()
    contract = adapter.contract("a3", geometry)
    p, d = (Node(role, role, role, contract, role, Topology.for_tp(16, tp))
            for role, tp in (("prefill", 4), ("decode", 1)))
    core = NS(kv_cache_manager=cache, is_ready=lambda: True, scheduler=NS(requests={}),
              config=NS(max_num_running_reqs=64, runtime_config=NS(max_seq_len=4096, num_speculative_tokens=5)))
    cfg = NS(prefill=(0,), decode=(0,), capacity=64, handoff_timeout=2, decode_prefix_balance=False)
    node = Service(cfg, None, "decode", adapter, core, None)
    node.node, node.geometry, node.state_slot_capacity = d, geometry, 4
    tier = cache.tiering = TieredCache(cache, Backend(), 1 << 20)
    tokens = tuple(range(1025))
    warm(cache, tokens, 512)
    tier.progress()
    tier.progress()
    evict(cache)
    tier.backend.hold = True

    rejected = set()

    async def worker(op, payload):
        if op == "reserve_state":
            if retry and not rejected:
                rejected.add(payload["partition"])
                return {"capacity_exhausted": True}
            assert payload["partition"] not in rejected
            assert set(payload["tail_blocks"]) == {"window", "c2a", "c1a"}
            return {"state": 0, "draft_kv": 0} if draft else {"state": 0}
        return {"admitted": True}

    node.worker = worker

    async def begin():
        binding = Binding.create(p, d, {})
        entry = node.register_http(binding, {})
        wire = msgspec.to_builtins(binding)
        cont = Continuation(tokens, {"max_new_tokens": 3}, None, None)
        target = await node.control(p, geometry, "begin", dict(binding=wire, continuation=msgspec.to_builtins(cont)))
        assert target.hit == 512 and tier.pending[binding.request].remaining == 6
        assert not set(entry.reservation.shared_block_ids_by_group['c1a']).intersection(
            entry.reservation.writable_block_ids_by_group['c1a'])
        chunk = Chunk(binding.request, 0, 0, len(tokens), True, 42, target.blocks, 0, target.state_slots)
        mapping = adapter.mapping(p.topology, d.topology, 0, target.partition)
        plan = plan_chunk(binding, chunk, target, contract, groups, geometry, geometry, 0,
                          mapping, entry.normalized_digest, {}, partial_pages=True)
        digest = await node.control(p, geometry, "plan", dict(binding=wire, plan=msgspec.to_builtins(plan), p_hit=0))
        return entry, dict(binding=wire, completion=msgspec.to_builtins(Completion(digest, plan.units)))
    return node, p, tier, begin


@pytest.mark.parametrize("order", ["local", "remote", "retry", "cancel", "unknown"])
def test_decode_overlaps_prefix_and_pd_with_independent_retirement(order):
    async def run():
        node, peer, tier, begin = _receiver(order != "local", retry=order == "retry")
        entry, payload = await begin()
        rid = entry.binding.request
        proof = dict(bytes=1, stopped=True, native_completed=True)
        if order == "retry":
            assert len(tier.backend.waiting) == 12  # Rejected partition still has six in-flight writers.
        for future in tier.backend.waiting[:-1]:
            future.set_result(proof)
        tier.progress()
        assert tier.pending[rid].remaining == 1
        with pytest.raises(RuntimeError, match="loading"):
            node.cache.commit_group_cache(rid)
        if order == "local":
            tier.backend.hold = False
            tier.backend.waiting[-1].set_result(proof)
            tier.progress()
            assert not entry.transferred.is_set() and not tier.pending and not tier.loads
            assert not node.cache.group_cache_reservation(rid).restore_pending
        await node.control(peer, (), "complete", payload)
        assert entry.source_done.is_set() and entry.transfer_permit is None
        waiter = asyncio.create_task(node._wait_for_handoff(entry))
        await asyncio.sleep(0)
        if order != "local":
            assert not waiter.done() and node.cache.group_cache_reservation(rid).state.name == "CONSTRUCTING"
            if order == "cancel":
                await node.cancel_binding(entry.binding)
                with pytest.raises(RequestCancelled, match="cancelled"):
                    await waiter
                assert all(l.block.ref_cnt and not l.waiters for l in tier.loads.values())
            if order == "unknown":
                tier.backend.waiting[-1].set_result(dict(proof, stopped=False))
                with pytest.raises(RuntimeError):
                    tier.progress()
                with pytest.raises(RuntimeError, match="quarantined"):
                    await waiter
                await node.abort(entry, stopped=True)
                assert all(l.block.ref_cnt and l.page.readers for l in tier.loads.values())
                return
            tier.backend.hold = False
            tier.backend.waiting[-1].set_result(proof)
            tier.progress()
        if order != "cancel":
            await waiter
            assert node.cache.adopt_group_cache(rid).state.name == "IN_USE"
            await node.abort(entry, stopped=True)
        tier.progress()
        tier.progress()
        assert not tier.loads and not tier.pending and not node.cache.group_cache_reservation(rid)
        assert all(not b.ref_cnt for p in node.cache._group_pools.values() for b in p.blocks)
    asyncio.run(run())


def test_cancelled_load_cannot_publish_after_last_remote_write():
    async def run():
        node, peer, tier, begin = _receiver(True)
        entry, payload = await begin()
        rid = entry.binding.request
        tier.cancel(rid)
        await node.control(peer, (), "complete", payload)
        with pytest.raises(RequestCancelled):
            await node._wait_for_handoff(entry)
        with pytest.raises(RuntimeError, match="loading"):
            node.cache.commit_group_cache(rid)
        await node.abort(entry, stopped=True)
        assert all(load.block.ref_cnt and not load.waiters for load in tier.loads.values())
        for future in tier.backend.waiting:
            future.set_result(dict(bytes=1, stopped=True, native_completed=True))
        tier.progress()
        assert not tier.loads and not node.cache.group_cache_reservation(rid)
        assert all(not block.ref_cnt for pool in node.cache._group_pools.values() for block in pool.blocks)
    asyncio.run(run())


def test_decode_restore_prefers_residency_only_after_balancing():
    node, _, tier, _ = _receiver(True)
    cache, tokens = node.cache, tuple(range(1025))
    warm(cache, tokens, 512, 3)
    hashes = cache.compute_group_block_hashes(tokens)
    def choose():
        return tier.match_prefix(hashes, 1025, partitions=(0, 3), token_count=1025,
                                 placement_score=decode_prefix_score(cache, {}, 8192))[2]
    assert choose() == 3
    cache.ensure_group_blocks("other", 512, partition=3)
    assert choose() == 0


def test_shared_decode_load_survives_cancel_before_remote_stop():
    async def run():
        node, peer, tier, begin = _receiver(True)
        a, proof_a = await begin()
        b, proof_b = await begin()
        assert len(tier.loads) == len(tier.backend.waiting) == 6
        assert a.reservation.shared_block_ids_by_group == b.reservation.shared_block_ids_by_group
        await node.abort(a)
        assert all(l.waiters == {b.binding.request} for l in tier.loads.values())
        assert node.cache.group_cache_reservation(a.binding.request).write_authorized
        await node.control(peer, (), "complete", proof_a)
        assert not node.cache.group_cache_reservation(a.binding.request)
        await node.control(peer, (), "complete", proof_b)
        tier.backend.hold = False
        for future in tier.backend.waiting:
            future.set_result(dict(bytes=1, stopped=True, native_completed=True))
        tier.progress()
        await node._wait_for_handoff(b)
        assert node.cache.group_cache_reservation(b.binding.request).state.name == "READY"
        await node.abort(b, stopped=True)
        tier.progress()
        tier.progress()
        assert not tier.loads and not tier.pending
        assert all(not block.ref_cnt for pool in node.cache._group_pools.values() for block in pool.blocks)
    asyncio.run(run())
