# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import asyncio
from concurrent.futures import Future
import ctypes as ct
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import torch
from msgspec.structs import replace as revise

from pypto_serving.model.deepseek_v41.dspark_resources import (
    DSPARK_DRAFT_WINDOW, DSparkResourceLayout, allocate_dspark_host_resources,
)
from pypto_serving.model.deepseek_v41.engram import HostEngram
from pypto_serving.model.deepseek_v41.npu_executor import DeepSeekV41PyptoExecutor
from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner, plan_decode_cache_pools
from pypto_serving.model.deepseek_v41.pd import V41Adapter, V41Extension, cache_regions
from pypto_serving.model.deepseek_v41.resident_resources import ResidentDSparkCache, V41ResidentResources
from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestLedger, RequestSlice, build_cache_groups
from pypto_serving.pd import a5_fabric
from pypto_serving.pd.a5_fabric import FabricChannel, FabricOwner, FabricStore, NativeFabric
from pypto_serving.pd.a5_owner import source_data_pids
from pypto_serving.pd.integration import Chunk
from pypto_serving.pd.planner import plan_chunk
from pypto_serving.pd.protocol import (
    Binding, CapacityExhausted, Continuation, Copy, Node, Placement, RequestCancelled, Topology, digest,
)
from pypto_serving.pd.service import Service
from pypto_serving.pd.transfer import Region, TransferError
from pypto_serving.pd.worker import Services, WorkerSettings
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.memory.tiering.archive import FilePage, FileReadError
from pypto_serving.serving.memory.tiering.cache import TieredCache


@pytest.mark.parametrize("ranks,k,prefix,ddr,ssd,provider,error", [
    (4, 0, False, 0, 0, "fabric_v2", None),
    *((ranks, k, False, 0, 0, "fabric_v2", None) for ranks in (4, 8) for k in range(1, 8)),
    (4, 8, False, 0, 0, "fabric_v2", "1 to 7"),
    (4, -1, False, 0, 0, "fabric_v2", "1 to 7"),
    (4, True, False, 0, 0, "fabric_v2", "1 to 7"),
    (4, 3, True, 0, 0, "fabric_v2", None),
    (4, 3, True, 4096, 0, "fabric_v2", None),
    (4, 0, True, 4096, 8192, "fabric_v2", None),
    (4, 3, True, 4096, 8192, "fabric_v2", None),
    (8, 3, True, 4096, 8192, "fabric_v2", None),
    (4, 3, False, 4096, 8192, "fabric_v2", "offload"),
    (4, 3, False, 1, 0, "fabric_v2", "offload"),
    (4, 3, False, 0, 0, "mooncake", "fabric_v2"),
])
def test_v41_pd_deployment(ranks, k, prefix, ddr, ssd, provider, error):
    runtime = SimpleNamespace(num_speculative_tokens=k, kv_offload_bytes=ddr, kv_ssd_bytes=ssd)
    engine = SimpleNamespace(platform="a5", worker_device_ids=lambda: range(ranks),
                             runtime_config=runtime, enable_prefix_cache=prefix)
    for role in ("prefill", "decode"):
        with pytest.raises(ValueError, match=error) if error else nullcontext():
            assert V41Adapter.deployment(engine, SimpleNamespace(provider=provider), role) == (k, {})


def test_prefill_publishes_terminal_state_and_drains_ddr_before_fabric(monkeypatch):
    from pypto_serving.model.deepseek_v41 import npu_executor
    from pypto_serving.serving.memory.tiering.integration import initialize_loaded

    runner, offload = Mock(), Mock()
    monkeypatch.setattr(npu_executor, "V41ExecutionPlan", Mock())
    monkeypatch.setattr(npu_executor, "V41ModelRunner", Mock(return_value=runner))
    runner.plan.placement.dp_size = 4
    runner.ledger.owners = {"r": SimpleNamespace(length=1024, prompt_length=1025, slot=2)}
    settings = WorkerSettings("boot", "host", "fabric_v2", 8, 2, role="prefill")
    ext = V41Extension(settings=settings, runner=runner)
    with pytest.raises(RuntimeError, match="offload is not configured"):
        ext.model_ready()
    ext.chip_service_factories = Mock(return_value={})
    ext.transfer.worker_ready = Mock()
    ext.transfer.owners = (Mock(retained={}),)
    bindings = Mock(cache_groups=geometry(1)[0])
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    bindings.segment_topology = SegmentTopology(dp=4, local_capacity=64)
    executor = DeepSeekV41PyptoExecutor(device_ids=range(4), bindings=bindings, cache_offload_factory=offload,
                                        runner_extension_factory=Mock(return_value=ext))
    model = SimpleNamespace(config=SimpleNamespace(model_id="m"), extra={"model_dir": "model"})
    runtime = SimpleNamespace(kv_cache_groups=bindings.cache_groups, max_batch_size=4)
    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", "3")
    executor.register_model("m", SimpleNamespace(runtime=runtime, runtime_model=model))
    offload.assert_called_once_with(runner=runner, fabric_owners=ext.transfer.owners)
    initialize_loaded(executor)
    offload.return_value.model_ready.assert_called_once_with()
    executor.finalize_prefill(model, ("r",), (7,))
    with pytest.raises(ValueError, match="terminal"):
        ext.source_state("r")
    runner.ledger.owners["r"].length = 1025
    executor.finalize_prefill(model, ("r",), (7,))
    assert ext.source_state("r") == {"compressor": 2}
    runner.finalize_prefill.assert_not_called()
    offload.return_value.close.side_effect = RuntimeError("DDR completion unknown")
    with pytest.raises(RuntimeError, match="DDR completion unknown"):
        executor.close()
    ext.transfer.owners[0].close.assert_not_called()
    offload.return_value.close.side_effect = None
    ext.transfer.uncertain = True
    with pytest.raises(RuntimeError, match="drained"):
        executor.close()
    runner.close.assert_not_called()
    ext.transfer.uncertain = False
    executor.close()
    runner.close.assert_called_once()


def geometry(slots):
    modes = {3: "c2a_full", 9: "c2a_full", 15: "c2a_full", 21: "c1a_full"}
    layers = tuple(SimpleNamespace(layer_id=i, mode=modes.get(i, "swa"),
                                   kv_source=i if i in modes else -1,
                                   index_source=i if i in modes else -1) for i in range(40))
    groups = build_cache_groups(layers, 2048, dp_size=4, request_slots=slots)
    abi = SimpleNamespace(EP_SIZE=4, N_LAYERS=40, KV_SOURCE_COUNT=4, C2A_SOURCE_COUNT=3,
                          INDEX_SOURCE_COUNT=4, BLOCK_SIZE=128, WINDOW_CACHE_BYTES=528,
                          COMPRESSED_CACHE_BYTES=512, HEAD_DIM=512, INDEX_DIM=128,
                          INDEX_CACHE_GROUP=32, STATE_CAPACITY=2, STATE_WIDTH=1024,
                          C2A_STORAGE_ROWS=64, C1A_STORAGE_ROWS=128, COMPRESSED_POOL_UNIT_ROWS=64)
    plan = plan_decode_cache_pools(layers, groups, max_seq_len=2048, primary_num_blocks=3 * slots,
                                   request_slots=slots, abi=abi)
    return groups, cache_regions(plan, groups)


@pytest.mark.parametrize("k3", (False, True))
@pytest.mark.parametrize("length,window_pages", [(1025, 2), (1152, 1)])
@pytest.mark.parametrize("p_start,d_hit", [(0, 0), (0, 1024), (768, 0)])
def test_v41_plans_cover_index_scale_and_terminal_state(k3, length, window_pages, p_start, d_hit):
    from tests.unit.pd.test_service import warm

    p_groups, p = geometry(1)
    d_groups, d = geometry(2)
    assert d["c1a_kv"].offset == p["c1a_kv"].offset * 33 // 17
    assert (p["c2a_index"].geometry.rows, p["c1a_index"].geometry.rows) == (64, 128)
    source, destination = region_geometry(p, k3, 2), region_geometry(d, k3, 3)
    adapter, topology = V41Adapter(), Topology.for_tp(4, 1)
    prefill, decode = (Node(name, role, name, adapter.contract("m", geo), name, topology, "fabric_v2")
                       for name, role, geo in (("p", "prefill", source), ("d", "decode", destination)))
    binding = Binding.create(prefill, decode, {})
    request = binding.request
    if k3:
        assert not prefill.compatible(revise(decode, contract=adapter.contract("m", destination[:-1])))
    cache = KvCacheManager(enable_prefix_cache=bool(d_hit))
    cache.init_groups(d_groups, max_batch_size=8, primary_num_blocks=6)
    config = SimpleNamespace(prefill=(0,), decode=(0,), capacity=8, provider="fabric_v2")
    core = SimpleNamespace(kv_cache_manager=cache, is_ready=lambda: True)
    service = Service(config, SimpleNamespace(node_id="d"), "decode", adapter, core, None)
    service.node, service.geometry = decode, destination
    entry = service.register_http(binding, {})
    entry.continuation = Continuation(tuple(range(length)), {"max_new_tokens": 3}, None, None)
    entry.normalized_digest = digest(entry.continuation)
    warm(cache, entry.continuation.tokens, d_hit, group_names=("c2a", "c1a"))
    entry.prefix = adapter.prefix_spec(entry.continuation.tokens, cache)
    requirements = service.admission.requirements(length, 3, entry.prefix)
    entry.reservation = cache.reserve_group_cache(request, request, **requirements)
    assert entry.reservation.prefix_hit_tokens == d_hit
    entry.state_slots = {"compressor": 1}
    placement = Placement(request, d_hit, entry.reservation.partition,
                          entry.reservation.block_ids_by_group, entry.state_slots)

    def validate(plan):
        service.validate_plan(entry, plan, source, p_start, topology)

    for number, start, end in ((0, p_start, 1024), (1, 1024, length)):
        final = end == length
        pages = tuple(range((end + 127) // 128))
        tables = {"window": (0, 1, 2), "c2a": pages, "c1a": pages}
        chunk = Chunk(request, number, start, end, final, 7 if final else None, tables, 3, {"compressor": 0})
        plan = plan_chunk(binding, chunk, placement, prefill.contract, p_groups, source, destination, p_start,
                          ((3, placement.partition),), entry.normalized_digest, {})
        validate(plan)
        expected = {"c1a_kv", "c1a_index", "c1a_scale"}
        if end // 2 > start // 2:
            expected.update(("c2a_kv", "c2a_index", "c2a_scale"))
        if not final and d_hit:
            expected.clear()
        elif not final:
            assert plan.start == 0
            with pytest.raises(ValueError, match="cover"):
                validate(revise(plan, copies=tuple(c for c in plan.copies if c.component != "c2a_scale")))
        else:
            expected.update(("window", "compressor"))
            assert plan.valid_from == {"window": (length - 128) // 128 * 128}
            size = sum(c.length for c in plan.copies if c.component == "window")
            assert size == window_pages * 40 * p["window"].geometry.page_bytes
        if final and k3:
            expected.add(DSPARK_DRAFT_WINDOW)
            draft = [c for c in plan.copies if c.component == DSPARK_DRAFT_WINDOW]
            size = 198 * 1024
            assert [(c.source_offset, c.destination_offset, c.length) for c in draft] == [
                (i * 2 * size, (i * 3 + 1) * size, size) for i in range(3)]
            first = draft[0]
            for copies in (tuple(c for c in plan.copies if c is not first), plan.copies + (first,),
                           tuple(revise(c, destination_offset=0) if c is first else c for c in plan.copies)):
                with pytest.raises(ValueError):
                    validate(revise(plan, copies=copies))
        assert {c.component for c in plan.copies} == expected
        entry.end, entry.chunk = end, number + 1


def region_geometry(regions, k3, slots):
    runner = Mock()
    runner.plan.placement.dp_size = 4
    runner.runtime.num_speculative_tokens = 3 if k3 else 0
    runner.resources.dspark_cache.window_cache = Mock(shape=(4, 3, slots * 3, 128, 1, 528),
                                                       shards=(Mock(dtype=torch.uint8),))
    ext = V41Extension(settings=WorkerSettings("boot", "host", "fabric_v2", 8, 2), runner=runner)
    ext.region_specs = regions
    with ext.transfer.pool:
        assert (DSPARK_DRAFT_WINDOW in ext.exportable_cache_fields) == k3
        return ext.geometry()


@pytest.mark.parametrize("role,source", (
    ("prefill", "ddr"), ("prefill", "ssd"), ("decode", "ssd"),
    ("prefill", "read_error"), ("prefill", "immediate_error"), ("decode", "read_error"), ("decode", "full"),
    ("prefill", "cancel"), ("decode", "cancel"),
))
def test_v41_pd_waits_for_complete_history(role, source, monkeypatch):
    from pypto_serving.pd.scheduler import PrefillScheduler
    from pypto_serving.serving.sched.scheduler import Request, SchedulerConfig
    from tests.unit.pd.test_service import service as make_service, warm
    from tests.unit.serving.memory.test_cache_offload import Backend, attach, evict, until

    async def run():
        length = 641
        tokens = tuple(range(length))
        cache = KvCacheManager(enable_prefix_cache=True)
        cache.init_groups(geometry(2)[0], max_batch_size=8, primary_num_blocks=6)
        backend = Backend()
        tier = TieredCache(cache, backend, 1 << 20)
        session = attach(tier)
        read_error = source in ("read_error", "immediate_error", "full")
        reads = {}
        if source == "ddr":
            cache.tiering = tier
            warm(cache, tokens, 640, group_names=("c2a", "c1a"))
            await until(lambda: len(tier.tier.pages) == 10 and all(page.ready for page in tier.tier.pages.values()))
            evict(cache)
        else:
            hashes = cache.compute_group_block_hashes(list(tokens), group_names=("c2a", "c1a"))
            keys = [(name, value) for name, values in hashes.items() for value in values]
            pages = {key: FilePage(key, handle, 1, 1) for handle, key in enumerate(keys, 1)}
            archive = tier.archive = Mock(entries=pages, lookup=pages.get)

            def load(page, destination, request):
                future = Future()
                reads[(destination[1], *page.key)] = future
                return future

            archive.load.side_effect = load
            archive.pop_loaded.side_effect = lambda: tuple(key for key, future in reads.items() if future.done())
            if read_error and source != "immediate_error":
                warm(cache, tokens, 128, group_names=("c2a", "c1a"))
            assert not tier.tier.pages
        cache.tiering = tier
        backend.hold = True

        def finish_loads():
            proof = dict(bytes=1, stopped=True, native_completed=True)
            for future in backend.waiting:
                future.set_result(proof)
            for key, future in reads.items():
                if read_error:
                    pages.pop(key[1:], None)
                    future.set_exception(FileReadError("file read stopped"))
                else:
                    future.set_result(proof)
            tier.progress()

        if role == "prefill":
            scheduler = PrefillScheduler(config=SchedulerConfig(max_num_running_reqs=8, max_seq_len=2048,
                max_num_scheduled_tokens=512, long_prefill_token_threshold=128,
                max_prefill_tokens_per_request=128, enable_prefix_cache=True,
                speculative_prefix_cache_replay_tokens=128, prefix_cache_replay_before_hit=True), kv_cache_manager=cache)
            request = Request("r", list(tokens), max_new_tokens=3)
            scheduler.add_request(request)
            if source == "immediate_error":
                start = tier.start_restore

                def immediate(*args, **kwargs):
                    started = start(*args, **kwargs)
                    finish_loads()
                    return started

                monkeypatch.setattr(tier, "start_restore", immediate)
            assert not scheduler.schedule().scheduled_requests
            if source == "cancel":
                scheduler.abort_request(request.request_id)
                assert tier.loads and all(load.block.ref_cnt and not load.waiters for load in tier.loads.values())
            if source != "immediate_error":
                assert tier.loads
                finish_loads()
            assert not tier.loads
            steps = scheduler.schedule().scheduled_requests
            if source == "cancel":
                assert not steps and not scheduler.num_waiting_reqs
            else:
                step, = steps
                expected_hit = 0 if source == "immediate_error" else 128 if read_error else 512
                assert request.prefix_cache_hit_tokens == expected_hit
                assert step.num_computed_tokens == max(0, expected_hit - 128)
                scheduler.abort_request(request.request_id)
                scheduler.discard_scheduled_request(step)
            await session.close()
            assert all(not block.ref_cnt for pool in cache._group_pools.values() for block in pool.blocks)
            return
        service, peer, node = make_service()
        service.cache = service.core.kv_cache_manager = cache
        service.core.config = SimpleNamespace(max_num_running_reqs=1 if source == "full" else 8)
        service.adapter = V41Adapter()
        entry = service.register_http(Binding.create(peer, node, {}), {})
        entry.continuation = Continuation(tokens, {"max_new_tokens": 3}, None, None)
        service.worker = AsyncMock(return_value={"compressor": 1})
        reserve = asyncio.create_task(service._reserve_decode(entry, length, 3))
        await until(lambda: bool(tier.loads))
        assert entry.reservation is None
        service.worker.assert_not_called()
        assert {name for _, name, _ in tier.loads} == {"c2a", "c1a"}
        if source == "cancel":
            await service.abort(entry, stopped=True)
            assert all(load.block.ref_cnt and not load.waiters for load in tier.loads.values())
        if source == "full":
            other = service.register_http(Binding.create(peer, node, {}), {})
            other.continuation = Continuation((3000, 3001), {"max_new_tokens": 3}, None, None)
            await service._reserve_decode(other, 2, 3)
        finish_loads()
        if source == "full":
            with pytest.raises(CapacityExhausted):
                await reserve
            assert entry.reservation is None
            await service.abort(other, stopped=True)
        elif source == "cancel":
            with pytest.raises(RequestCancelled, match="cancelled"):
                await reserve
            service.worker.assert_not_called()
        else:
            reservation = await reserve
            hit = 128 if read_error else 640
            assert reservation.prefix_hit_tokens == hit
            for name in ("c2a", "c1a"):
                assert len(reservation.writable_block_ids_by_group[name]) == (768 - hit) // 128
        if source != "cancel":
            await service.abort(entry, stopped=True)
        await session.close()
        assert all(not block.ref_cnt for pool in cache._group_pools.values() for block in pool.blocks)

    asyncio.run(run())


def test_v41_exported_draft_reset_covers_one_slot_per_layer():
    cache = ResidentDSparkCache.__new__(ResidentDSparkCache)
    cache.worker = Mock()
    shard = SimpleNamespace(data_ptr=1024)
    cache.window_cache = SimpleNamespace(shards=(None, shard), worker_ids=(4, 6))
    zeros = torch.zeros((3, 128, 1, 528), dtype=torch.uint8)
    cache.clear_slot(1, 2, zeros)
    size = 198 * 1024
    assert cache.worker.copy_to.call_args_list == [
        call(shard.data_ptr, zeros.data_ptr(), size, dst_offset=(layer * 16 + 2) * size, worker_id=6)
        for layer in range(3)
    ]


def test_v41_exported_draft_resets_at_nonzero_prefill_replay(monkeypatch):
    monkeypatch.setattr("pypto_serving.model.deepseek_v41.resident_resources.prepare_final_output_rows",
                        lambda *_args, **_kwargs: None)
    resources = V41ResidentResources.__new__(V41ResidentResources)
    resources.closed, resources._step, resources._prefill_binding = False, None, (None,)
    resources._draft_slot_reset, resources.dspark_cache = object(), Mock()
    resources.engram_host = None
    resources.prefill_host = Mock(topology=SimpleNamespace(dp=1, local_capacity=1024, tp=1))
    resources.final = Mock()
    first = RequestSlice("r", 0, 2, 128, (1,), 513, {}, shared_prefix_tokens=256)
    for request in (first, replace(first, start=129)):
        resources.begin_step(None, ForwardStep("prefill", (request,), 1), pre_staged=True)
        resources._step = None
    resources.dspark_cache.clear_slot.assert_called_once_with(0, 2, resources._draft_slot_reset)


@pytest.fixture(params=range(8), ids=lambda k: f"K{k}")
def decoder(request, monkeypatch):
    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", str(request.param or 3))
    k = request.param
    plan = SimpleNamespace(placement=SimpleNamespace(dp_size=4, ep_size=4), layers=())
    bindings = Mock(cache_groups=geometry(2)[0])
    runtime = SimpleNamespace(num_speculative_tokens=k, chip_runtime="host_build_graph")
    runner = V41ModelRunner(plan, bindings, device_ids=range(4), runtime=runtime)
    runner.ledger = RequestLedger(max_requests=2, max_seq_len=2048, partitions=4, sliding_groups=("window",))
    resources = runner.resources = V41ResidentResources.__new__(V41ResidentResources)
    engram = HostEngram.__new__(HostEngram)
    engram.history, engram.raw_history, engram.history_offsets = {}, {}, {}
    engram.layout, engram.token_map = SimpleNamespace(max_ngram_size=4), torch.arange(2048, 0, -1)
    resources.engram_host = Mock(host=engram)
    runner.ledger.reserve_import("other", 3, 1)
    if k:
        layout = DSparkResourceLayout(dp_size=4, max_seq_len=2048, vocab_size=2048)
        resources.dspark_host_resources = allocate_dspark_host_resources(layout)
        resources.dspark_programs, resources.dspark_buffers = {"decode": object()}, None
    settings = WorkerSettings("boot", "host", "fabric_v2", 8, 2, role="decode")
    ext = V41Extension(settings=settings, runner=runner)
    yield ext
    ext.transfer.close()


def test_v41_import_reservation_and_reset(decoder):
    runner = decoder.runner
    ledger = runner.ledger
    if decoder.use_dspark:
        retired = ledger.reserve_import("retired", 3, 128)
        runner._deferred_resets.extend(ledger.detach_for_deferred_reset(("retired",)))
    host_only = Services((decoder,), None).is_host_only_command("reserve_state")
    assert host_only is True
    assert Services((decoder,), None).is_host_only_command("commit_state") is True
    assert Services((decoder,), None).is_host_only_command("discard_state") is False
    request = dict(request="r", partition=3, prompt_len=1025)
    assert decoder.handle("reserve_state", request) == {"compressor": 1}
    if decoder.use_dspark:
        assert runner.bindings.reset_request.call_args_list == [
            call(runner.resources, "retired", retired), call(runner.resources, "r", ledger.owners["r"])]
    else:
        runner.bindings.reset_request.assert_not_called()
    with pytest.raises(ValueError, match="invalid V4.1 state reservation"):
        decoder.handle("reserve_state", request)
    assert decoder.handle("reserve_state", dict(request, request="next")) == {"capacity_exhausted": True}


@pytest.mark.parametrize("hit", (0, 1024))
def test_v41_import_continues_from_the_received_slot(decoder, hit):
    runner = decoder.runner
    ledger, engram = runner.ledger, runner.resources.engram_host.host
    decoder.handle("reserve_state", dict(request="r", partition=3, prompt_len=1025))
    owner = ledger.owners["r"]
    pages = {"window": (1, 2, 3), "c2a": tuple(range(9)), "c1a": tuple(range(9))}
    args = ("r", 3, 1025, 104, pages)
    with pytest.raises(ValueError, match="completed prefill"):
        ledger.begin_decode((args,))
    with pytest.raises(ValueError, match="pending imported"):
        ledger.begin_prefill((("r", 3, 0, (10,), 1025, pages),))
    payload = dict(request="r", tokens=tuple(range(1025)), pages=pages, hit=hit, first_token=104)
    for invalid in (True, -128, 1, 1152):
        with pytest.raises(ValueError, match="invalid imported"):
            decoder.handle("commit_state", dict(payload, hit=invalid))
    assert not engram.history
    decoder.handle("commit_state", payload)
    assert engram.engram_history_row("r", 1025) == [1024, 1023, 1022]
    assert engram.history["r"].tolist() == [1026, 1025, 1024]
    if decoder.use_dspark:
        assert runner._dspark_decode_owner(ledger, "r").anchor_token == 104
        state = runner.resources.dspark_host_resources.state
        assert state.tokens[3, 1, 0].item() == 104 and not state.tokens[3, 0].any()
    for conflict in ({"window": (1,)}, {"window": (4,), "c1a": (8,)}):
        with pytest.raises(ValueError, match="another live request"):
            ledger.commit_import("other", (1,), conflict, 0)
    step = ledger.begin_decode((args,))
    assert step.positions == (1025,) and step.token_ids == (104,) and step.requests[0].state_slot == 1
    assert step.requests[0].shared_prefix_tokens == hit
    ledger.commit(step)
    decoder.handle("discard_state", "r")
    ledger.commit_import("other", (1,), {"window": (1,), "c1a": (8,)}, 0)
    new = ledger.reserve_import("next", 3, 129)
    assert new.slot == owner.slot and new.generation > owner.generation


def test_v41_dspark_buffers_defer_copy_on_reserve_and_commit():
    from pypto_serving.model.deepseek_v41.dspark_resources import (
        DSparkResourceLayout,
        allocate_dspark_host_resources,
    )
    from pypto_serving.model.deepseek_v41.resident_resources import ResidentDSparkBuffers

    layout = DSparkResourceLayout(dp_size=4, max_seq_len=2048, vocab_size=2048)
    host = allocate_dspark_host_resources(layout)
    buf = ResidentDSparkBuffers.__new__(ResidentDSparkBuffers)
    buf.host = host
    buf._dirty_slots = set()
    copied = []

    def copy_maybe_fail(rank, slot):
        if rank == 3:
            raise RuntimeError("transient copy failure")
        copied.append((rank, slot))

    buf._copy_slot_header = copy_maybe_fail

    buf.reset_slot_host_only(2, 1, 5)
    assert not copied and not buf.has_dirty_slots()
    buf.initialize_slot(
        2, 1, generation=5, prompt_length=128, anchor_token=77,
        position_limit=2048, engram_history=[1, 2, 3], defer_device_copy=True,
    )
    buf.initialize_slot(
        3, 0, generation=5, prompt_length=128, anchor_token=77,
        position_limit=2048, engram_history=[1, 2, 3], defer_device_copy=True,
    )
    assert not copied and buf.has_dirty_slots()
    slot0 = host.decode_slot(0)
    staged = buf.stage_dirty_slots_into(slot0, exclude={(3, 0)})
    # Non-excluded slot (2, 1) was staged and cleared; excluded slot (3, 0) remains dirty.
    assert staged == ((2, 1),) and not copied and buf._dirty_slots == {(3, 0)}
    assert int(slot0.init_slot_mask[2, 1]) == 1 and int(slot0.init_slot_mask[3, 0]) == 0
    assert int(slot0.init_state_tokens[2, 1, 0]) == 77


def test_fabric_sender_pids_are_consistent_per_rank():
    regions = (Region("p", 0, "kv", 512, {"data_pid": 100}),
               Region("p", 1, "kv", 512, {"data_pid": 200}))
    assert source_data_pids(regions) == (100, 200)
    with pytest.raises(ValueError, match="inconsistent"):
        source_data_pids((*regions, Region("p", 1, "state", 512, {"data_pid": 300})))


def test_fabric_channel_gates_after_an_unknown_reply():
    connection = Mock()
    connection.poll.return_value = False
    channel = FabricChannel(connection, 0, "Fabric")
    with pytest.raises(TransferError, match="timed out") as error:
        channel.call("write")
    assert error.value.uncertain
    with pytest.raises(TransferError, match="gated"):
        channel.call("stop")
    connection.send.assert_called_once_with(("write", {}))


@pytest.mark.parametrize("allocate", [False, True], ids=["import", "allocate"])
@pytest.mark.parametrize("incomplete", [False, True], ids=["retired", "incomplete"])
def test_fabric_initialization_failure_retains_unconfirmed_mapping(monkeypatch, allocate, incomplete):
    def fail(*args):
        if incomplete:
            ct.cast(args[-1], ct.POINTER(ct.c_void_p))[0] = 123
        return 17

    native = NativeFabric.__new__(NativeFabric)
    native.descriptor_size, native.failed_mapping = 8, None
    operation = Mock(side_effect=fail)
    setattr(native, "allocate" if allocate else "map", operation)
    monkeypatch.setattr(a5_fabric, "NativeFabric", lambda: native)
    attempt, value = (FabricOwner().allocate, 64) if allocate else (native.import_region, bytes(8))
    with pytest.raises(TransferError, match="returned 17") as error:
        attempt(value)
    assert error.value.uncertain == incomplete
    if incomplete:
        assert native.failed_mapping.value == 123
        with pytest.raises(TransferError, match="rollback is unconfirmed"):
            attempt(value)
    operation.assert_called_once()


@pytest.mark.parametrize("stop_error", [None, "finalize failed"])
def test_fabric_data_retirement_retries_only_the_join(stop_error):
    sender = a5_fabric.FabricDataProcess.__new__(a5_fabric.FabricDataProcess)
    sender.channel = Mock(uncertain=False)
    sender.stop_acknowledged, sender.stop_error = False, None
    if stop_error:
        sender.channel.call.side_effect = TransferError(stop_error, uncertain=True)
    process = sender.process = Mock(pid=1, exitcode=0)
    process.is_alive.side_effect = [True, False]
    with pytest.raises(TransferError, match=stop_error or "did not retire") as error:
        sender.close()
    assert error.value.uncertain
    with pytest.raises(TransferError, match=stop_error) if stop_error else nullcontext():
        sender.close()
    sender.channel.call.assert_called_once_with("stop")
    process.close.assert_called_once()


@pytest.fixture
def acl(monkeypatch):
    runtime = Mock()
    runtime.aclInit.return_value = runtime.aclFinalize.return_value = 0
    runtime.aclrtSetDevice.return_value = runtime.aclrtDeviceGetBareTgid.return_value = 0
    runtime.fabric.unmap.return_value = 0
    runtime.fabric.close_mapping.side_effect = lambda mapping: NativeFabric.close_mapping(runtime.fabric, mapping)
    runtime.fabric.close.side_effect = lambda maps: NativeFabric.close(runtime.fabric, maps)
    monkeypatch.setattr(a5_fabric.ct, "CDLL", lambda _: runtime)
    monkeypatch.setattr(a5_fabric, "NativeFabric", lambda: runtime.fabric)
    return runtime


def test_fabric_acl_startup_failure_reports_cleanup(acl):
    acl.aclrtSetDevice.return_value, acl.aclFinalize.return_value = 17, 31
    with pytest.raises(TransferError, match="set Fabric device returned 17.*finalize Fabric ACL returned 31"):
        FabricStore(0, 5)


@pytest.mark.parametrize("status", [0, 17])
def test_fabric_store_targets_selected_rank_and_keeps_unknown_mapping(acl, status):
    store = FabricStore(0, 5)
    acl.fabric.import_region.side_effect = [(4096, 512, "source"), (8192, 512, "destination")]
    acl.fabric.copy.return_value = status
    store.prepare((Region("p", 0, "kv", 256, {"fabric": b"p0", "offset": 32}),))
    store.install((Region("d", 0, "kv", 256, {"fabric": b"d0", "offset": 0}),
                   Region("d", 1, "kv", 256, {"fabric": b"d1", "offset": 64})))
    for invalid in (Copy("kv", 1, 1, 0, 0, 64), Copy("kv", 0, 1, 0, 224, 64)):
        with pytest.raises(ValueError):
            store.write("d", (invalid,))
    acl.fabric.copy.assert_not_called()
    copies = (Copy("kv", 0, 1, 32, 0, 64),) * 2
    if status:
        with pytest.raises(TransferError, match="returned 17") as error:
            store.write("d", copies)
        assert error.value.uncertain and store.target_maps[b"d1"][2] == "destination"
        with pytest.raises(TransferError, match="still holds target mappings"):
            store.stop()
        acl.fabric.unmap.assert_not_called()
        acl.aclFinalize.assert_not_called()
    else:
        assert store.write("d", copies)["executor_device"] == 5
        store.stop()
        assert acl.fabric.unmap.call_args_list == [call("destination"), call("source")]
        assert acl.mock_calls[-1] == call.aclFinalize()
    assert acl.fabric.import_region.call_args_list == [call(b"p0"), call(b"d1")]
    ranges, count = acl.fabric.copy.call_args.args
    assert count == 2
    assert [(r.source, r.destination, r.length) for r in ranges] == [(4160, 8256, 64)] * 2


def test_a5_owner_native_fabric_export_lifecycle(monkeypatch):
    from pypto_serving.pd.a5_fabric import FABRIC_DESCRIPTOR, pack_native_fabric_descriptor
    from pypto_serving.pd.a5_owner import A5Owner

    handle_bytes = bytes(range(128))
    exported = SimpleNamespace(
        handle_type="fabric",
        fabric_handle=handle_bytes,
        mapping_bytes=2 * 1024 * 1024,
        superpod_id=7,
    )
    expected_desc = FABRIC_DESCRIPTOR.pack(handle_bytes, 2 * 1024 * 1024, 7)
    assert pack_native_fabric_descriptor(exported) == expected_desc

    bad = SimpleNamespace(handle_type="ipc", fabric_handle=b"", mapping_bytes=4096, superpod_id=-1)
    with pytest.raises(RuntimeError, match="Fabric V2"):
        pack_native_fabric_descriptor(bad)

    runtime = Mock()
    runtime.export_buffer.return_value = exported

    # Decode role: exports once per base allocation, returns packed 144B Descriptor, no PID auth needed.
    d_settings = WorkerSettings("d-boot", "host", "fabric_v2", 8, 2, role="decode")
    d_owner = A5Owner(d_settings, 2, 2, native_export=True)
    assert d_owner.factory is None
    d_owner.start(2)
    t1 = SimpleNamespace(data_ptr=0x1000, byte_offset=0, nbytes=1024)
    t2 = SimpleNamespace(data_ptr=0x1200, byte_offset=512, nbytes=512)
    r1 = d_owner.register(runtime, t1, "c2a_kv")
    r2 = d_owner.register(runtime, t2, "c1a_kv")
    runtime.export_buffer.assert_called_once_with(t1, worker_id=2)
    assert r1.handle == {"fabric": expected_desc, "offset": 0}
    assert r2.handle == {"fabric": expected_desc, "offset": 512}
    d_owner.call("install", regions=(Region("p-boot", 2, "c2a_kv", 1024, {"data_pid": 4321}),))
    with pytest.raises(TransferError, match="still holds cache references"):
        d_owner.close()
    d_owner.release()
    runtime.release_export.assert_called_once_with(exported)
    d_owner.close()

    # Prefill role: spawns data process, keeps descriptors local, publishes data_pid to peer.
    fake_data = Mock()
    fake_data.pid = 4321
    fake_data.process = SimpleNamespace(pid=4321)
    fake_data.stop_acknowledged = False
    monkeypatch.setattr("pypto_serving.pd.a5_owner.FabricDataProcess", lambda rank, dev, timeout: fake_data)
    p_settings = WorkerSettings("p-boot", "host", "fabric_v2", 8, 2, role="prefill")
    p_owner = A5Owner(p_settings, 2, 2, native_export=True)
    p_owner.start(2)
    runtime.reset_mock()
    runtime.export_buffer.return_value = exported
    p_region = p_owner.register(runtime, t1, "c2a_kv")
    assert p_region.handle == {"data_pid": 4321}
    p_owner.call("prepare")
    fake_data.channel.call.assert_called_once_with(
        "prepare",
        regions=(Region("p-boot", 2, "c2a_kv", 1024, {"fabric": expected_desc, "offset": 0}),),
    )
    p_owner.release()
    runtime.release_export.assert_called_once_with(exported)
    p_owner.close()
    fake_data.close.assert_called_once_with(startup_failed=False)


def test_fabric_store_persists_target_mappings_across_writes_and_evicts_peer(acl):
    store = FabricStore(0, 5)
    acl.fabric.import_region.side_effect = [
        (4096, 512, "source"),
        (8192, 512, "dest_d1"),
        (16384, 512, "dest_d2"),
    ]
    acl.fabric.copy.return_value = 0
    store.prepare((Region("p", 0, "kv", 256, {"fabric": b"p0", "offset": 32}),))
    store.install((
        Region("d1", 0, "kv", 256, {"fabric": b"d1_0", "offset": 0}),
        Region("d2", 0, "kv", 256, {"fabric": b"d2_0", "offset": 0}),
    ))

    copies = (Copy("kv", 0, 0, 32, 0, 64),)
    first = store.write("d1", copies)
    second = store.write("d1", copies)
    assert first["unmap_ms"] == 0.0 and second["unmap_ms"] == 0.0
    # Destination d1_0 must be imported only once across repeated writes.
    assert acl.fabric.import_region.call_args_list == [call(b"p0"), call(b"d1_0")]
    acl.fabric.unmap.assert_not_called()

    # Invalid copy on a second peer must not disturb existing cached mappings.
    with pytest.raises(ValueError):
        store.write("d2", (Copy("kv", 0, 0, 0, 224, 64),))
    assert b"d1_0" in store.target_maps and b"d2_0" not in store.target_maps
    acl.fabric.unmap.assert_not_called()

    # Valid write to d2 caches d2_0; evict("d1") unmaps only d1_0.
    store.write("d2", copies)
    store.evict("d1")
    assert b"d1_0" not in store.target_maps and b"d2_0" in store.target_maps
    assert acl.fabric.unmap.call_args_list == [call("dest_d1")]

    # Clean stop closes remaining cached target mapping (d2_0) and local source mapping.
    store.stop()
    assert acl.fabric.unmap.call_args_list == [call("dest_d1"), call("dest_d2"), call("source")]
    assert acl.mock_calls[-1] == call.aclFinalize()


def test_v41_state_operations_use_independent_progress_channel():
    import socket
    import msgspec
    from pypto_serving.pd.service import Service
    from pypto_serving.pd.worker import Progress, ProgressServer, WorkerRuntime, WorkerSettings

    async def run():
        handled = []

        class FakeV41Model:
            ranks = 1

            def is_host_only_command(self, operation):
                return operation in ("reserve_state", "commit_state")

            def handle(self, operation, value):
                handled.append((operation, value))
                if value.get("fail"):
                    raise ValueError("slot init failed")
                return {"compressor": 3} if operation == "reserve_state" else None

        parent, child = socket.socketpair()
        runtime = WorkerRuntime(WorkerSettings("d", "d", "fabric_v2", 4, 2, role="decode"), FakeV41Model())
        server = ProgressServer(child, runtime.handle_progress, timeout=2)
        progress = Progress(parent, timeout=2, capacity=4)
        core = Mock()
        core.kv_cache_manager = Mock()
        core.call_worker = AsyncMock(return_value=msgspec.msgpack.encode(None))
        config = SimpleNamespace(prefill=(0,), decode=(0,), provider="fabric_v2")
        service = Service(config, SimpleNamespace(node_id="d0"), "decode", V41Adapter(), core, progress)
        try:
            res = await service.worker("reserve_state", {"request": "r1", "partition": 0, "prompt_len": 16})
            assert res == {"compressor": 3}
            assert await service.worker("commit_state", {"request": "r1", "tokens": [1]}) is None
            with pytest.raises(RuntimeError, match="slot init failed"):
                await service.worker("commit_state", {"request": "r2", "fail": True})
            core.call_worker.assert_not_awaited()

            # discard_state stays ordered on the compute command lane.
            await service.worker("discard_state", "r1")
            core.call_worker.assert_awaited_once()
            assert core.call_worker.await_args.args[0] == "discard_state"
            assert [op for op, _ in handled] == ["reserve_state", "commit_state", "commit_state"]
        finally:
            await progress.close()
            server.close()
            runtime.pool.shutdown(wait=True)

    asyncio.run(run())


def test_progress_call_post_send_timeout_marks_uncertain():
    import socket
    from pypto_serving.pd.transfer import TransferError
    from pypto_serving.pd.worker import Progress

    async def run():
        parent, child = socket.socketpair()
        progress = Progress(parent, timeout=0.05, capacity=2)
        try:
            with pytest.raises(TransferError, match="timed out") as err:
                await progress.call("reserve_write", b"x")
            assert err.value.uncertain is True
        finally:
            await progress.close()
            child.close()

    asyncio.run(run())


def test_reserve_state_returns_exhausted_without_waiting_when_no_deferred_resets():
    from threading import Condition, RLock
    from pypto_serving.model.deepseek_v41.pd import V41Extension

    ext = V41Extension.__new__(V41Extension)
    ext.use_dspark = True
    lock = RLock()
    ledger = Mock()
    ledger.reserve_import.return_value = None
    ext.runner = SimpleNamespace(
        _lock=lock,
        _decode_cond=Condition(lock),
        _in_flight_decodes=1,
        _deferred_resets=[],
        failed=False,
        closed=False,
        ledger=ledger,
        _request_ledger=lambda: ledger,
    )
    res = ext.handle("reserve_state", {"request": "r1", "partition": 0, "prompt_len": 16})
    assert res == {"capacity_exhausted": True}
    ledger.reserve_import.assert_called_once()


def test_v41_prefill_options_bounds_hbm_binding_limit_and_avoids_burst_cold_spills():
    from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
    from pypto_serving.pd.scheduler import PrefillScheduler
    from pypto_serving.serving.memory.kv_cache import KvCacheManager
    from pypto_serving.serving.sched.scheduler import Request, SchedulerConfig

    adapter = V41Adapter()
    groups_dp8 = (
        KVCacheGroupSpec(
            "window", (0,), KVCacheSpec(128, 16, 1), 3,
            num_blocks=48, num_partitions=8, max_requests_per_partition=16,
            sliding_window=128, prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            "c2a", (1,), KVCacheSpec(128, 16, 2), 512,
            num_blocks=2048, num_partitions=8, max_requests_per_partition=16,
            sliding_window=None, prefix_cacheable=True,
        ),
    )
    engine_dp8 = SimpleNamespace(
        enable_prefix_cache=True,
        enable_chunk_prefill=True,
        max_num_running_reqs=128,
        runtime_config=SimpleNamespace(kv_offload_bytes=0, kv_cache_groups=groups_dp8),
    )
    opts, worker = adapter.prefill_options(engine_dp8)
    assert opts == {"prefer_hbm": True, "binding_limit": 16, "short_turns": True}
    assert worker == {}

    # Smoke topologies with slots < dp stay unbounded so all ranks remain usable.
    groups_smoke = (
        KVCacheGroupSpec(
            "window", (0,), KVCacheSpec(128, 16, 1), 3,
            num_blocks=6, num_partitions=4, max_requests_per_partition=2,
            sliding_window=128, prefix_cacheable=False,
        ),
    )
    engine_smoke = SimpleNamespace(
        enable_prefix_cache=True,
        enable_chunk_prefill=True,
        max_num_running_reqs=8,
        runtime_config=SimpleNamespace(kv_offload_bytes=0, kv_cache_groups=groups_smoke),
    )
    assert adapter.prefill_options(engine_smoke) == ({"prefer_hbm": True}, {})
    engine_ddr = SimpleNamespace(
        enable_prefix_cache=True,
        enable_chunk_prefill=True,
        max_num_running_reqs=128,
        runtime_config=SimpleNamespace(kv_offload_bytes=1 << 30, kv_cache_groups=groups_dp8),
    )
    assert adapter.prefill_options(engine_ddr) == ({}, {})

    # Verify bounded binding_limit prevents slots_full cold spills under a burst.
    cache = KvCacheManager(enable_prefix_cache=True, enable_dplb=False)
    cache.init_groups(groups_dp8, max_batch_size=128)
    cfg = SchedulerConfig(
        max_num_running_reqs=128,
        max_num_scheduled_tokens=4096 * 8,
        max_num_scheduled_tokens_per_partition=4096,
        max_prefill_tokens_per_request=4096,
        long_prefill_token_threshold=4096,
        max_seq_len=1048576,
        enable_chunk_prefill=True,
        enable_prefix_cache=True,
    )
    sched = PrefillScheduler(config=cfg, kv_cache_manager=cache, waiting_window=24, **opts)
    warm_prompts = []
    for idx in range(40):
        part = idx % 8
        tokens = [100000 + idx * 5000 + j for j in range(4096)]
        hashes = cache.compute_group_block_hashes(tokens)
        cache.ensure_group_blocks(f"seed-{idx}", len(tokens), partition=part)
        cache.cache_group_blocks(f"seed-{idx}", hashes, len(tokens), {})
        cache.release_all_group_requests(f"seed-{idx}")
        warm_prompts.append((idx, tokens))
    for i in range(8):
        sched.add_request(Request(f"cold-{i}", [9000000 + i * 20000 + j for j in range(16384)], max_new_tokens=1))
    for idx, tokens in warm_prompts:
        sched.add_request(Request(f"hit-{idx}", tokens + [5000000 + idx * 2000 + j for j in range(512)], max_new_tokens=1))

    misses = 0
    while sched.has_work():
        out = sched.schedule()
        assert not out.is_empty
        sampled = {
            s.request.request_id: [1]
            for s in out.scheduled_requests
            if s.num_computed_tokens + s.num_new_tokens >= s.request.num_prefill_tokens
        }
        sched.update_from_output(out, sampled)
        sched.prepare_after_dispatch()
        for rid in sampled:
            if rid.startswith("hit-") and sched.requests[rid].prefix_cache_hit_tokens <= 0:
                misses += 1
            sched.finish_prefilled_request(rid)
    assert misses == 0
