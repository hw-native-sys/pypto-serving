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
from dataclasses import replace
from multiprocessing import Pipe
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import torch
from msgspec.structs import replace as revise

from pypto_serving.model.deepseek_v41.dspark_resources import DSPARK_DRAFT_WINDOW, DSparkHostState
from pypto_serving.model.deepseek_v41.engram import HostEngram
from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner, plan_decode_cache_pools
from pypto_serving.model.deepseek_v41.pd import V41Adapter, V41Extension, cache_regions
from pypto_serving.model.deepseek_v41.resident_resources import ResidentDSparkCache, V41ResidentResources
from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestLedger, RequestSlice, build_cache_groups
from pypto_serving.pd import a5_fabric
from pypto_serving.pd.a5_fabric import FabricChannel, FabricOwner, FabricStore, NativeFabric
from pypto_serving.pd.a5_owner import A5Owner, source_data_pids
from pypto_serving.pd.integration import Chunk
from pypto_serving.pd.planner import plan_chunk
from pypto_serving.pd.protocol import Binding, CapacityExhausted, Continuation, Copy, Node, Placement, Topology, digest
from pypto_serving.pd.service import Service
from pypto_serving.pd.transfer import Region, TransferError
from pypto_serving.pd.worker import Services, WorkerSettings
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.memory.tiering.archive import FilePage, FileReadError
from pypto_serving.serving.memory.tiering.cache import TieredCache


@pytest.mark.parametrize("ranks", (4, 8))
@pytest.mark.parametrize("tokens", (0, 3))
@pytest.mark.parametrize("prefix,ddr,ssd", ((False, 0, 0), (True, 0, 0), (True, 4096, 0), (True, 4096, 8192)))
def test_v41_fabric_accepts_supported_deployments(ranks, tokens, prefix, ddr, ssd):
    runtime = SimpleNamespace(num_speculative_tokens=tokens, kv_offload_bytes=ddr, kv_ssd_bytes=ssd)
    engine = SimpleNamespace(platform="a5", worker_device_ids=lambda: range(ranks),
                             runtime_config=runtime, enable_prefix_cache=prefix)
    for role in ("prefill", "decode"):
        assert V41Adapter.deployment(engine, SimpleNamespace(provider="fabric_v2"), role) == (tokens, {})


@pytest.mark.parametrize("tokens,prefix,ddr,ssd,provider", ((5, False, 0, 0, "fabric_v2"),
    (3, False, 4096, 0, "fabric_v2"), (3, False, 4096, 4096, "fabric_v2"), (3, False, 0, 0, "mooncake")))
def test_v41_pd_rejects_unsupported_configuration(tokens, prefix, ddr, ssd, provider):
    engine = SimpleNamespace(platform="a5", worker_device_ids=lambda: range(4), enable_prefix_cache=prefix,
                             runtime_config=SimpleNamespace(num_speculative_tokens=tokens,
                                                            kv_offload_bytes=ddr, kv_ssd_bytes=ssd))
    with pytest.raises(ValueError):
        V41Adapter.deployment(engine, SimpleNamespace(provider=provider), "decode")


@pytest.mark.parametrize("ddr", (False, True))
def test_v41_pd_executor_publishes_after_terminal_prefill_and_retires_transport_first(monkeypatch, ddr):
    from pypto_serving.model.deepseek_v41 import npu_executor
    from pypto_serving.serving.memory.tiering.integration import initialize_loaded

    extension = Mock(exportable_cache_fields=V41Extension.exportable_cache_fields)
    extension.model_ready.side_effect = lambda: V41Extension.model_ready(extension)
    factories = {rank: object() for rank in range(4)}
    extension.chip_service_factories.return_value = factories
    runner = Mock()

    def preflight():
        assert runner.build_options.chip_service_factories == factories
        assert runner.build_options.exportable_cache_fields == V41Extension.exportable_cache_fields
        extension.transfer.worker_ready.assert_not_called()
        return 16

    runner.preflight.side_effect = preflight
    monkeypatch.setattr(npu_executor, "V41ExecutionPlan", lambda *_: object())
    monkeypatch.setattr(npu_executor, "V41ModelRunner", lambda *args, **kwargs: runner)
    groups = (SimpleNamespace(num_partitions=4, max_requests_per_partition=1),)
    bindings = SimpleNamespace(cache_groups=groups, segment_topology=SimpleNamespace(dp=4))
    model = SimpleNamespace(config=SimpleNamespace(model_id="m"), extra={"model_dir": "model"})
    record = SimpleNamespace(runtime=SimpleNamespace(kv_cache_groups=groups, max_batch_size=4),
                             runtime_model=model)
    offload_factory = Mock() if ddr else None
    executor = npu_executor.DeepSeekV41PyptoExecutor(device_ids=range(4), bindings=bindings,
        runner_extension_factory=Mock(return_value=extension), cache_offload_factory=offload_factory)
    assert executor.register_model("m", record) == 16
    extension.transfer.worker_ready.assert_called_once_with()
    assert executor.runtime_extensions() == (extension,)
    if ddr:
        offload_factory.assert_called_once_with(runner=runner, fabric_owners=extension.transfer.owners)
        initialize_loaded(executor)
        offload_factory.return_value.model_ready.assert_called_once_with()
        offload_factory.return_value.close.side_effect = RuntimeError("DDR completion unknown")
        with pytest.raises(RuntimeError, match="DDR completion unknown"):
            executor.close()
        extension.transfer.close.assert_not_called()
        offload_factory.return_value.close.side_effect = None
    executor.run_prefill_in_slot(model, None, buffer_slot=1)
    extension.prefill_complete.assert_not_called()
    executor.finalize_prefill(model, ("r",), (7,))
    runner.finalize_prefill.assert_not_called()
    extension.prefill_complete.assert_called_once_with(("r",))
    extension.transfer.close.side_effect = RuntimeError("transport completion unknown")
    with pytest.raises(RuntimeError, match="transport completion unknown"):
        executor.close()
    runner.close.assert_not_called()


def geometry(slots):
    modes = {3: "c2a_full", 9: "c2a_full", 15: "c2a_full", 21: "c1a_full"}
    layers = tuple(SimpleNamespace(layer_id=i, mode=modes.get(i, "swa"),
                                   kv_source=i if i in modes else -1,
                                   index_source=i if i in modes else -1) for i in range(40))
    groups = build_cache_groups(layers, 2048, dp_size=4, request_slots=slots)
    abi = SimpleNamespace(EP_SIZE=4, N_LAYERS=40, KV_SOURCE_COUNT=4, C2A_SOURCE_COUNT=3,
                          INDEX_SOURCE_COUNT=4, BLOCK_SIZE=128, WINDOW_CACHE_BYTES=512,
                          COMPRESSED_CACHE_BYTES=512, HEAD_DIM=512, INDEX_DIM=128,
                          INDEX_CACHE_GROUP=32, STATE_CAPACITY=2, STATE_WIDTH=1024,
                          C2A_STORAGE_ROWS=64, C1A_STORAGE_ROWS=128, COMPRESSED_POOL_UNIT_ROWS=64)
    plan = plan_decode_cache_pools(layers, groups, max_seq_len=2048, primary_num_blocks=3 * slots,
                                   request_slots=slots, abi=abi)
    return groups, cache_regions(plan, groups)


@pytest.mark.parametrize("k3", (False, True))
@pytest.mark.parametrize("p_start,d_hit", ((0, 0), (0, 1024), (768, 0), (768, 1024)))
def test_v41_odd_boundary_plans_cover_index_scale_and_terminal_state(k3, p_start, d_hit):
    from tests.unit.pd.test_service import warm

    p_groups, p = geometry(1)
    d_groups, d = geometry(2)
    assert d["c1a_kv"].offset == p["c1a_kv"].offset * 33 // 17
    assert (p["c2a_index"].geometry.rows, p["c1a_index"].geometry.rows) == (64, 128)
    source, destination = (region_geometry(view, k3=k3, draft_slots=slots) for view, slots in ((p, 2), (d, 3)))
    adapter = V41Adapter()
    assert adapter.state_slot_capacity(source) == 1 and adapter.state_slot_capacity(destination) == 2
    topology = Topology.for_tp(4, 1)
    prefill, decode = (Node(name, role, name, name_contract, name + "-reg", topology, "fabric_v2")
                       for name, role, name_contract in (
                           ("p", "prefill", adapter.contract("m", source)),
                           ("d", "decode", adapter.contract("m", destination))))
    binding = Binding.create(prefill, decode, {})
    if k3:
        k0 = revise(decode, contract=adapter.contract("m", destination[:-1]))
        assert not prefill.compatible(k0)
        assert prefill.compatible(decode)
    cache = KvCacheManager(enable_prefix_cache=bool(d_hit))
    cache.init_groups(tuple(replace(g, num_blocks=g.max_blocks_per_seq * 2) for g in d_groups),
                      max_batch_size=8)
    config = SimpleNamespace(prefill=(0,), decode=(0,), capacity=8, provider="fabric_v2")
    service = Service(config, SimpleNamespace(node_id="d"), "decode", adapter,
                      SimpleNamespace(kv_cache_manager=cache, is_ready=lambda: True), None)
    service.node, service.geometry = decode, destination
    entry = service.register_http(binding, {})
    entry.continuation = Continuation(tuple(range(1025)), {"max_new_tokens": 3}, None, None)
    entry.normalized_digest = digest(entry.continuation)
    history = ("c2a", "c1a")
    warm(cache, entry.continuation.tokens, d_hit, group_names=history)
    entry.prefix = adapter.prefix_spec(entry.continuation.tokens, cache)
    hashes = {name: [bytes.fromhex(value) for value in values] for name, values in entry.prefix.hashes.items()}
    entry.reservation = cache.reserve_group_cache(binding.request, binding.request, 1028,
        prompt_token_count=1025, prefix_block_hashes=hashes, shareable_group_names=tuple(hashes))
    assert entry.reservation.prefix_hit_tokens == d_hit
    entry.state_slots = {"compressor": 1}
    placement = Placement(binding.request, d_hit, entry.reservation.partition,
                          entry.reservation.block_ids_by_group, entry.state_slots)
    partition = placement.partition
    for chunk_id, start, end in ((0, p_start, 1024), (1, 1024, 1025)):
        final = end == 1025
        tables = {"window": (0, 1, 2), "c2a": tuple(range((end + 127) // 128)),
                  "c1a": tuple(range((end + 127) // 128))}
        chunk = Chunk(binding.request, chunk_id, start, end, final, 7 if final else None,
                      tables, 3, {"compressor": 0})
        plan = plan_chunk(binding, chunk, placement, prefill.contract, p_groups, source, destination, p_start,
                          ((3, partition),), entry.normalized_digest, {})
        expected = (
            {"window", "compressor", "c1a_kv", "c1a_index", "c1a_scale"} if final else
            {c.name for c in prefill.contract.components if c.group in history and not d_hit})
        if final and k3:
            expected.add(DSPARK_DRAFT_WINDOW)
        assert {c.component for c in plan.copies} == expected
        service.validate_plan(entry, plan, source, p_start, topology)
        if not final and not d_hit:
            assert plan.start == 0
            damaged = revise(plan, copies=tuple(c for c in plan.copies if c.component != "c2a_scale"))
            with pytest.raises(ValueError, match="cover"):
                service.validate_plan(entry, damaged, source, p_start, topology)
        if final and k3:
            draft = tuple(c for c in plan.copies if c.component == DSPARK_DRAFT_WINDOW)
            size = 198 * 1024
            assert [(c.source_offset, c.destination_offset, c.length) for c in draft] == [
                (layer * 2 * size, (layer * 3 + 1) * size, size) for layer in range(3)]
            for copies in (tuple(c for c in plan.copies if c is not draft[0]),
                           plan.copies + (draft[0],),
                           tuple(revise(c, destination_offset=0) if c is draft[0] else c for c in plan.copies)):
                with pytest.raises(ValueError):
                    service.validate_plan(entry, revise(plan, copies=copies), source, p_start, topology)
        entry.end, entry.chunk = end, chunk_id + 1


def region_geometry(regions, *, k3, draft_slots):
    draft = SimpleNamespace(shape=(4, 3, draft_slots * 3, 128, 1, 528),
                            shards=(SimpleNamespace(dtype=torch.uint8),))
    runner = SimpleNamespace(plan=SimpleNamespace(placement=SimpleNamespace(dp_size=4)),
                             runtime=SimpleNamespace(num_speculative_tokens=3 if k3 else 0),
                             resources=SimpleNamespace(dspark_cache=SimpleNamespace(window_cache=draft)))
    extension = V41Extension(settings=WorkerSettings("boot", "host", "fabric_v2", 8, 2), runner=runner)
    extension.region_specs = regions
    assert (DSPARK_DRAFT_WINDOW in extension.exportable_cache_fields) == k3
    result = extension.geometry()
    extension.transfer.close()
    return result


@pytest.mark.parametrize("role,source", (
    ("prefill", "ddr"), ("decode", "ddr"), ("prefill", "ssd"), ("decode", "ssd"),
    ("prefill", "read_error"), ("prefill", "immediate_error"), ("decode", "read_error"), ("decode", "full"),
    ("prefill", "cancel"), ("decode", "cancel"),
))
def test_v41_pd_waits_for_complete_history(role, source, monkeypatch):
    from pypto_serving.pd.scheduler import PrefillScheduler
    from pypto_serving.serving.sched.scheduler import Request, SchedulerConfig
    from tests.unit.pd.test_service import warm
    from tests.unit.serving.memory.test_cache_offload import Backend, attach, evict, until

    async def run():
        length = 641
        tokens = tuple(range(length))
        adapter = V41Adapter()
        groups, regions = geometry(2)
        geom = tuple(region.geometry for region in regions.values())
        cache = KvCacheManager(enable_prefix_cache=True)
        cache.init_groups(tuple(replace(group, num_blocks=group.max_blocks_per_seq * 2) for group in groups),
                          max_batch_size=8)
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
        config = SimpleNamespace(prefill=(0,), decode=(0,), capacity=8, provider="fabric_v2")
        core = SimpleNamespace(kv_cache_manager=cache, is_ready=lambda: True,
                               config=SimpleNamespace(max_num_running_reqs=1 if source == "full" else 8),
                               scheduler=SimpleNamespace(requests={}))
        service = Service(config, SimpleNamespace(node_id="d"), "decode", adapter, core, None)
        topology = Topology.for_tp(4, 1)
        peer, service.node = (Node(name, role, name, adapter.contract("m", geom), name + "-reg",
                                  topology, "fabric_v2", True)
                              for name, role in (("p", "prefill"), ("d", "decode")))
        service.state_slot_capacity = adapter.state_slot_capacity(geom)
        entry = service.register_http(Binding.create(peer, service.node, {}), {})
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
            other = service.register_http(Binding.create(peer, service.node, {}), {})
            other.continuation = Continuation((3000, 3001), {"max_new_tokens": 3}, None, None)
            await service._reserve_decode(other, 2, 3)
        finish_loads()
        if source == "full":
            with pytest.raises(CapacityExhausted):
                await reserve
            assert entry.reservation is None
            await service.abort(other, stopped=True)
        elif source == "cancel":
            with pytest.raises(ValueError, match="cancelled"):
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


def test_v41_k3_import_initializes_the_destination_slot_before_decode():
    ledger = RequestLedger(max_requests=2, max_seq_len=2048, partitions=4, sliding_groups=("window",))
    pages = {"window": (1, 2, 3), "c2a": tuple(range(9)), "c1a": tuple(range(9))}
    plan = SimpleNamespace(placement=SimpleNamespace(dp_size=4, ep_size=4), layers=())
    bindings = SimpleNamespace(require=Mock(), cache_groups=tuple(SimpleNamespace(name=name) for name in pages))
    runtime = SimpleNamespace(num_speculative_tokens=3, chip_runtime="host_build_graph")
    runner = V41ModelRunner(plan, bindings, device_ids=range(4), runtime=runtime)
    runner.ledger = ledger
    runner._reset_request = Mock()
    resources = V41ResidentResources.__new__(V41ResidentResources)
    state = DSparkHostState(torch.zeros(4, 2), torch.zeros(4, 2), torch.zeros(4, 2, 4, dtype=torch.int32),
                            torch.zeros(4, 2, 16, dtype=torch.int32))
    engram = Mock()
    engram.engram_history_row.return_value = (1024, 1023, 1022)
    resources.engram_host = SimpleNamespace(host=engram)
    resources.dspark_programs = {"decode": object()}
    resources.dspark_host_resources = SimpleNamespace(state=state)
    resources.dspark_buffers = None
    runner.resources = resources
    extension = V41Extension(settings=WorkerSettings("boot", "host", "fabric_v2", 8, 2, role="decode"),
                             runner=runner)
    services = Services((extension,), None)
    assert not services.is_host_only_command("reserve_state")
    ledger.reserve_import("other", 3, 128)
    reservation = extension.handle("reserve_state", dict(request="r", partition=3, prompt_len=1025))
    assert reservation == {"compressor": 1}
    with pytest.raises(ValueError, match="completed prefill"):
        runner._dspark_decode_owner(ledger, "r")
    tokens = tuple(range(1025))
    extension.handle("commit_state", dict(request="r", tokens=tokens, pages=pages, hit=1024, first_token=104))
    owner = runner._dspark_decode_owner(ledger, "r")
    assert (owner.partition, owner.slot, owner.length, owner.anchor_token) == (3, 1, 1025, 104)
    assert state.tokens[3, 1, 0].item() == 104
    assert not state.tokens[3, 0].any()
    assert engram.mock_calls == [call.seed_continuation("r", tokens), call.engram_history_row("r", 1025)]
    extension.transfer.close()


@pytest.mark.parametrize("length,hit", ((127, 0), (128, 128), (129, 128), (1025, 1024)))
def test_v41_import_keeps_slot_and_continues_at_first_generated_token(length, hit):
    ledger = RequestLedger(max_requests=2, max_seq_len=2048, partitions=4, sliding_groups=("window",))
    owner = ledger.reserve_import("r", 3, length)
    history = tuple(range(length // 128 + 1))
    pages = {"window": (1, 2, 3), "c2a": history, "c1a": history}
    args = ("r", 3, length, 104, pages)
    with pytest.raises(ValueError, match="completed prefill"):
        ledger.begin_decode((args,))
    with pytest.raises(ValueError, match="pending imported"):
        ledger.begin_prefill((("r", 3, 0, (10,), length, pages),))
    for invalid in (True, -128, 1, 2048):
        with pytest.raises(ValueError, match="invalid imported"):
            ledger.commit_import("r", tuple(range(length)), pages, invalid)
    ledger.commit_import("r", tuple(range(length)), pages, hit)
    step = ledger.begin_decode((args,))
    assert step.positions == (length,) and step.token_ids == (104,)
    assert step.requests[0].state_slot == owner.slot
    ledger.commit(step)
    reset = Mock()
    ledger.release(("r",), reset)
    reset.assert_called_once_with("r", owner)
    next_owner = ledger.reserve_import("next", 3, 129)
    assert next_owner.slot == owner.slot and next_owner.generation > owner.generation


def test_engram_imported_tail_matches_a_local_history():
    engram = HostEngram.__new__(HostEngram)
    engram.history, engram.raw_history, engram.history_offsets = {}, {}, {}
    engram.layout = SimpleNamespace(max_ngram_size=4)
    engram.token_map = torch.arange(32, 0, -1)
    engram.pad_id = 0
    engram.multipliers = torch.tensor([[1, 3, 5, 7]])
    engram.primes = torch.tensor([[[11, 13], [17, 19], [23, 29]]])
    engram.offsets = torch.zeros((1, 1, 6), dtype=torch.int64)
    prompt = (2, 5, 7, 1, 8, 3, 9, 2)
    engram.hash_ids(prompt, request_id="local")
    engram.seed_continuation("pd", prompt)
    assert engram.history["pd"].numel() == 3
    assert engram.engram_history_row("pd", len(prompt)) == list(reversed(prompt[-3:]))
    assert torch.equal(engram.hash_ids((21, 11), len(prompt), request_id="local"),
                       engram.hash_ids((21, 11), len(prompt), request_id="pd"))


def test_fabric_sender_pids_are_consistent_per_rank():
    regions = (Region("p", 0, "kv", 512, {"data_pid": 100}),
               Region("p", 1, "kv", 512, {"data_pid": 200}))
    assert source_data_pids(regions) == (100, 200)
    with pytest.raises(ValueError, match="inconsistent"):
        source_data_pids((*regions, Region("p", 1, "state", 512, {"data_pid": 300})))


def test_fabric_channel_gates_after_an_unknown_reply():
    parent, peer = Pipe()
    with parent, peer:
        channel = FabricChannel(parent, 0, "Fabric")
        peer.send((None, "invalid range", False))
        with pytest.raises(TransferError, match="invalid range") as error:
            channel.call("write")
        assert not error.value.uncertain and peer.recv() == ("write", {})
        with pytest.raises(TransferError, match="timed out") as error:
            channel.call("write")
        assert error.value.uncertain and peer.recv() == ("write", {})
        with pytest.raises(TransferError, match="gated"):
            channel.call("stop")
        assert not peer.poll()


@pytest.mark.parametrize("allocate", [False, True], ids=["import", "allocate"])
@pytest.mark.parametrize("incomplete", [False, True], ids=["retired", "incomplete"])
def test_fabric_initialization_failure_retains_unconfirmed_mapping(monkeypatch, allocate, incomplete):
    native = NativeFabric.__new__(NativeFabric)
    native.descriptor_size, native.failed_mapping = 8, None

    def fail(*args):
        if incomplete:
            ct.cast(args[-1], ct.POINTER(ct.c_void_p))[0] = 123
        return 17

    native.allocate = native.map = Mock(side_effect=fail)
    monkeypatch.setattr(a5_fabric, "NativeFabric", lambda: native)
    attempt = FabricOwner().allocate if allocate else native.import_region
    value = 64 if allocate else bytes(8)
    with pytest.raises(TransferError, match="returned 17") as error:
        attempt(value)
    assert error.value.uncertain == incomplete
    if incomplete:
        assert native.failed_mapping.value == 123
        with pytest.raises(TransferError, match="rollback is unconfirmed"):
            attempt(value)
        native.map.assert_called_once()
    else:
        assert native.failed_mapping is None


def test_fabric_owner_shutdown_is_idempotent():
    owner = A5Owner(SimpleNamespace(handoff_timeout=1), 0, 0)
    owner.started = True
    owner.channel.call = Mock()
    owner.close(startup_failed=True)
    owner.close()
    owner.channel.call.assert_called_once_with("stop")


@pytest.mark.parametrize("status", [0, 17])
def test_fabric_store_targets_selected_rank_and_keeps_unknown_mapping(status):
    store = FabricStore.__new__(FabricStore)
    store.rank, store.device = 0, 5
    store.native = Mock()
    store.native.import_region.return_value = (8192, 512, "destination")
    store.native.copy.return_value = status
    store.regions = {"kv": Region("p", 0, "kv", 256, {"fabric": b"p0", "offset": 32})}
    store.local = {b"p0": (4096, 512, "source")}
    store.remote = {}
    store.target_maps = {}
    store.install((Region("d", 0, "kv", 256, {"fabric": b"d0", "offset": 0}),
                   Region("d", 1, "kv", 256, {"fabric": b"d1", "offset": 64})))
    copy = Copy("kv", 0, 1, 32, 0, 64)
    for invalid in (Copy("kv", 1, 1, 0, 0, 64), Copy("kv", 0, 1, 0, 224, 64)):
        with pytest.raises(ValueError):
            store.write("d", (invalid,))
        store.native.copy.assert_not_called()
    store.native.close.reset_mock()
    if status:
        with pytest.raises(TransferError, match="returned 17") as error:
            store.write("d", (copy, copy))
        assert error.value.uncertain and store.target_maps[b"d1"][2] == "destination"
        with pytest.raises(TransferError, match="still holds target mappings"):
            store.release()
        store.native.close.assert_not_called()
    else:
        assert store.write("d", (copy, copy))["executor_device"] == 5
        store.native.close.assert_called_once()
    store.native.import_region.assert_called_once_with(b"d1")
    ranges, count = store.native.copy.call_args.args
    assert count == 2
    assert [(r.source, r.destination, r.length) for r in ranges] == [(4160, 8256, 64)] * 2


@pytest.mark.parametrize("status", [0, 17])
def test_fabric_acl_context_finalizes_after_imports_or_startup_failure(monkeypatch, status):
    runtime = Mock()
    runtime.aclInit.return_value = runtime.aclFinalize.return_value = 0
    runtime.aclrtSetDevice.return_value = status

    def pid(out):
        ct.cast(out, ct.POINTER(ct.c_int32))[0] = 137
        return 0

    runtime.aclrtDeviceGetBareTgid.side_effect = pid
    monkeypatch.setattr(a5_fabric.ct, "CDLL", lambda _: runtime)
    monkeypatch.setattr(a5_fabric, "NativeFabric", lambda: runtime.fabric)
    if status:
        with pytest.raises(TransferError, match="set Fabric device"):
            FabricStore(0, 5)
        assert [call[0] for call in runtime.mock_calls] == ["aclInit", "aclrtSetDevice", "aclFinalize"]
    else:
        runtime.fabric.require_clean_rollback.return_value = None
        store = FabricStore(0, 5)
        assert store.pid == 137
        store.stop()
        assert [call[0] for call in runtime.mock_calls][-2:] == ["fabric.close", "aclFinalize"]
