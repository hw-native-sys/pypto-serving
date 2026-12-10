# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Essential PD transfer, Prefix and lease safety using existing cache fixtures."""

import asyncio
import math
import socket
import threading
from concurrent.futures import Future
from contextlib import asynccontextmanager
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec, RuntimeConfig
from pypto_serving.serving.engine.async_engine import EngineConfig
from pypto_serving.pd.maintenance import TransferGate
from pypto_serving.pd.worker import Progress, ProgressServer, WorkerRuntime, WorkerSettings
from pypto_serving.pd.adapter import CACHE_COMPONENTS, COMPONENTS, DeepSeekDSpark
from pypto_serving.pd.config import Config, Endpoint
from pypto_serving.pd.integration import Application, Chunk
from pypto_serving.pd.planner import Geometry, plan_chunk, rank_mapping
from pypto_serving.pd.protocol import (
    DECODE_RESERVATION, Binding, CapacityExhausted, Component, Completion, Continuation, Contract,
    Copy, Node, NodeUnavailable, Placement, Plan, RequestCancelled, Topology, digest,
)
from pypto_serving.pd.service import PrefillReplay, Service
from pypto_serving.pd.transfer import Mooncake, Region, SubmitRejected, TransferError
from pypto_serving.serving.engine.async_engine import ReplicaEngineCore
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from tests.unit.serving.test_grouped_prefix_cache import GEOMETRY


@pytest.mark.parametrize(("draft_tokens", "accepted"), [(1, False), (2, False), (5, True), (7, True)])
def test_pd_decode_validates_draft_tokens_before_startup(monkeypatch, draft_tokens, accepted):
    socketpair = Mock(side_effect=RuntimeError("socket setup reached"))
    monkeypatch.setattr("pypto_serving.pd.integration.socket", SimpleNamespace(socketpair=socketpair))
    engine_config = SimpleNamespace(
        executor_cls="PyptoDeepSeekV4DSparkExecutor",
        runtime_config=SimpleNamespace(num_speculative_tokens=draft_tokens),
    )
    error = RuntimeError if accepted else ValueError
    message = "socket setup reached" if accepted else f"PD Decode requires DSpark K5 or K7, got K{draft_tokens}"
    with pytest.raises(error, match=message):
        Application(engine_config, SimpleNamespace(provider="mooncake"), "decode", None, None, None)
    assert socketpair.called is accepted


def cache(length, partitions=1, enabled=True, ori_blocks=9, slots=4, state_pages=None):
    state_pages = state_pages or {}
    groups = tuple(KVCacheGroupSpec(name, (0,), KVCacheSpec(page, page // ratio, ratio),
        ori_blocks if name == "ori" else (math.ceil((length + 512) / page) if window is None else state_pages.get(name, blocks)),
        num_blocks=max(slots * state_pages.get(name, blocks) if window is not None else slots * math.ceil((length + 512) / page), 32)
        if name != "ori" else slots * ori_blocks,
        num_partitions=partitions, sliding_window=window)
        for name, page, ratio, blocks, window in GEOMETRY)
    result = KvCacheManager(enable_prefix_cache=enabled)
    result.init_groups(groups, max_batch_size=2)
    return result

def geometries(cache):
    groups = {g.name: g for g in cache.group_specs}
    return tuple(Geometry(c.name, (0,), cache.group_num_blocks(c.group) + 4,
        groups[c.group].spec.storage_block_size, 64, "uint8") for c in CACHE_COMPONENTS) + (
            Geometry("bootstrap_hidden", (0,), 64, 128, 64, "uint8"),)


def warm(cache, tokens, length, partition=0, group_names=None):
    if length:
        cache.ensure_group_blocks("warm", length, partition=partition)
        cache.cache_group_blocks("warm", cache.compute_group_block_hashes(tokens, group_names=group_names), length, {})
        cache.release_all_group_requests("warm")

def handoff(length, p_hit=0, d_hit=0, p_tp=4, d_tp=1, ori_blocks=9, enabled=True, compact=False):
    tokens = (1000000,) + tuple(range(1, length))
    names = ("hca_state", "csa_state", "csa_inner_state")
    p = cache(length, 16 // p_tp, enabled, ori_blocks, state_pages=dict(zip(names, (145, 517, 517))) if compact else None)
    d = cache(length, 16 // d_tp, enabled, ori_blocks, state_pages=dict(zip(names, (35, 77, 77))) if compact else None)
    warm(p, tokens, p_hit)
    warm(d, tokens, d_hit, group_names=("cmp_c128", "cmp_c4", "idx"))
    adapter = DeepSeekDSpark()
    pg, dg = geometries(p), geometries(d)
    nodes = tuple(Node(name, role, name + "-boot", adapter.contract("model", geometry), name + "-registry",
                       Topology.for_tp(16, tp)) for name, role, geometry, tp in
                  (("p", "prefill", pg, p_tp), ("d", "decode", dg, d_tp)))
    binding = Binding.create(*nodes, {})
    request = binding.request
    source_request = request + "-source"
    prefix = adapter.prefix_spec(tokens, d)
    reservation = d.reserve_group_cache(request, request, length + 512, prompt_token_count=length,
        prefix_block_hashes={k: [bytes.fromhex(h) for h in values] for k, values in prefix.hashes.items()},
        shareable_group_names=tuple(prefix.hashes))
    core = SimpleNamespace(kv_cache_manager=d, is_ready=lambda: True)
    config = SimpleNamespace(prefill=(0,), decode=(0,), capacity=4)
    destination = Service(config, SimpleNamespace(node_id="d"), "decode", adapter, core, None)
    from pypto_serving.pd.maintenance import TransferGate
    gate = TransferGate(4)
    async def permit(operation, payload):
        value = msgspec.msgpack.decode(payload)
        result = ({"admitted": gate.reserve(value["key"])} if operation == "reserve_write"
                  else gate.release(value["key"]))
        return msgspec.msgpack.encode(result)
    destination.progress = SimpleNamespace(call=permit)
    destination.node, destination.geometry = nodes[1], dg
    entry = destination.register_http(binding, {})
    entry.continuation = Continuation(tokens, {"max_new_tokens": 512}, None, None)
    entry.normalized_digest = digest(entry.continuation)
    entry.prefix, entry.reservation, entry.state_slots = prefix, reservation, {"bootstrap": 1}
    placement = Placement(request, reservation.prefix_hit_tokens, reservation.partition,
                          reservation.block_ids_by_group, entry.state_slots)
    hashes = p.compute_group_block_hashes(list(tokens))
    _, actual_p_hit, _ = p.acquire_group_prefix_blocks(source_request, hashes,
        max_cache_hit_tokens=p_hit, partition=0)
    assert actual_p_hit == p_hit
    plans = []
    for number, start in enumerate(range(p_hit, length, 128)):
        end = min(start + 128, length)
        tables = p.ensure_group_blocks(source_request, end, partition=0)
        chunk = Chunk(request, number, start, end, end == length, 7 if end == length else None,
                      {k: tuple(v) for k, v in tables.items()}, 0, {"bootstrap": 0})
        plan = plan_chunk(binding, chunk, placement, nodes[0].contract, p.group_specs, pg, dg, p_hit,
            rank_mapping(nodes[0].topology, nodes[1].topology, 0, reservation.partition), entry.normalized_digest,
            adapter.state_ranges(p.group_specs, end) if chunk.final else {})
        destination.validate_plan(entry, plan, pg, p_hit, nodes[0].topology)
        entry.chunk, entry.end = number + 1, end
        plans.append(plan)
    return SimpleNamespace(p=p, d=d, destination=destination, entry=entry, plans=plans, tokens=tokens,
                           source_geometry=pg, nodes=nodes, p_hit=p_hit, source_request=source_request)

@pytest.mark.parametrize("p_tp,d_tp,p_hit,d_hit", [(4, 4, 0, 8192), (4, 1, 8192, 4096)])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("length", [8205, 8320])
def test_suffix_handoff_preserves_shared_prefix_and_final_state(p_tp, d_tp, p_hit, d_hit, compact, length):
    case = handoff(length, p_hit, d_hit, p_tp, d_tp, compact=compact)
    final = case.plans[-1]
    assert final.valid_from == {"ori": max(0, (length - 1) // 128 * 128 - 128)}
    assert {"hca_state", "csa_state", "csa_inner_state", "bootstrap_hidden"} <= {c.component for c in final.copies}
    assert all(c.component != "ori" for plan in case.plans[:-1] for c in plan.copies)
    geometry = {g.name: g for g in geometries(case.d)}
    groups = {g.name: g for g in case.d.group_specs}
    components = {c.name: c for c in COMPONENTS}
    for plan in case.plans:
        Completion(digest(plan), plan.units).check(digest(plan), plan.units)
        for copy in plan.copies:
            group = components[copy.component].group
            if group.endswith("state"):
                source, target = case.p._group_pools[group], case.d._group_pools[group]
                a = tuple(source.local_block_id(block) if block is not None else -1
                          for block in source.request_blocks[case.source_request])
                b = case.entry.reservation.block_ids_by_group[group]
                page = groups[group].spec.token_capacity
                first = max(0, (length - 1) // 128 * 128 - groups[group].sliding_window) // page
                logical = {a[q % len(a)]: q for q in range(first, math.ceil(length / page))}
                sg = next(g for g in case.source_geometry if g.name == copy.component)
                dg = geometry[copy.component]
                for offset in range(0, copy.length, sg.page_bytes):
                    sp = (copy.source_offset + offset) // sg.page_bytes % sg.blocks
                    dp = (copy.destination_offset + offset) // dg.page_bytes % dg.blocks
                    assert dp == b[logical[sp] % len(b)]
            if group not in ("cmp_c128", "cmp_c4", "idx"):
                continue
            geo = geometry[copy.component]
            writable = set(case.entry.reservation.block_ids_by_group[group][d_hit // groups[group].spec.token_capacity:])
            assert all((copy.destination_offset + offset) // geo.page_bytes % geo.blocks in writable
                       for offset in range(0, copy.length, geo.page_bytes))
    with pytest.raises(ValueError):
        Completion(digest(final), final.units[:-1]).check(digest(final), final.units)


def test_owner_rejects_out_of_bounds_and_retains_unknown_registration():
    class Engine:
        fail = False
        def initialize(self, *args): return 0
        def get_rpc_port(self): return 1234
        def register_memory(self, *args): return 0
        def unregister_memory(self, *args): return 0
        def batch_transfer_sync_write(self, *args): return int(self.fail)
    engine = Engine()
    provider = Mooncake("host", lambda: engine)
    provider.register("local", 0, "kv", 4096, 1024)
    provider.install((Region("peer", 1, "kv", 1024, {"endpoint": "peer:1", "address": 8192}),))
    provider.write("peer", (Copy("kv", 0, 1, 0, 0, 64),))
    with pytest.raises(ValueError):
        provider.write("peer", (Copy("kv", 0, 1, 1000, 0, 64),))
    engine.fail = True
    with pytest.raises(TransferError) as error:
        provider.write("peer", (Copy("kv", 0, 1, 0, 0, 64),))
    assert error.value.uncertain
    with pytest.raises(TransferError):
        provider.release()
    assert provider.local


@pytest.mark.parametrize("location", ["", ", location='cpu'"])
def test_mooncake_preflight_requires_location_without_initializing(tmp_path, monkeypatch, location):
    package = tmp_path / "mooncake"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "engine.py").write_text(
        "class TransferEngine:\n"
        "    def __init__(self): raise AssertionError('unexpected initialization')\n"
        f"    def register_memory(self, address, extent{location}): raise AssertionError('unexpected registration')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    if location:
        Mooncake.check_available()
    else:
        with pytest.raises(ValueError, match="Mooncake #2191"):
            Mooncake.check_available()


def test_pd_unmap_retries_after_provider_disconnect(monkeypatch):
    from simpler import buffer_export
    from pypto_serving.pd import transfer

    engine, context, channel = Mock(), Mock(), Mock()
    first, second = (Mock(base=4096, descriptor=SimpleNamespace(nbytes=64)) for _ in range(2))
    second.close.side_effect = [RuntimeError("incomplete unmap"), None]
    calls = Mock()
    calls.attach_mock(engine.release, "disconnect")
    calls.attach_mock(first.close, "close_first")
    calls.attach_mock(second.close, "close_second")
    monkeypatch.setenv("MC_TRANSFER_TIMEOUT", "")
    monkeypatch.setattr(transfer, "configure_ports", Mock())
    monkeypatch.setattr(transfer, "configure_profiler", Mock())
    monkeypatch.setattr(transfer, "DeviceContext", Mock(return_value=context))
    monkeypatch.setattr(buffer_export, "BufferExport", SimpleNamespace)
    monkeypatch.setattr(buffer_export, "BufferMapping", Mock(side_effect=[first, second]))
    commands = [dict(operation="register", exported={"device_id": 0}, extent=64, name=name)
                for name in ("kv", "state")] + [dict(operation=op) for op in ("release", "stop")]
    monkeypatch.setattr(transfer, "_receive", Mock(side_effect=[
        dict(boot="boot", sequence=i, **cmd) for i, cmd in enumerate(commands, 1)]))
    send = Mock()
    monkeypatch.setattr(transfer, "_send", send)
    transfer._serve(channel, "boot", 0, 0, "host", "test", lambda *_: engine, None)
    assert [c[0] for c in calls.mock_calls] == ["disconnect", "close_first", "close_second", "close_second"]
    assert all("error" not in c.args[1] for c in send.call_args_list)
    context.close.assert_called_once()


def test_probe_failure_retires_all_unregistered_owners(monkeypatch):
    from pypto_serving.pd import transfer

    processes = [Mock(pid=100 + rank, exitcode=0) for rank in range(2)]
    processes[0].is_alive.return_value = False
    processes[1].is_alive.side_effect = [True, False]
    monkeypatch.setattr(transfer.multiprocessing, "get_context",
                        Mock(return_value=SimpleNamespace(Process=Mock(side_effect=processes))))
    probe = Mock(side_effect=[100, TransferError("probe unknown", uncertain=True)])
    monkeypatch.setattr(transfer.TransferWorker, "ready", probe)
    rpc = Mock(side_effect=AssertionError("startup rollback must not require an RPC"))
    monkeypatch.setattr(transfer.TransferWorker, "call", rpc)
    model = SimpleNamespace(ranks=2, worker=lambda: SimpleNamespace(dc=SimpleNamespace(device_ids=(0, 1))))
    runtime = WorkerRuntime(WorkerSettings("boot", "host", "mooncake", 2, 2), model)
    with pytest.raises(TransferError, match="probe unknown"):
        runtime.worker_ready()
    assert all(owner.process is None and owner.parent.fileno() == -1 for owner in runtime.owners)
    processes[0].terminate.assert_not_called()
    processes[1].terminate.assert_called_once()
    rpc.assert_not_called()
    runtime.close()


@pytest.mark.parametrize("uncertain", [False, True])
def test_fabric_registry_failure_retires_each_safe_rank(uncertain):
    model = Mock(ranks=2, tp=1)
    model.regions.return_value = {"kv": Mock(shards=(object(), object()))}
    runtime = WorkerRuntime(WorkerSettings("boot", "host", "fabric_v2", 2, 2), model)
    first, second = runtime.owners = (Mock(rank=0), Mock(rank=1))
    second.call.side_effect = TransferError("import failed", uncertain=uncertain)
    if uncertain:
        second.release.side_effect = TransferError("release unknown", uncertain=True)
    with runtime.pool, pytest.raises(TransferError, match="import failed"):
        runtime.prepare()
    assert runtime.registry is None and runtime.uncertain == uncertain
    first.close.assert_called_once()
    second.release.assert_called_once()
    assert second.close.call_count == int(not uncertain)


def test_fabric_stop_failure_does_not_strand_other_drained_ranks():
    runtime = WorkerRuntime(WorkerSettings("boot", "host", "fabric_v2", 2, 2), Mock(ranks=2))
    first, second = runtime.owners = (Mock(rank=0, retained={}), Mock(rank=1, retained={}))
    first.close.side_effect = TransferError("finalize failed", uncertain=True)
    with pytest.raises(TransferError, match="finalize failed"):
        runtime.close()
    second.close.assert_called_once_with()


def service():
    config = Config((Endpoint("p", 8111, "p"),), (Endpoint("d", 8112, "d"),), log_enabled=False)
    contract = Contract("test", "model", "layout", (Component("kv", "kv", "kv"),))
    p, d = (Node(name, role, "boot-" + name, contract, "registry-" + name, Topology.for_tp(1, 1))
            for name, role in (("p", "prefill"), ("d", "decode")))
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.init_groups((KVCacheGroupSpec("kv", (0,), KVCacheSpec(32, 64), 32, num_blocks=64),), max_batch_size=2)
    core = SimpleNamespace(kv_cache_manager=cache, scheduler=SimpleNamespace(requests={}), is_ready=lambda: True)
    result = Service(config, config.endpoint("decode"), "decode", None, core, None)
    result.node = d
    result.state_slot_capacity = 64
    return result, p, d


@pytest.mark.parametrize("uncertain", (False, True))
def test_start_failure_stops_engine_only_after_worker_release(uncertain):
    decoder, _, _ = service()
    release = TransferError("release unknown", uncertain=True) if uncertain else None
    decoder.worker = AsyncMock(side_effect=[RuntimeError("registry failed"), release])
    app = Application.__new__(Application)
    app.config, app.service, app.boot = decoder.config, decoder, "boot"
    app.channel = app.progress = None
    app.core = SimpleNamespace(config=EngineConfig(model_id="model", runtime_config=RuntimeConfig()))
    app.engine, app.server = AsyncMock(), AsyncMock()
    with pytest.raises(RuntimeError, match="registry failed"):
        asyncio.run(app.start())
    assert [args.args for args in decoder.worker.await_args_list] == [("registry",), ("release",)]
    assert app.engine.stop.await_count == int(not uncertain)


@pytest.mark.parametrize("cancelled", [False, True])
def test_prefill_handshake_is_bounded(monkeypatch, cancelled):
    async def run():
        s, p, d = service()
        s.config = replace(s.config, handoff_timeout=60 if cancelled else .02)
        s.node, s.role, s.adapter = p, "prefill", Mock()
        reader = asyncio.StreamReader()
        sent = asyncio.Event()
        writer = Mock(drain=AsyncMock(side_effect=sent.set))
        monkeypatch.setattr(asyncio, "open_connection", AsyncMock(return_value=(reader, writer)))
        entry = s.register_http(Binding.create(p, d, {}), {})
        entry.task = asyncio.create_task(s.prefill(entry, Continuation((1,), {}, None, None), d))
        try:
            if cancelled:
                await asyncio.wait_for(sent.wait(), 2)
                await s.abort(entry)
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(entry.task), 2)
            else:
                with pytest.raises(asyncio.TimeoutError):
                    await entry.task
            assert entry.continuation is None and not s.pins.active
        finally:
            await s.peers.close()
        writer.transport.abort.assert_called_once()
    asyncio.run(run())


@pytest.mark.parametrize("stage", ("decode_begin", "prefill_first_chunk"))
def test_prefill_restore_wait_uses_handoff_deadline(monkeypatch, stage):
    async def run():
        s, p, d = service()
        s.node, s.role, s.adapter = p, "prefill", Mock()
        s.config = replace(s.config, handoff_timeout=.02)
        entry = s.register_http(Binding.create(p, d, {}), {})
        stopped = asyncio.Event()
        operations = []

        async def rpc(operation, payload):
            operations.append(operation)
            if operation == "begin":
                if stage == "decode_begin":
                    await asyncio.Event().wait()
                return msgspec.to_builtins(Placement(entry.binding.request, 0, 0, {}, {}))
            assert operation == "abort" and payload["stopped"]
            return {}

        @asynccontextmanager
        async def use(*args):
            session_done = asyncio.get_running_loop().create_future()
            try:
                yield SimpleNamespace(call=rpc, geometry=(), task=session_done)
            finally:
                session_done.cancel()

        async def restore(*args, **kwargs):
            await stopped.wait()
            yield None

        monkeypatch.setattr(s.peers, "use", use)
        s.core.add_request = Mock(side_effect=restore)
        s.core.abort_request = AsyncMock(side_effect=lambda _: stopped.set())
        expected = asyncio.TimeoutError if stage == "decode_begin" else TimeoutError
        with pytest.raises(expected, match="confirmed chunk" if stage == "prefill_first_chunk" else None):
            await s.prefill(entry, Continuation((1,), {"max_new_tokens": 2}, None, None), d)
        assert operations == ["begin", "abort"]
        assert s.core.add_request.call_count == (stage == "prefill_first_chunk")
        assert stopped.is_set() and not s.pins.active and not s.requests

    asyncio.run(run())


@pytest.mark.parametrize("provider", ("mooncake", "fabric_v2"))
def test_explicit_abort_survives_control_and_http_without_poisoning_the_session(provider):
    from pypto_serving.pd.integration import Server

    async def run():
        receiver, p, d = service()
        sender = service()[0]
        receiver.config = sender.config = replace(receiver.config, provider=provider)
        registry = msgspec.msgpack.decode(msgspec.msgpack.encode(dict(geometry=[], topology=p.topology)))
        receiver.registry = sender.registry = registry
        sender.node = msgspec.structs.replace(p, registry=digest(registry), provider=provider)
        receiver.node = msgspec.structs.replace(d, registry=digest(registry), provider=provider)
        receiver.control = AsyncMock(side_effect=[RequestCancelled("abort"), NodeUnavailable("gated"), {}])
        receiver.worker, sender.worker = AsyncMock(), AsyncMock()
        async with await asyncio.start_server(receiver._accept, "127.0.0.1", 0) as server:
            endpoint = replace(sender.config.decode[0], host="127.0.0.1", control_port=server.sockets[0].getsockname()[1])
            sender.config = replace(sender.config, decode=(endpoint,))
            session = await sender.connect(receiver.node)
            try:
                with pytest.raises(RequestCancelled) as aborted:
                    await session.call("begin", {})
                response = await Server.cancelled(None, aborted.value)
                assert response.status_code == 499 and msgspec.json.decode(response.body)["code"] == "request_cancelled"
                with pytest.raises(NodeUnavailable):
                    await session.call("begin", {})
                assert await session.call("begin", {}) == {}
            finally:
                await session.close()
        if provider == "fabric_v2":
            receiver.worker.assert_awaited_once_with("install", dict(node_id=p.node_id, registry=registry))
        else:
            receiver.worker.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["reserved", "confirmed", "writing"])
def test_disconnect_retires_only_its_incomplete_handoffs(stage):
    async def run():
        s, p, d = service()
        closed = asyncio.Event()
        entry, completed, other = (s.register_http(Binding.create(p, d, {}), {}) for _ in range(3))
        entry.control_closed = completed.control_closed = closed
        completed.source_done.set()
        other.control_closed = asyncio.Event()
        request = entry.binding.request
        entry.response_closed = True
        entry.reservation = s.cache.reserve_group_cache(request, request, 256, prompt_token_count=128)
        entry.state_task = asyncio.create_task(asyncio.sleep(0))
        s.worker = AsyncMock()
        if stage != "reserved":
            s.cache.authorize_group_cache_write(request)
        if stage == "writing":
            entry.pending = Plan(entry.binding, "continuation", 0, 0, 128, True,
                                 ((0, 0),), (Copy("kv", 0, 0, 0, 0, 64),), ())
            entry.transfer_permit = "in:" + digest(entry.pending)
        closed.set()
        await s._retire_disconnected(closed)
        assert s.is_ready() and completed.error is None and other.error is None
        assert entry.cancelled and entry.error.uncertain == (stage == "writing")
        lease = s.cache.group_cache_reservation(request)
        if stage == "writing":
            assert lease.state.value == "QUARANTINED" and not entry.worker_release_ack.is_set()
            s.worker.assert_not_awaited()
            spare = s.cache.reserve_group_cache(other.binding.request, other.binding.request, 256)
            assert set(spare.writable_block_ids_by_group["kv"]).isdisjoint(lease.writable_block_ids_by_group["kv"])
            await s.abort(entry, stopped=True)
        assert s.cache.group_cache_reservation(request) is None and request not in s.requests
        assert [call.args[0] for call in s.worker.await_args_list] == (
            ["release_write", "discard_state"] if stage == "writing" else ["discard_state"])
    asyncio.run(run())


@pytest.mark.parametrize("completed", [False, True])
def test_probe_keeps_decode_permit_until_confirmed(monkeypatch, completed):
    async def run():
        s, p, _ = service()
        registry = msgspec.to_builtins(dict(geometry=(), topology=p.topology))
        p = msgspec.structs.replace(p, registry=digest(registry))
        key = "a" * 64
        frames = [dict(node=msgspec.to_builtins(p), registry=registry, link_only=True),
                  dict(id=1, op="link_begin", payload={"plan_digest": key})]
        if completed:
            frames.append(dict(id=2, op="link_end", payload={"plan_digest": key}))
        async def receive(_):
            await asyncio.sleep(0)
            if not frames:
                raise EOFError
            return frames.pop(0)
        monkeypatch.setattr("pypto_serving.pd.service.receive", receive)
        monkeypatch.setattr("pypto_serving.pd.service.send", AsyncMock())
        s.worker = AsyncMock(return_value={"admitted": True})
        writer = Mock(wait_closed=AsyncMock())
        await s._accept(None, writer)
        assert s.link_probe == (None if completed else (p.key, key))
        assert [call.args for call in s.worker.await_args_list] == (
            [("reserve_write", {"key": "in:" + key}), ("release_write", {"key": "in:" + key})]
            if completed else [("reserve_write", {"key": "in:" + key})])
        if not completed:
            with pytest.raises(RuntimeError, match="active/uncertain"):
                await s.close()
            frames.extend([dict(node=msgspec.to_builtins(p), registry=registry, link_only=True),
                           dict(id=1, op="link_end", payload={"plan_digest": key})])
            await s._accept(None, Mock(wait_closed=AsyncMock()))
            assert s.link_probe is None
            s.worker.assert_awaited_with("release_write", {"key": "in:" + key})
    asyncio.run(run())


@pytest.mark.parametrize("unknown", [False, True])
def test_probe_stop_survives_a_lost_control_connection(unknown):
    async def run():
        destination, p, d = service()
        destination.worker = AsyncMock(return_value={"admitted": True})
        adapter = SimpleNamespace(mapping=lambda *_: ((0, 0),))
        observer = SimpleNamespace(wait=AsyncMock(side_effect=lambda job: Completion(job, ())))
        if unknown:
            observer.wait.side_effect = TransferError("probe completion unknown", uncertain=True)
        source = Service(destination.config, destination.config.endpoint("prefill"), "prefill",
                         adapter, destination.core, observer)
        source.node = p
        source.worker = AsyncMock(side_effect=lambda op, payload: (
            digest(payload) if op == "submit" else {"admitted": True}))
        closed = asyncio.Event()

        async def control(operation, payload):
            return await destination._control_link_probe(p, operation, payload, closed)

        async def lose_stop(operation, payload):
            if operation == "link_end":
                raise ConnectionError("lost probe stop")
            return await control(operation, payload)

        sessions = [SimpleNamespace(call=call, close=AsyncMock()) for call in (lose_stop, control, control)]
        source.connect = AsyncMock(side_effect=sessions)
        if unknown:
            with pytest.raises(TransferError, match="probe completion unknown"):
                await source.verify_link(p.key, d)
            assert source.gated and not source.probe_stops and destination.link_probe is not None
            return
        with pytest.raises(ConnectionError, match="lost probe stop"):
            await source.verify_link(p.key, d)
        identity, plan_digest = source.probe_stops[d.node_id]
        assert identity == d.key and destination.link_probe == (p.key, plan_digest)
        await destination._control_link_probe(msgspec.structs.replace(p, boot="other"),
                                              "link_end", {"plan_digest": plan_digest}, closed)
        assert destination.link_probe == (p.key, plan_digest)
        await source.verify_link(p.key, d)
        assert source.connect.await_args_list[1].kwargs == {"link_only": True, "install": False}
        assert observer.wait.await_count == 2 and not source.probe_stops and destination.link_probe is None
    asyncio.run(run())


def test_full_progress_lane_admits_write_retirement():
    async def run():
        progress = Progress(None, 1, 1)
        progress._exchange = Mock(return_value=b"ok")
        async with progress.lock:
            busy = asyncio.create_task(progress.call("reserve_write", b""))
            await asyncio.sleep(0)
            assert progress.calls == 1
            with pytest.raises(TransferError, match="capacity"):
                await progress.call("reserve_write", b"")
            release = asyncio.create_task(progress.call("release_write", b""))
            await asyncio.sleep(0)
            assert not release.done()
        assert await asyncio.gather(busy, release) == [b"ok", b"ok"]
    asyncio.run(run())


@pytest.mark.parametrize("stage", ["uncertain", "probe", "committing", "ready", "generating"])
def test_pd_rejected_stop_preserves_active_decode(stage):
    async def run():
        app = Application.__new__(Application)
        app.channel = None
        app.progress = SimpleNamespace(close=AsyncMock())
        app.engine_started, app.engine_start_failed = True, False
        app.service, p, d = service()
        app.service.worker = AsyncMock()
        app.server = SimpleNamespace(close_inputs=AsyncMock())
        app.engine = SimpleNamespace(stop=AsyncMock())
        app.core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        app.core._running, app.core._loop_task = True, None
        tiering = app.core._cache_tiering = SimpleNamespace(close=AsyncMock())
        if stage == "uncertain":
            app.service.gated = True
        elif stage == "probe":
            app.service.link_probe = (p.key, "a" * 64)
        else:
            entry = app.service.register_http(Binding.create(p, d, {}), {})
            entry.completing = stage == "committing"
            if not entry.completing:
                entry.source_done.set()
            entry.admitted = stage == "generating"
        with pytest.raises(RuntimeError, match="active/uncertain handoffs"):
            await app.stop()
        app.engine.stop.assert_not_awaited()
        if stage in ("uncertain", "probe"):
            tiering.close.assert_awaited_once()
        if stage == "uncertain":
            app.progress.close.assert_awaited_once()
        else:
            app.progress.close.assert_not_awaited()
            if stage == "probe":
                await app.service._control_link_probe(p, "link_end", {"plan_digest": "a" * 64}, asyncio.Event())
            else:
                assert app.core._running
                tiering.close.assert_not_awaited()
                app.service.finish(entry)
            assert app.service.closing
            await app.stop()
            app.engine.stop.assert_awaited_once()
            app.progress.close.assert_awaited_once()
    asyncio.run(run())


def test_active_handoff_capacity_uses_the_retryable_error():
    s, p, d = service()
    s.config = replace(s.config, capacity=1)
    s.entry(Binding.create(p, d, {}), create=True)
    with pytest.raises(CapacityExhausted) as error:
        s.entry(Binding.create(p, d, {}), create=True)
    assert error.value.stage == DECODE_RESERVATION
    assert len(s.requests) == 1


@pytest.mark.parametrize("worker_full", [False, True])
def test_decode_placement_skips_a_full_drafter_group(worker_full):
    async def run():
        node, p, d = service()
        tokens = tuple(range(1025))
        node.cache = node.core.kv_cache_manager = cache(len(tokens), partitions=2, slots=2)
        node.core.config = SimpleNamespace(max_num_running_reqs=4, runtime_config=SimpleNamespace(max_seq_len=4096))
        node.adapter, node.state_slot_capacity = DeepSeekDSpark(), 1
        for partition, hit in enumerate((896, 384)):
            warm(node.cache, tokens, hit, partition, ("cmp_c128", "cmp_c4", "idx"))

        attempts = []
        async def worker(operation, payload):
            if operation == "reserve_state":
                partition = payload["partition"]
                attempts.append(partition)
                assert not node.cache.group_cache_reservation(payload["request"]).write_authorized
                return {"capacity_exhausted": True} if worker_full and partition == 0 else {"bootstrap": 0}
        node.worker = worker

        entries = []
        continuation = msgspec.to_builtins(Continuation(tokens, {"max_new_tokens": 32}, None, None))
        async def reserve():
            entry = node.register_http(Binding.create(p, d, {}), {})
            entries.append(entry)
            return await node.control(p, (), "begin", dict(binding=msgspec.to_builtins(entry.binding),
                                                          continuation=continuation))

        if not worker_full:
            assert (await reserve()).partition == 0
        placement = await reserve()
        assert (placement.partition, placement.hit) == (1, 384)
        assert attempts == [0, 1]
        for entry in entries:
            entry.response_closed = True
            await node.abort(entry, stopped=True)
            assert node.cache.group_cache_reservation(entry.binding.request) is None
        assert not node.requests
    asyncio.run(run())


def test_status_reads_current_lease_without_changing_cache():
    s, p, d = service()
    binding = Binding.create(p, d, {})
    entry = s.register_http(binding, {})
    initial = s.cache.reserve_group_cache(binding.request, binding.request, 256, prompt_token_count=128)
    entry.reservation = initial
    s.cache.authorize_group_cache_write(binding.request)
    s.cache.commit_group_cache(binding.request)
    current = s.cache.group_cache_reservation(binding.request)
    references = tuple(b.ref_cnt for pool in s.cache._group_pools.values() for b in pool.blocks)
    assert s.status(binding.request)["reservation"]["state"] == "READY"
    assert initial.state.value == "CONSTRUCTING" and s.cache.group_cache_reservation(binding.request) is current
    assert references == tuple(b.ref_cnt for pool in s.cache._group_pools.values() for b in pool.blocks)
    assert s.status("missing")["reservation"] == {"present": False, "state": None}


@pytest.mark.parametrize("retirement", ["stop", "late_completion", "completion_race", "expiry"])
def test_unknown_quarantine_reclaims_at_the_tail(retirement, monkeypatch):
    if retirement in ("completion_race", "expiry"):
        monkeypatch.setattr("pypto_serving.pd.service.QUARANTINE_RECLAIM_SECONDS", 0)

    async def run():
        s, p, d = service()
        cancelled = Binding.create(p, d, {})
        await s.cancel_binding(cancelled)
        with pytest.raises(ValueError, match="terminal"):
            s.register_http(cancelled, {})
        binding = Binding.create(p, d, {})
        entry = s.register_http(binding, {})
        entry.response_closed = retirement != "expiry"
        entry.state_task = asyncio.create_task(asyncio.sleep(0))
        s.worker = AsyncMock()
        entry.reservation = s.cache.reserve_group_cache(binding.request, binding.request, 256, prompt_token_count=128)
        s.cache.authorize_group_cache_write(binding.request)
        entry.pending = Plan(binding, "continuation", 0, 0, 64, False, ((0, 0),),
                             (Copy("kv", 0, 0, 0, 0, 64),), ((0, "kv"),))
        entry.pending_digest = digest(entry.pending)
        permit = entry.transfer_permit = "in:" + entry.pending_digest
        completion = dict(binding=msgspec.to_builtins(binding),
                          completion=msgspec.to_builtins(Completion(entry.pending_digest, entry.pending.units)))
        pool = s.cache._group_pools["kv"]
        queue = pool.free_queues[0]
        first_free = queue.head
        s.fail(entry, TransferError("native result unknown", uncertain=True))
        timer = entry.quarantine_task
        s.fail(entry, TransferError("duplicate unknown", uncertain=True))
        assert entry.quarantine_task is timer
        s.fail(entry, RequestCancelled("late cancellation"))
        await s.abort(entry)
        status = s.status(binding.request)
        assert status["reservation"]["state"] == "QUARANTINED" and status["handoff"]["uncertain"]
        assert not status["execution"]["source_stop_confirmed"] and status["handoff"]["confirmed_end"] == 0
        with pytest.raises(RuntimeError, match="native writer"):
            s.cache.release_group_cache(binding.request)
        if retirement == "stop":
            await s.control(p, (), "abort", {"binding": msgspec.to_builtins(binding), "stopped": True})
        if retirement in ("late_completion", "completion_race"):
            if retirement == "completion_race":
                async def worker(operation, _):
                    if operation == "release_write":
                        # The expiry task runs before the permit-release reply.
                        await asyncio.wait_for(timer, 1)
                s.worker.side_effect = worker
            await s.control(p, (), "complete", completion)
        await asyncio.wait_for(timer, 1)
        assert s.status(binding.request)["reservation"] == {"present": False, "state": None}
        assert binding.request in s.terminal and not s.requests
        assert entry.source_done.is_set() == (retirement != "expiry")
        assert queue.head is first_free
        block = queue.tail
        for block_id in reversed(entry.reservation.writable_block_ids_by_group["kv"]):
            assert block.block_id == block_id and block.ref_cnt == 0 and block.block_hash is None
            block = block.prev_free
        commands = [call.args for call in s.worker.await_args_list]
        assert commands == ([] if retirement == "expiry" else [("release_write", dict(key=permit))]) + [
            ("discard_state", binding.request)]
        assert entry.transfer_permit == (permit if retirement == "expiry" else None)
        if retirement == "expiry":
            with pytest.raises(ValueError, match="terminal"):
                await s.control(p, (), "complete", completion)
            with pytest.raises(RuntimeError, match="uncertain handoffs"):
                await s.close()
    asyncio.run(run())


@pytest.mark.parametrize("outcome", ("ready", "cancelled", "confirmed_stop", "failed"))
def test_imported_model_state_precedes_decode_cache_commit(outcome):
    case = handoff(128, enabled=False)
    service, entry, plan = case.destination, case.entry, case.plans[-1]
    service.core.scheduler = SimpleNamespace(requests={})
    service.adapter.commit_received_state = True
    request = entry.binding.request
    entry.pending, entry.pending_digest = plan, digest(plan)
    entry.transfer_permit = "in:" + entry.pending_digest
    service.cache.authorize_group_cache_write(request)
    completion = Completion(entry.pending_digest, plan.units)
    payload = msgspec.to_builtins(dict(binding=entry.binding, completion=completion))

    async def worker(operation, value):
        if operation != "commit_state":
            return
        assert entry.transfer_permit is None and not entry.transferred.is_set()
        assert value["pages"] == entry.reservation.block_ids_by_group
        assert value["tokens"] == case.tokens and value["first_token"] == plan.first_token
        with pytest.raises(ValueError, match="no authorized chunk"):
            await service.control(case.nodes[0], (), "complete", payload)
        if outcome in ("cancelled", "confirmed_stop"):
            await service.abort(entry, stopped=outcome == "confirmed_stop")
            assert not entry.worker_release_ack.is_set()
        assert service.cache.group_cache_reservation(request).state.value == "CONSTRUCTING"
        if outcome == "failed":
            raise RuntimeError("draft init failed")

    service.worker = AsyncMock(side_effect=worker)
    complete = service.control(case.nodes[0], (), "complete", payload)
    result = asyncio.run(asyncio.wait_for(complete, 2))
    assert result == ({"error": "draft init failed"} if outcome == "failed" else {})
    reservation = service.cache.group_cache_reservation(request)
    operations = [args.args[0] for args in service.worker.await_args_list]
    if outcome == "ready":
        assert entry.transferred.is_set() and entry.first_token == plan.first_token
        assert reservation.state.value == "READY" and operations == ["release_write", "commit_state"]
    else:
        assert not hasattr(entry, "first_token") and entry.worker_release_ack.is_set()
        assert reservation is None and operations == ["release_write", "commit_state", "discard_state"]


def test_final_completion_retires_cancelled_decode():
    async def run():
        s, p, d = service()
        binding = Binding.create(p, d, {})
        entry = s.register_http(binding, {})
        entry.reservation = s.cache.reserve_group_cache(binding.request, binding.request, 256, prompt_token_count=128)
        s.cache.authorize_group_cache_write(binding.request)
        entry.pending = Plan(binding, "continuation", 0, 0, 128, True, ((0, 0),),
                             (Copy("kv", 0, 0, 0, 0, 64),), ((0, "kv"),))
        entry.pending_digest = digest(entry.pending)
        entry.state_task = asyncio.create_task(asyncio.sleep(0))
        s.worker = AsyncMock()
        await s.close_output(entry, terminal=False)
        assert entry.cancelled and entry.task.done() and not entry.source_done.is_set()
        assert s.cache.group_cache_reservation(binding.request) is not None
        payload = dict(binding=msgspec.to_builtins(binding),
                       completion=msgspec.to_builtins(Completion(entry.pending_digest, ())))
        with pytest.raises(ValueError, match="mismatched transfer completion"):
            await s.control(p, (), "complete", payload)
        s.worker.assert_not_called()
        payload["completion"] = msgspec.to_builtins(Completion(entry.pending_digest, entry.pending.units))
        assert await s.control(p, (), "complete", payload) == {}
        assert entry.source_done.is_set() and not s.requests
        assert s.cache.group_cache_reservation(binding.request) is None
        s.worker.assert_awaited_once_with("discard_state", binding.request)
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["compute", "drained", "unknown"])
def test_prefill_failure_after_first_chunk_retires_decode_reservation(failure):
    async def run():
        case = handoff(256)
        destination, entry, first = case.destination, case.entry, case.plans[0]
        entry.chunk = entry.end = 0
        entry.response_closed = True
        entry.state_task = asyncio.create_task(asyncio.sleep(0))
        destination.core.scheduler = SimpleNamespace(requests={})
        def worker(operation, value=None):
            return {"admitted": True} if operation == "reserve_write" else None
        destination.worker = AsyncMock(side_effect=worker)
        config = service()[0].config
        request = entry.binding.request
        completed = asyncio.Event()
        local_retired = asyncio.Event()
        session_done = asyncio.get_running_loop().create_future()
        tables = case.p.ensure_group_blocks(case.source_request, first.end, partition=0)
        chunk = Chunk(request, 0, 0, first.end, False, None,
                      {name: tuple(ids) for name, ids in tables.items()}, 0, {"bootstrap": 0})

        async def prefill(*args, **kwargs):
            source.pins.retain(chunk)
            await source.chunks[request].put(chunk)
            yield None
            if failure == "compute":
                await asyncio.wait_for(completed.wait(), 2)
                raise RuntimeError("second prefill chunk failed")
            await local_retired.wait()

        core = SimpleNamespace(kv_cache_manager=case.p, is_ready=lambda: True,
                               add_request=prefill, abort_request=AsyncMock(side_effect=lambda _: local_retired.set()))
        progress = SimpleNamespace(wait=AsyncMock(return_value=Completion(digest(first), first.units)))
        if failure != "compute":
            progress.wait.side_effect = TransferError("write failed", uncertain=failure == "unknown")
        source = Service(config, config.endpoint("prefill"), "prefill", destination.adapter, core, progress)
        source.node, source.geometry = case.nodes[0], case.source_geometry

        submitted = []
        async def source_worker(operation, payload=None):
            if operation == "reserve_write":
                return {"admitted": True}
            if operation == "release_write":
                return None
            submitted.append(payload)
            if failure == "drained" and len(submitted) == 1:
                raise SubmitRejected("queue full")
            return "job"

        source.worker = source_worker

        async def rpc(operation, payload):
            if operation == "begin":
                reservation = entry.reservation
                return msgspec.to_builtins(Placement(request, 0, reservation.partition,
                                           reservation.block_ids_by_group, entry.state_slots))
            reply = await destination.control(source.node, source.geometry, operation, msgspec.to_builtins(payload))
            if operation == "complete":
                assert entry.end == first.end and entry.end < len(entry.continuation.tokens)
                assert case.d.group_cache_reservation(request).write_authorized
                completed.set()
            return reply

        @asynccontextmanager
        async def peer(*args):
            yield SimpleNamespace(call=rpc, geometry=destination.geometry, task=session_done)

        source.peers.use = peer
        sending = source.register_http(entry.binding, {})
        expected = PrefillReplay if failure == "drained" else RuntimeError
        with pytest.raises(expected) as caught:
            await asyncio.wait_for(source.prefill(sending, entry.continuation, destination.node), 3)
        assert isinstance(caught.value, PrefillReplay) == (failure in ("drained", "unknown"))
        if failure == "unknown":
            assert caught.value.uncertain and source.gated and destination.is_ready() and request in source.pins.active
            assert case.d.group_cache_reservation(request).state.value == "QUARANTINED"
            local_retired.set()
            return
        assert source.is_ready() and not source.requests and not source.pins.active
        if failure == "drained":
            assert submitted == [first, first]
        assert entry.source_done.is_set() and case.d.group_cache_reservation(request) is None
        assert not destination.requests and not source.requests and not source.pins.active
        discard_calls = [call for call in destination.worker.await_args_list
                         if call.args == ("discard_state", request)]
        assert len(discard_calls) == 1
    asyncio.run(run())


@pytest.mark.parametrize('shutdown', [None, 'drain', 'timeout'])
def test_cancelled_submit_ack_is_observed_until_native_completion(shutdown):
    async def run():
        plan = handoff(128).plans[-1]
        job, native = digest(plan), Future()
        runtime = WorkerRuntime.__new__(WorkerRuntime)
        runtime.lock, runtime.jobs, runtime.uncertain = threading.RLock(), {}, False
        runtime.gate = TransferGate(1)
        parent, child = socket.socketpair()
        accepted, reply = threading.Event(), threading.Event()
        def handle(operation, payload):
            if operation == 'submit':
                runtime.jobs[job] = (plan, (native,))
                accepted.set()
                assert reply.wait(2)
                return msgspec.msgpack.encode(dict(job=job))
            return msgspec.msgpack.encode(runtime.poll(msgspec.msgpack.decode(payload)))
        server, progress = ProgressServer(child, handle, 2), Progress(parent, 2, 1)
        task = asyncio.create_task(progress.call('submit', b'plan'))
        closing = None
        try:
            assert await asyncio.to_thread(accepted.wait, 2)
            task.cancel()
            if shutdown == 'drain':
                closing = asyncio.create_task(progress.close())
                await asyncio.sleep(0)
                with pytest.raises(TransferError, match='closing'):
                    await progress.call('submit', b'rejected')
            reply.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert job in runtime.jobs and job in progress.pending
            if shutdown == 'timeout':
                progress.timeout = .05
                with pytest.raises(TransferError, match='drain deadline') as error:
                    await progress.close()
                assert error.value.uncertain and job in runtime.jobs
                return
            if closing is not None:
                assert not closing.done()
            native.set_result(None)
            for _ in range(100):
                if not runtime.jobs and not progress.pending:
                    break
                await asyncio.sleep(.01)
            assert not runtime.jobs and not progress.pending
            if closing is not None:
                await closing
        finally:
            reply.set()
            await progress.close()
            server.close()
    asyncio.run(run())
