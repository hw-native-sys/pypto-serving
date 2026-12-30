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
import hashlib
import json
import math
import socket
import threading
import weakref
from concurrent.futures import Future
from contextlib import asynccontextmanager
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest

from pypto_serving.config.types import GenerateConfig, KVCacheGroupSpec, KVCacheSpec, RuntimeConfig
from pypto_serving.serving.engine.async_engine import EngineConfig
from pypto_serving.pd.maintenance import TransferGate
from pypto_serving.pd.worker import Progress, ProgressServer, WorkerRuntime, WorkerSettings
from pypto_serving.pd.adapter import CACHE_COMPONENTS, COMPONENTS, DeepSeekDSpark
from pypto_serving.pd.config import Config, Endpoint
from pypto_serving.pd.integration import Application, Chunk, Server
from pypto_serving.pd.planner import Geometry, plan_chunk, rank_mapping
from pypto_serving.pd.protocol import (
    DECODE_RESERVATION, Binding, CapacityExhausted, Component, Completion, Continuation, Contract,
    Copy, Node, NodeUnavailable, Placement, Plan, RequestCancelled, Topology, digest,
)
from pypto_serving.pd.service import PrefillReplay, Service
from pypto_serving.pd.transfer import Mooncake, Region, SubmitRejected, TransferError
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from tests.unit.serving.test_grouped_prefix_cache import GEOMETRY


@pytest.mark.parametrize("tokens", [(), tuple(range(8193))])
def test_continuation_digest_matches_wire_format(tokens):
    value = Continuation(tokens, {"top_p": 1.0, "temperature": 1e-6, "stop": ["\u4e2d\x7f"]},
                         {"type": "stream"}, {"nested": [True, None, -1]})
    encoded = json.dumps(msgspec.to_builtins(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert digest(value) == hashlib.sha256(encoded.encode()).hexdigest()
    with pytest.raises(ValueError):
        digest(msgspec.structs.replace(value, config={"temperature": math.nan}))


def test_parallel_prefill_tokenization_keeps_request_identity_and_drains():
    async def run():
        barrier = threading.Barrier(4, timeout=5)
        engine = Mock(config=SimpleNamespace(model_id="m", runtime_config=None))
        service = Mock(role="prefill", prefill=AsyncMock())
        server = Server(service, engine, GenerateConfig())

        def tokenize(prompt):
            barrier.wait()
            return [int(prompt)]

        engine._tokenize_prompt = tokenize
        server.prepare_completion = lambda req: (req.prompt, GenerateConfig())
        try:
            await asyncio.gather(*(server._prefill(
                i, SimpleNamespace(prompt=str(i), max_tokens=1), "completion", None) for i in range(4)))
            assert {entry: item.tokens for (entry, item, _), _kw in service.prefill.await_args_list} == {
                i: (i,) for i in range(4)}
        finally:
            await server.close_inputs()
        with pytest.raises(RuntimeError, match="shutdown"):
            server._tokenizer_pool.submit(int, "1")

    asyncio.run(run())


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
        prefix_block_hashes=prefix.hashes,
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


def test_mooncake_ticket_completion_and_tent(monkeypatch):
    engine = Mock(initialize=Mock(return_value=0), get_rpc_port=Mock(return_value=1234),
                  register_memory=Mock(return_value=0))
    monkeypatch.delenv("MC_USE_TEV1", raising=False)
    monkeypatch.setenv("MC_USE_TENT", "0")
    provider = Mooncake("host", lambda: engine)
    provider.register("local", 0, "kv", 4096, 1024)
    provider.install((Region("peer", 1, "kv", 1024, {"endpoint": "peer:1", "address": 8192}),))
    writes = (Copy("kv", 0, 1, 0, 0, 64), Copy("kv", 0, 1, 64, 128, 64))
    scatter = engine.scatter_transfer_sync_write_with_ticket
    ticket = scatter.return_value = SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
    provider.write("peer", writes)
    assert scatter.call_args.args[-3:] == (([0, 64],), ([0, 128],), ([64, 64],))
    ticket.status.name = "FAILED_DRAINED"
    for drained in (True, False):
        ticket.drained = drained
        with pytest.raises(TransferError) as error:
            provider.write("peer", writes)
        assert error.value.uncertain == provider.poisoned == (not ticket.drained)
        assert provider.unfinished_ticket is (None if ticket.drained else ticket)
    monkeypatch.setenv("MC_USE_TENT", "1")
    assert not Mooncake("host", lambda: engine).ticketed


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


@pytest.mark.parametrize("stage", ("decode_begin", "prefill_first_chunk", "decode_full"))
def test_prefill_stops_on_handoff_timeout_or_rejection(monkeypatch, stage):
    async def run():
        s, p, d = service()
        s.node, s.role, s.adapter = p, "prefill", Mock()
        s.config = replace(s.config, handoff_timeout=.02)
        entry = s.register_http(Binding.create(p, d, {}), {})
        stopped = asyncio.Event()
        operations = []
        full = CapacityExhausted("full", stage=DECODE_RESERVATION)

        async def rpc(operation, payload):
            operations.append(operation)
            if operation == "begin":
                if stage == "decode_begin":
                    await asyncio.Event().wait()
                if stage == "decode_full":
                    raise full
                return msgspec.to_builtins(Placement(entry.binding.request, 0, 0, {}, {}))
            assert operation == "abort" and payload["stopped"]
            return {}

        @asynccontextmanager
        async def use(*args):
            yield SimpleNamespace(call=rpc, geometry=(), task=asyncio.get_running_loop().create_future())

        async def restore(*args, **kwargs):
            await stopped.wait()
            yield None

        monkeypatch.setattr(s.peers, "use", use)
        s.core.add_request = Mock(side_effect=restore)
        s.core.abort_request = AsyncMock(side_effect=lambda _: stopped.set())
        run_prefill = s.prefill(entry, Continuation((1,), {"max_new_tokens": 2}, None, None), d)
        if stage == "decode_full":
            await run_prefill
            assert entry.error.stage == DECODE_RESERVATION and full.__traceback__ is None
        else:
            expected = asyncio.TimeoutError if stage == "decode_begin" else TimeoutError
            with pytest.raises(expected, match="confirmed chunk" if stage == "prefill_first_chunk" else None):
                await run_prefill
        assert operations == ["begin", "abort"]
        assert s.core.add_request.call_count == (stage == "prefill_first_chunk")
        assert stopped.is_set() and not s.pins.active and not s.requests

    asyncio.run(run())


@pytest.mark.parametrize("provider", ("mooncake", "fabric_v2"))
def test_explicit_abort_survives_control_and_http_without_poisoning_the_session(provider):
    from pypto_serving.pd.integration import Server

    async def run():
        receiver, p, d = service()
        sender = Service(receiver.config, receiver.config.prefill[0], "prefill", Mock(), receiver.core, AsyncMock())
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
            if provider == "mooncake":
                receiver.worker.return_value = {"admitted": True}
                payload = dict(plan_digest="a" * 64)
                probe = await sender.connect(receiver.node, link_only=True)
                await probe.call("link_begin", payload)
                await probe.close()
                assert receiver.links.active[sender.node.node_id] == (sender.node.key, payload["plan_digest"])
                second = msgspec.structs.replace(sender.node, node_id="p2")
                other_probe = dict(plan_digest="b" * 64)
                await receiver.links.control(second, "link_begin", other_probe, asyncio.Event())
                with pytest.raises(NodeUnavailable):
                    await receiver.links.control(sender.node, "link_begin", other_probe, asyncio.Event())
                await receiver.links.control(second, "link_end", other_probe, asyncio.Event())
                cleanup = await sender.connect(receiver.node, link_only=True, install=False)
                await cleanup.call("link_end", payload)
                await cleanup.close()
                assert not receiver.links.active
                assert [c.args[0] for c in receiver.worker.await_args_list] == ["reserve_write"] * 2 + ["release_write"] * 2
                sender.adapter.mapping.return_value = ((0, 0),)
                sender.worker.side_effect = lambda op, arg: arg if op == "submit" else {"admitted": True}
                sender.progress.wait.side_effect = TransferError("probe failed")
                with pytest.raises(TransferError):
                    await sender.links.verify(sender.node.key, receiver.node)
                for node in (sender, receiver):
                    response = await Server.descriptor(SimpleNamespace(service=node))
                    assert response.status_code == 503 and not msgspec.json.decode(response.body)["healthy"]
                sender.progress.wait.side_effect = lambda plan: Completion(digest(plan), ())
                await sender.links.verify(sender.node.key, receiver.node)
            else:
                receiver.worker.assert_awaited_once_with("install", registry)
            for node in (sender, receiver):
                response = await Server.descriptor(SimpleNamespace(service=node))
                assert response.status_code == 200 and msgspec.json.decode(response.body)["healthy"]

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["uncertain", "committing", "generating"])
def test_shutdown_preserves_live_decode(stage):
    async def run():
        app = Application.__new__(Application)
        app.engine_started, app.channel = True, None
        app.engine, app.core, app.server, app.progress = (AsyncMock() for _ in range(4))
        app.service, p, d = service()
        app.service.gated = stage == "uncertain"
        if not app.service.gated:
            entry = app.service.register_http(Binding.create(p, d, {}), {})
            entry.completing, entry.admitted = stage == "committing", stage == "generating"
        with pytest.raises(RuntimeError, match="uncertain handoffs"):
            await app.stop()
        app.engine.stop.assert_not_awaited()
        assert app.core.retire_cache_tiering.await_count == app.progress.close.await_count == int(stage == "uncertain")
    asyncio.run(run())


def test_active_handoff_capacity_uses_the_retryable_error():
    s, p, d = service()
    s.config = replace(s.config, capacity=1)
    s.entry(Binding.create(p, d, {}), create=True)
    with pytest.raises(CapacityExhausted) as error:
        s.entry(Binding.create(p, d, {}), create=True)
    assert error.value.stage == DECODE_RESERVATION
    assert len(s.requests) == 1


@pytest.mark.parametrize("prompt_bytes", [1, 32768])
def test_full_decode_returns_status_without_retaining_the_prompt(prompt_bytes):
    from pypto_serving.pd.integration import Server

    async def run():
        node, p, d = service()
        node.adapter = DeepSeekDSpark()
        node.core.config = SimpleNamespace(max_num_running_reqs=1, runtime_config=SimpleNamespace(max_seq_len=4096))
        server = Server.__new__(Server)
        server.service = node
        busy = node.register_http(Binding.create(p, d, {}), {})
        busy.reservation = SimpleNamespace(partition=0)
        raw = {"prompt": "x" * prompt_bytes}
        binding = Binding.create(p, d, raw)
        req = SimpleNamespace(body=AsyncMock(return_value=msgspec.json.encode(raw)), headers={
            "x-pd-context": msgspec.json.encode(dict(binding=binding, peer=p)).decode()})
        ref = weakref.ref(node.entry(binding, create=True))
        http = asyncio.create_task(server.handle(req, "completion"))
        payload = msgspec.to_builtins(dict(binding=binding, continuation=Continuation(
            tuple(range(2048)), {"max_new_tokens": 2}, None, None)))
        with pytest.raises(CapacityExhausted):
            await node.control(p, (), "begin", payload)
        response = await http
        assert response.status_code == 503 and msgspec.json.decode(response.body)["stage"] == DECODE_RESERVATION
        await node.cancel_binding(binding)
        await node.control(p, (), "abort", dict(binding=payload["binding"], stopped=True))
        assert list(node.requests.values()) == [busy] and ref() is None

    asyncio.run(run())


@pytest.mark.parametrize("worker_full", [False, True])
def test_decode_placement_skips_a_full_drafter_group(worker_full):
    async def run():
        node, p, d = service()
        tokens = tuple(range(1025))
        node.cache = node.core.kv_cache_manager = cache(len(tokens), partitions=2, slots=2)
        node.core.config = SimpleNamespace(max_num_running_reqs=4, runtime_config=SimpleNamespace(max_seq_len=4096))
        node.adapter, node.state_slot_capacity = DeepSeekDSpark(), 1
        if worker_full:
            node.config = replace(node.config, decode_prefix_balance=True)
            node.adapter.decode_score = Mock(return_value=lambda owner, hit: -hit)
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
        if worker_full:
            assert node.adapter.decode_score.call_count == 2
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


def test_cancel_and_unknown_cannot_release_unconfirmed_native_writes():
    async def run():
        s, p, d = service()
        cancelled = Binding.create(p, d, {})
        await s.cancel_binding(cancelled)
        with pytest.raises(ValueError, match="terminal"):
            s.register_http(cancelled, {})
        binding = Binding.create(p, d, {})
        entry = s.register_http(binding, {})
        entry.reservation = s.cache.reserve_group_cache(binding.request, binding.request, 256, prompt_token_count=128)
        s.cache.authorize_group_cache_write(binding.request)
        entry.pending = Plan(binding, "continuation", 0, 0, 128, True, ((0, 0),), (), ((0, "kv"),))
        entry.pending_digest = digest(entry.pending)
        other = s.register_http(Binding.create(p, d, {}), {})
        entry.control_closed = other.control_closed = asyncio.Event()
        other.source_done.set()
        await s.cancel_binding(binding)
        assert entry.quarantine_task and s.status(binding.request)["reservation"]["state"] == "QUARANTINED"
        unbound = s.register_http(Binding.create(p, d, {}), {})
        entry.control_closed.set()
        await s._retire_disconnected(entry.control_closed)
        assert not unbound.cancelled and other.error is None and s.is_ready()
        s.fail(entry, RequestCancelled("late cancellation"))
        await s.abort(entry)
        status = s.status(binding.request)
        assert status["reservation"]["state"] == "QUARANTINED" and status["handoff"]["uncertain"]
        assert not status["execution"]["source_stop_confirmed"] and status["handoff"]["confirmed_end"] == 0
        with pytest.raises(RuntimeError, match="native writer"):
            s.cache.release_group_cache(binding.request)
        await s.control(p, (), "abort", {"binding": msgspec.to_builtins(binding), "stopped": True})
        assert s.status(binding.request)["reservation"] == {"present": False, "state": None}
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


@pytest.mark.parametrize("order", ["local_first", "remote_first", "cancel", "timeout"])
def test_a3_decode_joins_ddr_and_remote_writes(order):
    from pypto_serving.pd.adapter import select_adapter
    from tests.unit.serving.memory.test_cache_offload import a3_history

    async def run():
        node, p, d = service()
        cache, runtime, tokens = a3_history(1, "decode")
        node.cache = node.core.kv_cache_manager = cache
        node.core.config = EngineConfig(runtime_config=runtime)
        node.adapter = select_adapter("PyptoDeepSeekV41A3Executor")
        node.worker = AsyncMock(return_value={"state": 0})
        tier = cache.tiering
        tier.backend.hold = order != "local_first"
        binding = Binding.create(p, d, {})
        entry = node.register_http(binding, {})
        rid = binding.request
        cont = Continuation(tokens, {"max_new_tokens": 3}, None, None)
        begin = msgspec.to_builtins(dict(binding=binding, continuation=cont))
        target = await node.control(p, (), "begin", begin)
        assert target.hit == 512 and tier.pending[rid].remaining == 6
        cache.authorize_group_cache_write(rid)
        entry.pending = Plan(binding, entry.normalized_digest, 0, 0, len(tokens), True, ((0, 0),), (), (), 42)
        entry.pending_digest = digest(entry.pending)
        tier.progress()
        assert cache.group_cache_reservation(rid).state.name == "CONSTRUCTING"
        payload = msgspec.to_builtins(dict(binding=binding, completion=Completion(entry.pending_digest, ())))
        await node.control(p, (), "complete", payload)
        assert entry.source_done.is_set()
        if tier.backend.hold:
            with pytest.raises(RuntimeError, match="loading"):
                cache.commit_group_cache(rid)
        if order in ("cancel", "timeout"):
            if order == "timeout":
                node.config = replace(node.config, handoff_timeout=.01, request_timeout=.02)
                with pytest.raises(TimeoutError, match="Decode cache restore"):
                    await anext(node.outputs(rid))
            else:
                await node.abort(entry)
            assert len(tier.loads) == 6
            assert all(load.block.ref_cnt and not load.waiters for load in tier.loads.values())
        for future in tier.backend.waiting:
            future.set_result(dict(bytes=1, stopped=True, native_completed=True))
        tier.progress()
        if order in ("local_first", "remote_first"):
            await node._wait_for_handoff(entry)
            assert cache.group_cache_reservation(rid).state.name == "READY"
            await node.abort(entry, stopped=True)
        assert not tier.loads and not tier.pending and not cache.group_cache_reservation(rid)
    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("cancelled", [True, False])
def test_late_restore_cannot_commit_a_cancelled_or_failed_handoff(cancelled):
    async def run():
        node, p, d = service()
        entry = node.register_http(Binding.create(p, d, {}), {})
        entry.deferred_commit = {}, "digest"
        entry.transferred.set()
        node._commit_decode = Mock()

        async def restore(_):
            if cancelled:
                entry.cancelled = True
            else:
                node.fail(entry, RuntimeError("handoff failure"))

        node.cache.tiering = SimpleNamespace(wait_restore=restore)
        await node._wait_for_handoff(entry)
        node._commit_decode.assert_not_called()
        assert entry.deferred_commit is not None  # Retain sender stop proof for abort.

    asyncio.run(run())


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


@pytest.mark.parametrize("failure", ["compute", "drained", "rejected", "unknown", "decode_disconnect"])
def test_prefill_failure_after_first_chunk_retires_decode_reservation(failure, monkeypatch):
    if failure == "unknown":
        monkeypatch.setattr("pypto_serving.pd.service.QUARANTINE_RECLAIM_SECONDS", .2)

    async def run():
        case = handoff(256)
        destination, entry, first = case.destination, case.entry, case.plans[0]
        entry.chunk = entry.end = 0
        entry.response_closed = True
        entry.state_task = asyncio.create_task(asyncio.sleep(0))
        destination.core.scheduler = SimpleNamespace(requests={})
        destination.worker = AsyncMock(return_value={"admitted": True})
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
            if failure in ("compute", "decode_disconnect"):
                await asyncio.wait_for(completed.wait(), 2)
                if failure == "compute":
                    raise RuntimeError("second prefill chunk failed")
                session_done.set_result(None)
            await local_retired.wait()

        core = SimpleNamespace(kv_cache_manager=case.p, is_ready=lambda: True,
                               add_request=prefill, abort_request=AsyncMock(side_effect=lambda _: local_retired.set()))
        progress = SimpleNamespace(wait=AsyncMock(return_value=Completion(digest(first), first.units)))
        if failure in ("drained", "unknown"):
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
            if failure == "rejected" or (failure == "drained" and len(submitted) == 1):
                raise SubmitRejected("queue full")
            return "job"

        source.worker = source_worker

        async def rpc(operation, payload):
            if session_done.done():
                raise ConnectionError("Decode stopped")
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
        expected = {"compute": RuntimeError, "decode_disconnect": ConnectionError}
        with pytest.raises(expected.get(failure, PrefillReplay)) as caught:
            await asyncio.wait_for(source.prefill(sending, entry.continuation, destination.node), 3)
        assert isinstance(caught.value, PrefillReplay) == (failure in ("drained", "rejected", "unknown"))
        if failure == "unknown":
            assert caught.value.uncertain and source.gated and destination.is_ready() and request in source.pins.active
            assert case.d.group_cache_reservation(request).state.value == "QUARANTINED"
            await asyncio.wait_for(sending.quarantine_task, 1)
            assert request not in source.pins.active and not source.requests and sending.retired.is_set()
            assert local_retired.is_set() and not source.is_ready()
            return
        assert source.is_ready() and not source.requests and not source.pins.active
        if failure == "decode_disconnect":
            assert local_retired.is_set()
            return
        if failure in ("drained", "rejected"):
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


def test_inspect_copies_fast_path_out_of_order_and_overlap():
    from pypto_serving.pd.planner import inspect_copies
    from pypto_serving.pd.protocol import Copy

    def limits(_sr, _dr, _name):
        return (4096, 4096, 64, 64)

    # Monotonic adjacent + separated spans coalesce in O(N).
    ordered = (
        Copy("kv", 0, 0, 0, 0, 64),
        Copy("kv", 0, 0, 64, 64, 64),
        Copy("kv", 0, 0, 256, 256, 64),
    )
    assert inspect_copies(ordered, limits, split=False) == {(0, "kv"): ((0, 128), (256, 320))}

    # Out-of-order non-overlapping spans fall back cleanly and merge identically.
    unsorted = (ordered[2], ordered[0], ordered[1])
    assert inspect_copies(unsorted, limits, split=False) == {(0, "kv"): ((0, 128), (256, 320))}

    # Overlapping spans are rejected on both the fast path and unsorted fallback.
    with pytest.raises(ValueError, match="aliases"):
        inspect_copies((Copy("kv", 0, 0, 0, 0, 128), Copy("kv", 0, 0, 64, 64, 64)), limits, split=False)
    with pytest.raises(ValueError, match="aliases"):
        inspect_copies((
            Copy("kv", 0, 0, 256, 256, 64),
            Copy("kv", 0, 0, 0, 0, 128),
            Copy("kv", 0, 0, 64, 64, 64),
        ), limits, split=False)


def test_plan_validation_offloads_to_thread_and_guards_concurrent_or_cancelled():
    async def run():
        case = handoff(128, enabled=False)
        service, entry, plan = case.destination, case.entry, case.plans[-1]
        entry.chunk, entry.end = plan.chunk, plan.start
        service.worker = AsyncMock(return_value={"admitted": True})
        payload = msgspec.to_builtins(dict(binding=entry.binding, plan=plan, p_hit=0))

        loop_thread = threading.get_ident()
        entered = threading.Event()
        release = threading.Event()
        seen_threads = []
        orig_validate = service.validate_plan

        def tracked_validate(*args, **kwargs):
            seen_threads.append(threading.get_ident())
            entered.set()
            assert release.wait(2)
            return orig_validate(*args, **kwargs)

        service.validate_plan = tracked_validate
        task = asyncio.create_task(service.control(case.nodes[0], case.source_geometry, "plan", payload))
        assert await asyncio.to_thread(entered.wait, 2)
        # Event loop remains responsive while validation executes off-thread, and
        # concurrent duplicate plan calls on the same request are rejected.
        with pytest.raises(ValueError, match="invalid chunk sequence"):
            await service.control(case.nodes[0], case.source_geometry, "plan", payload)
        release.set()
        plan_digest = await task
        assert plan_digest == digest(plan)
        assert seen_threads and seen_threads[0] != loop_thread
        assert not entry.validating

        # Cancellation arriving during off-thread validation prevents authorization.
        case2 = handoff(128, enabled=False)
        svc2, entry2, plan2 = case2.destination, case2.entry, case2.plans[-1]
        entry2.chunk, entry2.end = plan2.chunk, plan2.start
        svc2.worker = AsyncMock(return_value={"admitted": True})
        payload2 = msgspec.to_builtins(dict(binding=entry2.binding, plan=plan2, p_hit=0))
        entered.clear()
        release.clear()
        orig2 = svc2.validate_plan

        def cancel_validate(*args, **kwargs):
            entered.set()
            assert release.wait(2)
            return orig2(*args, **kwargs)

        svc2.validate_plan = cancel_validate
        task2 = asyncio.create_task(svc2.control(case2.nodes[0], case2.source_geometry, "plan", payload2))
        assert await asyncio.to_thread(entered.wait, 2)
        entry2.cancelled = True
        release.set()
        with pytest.raises(RequestCancelled):
            await task2
        assert entry2.pending is None and not entry2.validating

    asyncio.run(run())


def test_progress_pipelines_fast_rpcs_without_blocking_behind_slow_submit():
    async def run():
        parent, child = socket.socketpair()
        submit_started = threading.Event()
        release_submit = threading.Event()

        def handle(operation, payload):
            if operation == "submit":
                submit_started.set()
                assert release_submit.wait(2)
                return msgspec.msgpack.encode({"job": "j1"})
            return msgspec.msgpack.encode({"op": operation, "val": msgspec.msgpack.decode(payload)})

        server = ProgressServer(child, handle, timeout=2)
        progress = Progress(parent, timeout=2, capacity=4)
        try:
            slow = asyncio.create_task(progress.call("submit", msgspec.msgpack.encode("p")))
            assert await asyncio.to_thread(submit_started.wait, 2)
            # reserve_state / commit_state / reserve_write must complete without
            # waiting for the blocked submit or tripping transfer capacity.
            fast = await asyncio.gather(*(
                progress.call(op, msgspec.msgpack.encode(i))
                for i, op in enumerate(
                    ["reserve_write", "reserve_state", "commit_state", "reserve_state", "commit_state"]
                )
            ))
            decoded = [msgspec.msgpack.decode(raw) for raw in fast]
            assert [d["val"] for d in decoded] == [0, 1, 2, 3, 4]
            assert not slow.done()
            release_submit.set()
            assert msgspec.msgpack.decode(await slow) == {"job": "j1"}
        finally:
            release_submit.set()
            await progress.close()
            server.close()

    asyncio.run(run())


def test_fabric_v2_peer_hot_swap_detaches_retired_boot_beyond_peer_capacity():
    from pypto_serving.pd.a5_owner import A5Owner

    model = SimpleNamespace(ranks=1, tp=1, regions=lambda: {"kv": None})
    settings = WorkerSettings("p-boot", "host", "fabric_v2", capacity=4, peer_capacity=2, role="prefill")
    runtime = WorkerRuntime(settings, model)
    owner = A5Owner(settings, 0, 0, native_export=True)
    evicted = []
    owner.data = SimpleNamespace(
        channel=SimpleNamespace(
            call=lambda op, **kw: evicted.append(kw["peer"]) if op == "evict" else None
        )
    )
    runtime.owners = (owner,)

    s, p, d = service()
    s.node, s.role = p, "prefill"
    s.config = replace(s.config, provider="fabric_v2")

    async def worker(op, value=None):
        if op == "install":
            runtime.install(value)
            return None
        if op == "detach":
            raw = runtime.handle_progress("detach", msgspec.msgpack.encode(value))
            res = msgspec.msgpack.decode(raw)
            if isinstance(res, dict) and "error" in res:
                raise TransferError(res["error"], uncertain=res["uncertain"])
            return res
        raise AssertionError(f"unexpected op {op}")

    s.worker = worker

    async def run():
        with runtime.pool:
            for idx in range(1, 5):
                boot = f"d-boot-{idx}"
                reg = dict(
                    geometry=[],
                    regions=[msgspec.to_builtins(Region(boot, 0, "kv", 4096, {"fabric": b"\x00" * 144, "offset": 0}))],
                    topology=msgspec.to_builtins(Topology.for_tp(1, 1)),
                )
                peer = msgspec.structs.replace(d, boot=boot, registry=digest(reg))
                # Simulate an active write during boot-2 -> boot-3 swap to confirm
                # deferred detach works while peer_capacity=2 has one spare slot.
                if idx == 3:
                    fake_plan = SimpleNamespace(binding=SimpleNamespace(decode=("d", "d-boot-2", "")))
                    runtime.jobs["active-job"] = (fake_plan, ())
                await s._install_peer_registry(peer, reg)
                if idx == 3:
                    assert "d-boot-2" in runtime.peers and "d-boot-3" in runtime.peers
                    runtime.jobs.clear()
            assert list(runtime.peers) == ["d-boot-4"]
            assert len(evicted) == 3 and set(evicted) == {"d-boot-1", "d-boot-2", "d-boot-3"}

    asyncio.run(run())


@pytest.mark.parametrize("write_authorized", [False, True])
def test_peer_control_loss_only_gates_decode_after_write_authorization(write_authorized):
    async def run():
        decoder, p, d = service()
        registry = dict(geometry=[], topology=msgspec.to_builtins(d.topology))
        decoder.registry = registry
        decoder.node = msgspec.structs.replace(d, registry=digest(registry))
        p_node = msgspec.structs.replace(p, registry=digest(registry))
        binding = Binding.create(p_node, decoder.node, {})
        entry = decoder.register_http(binding, {})
        if write_authorized:
            entry.reservation = decoder.cache.reserve_group_cache(
                binding.request, binding.request, 256, prompt_token_count=128
            )
            decoder.cache.authorize_group_cache_write(binding.request)

        async with await asyncio.start_server(decoder._accept, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            from pypto_serving.pd.protocol import receive, send

            await send(writer, dict(node=p_node, registry=registry))
            _hello = await receive(reader)
            unbound = decoder.register_http(Binding.create(p_node, decoder.node, {}), {})
            # Drop the control connection before any plan/complete arrives.
            writer.close()
            await writer.wait_closed()
            for _ in range(50):
                if entry.error is not None:
                    break
                await asyncio.sleep(0.01)

        assert isinstance(entry.error, TransferError)
        assert entry.error.uncertain is write_authorized
        assert not unbound.cancelled and unbound.error is None
        assert decoder.gated is write_authorized
        assert decoder.is_ready() is (not write_authorized)

    asyncio.run(run())

