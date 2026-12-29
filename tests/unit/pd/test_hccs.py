# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-only checks for the A3 Fabric provider and its export leases."""

import asyncio
import ctypes as ct
from dataclasses import dataclass
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest

from pypto_serving.pd import hccs, hccs_control
from pypto_serving.pd.link import PROBE, LinkVerifier, probe_regions
from pypto_serving.pd.planner import rank_mapping
from pypto_serving.pd.protocol import Component, Contract, Copy, Node, NodeUnavailable, Topology, digest
from pypto_serving.pd.service import Service
from pypto_serving.pd.transfer import Region, TransferError
from pypto_serving.pd.worker import WorkerRuntime, WorkerSettings


@dataclass(frozen=True)
class Export:
    device_id: int = 5
    superpod_id: int = 7
    logical_bytes: int = 512
    mapping_bytes: int = 1024
    shareable_handle: int = 0
    fabric_handle: bytes = b"h" * 128
    handle_type: str = "fabric"


@pytest.fixture
def buffers(monkeypatch):
    src = ct.create_string_buffer(bytes(range(256)) * 2, 512)
    dst = ct.create_string_buffer(512)
    sdk = SimpleNamespace(BufferExport=Export, BufferExportError=RuntimeError,
                          BufferMapping=Mock(return_value=Mock(base=ct.addressof(dst))),
                          BufferImportError=type("BufferImportError", (RuntimeError,), {}))
    monkeypatch.setitem(sys.modules, "simpler.buffer_export", sdk)
    acl = Mock(aclrtCreateStream=Mock(return_value=0), aclrtDestroyStream=Mock(return_value=0),
               aclrtSynchronizeStream=Mock(return_value=0))

    def copy(target, dp, source, sp, size, rows, kind, stream):
        for row in range(rows):
            ct.memmove(target + row * dp, source + row * sp, size)
        return 0

    acl.aclrtMemcpy2dAsync.side_effect = copy
    acl.aclrtMemcpyAsync.side_effect = lambda d, n, s, m, *args: copy(d, n, s, m, n, 1, *args)
    monkeypatch.setattr(hccs.ct, "CDLL", lambda _: acl)
    monkeypatch.setattr(hccs, "acl_function", lambda lib, name, *args:
                        ct.CFUNCTYPE(ct.c_int, *args)(getattr(lib, name)))
    sender, receiver = hccs.HCCS("p"), hccs.FabricReceiver("d", 1)
    sender.check_source(Export())
    receiver.start(5)
    owner = Mock()
    owner.export_buffer.return_value = Export()
    tensor = SimpleNamespace(buffer=object(), byte_offset=64, nbytes=256)
    assert not sender.register("p", 0, "kv", ct.addressof(src), 256).handle
    sender.install([receiver.register(owner, tensor, "kv")])
    return SimpleNamespace(sender=sender, receiver=receiver, owner=owner, tensor=tensor,
                           src=src, dst=dst, sdk=sdk, acl=acl)


def test_shared_views_and_partial_rows(buffers):
    sender, receiver, src, acl = buffers.sender, buffers.receiver, buffers.src, buffers.acl
    buffers.tensor.byte_offset = 0
    sender.install([receiver.register(buffers.owner, buffers.tensor, "state")])
    assert buffers.owner.export_buffer.call_count == 1 and not buffers.sdk.BufferMapping.called
    sender.register("p", 0, "state", ct.addressof(src) + 64, 256)
    rows = [Copy("kv", 0, 1, i, i, 32) for i in (0, 64, 128)]
    with pytest.raises(ValueError):
        sender.write("d", [rows[0], Copy("kv", 0, 1, 64, 224, 64)])
    acl.aclrtMemcpyAsync.assert_not_called()
    sender.write("d", rows)
    sender.write("d", [Copy("state", 0, 1, 0, 0, 4)])
    expected = bytearray(512)
    for i in (0, 64, 128):
        expected[64 + i:96 + i] = src[i:i + 32]
    expected[:4] = src[64:68]
    assert buffers.dst.raw == expected
    buffers.sdk.BufferMapping.assert_called_once_with(Export())
    assert acl.aclrtMemcpy2dAsync.call_count == acl.aclrtMemcpyAsync.call_count == 1
    sender.detach("d")
    buffers.sdk.BufferMapping.return_value.close.assert_called_once()
    sender.release()
    receiver.release()
    buffers.owner.release_export.assert_called_once_with(Export())


@pytest.mark.parametrize("failure", ["import", "unmap", "partial", "sync"])
def test_release_requires_known_completion(buffers, failure):
    sender, sdk, acl = buffers.sender, buffers.sdk, buffers.acl
    rows = [Copy("kv", 0, 1, i, i, 4) for i in (0, 32, 64)]
    if failure in ("import", "unmap"):
        error = sdk.BufferImportError()
        error.mapping = Mock()
        if failure == "unmap":
            error.mapping.close.side_effect = RuntimeError("unmap")
        sdk.BufferMapping.side_effect = error
    elif failure == "partial":
        acl.aclrtMemcpyAsync.side_effect = [0, 7]
    else:
        acl.aclrtSynchronizeStream.return_value = 7
    with pytest.raises(TransferError) as raised:
        sender.write("d", rows)
    assert raised.value.uncertain == (failure != "import")
    if raised.value.uncertain:
        with pytest.raises(TransferError):
            sender.detach("d")


def test_detach_requires_idle_peer():
    worker = WorkerRuntime(WorkerSettings("p", "p", "hccs", 2, 2), Mock(ranks=1))
    peer = ("d", "boot", "digest")
    worker.owners = [Mock(retained=[])]
    worker.peer_fingerprints["boot"] = "digest"
    worker.peers["boot"] = worker.peer_regions["boot"] = {}
    worker.jobs["job"] = SimpleNamespace(binding=SimpleNamespace(decode=peer)), ()
    with pytest.raises(ValueError, match="active"):
        worker._detach(peer)
    worker.jobs.clear()
    worker._detach(peer)
    worker.owners[0].call.assert_called_once_with("detach", peer="boot")
    worker.close()


def test_destroy_failure_cannot_be_retried(buffers):
    sender = buffers.sender
    sender.write("d", [Copy("kv", 0, 1, 0, 0, 4)])
    buffers.acl.aclrtDestroyStream.return_value = 7
    for _ in range(2):
        with pytest.raises(TransferError) as error:
            sender.release()
        assert error.value.uncertain and not sender.targets
    buffers.acl.aclrtDestroyStream.assert_called_once()


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_install_rolls_back_partial_registration(peers, rollback_fails):
    sender, receiver = peers
    d = receiver.service.node
    worker = WorkerRuntime(WorkerSettings("p", "p", "hccs", 2, 2), Mock(ranks=2))
    worker.model.regions.return_value = {"kv": None}
    first, second = worker.owners = (Mock(retained=[]), Mock(retained=[]))
    first.call.side_effect = [None, RuntimeError("detach failed") if rollback_fails else None]
    second.call.side_effect = TransferError("wrong pod")
    sender.service.worker = Service.worker.__get__(sender.service)
    sender.service.core.call_worker = AsyncMock(side_effect=worker.handle)
    sender.service.progress.call = AsyncMock(side_effect=worker.handle_progress)
    registry = dict(topology=Topology.for_tp(1, 1),
                    regions=[Region(d.boot, 0, name, 64, {}) for name in ("kv", PROBE)])
    hccs_control.receive.return_value = {"detached": list(d.key)}
    asyncio.run(sender.offer(d))
    with worker.pool, pytest.raises(TransferError) as error:
        asyncio.run(sender.install(d, msgspec.to_builtins(registry), Mock(), Mock()))
    first.call.assert_called_with("detach", peer=d.boot)
    assert not worker.peers and error.value.uncertain == worker.uncertain == rollback_fails
    assert bool(sender.peers) == rollback_fails and hccs_control.send.await_count == int(not rollback_fails)


@pytest.fixture
def peers(monkeypatch, tmp_path):
    monkeypatch.setenv("PYPTO_PD_HCCS_TLS_DIR", "tls")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(hccs_control, "_context", Mock())
    monkeypatch.setattr(hccs_control, "send", AsyncMock())
    monkeypatch.setattr(hccs_control, "receive", AsyncMock())
    contract = Contract("test", "model", "layout", (Component("kv", "kv", "kv"),))

    def make(role, boot, tp):
        node = Node(role, role, boot, contract, boot, Topology.for_tp(16, tp), "hccs")
        service = Mock(node=node, role=role, closing=False, worker=AsyncMock(return_value={"admitted": True}))
        service.config.handoff_timeout = 1
        service.config.prefill = (SimpleNamespace(node_id="prefill"),)
        service.config.decode = (SimpleNamespace(node_id="decode"), SimpleNamespace(node_id="other"))
        service.endpoint = service.config.prefill[0]
        service.adapter.mapping = rank_mapping
        service.links = LinkVerifier(service)
        service.fabric = hccs_control.FabricPeers(service)
        return service.fabric

    return make("prefill", "p", 4), make("decode", "d", 1)


@pytest.mark.parametrize("failure", ["safe", "unknown", "unmap", "lost_ack"])
def test_probe_retirement(peers, failure):
    sender, receiver = peers
    p, d = sender.service.node, receiver.service.node
    asyncio.run(sender.offer(d))
    detach = TransferError("unmap", uncertain=True) if failure == "unmap" else None
    sender.service.worker.side_effect = [None, {"admitted": True}, "job", detach]
    error = TransferError("probe", uncertain=failure == "unknown")
    sender.service.progress.wait = AsyncMock(side_effect=error)
    hccs_control.receive.return_value = {"detached": list(d.key)}
    if failure == "lost_ack":
        hccs_control.receive.side_effect = ConnectionError
    with pytest.raises(ConnectionError if failure == "lost_ack" else TransferError):
        asyncio.run(sender.install(d, {"regions": [{"boot": d.boot}]}, Mock(), Mock()))
    if failure == "lost_ack":
        assert sender.peers == {d.key} and sender.unmapped == {d.node_id: d.key}
        return
    plan = sender.service.worker.await_args_list[2].args[1]
    assert len({(c.destination_rank, c.destination_offset) for c in plan.copies}) == 64
    if failure != "safe":
        assert sender.peers == {d.key} and not sender.unmapped
        hccs_control.send.assert_not_awaited()
        return
    hccs_control.receive.return_value = hccs_control.send.await_args.args[1]
    assert not asyncio.run(receiver.lend(p, Mock(), Mock(), {}))
    assert not receiver.peers and not receiver.probes


def test_retry_reclaims_only_a_confirmed_probe(peers):
    sender, receiver = peers
    p, d = sender.service.node, receiver.service.node
    hello = asyncio.run(sender.offer(d))
    hccs_control.receive.side_effect = ConnectionError
    with pytest.raises(ConnectionError):
        asyncio.run(receiver.lend(p, Mock(), Mock(), hello))
    sender.service.worker.side_effect = TransferError("unknown", uncertain=True)
    with pytest.raises(TransferError):
        asyncio.run(sender.offer(d))
    with pytest.raises(NodeUnavailable):
        asyncio.run(receiver.lend(p, Mock(), Mock(), {"unmapped": "wrong"}))
    assert p.key in receiver.probes
    sender.service.worker.side_effect = None
    retry = asyncio.run(sender.offer(d))
    hccs_control.receive.side_effect = None
    hccs_control.receive.return_value = {"verified": digest((p.key, d.key))}
    assert asyncio.run(receiver.lend(p, Mock(), Mock(), retry))
    assert [c.args[0] for c in receiver.service.worker.await_args_list] == ["reserve_write", "release_write"]
    assert not receiver.probes


def test_slow_peer_only_blocks_its_own_handshakes_and_drain(peers):
    async def run():
        sender, _ = peers
        service = sender.service
        slow, other = service.config.decode
        async with sender.locks[slow.node_id]:
            service._connect = AsyncMock(return_value="connected")
            assert await asyncio.wait_for(Service.connect(service, other), 1) == "connected"
            service.closing = True
            drain = asyncio.create_task(sender.close())
            await asyncio.sleep(0)
            service.worker.assert_not_awaited()
        await drain
        service.worker.assert_awaited_once_with("release")
        with pytest.raises(NodeUnavailable):
            await Service.connect(service, slow)

    asyncio.run(run())


def test_lost_unmap_receipt_matches_both_boots(peers, monkeypatch):
    sender, receiver = peers
    p, d = sender.service.node, receiver.service.node
    sender.peers.add(d.key)
    sender._notify = AsyncMock(side_effect=ConnectionError)
    asyncio.run(sender.close())
    new = sender.service.node = msgspec.structs.replace(p, boot="new", registry="new")
    restarted = hccs_control.FabricPeers(sender.service)
    asyncio.run(restarted.detach(d, p.key))
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(restarted.detach(msgspec.structs.replace(d, boot="other"), p.key))
    receiver.peers.add(p.key)
    with pytest.raises(NodeUnavailable):
        asyncio.run(receiver.lend(new, Mock(), Mock(), {}))
    proof = sender.receipt(d.key)
    assert sender._record(d.key).stat().st_mode & 0o777 == 0o600
    writer = Mock(wait_closed=AsyncMock())
    monkeypatch.setattr(asyncio, "open_connection", AsyncMock(return_value=(Mock(), writer)))
    hccs_control.receive.side_effect = ConnectionError
    with pytest.raises(ConnectionError):
        asyncio.run(restarted.offer(d))
    asyncio.run(restarted.close())
    assert restarted.receipt(d.key) == proof and not restarted.peers
    new = sender.service.node = msgspec.structs.replace(new, boot="third", registry="third")
    restarted = hccs_control.FabricPeers(sender.service)
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(receiver.detach(new, d.key, "wrong"))
    asyncio.run(receiver.detach(new, d.key, proof))
    hccs_control.receive.side_effect = None
    hccs_control.receive.return_value = {"detached": list(d.key), "retired": proof}
    asyncio.run(restarted.offer(d))
    assert not restarted.receipt(d.key) and writer.wait_closed.await_count == 2
    retry = asyncio.run(restarted.offer(d))
    hccs_control.receive.return_value = {"verified": digest((new.key, d.key))}
    assert asyncio.run(receiver.lend(new, Mock(), Mock(), retry))
    assert receiver.peers == {new.key} and not receiver.probes


def test_decode_first_shutdown_retires_session_and_connections(peers):
    sender, receiver = peers
    p, d = sender.service, receiver.service
    p.peers.retire = AsyncMock()
    asyncio.run(sender.detach(d.node, p.node.key))
    p.peers.retire.assert_awaited_once_with(d.node.key)
    d.requests, d.gated, d.pins.active, d.cache.tiering = {}, False, False, None
    writer = Mock()
    d.listener.wait_closed = AsyncMock()

    async def accepted():
        await asyncio.sleep(0)
        writer.close.assert_called_once()
        d.connections.pop(writer)

    async def stop():
        d.connections = {writer: asyncio.create_task(accepted())}
        await Service.close(d)
        assert not d.connections

    asyncio.run(stop())
    d.listener.wait_closed.assert_awaited_once()


def test_probe_slots_are_disjoint_for_mixed_sender_widths(peers):
    sender, receiver = peers
    p, d = sender.service, receiver.service
    d.node = msgspec.structs.replace(d.node, topology=Topology.for_tp(8, 1))
    other = SimpleNamespace(node_id="other")
    p.config.prefill = (other, p.endpoint)
    p.progress.wait = AsyncMock(return_value=Mock())
    runtime = Mock()
    widths = []
    for count, role in [(8, "decode"), (16, "prefill")]:
        probe_regions(runtime, [Mock(rank=n) for n in range(count)], Mock(role=role, peer_capacity=3))
        widths.append(runtime.alloc_tensor.call_args.args[0][0])
    assert widths[1] == 64
    asyncio.run(sender._probe(d.node))
    plan = p.worker.await_args.args[1]
    assert max(c.destination_offset + c.length for c in plan.copies) <= widths[0]
    assert min(c.destination_offset for c in plan.copies) >= 16 * 64
