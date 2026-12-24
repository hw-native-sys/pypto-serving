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
from pypto_serving.pd.planner import inspect_copies
from pypto_serving.pd.protocol import Copy
from pypto_serving.pd.transfer import TransferError
from pypto_serving.pd.worker import WorkerRuntime, WorkerSettings


@dataclass(frozen=True)
class Export:
    device_id: int = 5
    superpod_id: int = 7
    logical_bytes: int = 512
    mapping_bytes: int = 1024
    shareable_handle: int = 0
    fabric_handle: bytes = b"h" * 128

    @property
    def handle_type(self):
        return "fabric" if self.superpod_id != -1 else "ipc"


@pytest.fixture
def buffers(monkeypatch):
    source = ct.create_string_buffer(bytes(range(256)) * 2, 512)
    target = ct.create_string_buffer(512)
    mapping = Mock(base=ct.addressof(target))
    sdk = SimpleNamespace(BufferExport=Export, BufferExportError=RuntimeError, BufferImportError=LookupError,
                          BufferMapping=Mock(return_value=mapping))
    monkeypatch.setitem(sys.modules, "simpler.buffer_export", sdk)
    monkeypatch.setattr(hccs.os, "pidfd_open", Mock(), raising=False)
    acl = Mock()
    acl.aclrtCreateStream.return_value = acl.aclrtSynchronizeStream.return_value = acl.aclrtDestroyStream.return_value = 0

    def copy(dst, dp, src, sp, size, rows, kind, stream):
        assert kind == 3
        for row in range(rows):
            ct.memmove(dst + row * dp, src + row * sp, size)
        return 0

    acl.aclrtMemcpy2dAsync.side_effect = copy
    acl.aclrtMemcpyAsync.side_effect = lambda d, n, s, m, *args: copy(d, n, s, m, n, 1, *args)
    monkeypatch.setattr(hccs.ct, "CDLL", lambda _: acl)
    monkeypatch.setattr(hccs, "acl_function", lambda lib, name, *params:
                        ct.CFUNCTYPE(ct.c_int, *params)(getattr(lib, name)))
    sender = hccs.HCCS("p")
    sender.check_source(Export())
    assert not sender.register("p", 0, "kv", ct.addressof(source), 256).handle
    return sender, source, target, sdk, acl


def test_shared_views_and_partial_rows(buffers):
    sender, source, target, sdk, acl = buffers
    hccs.HCCS.check_available()
    receiver = hccs.FabricReceiver("d", 1)
    receiver.start(5)
    owner, backing = Mock(), object()
    owner.export_buffer.return_value = Export()
    regions = [receiver.register(owner, SimpleNamespace(buffer=backing, byte_offset=offset, nbytes=256), name)
               for name, offset in (("kv", 64), ("state", 0))]
    assert owner.export_buffer.call_count == 1
    sender.register("p", 0, "state", ct.addressof(source) + 64, 256)
    sender.install(regions)
    assert not sdk.BufferMapping.called
    rows = [Copy("kv", 0, 1, i, i, 32) for i in (0, 64, 128)]
    sender.write("d", rows)
    sender.write("d", [Copy("state", 0, 1, 0, 0, 4)])
    expected = bytearray(512)
    for i in (0, 64, 128):
        expected[64 + i:96 + i] = source[i:i + 32]
    expected[:4] = source[64:68]
    assert target.raw == expected
    sdk.BufferMapping.assert_called_once_with(Export())
    assert acl.aclrtMemcpy2dAsync.call_count == acl.aclrtMemcpyAsync.call_count == 1
    assert acl.aclrtSynchronizeStream.call_count == 2
    sender.detach("d")
    sender.install([hccs.fabric_region("new", 1, "kv", Export(), 5, 0, 256)])
    sdk.BufferMapping.return_value.close.assert_called_once()
    with pytest.raises(KeyError):
        sender.write("d", rows)
    sender.release()
    receiver.release()
    receiver.close()
    owner.release_export.assert_called_once_with(Export())


def test_registration_and_write_fences(buffers):
    sender, _, _, sdk, acl = buffers
    for export in (Export(superpod_id=-1), Export(device_id=1), Export(fabric_handle=b""), Export(logical_bytes=64)):
        with pytest.raises(ValueError):
            hccs.fabric_region("d", 1, "kv", export, 5, 0, 256)
    with pytest.raises(ValueError, match="SuperPoD"):
        sender.install([hccs.fabric_region("d", 1, "kv", Export(superpod_id=8), 5, 0, 256)])
    sender.install([hccs.fabric_region("d", 1, "kv", Export(), 5, 0, 256)])
    row = Copy("kv", 0, 1, 0, 0, 32)
    with pytest.raises(ValueError):
        sender.write("d", [row, Copy("kv", 0, 1, 64, 224, 64)])
    assert not acl.aclrtMemcpyAsync.called
    acl.aclrtSynchronizeStream.return_value = 7
    for action in (lambda: sender.write("d", [row]), lambda: sender.detach("d"), sender.release):
        with pytest.raises(TransferError) as error:
            action()
        assert error.value.uncertain
    assert not sdk.BufferMapping.return_value.close.called


def test_native_batch_rejects_partial_submission_failure(buffers):
    sender, _, _, _, acl = buffers
    sender.install([hccs.fabric_region("d", 1, "kv", Export(), 5, 0, 256)])
    acl.aclrtMemcpyAsync.side_effect = [0, 7]
    with pytest.raises(TransferError) as error:
        sender.write("d", [Copy("kv", 0, 1, i, i, 4) for i in (0, 32, 64)])
    assert error.value.uncertain and acl.aclrtMemcpyAsync.call_count == 2
    with pytest.raises(TransferError):
        sender.detach("d")


@pytest.mark.parametrize("native", [True, False])
def test_check_copies_across_interleaved_ranks(native):
    kernel = hccs.load() if native else None
    def limits(*_):
        return 256, 256, 32, 4
    rows = (Copy("kv", 0, 0, 0, 0, 32), Copy("kv", 1, 1, 0, 0, 32), Copy("kv", 0, 0, 32, 32, 4))
    assert inspect_copies(rows, limits, split=False, native=kernel)[0, "kv"] == ((0, 36),)
    assert inspect_copies(rows, limits, split=True, native=kernel)[0, 0] == [rows[0], rows[2]]
    for split in (False, True):
        with pytest.raises(ValueError):
            inspect_copies((*rows, rows[0]), limits, split=split, native=kernel)


@pytest.mark.parametrize("incomplete", [False, True])
def test_failed_import_keeps_unconfirmed_mapping(buffers, incomplete):
    sender, _, _, sdk, acl = buffers
    sender.install([hccs.fabric_region("d", 1, "kv", Export(), 5, 0, 256)])
    sdk.BufferImportError = type("BufferImportError", (RuntimeError,), {})
    failure = sdk.BufferImportError()
    failure.mapping = Mock()
    if incomplete:
        failure.mapping.close.side_effect = RuntimeError("unmap")
    sdk.BufferMapping.side_effect = failure
    with pytest.raises(TransferError) as error:
        sender.write("d", [Copy("kv", 0, 1, 0, 0, 32)])
    assert error.value.uncertain == incomplete == bool(sender.targets["d"])
    failure.mapping.close.assert_called_once()
    assert not acl.aclrtMemcpyAsync.called


def test_detach_only_after_last_writer_and_matching_identity():
    worker = WorkerRuntime(WorkerSettings("p", "p", "hccs", 2, 2), Mock(ranks=1))
    worker.owners = [Mock(retained=[])]
    worker.peer_fingerprints["boot"] = "digest"
    worker.peers["boot"] = worker.peer_regions["boot"] = {}
    peer = ("d", "boot", "digest")
    worker.jobs["active"] = SimpleNamespace(binding=SimpleNamespace(decode=peer)), ()
    worker._detach(("d", "old", "digest"))
    with pytest.raises(ValueError, match="active"):
        worker._detach(peer)
    worker.jobs.clear()
    with pytest.raises(TransferError):
        worker._detach(("d", "boot", "other"))
    worker.owners[0].call.assert_not_called()
    worker._detach(peer)
    worker.owners[0].call.assert_called_once_with("detach", peer="boot")
    assert not worker.peers
    worker.close()


def test_receiver_requires_authenticated_unmap(monkeypatch):
    monkeypatch.setenv("PYPTO_PD_HCCS_TLS_DIR", "tls")
    monkeypatch.setattr(hccs_control, "_context", Mock())
    service = Mock(role="decode")
    service.config.handoff_timeout = 1
    service.config.endpoint.return_value.host = "host"
    holders = hccs_control.FabricPeers(service)
    peer = Mock(key=("p", "boot", "digest"))
    with pytest.raises(ValueError, match="certificate"):
        holders.authenticate(peer, Mock(get_extra_info=lambda _: {"subjectAltName": (("DNS", "other"),)}))
    holders.peers.add(peer.key)
    holders._notify = AsyncMock(side_effect=ConnectionError)
    with pytest.raises(RuntimeError, match="unmap confirmation"):
        asyncio.run(holders.close())
    assert holders.peers == {peer.key}


@pytest.fixture
def peers(monkeypatch, tmp_path):
    from pypto_serving.pd.protocol import Component, Contract, Node, Topology

    contract = Contract("test", "model", "layout", (Component("kv", "kv", "kv"),))
    p = Node("p", "prefill", "pboot", contract, "p1", Topology.for_tp(16, 4), "hccs")
    d = Node("d", "decode", "dboot", contract, "d1", Topology.for_tp(16, 1), "hccs")
    monkeypatch.setenv("PYPTO_PD_HCCS_TLS_DIR", "tls")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(hccs_control, "_context", Mock())
    monkeypatch.setattr(hccs_control, "send", AsyncMock())
    monkeypatch.setattr(hccs_control, "receive", AsyncMock())
    return p, d


@pytest.mark.parametrize("failure", ["safe", "rejected", "uncertain", "unmap"])
def test_probe_requires_real_completion_before_first_handoff(peers, failure):
    from pypto_serving.pd.planner import rank_mapping

    p, d = peers
    service = Mock(node=p, role=p.role)
    service.config.prefill = (service.endpoint,)
    service.config.handoff_timeout = 1
    service.adapter.mapping = rank_mapping
    submit = [TransferError("rejected"), None] if failure == "rejected" else ["job"]
    detach = TransferError("unmap", uncertain=True) if failure == "unmap" else None
    service.worker = AsyncMock(side_effect=[None, {"admitted": True}, *submit, detach])
    service.progress.wait = AsyncMock(side_effect=TransferError("failed", uncertain=failure == "uncertain"))
    hccs_control.receive.return_value = {"detached": list(d.key)}
    sender = hccs_control.FabricPeers(service)
    with pytest.raises(TransferError):
        asyncio.run(sender.install(d, {"regions": [{"boot": d.boot}]}, Mock(), Mock()))
    plan = service.worker.await_args_list[2].args[1]
    assert plan.mapping == tuple(sorted((group * 4 + rank % 4, rank) for group in range(4) for rank in range(16)))
    assert len({(c.destination_rank, c.destination_offset) for c in plan.copies}) == 64
    assert all(c.component == hccs.PROBE and c.length == 64 for c in plan.copies)
    ops = [call.args[0] for call in service.worker.await_args_list]
    if failure in ("uncertain", "unmap"):
        assert sender.peers == {d.key} and not sender.unmapped
        assert ("detach" in ops) == (failure == "unmap")
        hccs_control.send.assert_not_awaited()
        return
    assert ops[-1] == "detach" and ("release_write" in ops) == (failure == "rejected")
    assert not sender.peers
    hccs_control.receive.return_value = hccs_control.send.await_args.args[1]
    receiver = _holders(d)
    assert not asyncio.run(receiver.lend(p, Mock(), Mock(), None))
    assert not receiver.peers and not receiver.probes


def _holders(node):
    service = Mock(node=node, role=node.role, closing=False, worker=AsyncMock(return_value={"admitted": True}))
    service.config.handoff_timeout = 1
    return hccs_control.FabricPeers(service)


@pytest.mark.parametrize("initiator", ["prefill", "decode"])
def test_lost_shutdown_notice_only_recovers_the_unmapped_boot_pair(peers, initiator):
    from pypto_serving.pd.protocol import NodeUnavailable, digest

    p, d = peers
    sender = _holders(p)
    sender.peers.add(d.key)
    sender._notify = AsyncMock(side_effect=ConnectionError)
    sender.service.worker.side_effect = TransferError("unmap", uncertain=True)
    with pytest.raises(TransferError):
        asyncio.run(sender.close())
    assert sender.receipt(d.key) is None
    sender.service.worker.side_effect = None
    if initiator == "decode":
        asyncio.run(sender.detach(d, p.key))
    asyncio.run(sender.close())
    new = msgspec.structs.replace(p, boot="new", registry="p2")
    restarted = _holders(new)
    asyncio.run(restarted.detach(d, p.key))
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(restarted.detach(d, (p.node_id, p.boot, "other")))
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(restarted.detach(msgspec.structs.replace(d, boot="other"), p.key))
    receiver = _holders(d)
    receiver.peers.add(p.key)
    with pytest.raises(NodeUnavailable):
        asyncio.run(receiver.lend(new, Mock(), Mock(), "wrong"))
    assert receiver.peers == {p.key}
    hccs_control.receive.return_value = {"verified": digest((new.key, d.key))}
    assert asyncio.run(receiver.lend(new, Mock(), Mock(), restarted.receipt(d.key)))
    assert receiver.peers == {new.key} and not receiver.probes
