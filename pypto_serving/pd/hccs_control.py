# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Authenticate Fabric handle exchange and confirm unmap before dropping D leases."""

import asyncio
from contextlib import AsyncExitStack, suppress
from ipaddress import ip_address
import logging
import os
from pathlib import Path
import ssl
from tempfile import NamedTemporaryFile

from .hccs import PROBE, PROBE_RANKS, PROBE_WIDTH
from .protocol import Binding, Copy, NodeUnavailable, Plan, digest, receive, send
from .transfer import TransferError

logger = logging.getLogger(__name__)


def _receipt(sender, receiver):
    return digest(("unmapped", sender, receiver))


def _context(directory, server):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=directory / "ca.pem")
    ctx.load_cert_chain(directory / "cert.pem", directory / "key.pem")
    return ctx


class FabricPeers:
    """The D registry is a capability. Only configured, authenticated peers may receive it."""

    def __init__(self, service):
        root = os.environ.get("PYPTO_PD_HCCS_TLS_DIR")
        if not root:
            raise ValueError("HCCS requires PYPTO_PD_HCCS_TLS_DIR")
        self.service = service
        self.client = _context(Path(root), False)
        self.server = _context(Path(root), True)
        self.peers = set()
        self.probes = {}
        self.unmapped = {}  # Last confirmed, unacknowledged unmap per Decode endpoint.
        endpoints = service.config.decode if service.role == "prefill" else service.config.prefill
        self.locks = {endpoint.node_id: asyncio.Lock() for endpoint in endpoints}
        state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        self.records = state / "pypto-serving/hccs"

    def _record(self, receiver):
        return self.records / digest((self.service.node.node_id, receiver[0]))

    def receipt(self, receiver):
        try:
            return self._record(receiver).read_text(encoding="ascii")
        except FileNotFoundError:
            return None

    def _persist(self, key):
        self.records.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.records, delete=False) as f:
            try:
                f.write(_receipt(self.service.node.key, key).encode("ascii"))
                f.flush()
                os.fsync(f.fileno())
                os.replace(f.name, self._record(key))
            finally:
                Path(f.name).unlink(missing_ok=True)

    def authenticate(self, peer, writer):
        host = self.service.config.endpoint(peer.role, peer.node_id).host
        names = (writer.get_extra_info("peercert") or {}).get("subjectAltName", ())
        try:
            addr = ip_address(host)
        except ValueError:
            matched = any(kind == "DNS" and name.lower() == host.lower() for kind, name in names)
        else:
            matched = any(kind == "IP Address" and ip_address(name) == addr for kind, name in names)
        if not matched:
            raise ValueError("HCCS certificate does not match configured peer")

    def _peer(self, node_id):
        return next((key for key in self.peers if key[0] == node_id), None)

    async def lend(self, peer, reader, writer, hello):
        """Before disclosing the D registry, retain it through explicit peer unmap."""
        service = self.service
        key = peer.key
        receipt = hello.get("unmapped")
        probe = object()  # A late reply from a prior socket must not consume a new permit.
        lock = self.locks[peer.node_id]
        async with lock:
            if service.closing:
                raise NodeUnavailable("Decode is stopping")
            old = self._peer(peer.node_id)
            if old and old != key:
                proofs = receipt, hello.get("retired")
                if old[1] == peer.boot or _receipt(old, service.node.key) not in proofs:
                    raise NodeUnavailable("previous Fabric sender has not detached")
                await self._finish(old)
            if key in self.probes:
                # Reuse the held permit only after P confirmed the previous unmap.
                # Replacing the token fences a late acknowledgement on the old socket.
                if receipt != _receipt(key, service.node.key):
                    raise NodeUnavailable("previous Fabric probe has not retired")
            elif not (await service.worker("reserve_write", dict(key="in:" + digest(key))))["admitted"]:
                raise NodeUnavailable("Decode transfer lane is busy")
            self.probes[key] = probe
            self.peers.add(key)
        await send(writer, dict(node=service.node, registry=service.registry))
        proof = await asyncio.wait_for(receive(reader), service.config.handoff_timeout)
        detached = proof == {"unmapped": _receipt(key, service.node.key)}
        if not detached and proof != {"verified": digest((key, service.node.key))}:
            raise ValueError("mismatched Fabric probe acknowledgement")
        async with lock:
            if self.probes.get(key) is not probe:
                raise NodeUnavailable("Fabric sender retired")
            await self._finish(key, keep_peer=not detached)
        if detached:
            await send(writer, dict(detached=service.node.key))
        return not detached

    async def _finish(self, key, *, keep_peer=False):
        """Caller holds the lock. Only a successful probe keeps the export lease."""
        if key in self.probes:
            await self.service.worker("release_write", dict(key="in:" + digest(key)))
            del self.probes[key]
        if not keep_peer:
            self.peers.discard(key)

    async def _unmap(self, key):
        await self.service.worker("detach", key)
        if key in self.peers:
            # Keep outbound retirement pending until D acknowledges or P drains.
            self.unmapped[key[0]] = key

    async def offer(self, peer):
        """Track disclosure before sending hello, even if D's registry reply is lost."""
        previous = self._peer(peer.node_id)
        if previous:
            if previous != peer.key and previous[1] == peer.boot:
                raise ValueError("Fabric registry changed within boot")
            # PeerPool opens a fresh socket only after the old session retires.
            # The worker still has to rule out active or uncertain native writes.
            await self._unmap(previous)
            self.peers.remove(previous)
        # Settle an older boot before this one can owe a receipt. A lost
        # recovery ACK leaves the original file intact across any restart.
        retired = self.receipt(peer.key)
        if retired is not None:
            await self._notify(peer.key, retired=retired)
            self._record(peer.key).unlink(missing_ok=True)
        self.peers.add(peer.key)
        retry = self.unmapped.get(peer.node_id) == peer.key
        return dict(unmapped=_receipt(self.service.node.key, peer.key) if retry else None)

    async def install(self, peer, registry, reader, writer):
        """Run one real, disjoint scratch write per possible rank pair before begin."""
        service = self.service
        node = service.node
        self.unmapped.pop(peer.node_id, None)
        try:
            if any(region["boot"] != peer.boot for region in registry["regions"]):
                raise ValueError("Fabric registry does not match the Decode boot")
            await service.worker("install", registry)
            pairs = await self._probe(peer)
        except (TransferError, NodeUnavailable, ValueError, KeyError) as exc:
            if isinstance(exc, TransferError) and exc.uncertain:
                raise
            # A known failure on one rank can leave other ranks mapped.
            # A lost acknowledgement is retried on the next authenticated hello.
            await self._unmap(peer.key)
            await send(writer, dict(unmapped=_receipt(node.key, peer.key)))
            await self._ack(reader, peer.key)
            self.peers.remove(peer.key)
            raise
        await send(writer, dict(verified=digest((node.key, peer.key))))
        logger.info("HCCS link verified pairs=%d peer=%s", pairs, peer.node_id)

    async def _probe(self, peer):
        service = self.service
        node = service.node
        mapping = tuple(sorted({pair for src in range(len(node.topology.groups))
                                for dst in range(len(peer.topology.groups))
                                for pair in service.adapter.mapping(node.topology, peer.topology, src, dst)}))
        slot = service.config.prefill.index(service.endpoint) * PROBE_RANKS
        copies = tuple(Copy(PROBE, i, j, 0, (slot + i) * PROBE_WIDTH, PROBE_WIDTH) for i, j in mapping)
        plan = Plan(Binding.create(node, peer, {}), "", 0, 0, 0, False, mapping, copies, ())
        job = digest(plan)
        if not (await service.worker("reserve_write", dict(key="out:" + job)))["admitted"]:
            raise NodeUnavailable("Prefill transfer lane is busy")
        try:
            submitted = await service.worker("submit", plan)
        except TransferError as exc:
            if not exc.uncertain:
                await service.worker("release_write", dict(key="out:" + job))
            raise
        completion = await service.progress.wait(submitted)
        try:
            completion.check(job, ())
        except ValueError as exc:
            raise TransferError("unconfirmed Fabric probe completion", uncertain=True) from exc
        return len(mapping)

    async def detach(self, peer, target, retired=None):
        if tuple(target) != self.service.node.key:
            if (self.service.role == "prefill" and len(target) == 3 and target[0] == self.service.node.node_id
                    and self.receipt(peer.key) == _receipt(target, peer.key)):
                return
            raise ValueError("stale HCCS detach target")
        async with self.locks[peer.node_id]:
            if retired is not None:
                old = self._peer(peer.node_id)
                if old is None:
                    return
                if (self.service.role != "decode" or old[1] == peer.boot
                        or retired != _receipt(old, self.service.node.key)):
                    raise ValueError("stale Fabric unmap receipt")
                return await self._finish(old)
            if self.service.role == "prefill":
                await self.service.peers.retire(peer.key)
                await self._unmap(peer.key)
            await self._finish(peer.key)

    async def _ack(self, reader, key, **proof):
        ack = await asyncio.wait_for(receive(reader), self.service.config.handoff_timeout)
        if ack != {"detached": list(key), **proof}:
            raise ValueError("stale HCCS detach acknowledgement")
        self.unmapped.pop(key[0], None)

    async def _notify(self, key, **proof):
        service = self.service
        role = "decode" if service.role == "prefill" else "prefill"
        endpoint = service.config.endpoint(role, key[0])
        reader, writer = await asyncio.open_connection(endpoint.host, endpoint.control_port, ssl=self.client)
        try:
            await send(writer, dict(node=service.node, detach=key, **proof))
            await self._ack(reader, key, **proof)
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def close(self):
        # P notifies D only after all local owners have unmapped. D must hear
        # that confirmation (or request it here) before releasing its exports.
        # Service has stopped admitting connections. Drain all peer operations
        # before release, then drop the locks before any reciprocal notification.
        async with AsyncExitStack() as stack:
            for lock in self.locks.values():
                await stack.enter_async_context(lock)
            if self.service.role == "prefill":
                await self.service.worker("release")
        for key in tuple(self.peers):
            if key not in self.peers:
                continue
            try:
                await asyncio.wait_for(self._notify(key), self.service.config.handoff_timeout)
                async with self.locks[key[0]]:
                    await self._finish(key)
            except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError):
                if key not in self.peers:  # Simultaneous shutdown completed via the inbound path.
                    continue
                if self.service.role == "decode":
                    raise RuntimeError("cannot release Fabric exports without Prefill unmap confirmation")
                self.unmapped[key[0]] = key
                logger.warning("Prefill unmapped Fabric buffers but could not notify Decode %s", key[0])
        # Only a drained Prefill can leave receipts for a later boot.
        for key in self.unmapped.values():
            self._persist(key)
