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
import logging
import os
from pathlib import Path
import ssl

from .hccs import PROBE, PROBE_WIDTH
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
        self.lock = asyncio.Lock()

    def _record(self, receiver):
        # One non-secret receipt per configured pair, outside the TLS key directory.
        root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        return root / "pypto-serving/hccs" / digest((self.service.node.node_id, receiver[0]))

    def receipt(self, receiver):
        if self.unmapped.get(receiver[0]) == receiver:
            return _receipt(self.service.node.key, receiver)
        try:
            return self._record(receiver).read_text(encoding="ascii")
        except FileNotFoundError:
            return None

    def authenticate(self, peer, writer):
        endpoint = self.service.config.endpoint(peer.role, peer.node_id)
        names = writer.get_extra_info("peercert")["subjectAltName"]
        if not any(kind in ("DNS", "IP Address") and host == endpoint.host for kind, host in names):
            raise ValueError("HCCS certificate does not match configured peer")

    async def lend(self, peer, reader, writer, receipt):
        """Before disclosing the D registry, retain it through explicit peer unmap."""
        service = self.service
        key = peer.key
        permit = "in:" + digest(key)
        probe = object()  # A late reply from a prior socket must not consume a new permit.
        async with self.lock:
            if service.closing:
                raise NodeUnavailable("Decode is stopping")
            for old in tuple(self.peers):
                if old[0] != key[0]:
                    continue
                if receipt == _receipt(old, service.node.key):
                    await self._finish_probe(old)
                    self.peers.remove(old)
                elif old != key:
                    raise NodeUnavailable("previous Fabric sender has not detached")
            if not (await service.worker("reserve_write", dict(key=permit)))["admitted"]:
                raise NodeUnavailable("Decode transfer lane is busy")
            self.probes[key] = probe
            self.peers.add(key)
        await send(writer, dict(node=service.node, registry=service.registry))
        proof = await asyncio.wait_for(receive(reader), service.config.handoff_timeout)
        detached = proof == {"unmapped": _receipt(key, service.node.key)}
        if not detached and proof != {"verified": digest((key, service.node.key))}:
            raise ValueError("mismatched Fabric probe acknowledgement")
        async with self.lock:
            if self.probes.get(key) is not probe:
                raise NodeUnavailable("Fabric sender retired")
            await self._finish_probe(key)
            if detached:
                self.peers.remove(key)
        if detached:
            await send(writer, dict(detached=service.node.key))
        return not detached

    async def _finish_probe(self, key):
        if key in self.probes:
            await self.service.worker("release_write", dict(key="in:" + digest(key)))
            del self.probes[key]

    async def install(self, peer, registry, reader, writer):
        """Run one real, disjoint scratch write per possible rank pair before begin."""
        service = self.service
        node = service.node
        if any(region["boot"] != peer.boot for region in registry["regions"]):
            raise ValueError("Fabric registry does not match the Decode boot")
        for previous in tuple(self.peers):
            if previous[0] == peer.node_id and previous != peer.key:
                if previous[1] == peer.boot:
                    raise ValueError("Fabric registry changed within boot")
                await service.worker("detach", previous)
                self.peers.remove(previous)
        self.unmapped.pop(peer.node_id, None)
        self.peers.add(peer.key)
        try:
            await service.worker("install", registry)
            pairs = await self._probe(peer)
        except (TransferError, NodeUnavailable) as exc:
            if isinstance(exc, TransferError) and exc.uncertain:
                raise
            # A known failure on one rank can leave other ranks mapped.
            # A lost acknowledgement is retried on the next authenticated hello.
            await service.worker("detach", peer.key)
            self.unmapped[peer.node_id] = peer.key
            await send(writer, dict(unmapped=_receipt(node.key, peer.key)))
            ack = await asyncio.wait_for(receive(reader), service.config.handoff_timeout)
            if ack != {"detached": list(peer.key)}:
                raise ValueError("stale Fabric probe retirement acknowledgement") from exc
            del self.unmapped[peer.node_id]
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
        slot = service.config.prefill.index(service.endpoint) * node.topology.ranks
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
        completion.check(job, ())
        return len(mapping)

    async def detach(self, peer, target):
        if tuple(target) != self.service.node.key:
            if (self.service.role == "prefill" and len(target) == 3 and target[0] == self.service.node.node_id
                    and self.receipt(peer.key) == _receipt(target, peer.key)):
                return
            raise ValueError("stale HCCS detach target")
        async with self.lock:
            if self.service.role == "prefill":
                await self.service.worker("detach", peer.key)
                if peer.key in self.peers:
                    # D initiated retirement. Its connection can lose our reply.
                    self.unmapped[peer.node_id] = peer.key
            else:
                await self._finish_probe(peer.key)
            self.peers.discard(peer.key)

    async def _notify(self, key):
        service = self.service
        role = "decode" if service.role == "prefill" else "prefill"
        endpoint = service.config.endpoint(role, key[0])
        reader, writer = await asyncio.open_connection(endpoint.host, endpoint.control_port, ssl=self.client)
        try:
            await send(writer, dict(node=service.node, detach=key))
            if tuple((await receive(reader))["detached"]) != key:
                raise ValueError("stale HCCS detach acknowledgement")
            async with self.lock:
                await self._finish_probe(key)
                self.unmapped.pop(key[0], None)
                self.peers.discard(key)
        finally:
            writer.close()

    async def close(self):
        # P notifies D only after all local owners have unmapped. D must hear
        # that confirmation (or request it here) before releasing its exports.
        async with self.lock:
            if self.service.role == "prefill":
                await self.service.worker("release")
        for key in tuple(self.peers):
            if key not in self.peers:
                continue
            try:
                await asyncio.wait_for(self._notify(key), self.service.config.handoff_timeout)
            except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError):
                if key not in self.peers:  # Simultaneous shutdown completed via the inbound path.
                    continue
                if self.service.role == "decode":
                    raise RuntimeError("cannot release Fabric exports without Prefill unmap confirmation")
                self.unmapped[key[0]] = key
                logger.warning("Prefill unmapped Fabric buffers but could not notify Decode %s", key[0])
        # Only a drained Prefill can leave receipts for a later boot.
        for key in self.unmapped.values():
            record = self._record(key)
            record.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            record.write_text(_receipt(self.service.node.key, key), encoding="ascii")
