# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Warm the actual P/D write path before the Router admits a pair."""

import asyncio

from .protocol import Binding, Copy, NodeUnavailable, Plan, digest
from .transfer import TransferError

PROBE = "link_probe"
PROBE_WIDTH = 64
PROBE_RANKS = 16  # Each A3 Prefill endpoint can have either 8 or 16 senders.


def probe_regions(runtime, owners, settings):
    """Keep link checks disjoint from KV pages and from other Prefill nodes."""
    import torch

    if len(owners) > PROBE_RANKS:
        raise ValueError("topology exceeds the A3 probe stride")
    slots = 1 if settings.role == "prefill" else PROBE_RANKS * settings.peer_capacity
    zeros = torch.zeros(PROBE_WIDTH * slots, dtype=torch.uint8)
    return tuple(owner.register(runtime, runtime.alloc_tensor(
        zeros.shape, zeros.dtype, init=zeros, worker_id=owner.rank, exportable=True), PROBE)
        for owner in owners)


def supports_link_probe(provider):
    return provider in ("mooncake", "hccs")


def probe_plan(service, peer):
    node = service.node
    mapping = tuple(sorted({pair for src in range(len(node.topology.groups))
                            for dst in range(len(peer.topology.groups))
                            for pair in service.adapter.mapping(node.topology, peer.topology, src, dst)}))
    slot = service.config.prefill.index(service.endpoint) * PROBE_RANKS
    copies = tuple(Copy(PROBE, i, j, 0, (slot + i) * PROBE_WIDTH, PROBE_WIDTH) for i, j in mapping)
    return Plan(Binding.create(node, peer, {}), "", 0, 0, 0, False, mapping, copies, ())


class LinkVerifier:
    """Use a pooled Fabric session or a short-lived Mooncake probe socket."""

    def __init__(self, service):
        self.service = service
        self.verified = {}
        self.lock = asyncio.Lock()
        self.active = {}  # Each configured P has a disjoint probe region on D.
        self.orphans = {}
        self.expired = set()
        self.stops = {}

    async def verify(self, expected, peer):
        service = self.service
        if service.role != "prefill" or not supports_link_probe(service.config.provider):
            raise ValueError("only A3 Prefill initiates link verification")
        if not service.is_ready() or service.node.key != expected or not service.node.compatible(peer):
            raise NodeUnavailable("PD identities changed before link verification")
        service.config.endpoint("decode", peer.node_id)
        if service.fabric:
            # The normal TLS handshake probes every legal rank pair. Reuse its
            # mappings and wait for D to acknowledge that handshake as well.
            async with service.peers.use(peer.key, lambda: service.connect(peer)) as session:
                await asyncio.wait_for(session.call("link_ready", {}), service.config.handoff_timeout)
                if session.closed or not service.is_ready():
                    raise NodeUnavailable("HCCS session retired during verification")
                if self.verified.get(peer.node_id) is not session:
                    self.verified[peer.node_id] = session
                    session.task.add_done_callback(lambda _: self.disconnect(peer, session))
            return
        async with self.lock:
            if not service.is_ready():
                raise NodeUnavailable("Prefill is stopping")
            self.verified.pop(peer.node_id, None)
            pending = self.stops.get(peer.node_id)
            if pending is not None:
                identity, plan_digest = pending
                if identity == peer.key:
                    cleanup = await self.service.connect(peer, link_only=True, install=False)
                    try:
                        await self._send_probe_stop(peer, cleanup, plan_digest)
                    finally:
                        await cleanup.close()
                else:
                    self.stops.pop(peer.node_id)
            session = await service.connect(peer, link_only=True)
            try:
                await self._probe(peer, session)
                self.verified[peer.node_id] = peer.key
            finally:
                await session.close()

    async def _probe(self, peer, session):
        service = self.service
        plan = probe_plan(service, peer)
        plan_digest = digest(plan)
        permit = dict(key="out:" + plan_digest)
        if not (await service.worker("reserve_write", permit))["admitted"]:
            raise NodeUnavailable("Prefill transfer lane is busy")
        stopped, verified = True, False
        try:
            await asyncio.wait_for(session.call("link_begin", dict(plan_digest=plan_digest)),
                                   service.config.handoff_timeout)
            stopped = False
            job = await service.worker("submit", plan)
            completion = await service.progress.wait(job)
            completion.check(plan_digest, ())
            stopped = verified = True
        except TransferError as exc:
            stopped = stopped or not exc.uncertain
            raise
        finally:
            if stopped:
                self.stops[peer.node_id] = (peer.key, plan_digest)
                try:
                    await service.worker("release_write", permit)
                except BaseException:
                    service.gated = True
                    await self._send_probe_stop(peer, session, plan_digest)
                    raise
                await self._send_probe_stop(peer, session, plan_digest, verified=verified)
            else:
                # Retain both permits while the native stop is unknown.
                service.gated = True

    async def _send_probe_stop(self, peer, session, plan_digest, *, verified=False):
        # A stop also retires a failed write. Only a checked completion proves connectivity.
        await asyncio.wait_for(session.call("link_end", dict(plan_digest=plan_digest, verified=verified)),
                               self.service.config.handoff_timeout)
        self.stops.pop(peer.node_id)

    async def control(self, peer, operation, payload, closed):
        if operation not in ("link_begin", "link_end"):
            raise ValueError("unknown link probe operation")
        plan_digest = payload["plan_digest"]
        owner = peer.key, plan_digest
        permit = dict(key="in:" + plan_digest)
        name = peer.node_id
        async with self.lock:
            if operation == "link_end":
                if owner in self.expired:
                    await self.service.worker("release_write", permit)
                    self.expired.remove(owner)
                elif self.active.get(name) == owner:
                    await self.service.worker("release_write", permit)
                    del self.active[name]
                    timer = self.orphans.pop(name, None)
                    if timer is not None:
                        timer.cancel()
                    if payload.get("verified") is True:
                        self.verified[name] = peer.key
                elif payload.get("verified") is True:
                    raise ValueError("link completion does not match the active probe")
                return
            if closed.is_set() or not self.service.is_ready() or name in self.active:
                raise NodeUnavailable("Decode link probe buffer is unavailable")
            self.verified.pop(name, None)
            self.active[name] = owner
            try:
                admitted = (await self.service.worker("reserve_write", permit))["admitted"]
            except TransferError as exc:
                if not exc.uncertain:
                    del self.active[name]
                raise
            if not admitted:
                del self.active[name]
                raise NodeUnavailable("Decode transfer lane is busy")
            if closed.is_set() or not self.service.is_ready():
                await self.service.worker("release_write", permit)
                del self.active[name]
                raise NodeUnavailable("Decode link probe buffer is unavailable")

    def orphan(self, peer, plan_digest, timeout):
        name, owner = peer.node_id, (peer.key, plan_digest)
        if self.active.get(name) == owner and name not in self.orphans:
            self.orphans[name] = asyncio.create_task(self._expire(name, owner, timeout))

    async def _expire(self, name, owner, timeout):
        await asyncio.sleep(timeout)
        async with self.lock:
            if self.active.get(name) == owner:
                # Reuse only this P's dedicated scratch. Keep its maintenance
                # fence until the matching stop arrives or the receiver closes.
                self.expired.add(self.active.pop(name))
                del self.orphans[name]

    def disconnect(self, peer, connection):
        if self.verified.get(peer.node_id) is connection:
            del self.verified[peer.node_id]
