# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The single P-push handoff path. Cache ownership remains in Serving."""

import asyncio
from collections import OrderedDict
from contextlib import aclosing, suppress
from dataclasses import dataclass, field, replace
import logging

import msgspec

from pypto_serving.config.types import GenerateConfig
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.memory.kv_cache import KVCacheCapacityError
from pypto_serving.serving.memory.tiering.cache import RestoreCancelled
from pypto_serving.tools.profile import profile_span
from pypto_serving.serving.reasoning import OutputParserSpec
from pypto_serving.tools.observe import record, span
from .admission import DFirst
from .load_balancing import decode_partition_load
from .planner import (Geometry, SourcePins, inspect_copies, merge_ranges, page_indices, physical,
                      plan_chunk, rolling_bounds)
from .protocol import (DECODE_RESERVATION, Binding, CapacityExhausted, Completion, Continuation,
                       Node, NodeUnavailable, Placement, Plan, RequestCancelled, Topology, decode, digest,
                       receive, send)
from .session import PeerPool, Session
from .link import LinkVerifier
from .transfer import SubmitRejected, TransferError, provider_class

logger = logging.getLogger(__name__)

# One confirmed chunk can be queued ahead of the two pending compute results.
PREFILL_CHUNK_QUEUE_CAPACITY = 3
_SLOW_WORKER_RPC_MS = 50.0
QUARANTINE_RECLAIM_SECONDS = 600


class PrefillReplay(TransferError):
    def __init__(self, request_id, *, uncertain=False):
        message = ("Prefill transfer completion is unknown" if uncertain
                   else "Prefill transfer failed after a confirmed native drain")
        super().__init__(message, uncertain=uncertain)
        self.request_id = request_id


class ExecutionError(RuntimeError):
    """Decode failed after handoff; this does not imply an uncertain transfer."""

    def __init__(self, request_id):
        self.request_id = request_id
        super().__init__(f"Decode execution failed for request {request_id}")


@dataclass
class Request:
    binding: Binding
    http: asyncio.Event = field(default_factory=asyncio.Event)
    prepared: asyncio.Event = field(default_factory=asyncio.Event)
    transferred: asyncio.Event = field(default_factory=asyncio.Event)
    source_done: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: bool = False
    continuation: object = None
    prefix: object = None
    reservation: object = None
    pending: object = None
    pending_digest: str | None = None
    deferred_commit: tuple[dict, str] | None = None
    error: Exception | None = None
    chunk: int = 0
    produced_chunks: int = 0
    end: int = 0
    p_hit: int = 0
    task: object = None
    response_closed: bool = False
    mapping: tuple = ()
    normalized_digest: str = ""
    control_closed: asyncio.Event | None = None
    awaiting_begin: asyncio.Event | None = None
    state_task: object = None
    completing: bool = False
    validating: bool = False
    state_discard: asyncio.Task | None = None
    state_slots: dict = field(default_factory=dict)
    admitted: bool = False
    worker_release_ack: asyncio.Event = field(default_factory=asyncio.Event)
    retired: asyncio.Event | None = None
    completion_source: str | None = None
    transfer_permit: str | None = None
    quarantine_task: asyncio.Task | None = None
    quarantine_expired: bool = False


class Service:
    native = None

    def __init__(self, config, endpoint, role, adapter, core, progress):
        self.config, self.endpoint, self.role = config, endpoint, role
        self.adapter, self.core, self.progress = adapter, core, progress
        self.cache = core.kv_cache_manager
        self.admission = DFirst()
        self.requests, self.terminal = {}, OrderedDict()
        if role == "decode":
            self.cache.dplb_partition_load = lambda tokens=0: decode_partition_load(
                self.cache, self.requests, tokens)
        self.peers = PeerPool(len(config.prefill) + len(config.decode))
        self.pins = SourcePins(self.cache)
        self.chunks = {}
        self.node = None
        self.registry = None
        self.gated = False
        self.closing = False
        self.expired_receives: dict[str, tuple[Binding, str]] = {}
        self.listener = None
        self.connections = {}
        self._installed_peers = {}
        self._retired_peers = set()
        self._install_locks = {}
        self.links = LinkVerifier(self)
        self.preflight = None
        self.fabric = None
        if getattr(config, "provider", None) == "hccs":
            from .hccs_control import FabricPeers
            from .hccs_native import load
            self.fabric = FabricPeers(self)
            self.native = load()

    async def worker(self, operation, value=None):
        with span(logger, "pd.worker.encode", log=False, thread_cpu=True, operation=operation) as timing:
            payload = msgspec.msgpack.encode(value) if value is not None else b""
        outcome = "completed"
        op_timing = {}
        try:
            with span(logger, "pd.worker." + operation, log=False, encode_ms=timing["duration_ms"],
                      encode_thread_cpu_ms=timing["thread_cpu_ms"]) as op_timing:
                state_ops = (
                    getattr(self.adapter, "independent_state_operations", ())
                    if self.progress is not None and operation in ("reserve_state", "commit_state")
                    else ()
                )
                independent_state = (
                    isinstance(state_ops, (tuple, list, set, frozenset))
                    and operation in state_ops
                )
                independent = independent_state or operation in (
                    "detach", "submit", "source_state", "reserve_write", "release_write",
                )
                response = (await self.progress.call(operation, payload) if independent
                            else await self.core.call_worker(operation, payload))
                result = msgspec.msgpack.decode(response)
        except BaseException:
            outcome = "error"
            raise
        finally:
            if (
                outcome != "completed"
                or op_timing.get("duration_ms", 0.0) >= _SLOW_WORKER_RPC_MS
                or logger.isEnabledFor(logging.DEBUG)
            ):
                record(logger, "pd.worker." + operation, encode_ms=timing["duration_ms"],
                       encode_thread_cpu_ms=timing["thread_cpu_ms"], **op_timing, outcome=outcome)
        if independent or operation == "install":
            if isinstance(result, dict) and "error" in result:
                if operation == "submit" and result.get("rejected") is True and not result["uncertain"]:
                    raise SubmitRejected(result["error"])
                if independent_state:
                    raise RuntimeError(result["error"])
                raise TransferError(result["error"], uncertain=result["uncertain"])
        if operation == "submit":
            return result["job"]
        return result

    def observe(self, name, entry, **fields):
        record(logger, name, request=entry.binding.request, node_id=self.node.node_id,
               boot=self.node.boot, registry=self.node.registry, **fields)

    async def start(self, boot, model):
        self.registry = await self.worker("registry")
        self.geometry = tuple(decode(g, Geometry) for g in self.registry["geometry"])
        contract = self.adapter.contract(model, self.geometry)
        topology = decode(self.registry["topology"], Topology)
        self.links.verified.clear()
        self.node = Node(self.endpoint.node_id, self.role, boot, contract, digest(self.registry),
                         topology, self.config.provider, self.cache.enable_prefix_cache)
        if self.role == "decode":
            self.state_slot_capacity = self.adapter.state_slot_capacity(self.geometry)
        if self.role == "decode" or self.fabric:
            self.listener = await asyncio.start_server(self._accept, "0.0.0.0", self.endpoint.control_port,
                                                       ssl=self.fabric.server if self.fabric else None)
        logger.info("ready node=%s role=%s boot=%s prefix=%s", self.node.node_id, self.role,
                    boot, self.node.prefix)

    def is_ready(self):
        return (self.node is not None and not self.gated and not self.closing
                and self.core.is_ready())

    def has_decode_work(self):
        return self.role == "decode" and self.core.is_ready() and any(
            entry.completing or entry.admitted
            or (entry.source_done.is_set() and not entry.cancelled
                and not entry.response_closed and entry.error is None)
            for entry in self.requests.values())

    def status(self, request):
        """Copy current facts without advancing execution or querying a native owner."""
        entry = self.requests.get(request)
        reservation = self.cache.group_cache_reservation(request) if self.role == "decode" else None
        node = self.node
        result = dict(node=dict(node_id=self.endpoint.node_id, role=self.role,
                                boot=node.boot if node is not None else None,
                                registry=node.registry if node is not None else None,
                                ready=self.is_ready()), request=request, entry_present=entry is not None,
                      terminal_binding_present=request in self.terminal, execution=None, handoff=None,
                      reservation=None, source_pin=request in self.pins.active if self.role == "prefill" else None,
                      worker=None)
        if self.role == "decode":
            result["reservation"] = dict(present=reservation is not None, state=None)
        if reservation is not None:
            result["reservation"].update(state=reservation.state.value,
                reservation_id=reservation.reservation_id, request_id=reservation.request_id,
                write_authorized=reservation.write_authorized, prompt_tokens=reservation.prompt_token_count,
                token_capacity=reservation.token_capacity, prefix_hit_tokens=reservation.prefix_hit_tokens,
                published_block_counts=dict(reservation.published_block_counts),
                publication_valid_from=dict(reservation.publication_valid_from))
        if entry is not None:
            error = entry.error
            uncertain = isinstance(error, TransferError) and error.uncertain
            result["execution"] = dict(cancelled=entry.cancelled, response_closed=entry.response_closed,
                error=dict(type=type(error).__name__, uncertain=uncertain) if error is not None else None,
                source_stop_confirmed=entry.source_done.is_set() if self.role == "decode" else None)
            pending = entry.pending
            result["handoff"] = dict(confirmed_chunks=entry.chunk, confirmed_end=entry.end,
                confirmation_source=entry.completion_source,
                uncertain=uncertain, pending_plan=(dict(plan_digest=entry.pending_digest, chunk=pending.chunk,
                    start=pending.start, end=pending.end, final=pending.final) if pending is not None else None))
            result["worker"] = dict(state_reservation_confirmed=bool(entry.state_slots)
                if self.role == "decode" else None, state_release_confirmed=entry.worker_release_ack.is_set()
                if self.role == "decode" else None)
        return result

    def entry(self, binding, *, create=False):
        if self.node is None:
            raise NodeUnavailable("PD node is unavailable")
        binding.check(self.node, self.role)
        if binding.request in self.terminal or binding.request in self.expired_receives:
            raise ValueError("request already terminal")
        if create and not self.is_ready():
            raise NodeUnavailable("PD node is unavailable")
        entry = self.requests.get(binding.request)
        if entry is None:
            if not create:
                raise ValueError("unknown PD request")
            if len(self.requests) >= self.config.capacity:
                raise CapacityExhausted("PD request capacity exhausted. Retry later.",
                                        stage=DECODE_RESERVATION if self.role == "decode" else None)
            entry = self.requests[binding.request] = Request(binding)
        if entry.binding != binding:
            raise ValueError("request binding changed")
        return entry

    def register_http(self, binding, payload, *, input_digest=None):
        actual_digest = digest(payload) if input_digest is None else input_digest
        if actual_digest != binding.input_digest:
            raise ValueError("HTTP input differs from routed request")
        entry = self.entry(binding, create=True)
        if entry.cancelled:
            raise RequestCancelled("request cancelled")
        if entry.http.is_set():
            raise ValueError("duplicate generation POST")
        entry.http.set()
        return entry

    def remember_terminal(self, binding):
        previous = self.terminal.get(binding.request)
        if previous is not None and previous != binding:
            raise ValueError("terminal binding mismatch")
        self.terminal[binding.request] = binding
        self.terminal.move_to_end(binding.request)
        while len(self.terminal) > self.config.capacity * 8:
            self.terminal.popitem(last=False)

    async def cancel_binding(self, binding):
        binding.check(self.node, self.role)
        entry = self.requests.get(binding.request)
        if entry is None:
            # An abort can overtake both the generation POST and control begin.
            # Keep a bounded tombstone without allocating an active request slot.
            self.remember_terminal(binding)
        else:
            if entry.binding != binding:
                raise ValueError("abort binding mismatch")
            await self.abort(entry)

    def finish(self, entry):
        if self.requests.pop(entry.binding.request, None) is None:
            return
        self.chunks.pop(entry.binding.request, None)
        self.remember_terminal(entry.binding)
        if entry.retired is not None:
            entry.retired.set()
        self.observe("finished", entry, cancelled=entry.cancelled, error=entry.error,
                     p_hit=entry.p_hit, d_hit=entry.reservation.prefix_hit_tokens
                     if entry.reservation is not None else 0)

    def _decode_partitions(self, excluded):
        leases = [0] * self.cache.group_partition_count
        active = 0
        for entry in self.requests.values():
            if entry.reservation is not None:
                active += 1
                if not entry.worker_release_ack.is_set():
                    leases[entry.reservation.partition] += 1
        if not self.admission.accepts(active, self.core.config.max_num_running_reqs):
            return ()
        return tuple(group for group, used in enumerate(leases)
                     if used < self.state_slot_capacity and group not in excluded)

    async def _reserve_decode(self, entry, prompt_tokens, max_new_tokens):
        request = entry.binding.request
        requirements = None
        excluded = set()
        while partitions := self._decode_partitions(excluded):
            if entry.cancelled:
                raise RequestCancelled("request cancelled before resource reservation")
            if not self.is_ready():
                raise NodeUnavailable("PD node is unavailable")
            if requirements is None:
                tokens = entry.continuation.tokens
                if len(tokens) >= 4096:
                    entry.prefix = await asyncio.to_thread(self.adapter.prefix_spec, tokens, self.cache)
                    if entry.cancelled:
                        raise RequestCancelled("request cancelled during prefix hashing")
                    if not self.is_ready():
                        raise NodeUnavailable("PD node is unavailable")
                    partitions = self._decode_partitions(excluded)
                    if not partitions:
                        break
                else:
                    entry.prefix = self.adapter.prefix_spec(tokens, self.cache)
                requirements = self.admission.requirements(prompt_tokens, max_new_tokens, entry.prefix)
            score = (getattr(self.adapter, "decode_score", None)
                     if getattr(self.config, "decode_prefix_balance", False) else None)
            restored_partition = None
            tier = self.cache.tiering
            overlap = tier is not None and self.adapter.overlap_decode_restore and tier.archive is None
            if tier is not None and not overlap:
                try:
                    restored_partition = await self.cache.tiering.restore(
                        request, requirements["prefix_block_hashes"], prompt_tokens, maximum=prompt_tokens,
                        groups=requirements["shareable_group_names"], partitions=partitions,
                        placement_score=score(self.cache, self.requests, self.core.config) if score else None,
                        cancelled=lambda: entry.cancelled or not self.is_ready())
                except RestoreCancelled as exc:
                    if not entry.cancelled and not self.is_ready():
                        raise NodeUnavailable("PD node is unavailable") from exc
                    raise RequestCancelled(str(exc)) from exc
                if entry.cancelled:
                    raise RequestCancelled("request cancelled during cache restore")
                if not self.is_ready():
                    raise NodeUnavailable("PD node is unavailable")
                # A failed LOAD can also have waited while other requests took slots.
                partitions = self._decode_partitions(excluded)
                if not partitions:
                    break
                if restored_partition is not None and restored_partition not in partitions:
                    excluded.add(restored_partition)
                    continue
            if score is not None:
                requirements["placement_score"] = score(self.cache, self.requests, self.core.config)
            try:
                with profile_span("pd.decode.reserve_cache", cat="pd", level="verbose"):
                    if overlap:
                        reservation = tier.reserve_decode(request, partitions, **requirements)
                    else:
                        reservation = self.cache.reserve_group_cache(
                            request, request, preferred_partition=restored_partition,
                            partitions=partitions, **requirements)
            except KVCacheCapacityError as exc:
                raise CapacityExhausted(str(exc), stage=DECODE_RESERVATION) from exc
            entry.reservation = reservation
            state = dict(request=request, partition=reservation.partition, prompt_len=prompt_tokens)
            if self.adapter.needs_prompt_history:
                state["tokens"] = entry.continuation.tokens
            if self.adapter.partial_pages:
                tail_blocks = {}
                for group in self.cache.group_specs:
                    page, tail = divmod(prompt_tokens, group.spec.token_capacity)
                    if tail:
                        block = physical(group, reservation.block_ids_by_group[group.name], page)
                        if block not in reservation.writable_block_ids_by_group[group.name]:
                            raise ValueError("partial prompt page must belong to the reservation")
                        tail_blocks[group.name] = block
                state["tail_blocks"] = tail_blocks
            entry.state_task = asyncio.create_task(self.worker("reserve_state", state))
            slots = await asyncio.shield(entry.state_task)
            if entry.cancelled:
                raise RequestCancelled("request cancelled during state reservation")
            if not self.is_ready():
                raise NodeUnavailable("PD node is unavailable")
            if slots != {"capacity_exhausted": True}:
                if not isinstance(slots, dict) or not slots:
                    raise RuntimeError("Worker returned an invalid state reservation")
                entry.state_slots = slots
                return reservation
            # The Worker explicitly confirmed no lease was taken. No source
            # has received this allocation or been authorized to write to it.
            if overlap:
                tier.cancel(request)
            self.cache.release_group_cache(request)
            self.cache.retire_group_cache_reservation(request)
            entry.reservation = entry.state_task = None
            excluded.add(reservation.partition)
        raise CapacityExhausted("Decode has no eligible reservation group. Retry later.", stage=DECODE_RESERVATION)

    async def connect(self, node, *, link_only=False, install=True):
        if self.fabric:
            async with self.fabric.locks[node.node_id]:
                if self.closing:
                    raise NodeUnavailable("Prefill is stopping")
                return await self._connect(node)
        return await self._connect(node, link_only=link_only, install=install)

    async def _install_peer_registry(self, peer, registry):
        lock = self._install_locks.setdefault(peer.node_id, asyncio.Lock())
        async with lock:
            previous = self._installed_peers.get(peer.node_id)
            if previous is not None and previous != peer.key:
                self._retired_peers.add(previous)
            for old in tuple(self._retired_peers):
                try:
                    await self.worker("detach", old)
                except TransferError as exc:
                    if not exc.uncertain and "active writes" in str(exc):
                        continue
                    raise
                self._retired_peers.discard(old)
                if self._installed_peers.get(old[0]) == old:
                    self._installed_peers.pop(old[0], None)
            await self.worker("install", registry)
            self._installed_peers[peer.node_id] = peer.key

    async def _connect(self, node, *, link_only=False, install=True):
        endpoint = self.config.endpoint("decode", node.node_id)
        writer = None

        async def exchange():
            nonlocal writer
            reader, writer = await asyncio.open_connection(endpoint.host, endpoint.control_port,
                                                           ssl=self.fabric.client if self.fabric else None)
            hello = dict(node=self.node, registry=self.registry, link_only=link_only)
            if self.fabric:
                hello.update(await self.fabric.offer(node))
            await send(writer, hello)
            return reader, await receive(reader)

        try:
            reader, hello = await asyncio.wait_for(exchange(), self.config.handoff_timeout)
            peer = decode(hello["node"], Node)
            if (peer != node or not self.node.compatible(peer) or digest(hello["registry"]) != peer.registry
                    or decode(hello["registry"]["topology"], Topology) != peer.topology):
                raise ValueError("peer identity/contract changed before handshake")
            geometry = tuple(decode(g, Geometry) for g in hello["registry"]["geometry"])
            if self.fabric:
                await self.fabric.install(peer, hello["registry"], reader, writer)
            elif install:
                await self._install_peer_registry(peer, hello["registry"])
            session = Session(reader, writer, self.config.capacity * 2)
            session.geometry = geometry
            return session
        except BaseException as exc:
            if writer is not None:
                writer.transport.abort()  # Closing the socket does not retire a Fabric probe.
            if isinstance(exc, TransferError) and exc.uncertain:
                self.gated = True
            raise

    async def _accept(self, reader, writer):
        self.connections[writer] = asyncio.current_task()
        tasks = set()
        closed = asyncio.Event()
        write_lock = asyncio.Lock()
        slots = asyncio.Semaphore(self.config.capacity * 2)
        session_peer = None
        link_only = False
        probe = None
        try:
            hello = await asyncio.wait_for(receive(reader), self.config.handoff_timeout)
            peer = decode(hello["node"], Node)
            if not peer.compatible(self.node):
                raise ValueError("incompatible PD peer")
            if self.fabric:
                self.fabric.authenticate(peer, writer)
                if "detach" in hello:
                    proof = {"retired": hello["retired"]} if "retired" in hello else {}
                    await self.fabric.detach(peer, hello["detach"], **proof)
                    await send(writer, dict(detached=hello["detach"], **proof))
                    return
            if self.role != "decode":
                raise NodeUnavailable("Decode is not accepting handoffs")
            self.config.endpoint("prefill", peer.node_id)
            geometry = tuple(decode(g, Geometry) for g in hello["registry"]["geometry"])
            if (digest(hello["registry"]) != peer.registry
                    or decode(hello["registry"]["topology"], Topology) != peer.topology):
                raise ValueError("peer registry fingerprint mismatch")
            link_only = hello.get("link_only") is True
            if self.closing and not link_only:
                return
            if link_only and self.config.provider != "mooncake":
                raise ValueError("transfer provider does not support link verification")
            if getattr(provider_class(self.node.provider), "authorize_receiver", False):
                if self.fabric:
                    await self.worker("install", hello["registry"])
                else:
                    await self._install_peer_registry(peer, hello["registry"])
            if self.fabric:
                if not await self.fabric.lend(peer, reader, writer, hello):
                    return
                self.links.verified[peer.node_id] = closed
            else:
                await send(writer, dict(node=self.node, registry=self.registry))

            if not link_only:
                session_peer = peer
                # HTTP can beat the first handshake. A replacement takes
                # over those waiters, while subsequent POSTs may belong to
                # another connection and remain owned by their Router.
                for entry in self.requests.values():
                    if entry.control_closed is None and entry.binding.prefill == peer.key:
                        entry.awaiting_begin = closed

            async def dispatch(message):
                nonlocal probe
                try:
                    async with slots:
                        op = message["op"]
                        if link_only:
                            value = await self.links.control(peer, op, message["payload"], closed)
                            if op == "link_begin":
                                probe = message["payload"]["plan_digest"]
                        elif self.fabric and op == "link_ready":
                            value = {}
                        else:
                            value = await self.control(peer, geometry, op, message["payload"], closed=closed)
                    reply = dict(id=message["id"], result=value)
                except Exception as exc:
                    reply = dict(id=message["id"], error=str(exc))
                    if isinstance(exc, CapacityExhausted):
                        reply["code"] = "capacity_exhausted"
                        if exc.stage is not None:
                            reply["stage"] = exc.stage
                    elif isinstance(exc, (RequestCancelled, NodeUnavailable)):
                        reply["code"] = exc.code
                async with write_lock:
                    if not closed.is_set():
                        with suppress(ConnectionError):
                            await send(writer, reply)
            while True:
                message = await receive(reader)
                if len(tasks) >= self.config.capacity * 2:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                task = asyncio.create_task(dispatch(message))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        except (EOFError, asyncio.IncompleteReadError, ConnectionError):
            pass
        except Exception:
            logger.exception("PD control connection failed")
        finally:
            closed.set()  # Fence begin/plan before deciding which writes can remain.
            try:
                if self.fabric and session_peer is not None:
                    self.links.disconnect(session_peer, closed)
                writer.close()
                if session_peer is not None:
                    for entry in self.requests.values():
                        if entry.control_closed is closed and not entry.prepared.is_set():
                            entry.cancelled = True
                            if self.cache.tiering is not None:
                                self.cache.tiering.cancel(entry.binding.request)
                # Consume any complete/abort already read from the socket.
                await asyncio.gather(*tasks, return_exceptions=True)
                if probe is not None:
                    self.links.orphan(peer, probe, QUARANTINE_RECLAIM_SECONDS)
                elif session_peer is not None:
                    await self._retire_disconnected(closed)
            finally:
                try:
                    writer.close()
                    with suppress(ConnectionError):
                        await writer.wait_closed()
                finally:
                    self.connections.pop(writer, None)

    async def _retire_disconnected(self, closed):
        lost = [entry for entry in self.requests.values()
                if (entry.control_closed or entry.awaiting_begin) is closed
                and not (entry.source_done.is_set() or entry.quarantine_expired)]
        for entry in lost:
            self.fail(entry, TransferError("peer control lost", uncertain=self._write_pending(entry)))
        results = await asyncio.gather(*(self.abort(entry) for entry in lost), return_exceptions=True)
        for entry, result in zip(lost, results):
            if isinstance(result, BaseException):
                logger.error("could not retire disconnected PD request=%s", entry.binding.request, exc_info=result)

    async def control(self, peer, geometry, operation, payload, *, closed=None):
        binding = decode(payload["binding"], Binding)
        if binding.prefill != peer.key:
            raise ValueError("control sender differs from binding")
        if operation in ("begin", "plan") and closed is not None and closed.is_set():
            raise ConnectionError("peer control session closed")
        if operation == "abort" and payload.get("stopped") is True:
            binding.check(self.node, self.role)
            if binding.request not in self.requests:
                expired = self.expired_receives.get(binding.request)
                if expired is not None:
                    old_binding, permit = expired
                    if binding != old_binding:
                        raise ValueError("expired receive binding mismatch")
                    await self.worker("release_write", dict(key=permit))
                    self.expired_receives.pop(binding.request, None)
                # A stop can also overtake admission. Do not allocate a slot.
                self.remember_terminal(binding)
                return {}
        entry = self.entry(binding, create=operation == "begin")
        request = binding.request
        if operation in ("plan", "complete") and entry.control_closed is not closed:
            raise ValueError("control session differs from handoff")
        if operation == "begin":
            if entry.control_closed is not None or entry.continuation is not None or entry.cancelled:
                raise ValueError("handoff already begun")
            entry.control_closed = closed
            entry.awaiting_begin = None
            if not entry.http.is_set():
                events = (entry.http, entry.source_done) if closed is None else (entry.http, entry.source_done, closed)
                waits = tuple(asyncio.create_task(event.wait()) for event in events)
                try:
                    done, _ = await asyncio.wait(waits, timeout=self.config.handoff_timeout,
                                                 return_when=asyncio.FIRST_COMPLETED)
                    if not done:
                        raise TimeoutError("generation POST did not arrive")
                finally:
                    for task in waits:
                        task.cancel()
                    await asyncio.gather(*waits, return_exceptions=True)
            if closed is not None and closed.is_set():
                raise ConnectionError("peer control session closed")
            if not entry.http.is_set():
                raise RequestCancelled("request cancelled before generation POST")
            if entry.cancelled:
                raise RequestCancelled("request cancelled before resource reservation")
            raw_continuation = payload["continuation"]
            raw_tokens = raw_continuation.get("tokens") if isinstance(raw_continuation, dict) else None
            if isinstance(raw_tokens, (list, tuple)) and len(raw_tokens) >= 4096:
                def _decode_and_digest_continuation():
                    cont = decode(raw_continuation, Continuation)
                    return cont, digest(cont)
                continuation, normalized_digest = await asyncio.to_thread(_decode_and_digest_continuation)
                if entry.cancelled:
                    raise RequestCancelled("request cancelled before resource reservation")
            else:
                continuation = decode(raw_continuation, Continuation)
                normalized_digest = digest(continuation)
            config = GenerateConfig(**continuation.config)
            self.adapter.validate(config)
            if not continuation.tokens or config.max_new_tokens <= 0:
                raise ValueError("invalid continuation tokens or generation limit")
            if len(continuation.tokens) + config.max_new_tokens > self.core.config.runtime_config.max_seq_len:
                raise ValueError("request exceeds model context capacity")
            entry.continuation = continuation
            try:
                reservation = await self._reserve_decode(entry, len(continuation.tokens), config.max_new_tokens)
                entry.normalized_digest = normalized_digest
                entry.prepared.set()
                self.observe("reservation", entry, state=reservation.state.value,
                             partition=reservation.partition, d_hit=reservation.prefix_hit_tokens)
                return Placement(request, reservation.prefix_hit_tokens, reservation.partition,
                                 reservation.block_ids_by_group, entry.state_slots)
            except Exception as exc:
                self.fail(entry, exc)
                raise
        if operation == "plan":
            if not self.is_ready():
                raise NodeUnavailable("PD node is unavailable")
            if entry.cancelled:
                raise RequestCancelled("cancelled request cannot authorize new writes")
            if entry.prefix is None or entry.reservation is None or not entry.normalized_digest:
                raise ValueError("handoff is not prepared for transfer plan")
            if entry.validating or entry.pending is not None:
                raise ValueError("invalid chunk sequence or final boundary")
            raw_plan = payload["plan"]
            p_hit = payload["p_hit"]
            expected_chunk = entry.chunk
            expected_end = entry.end
            expected_reservation = entry.reservation
            expected_prefix = entry.prefix
            expected_p_hit = entry.p_hit
            peer_topology = peer.topology

            def _validate_and_digest():
                with span(logger, "pd.plan.validate", log=False, thread_cpu=True,
                          request=request, chunk=expected_chunk) as timing:
                    plan_obj = decode(raw_plan, Plan)
                    if (type(p_hit) is not int or not 0 <= p_hit <= plan_obj.end
                            or p_hit % expected_prefix.alignment
                            or (expected_chunk and p_hit != expected_p_hit)):
                        raise ValueError("invalid source Prefix boundary")
                    with span(logger, "pd.plan.check", log=False, thread_cpu=True) as check_timing:
                        self.validate_plan(entry, plan_obj, geometry, p_hit, peer_topology)
                    with span(logger, "pd.plan.digest", log=False, thread_cpu=True, role="decode") as digest_timing:
                        plan_dig = digest(plan_obj)
                return plan_obj, plan_dig, timing, check_timing, digest_timing

            entry.validating = True
            try:
                plan, plan_digest, timing, check_timing, digest_timing = await asyncio.to_thread(
                    _validate_and_digest,
                )
            finally:
                entry.validating = False
            if entry.cancelled or (closed is not None and closed.is_set()):
                raise RequestCancelled("cancelled request cannot authorize new writes")
            if not self.is_ready():
                raise NodeUnavailable("PD node is unavailable")
            if (entry.pending is not None or entry.chunk != expected_chunk
                    or entry.end != expected_end or entry.reservation is not expected_reservation):
                raise ValueError("invalid chunk sequence or final boundary")
            if plan.copies:
                key = "in:" + plan_digest
                decision = await self.worker("reserve_write", dict(key=key))
                if not decision["admitted"]:
                    return dict(retry=True)
                if (entry.cancelled or (closed is not None and closed.is_set())
                        or not self.is_ready() or entry.pending is not None or entry.completing
                        or entry.transfer_permit is not None):
                    await self.worker("release_write", dict(key=key))
                    raise NodeUnavailable("PD request stopped before write authorization")
                entry.transfer_permit = key
            if plan.copies or plan.final:
                self.cache.authorize_group_cache_write(request)
            entry.pending = plan
            entry.pending_digest = plan_digest
            entry.p_hit = p_hit
            entry.mapping = plan.mapping
            self.observe("plan.authorized", entry, plan_digest=plan_digest, chunk=plan.chunk,
                         start=plan.start, end=plan.end, final=plan.final,
                         validation_ms=timing["duration_ms"], validation_thread_cpu_ms=timing["thread_cpu_ms"],
                         plan_check_ms=check_timing["duration_ms"],
                         plan_check_thread_cpu_ms=check_timing["thread_cpu_ms"],
                         plan_digest_ms=digest_timing["duration_ms"],
                         plan_digest_thread_cpu_ms=digest_timing["thread_cpu_ms"])
            return plan_digest
        if operation == "complete":
            plan = entry.pending
            if plan is None or entry.completing or entry.source_done.is_set():
                raise ValueError("no authorized chunk")
            completion = decode(payload["completion"], Completion)
            completion.check(entry.pending_digest, plan.units)
            entry.pending = entry.pending_digest = None  # Native writing is complete.
            entry.completing = True
            commit_error = None
            try:
                await self.release_transfer_permit(entry)
                if plan.final and not entry.cancelled and entry.error is None and self.adapter.commit_received_state:
                    try:
                        tail_limit = getattr(self.adapter, "commit_state_tail_tokens", None)
                        prompt_tokens = entry.continuation.tokens
                        if tail_limit is not None and len(prompt_tokens) > tail_limit:
                            commit_payload = dict(
                                request=request,
                                prompt_len=len(prompt_tokens),
                                tokens=prompt_tokens[-tail_limit:],
                                first_token=plan.first_token,
                                pages=entry.reservation.block_ids_by_group,
                                hit=entry.reservation.prefix_hit_tokens,
                            )
                        else:
                            commit_payload = dict(
                                request=request,
                                tokens=prompt_tokens,
                                first_token=plan.first_token,
                                pages=entry.reservation.block_ids_by_group,
                                hit=entry.reservation.prefix_hit_tokens,
                            )
                        entry.state_task = asyncio.create_task(self.worker("commit_state", commit_payload))
                        await asyncio.shield(entry.state_task)
                    except Exception as exc:
                        commit_error = exc
            finally:
                entry.completing = False
            if commit_error is not None:
                self.fail(entry, commit_error)
                await self.abort(entry, stopped=True)
                return dict(error=str(commit_error))
            entry.chunk += 1
            entry.end = plan.end
            entry.completion_source = "sender_completion" if plan.copies else "empty_plan"
            self.observe("completion", entry, plan_digest=completion.plan_digest, end=entry.end)
            if entry.cancelled or entry.error is not None:
                # A late completion drains the only authorized chunk. Abort
                # prevents subsequent chunks and skips publishing the old KV.
                await self.abort(entry, stopped=True)
                return {}
            if plan.final:
                # The sender can retire immediately. A late local LOAD belongs to the
                # receiver and must not hold a source pin or block the control channel.
                if self.cache.tiering is not None and self.cache.group_cache_reservation(request).restore_pending:
                    entry.deferred_commit = plan.valid_from, completion.plan_digest
                else:
                    self._commit_decode(entry, plan.valid_from, completion.plan_digest)
                entry.source_done.set()
                self.observe("source_done", entry, confirmation_source="final_completion")
                try:
                    if entry.continuation.constraint is not None:
                        await self.preflight(ConstraintSpec.from_wire(entry.continuation.constraint),
                                             (plan.first_token,))
                    entry.first_token = plan.first_token
                    entry.transferred.set()
                except Exception as exc:
                    self.fail(entry, exc)
                    return dict(error=str(exc))
            return {}
        if operation == "abort":
            stopped = payload["stopped"]
            if type(stopped) is not bool:
                raise ValueError("invalid native stop confirmation")
            replay = stopped and payload.get("retry_prefill") is True
            if not stopped and self._write_pending(entry):
                self.fail(entry, TransferError("sender cannot prove native stop", uncertain=True))
            elif replay:
                entry.error = PrefillReplay(request)
            await self.abort(entry, stopped=stopped)
            if replay:
                return dict(retired=(entry.state_task is None and not entry.admitted
                                     and self.cache.group_cache_reservation(request) is None))
            return {}
        raise ValueError("unknown handoff operation")

    async def release_transfer_permit(self, entry):
        if entry.transfer_permit is not None:
            await self.worker("release_write", dict(key=entry.transfer_permit))
            entry.transfer_permit = None

    def validate_plan(self, entry, plan, geometry, p_hit, source_topology):
        if (entry.reservation is None or entry.pending is not None or entry.completing or plan.binding != entry.binding
                or plan.continuation_digest != entry.normalized_digest
                or plan.chunk != entry.chunk or plan.start != entry.end
                or not plan.start < plan.end <= len(entry.continuation.tokens)
                or plan.final != (plan.end == len(entry.continuation.tokens))
                or (plan.final and plan.first_token is None)):
            raise ValueError("invalid chunk sequence or final boundary")
        topology = self.node.topology
        self.adapter.validate_mapping(source_topology, topology, entry.reservation, plan.mapping)
        if entry.mapping and entry.mapping != plan.mapping:
            raise ValueError("rank mapping changed during a request")
        expected = {(rank, c.name) for rank in topology.groups[entry.reservation.partition]
                    for c in self.node.contract.components if plan.final or not c.final}
        if set(plan.units) != expected or len(plan.units) != len(expected):
            raise ValueError("missing required rank/region completion units")
        final_groups = {c.group for c in self.node.contract.components if c.final}
        rolling = {g.name: g for g in self.cache.group_specs
                   if g.sliding_window is not None and g.name not in final_groups} if plan.final else {}
        if set(plan.valid_from) != set(rolling):
            raise ValueError("invalid rolling publication groups")
        for name, group in rolling.items():
            floor = plan.valid_from[name]
            lower, upper = rolling_bounds(group, p_hit, plan.end, self.cache.group_prefix_cache_alignment,
                                          accept_legacy_tail=self.adapter.partial_pages)
            page = group.spec.token_capacity
            table = entry.reservation.block_ids_by_group[name]
            lower = max(lower, max(0, (plan.end + page - 1) // page - len(table)) * page)
            if type(floor) is not int or floor % page or not lower <= floor <= upper:
                raise ValueError("invalid rolling publication floor")
        geo = {g.name: g for g in self.geometry}
        sources = {g.name: g for g in geometry}
        partial = self.adapter.partial_pages

        def limits(sr, dr, name):
            if (dr, name) not in expected or not 0 <= sr < source_topology.ranks:
                raise ValueError("copy outside rank/component mapping")
            if (sr, dr) not in plan.mapping:
                raise ValueError("copy outside request rank mapping")
            g, src = geo[name], sources[name]
            if g.layout != src.layout:
                raise ValueError("copy outside compatible physical layout")
            return src.extent, g.extent, g.page_bytes, g.row_bytes if partial else g.page_bytes

        occupied = inspect_copies(plan.copies, limits, split=False, native=self.native)
        required, local_ranges = {}, {}
        groups = {group.name: group for group in self.cache.group_specs}
        state_ranges = self.adapter.state_ranges(self.cache.group_specs, plan.end) if plan.final else {}
        for _, rank in plan.mapping:
            for component in self.node.contract.components:
                if component.final and not plan.final:
                    continue
                if component.name not in required:
                    g = geo[component.name]
                    key = component.group, component.final, g.rows
                    if key not in local_ranges:
                        if component.group in groups:
                            group = groups[component.group]
                            table = entry.reservation.block_ids_by_group[component.group]
                            indexed = page_indices(
                                group, component, plan.start, plan.end, plan.final,
                                table, p_hit, entry.reservation.prefix_hit_tokens, plan.valid_from, state_ranges)
                            spans = [(physical(group, table, logical), rows) for logical, rows in indexed]
                            writable = entry.reservation.writable_block_ids_by_group[component.group]
                            writable_set = writable if isinstance(writable, (set, frozenset)) else frozenset(writable)
                            if spans and any(block not in writable_set for block, _ in spans):
                                raise ValueError("write aliases shared Prefix or another write")
                        else:
                            spans = [(entry.state_slots[component.group], g.rows)]
                        # Only the assigned slot or the exact writable page rows may be covered.
                        local_ranges[key] = merge_ranges(
                            (block * g.rows, block * g.rows + (rows if partial else g.rows))
                            for block, rows in spans)
                    lr = local_ranges[key]
                    num_layers = len(g.layers)
                    if not lr or num_layers == 0:
                        required[component.name] = ()
                    else:
                        row_bytes = g.row_bytes
                        layer_bytes = g.blocks * g.rows * row_bytes
                        byte_ranges = [(s * row_bytes, e * row_bytes) for s, e in lr]
                        if byte_ranges[0][0] == 0 and byte_ranges[-1][1] == layer_bytes:
                            if len(byte_ranges) == 1:
                                required[component.name] = ((0, num_layers * layer_bytes),)
                            else:
                                expanded = []
                                for layer in range(num_layers):
                                    base = layer * layer_bytes
                                    for s, e in byte_ranges:
                                        start_b, end_b = base + s, base + e
                                        if expanded and start_b == expanded[-1][1]:
                                            expanded[-1] = (expanded[-1][0], end_b)
                                        else:
                                            expanded.append((start_b, end_b))
                                required[component.name] = tuple(expanded)
                        else:
                            required[component.name] = tuple(
                                (base + s, base + e)
                                for layer in range(num_layers)
                                for base in (layer * layer_bytes,)
                                for s, e in byte_ranges
                            )
                actual = occupied.get((rank, component.name), ())
                if actual != required[component.name]:
                    raise ValueError("copy plan does not cover the required destination pages")

    def _write_pending(self, entry):
        if entry.pending is not None:
            return bool(entry.pending.copies or entry.pending.final)
        # Before begin, an orphaned write authorization has no matching
        # completion. After begin the pending Plan tracks that exact chunk.
        if entry.control_closed is not None or entry.chunk or entry.reservation is None:
            return False
        lease = self.cache.group_cache_reservation(entry.binding.request)
        return lease is not None and lease.write_authorized

    def fail(self, entry, error):
        if isinstance(error, RequestCancelled):
            entry.cancelled = True
            if entry.error is not None:
                return  # A late abort must not hide an earlier failure or uncertain transfer.
        # The control exception's traceback owns the begin frame and its long prompt.
        # Only keep the retry status for the HTTP waiter.
        entry.error = (CapacityExhausted(str(error), stage=error.stage)
                       if isinstance(error, CapacityExhausted) else error)
        entry.prepared.set()
        entry.transferred.set()
        if isinstance(error, TransferError) and error.uncertain:
            receive_quarantine = (self.role == "decode" and entry.pending is not None
                                  and self.cache.group_cache_reservation(entry.binding.request) is not None)
            if receive_quarantine:
                # The source can only write this Plan's fenced lease. Other
                # Decode requests can use disjoint pages and state slots.
                self.cache.quarantine_group_cache(entry.binding.request)
                if self.node.provider == "mooncake":
                    entry.error = PrefillReplay(entry.binding.request, uncertain=True)
            else:
                self.gated = True
                if self.cache.tiering is not None:
                    self.cache.tiering.wake()
            source_quarantine = self.role == "prefill" and entry.binding.request in self.pins.active
            if (self.node.provider == "mooncake" and entry.quarantine_task is None
                    and (receive_quarantine or source_quarantine)):
                self._start_quarantine(entry)
        self.observe("request.cancelled" if isinstance(error, RequestCancelled) else "request.error",
                     entry, error=type(error).__name__,
                     uncertain=isinstance(error, TransferError) and error.uncertain)

    def _start_quarantine(self, entry):
        entry.retired = asyncio.Event()
        entry.quarantine_task = asyncio.create_task(self._expire_quarantine(entry))

    async def _expire_quarantine(self, entry):
        done = entry.retired if self.role == "prefill" else entry.source_done
        try:
            await asyncio.wait_for(done.wait(), QUARANTINE_RECLAIM_SECONDS)
        except asyncio.TimeoutError:
            if done.is_set() or (self.role == "decode" and not self._write_pending(entry)):
                return
            request = entry.binding.request
            logger.warning("reclaiming PD %s quarantine after %ss without native stop proof request=%s",
                           self.role, QUARANTINE_RECLAIM_SECONDS, request)
            try:
                await self.abort(entry, quarantine_expired=True)
            except Exception:
                logger.exception("PD quarantine expiry failed request=%s", request)

    async def abort(self, entry, stopped=False, *, quarantine_expired=False):
        entry.cancelled = True
        if self.cache.tiering is not None:
            self.cache.tiering.cancel(entry.binding.request)
        if self.role == "prefill":
            if quarantine_expired:
                request = entry.binding.request
                try:
                    await self.core.abort_request(request)
                finally:
                    if request in self.pins.active:
                        self.pins.release(request)
                    self.finish(entry)
                return
            if entry.continuation is None and entry.task is not None:
                entry.task.cancel()  # Input preparation or peer setup has not begun a handoff.
            queue = self.chunks.get(entry.binding.request)
            if queue is not None and queue.empty():
                queue.put_nowait(None)  # Wake the sender; this is not native stop proof.
            return
        # A deferred commit already has the final sender receipt. Only the
        # independently pinned local LOAD may still be writing.
        stopped = stopped or entry.deferred_commit is not None
        if stopped:
            entry.source_done.set()
        entry.prepared.set()
        entry.transferred.set()
        if entry.completing:
            return  # Complete still owns the local state commit and will retire the lease.
        if not (stopped or quarantine_expired) and self._write_pending(entry):
            # An HTTP abort may be the only notice of a silent sender. Fence
            # the lease before acknowledging it, without asking for replay.
            if self.node.provider == "mooncake" and entry.pending is not None and entry.quarantine_task is None:
                self.cache.quarantine_group_cache(entry.binding.request)
                self._start_quarantine(entry)
            return
        entry.quarantine_expired |= quarantine_expired
        entry.pending = entry.pending_digest = None
        if stopped or not entry.quarantine_expired:
            entry.source_done.set()
            # Expiry reclaims the request lease while maintenance remains fenced.
            await self.release_transfer_permit(entry)
        reservation = self.cache.group_cache_reservation(entry.binding.request)
        if reservation is not None:
            if entry.binding.request in self.core.scheduler.requests:
                await self.core.abort_request(entry.binding.request)
            else:
                self.cache.release_group_cache(entry.binding.request, confirmed_stopped=entry.source_done.is_set(),
                                               quarantine_expired=entry.quarantine_expired)
                self.cache.retire_group_cache_reservation(entry.binding.request)
        if not entry.admitted:
            await self.discard_state(entry)
        if stopped:
            self.expired_receives.pop(entry.binding.request, None)
        elif entry.quarantine_expired and entry.transfer_permit is not None:
            self.expired_receives[entry.binding.request] = (entry.binding, entry.transfer_permit)
        if entry.quarantine_expired or entry.response_closed or not entry.http.is_set():
            self.finish(entry)

    async def discard_state(self, entry):
        if entry.state_task is None:
            return
        if entry.worker_release_ack.is_set():
            entry.state_task = None
            return
        if entry.state_discard is None or entry.state_discard.done():
            entry.state_discard = asyncio.create_task(self._discard_state(entry))
        await asyncio.shield(entry.state_discard)

    async def _discard_state(self, entry):
        # A lost reserve reply may still have allocated a slot. Drain it before
        # the discard shared by the HTTP and peer-control retirement paths.
        await asyncio.gather(entry.state_task, return_exceptions=True)
        if not entry.worker_release_ack.is_set():
            await self.worker("discard_state", entry.binding.request)
            entry.worker_release_ack.set()
        entry.state_task = None

    async def authorize_plan(self, entry, call, plan, p_hit, plan_digest):
        """Reserve P before asking D; return both permits on a busy receiver."""
        deadline = asyncio.get_running_loop().time() + self.config.handoff_timeout
        key = "out:" + plan_digest
        while True:
            if entry.cancelled:
                raise RequestCancelled("request cancelled while waiting for transfer admission")
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("PD transfer admission deadline")
            admitted = not plan.copies or (await self.worker("reserve_write", dict(key=key)))["admitted"]
            if admitted:
                result = await call("plan", plan=plan, p_hit=p_hit)
                if result == plan_digest:
                    return
                if plan.copies:
                    await self.worker("release_write", dict(key=key))
                if result != {"retry": True}:
                    raise ValueError("destination acknowledged a different plan")
            await asyncio.sleep(.01)

    async def prefill(self, entry, continuation, peer):
        entry.normalized_digest = digest(continuation)
        request = entry.binding.request
        config = GenerateConfig(**continuation.config)
        self.adapter.validate(config)
        queue = self.chunks[request] = asyncio.Queue(maxsize=PREFILL_CHUNK_QUEUE_CAPACITY)
        group_block_hashes = None
        hash_task = None
        if (self.cache.has_groups and self.cache.enable_prefix_cache
                and len(continuation.tokens) >= 4096):
            hash_task = asyncio.create_task(
                asyncio.to_thread(self.cache.compute_group_block_hashes, continuation.tokens)
            )
            hash_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        async def consume():
            if entry.cancelled or entry.error is not None:
                return
            async for _ in self.core.add_request(request, "", config, prompt_token_ids=continuation.tokens,
                                                  on_queued=(lambda: self.core.scheduler.prioritize_new(request))
                                                  if entry.binding.retry_prefill else None,
                                                  group_block_hashes=group_block_hashes,
                                                  constraint_spec=(ConstraintSpec.from_wire(continuation.constraint)
                                                                   if continuation.constraint else None)):
                pass
        drain = None
        inflight = None
        submitted = False
        source_permit = None
        failed_write = None
        write_failed = asyncio.get_running_loop().create_future()
        async with self.peers.use(peer.key, lambda: self.connect(peer)) as session:
            entry.continuation = continuation

            async def call(op, **payload):
                return await asyncio.wait_for(session.call(op, dict(binding=entry.binding, **payload)),
                                              self.config.handoff_timeout)
            try:
                placement = decode(await call("begin", continuation=continuation), Placement)
                if entry.cancelled:
                    raise RequestCancelled("request cancelled")
                if hash_task is not None:
                    group_block_hashes = await hash_task
                    hash_task = None
                    if entry.cancelled:
                        raise RequestCancelled("request cancelled")
                peer_geometry = session.geometry
                drain = asyncio.create_task(consume())
                p_hit = None
                while True:
                    chunk_task = asyncio.create_task(queue.get())
                    try:
                        done, _ = await asyncio.wait((chunk_task, drain, write_failed, session.task),
                                                     timeout=self.config.handoff_timeout,
                                                     return_when=asyncio.FIRST_COMPLETED)
                        if write_failed in done:
                            await inflight
                        if session.task in done:
                            raise ConnectionError("peer control session closed")
                        if chunk_task not in done:
                            if drain not in done:
                                raise TimeoutError("Prefill produced no confirmed chunk within handoff_timeout")
                            await drain
                            raise RuntimeError("Prefill ended before its next confirmed chunk")
                        chunk = chunk_task.result()
                    finally:
                        if not chunk_task.done():
                            chunk_task.cancel()
                            await asyncio.gather(chunk_task, return_exceptions=True)
                    if chunk is None:
                        raise RequestCancelled("request cancelled")
                    if p_hit is None:
                        # The compute cursor may precede the complete shared prefix by a replay window.
                        p_hit = chunk.start if chunk.prefix_hit is None else chunk.prefix_hit
                        entry.p_hit = p_hit
                    if inflight is not None:
                        await inflight
                    if entry.cancelled:
                        raise RequestCancelled("request cancelled")
                    if chunk.final:
                        chunk = replace(chunk, state_slots=await self.worker("source_state", request))
                    mapping = self.adapter.mapping(self.node.topology, peer.topology,
                                                   chunk.partition, placement.partition)
                    state_ranges = (self.adapter.state_ranges(self.cache.group_specs, chunk.end)
                                    if chunk.final else {})

                    def _build_and_digest():
                        with span(logger, "pd.plan.build", log=False, thread_cpu=True,
                                  request=request, chunk=chunk.chunk) as p_timing:
                            with span(logger, "pd.plan.construct", log=False, thread_cpu=True) as c_timing:
                                plan_obj = plan_chunk(
                                    entry.binding, chunk, placement, self.node.contract,
                                    self.cache.group_specs, self.geometry, peer_geometry, p_hit,
                                    mapping, entry.normalized_digest, state_ranges,
                                    partial_pages=self.adapter.partial_pages, native=self.native,
                                )
                            with span(logger, "pd.plan.digest", log=False, thread_cpu=True, role="prefill") as d_timing:
                                plan_dig = digest(plan_obj)
                        p_timing.update(
                            construct_ms=c_timing["duration_ms"],
                            construct_thread_cpu_ms=c_timing["thread_cpu_ms"],
                            digest_ms=d_timing["duration_ms"],
                            digest_thread_cpu_ms=d_timing["thread_cpu_ms"],
                        )
                        return plan_obj, plan_dig, p_timing

                    plan, plan_digest, plan_timing = await asyncio.to_thread(_build_and_digest)
                    if entry.cancelled:
                        raise RequestCancelled("request cancelled")
                    entry.pending = plan
                    entry.pending_digest = plan_digest
                    submitted = False
                    source_permit = "out:" + plan_digest if plan.copies else None
                    await self.authorize_plan(entry, call, plan, p_hit, plan_digest)
                    job = None
                    if plan.copies:
                        submitted = True  # A lost independent-submit reply is still uncertain.
                        try:
                            job = await self.worker("submit", plan)
                        except SubmitRejected:
                            if entry.cancelled:
                                raise
                            job = await self.worker("submit", plan)
                    async def settle(plan=plan, job=job, plan_digest=plan_digest, plan_timing=plan_timing):
                        nonlocal submitted, failed_write
                        try:
                            completion = (await self.progress.wait(job) if job is not None
                                          else Completion(plan_digest, plan.units))
                        except TransferError as exc:
                            if not exc.uncertain:
                                submitted = False
                                self.pins.release(request, plan.chunk)
                                failed_write = exc
                            write_failed.set_result(None)
                            raise
                        completion.check(plan_digest, plan.units)
                        submitted = False
                        entry.chunk, entry.end = plan.chunk + 1, plan.end
                        entry.completion_source = "owner_completion" if job is not None else "empty_plan"
                        self.pins.release(request, plan.chunk)
                        self.observe("completion", entry, plan_digest=completion.plan_digest, end=plan.end,
                                     native_write=job is not None, plan_ms=plan_timing["duration_ms"],
                                     plan_thread_cpu_ms=plan_timing["thread_cpu_ms"],
                                     plan_construct_ms=plan_timing["construct_ms"],
                                     plan_construct_thread_cpu_ms=plan_timing["construct_thread_cpu_ms"],
                                     plan_digest_ms=plan_timing["digest_ms"],
                                     plan_digest_thread_cpu_ms=plan_timing["digest_thread_cpu_ms"])
                        response = await call("complete", completion=completion)
                        if response.get("error"):
                            raise ValueError(response["error"])
                        entry.pending = None
                        entry.pending_digest = None
                    inflight = asyncio.create_task(settle())
                    if chunk.final:
                        await inflight
                        break
                # All plans have definitive completion and D has committed the
                # final state. No more writes can be authorized for this binding.
                # Source-local worker/DDR retirement need not delay D's response.
                entry.transferred.set()
                self.core.finish_prefilled_request(request)
                await drain
            except BaseException as exc:
                if entry.transferred.is_set() and entry.error is None:
                    self.fail(entry, exc)
                    self.gated = True
                    if self.cache.tiering is not None:
                        self.cache.tiering.wake()
                    raise
                if inflight is not None and not inflight.done():
                    try:
                        await asyncio.shield(inflight)
                    except Exception:
                        pass
                uncertain = (request in self.pins.active and submitted
                             and not (isinstance(exc, TransferError) and not exc.uncertain))
                replay = False
                if uncertain:
                    error = (PrefillReplay(request, uncertain=True) if self.node.provider == "mooncake"
                             else TransferError("source completion unknown", uncertain=True))
                    self.fail(entry, error)
                else:
                    self.fail(entry, exc if isinstance(exc, Exception) else RequestCancelled("request cancelled"))
                    if request in self.pins.active:
                        self.pins.release(request)
                    if source_permit is not None:
                        await self.worker("release_write", dict(key=source_permit))
                    await self.core.abort_request(request)
                    if drain is not None:
                        # The task may already carry the Prefill error we are
                        # handling. Drain it before notifying Decode of stop.
                        result, = await asyncio.gather(drain, return_exceptions=True)
                        retryable = exc is failed_write or isinstance(exc, SubmitRejected)
                        replay = (self.node.provider == "mooncake" and retryable
                                  and result is None and not entry.cancelled and self.is_ready())
                try:
                    ack = await call("abort", stopped=not uncertain, retry_prefill=replay)
                except Exception:
                    logger.warning("sender stop confirmation failed request=%s", request, exc_info=True)
                    if uncertain:
                        await self.peers.retire(peer.key)  # Let Decode quarantine any unacknowledged Plan.
                else:
                    if replay and ack.get("retired") is True and not entry.cancelled:
                        raise PrefillReplay(request) from exc
                if drain is None and isinstance(exc, CapacityExhausted):
                    exc.__traceback__ = None
                    return
                if uncertain:
                    raise entry.error from exc
                raise
            finally:
                if request not in self.pins.active:
                    self.finish(entry)

    def _commit_decode(self, entry, valid_from, plan_digest):
        lease = self.cache.commit_group_cache(entry.binding.request, valid_from=valid_from)
        self.observe("commit", entry, plan_digest=plan_digest, end=entry.end, state=lease.state.value)

    async def _wait_for_handoff(self, entry):
        await entry.transferred.wait()
        if entry.error is not None or entry.cancelled or entry.deferred_commit is None:
            return
        try:
            await self.cache.tiering.wait_restore(entry.binding.request)
        except RestoreCancelled as exc:
            if entry.error is not None:
                return
            raise RequestCancelled(str(exc)) from exc
        if entry.error is not None or entry.cancelled:
            return
        self._commit_decode(entry, *entry.deferred_commit)
        entry.deferred_commit = None

    async def outputs(self, request, *args, **kwargs):
        entry = self.requests[request]
        terminal = False
        try:
            try:
                await asyncio.wait_for(self._wait_for_handoff(entry), self.config.request_timeout)
            except asyncio.TimeoutError as exc:
                if entry.deferred_commit is not None and entry.transferred.is_set():
                    raise TimeoutError("Decode cache restore did not finish within request_timeout") from exc
                raise TimeoutError("Prefill data did not arrive within request_timeout") from exc
            if entry.error is not None:
                raise entry.error
            if entry.cancelled:
                raise RequestCancelled("request cancelled")
            continuation = entry.continuation
            config = GenerateConfig(**continuation.config)
            entry.admitted = True
            outputs = self.core.add_prefilled_request(
                reservation_id=request, request_id=request, prompt_token_ids=continuation.tokens,
                first_token=entry.first_token, max_new_tokens=config.max_new_tokens,
                min_tokens=config.min_tokens, ignore_eos=config.ignore_eos,
                temperature=config.temperature, top_p=config.top_p, top_k=config.top_k, seed=config.seed,
                stop_strings=tuple(config.stop), eos_token_id=self.core.tokenizer.eos_token_id,
                stream=config.stream, output_parser_spec=(OutputParserSpec(**continuation.parser)
                                                         if continuation.parser else None),
                constraint_spec=(ConstraintSpec.from_wire(continuation.constraint)
                                 if continuation.constraint else None),
                worker_release_ack=entry.worker_release_ack)
            async with aclosing(outputs):
                async for output in outputs:
                    if output.finished:
                        if output.finish_reason == "error":
                            error = ExecutionError(request)
                            self.fail(entry, error)
                            raise error
                        await asyncio.wait_for(entry.source_done.wait(), self.config.handoff_timeout)
                        terminal = True
                        # The client may disconnect as soon as it sees the
                        # terminal event. Retire before publishing it, so the
                        # Router cannot admit a replacement into a live slot.
                        await outputs.aclose()
                        await self.close_output(entry, terminal)
                    yield output
        finally:
            await self.close_output(entry, terminal)

    async def close_output(self, entry, terminal):
        # D uses its existing task field to own retirement independently of the
        # HTTP cancellation scope. P uses that field for its Prefill task.
        if entry.task is None:
            entry.task = asyncio.create_task(self.retire_output(entry, terminal))
        await asyncio.shield(entry.task)

    async def retire_output(self, entry, terminal):
        entry.admitted = False
        entry.response_closed = True
        if not entry.source_done.is_set() or not terminal:
            await self.abort(entry, stopped=entry.source_done.is_set())
            return
        reservation = self.cache.group_cache_reservation(entry.binding.request)
        if reservation is not None:
            self.cache.retire_group_cache_reservation(entry.binding.request)
        await self.discard_state(entry)
        self.finish(entry)

    async def close(self):
        self.closing = True
        if self.cache.tiering is not None:
            self.cache.tiering.wake()
        if self.role == "prefill":
            async with self.links.lock:
                pass  # Let a background verification reach native completion or isolation.
            retiring = [entry.task for entry in self.requests.values()
                        if entry.transferred.is_set() and entry.task is not None]
            if retiring:
                await asyncio.wait_for(asyncio.shield(asyncio.gather(*retiring, return_exceptions=True)),
                                       self.config.handoff_timeout)
        elif not self.has_decode_work():
            quarantines = [entry.retired.wait() for entry in self.requests.values()
                           if entry.retired is not None]
            if quarantines:
                await asyncio.wait_for(asyncio.gather(*quarantines),
                                       QUARANTINE_RECLAIM_SECONDS + self.config.handoff_timeout)
        if self.requests or self.pins.active or self.gated or self.links.active:
            raise RuntimeError("node has active/uncertain handoffs; retire it through external orchestration")
        if self.fabric:
            await self.fabric.close()
        if self.role == "prefill":
            if not self.fabric:
                await self.worker("release")
            # Session close tells D that every sender owner is unregistered.
            await self.peers.close()
        else:
            if self.node is not None and self.node.provider == "mooncake":
                # No new authorizations after closing. Quarantined pages may have
                # expired, but the EPLB fence survives until shutdown or a receipt.
                if self.listener is not None:
                    self.listener.close()
                for writer in tuple(self.connections):
                    writer.close()
                await asyncio.gather(*self.connections.values())
                for owner in tuple(self.links.expired):
                    await self.worker("release_write", dict(key="in:" + owner[1]))
                    self.links.expired.remove(owner)
                for request, (_, permit) in tuple(self.expired_receives.items()):
                    await self.worker("release_write", dict(key=permit))
                    self.expired_receives.pop(request, None)
            elif self.connections and not self.fabric:
                raise RuntimeError("stop Prefill senders before Decode receivers")
            await self.worker("release")
        if self.listener is not None:
            self.listener.close()
            if self.fabric and self.connections:
                # A listener can close before the last accepted handler has
                # retired. Only close these sessions after confirmed unmap.
                for writer in self.connections:
                    writer.close()
                await asyncio.gather(*self.connections.values())
            await self.listener.wait_closed()
