# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent transfer submission and completion, shared by all peers."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import logging
import select
import socket
import struct
import threading
import time

import msgspec

from pypto_serving.tools.observe import record, span
from .protocol import Completion, MAX_FRAME, Plan, Topology, decode, digest
from .maintenance import TransferGate
from .planner import inspect_copies
from .transfer import Region, SubmitRejected, TransferError, TransferWorker
from .link import PROBE, probe_regions, supports_link_probe

logger = logging.getLogger(__name__)


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("independent transfer response deadline")
    return remaining


def _send_all(channel, view, deadline):
    sent = 0
    total = len(view)
    while sent < total:
        try:
            written = channel.send(view[sent:])
        except BlockingIOError:
            wait = _remaining(deadline)
            if not select.select((), (channel,), (), wait)[1]:
                raise TimeoutError("independent transfer send deadline")
            continue
        if written <= 0:
            raise EOFError("independent transfer channel closed")
        sent += written


def _send_frame(channel, payload, deadline):
    if not 0 < len(payload) <= MAX_FRAME:
        raise ValueError("invalid independent transfer frame size")
    frame = struct.pack("!I", len(payload)) + payload
    _send_all(channel, memoryview(frame), deadline)


def _receive_frame(channel, deadline):
    def exact(size):
        parts = bytearray()
        while len(parts) < size:
            try:
                part = channel.recv(size - len(parts))
            except BlockingIOError:
                wait = _remaining(deadline)
                if not select.select((channel,), (), (), wait)[0]:
                    raise TimeoutError("independent transfer response deadline")
                continue
            if not part:
                raise EOFError("independent transfer channel closed")
            parts.extend(part)
        return bytes(parts)
    size, = struct.unpack("!I", exact(4))
    if not 0 < size <= MAX_FRAME:
        raise ValueError("invalid independent transfer frame size")
    return exact(size)


def _shutdown(channel):
    try:
        channel.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class WorkerRuntime:
    native = None

    def __init__(self, settings, model, progress_channel=None):
        self.settings, self.model = settings, model
        self.owners = ()
        self.peers, self.peer_fingerprints, self.jobs = {}, {}, {}
        self.registry = None
        self.registry_digest = None
        self.local_regions, self.peer_regions = {}, {}
        self.uncertain = False
        self.accepting = True
        self.gate = TransferGate(settings.capacity)
        self.pool = ThreadPoolExecutor(max_workers=model.ranks, thread_name_prefix="pd-write")
        self.lock = threading.Lock()
        self.progress_channel, self.progress = progress_channel, None

    def start_progress(self):
        # Start only after L3 owners have forked; do not fork a progress thread.
        if self.progress_channel is not None:
            self.progress = ProgressServer(self.progress_channel, self.handle_progress, self.settings.handoff_timeout)

    def worker_ready(self):
        # Create consumer channels only after compute owners have forked.
        if self.settings.provider == "hccs":
            from .hccs_native import load
            self.native = load()
        if not self.owners and self.settings.provider == "fabric_v2":
            from .a5_owner import A5Owner
            self.owners = tuple(A5Owner(self.settings, i) for i in range(self.model.ranks))
        if not self.owners and self.settings.provider == "hccs" and self.settings.role == "decode":
            from .hccs import FabricReceiver
            self.owners = tuple(FabricReceiver(self.settings.boot, i) for i in range(self.model.ranks))
        self.owners = self.owners or tuple(
            TransferWorker(self.settings.boot, i, self.settings.hostname, self.settings.provider)
            for i in range(self.model.ranks))
        try:
            devices = self.model.worker().dc.device_ids
            for owner, device in zip(self.owners, devices, strict=True):
                owner.start(device)
        except BaseException:
            for owner in self.owners:
                try:
                    owner.close(startup_failed=True)
                except Exception:
                    self.uncertain = True
                    logger.exception("failed to retire transfer rank %s during startup rollback", owner.rank)
            raise

    def prepare(self):
        if self.registry is not None:
            return self.registry
        self._check_accepting()
        try:
            geometry = self.model.geometry()
            tensors = self.model.regions()
            regions = tuple(owner.register(self.model.worker(), tensor.shards[rank], name)
                            for rank, owner in enumerate(self.owners)
                            for name, tensor in tensors.items())
            if supports_link_probe(self.settings.provider):
                regions += probe_regions(self.model.worker(), self.owners, self.settings)
            if self.settings.provider == "fabric_v2":
                for owner in self.owners:
                    owner.call("prepare")
            registry = dict(geometry=geometry, regions=regions,
                            topology=Topology.for_tp(self.model.ranks, self.model.tp))
            self.registry_digest = digest(registry)
        except BaseException:
            if self.settings.provider in ("fabric_v2", "hccs"):
                self._rollback_fabric_registry()
            raise
        # Region geometry is fixed for this boot; request page IDs are not cached here.
        self.local_regions = {(r.rank, r.name): r for r in regions}
        self.registry = registry
        return self.registry

    def _rollback_fabric_registry(self):
        self.accepting = False
        for owner in self.owners:
            try:
                owner.release()
            except Exception:
                self.uncertain = True
                logger.exception("failed to release Fabric rank %s during registry rollback", owner.rank)
                continue
            try:
                owner.close()
            except Exception:
                # The normal close path can retry retirement after a confirmed release.
                logger.exception("failed to retire Fabric rank %s during registry rollback", owner.rank)

    def install(self, value):
        with self.lock:
            self._check_accepting()
            self._install(value)

    def _install(self, value):
        regions = tuple(decode(r, Region) for r in value["regions"])
        topology = decode(value["topology"], Topology)
        boots = {r.boot for r in regions}
        if len(boots) != 1:
            raise ValueError("registry must belong to one node boot")
        peer = next(iter(boots))
        fingerprint = digest(value)
        if peer in self.peers:
            if self.peer_fingerprints[peer] != fingerprint:
                raise ValueError("peer registry changed within boot")
            return
        if len(self.peers) >= self.settings.peer_capacity:
            raise ValueError("peer registry capacity exhausted")
        names = set(self.model.regions())
        if supports_link_probe(self.settings.provider):
            names.add(PROBE)
        if ({(r.rank, r.name) for r in regions} != {(i, n) for i in range(topology.ranks) for n in names}
                or len(regions) != len(names) * topology.ranks):
            raise ValueError("peer registry has missing or duplicate rank/region")
        try:
            for index, owner in enumerate(self.owners):
                owner.call("install", regions=regions)
        except Exception as exc:
            if self.settings.provider not in ("hccs", "fabric_v2", "mooncake"):
                raise
            # No peer has been published. Retire every rank that accepted it.
            self.uncertain |= isinstance(exc, TransferError) and exc.uncertain
            for installed in self.owners[:index]:
                try:
                    installed.call("detach", peer=peer)
                except Exception:
                    self.uncertain = True
                    logger.exception("failed to roll back Fabric rank %s", installed.rank)
            if self.uncertain:
                raise TransferError("Fabric install rollback unconfirmed", uncertain=True) from exc
            raise
        self.peers[peer] = regions
        self.peer_fingerprints[peer] = fingerprint
        self.peer_regions[peer] = {(r.rank, r.name): r for r in regions}

    def _detach(self, key):
        _, boot, registry = key
        with self.lock:
            if self.uncertain:
                raise TransferError("cannot confirm Fabric drain", uncertain=True)
            if boot not in self.peers:
                return
            if self.peer_fingerprints[boot] != registry:
                raise TransferError("Fabric registry mismatch")
            if any(plan.binding.decode[1] == boot for plan, _ in self.jobs.values()):
                raise ValueError("peer still has active writes")
            for owner in self.owners:
                owner.call("detach", peer=boot)
            del self.peers[boot], self.peer_fingerprints[boot], self.peer_regions[boot]

    def _lower(self, plan, *, local=None, remote=None):
        if local is None or remote is None:
            if (plan.binding.prefill[1] != self.settings.boot
                    or plan.binding.prefill[2] != self.registry_digest):
                raise ValueError("source boot or registry mismatch")
            peer = plan.binding.decode[1]
            if peer not in self.peers:
                raise ValueError("destination registry not installed")
            if self.peer_fingerprints[peer] != plan.binding.decode[2]:
                raise ValueError("destination registry fingerprint mismatch")
            local, remote = self.local_regions, self.peer_regions[peer]
        else:
            peer = plan.binding.decode[1]

        def limits(sr, dr, name):
            if (sr, dr) not in plan.mapping:
                raise ValueError("copy does not belong to request rank mapping")
            return local[sr, name].extent, remote[dr, name].extent, 1, 1

        batches = inspect_copies(plan.copies, limits, split=True, native=self.native)
        job = digest(plan)
        observation = dict(request=plan.binding.request, plan_digest=job,
                           prefill=plan.binding.prefill, decode=plan.binding.decode)
        return peer, batches, job, observation

    def submit(self, plan):
        with self.lock:
            self._check_accepting()
            if (plan.binding.prefill[1] != self.settings.boot
                    or plan.binding.prefill[2] != self.registry_digest):
                raise ValueError("source boot or registry mismatch")
            peer = plan.binding.decode[1]
            if peer not in self.peers:
                raise ValueError("destination registry not installed")
            expected_fp = plan.binding.decode[2]
            if self.peer_fingerprints[peer] != expected_fp:
                raise ValueError("destination registry fingerprint mismatch")
            local = self.local_regions
            remote = self.peer_regions[peer]
        with span(logger, "pd.transfer.lower", log=False, thread_cpu=True,
                  request=plan.binding.request, chunk=plan.chunk) as timing:
            peer, batches, job, observation = self._lower(plan, local=local, remote=remote)
        with self.lock:
            self._check_accepting()
            if self.peer_fingerprints.get(peer) != expected_fp:
                raise ValueError("destination registry not installed")
            self.gate.require("out:" + job)
            if job in self.jobs:
                raise TransferError("duplicate submission for an active Plan", uncertain=True)
            if len(self.jobs) >= self.settings.capacity:
                raise SubmitRejected("transfer capacity exceeded before rank submission")
            # Every rank was validated before the first native task is enqueued.
            try:
                futures = tuple(self.pool.submit(self.owners[rank].call, "write", peer=peer,
                    copies=tuple(copies), observation={**observation, "source_rank": rank,
                                                     "destination_rank": destination})
                    for (rank, destination), copies in batches.items())
            except BaseException as exc:
                self.uncertain = True
                self.gate.leave(exc)
                raise TransferError("partial rank submission", uncertain=True) from exc
            self.jobs[job] = (plan, futures)
        record(logger, "transfer.submit", **observation, bytes=sum(c.length for c in plan.copies),
               segments=len(plan.copies), rank_batches=len(batches), lower_ms=timing["duration_ms"],
               lower_thread_cpu_ms=timing["thread_cpu_ms"])
        return job

    def _check_accepting(self):
        self.gate.check_healthy()
        if self.uncertain or not self.accepting:
            raise TransferError("transfer worker is gated or closing", uncertain=self.uncertain)

    def poll(self, jobs):
        """Take terminal results once; source pins outlive this bookkeeping.

        A lost reply remains UNKNOWN at the caller. Neither taking a result
        nor losing it releases cache snapshots or registered owner allocations.
        """
        with self.lock:
            result = []
            for job in jobs:
                plan, futures = self.jobs[job]
                if not all(f.done() for f in futures):
                    result.append(None)
                    continue
                errors = [f.exception() for f in futures if f.exception() is not None]
                if errors:
                    uncertain = any(not isinstance(e, TransferError) or e.uncertain for e in errors)
                    self.uncertain |= uncertain
                    if uncertain:
                        self.gate.leave(TransferError("rank transfer failed", uncertain=True))
                    result.append(dict(error="rank transfer failed", uncertain=uncertain))
                else:
                    result.append(dict(completion=Completion(job, plan.units)))
                if not errors or not uncertain:
                    self.gate.release("out:" + job)
                del self.jobs[job]
            return result

    def handle(self, operation, payload):
        with span(logger, "pd.worker.decode_message", log=False, thread_cpu=True, operation=operation):
            value = msgspec.msgpack.decode(payload) if payload else None
        if operation == "registry":
            result = self.prepare()
        elif operation == "install":
            try:
                result = self.install(value)
            except (TransferError, ValueError, KeyError) as exc:
                if not supports_link_probe(self.settings.provider):
                    raise
                # The generic command channel otherwise flattens these errors
                # to RuntimeError, indistinguishable from a lost worker reply.
                result = dict(error=str(exc), uncertain=isinstance(exc, TransferError) and exc.uncertain)
        elif operation == "release":
            with self.lock:
                self.accepting = False
                if self.uncertain or self.jobs or self.gate.permits:
                    raise TransferError("cannot unregister an unsafe or active owner", uncertain=True)
                for owner in self.owners:
                    owner.release()
            result = None
        else:
            result = self.model.handle(operation, value)
        return msgspec.msgpack.encode(result)

    def _is_independent_state_op(self, operation):
        checker = getattr(self.model, "is_host_only_command", None)
        if callable(checker):
            return bool(checker(operation))
        return operation == "reserve_state" and not getattr(self.model, "reserve_state_requires_drain", False)

    def handle_progress(self, operation, payload):
        """Only these operations may run beside the compute command lane."""
        try:
            with span(logger, "pd.worker.decode_message", log=False, thread_cpu=True, operation=operation):
                value = msgspec.msgpack.decode(payload)
            if operation == "reserve_write":
                with self.lock:
                    self._check_accepting()
                    key = value["key"]
                    kind, identity = key.split(":", 1)
                    if (kind not in ("out", "in") or len(identity) != 64
                            or any(c not in "0123456789abcdef" for c in identity)):
                        raise ValueError("invalid transfer permit identity")
                    result = dict(admitted=self.gate.reserve(key))
            elif operation == "release_write":
                key = value["key"]
                with self.lock:
                    if key.startswith("out:") and key[4:] in self.jobs:
                        raise ValueError("native write must be confirmed before releasing its permit")
                    self.gate.release(key)
                result = None
            elif operation == "detach" and self.settings.provider in ("hccs", "fabric_v2", "mooncake"):
                result = self._detach(value)
            elif operation == "submit":
                with span(logger, "pd.worker.decode_plan", log=False, thread_cpu=True):
                    plan = decode(value, Plan)
                result = dict(job=self.submit(plan))
            elif operation == "poll":
                result = self.poll(value)
            elif operation == "source_state":
                with self.lock:
                    self._check_accepting()
                    result = self.model.source_state(value)
            elif operation in ("reserve_state", "commit_state") and self._is_independent_state_op(operation):
                result = self.model.handle(operation, value)
            else:
                raise ValueError("unknown independent transfer operation")
        except Exception as exc:
            uncertain = (exc.uncertain if isinstance(exc, TransferError) else operation == "poll"
                         or (operation == "submit" and not isinstance(exc, (ValueError, KeyError, msgspec.DecodeError))))
            if uncertain:
                with self.lock:
                    self.uncertain = True
                    self.gate.leave(exc)
            result = dict(error=str(exc), uncertain=uncertain, rejected=isinstance(exc, SubmitRejected))
        return msgspec.msgpack.encode(result)

    def close(self):
        with self.lock:
            self.accepting = False
            if self.uncertain or self.jobs or self.gate.permits or any(o.retained for o in self.owners):
                raise RuntimeError("transfer must be safely drained before model shutdown")
        self.pool.shutdown(wait=True)
        if self.progress is not None:
            self.progress.close()
        failure = None
        for owner in self.owners:
            try:
                owner.close()
            except TransferError as exc:
                if self.settings.provider != "fabric_v2":
                    raise
                logger.exception("failed to retire transfer rank %s", owner.rank)
                failure = failure or exc
        if failure is not None:
            raise failure


@dataclass(frozen=True)
class WorkerSettings:
    boot: str
    hostname: str
    provider: str
    capacity: int
    peer_capacity: int
    handoff_timeout: float = 300.0
    role: str = ""


class Services:
    def __init__(self, extensions, request_lookup):
        if len(extensions) != 1:
            raise ValueError("PD requires one model extension")
        self.extension, = extensions
        self.lookup = request_lookup
        self.extension.transfer.start_progress()

    def wrap_batch(self, build):
        def batch(cmd, *args, **kwargs):
            value = build(cmd, *args, **kwargs)
            if value is None:
                return value
            first_tokens = tuple(
                (request_id, registration.initial_output_token_ids[0])
                for request_id in value.request_ids
                if (registration := self.lookup(request_id)).initialize_from_cache
            )
            return replace(value, prefill_first_tokens=first_tokens) if first_tokens else value
        return batch

    def handle_command(self, operation, payload):
        return self.extension.transfer.handle(operation, payload)

    def begin_maintenance(self, timeout):
        transfer = self.extension.transfer
        started = time.monotonic()
        acquired = transfer.gate.enter(timeout)
        logger.info("maintenance.admission boot=%s acquired=%s wait_ms=%.3f",
                    transfer.settings.boot, acquired, (time.monotonic() - started) * 1000)
        return acquired

    def end_maintenance(self, error=None):
        self.extension.transfer.gate.leave(error)

    def is_host_only_command(self, operation):
        # Allocate/commit in Worker order with lease release, without draining old output.
        checker = getattr(self.extension, "is_host_only_command", None)
        if callable(checker):
            return bool(checker(operation))
        return operation == "reserve_state" and not getattr(self.extension, "reserve_state_requires_drain", False)

    def set_profile_active(self, active):
        # Owner transfer spans use the same on-demand profile lifecycle.
        self.extension.set_profile_active(active)


def _set_future_result(future, result):
    if not future.done():
        future.set_result(result)


def _set_future_exception(future, exc):
    if not future.done():
        future.set_exception(exc)


class ProgressServer:
    def __init__(self, channel, handle, timeout=300.0, *, max_workers=16):
        self.channel, self.handle, self.timeout = channel, handle, timeout
        if hasattr(channel, "setblocking"):
            channel.setblocking(False)
        self.stop = threading.Event()
        self._send_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="pd-progress")
        self.thread = threading.Thread(target=self._run, name="pd-completion", daemon=False)
        self.thread.start()

    def _dispatch(self, sequence, operation, payload, deadline):
        try:
            with span(logger, "pd.progress.handle", log=False,
                      command_id=sequence, operation=operation):
                result = self.handle(operation, payload)
            frame = msgspec.msgpack.encode((sequence, result))
            with self._send_lock:
                _send_frame(self.channel, frame, deadline)
        except Exception as exc:
            if not self.stop.is_set() and not isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError)):
                logger.exception("PD progress dispatch failed operation=%s sequence=%s", operation, sequence)
            self.stop.set()
            _shutdown(self.channel)

    def _run(self):
        try:
            while not self.stop.is_set():
                if select.select((self.channel,), (), (), .02)[0]:
                    deadline = time.monotonic() + self.timeout
                    sequence, operation, payload = msgspec.msgpack.decode(
                        _receive_frame(self.channel, deadline), type=tuple[int, str, bytes])
                    self._pool.submit(self._dispatch, sequence, operation, payload, deadline)
        except (EOFError, OSError, ValueError, msgspec.DecodeError):
            pass
        finally:
            self._pool.shutdown(wait=True)
            self.channel.close()

    def close(self):
        self.stop.set()
        _shutdown(self.channel)
        self.thread.join(2)
        if self.thread.is_alive():
            raise RuntimeError("completion observer did not stop")
        self.channel.close()


class Progress:
    _INLINE_SEND_BYTES = 32768

    def __init__(self, channel, timeout, capacity):
        self.channel, self.timeout, self.capacity = channel, timeout, capacity
        if hasattr(channel, "setblocking"):
            channel.setblocking(False)
        self.pending = {}
        self.task = None
        self.sequence = self.calls = self._active_calls = 0
        self.accepting = True
        self.closed = False
        self.error = None
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._inflight: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Future, str]] = {}
        self._reader_thread: threading.Thread | None = None

    def _ensure_reader(self):
        with self._state_lock:
            if self._reader_thread is None:
                self._reader_thread = threading.Thread(
                    target=self._read_loop, name="pd-progress-client", daemon=True,
                )
                self._reader_thread.start()

    def _send_packet(self, packet, deadline):
        with self._send_lock:
            _send_frame(self.channel, packet, deadline)

    def _finish_send_locked(self, remaining_view, deadline):
        try:
            _send_all(self.channel, remaining_view, deadline)
        finally:
            self._send_lock.release()

    def _read_loop(self):
        try:
            while not self.closed:
                try:
                    ready = select.select((self.channel,), (), (), .02)[0]
                except (OSError, ValueError):
                    if self.closed:
                        return
                    raise
                if not ready:
                    continue
                deadline = time.monotonic() + max(self.timeout, 1.0)
                reply, result = msgspec.msgpack.decode(
                    _receive_frame(self.channel, deadline), type=tuple[int, bytes],
                )
                with self._state_lock:
                    entry = self._inflight.pop(reply, None)
                if entry is None:
                    raise ValueError("independent transfer reply correlation mismatch")
                loop, future, _op = entry
                try:
                    loop.call_soon_threadsafe(_set_future_result, future, result)
                except RuntimeError:
                    pass
        except Exception as exc:
            if not self.closed:
                self._fail_channel(exc)

    def _fail_channel(self, error):
        err = error if isinstance(error, TransferError) else TransferError(str(error), uncertain=True)
        with self._state_lock:
            if self.error is None:
                self.error = err
            pending = tuple(self._inflight.values())
            self._inflight.clear()
        _shutdown(self.channel)
        for loop, future, _op in pending:
            try:
                loop.call_soon_threadsafe(_set_future_exception, future, self.error)
            except RuntimeError:
                pass

    async def _finish_cancelled_reply(self, reply_future, operation, deadline):
        while not reply_future.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._fail_channel(
                    TransferError("cancelled transfer progress reply timed out", uncertain=True),
                )
                break
            try:
                await asyncio.wait_for(asyncio.shield(reply_future), remaining)
            except asyncio.CancelledError:
                continue
            except (asyncio.TimeoutError, TimeoutError):
                self._fail_channel(
                    TransferError("cancelled transfer progress reply timed out", uncertain=True),
                )
                break
            except Exception:
                break
        if reply_future.done() and not reply_future.cancelled():
            error = reply_future.exception()
            if error is not None:
                self._fail_channel(error)
            elif operation == "submit" and not self.closed:
                reply = msgspec.msgpack.decode(reply_future.result())
                if "job" in reply:
                    self._track(reply["job"])

    async def call(self, operation, payload):
        if self.closed or (not self.accepting and operation != "poll"):
            raise TransferError("transfer observer is closing", uncertain=False)
        if self.error is not None:
            raise self.error
        counted = operation not in ("poll", "release_write", "detach", "reserve_state", "commit_state")
        if counted and self.calls >= self.capacity:
            error = SubmitRejected if operation == "submit" else TransferError
            raise error("transfer command capacity exceeded")
        self.calls += counted
        track_active = operation != "poll"
        if track_active:
            self._active_calls += 1
        self.sequence += 1
        sequence = self.sequence
        deadline = time.monotonic() + self.timeout
        loop = asyncio.get_running_loop()
        reply_future = loop.create_future()
        try:
            packet = msgspec.msgpack.encode((sequence, operation, payload))
            if len(packet) > MAX_FRAME:
                raise TransferError("transfer command exceeds frame limit", uncertain=False)
            try:
                _remaining(deadline)  # Expiry before starting I/O is a known rejection.
            except TimeoutError as exc:
                raise TransferError("transfer command timed out before send", uncertain=False) from exc
            with self._state_lock:
                if self.error is not None:
                    raise self.error
                if self.closed or (not self.accepting and operation != "poll"):
                    raise TransferError("transfer observer is closing", uncertain=False)
                self._inflight[sequence] = (loop, reply_future, operation)
            self._ensure_reader()
            with span(logger, "pd.progress.roundtrip", log=False, operation=operation, command_id=sequence):
                send_task = None
                if len(packet) <= self._INLINE_SEND_BYTES and self._send_lock.acquire(blocking=False):
                    frame = memoryview(struct.pack("!I", len(packet)) + packet)
                    try:
                        written = self.channel.send(frame)
                    except BlockingIOError:
                        self._send_lock.release()
                        send_task = asyncio.create_task(
                            asyncio.to_thread(self._send_packet, packet, deadline)
                        )
                    except Exception as exc:
                        self._send_lock.release()
                        with self._state_lock:
                            self._inflight.pop(sequence, None)
                        self._fail_channel(exc)
                        raise self.error from exc
                    else:
                        if written <= 0:
                            self._send_lock.release()
                            with self._state_lock:
                                self._inflight.pop(sequence, None)
                            self._fail_channel(EOFError("independent transfer channel closed"))
                            raise self.error
                        if written == len(frame):
                            self._send_lock.release()
                        else:
                            # Hand off remaining bytes while keeping _send_lock held so
                            # concurrent writers cannot interleave inside this frame.
                            send_task = asyncio.create_task(
                                asyncio.to_thread(self._finish_send_locked, frame[written:], deadline)
                            )
                else:
                    send_task = asyncio.create_task(
                        asyncio.to_thread(self._send_packet, packet, deadline)
                    )
                if send_task is not None:
                    try:
                        await asyncio.shield(send_task)
                    except asyncio.CancelledError:
                        while not send_task.done():
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                self._fail_channel(
                                    TransferError("cancelled transfer progress send timed out", uncertain=True),
                                )
                                break
                            try:
                                await asyncio.wait_for(asyncio.shield(send_task), remaining)
                            except asyncio.CancelledError:
                                continue
                            except (asyncio.TimeoutError, TimeoutError):
                                self._fail_channel(
                                    TransferError("cancelled transfer progress send timed out", uncertain=True),
                                )
                                break
                            except Exception:
                                break
                        if send_task.done() and not send_task.cancelled() and send_task.exception() is not None:
                            with self._state_lock:
                                self._inflight.pop(sequence, None)
                            self._fail_channel(send_task.exception())
                        elif send_task.done() and not send_task.cancelled():
                            await self._finish_cancelled_reply(reply_future, operation, deadline)
                        raise
                    except Exception as exc:
                        with self._state_lock:
                            self._inflight.pop(sequence, None)
                        self._fail_channel(exc)
                        raise self.error from exc
                try:
                    return await asyncio.wait_for(asyncio.shield(reply_future), _remaining(deadline))
                except asyncio.CancelledError:
                    # Keep waiting for our own in-flight reply until it finishes,
                    # including a late submit ack. Cancellation is not native completion.
                    await self._finish_cancelled_reply(reply_future, operation, deadline)
                    raise
                except (asyncio.TimeoutError, TimeoutError) as exc:
                    self._fail_channel(
                        TransferError(
                            str(exc) or "transfer progress request timed out",
                            uncertain=True,
                        ),
                    )
                    if reply_future.done() and not reply_future.cancelled():
                        reply_future.exception()
                    raise self.error from exc
                except TransferError:
                    raise
                except Exception as exc:
                    self._fail_channel(exc)
                    raise self.error from exc
        finally:
            self.calls -= counted
            if track_active:
                self._active_calls -= 1

    def _track(self, job):
        if self.closed or job in self.pending or len(self.pending) >= self.capacity:
            raise TransferError("completion observer closed, full or duplicate waiter", uncertain=True)
        future = asyncio.get_running_loop().create_future()
        self.pending[job] = future
        def consume(done):
            self.pending.pop(job, None)
            if not done.cancelled():
                done.exception()
        future.add_done_callback(consume)
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._observe())
        return future

    async def wait(self, job):
        future = self._track(job)
        try:
            return await asyncio.wait_for(asyncio.shield(future), self.timeout)
        except asyncio.TimeoutError as exc:
            raise TransferError("native completion deadline", uncertain=True) from exc

    async def _observe(self):
        try:
            while self.pending:
                jobs = tuple(self.pending)
                values = msgspec.msgpack.decode(await self.call("poll", msgspec.msgpack.encode(jobs)))
                if isinstance(values, dict) or len(values) != len(jobs):
                    raise TransferError("completion reply correlation mismatch", uncertain=True)
                for job, value in zip(jobs, values):
                    if value is not None:
                        future = self.pending[job]
                        if "error" in value:
                            future.set_exception(TransferError(value["error"], uncertain=value["uncertain"]))
                        else:
                            future.set_result(decode(value["completion"], Completion))
                await asyncio.sleep(.002)
        except Exception as exc:
            for future in tuple(self.pending.values()):
                if not future.done():
                    future.set_exception(TransferError(str(exc), uncertain=True))

    async def close(self):
        self.accepting = False
        async def drain():
            while True:
                with self._state_lock:
                    pending_replies = [
                        future for (_, future, op) in self._inflight.values()
                        if op != "poll" and not future.done()
                    ]
                if pending_replies:
                    await asyncio.gather(
                        *(asyncio.shield(f) for f in pending_replies),
                        return_exceptions=True,
                    )
                    # Let cancelled submit tasks run their post-reply _track() hook.
                    await asyncio.sleep(0)
                    continue
                if self._active_calls > 0:
                    await asyncio.sleep(0.002)
                    continue
                break
            if self.task is not None:
                await asyncio.shield(self.task)
        try:
            await asyncio.wait_for(drain(), self.timeout)
        except asyncio.TimeoutError as exc:
            self._fail_channel("native completion drain deadline")
            for future in tuple(self.pending.values()):
                if not future.done():
                    future.set_exception(self.error)
            raise self.error from exc
        finally:
            self.closed = True
            _shutdown(self.channel)
            reader = self._reader_thread
            if reader is not None and reader.is_alive():
                await asyncio.to_thread(reader.join, 2)
            try:
                self.channel.close()
            except OSError:
                pass
