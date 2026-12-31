# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent owner endpoints and pooled asynchronous cache transfers."""

from array import array
from collections import Counter, deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count
from mmap import PAGESIZE
from queue import Empty, SimpleQueue
import logging
import threading
import time
from typing import Protocol

from .pool import Extents

# Software batching bounds, not CANN/device limits. See the offload guide's
# batching rationale: a tested large-payload default and a 1.5 MiB compact table.
BATCH_BYTES = 256 << 20
BATCH_SPANS = 32768
_STOP_ONLY = 1
_UNKNOWN = 2
logger = logging.getLogger(__name__)


class StorageBackend(Protocol):
    def size(self, source: object) -> int: ...
    def footprint(self, source: object) -> int: ...
    def reserve(self, handle: int, source: object) -> bool: ...
    def store(self, handle: int, source: object) -> Future: ...
    def load(self, copies: Iterable[tuple[int, object]], *, request=None) -> tuple[Future, ...]: ...
    def release(self, handle: int) -> Future: ...
    def pop_completed(self, operation: str): ...
    def set_notify(self, notify): ...
    def close(self) -> None: ...


@dataclass
class Endpoint:
    supports_compact = True
    parent: object
    child: object
    sequence: object
    lock: object
    stopped: object
    failed: object
    started: object

    def call(self, operation, payload=None):
        with self.lock:
            if self.stopped.value:
                raise RuntimeError("cache owner already stopped")
            failed = self.failed.value
            if failed and (failed != _STOP_ONLY or operation != "stop"):
                raise RuntimeError("cache owner endpoint is quarantined")
            try:
                self.sequence.value += 1
                sequence = self.sequence.value
                self.parent.send((sequence, operation, payload))
                if not self.parent.poll(60):
                    raise RuntimeError("cache owner completion unknown: response timeout")
                received, success, result = self.parent.recv()
                if received != sequence or type(success) is not bool:
                    raise RuntimeError("cache owner completion identity mismatch")
                if not success:
                    message, poisoned = result
            except Exception:
                self.failed.value = _UNKNOWN
                raise
            if not success:
                # A confirmed non-poisoned failure can leave partial imports
                # to retire. Keep data commands gated while allowing cleanup.
                confirmed_cleanup = operation in ("fabric_pid", "register", "stop") and poisoned is False
                self.failed.value = _STOP_ONLY if confirmed_cleanup else _UNKNOWN
                raise RuntimeError(f"cache owner failed: {message}")
            if operation == "stop":
                self.stopped.value = True
            return result

    def stop(self):
        try:
            self.call("stop")
        except RuntimeError:
            if self.failed.value != _STOP_ONLY or self.stopped.value:
                raise
            self.call("stop")


def endpoints(context, ranks):
    result = []
    for _ in range(ranks):
        parent, child = context.Pipe()
        result.append(Endpoint(parent, child, context.Value("Q", 0), context.Lock(),
                               context.Value("b", False), context.Value("b", False),
                               context.Value("b", False)))
    return tuple(result)


@dataclass(slots=True)
class Storage:
    group: str
    size: int  # Payload bytes per rank, excluding extent padding.
    extents: tuple
    active: int = 0
    complete: bool = False
    uncertain: bool = False


@dataclass(frozen=True, eq=False)
class RestoreWindow:
    offset: int
    size: int


@dataclass(slots=True)
class Job:
    future: Future | None
    ranks: tuple
    operation: str
    handle: int
    page: int
    storage: Storage
    enqueued: int
    request: str | None
    work: bool = False
    proof: dict | BaseException | None = None

    def result(self):
        """Queue consumers read this only after pop_completed has published the batch."""
        if isinstance(self.proof, BaseException):
            raise self.proof
        if self.proof is None:
            raise RuntimeError("cache LOAD has no completion proof")
        return self.proof


class SimplerBackend:
    def __init__(self, owners, geometry, capacity, *, trace=None, batch_bytes=None, restore_windows=False):
        self.owners, self.geometry = owners, geometry
        self.tp = geometry["tp"]
        # Replicated pages have one DDR extent but still need every TP destination.
        self.fanout = self.tp if geometry.get("replicated") else 1
        self.copies = self.tp // self.fanout
        self._routes = tuple(tuple(range(i, i + self.tp)) for i in range(0, len(owners) - self.tp + 1, self.tp))
        self._sizes = {name: sum(layers * size for _, layers, _, size, _ in fields)
                       for name, fields in geometry["groups"].items()}
        self._limits = {name: min(field[2] for field in fields) for name, fields in geometry["groups"].items()}
        self._group_ids = {name: idx for idx, name in enumerate(geometry["groups"])}
        self._group_layouts = tuple(
            (idx, tuple((name, base, page_bytes, layers, blocks * page_bytes)
                        for name, layers, blocks, page_bytes, base in fields))
            for idx, fields in enumerate(geometry["groups"].values())
        )
        self._compact_registered = [False] * len(owners)
        self._use_compact = all(getattr(owner, "supports_compact", False) for owner in owners)
        self.batch_bytes = batch_bytes if batch_bytes is not None else dict.fromkeys(("store", "load"), BATCH_BYTES)
        self._min_batch_bytes = min(self.batch_bytes.values())
        self._group_span_counts = {name: len(fields) for name, fields in geometry["groups"].items()}
        self.largest_page = max(self.footprint((name, 0, 0)) for name in geometry["groups"])
        if capacity < self.largest_page:
            raise ValueError(f"DDR pool capacity {capacity} is smaller than the largest page footprint "
                             f"{self.largest_page}")
        self.extents = Extents(capacity)
        self.capacity = capacity
        self.restore_windows = ()
        if restore_windows:
            if self.tp != 1:
                raise ValueError("file restore requires a single DDR range per page")
            size = max(self.largest_page, min(self.batch_bytes["load"], capacity // 4) // PAGESIZE * PAGESIZE)
            self.capacity -= 2 * size
            if self.capacity < self.largest_page:
                raise ValueError("DDR budget cannot hold two restore windows and a cache page")
            ranges = self.extents.reserve(object(), 2, size)
            self.restore_windows = tuple(RestoreWindow(*region) for region in ranges)
        self.queue = SimpleQueue()
        # Advisory only. One copy per page, including batches awaiting the last TP reader.
        self.pending_bytes = Counter()
        self._last_batch = {}
        self.completed = {operation: SimpleQueue() for operation in ("store", "load")}
        self.notify = None
        self.records = {}
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.closing = False
        self.work_unknown = False
        self.close_error = None
        self.trace = trace
        self.batch_ids = count(1)
        self.thread = threading.Thread(target=self._run, name="cache-transfer-progress", daemon=False)
        self.thread.start()

    def set_notify(self, notify):
        self.notify = notify

    def load_backlog(self, partition, fresh):
        """Estimate queued bytes for replicated TP history without waiting for the progress thread."""
        if self.fanout == 1:
            raise ValueError("LOAD backlog is tracked only for replicated TP history")
        direction, active, start = self._last_batch.get(partition, (None, 0, 0))
        reads = self.pending_bytes[partition, "load"]
        writes = self.pending_bytes[partition, "store"]
        if direction == "load":
            reads = max(0, reads - active)
        else:
            writes = max(0, writes - active)
        reads += fresh
        # At most one STORE precedes each queued LOAD batch. The active
        # transfer is accounted for separately, including its elapsed time.
        batches = (reads + self.batch_bytes["load"] - 1) // self.batch_bytes["load"]
        before = max(0, batches - int(direction != "load"))
        elapsed_ms = (time.monotonic_ns() - start) / 1e6 if active else 0
        return reads, min(writes, before * self.batch_bytes["store"]), direction, active, elapsed_ms

    def pop_completed(self, operation):
        """Yield STORE handles or LOAD (handle, destination partition) pairs."""
        queue = self.completed[operation]
        while True:
            try:
                yield from queue.get_nowait()
            except Empty:
                return

    def size(self, source):
        return self.copies * self._sizes[source[0]]

    def footprint(self, source):
        size = self._sizes[source[0]]
        return self.copies * ((size + PAGESIZE - 1) // PAGESIZE * PAGESIZE)

    def _route(self, source):
        group, partition, page = source
        if not 0 <= partition < len(self._routes):
            raise ValueError("offload cache partition out of range")
        if not 0 <= page < self._limits[group]:
            raise ValueError("offload page outside physical region")
        return self._routes[partition]

    def _spans(self, group, page):
        spans, offset = [], 0
        for name, layers, blocks, page_bytes, base in self.geometry["groups"][group]:
            spans.append((name, base + page * page_bytes, offset, page_bytes, layers, blocks * page_bytes))
            offset += layers * page_bytes
        return tuple(spans)

    def plan(self, source):
        return self._route(source), self._spans(source[0], source[2]), self._sizes[source[0]]

    def reserve(self, handle, source):
        self._route(source)
        group = source[0]
        size = self._sizes[group]
        if size > self._min_batch_bytes or self._group_span_counts[group] > BATCH_SPANS:
            raise ValueError("cache page exceeds native batch capacity")
        with self.lock:
            if self.closing:
                raise RuntimeError("cache backend is closing")
            extents = self.extents.reserve(handle, self.copies, size)
            if extents is None:
                return False
            self.records[handle] = Storage(group, size, extents)
            return True

    def _submit(self, operation, copies, *, request=None, queued=False):
        with self.lock:
            if self.closing:
                raise RuntimeError("cache backend is closing")
            jobs = []
            for handle, source in copies:
                ranks = self._route(source)
                storage = self.records[handle]
                if (source[0] != storage.group or self._sizes[source[0]] != storage.size or storage.uncertain
                        or (operation == "load" and not storage.complete)
                        or (operation == "store" and (storage.complete or storage.active))):
                    raise ValueError("cache storage layout or generation mismatch")
                jobs.append(Job(None if queued else Future(), ranks, operation, handle, source[2], storage, 0, request))
            return self._enqueue(jobs)

    def _enqueue(self, jobs):
        """Account for validated page and restore-window jobs under the submission lock."""
        if jobs:
            enqueued = time.monotonic_ns()
            for job in jobs:
                job.enqueued = enqueued
                job.storage.active += 1
                if self.fanout > 1:
                    self.pending_bytes[job.ranks[0] // self.tp, job.operation] += job.storage.size
            self.queue.put_nowait(jobs)
            self.wake.set()
        return tuple(job if job.future is None else job.future for job in jobs)

    def store(self, handle, source):
        return self._submit("store", ((handle, source),))[0]

    def store_many(self, copies):
        return self._submit("store", copies)

    def load(self, copies, *, request=None):
        return self._submit("load", copies, request=request)

    def load_queued(self, copies, *, request):
        # Shared LOADs outlive individual waiters. The batch completion queue
        # already synchronizes publication, so no per-page condition is needed.
        return self._submit("load", copies, request=request, queued=True)

    def host_extent(self, handle):
        """Return the single DDR extent of a confirmed page held by the caller."""
        with self.lock:
            storage = self.records[handle]
            if not storage.complete or storage.uncertain or len(storage.extents) != 1:
                raise RuntimeError("cache page has no confirmed single DDR extent")
            return storage.extents[0]

    def load_window(self, window, copies):
        """Queue H2D from confirmed file reads in caller-owned DDR windows."""
        with self.lock:
            if self.closing or self.work_unknown:
                raise RuntimeError("cache work ranges are closing or quarantined")
            if window not in self.restore_windows:
                raise ValueError("unknown DDR restore window")
            jobs, offset = [], window.offset
            for handle, destination, request in copies:
                ranks = self._route(destination)
                size = self._sizes[destination[0]]
                length = self.footprint(destination)
                if offset + length > window.offset + window.size:
                    raise ValueError("restore exceeds the DDR work window")
                storage = Storage(destination[0], size, ((offset, length),), complete=True)
                jobs.append(Job(Future(), ranks, "load", handle, destination[2], storage, 0, request, work=True))
                offset += length
            return self._enqueue(jobs)

    def release(self, handle):
        future = Future()
        with self.lock:
            storage = self.records[handle]
            if storage.active or storage.uncertain or not storage.complete:
                raise RuntimeError("cache storage still has native users")
            self.extents.release(handle)
            del self.records[handle]
        future.set_result(None)
        return future

    def _finish(self, jobs, ranks, calls, dispatched, batch_id, compact=False):
        try:
            replies = [call.result() for call in calls]
            if compact:
                expected_bytes = sum(job.storage.size for job in jobs)
                expected_pages = len(jobs)
                for reply in replies:
                    if reply[0] != expected_bytes or reply[7] != expected_pages:
                        raise RuntimeError("cache compact batch has incomplete native proof")
            else:
                for reply in replies:
                    if tuple(row["handle"] for row in reply["pages"]) != tuple(job.handle for job in jobs):
                        raise RuntimeError("cache batch completion identity mismatch")
                for index, job in enumerate(jobs):
                    results = [reply["pages"][index] for reply in replies]
                    if any(not row["stopped"] or not row["native_completed"]
                           or row["bytes"] != job.storage.size for row in results):
                        raise RuntimeError("cache batch has incomplete native proof")
            rank_count = len(ranks)
            with self.lock:
                for job in jobs:
                    job.storage.active -= 1
                    job.storage.complete = True
            for job in jobs:
                proof = dict(bytes=rank_count * job.storage.size, stopped=True, native_completed=True)
                if job.future is None:
                    job.proof = proof
                else:
                    job.future.set_result(proof)
            logger.debug("kv_offload_batch direction=%s pages=%d owners=%d bytes=%d rpc_ms=%.3f",
                         jobs[0].operation, len(jobs), len(replies),
                         rank_count * sum(job.storage.size for job in jobs),
                         (time.monotonic_ns() - dispatched) / 1e6)
        except BaseException as error:
            # An uncertain batch retains all ranges and the caller's HBM pins.
            self.work_unknown |= any(job.work for job in jobs)
            for job in jobs:
                job.storage.uncertain = True
                if job.future is None:
                    job.proof = error
                elif not job.future.done():
                    job.future.set_exception(error)
            if self.trace is not None:
                self.trace.emit("batch_failed", batch_id=batch_id, direction=jobs[0].operation,
                    requests=sorted({job.request for job in jobs if job.request is not None}),
                    pages=len(jobs), native_completed=False, error_type=type(error).__name__)
            return
        finally:
            # One notification per batch, after every TP owner has returned.
            if self.fanout > 1:
                with self.lock:
                    key = ranks[0] // self.tp, jobs[0].operation
                    self.pending_bytes[key] -= sum(j.storage.size for j in jobs)
            if jobs[0].operation == "load":
                destination = jobs[0].ranks[0] // self.tp
                completed = tuple((job.handle, destination) for job in jobs if not job.work)
                if completed:
                    self.completed["load"].put(completed)
            else:
                self.completed["store"].put(tuple(job.handle for job in jobs))
            notify = self.notify
            if notify is not None:
                notify()
        if self.trace is not None:
            try:
                ended = time.monotonic_ns()
                groups = Counter(job.storage.group for job in jobs)
                common = dict(batch_id=batch_id, direction=jobs[0].operation, pages=len(jobs),
                    bytes=sum(job.storage.size for job in jobs), groups=groups,
                    ssd_pages=sum(job.work for job in jobs),
                    requests=sorted({job.request for job in jobs if job.request is not None}),
                    queue_ns=sum(dispatched-job.enqueued for job in jobs),
                    queue_max_ns=max(dispatched-job.enqueued for job in jobs),
                    rpc_start_ns=dispatched, rpc_end_ns=ended)
                for rank, reply in zip(ranks, replies):
                    if compact:
                        self.trace.emit("batch", **common, partition=rank // self.tp, owner=rank,
                            prepare_start_ns=reply[4], prepare_end_ns=reply[5],
                            native_start_ns=reply[1], submitted_ns=reply[2],
                            completed_ns=reply[3], native_commands=reply[6])
                    else:
                        self.trace.emit("batch", **common, partition=rank // self.tp, owner=rank,
                            prepare_start_ns=reply["prepare_start_ns"], prepare_end_ns=reply["prepare_end_ns"],
                            native_start_ns=reply["started_ns"], submitted_ns=reply["submitted_ns"],
                            completed_ns=reply["completed_ns"], native_commands=reply["native_commands"])
            except Exception:
                self.trace.emit("diagnostic_failed", batch_id=batch_id, reason="batch_metadata")
                logger.warning("DDR batch diagnostics unavailable; native result is unchanged", exc_info=True)

    def _call_compact(self, rank, direction, raw_pages):
        owner = self.owners[rank]
        if not self._compact_registered[rank]:
            owner.call("register_groups", self._group_layouts)
            self._compact_registered[rank] = True
        return owner.call("copy_batch_compact", (direction, raw_pages))

    def _dispatch(self, executor, jobs, ranks, direction):
        dispatched = time.monotonic_ns()
        calls = []
        if self._use_compact:
            group_ids = self._group_ids
            if self.copies == 1:
                flat = array("Q")
                for job in jobs:
                    off, alloc = job.storage.extents[0]
                    flat.extend((job.handle, off, alloc, group_ids[job.storage.group], job.page))
                raw_pages = flat.tobytes()
                for rank in ranks:
                    call = executor.submit(self._call_compact, rank, direction, raw_pages)
                    call.add_done_callback(lambda _: self.wake.set())
                    calls.append(call)
            else:
                for lane, rank in enumerate(ranks):
                    flat = array("Q")
                    for job in jobs:
                        off, alloc = job.storage.extents[lane]
                        flat.extend((job.handle, off, alloc, group_ids[job.storage.group], job.page))
                    call = executor.submit(self._call_compact, rank, direction, flat.tobytes())
                    call.add_done_callback(lambda _: self.wake.set())
                    calls.append(call)
            return jobs, ranks, calls, dispatched, next(self.batch_ids), True
        # Materialize field descriptors once, off the admission thread.
        spans = [self._spans(job.storage.group, job.page) for job in jobs]
        for lane, rank in enumerate(ranks):
            index = lane if self.copies > 1 else 0
            payload = tuple((job.handle, *job.storage.extents[index], fields)
                            for job, fields in zip(jobs, spans, strict=True))
            call = executor.submit(self.owners[rank].call, "copy_batch", (direction, payload))
            call.add_done_callback(lambda _: self.wake.set())
            calls.append(call)
        return jobs, ranks, calls, dispatched, next(self.batch_ids), False

    def _run(self):
        pending = [dict(store=deque(), load=deque()) for _ in range(len(self.owners) // self.tp)]
        next_writer = [0] * len(pending)
        active = {}
        with ThreadPoolExecutor(max_workers=len(self.owners), thread_name_prefix="cache-owner-rpc") as executor:
            while True:
                self.wake.clear()
                for partition, batches in tuple(active.items()):
                    if all(call.done() for _, _, calls, _, _, _ in batches for call in calls):
                        for batch in batches:
                            self._finish(*batch)
                        self._last_batch[partition] = (self._last_batch[partition][0], 0, 0)
                        del active[partition]
                while True:
                    try:
                        submitted = self.queue.get_nowait()
                    except Empty:
                        break
                    for job in submitted:
                        pending[job.ranks[0] // self.tp][job.operation].append(job)
                now_ns = time.monotonic_ns()
                store_coalesce_bytes = min(16 << 20, self.batch_bytes["store"] // 2)
                for partition, waiting in enumerate(pending):
                    if partition in active or not any(waiting.values()):
                        continue
                    previous = self._last_batch.get(partition, (None, 0, 0))[0]
                    # Prioritize latency-sensitive LOADs over background STOREs unless
                    # STORE backlog is deep enough to risk pinning too much HBM.
                    store_backlog = len(waiting["store"])
                    direction = ("load" if waiting["load"] and
                                 (previous != "load" or store_backlog < 2048)
                                 else "store")
                    queue = waiting[direction]
                    if (direction == "store" and self._use_compact and not self.closing
                            and not waiting["load"] and store_coalesce_bytes > 0):
                        # Coalesce consecutive small chunk STOREs (~3.4 MB each, ~110 ms/step) into
                        # larger batches up to 350 ms so owner RPCs drop ~4x while pinning <0.1% HBM.
                        if (sum(j.storage.size for j in queue) < store_coalesce_bytes
                                and now_ns - queue[0].enqueued < 350_000_000):
                            continue
                    jobs, payload_bytes, descriptors = [], 0, 0
                    while queue:
                        job = queue.popleft()
                        size, count = job.storage.size, len(self.geometry["groups"][job.storage.group])
                        if jobs and (payload_bytes + size > self.batch_bytes[direction]
                                     or descriptors + count > BATCH_SPANS):
                            queue.appendleft(job)
                            break
                        if job.future is not None and not job.future.set_running_or_notify_cancel():
                            with self.lock:
                                job.storage.active -= 1
                                if self.fanout > 1:
                                    self.pending_bytes[partition, direction] -= size
                                if job.operation == "store":
                                    self.extents.release(job.handle)
                                    del self.records[job.handle]
                            continue
                        jobs.append(job)
                        payload_bytes += size
                        descriptors += count
                    if not jobs:
                        continue
                    ranks = jobs[0].ranks
                    if direction == "store" and self.fanout > 1:
                        # Stripe whole pages, never have two ranks write the same extent.
                        first = next_writer[partition]
                        active[partition] = [
                            self._dispatch(executor, jobs[i::self.tp], (ranks[(first + i) % self.tp],), direction)
                            for i in range(min(self.tp, len(jobs)))
                        ]
                        next_writer[partition] = (first + len(jobs)) % self.tp
                    else:
                        active[partition] = [self._dispatch(executor, jobs, ranks, direction)]
                    self._last_batch[partition] = (direction, payload_bytes, active[partition][0][3])
                if self.closing and not active and self.queue.empty() and all(not any(q.values()) for q in pending):
                    try:
                        if self.work_unknown or any(
                            storage.active or storage.uncertain for storage in self.records.values()
                        ):
                            raise RuntimeError("cache owner work is still uncertain")
                        calls = [executor.submit(owner.stop) for owner in self.owners]
                        for call in calls:
                            call.result()
                        self.records.clear()
                        self.extents.allocations.clear()
                    except BaseException as error:
                        self.close_error = error
                    return
                self.wake.wait(.01)

    def close(self):
        with self.lock:
            self.closing = True
        self.wake.set()
        self.thread.join()
        if self.close_error is not None:
            raise self.close_error
        for owner in self.owners:
            owner.parent.close()
