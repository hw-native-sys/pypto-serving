# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Instance-local SSD residency and bounded handoff to the existing H2D queue."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
import time

from .manager import CacheTier, Page
from .policy import LRU
from .pool import Extents

logger = logging.getLogger(__name__)


class FileReadError(OSError):
    """The file read stopped before this page was submitted to H2D."""


@dataclass(frozen=True)
class FilePage:
    key: tuple
    handle: int
    size: int
    charge: int


@dataclass
class Entry:
    page: FilePage
    offset: int
    ready: bool = False
    readers: int = 0


@dataclass
class Read:
    entry: Entry
    destination: tuple
    request: str
    future: Future


class SSDArchive:
    """The engine loop owns the directory and leases. The file owner moves bytes."""

    def __init__(self, tier, owner, capacity, *, write_bytes):
        self.tier, self.backend, self.owner = tier, tier.backend, owner
        largest = self.backend.largest_page
        if capacity < largest:
            raise ValueError("SSD budget cannot hold the largest cache page")
        self.space = Extents(capacity)
        self.windows = self.backend.restore_windows
        self.write_bytes = max(largest, write_bytes)
        self.entries, self.policy = {}, LRU()
        self.stores, self.reads, self.completed = deque(), deque(), deque()
        self.active, self.native = None, {}
        self.closing, self.last_direction = False, "write"
        self.evictions = 0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cache-file-rpc")
        tier.on_store = self.stored

    def stored(self, page: Page):
        if not self.closing and page.key not in self.entries:
            self.stores.extend(self.tier.acquire((page.key,)))

    def lookup(self, key):
        entry = self.entries.get(key)
        return entry.page if entry is not None and entry.ready else None

    def load(self, page, destination, request):
        entry = self.entries[page.key]
        if not entry.ready or entry.page is not page:
            raise RuntimeError("SSD load requires a current file page")
        entry.readers += 1
        self.policy.on_access(page.key, time.monotonic())
        future = Future()
        future.set_running_or_notify_cancel()
        self.reads.append(Read(entry, destination, request, future))
        if len(self.reads) == 1:
            self._notify()
        return future

    def _remove(self, entry):
        key = entry.page.key
        del self.entries[key]
        self.policy.on_remove(key)
        self.space.release(entry.page.handle)

    def _reserve(self, page, discarded):
        extent = self.space.reserve(page.handle, 1, page.charge)
        while extent is None:
            victim = next((self.entries[key] for key in self.policy.candidates(time.monotonic())
                           if not self.entries[key].readers), None)
            if victim is None:
                return None
            self._remove(victim)
            discarded.append((victim.offset, victim.page.charge))
            self.evictions += 1
            extent = self.space.reserve(page.handle, 1, page.charge)
        entry = self.entries[page.key] = Entry(page, extent[0][0])
        return entry

    def _submit_file(self, direction, jobs, ranges, *, window=None, discarded=()):
        submitted = time.monotonic_ns() if self.tier.trace is not None else 0
        payload = direction, tuple(sorted(ranges)), tuple(sorted(discarded))
        future = self.executor.submit(self.owner.call, "transfer", payload)
        self.active = direction, jobs, window, submitted, future
        self.last_direction = direction
        future.add_done_callback(self._notify)

    def _notify(self, _=None):
        if self.tier.notify is not None:
            self.tier.notify()

    def _start_write(self):
        jobs, ranges, discarded = [], [], []
        remaining = self.write_bytes
        while self.stores and self.stores[0].charge <= remaining:
            page = self.stores[0]
            entry = self._reserve(FilePage(page.key, page.handle, page.size, page.charge), discarded)
            if entry is None:
                break
            self.stores.popleft()
            host, length = self.backend.host_extent(page.handle)
            jobs.append((entry, page))
            ranges.append((entry.offset, host, length))
            remaining -= length
        if jobs or discarded:
            self._submit_file("write", jobs, ranges, discarded=discarded)

    def _finish_read(self, read, *, error=None, proof=None):
        self.completed.append((read.destination[1], *read.entry.page.key))
        if error is None:
            read.future.set_result(proof)
        else:
            read.future.set_exception(error)

    def _release_reader(self, entry, *, failed=False):
        entry.readers -= 1
        if failed:
            entry.ready = False
            self.policy.on_remove(entry.page.key)
        if not entry.readers and not entry.ready:
            self._remove(entry)

    def _start_read(self, window):
        jobs, ranges = [], []
        cursor = window.offset
        # A shared file page may feed different partitions. Keep their reads
        # in separate vector batches so the file ranges never overlap.
        seen = set()
        while self.reads:
            read = self.reads[0]
            entry = read.entry
            if not entry.ready:
                self.reads.popleft()
                self._release_reader(entry)
                self._finish_read(read, error=FileReadError("SSD page invalidated"))
                continue
            length = entry.page.charge
            if cursor + length > window.offset + window.size or entry.offset in seen:
                break
            self.reads.popleft()
            seen.add(entry.offset)
            jobs.append(read)
            ranges.append((entry.offset, cursor, length))
            cursor += length
        if jobs:
            self._submit_file("read", jobs, ranges, window=window)

    def pump(self):
        for window, (reads, native) in tuple(self.native.items()):
            if all(future.done() for future in native):
                proofs = [CacheTier.completed(future, read.entry.page.size)
                          for read, future in zip(reads, native, strict=True)]
                for read, proof in zip(reads, proofs, strict=True):
                    self._finish_read(read, proof=proof)
                del self.native[window]
        if self.active is not None:
            direction, jobs, window, submitted, future = self.active
            if not future.done():
                return
            result = future.result()  # No reply means no release of the borrowed ranges.
            pages = [job.entry.page for job in jobs] if direction == "read" else [page for _, page in jobs]
            expected = sum(page.charge for page in pages)
            error = result.get("error")
            if not error and (result.get("file_completed") is not True or result.get("physical_bytes") != expected):
                raise RuntimeError("incomplete SSD file proof")
            if self.tier.trace is not None:
                requests = sorted({job.request for job in jobs}) if direction == "read" else []
                self.tier.trace.emit("ssd_file", direction=direction, pages=len(pages),
                    bytes=0 if error else sum(page.size for page in pages), physical_bytes=0 if error else expected,
                    submitted_ns=submitted, started_ns=result.get("started_ns"), io_ns=result.get("io_ns"),
                    syscalls=result.get("syscalls"), requests=requests, evictions=self.evictions, error=error)
            if direction == "write":
                for entry, _ in jobs:
                    if error:
                        self._remove(entry)
                    else:
                        entry.ready = True
                        self.policy.on_publish(entry.page.key, time.monotonic())
                self.tier.release(pages)
                if error:
                    logger.warning("kv_ssd_store_failed error=%s", error)
            else:
                for read in jobs:
                    self._release_reader(read.entry, failed=bool(error))
                if error:
                    for read in jobs:
                        self._finish_read(read, error=FileReadError(error))
                else:
                    native = self.backend.load_window(window, (
                        (read.entry.page.handle, read.destination, read.request) for read in jobs))
                    self.native[window] = jobs, native
            self.active = None
        window = next((offset for offset in self.windows if offset not in self.native), None)
        if self.stores and (not self.reads or window is None or self.last_direction == "read"):
            self._start_write()
        if self.active is None and self.reads and window is not None:
            self._start_read(window)

    def pop_loaded(self):
        while self.completed:
            yield self.completed.popleft()

    def begin_close(self):
        self.closing = True
        self.tier.release(tuple(self.stores))
        self.stores.clear()

    def idle(self):
        return not (self.active or self.native or self.reads or self.stores or self.completed)

    def close(self):
        self.executor.shutdown(wait=True)
