# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Direct file I/O over leased ranges of an existing Host backing."""

from collections import deque
import ctypes
import errno
from itertools import islice
from mmap import PAGESIZE, mmap
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time


class DirectFile:
    def __init__(self, root, capacity):
        if capacity < PAGESIZE or capacity % PAGESIZE:
            raise ValueError("SSD capacity must be aligned and hold at least one page")
        self.capacity = capacity
        self.iov_max = os.sysconf("SC_IOV_MAX")
        self.fallocate = ctypes.CDLL(None, use_errno=True).fallocate
        self.fallocate.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64)
        self.fallocate.restype = ctypes.c_int
        self.directory = TemporaryDirectory(prefix=".pypto-cache-", dir=root)
        self.fd = None
        try:
            self.fd = os.open(Path(self.directory.name) / "pages", os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_DIRECT, 0o600)
            with mmap(-1, PAGESIZE) as probe:
                probe[:] = b"p" * PAGESIZE
                self._vector_io(os.pwritev, 0, (probe,))
                probe[:] = b"\0" * PAGESIZE
                self._vector_io(os.preadv, 0, (probe,))
                if probe[:] != b"p" * PAGESIZE:
                    raise OSError("SSD direct I/O probe contents do not match")
                self._punch(0, PAGESIZE)
            os.ftruncate(self.fd, 0)
        except BaseException:
            self.close()
            raise

    def _punch(self, offset, length):
        # Keep file offsets stable for other entries while dropping the physical blocks.
        while self.fallocate(self.fd, 0x01 | 0x02, offset, length):
            code = ctypes.get_errno()
            if code != errno.EINTR:
                raise OSError(code, f"SSD hole-punch failed: {os.strerror(code)}")

    def _vector_io(self, syscall, offset, views):
        pending = deque(views)
        calls = 0
        while pending:
            vectors = list(islice(pending, self.iov_max))
            try:
                calls += 1
                size = syscall(self.fd, vectors, offset)
            except InterruptedError:
                continue
            if not 0 < size <= sum(map(len, vectors)) or size % PAGESIZE:
                raise OSError("SSD I/O made no aligned progress or reached EOF")
            offset += size
            while pending and size >= len(pending[0]):
                size -= len(pending.popleft())
            if size:
                pending[0] = memoryview(pending[0])[size:]
        return calls

    def transfer(self, pool, operation, ranges, discarded):
        """Transfer (file offset, DDR offset, physical bytes) across one backing."""
        if (operation not in ("read", "write") or not (ranges or discarded)
                or (operation != "write" and discarded) or pool.base % PAGESIZE):
            raise ValueError("invalid SSD transfer")
        file_end = 0
        for offset, host, length in ranges:
            if (any(type(value) is not int or value % PAGESIZE for value in (offset, host, length))
                    or offset < file_end or host < 0 or length <= 0
                    or offset + length > self.capacity or host + length > pool.nbytes):
                raise ValueError("unaligned, overlapping or out-of-range SSD span")
            file_end = offset + length
        holes = []
        for offset, length in discarded:
            if (any(type(value) is not int or value % PAGESIZE for value in (offset, length))
                    or offset < 0 or length <= 0 or offset + length > self.capacity
                    or (holes and offset < sum(holes[-1]))):
                raise ValueError("invalid SSD discard range")
            if holes and offset == sum(holes[-1]):
                begin, previous = holes[-1]
                holes[-1] = begin, previous + length
            else:
                holes.append((offset, length))
        syscall = os.preadv if operation == "read" else os.pwritev
        calls, start, end, views = 0, 0, 0, []
        started = time.monotonic_ns()
        # Retire old slots before any writes to newly allocated ranges in this command.
        for offset, length in holes:
            self._punch(offset, length)
        for offset, host, length in ranges:
            if views and offset != end:
                calls += self._vector_io(syscall, start, views)
                views.clear()
            if not views:
                start = offset
            view = memoryview((ctypes.c_ubyte * length).from_address(pool.base + host)).cast("B")
            views.append(view if operation == "read" else view.toreadonly())
            end = offset + length
        calls += self._vector_io(syscall, start, views)
        return dict(file_completed=True, physical_bytes=sum(length for _, _, length in ranges),
                    syscalls=calls, started_ns=started, io_ns=time.monotonic_ns() - started)

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)
        self.directory.cleanup()


class FileLane:
    """File commands run inside a copy owner, independently of its DMA thread."""

    def __init__(self, pool, channel, root, capacity):
        self.pool, self.channel = pool, channel
        self.stop = threading.Event()
        self.file = DirectFile(root, capacity)
        self.thread = threading.Thread(target=self._run, name="cache-file-io", daemon=False)
        try:
            self.thread.start()
        except BaseException:
            self.file.close()
            raise

    def _run(self):
        expected = 0
        try:
            while not self.stop.is_set():
                if not self.channel.poll(.1):
                    continue
                sequence, command, payload = self.channel.recv()
                expected += 1
                if sequence != expected or command != "transfer":
                    raise RuntimeError("invalid SSD owner command")
                try:
                    result = self.file.transfer(self.pool, *payload)
                except OSError as error:
                    # The syscall has returned and cannot access leased ranges again.
                    result = dict(file_completed=False, error=str(error))
                self.channel.send((sequence, True, result))
        except EOFError:
            pass
        finally:
            self.channel.close()

    def close(self):
        self.stop.set()
        self.thread.join(5)
        if self.thread.is_alive():
            raise RuntimeError("SSD I/O has not stopped")
        self.file.close()
