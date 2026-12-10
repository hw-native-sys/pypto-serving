# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Private DSpark adapter for persistent Host copy sources."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Any
import weakref

from pypto.runtime import DistributedWorker


class HostCopySource:
    """Worker-owned shared Host storage for repeated offset uploads."""

    def __init__(self, worker: DistributedWorker, buffer: Any) -> None:
        self._owner = weakref.ref(worker)
        self._worker = weakref.ref(worker._w)
        self._buffer = buffer
        self._lock = threading.Lock()
        self._active = 0
        self._released = False

    def _check_owner(self, worker: DistributedWorker) -> None:
        if self._owner() is not worker or self._worker() is not worker._w:
            raise ValueError("Host copy source belongs to a different worker generation")

    def host_view(self) -> memoryview:
        """Export a writable view. Drop all exports before releasing the source."""
        with self._lock:
            if self._released:
                raise ValueError("Host copy source is released")
            return self._buffer.host_view()

    @contextmanager
    def _borrow(self, worker: DistributedWorker, offset: int, nbytes: int):
        self._check_owner(worker)
        with self._lock:
            if self._released:
                raise ValueError("Host copy source is released")
            if offset + nbytes > self._buffer.nbytes:
                raise ValueError("Host copy source range exceeds its allocation")
            self._active += 1
        try:
            yield self._buffer
        finally:
            with self._lock:
                self._active -= 1

    def _release(self, worker: DistributedWorker) -> None:
        self._check_owner(worker)
        with self._lock:
            if self._released:
                return
            if self._active:
                raise RuntimeError("Host copy source is still being uploaded")
            worker._w.release_buffer(self._buffer)
            self._released = True


class PersistentHcWorker(DistributedWorker):
    """Extend the pinned worker with repeated control copies from one shared allocation."""

    def allocate_host_copy_source(self, nbytes: int) -> HostCopySource:
        """Allocate Host backing once for repeated explicit uploads."""
        self._require_open("allocate_host_copy_source")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError("Host copy source size must be a positive integer")
        return HostCopySource(self, self._w.create_buffer(nbytes))

    def release_host_copy_source(self, source: HostCopySource) -> None:
        """Release a source after its CPU views and outstanding uploads retire."""
        self._require_open("release_host_copy_source")
        source._release(self)

    def upload_host_copy_source(
        self,
        dst_dev_ptr: int,
        source: HostCopySource,
        nbytes: int,
        *,
        dst_offset: int = 0,
        src_offset: int = 0,
        worker_id: int = 0,
    ) -> None:
        """Copy from one persistent shared Host source into a device range."""
        self._require_open("upload_host_copy_source")
        dst = self._device_buffer(dst_dev_ptr, worker_id, "upload_host_copy_source")
        if type(dst_offset) is not int or dst_offset < 0:
            raise ValueError(f"dst_offset must be a non-negative int, got {dst_offset!r}")
        if type(src_offset) is not int or src_offset < 0:
            raise ValueError(f"src_offset must be a non-negative int, got {src_offset!r}")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")

        allocation_nbytes = int(dst.nbytes)
        if dst_offset + nbytes > allocation_nbytes:
            raise ValueError(
                f"upload_host_copy_source(dst_offset={dst_offset}, nbytes={nbytes}) exceeds "
                f"allocation size {allocation_nbytes}"
            )

        with source._borrow(self, src_offset, nbytes) as buffer:
            self._w.copy_to(dst, buffer, dst_offset=dst_offset, src_offset=src_offset, nbytes=nbytes)
