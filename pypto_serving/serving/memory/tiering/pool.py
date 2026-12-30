# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Aligned DDR extents; content identity and eviction stay in CacheTier."""

import ctypes
from pathlib import Path
from mmap import PAGESIZE


class Extents:
    """O(1) boundary-tag coalescing + per-size slab extent allocator.

    Groups allocations of each page size into contiguous slabs so mixed
    cache groups (e.g. 69,632 B c2a and 49,152 B c1a) do not interleave
    and checkerboard under steady-state LRU eviction, while boundary-tag
    coalescing merges adjacent freed spans in strict O(1) without sorting.
    """

    _SLAB_PAGES = 64

    def __init__(self, capacity):
        if type(capacity) is not int or capacity < PAGESIZE:
            raise ValueError("DDR pool must hold at least one physical page")
        aligned = capacity // PAGESIZE * PAGESIZE
        self._by_start: dict[int, int] = {0: aligned}
        self._by_end: dict[int, int] = {aligned: 0}
        self._buckets: dict[int, set[int]] = {aligned: {0}}
        self._slabs: dict[int, tuple[int, int]] = {}
        self.allocations: dict[object, tuple[tuple[int, int], ...]] = {}

    @property
    def free(self):
        self._flush_slabs()
        return sorted(self._by_start.items())

    def _remove_free(self, offset: int, size: int) -> None:
        del self._by_start[offset]
        del self._by_end[offset + size]
        bucket = self._buckets[size]
        bucket.remove(offset)
        if not bucket:
            del self._buckets[size]

    def _insert_free(self, offset: int, size: int) -> None:
        left_start = self._by_end.get(offset)
        if left_start is not None:
            left_size = self._by_start[left_start]
            self._remove_free(left_start, left_size)
            offset = left_start
            size += left_size
        right_size = self._by_start.get(offset + size)
        if right_size is not None:
            self._remove_free(offset + size, right_size)
            size += right_size
        self._by_start[offset] = size
        self._by_end[offset + size] = offset
        bucket = self._buckets.get(size)
        if bucket is None:
            self._buckets[size] = {offset}
        else:
            bucket.add(offset)

    def _flush_slabs(self) -> None:
        if not self._slabs:
            return
        for cursor, remaining in self._slabs.values():
            if remaining > 0:
                self._insert_free(cursor, remaining)
        self._slabs.clear()

    def _alloc_from_buckets(self, size: int) -> int | None:
        if not self._buckets:
            return None
        max_size = max(self._buckets)
        if max_size < size:
            return None
        slab_bytes = size * self._SLAB_PAGES
        if max_size >= slab_bytes:
            offset = next(iter(self._buckets[max_size]))
            self._remove_free(offset, max_size)
            if max_size > slab_bytes:
                self._insert_free(offset + slab_bytes, max_size - slab_bytes)
            self._slabs[size] = (offset + size, slab_bytes - size)
            return offset
        best_size = min(k for k in self._buckets if k >= size)
        offset = next(iter(self._buckets[best_size]))
        self._remove_free(offset, best_size)
        if best_size > size:
            self._insert_free(offset + size, best_size - size)
        return offset

    def _alloc_one(self, size: int) -> int | None:
        bucket = self._buckets.get(size)
        if bucket:
            offset = next(iter(bucket))
            self._remove_free(offset, size)
            return offset
        slab = self._slabs.get(size)
        if slab is not None:
            cursor, remaining = slab
            if remaining == size:
                del self._slabs[size]
            else:
                self._slabs[size] = (cursor + size, remaining - size)
            return cursor
        offset = self._alloc_from_buckets(size)
        if offset is not None:
            return offset
        if self._slabs:
            self._flush_slabs()
            return self._alloc_from_buckets(size)
        return None

    def reserve(self, handle, copies, size):
        if handle in self.allocations or copies <= 0 or size <= 0:
            raise ValueError("invalid DDR storage generation")
        size = (size + PAGESIZE - 1) // PAGESIZE * PAGESIZE
        acquired = []
        for _ in range(copies):
            offset = self._alloc_one(size)
            if offset is None:
                for extent_off, extent_sz in acquired:
                    self._insert_free(extent_off, extent_sz)
                return None
            acquired.append((offset, size))
        result = tuple(acquired)
        self.allocations[handle] = result
        return result

    def release(self, handle):
        for offset, size in self.allocations.pop(handle):
            self._insert_free(offset, size)


def advise(address, size):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise.restype = ctypes.c_int
    if libc.madvise(address, size, 14):  # Linux MADV_HUGEPAGE, on the persistent VMA.
        raise OSError(ctypes.get_errno(), "cannot prepare DDR hugepage mapping")


def allocate_pool(capacity):
    """Materialize shared backing without concentrating it on the launch CPU's NUMA node."""
    from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id

    buffer = create_host_shared_buffer(capacity, mint_owner_instance_id(), 1)
    try:
        advise(buffer.base, buffer.nbytes)
        allowed = next(line.split(":", 1)[1].strip() for line in Path("/proc/self/status").read_text().splitlines()
                       if line.startswith("Mems_allowed_list:"))
        nodes = []
        for span in allowed.split(","):
            first, _, last = span.partition("-")
            nodes.extend(range(int(first), int(last or first) + 1))
        if len(nodes) > 1:
            bits = ctypes.sizeof(ctypes.c_ulong) * 8
            mask = (ctypes.c_ulong * (max(nodes) // bits + 1))()
            for node in nodes:
                mask[node // bits] |= 1 << (node % bits)
            numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
            numa.mbind.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong, ctypes.c_uint]
            numa.mbind.restype = ctypes.c_int
            # Linux's legacy nodemask ABI excludes maxnode-1; include the final allowed node.
            if numa.mbind(buffer.base, buffer.nbytes, 3, mask, max(nodes) + 2, 0):
                raise OSError(ctypes.get_errno(), "cannot interleave DDR pool across allowed NUMA nodes")
        ctypes.memset(buffer.base, 0, buffer.nbytes)
    except BaseException:
        buffer.close()  # No owner has received this backing yet.
        raise
    return buffer
