# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Strided SWA snapshots in the rank process that already maps the cache."""

import ctypes as ct
import logging


class WindowSnapshots:
    """Local pinned images. Only the Prefill owner's LRU chooses what survives."""

    def __init__(self, context, regions, layout):
        self.context = context
        self.images = {}
        self.pending = False
        self.layout = layout
        self.layers, self.blocks, *widths = layout
        self.regions = []
        self.nbytes = 0
        if min(layout) <= 0:
            raise ValueError("invalid window layout")
        for name, width in zip(("window_payload", "window_scale"), widths, strict=True):
            region = regions[name]
            pitch = width * self.blocks
            if pitch * self.layers != region.extent:
                raise ValueError("window geometry differs from registered extent")
            self.regions.append((region.handle["address"], pitch, width, self.nbytes))
            self.nbytes += width * self.layers
        acl = context.acl
        ptr, size = ct.c_void_p, ct.c_size_t
        acl.aclrtMallocHost.argtypes = [ct.POINTER(ptr), size]
        acl.aclrtFreeHost.argtypes = [ptr]
        acl.aclrtMemcpy2dAsync.argtypes = [ptr, size, ptr, size, size, size, ct.c_int, ptr]
        acl.aclrtCreateStream.argtypes = [ct.POINTER(ptr)]
        acl.aclrtSynchronizeStream.argtypes = [ptr]
        acl.aclrtDestroyStream.argtypes = [ptr]
        self.stream = ptr()
        context.check(acl.aclrtCreateStream(ct.byref(self.stream)))

    def _reserve(self, items, live):
        stale = self.images.keys() - set(live)
        for key, _ in items:
            if stale:
                self.images[key] = self.images.pop(stale.pop())
            else:
                address = ct.c_void_p()
                self.context.check(self.context.acl.aclrtMallocHost(ct.byref(address), self.nbytes))
                self.images[key] = address.value
        for key in stale:
            self._retire(self.context.acl.aclrtFreeHost, self.images.pop(key))

    def copy(self, layout, items, live):
        saving = live is not None
        if layout != self.layout or any(not 0 <= block < self.blocks for _, block in items):
            raise ValueError("invalid checkpoint geometry or block")
        if any((key in self.images) == saving for key, _ in items):
            raise ValueError("stale checkpoint identity")
        if saving:
            if len({key for key, _ in items}) != len(items):
                raise ValueError("duplicate checkpoint save")
            self._reserve(items, live)
        if not items:
            return
        acl, check = self.context.acl, self.context.check
        self.pending = True
        try:
            for key, block in items:
                for base, pitch, width, offset in self.regions:
                    device, host = base + block * width, self.images[key] + offset
                    dst, dp, src, sp = (host, width, device, pitch) if saving else (device, pitch, host, width)
                    check(acl.aclrtMemcpy2dAsync(dst, dp, src, sp, width, self.layers,
                                               2 if saving else 1, self.stream))
        finally:
            # A failed second submission still leaves the first copy in flight.
            check(acl.aclrtSynchronizeStream(self.stream))
            self.pending = False

    def _retire(self, operation, handle):
        # Only idle local resources reach here. Never reuse a handle after a failed free.
        try:
            self.context.check(operation(handle))
        except RuntimeError:
            logging.getLogger(__name__).exception("SWA snapshot cleanup failed for %s", operation)

    def close(self):
        if self.pending:
            raise RuntimeError("cannot release snapshots with unknown copy completion")
        self._reserve((), ())
        self._retire(self.context.acl.aclrtDestroyStream, self.stream)
