# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native A3 Fabric V2 writes from the existing per-rank transfer process."""

import ctypes as ct
import os
from dataclasses import asdict

import msgspec

from .fabric import acl_function, check_acl, copy_ranges
from .transfer import ExportOwner, Region, TransferError

_D2D = 3  # ACL_MEMCPY_DEVICE_TO_DEVICE
PROBE = "link_probe"
PROBE_WIDTH = 64


def probe_regions(runtime, owners, peer_capacity):
    """Keep link checks disjoint from KV pages and from other Prefill nodes."""
    import torch

    zeros = torch.zeros(PROBE_WIDTH * len(owners) * peer_capacity, dtype=torch.uint8)
    return tuple(owner.register(runtime, runtime.alloc_tensor(
        zeros.shape, zeros.dtype, init=zeros, worker_id=owner.rank, exportable=True), PROBE)
        for owner in owners)


def _validate(export, offset=0, size=None):
    if (export.handle_type != "fabric" or export.shareable_handle
            or not isinstance(export.fabric_handle, bytes) or len(export.fabric_handle) != 128
            or not 0 <= export.superpod_id < 0xFFFFFFFF):
        raise ValueError("HCCS requires a native Fabric V2 export")
    if size is not None and (type(offset) is not int or offset < 0 or size <= 0 or (offset | size) % 64
                             or not offset + size <= export.logical_bytes <= export.mapping_bytes):
        raise ValueError("Fabric view outside logical allocation")


def fabric_region(boot, rank, name, exported, device, offset, extent):
    if exported.device_id != device:
        raise ValueError("Fabric export belongs to a different device")
    _validate(exported, offset, extent)
    return Region(boot, rank, name, extent, dict(fabric=msgspec.msgpack.encode(asdict(exported)), offset=offset))


class FabricReceiver(ExportOwner):
    """D lends its buffers. Only P needs an independent ACL context and stream."""

    def start(self, device_id):
        self.device_id = device_id

    def register(self, runtime, tensor, name):
        _, exported, _ = self._export(runtime, tensor)
        return fabric_region(self.boot, self.rank, name, exported, self.device_id,
                             int(getattr(tensor, "byte_offset", 0)), tensor.nbytes)

    def call(self, operation, **payload):
        if operation != "profile":
            raise ValueError("Fabric receiver cannot submit writes")

    def close(self, *, startup_failed=False):
        if self.retained:
            raise RuntimeError("cannot retire live Fabric exports")


class _Stream:
    """One ordered lane per transfer owner. Only its owner thread waits for DMA."""

    def __init__(self):
        acl = ct.CDLL("libascendcl.so")
        p, n = ct.c_void_p, ct.c_size_t
        self.copy = acl_function(acl, "aclrtMemcpyAsync", p, n, p, n, ct.c_int, p)
        self.copy2d = acl_function(acl, "aclrtMemcpy2dAsync", p, n, p, n, n, n, ct.c_int, p)
        self.sync = acl_function(acl, "aclrtSynchronizeStream", p)
        self.destroy = acl_function(acl, "aclrtDestroyStream", p)
        self.stream = p()
        check_acl(acl_function(acl, "aclrtCreateStream", ct.POINTER(p))(ct.byref(self.stream)),
                  "create HCCS stream")

    def write(self, ranges, copies):
        i = 0
        while i < len(ranges):
            first = ranges[i]
            src, dst, width = first.source, first.destination, first.length
            end = i + 1
            if end < len(ranges) and width % 32 == 0:
                sp, dp = ranges[end].source - src, ranges[end].destination - dst
                if width <= min(sp, dp) and max(sp, dp) <= 16 << 20:
                    while (end < len(ranges) and copies[end].component == copies[i].component
                           and copies[end].destination_rank == copies[i].destination_rank
                           and ranges[end].length == width
                           and ranges[end].source == src + (end - i) * sp
                           and ranges[end].destination == dst + (end - i) * dp):
                        end += 1
            if end - i >= 3:
                status = self.copy2d(dst, dp, src, sp, width, end - i, _D2D, self.stream)
                i = end
            else:
                status = self.copy(dst, width, src, width, _D2D, self.stream)
                i += 1
            check_acl(status, "submit HCCS write", uncertain=True)
        check_acl(self.sync(self.stream), "synchronize HCCS stream", uncertain=True)

    def close(self):
        check_acl(self.destroy(self.stream), "destroy HCCS stream", uncertain=True)


class HCCS:
    @staticmethod
    def check_available():
        from simpler.buffer_export import BufferExport

        if not hasattr(os, "pidfd_open"):
            raise ValueError("HCCS transfer processes require Linux Python with pidfd support")
        if not hasattr(BufferExport, "handle_type") or not hasattr(BufferExport, "fabric_handle"):
            raise ValueError("HCCS requires Simpler Fabric V2 BufferExport support")

    def __init__(self, hostname):
        self.rank = self.superpod_id = self.stream = None
        self.local, self.remote, self.targets = {}, {}, {}
        self.uncertain = False

    def check_source(self, export):
        _validate(export)
        if self.superpod_id not in (None, export.superpod_id):
            raise ValueError("mixed SuperPoD IDs on a source rank")
        self.superpod_id = export.superpod_id

    def register(self, boot, rank, name, address, extent):
        if name in self.local or self.rank not in (None, rank) or self.superpod_id is None:
            raise ValueError("duplicate or mismatched Fabric source")
        self.rank = rank
        self.local[name] = Region(boot, rank, name, extent, dict(fabric=address, offset=0))
        return Region(boot, rank, name, extent, {})  # Source addresses and handles stay on P.

    def install(self, regions):
        from simpler.buffer_export import BufferExport

        for region in regions:
            export = BufferExport(**msgspec.msgpack.decode(region.handle["fabric"]))
            _validate(export, region.handle["offset"], region.extent)
            if export.superpod_id != self.superpod_id:
                raise ValueError("HCCS peers must share a SuperPoD")
            if self.remote.get(region.key, region) != region:
                raise ValueError("Fabric registration changed within the same boot")
        self.remote.update((r.key, r) for r in regions)

    def _address(self, peer, descriptor, offset, _length):
        # Import only the allocations actually selected by rank_mapping, once per D boot.
        maps = self.targets.setdefault(peer, {})
        if descriptor not in maps:
            from simpler.buffer_export import BufferExport, BufferMapping, BufferImportError

            mapping = None
            try:
                mapping = BufferMapping(BufferExport(**msgspec.msgpack.decode(descriptor)))
                maps[descriptor] = mapping, mapping.base
            except (RuntimeError, ValueError) as exc:
                if isinstance(exc, BufferImportError):
                    mapping = exc.mapping
                if mapping is not None:
                    maps[descriptor] = mapping, None
                    self._unmap(maps, descriptor)
                raise TransferError("Fabric import failed before submission") from exc
        return maps[descriptor][1] + offset

    def write(self, peer, copies):
        if self.uncertain:
            raise TransferError("HCCS completion unknown", uncertain=True)
        if not copies:
            return
        ranges = copy_ranges(self.rank, self.local, self.remote, peer, copies,
                             lambda address, offset, _: address + offset,
                             lambda *args: self._address(peer, *args), aligned_size=False)
        if self.stream is None:
            self.stream = _Stream()
        try:
            self.stream.write(ranges, copies)
        except Exception as exc:
            self.uncertain = True
            if isinstance(exc, TransferError):
                raise
            raise TransferError("HCCS completion unknown", uncertain=True) from exc

    def _unmap(self, maps, key):
        try:
            maps[key][0].close()
        except Exception as exc:
            self.uncertain = True
            raise TransferError("Fabric unmap incomplete", uncertain=True) from exc
        del maps[key]

    def detach(self, peer):
        if self.uncertain:
            raise TransferError("HCCS completion unknown", uncertain=True)
        maps = self.targets.get(peer, {})
        for key in tuple(maps):
            self._unmap(maps, key)
        self.targets.pop(peer, None)
        self.remote = {k: r for k, r in self.remote.items() if r.boot != peer}

    def release(self):
        for peer in tuple(self.targets):
            self.detach(peer)
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        self.local.clear()
        self.remote.clear()
