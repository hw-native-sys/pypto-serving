# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native Fabric V2 registrations and mappings shared by the A3 and A5 data processes."""

import ctypes as ct

import msgspec

from .hccs_native import load
from .transfer import ExportOwner, Region, TransferError, acl_function, check_acl


def _validate(export, offset=0, size=None, alignment=64):
    if (export.handle_type != "fabric" or export.shareable_handle
            or not isinstance(export.fabric_handle, bytes) or len(export.fabric_handle) != 128
            or not 0 <= export.superpod_id < 0xFFFFFFFF):
        raise ValueError("Expected a native Fabric V2 export")
    if size is not None and (type(offset) is not int or offset < 0 or size <= 0 or (offset | size) % alignment
                             or not offset + size <= export.logical_bytes <= export.mapping_bytes):
        raise ValueError("Fabric view outside logical allocation")


class FabricExportOwner(ExportOwner):
    """Export a backing once per consumer and describe each view by its byte range."""

    alignment = 64

    def start(self, device_id):
        self.device_id = device_id

    def register(self, runtime, tensor, name):
        _, exported, _ = self._export(runtime, tensor)
        if exported.device_id != self.device_id:
            raise ValueError("Fabric export belongs to a different device")
        offset = int(getattr(tensor, "byte_offset", 0))
        _validate(exported, offset, tensor.nbytes, self.alignment)
        handle = dict(fabric=msgspec.msgpack.encode(exported), offset=offset)
        return Region(self.boot, self.rank, name, tensor.nbytes, handle)

    def close(self, *, startup_failed=False):
        if self.retained:
            raise RuntimeError("cannot retire live Fabric exports")


class FabricReceiver(FabricExportOwner):
    def call(self, operation, **payload):
        if operation != "profile":
            raise ValueError("Fabric receiver cannot submit writes")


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

        self.functions = tuple(ct.cast(f, p).value for f in (self.copy, self.copy2d, self.sync))

    def write(self, batch):
        check_acl(batch.submit(self.stream.value or 0, *self.functions), "HCCS stream write", uncertain=True)

    def close(self):
        check_acl(self.destroy(self.stream), "destroy HCCS stream", uncertain=True)


class Fabric:
    """Check descriptors at setup and import only the D buffers selected by a plan."""

    alignment = 64

    @staticmethod
    def check_available():
        from simpler.buffer_export import BufferExport

        if not hasattr(BufferExport, "handle_type") or not hasattr(BufferExport, "fabric_handle"):
            raise ValueError("Fabric V2 requires native Simpler BufferExport support (simpler#3626)")
        return load()  # Compile once here, before the worker and all rank processes spawn.

    def __init__(self):
        self.rank = self.superpod_id = None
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
        self.local[name] = address, extent
        return Region(boot, rank, name, extent, {})  # Source addresses and handles stay on P.

    def _view(self, region):
        from simpler.buffer_export import BufferExport

        export = BufferExport(**msgspec.msgpack.decode(region.handle["fabric"]))
        _validate(export, region.handle["offset"], region.extent, self.alignment)
        return export

    def install(self, regions):
        for region in regions:
            export = self._view(region)
            if export.superpod_id != self.superpod_id:
                raise ValueError("Fabric peers must share a SuperPoD")
            if self.remote.get(region.key, region) != region:
                raise ValueError("Fabric registration changed within the same boot")
        self.remote.update((r.key, r) for r in regions)

    def _address(self, maps, descriptor):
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
        return maps[descriptor][1]

    def _batch(self, peer, copies, **options):
        if self.uncertain:
            raise TransferError("Fabric completion unknown", uncertain=True)
        targets = self.targets.setdefault(peer, {})

        def resolve(sr, dr, name):
            if sr != self.rank:
                raise ValueError("Fabric source rank differs from data process")
            address, extent = self.local[name]
            dst = self.remote[peer, dr, name]
            base = self._address(targets, dst.handle["fabric"])
            return address, base + dst.handle["offset"], extent, dst.extent

        # Resolve and validate the whole batch before any DMA becomes possible.
        return load().Batch(copies, resolve, **options)

    def _unmap(self, maps, key):
        try:
            maps[key][0].close()
        except Exception as exc:
            self.uncertain = True
            raise TransferError("Fabric unmap incomplete", uncertain=True) from exc
        del maps[key]

    def detach(self, peer):
        if self.uncertain:
            raise TransferError("Fabric completion unknown", uncertain=True)
        maps = self.targets.get(peer, {})
        for key in tuple(maps):
            self._unmap(maps, key)
        self.targets.pop(peer, None)
        self.remote = {k: r for k, r in self.remote.items() if r.boot != peer}

    def release(self):
        if self.uncertain:
            raise TransferError("Fabric completion unknown", uncertain=True)
        for peer in tuple(self.targets):
            self.detach(peer)
        self.local.clear()
        self.remote.clear()


class HCCS(Fabric):
    def __init__(self, hostname):
        super().__init__()
        self.stream = None

    def write(self, peer, copies):
        batch = self._batch(peer, copies)
        if not copies:
            return
        if self.stream is None:
            self.stream = _Stream()
        try:
            self.stream.write(batch)
        except Exception as exc:
            self.uncertain = True
            if isinstance(exc, TransferError):
                raise
            raise TransferError("HCCS completion unknown", uncertain=True) from exc

    def release(self):
        super().release()
        if self.stream is not None:
            self.uncertain = True
            self.stream.close()
            self.stream = None
            self.uncertain = False
