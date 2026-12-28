# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Export rank-owned cache pools and run Fabric stores in the Prefill data process."""

import ctypes as ct
from inspect import signature
import multiprocessing
import os
from pathlib import Path
import struct
from threading import Lock
from time import perf_counter

from .transfer import TransferError, acl_function, check_acl

FABRIC_DESCRIPTOR = struct.Struct("<128sQq")


def native_fabric_export_available() -> bool:
    """Return True when PyPTO/Simpler expose native Fabric V2 BufferExport (simpler#3626)."""
    try:
        from pypto.runtime import DistributedWorker
        from simpler.buffer_export import BufferExport
    except Exception:
        return False
    fields = getattr(BufferExport, "__dataclass_fields__", {})
    return (
        "fabric_handle" in fields
        and "superpod_id" in fields
        and hasattr(DistributedWorker, "export_buffer")
        and hasattr(DistributedWorker, "release_export")
    )


def overlay_fabric_available() -> bool:
    """Return True when the legacy examples/a5_pd SDK overlay is active."""
    try:
        from pypto.runtime import DistributedWorker
        from simpler import worker as simpler_worker
    except Exception:
        return False
    context = getattr(simpler_worker, "_ChipServiceContext", None)
    return (
        "chip_service_factories" in signature(DistributedWorker).parameters
        and context is not None
        and hasattr(context(bytes(16), 0), "allocate_exportable")
    )


def pack_native_fabric_descriptor(exported) -> bytes:
    """Pack a Simpler BufferExport into the 144-byte Descriptor expected by libpd-fabric.so."""
    if getattr(exported, "handle_type", None) != "fabric":
        raise RuntimeError(
            f"A5 PD requires Fabric V2 exportable buffers, got handle_type={getattr(exported, 'handle_type', None)!r}"
        )
    fabric_handle = getattr(exported, "fabric_handle", b"")
    mapping_bytes = int(getattr(exported, "mapping_bytes", 0))
    superpod_id = int(getattr(exported, "superpod_id", -1))
    if not isinstance(fabric_handle, bytes) or len(fabric_handle) != 128:
        raise ValueError("invalid native Fabric V2 handle size")
    if mapping_bytes <= 0 or not 0 <= superpod_id < (1 << 32) - 1:
        raise ValueError("invalid native Fabric V2 extent or SuperPoD ID")
    return FABRIC_DESCRIPTOR.pack(fabric_handle, mapping_bytes, superpod_id)


def device_pid(acl):
    pid = ct.c_int32()
    bare_pid = acl_function(acl, "aclrtDeviceGetBareTgid", ct.POINTER(ct.c_int32))
    check_acl(bare_pid(ct.byref(pid)), "get Fabric data PID")
    return pid.value


def _build_dir():
    return Path(os.environ["PYPTO_A5_PD_FABRIC_BUILD"]).resolve()


class CopyRange(ct.Structure):
    _fields_ = [("source", ct.c_size_t), ("destination", ct.c_size_t), ("length", ct.c_size_t)]


class NativeFabric:
    def __init__(self):
        library = ct.CDLL(str(_build_dir() / "libpd-fabric.so"))
        ptr, size = ct.c_void_p, ct.c_size_t
        self.descriptor_size = acl_function(library, "pd_fabric_descriptor_size")()
        self.allocate = acl_function(library, "pd_fabric_allocate", size, ptr, ct.POINTER(ptr), ct.POINTER(ptr))
        self.authorize = acl_function(library, "pd_fabric_authorize", ptr, ct.POINTER(ct.c_int32), size)
        self.map = acl_function(library, "pd_fabric_map", ptr, ct.POINTER(ptr), ct.POINTER(size), ct.POINTER(ptr))
        self.unmap = acl_function(library, "pd_fabric_unmap", ptr)
        self.copy = acl_function(library, "pd_fabric_memcpy", ct.POINTER(CopyRange), size)
        self.failed_mapping = None

    def require_clean_rollback(self):
        if self.failed_mapping is not None:
            raise TransferError("Fabric mapping rollback is unconfirmed", uncertain=True)

    def check_mapping(self, status, operation, mapping):
        if status and mapping.value:
            self.failed_mapping = mapping
            check_acl(status, f"{operation} rollback", uncertain=True)
        check_acl(status, operation)

    def import_region(self, descriptor):
        self.require_clean_rollback()
        if not isinstance(descriptor, bytes) or len(descriptor) != self.descriptor_size:
            raise ValueError("invalid Fabric descriptor")
        address, extent, mapping = ct.c_void_p(), ct.c_size_t(), ct.c_void_p()
        status = self.map(descriptor, ct.byref(address), ct.byref(extent), ct.byref(mapping))
        self.check_mapping(status, "map Fabric V2", mapping)
        return address.value, extent.value, mapping

    def close(self, maps):
        for descriptor in tuple(maps):
            self.close_mapping(maps[descriptor][2])
            del maps[descriptor]

    def close_mapping(self, mapping):
        check_acl(self.unmap(mapping), "unmap Fabric V2", uncertain=True)


class FabricOwner:
    """Allocator hooks and access grants in the compute rank's ACL context."""

    authorize_receiver = True

    @staticmethod
    def check_available():
        from pypto.language import tpush_to_aiv

        if "aiv_subblockid" not in signature(tpush_to_aiv).parameters:
            raise RuntimeError("A5 Fabric with the pinned Lib requires PyPTO #3611")
        if not (native_fabric_export_available() or overlay_fabric_available()):
            raise RuntimeError(
                "A5 Fabric PD requires Simpler Fabric V2 BufferExport (simpler#3626) "
                "or the A5 Fabric SDK overlay"
            )
        native = NativeFabric()
        if native.descriptor_size != FABRIC_DESCRIPTOR.size:
            raise RuntimeError(
                f"libpd-fabric.so descriptor size mismatch: {native.descriptor_size} != {FABRIC_DESCRIPTOR.size}"
            )

    def __init__(self):
        self.native = NativeFabric()
        self.allocations = {}
        self.pids = set()

    def allocate(self, extent):
        self.native.require_clean_rollback()
        descriptor = ct.create_string_buffer(self.native.descriptor_size)
        address, mapping = ct.c_void_p(), ct.c_void_p()
        status = self.native.allocate(extent, descriptor, ct.byref(address), ct.byref(mapping))
        self.native.check_mapping(status, "allocate Fabric V2 cache", mapping)
        self.allocations[address.value] = (extent, descriptor.raw, mapping)
        return address.value

    def free(self, address):
        _, _, mapping = self.allocations[address]
        check_acl(self.native.unmap(mapping), "release Fabric V2 cache", uncertain=True)
        del self.allocations[address]

    def register(self, base, capacity, offset, extent):
        size, descriptor, _ = self.allocations[base]
        if size != capacity or not 0 <= offset < offset + extent <= size:
            raise ValueError("Fabric registration exceeds the tracked cache allocation")
        return dict(fabric=descriptor, offset=offset)

    def authorize(self, pids):
        if not pids or any(type(pid) is not int or not 0 < pid < 1 << 31 for pid in pids):
            raise ValueError("invalid Fabric data process identity")
        allowed = self.pids.union(pids)
        if allowed != self.pids:
            values = (ct.c_int32 * len(allowed))(*sorted(allowed))
            for _, descriptor, _ in self.allocations.values():
                check_acl(self.native.authorize(descriptor, values, len(values)), "authorize Fabric V2 import")
            self.pids = allowed


def _range(region, offset, length):
    base = region.handle["offset"]
    if (type(base) is not int or min(base, offset) < 0 or length <= 0
            or offset + length > region.extent or (base | offset | length) % 32):
        raise ValueError("Fabric copy outside aligned registered range")
    return region.handle["fabric"], base + offset, length


class FabricStore:
    def __init__(self, rank, device):
        self.rank, self.device = rank, device
        self.native = NativeFabric()
        self.local = {}
        self.remote = {}
        self.target_maps = {}
        self.uncertain = False
        # Imports and synchronous copies use the same ACL context in the data process.
        acl = ct.CDLL("libascendcl.so")
        self.finalize = acl_function(acl, "aclFinalize")
        check_acl(acl_function(acl, "aclInit", ct.c_char_p)(None), "initialize Fabric ACL")
        try:
            check_acl(acl_function(acl, "aclrtSetDevice", ct.c_int32)(device), "set Fabric device")
            self.pid = device_pid(acl)
        except Exception as setup:
            try:
                check_acl(self.finalize(), "finalize Fabric ACL")
            except Exception as cleanup:
                raise TransferError(f"{setup} (cleanup failed: {cleanup})") from setup
            raise

    def prepare(self, regions):
        # Hold local imports for the lifetime of the sender. The compute owner holds the allocation.
        self.regions = {r.name: r for r in regions}
        for region in regions:
            self._address(self.local, region.handle["fabric"], region.handle["offset"], region.extent)

    def install(self, regions):
        self.remote.update((r.key, r) for r in regions)

    def _address(self, maps, descriptor, offset, length):
        if descriptor not in maps:
            maps[descriptor] = self.native.import_region(descriptor)
        address, extent, _ = maps[descriptor]
        if offset + length > extent:
            raise ValueError("Fabric copy exceeds mapped allocation")
        return address + offset

    def write(self, peer, copies):
        segments = []
        targets = self.target_maps
        existing = set(targets)
        started = perf_counter()
        try:
            for copy in copies:
                if copy.source_rank != self.rank:
                    raise ValueError("Fabric source rank differs from data process")
                src = _range(self.regions[copy.component], copy.source_offset, copy.length)
                dst = _range(self.remote[peer, copy.destination_rank, copy.component],
                             copy.destination_offset, copy.length)
                segments.append(CopyRange(self._address(self.local, *src), self._address(targets, *dst),
                                          copy.length))
            ranges = (CopyRange * len(segments))(*segments)
        except Exception:
            for descriptor in tuple(targets):
                if descriptor not in existing:
                    mapping = targets.get(descriptor)
                    if mapping is not None:
                        try:
                            self.native.close_mapping(mapping[2])
                        except Exception:
                            self.uncertain = True
                            raise
                        targets.pop(descriptor, None)
            raise
        mapped = perf_counter()

        # A failed call can follow earlier writes. Keep the imports live on either error path.
        try:
            status = self.native.copy(ranges, len(ranges))
        except Exception as exc:
            self.uncertain = True
            raise TransferError(f"Fabric copy completion unknown: {exc}", uncertain=True) from exc
        if status:
            self.uncertain = True
            check_acl(status, "copy Fabric V2", uncertain=True)
        completed = perf_counter()
        return dict(native_ms=(completed - mapped) * 1000, map_ms=(mapped - started) * 1000,
                    unmap_ms=0.0, ranges=len(segments),
                    executor_pid=os.getpid(), executor_device=self.device)

    def evict(self, peer):
        """Release cached remote target mappings for a retired peer boot."""
        self.native.require_clean_rollback()
        if self.uncertain:
            raise TransferError("Fabric data process is gated", uncertain=True)
        peer_keys = [key for key in self.remote if key[0] == peer]
        peer_descriptors = {self.remote[key].handle["fabric"] for key in peer_keys}
        still_used = {
            region.handle["fabric"]
            for key, region in self.remote.items()
            if key[0] != peer
        }
        for descriptor in tuple(peer_descriptors - still_used):
            mapping = self.target_maps.get(descriptor)
            if mapping is not None:
                try:
                    self.native.close_mapping(mapping[2])
                except Exception:
                    self.uncertain = True
                    raise
                self.target_maps.pop(descriptor, None)
        for key in peer_keys:
            del self.remote[key]

    def release(self):
        self.native.require_clean_rollback()
        if self.uncertain and self.target_maps:
            raise TransferError("Fabric still holds target mappings", uncertain=True)
        self.native.close(self.target_maps)
        self.native.close(self.local)
        self.remote.clear()

    def stop(self):
        self.release()
        check_acl(self.finalize(), "finalize Fabric ACL", uncertain=True)


def _serve_data(channel, rank, device):
    with channel:
        try:
            store = FabricStore(rank, device)
            channel.send((store.pid, None, False))
        except Exception as exc:
            channel.send((None, str(exc), False))
            return
        gated = False
        while True:
            try:
                operation, payload = channel.recv()
            except EOFError:
                if not gated:
                    store.stop()
                return
            try:
                if gated:
                    raise TransferError("Fabric data process is gated", uncertain=True)
                result = getattr(store, operation)(**payload)
            except Exception as exc:
                gated = not isinstance(exc, (TransferError, ValueError, KeyError)) or (
                    isinstance(exc, TransferError) and exc.uncertain)
                channel.send((None, str(exc), gated))
            else:
                channel.send((result, None, False))
                if operation == "stop":
                    return


class FabricChannel:
    """Serialize calls and gate the channel after an unknown reply."""

    def __init__(self, connection, timeout, label):
        self.connection, self.timeout, self.label = connection, timeout, label
        self.lock = Lock()
        self.uncertain = False

    def receive(self, operation):
        if not self.connection.poll(self.timeout):
            raise TimeoutError(f"{self.label} timed out during {operation}")
        result, error, uncertain = self.connection.recv()
        if error is not None:
            raise TransferError(error, uncertain=uncertain)
        return result

    def call(self, operation, **payload):
        with self.lock:
            if self.uncertain:
                raise TransferError(f"{self.label} is gated", uncertain=True)
            try:
                self.connection.send((operation, payload))
                return self.receive(operation)
            except TransferError as exc:
                self.uncertain = exc.uncertain
                raise
            except Exception as exc:
                self.uncertain = True
                message = f"{self.label} reply unknown during {operation}: {exc}"
                raise TransferError(message, uncertain=True) from exc


class FabricDataProcess:
    def __init__(self, rank, device, timeout):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self.channel = FabricChannel(parent, timeout, "Fabric data process")
        self.process = context.Process(target=_serve_data, args=(child, rank, device), name=f"pd-fabric-data-{rank}")
        self.stop_acknowledged = False
        self.stop_error = None
        try:
            with child:
                self.process.start()
            self.pid = self.channel.receive("startup")
        except Exception:
            self.close(startup_failed=True)
            raise

    def close(self, *, startup_failed=False):
        if self.process is not None:
            if not startup_failed and not self.stop_acknowledged and self.stop_error is None:
                # A prior unknown write or unmap must stay isolated. Only a drained
                # sender that failed during stop can be retired by closing its pipe.
                if self.channel.uncertain:
                    raise TransferError("Fabric data process is gated", uncertain=True)
                try:
                    self.channel.call("stop")
                    self.stop_acknowledged = True
                except TransferError as exc:
                    self.stop_error = str(exc)
            try:
                self._join(startup_failed)
            except Exception as exc:
                if self.stop_error is None:
                    raise
                raise TransferError(f"{self.stop_error} (retirement failed: {exc})", uncertain=True) from exc
        # A clean process exit cannot confirm a failed or missing ACL stop reply.
        if self.stop_error is not None:
            raise TransferError(self.stop_error, uncertain=True)

    def _join(self, startup_failed):
        self.channel.connection.close()
        if self.process.pid is not None:
            self.process.join(10)
            if startup_failed and self.process.is_alive():
                self.process.terminate()
                self.process.join(5)
            if self.process.is_alive() or (not startup_failed and self.process.exitcode != 0):
                raise TransferError("Fabric data process did not retire", uncertain=True)
        self.process.close()
        self.process = None
