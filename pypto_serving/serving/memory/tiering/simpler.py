# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent DMA consumers over leased VMM and long-lived Host Buffers."""

from __future__ import annotations

from array import array
import ctypes
from functools import partial
import logging
import threading
import time

from pypto_serving.serving.utils.native_buffers import DeviceContext

from .pool import advise
from .backend import BATCH_BYTES, BATCH_SPANS

logger = logging.getLogger(__name__)


def descriptor_wire(descriptor):
    return dict(owner=bytes(descriptor.identity.owner_instance_id),
                buffer_id=int(descriptor.identity.buffer_id), generation=int(descriptor.identity.generation),
                address_space=int(descriptor.address_space), access=int(descriptor.access),
                backend_kind=int(descriptor.backend_kind), nbytes=int(descriptor.nbytes),
                body=bytes(descriptor.body), owner_worker_path_id=int(descriptor.owner_worker_path_id))


def _descriptor(wire):
    from simpler.buffer import AccessMode, AddressSpace, BackendKind, BufferDescriptor, CanonicalIdentity
    return BufferDescriptor(identity=CanonicalIdentity(wire["owner"], wire["buffer_id"], wire["generation"]),
                            address_space=AddressSpace(wire["address_space"]), access=AccessMode(wire["access"]),
                            backend_kind=BackendKind(wire["backend_kind"]), nbytes=wire["nbytes"],
                            body=wire["body"], owner_worker_path_id=wire["owner_worker_path_id"])


class Span(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in ("device", "host", "width", "rows", "pitch", "region")]


class NativeCopy:
    """One owner thread, one independent copy stream, allocation-scoped registrations."""

    def __init__(self, device_id):
        self.device_id = device_id
        self.thread = threading.get_ident()
        self.acl = ctypes.CDLL("libascendcl.so")
        pointer = ctypes.c_void_p
        signatures = {
            "aclrtCreateStream": [ctypes.POINTER(pointer)],
            "aclrtDestroyStream": [pointer],
            "aclrtSynchronizeStream": [pointer],
            "aclrtHostRegisterV2": [pointer, ctypes.c_uint64, ctypes.c_uint32],
            "aclrtHostUnregister": [pointer],
        }
        for name, args in signatures.items():
            function = getattr(self.acl, name)
            function.argtypes, function.restype = args, ctypes.c_int
        self.regions = {}
        self.group_layouts = {}
        self.fabric = None
        self.commands = (Span * BATCH_SPANS)()
        self.pool = None
        self.host_registered = False
        self.poisoned = self.closed = False
        stream = pointer()
        self._call("aclrtCreateStream", ctypes.byref(stream))
        self.stream = stream

    def _call(self, name, *args):
        code = getattr(self.acl, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed: {code}")

    def _check(self):
        if self.thread != threading.get_ident() or self.closed or self.poisoned:
            raise RuntimeError("cache copy owner unavailable")

    def fabric_pid(self):
        from pypto_serving.pd.a5_fabric import device_pid

        self._check()
        return device_pid(self.acl)

    def register(self, name, exported, fabric_extent=None):
        self._check()
        if name in self.regions:
            raise ValueError("duplicate cache allocation")
        if fabric_extent is not None:
            return self._register_fabric(name, exported, fabric_extent)

        from simpler.buffer_export import BufferExport, BufferImportError, BufferMapping

        exported = BufferExport(**exported)
        if exported.device_id != self.device_id:
            raise ValueError("cache export belongs to a different device")
        try:
            mapping = BufferMapping(exported)
        except BufferImportError as error:
            self.regions[name] = (error.mapping.close, 0, 0, len(self.regions))
            raise
        region = len(self.regions)
        self.regions[name] = (mapping.close, 0, 0, region)
        self.regions[name] = (mapping.close, mapping.base, mapping.descriptor.nbytes, region)

    def _register_fabric(self, name, exported, extent):
        from pypto_serving.pd.a5_fabric import NativeFabric
        from pypto_serving.pd.transfer import TransferError

        offset = exported["offset"]
        if type(offset) is not int or offset < 0 or type(extent) is not int or extent <= 0:
            raise ValueError("invalid Fabric cache region")
        if self.fabric is None:
            self.fabric = NativeFabric()
        try:
            address, mapped_bytes, mapping = self.fabric.import_region(exported["fabric"])
        except TransferError as error:
            self.poisoned = error.uncertain
            raise
        region = len(self.regions)
        close = partial(self.fabric.close_mapping, mapping)
        self.regions[name] = (close, 0, 0, region)
        if not address or offset + extent > mapped_bytes:
            raise ValueError("cache region exceeds its Fabric mapping")
        self.regions[name] = (close, address + offset, extent, region)

    def initialize_pool(self, wire):
        from simpler.buffer import ImportContext, ImportRegistry
        from simpler.comm_endpoints import HOST_CPU

        self._check()
        self.registry = ImportRegistry(ImportContext(deployment=HOST_CPU))
        self.pool = self.registry.materialize(_descriptor(wire))
        advise(self.pool.base, self.pool.nbytes)
        self.native = ctypes.CDLL(wire["copy_library"])
        self.native.prefault_read.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.native.prefault_read.restype = ctypes.c_uint64
        self.native.prefault_read(self.pool.base, self.pool.nbytes)
        self._call("aclrtHostRegisterV2", self.pool.base, self.pool.nbytes, 0x10000000)
        self.host_registered = True
        self.native.copy_cache_batch.argtypes = [ctypes.POINTER(Span), ctypes.c_size_t, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t)]
        self.native.copy_cache_batch.restype = ctypes.c_int

    def register_groups(self, layouts):
        """Cache static per-group span geometry for compact copy_batch calls."""
        self._check()
        resolved = {}
        for group_id, fields in layouts:
            entries = []
            host_offset = 0
            for name, base, page_bytes, layers, pitch in fields:
                _, address, extent, region = self.regions[name]
                if (any(type(v) is not int for v in (base, page_bytes, layers, pitch))
                        or base < 0 or page_bytes <= 0 or layers <= 0 or pitch < page_bytes):
                    raise ValueError("invalid group copy layout")
                entries.append((address, extent, region, base, host_offset, page_bytes, layers, pitch))
                host_offset += layers * page_bytes
            resolved[group_id] = (tuple(entries), host_offset)
        self.group_layouts = resolved

    def copy_batch_compact(self, operation, raw_pages):
        """Compact binary variant of copy_batch with identical bounds and overlap checks."""
        prepare_start_ns = time.monotonic_ns()
        self._check()
        if operation not in ("store", "load") or not raw_pages:
            raise ValueError("invalid cache batch")
        flat = array("Q")
        flat.frombytes(raw_pages)
        if len(flat) == 0 or len(flat) % 5:
            raise ValueError("invalid compact cache batch payload")
        num_pages = len(flat) // 5
        pool_nbytes = self.pool.nbytes
        pool_base = self.pool.base
        commands = self.commands
        group_layouts = self.group_layouts
        ranges = []
        handles = set()
        count = total = 0
        for idx in range(0, len(flat), 5):
            handle = flat[idx]
            offset = flat[idx + 1]
            allocation = flat[idx + 2]
            group_id = flat[idx + 3]
            page_id = flat[idx + 4]
            if (handle <= 0 or handle in handles
                    or allocation <= 0 or offset + allocation > pool_nbytes):
                raise ValueError("invalid DDR range or storage generation")
            handles.add(handle)
            ranges.append((offset, offset + allocation))
            entries, page_size = group_layouts[group_id]
            if not page_size or page_size > allocation:
                raise ValueError("copy exceeds DDR allocation")
            if count + len(entries) > BATCH_SPANS:
                raise ValueError("too many compact copy spans")
            host_base = pool_base + offset
            for address, extent, region, base, host_offset, width, rows, pitch in entries:
                device_offset = base + page_id * width
                if device_offset + (rows - 1) * pitch + width > extent:
                    raise ValueError("copy exceeds registered allocation")
                commands[count] = Span(address + device_offset, host_base + host_offset,
                                       width, rows, pitch, region)
                count += 1
            total += page_size
        ranges.sort()
        if total > BATCH_BYTES or any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            raise ValueError("overlapping DDR ranges or oversized native batch")
        timing = (ctypes.c_uint64 * 3)()
        planned = ctypes.c_size_t()
        prepare_end_ns = time.monotonic_ns()
        self._submit(count, 2 if operation == "store" else 1, timing, planned)
        return (total, int(timing[0]), int(timing[1]), int(timing[2]),
                prepare_start_ns, prepare_end_ns, int(planned.value), num_pages)

    def copy_batch(self, operation, pages):
        """All descriptors are validated before any native use of the shared pool."""
        prepare_start_ns = time.monotonic_ns()
        self._check()
        if operation not in ("store", "load") or not pages:
            raise ValueError("invalid cache batch")
        ranges, handles, sizes = [], set(), []
        count = total = 0
        for handle, offset, allocation, spans in pages:
            if (type(handle) is not int or handle <= 0 or handle in handles
                    or any(type(v) is not int for v in (offset, allocation))
                    or offset < 0 or allocation <= 0 or offset + allocation > self.pool.nbytes):
                raise ValueError("invalid DDR range or storage generation")
            handles.add(handle)
            ranges.append((offset, offset + allocation))
            host_ranges, size = [], 0
            for name, device_offset, host_offset, width, rows, pitch in spans:
                if (any(type(v) is not int for v in (device_offset, host_offset, width, rows, pitch))
                        or device_offset < 0 or host_offset < 0 or width <= 0 or rows <= 0 or pitch < width):
                    raise ValueError("invalid copy span")
                _, address, extent, region = self.regions[name]
                if (device_offset + (rows - 1) * pitch + width > extent
                        or host_offset + rows * width > allocation):
                    raise ValueError("copy exceeds registered allocation")
                host_ranges.append((host_offset, host_offset + rows * width))
                if count == BATCH_SPANS:
                    raise ValueError("too many compact copy spans")
                self.commands[count] = Span(address + device_offset, self.pool.base + offset + host_offset,
                                            width, rows, pitch, region)
                count += 1
                size += rows * width
            host_ranges.sort()
            if not size or any(left[1] > right[0] for left, right in zip(host_ranges, host_ranges[1:])):
                raise ValueError("empty or overlapping cache page")
            total += size
            sizes.append(size)
        ranges.sort()
        if total > BATCH_BYTES or any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            raise ValueError("overlapping DDR ranges or oversized native batch")
        timing = (ctypes.c_uint64 * 3)()
        planned = ctypes.c_size_t()
        prepare_end_ns = time.monotonic_ns()
        self._submit(count, 2 if operation == "store" else 1, timing, planned)
        return dict(pages=tuple(dict(handle=page[0], bytes=size,
                                     stopped=True, native_completed=True)
                                for page, size in zip(pages, sizes)),
                    started_ns=timing[0], submitted_ns=timing[1], completed_ns=timing[2],
                    prepare_start_ns=prepare_start_ns, prepare_end_ns=prepare_end_ns,
                    native_commands=planned.value)

    def upload(self, name, offset, size):
        """Copy one contiguous Host extent into the beginning of a resident buffer."""
        self._check()
        _, address, extent, region = self.regions[name]
        if offset < 0 or not 0 < size <= extent or offset + size > self.pool.nbytes:
            raise ValueError("upload exceeds registered allocation")
        host = self.pool.base + offset
        # Keep the width within the A2/A3 2D-copy limit even for a 512 MiB shard.
        width = 4 << 20
        rows, tail = divmod(size, width)
        count = 0
        if rows:
            self.commands[count] = Span(address, host, width, rows, width, region)
            count += 1
        if tail:
            end = rows * width
            self.commands[count] = Span(address + end, host + end, tail, 1, tail, region)
            count += 1
        timing = (ctypes.c_uint64 * 3)()
        self._submit(count, 1, timing, ctypes.c_size_t())
        return tuple(timing)

    def _submit(self, count, kind, timing, planned):
        try:
            code = self.native.copy_cache_batch(self.commands, count, kind,
                                               self.stream, timing, ctypes.byref(planned))
            if code:
                raise RuntimeError(f"cache native copy failed: {code}")
        except BaseException:
            self.poisoned = True
            raise

    def close(self):
        if self.closed:
            return
        self._check()
        if self.host_registered:
            self._call("aclrtHostUnregister", self.pool.base)
            self.host_registered = False
        if self.pool is not None:
            self.registry.unregister(self.pool.identity)
            self.pool = None
        # Fabric unmap preserves partial progress. Keep a failed mapping so Endpoint.stop()
        # can retry cleanup once in _STOP_ONLY while new copies remain blocked.
        for name, (close, _, _, _) in tuple(self.regions.items()):
            close()
            del self.regions[name]
        self._call("aclrtDestroyStream", self.stream)
        self.closed = True


class CopyService:
    """One copy process with its own ACL context and sequential DMA thread."""

    def __init__(self, device_id, channel, pool, retired):
        self.channel, self.pool = channel, pool
        self.device_id, self.retired = device_id, retired
        self.file_lane = None
        try:
            self.context = DeviceContext(device_id)
        except BaseException:
            self.retired.value = True  # No thread, mapping, registration or DMA exists yet.
            self.channel.close()
            raise
        self.started = threading.Event()
        self.close_requested = threading.Event()
        self.error = None
        self.stopped = False
        self.thread = threading.Thread(target=self._run, name="cache-copy-owner", daemon=False)
        self.thread.start()
        import os
        if not self.started.wait(float(os.environ.get("PYPTO_WORKER_INIT_TIMEOUT", "600"))) or self.error is not None:
            self.close_requested.set()
            raise RuntimeError("cache copy owner initialization failed") from self.error

    def _run(self):
        provider = None
        initialized = False
        try:
            self.context.bind()
            provider = NativeCopy(self.device_id)
            self.provider = provider
            provider.initialize_pool(self.pool)
            if "ssd" in self.pool:
                from .ssd import FileLane

                self.file_lane = FileLane(provider.pool, *self.pool["ssd"])
            initialized = True
            self.started.set()
            expected = 0
            while not self.stopped:
                if self.close_requested.is_set():
                    self._retire(provider)
                    break
                if not self.channel.poll(.1):
                    continue
                try:
                    sequence, operation, payload = self.channel.recv()
                except EOFError:
                    self._retire(provider)
                    break
                expected += 1
                if sequence != expected:
                    raise RuntimeError("stale cache-copy command")
                try:
                    if operation == "ready":
                        result = None
                    elif operation == "fabric_pid":
                        result = provider.fabric_pid()
                    elif operation == "register":
                        result = provider.register(*payload)
                    elif operation == "register_groups":
                        result = provider.register_groups(payload)
                    elif operation == "copy_batch":
                        result = provider.copy_batch(*payload)
                    elif operation == "copy_batch_compact":
                        result = provider.copy_batch_compact(*payload)
                    elif operation == "upload":
                        result = provider.upload(*payload)
                    elif operation == "stop":
                        result = self._retire(provider)
                    else:
                        raise ValueError("unknown cache-copy operation")
                    self.channel.send((sequence, True, result))
                except Exception as error:
                    self.channel.send((sequence, False, (str(error), provider.poisoned)))
        except BaseException as error:
            self.error = error
            if not initialized:
                # No copy command was accepted. Undo only acquired stages;
                # failed rollback retains the original error and ownership.
                try:
                    self._retire(provider)
                except BaseException:
                    logger.exception("cache copy initialization rollback failed; owner retained")
            self.started.set()
        finally:
            self.channel.close()

    def _retire(self, provider):
        if self.file_lane is not None:
            self.file_lane.close()
        if provider is not None:
            provider.close()  # Rejects uncertain DMA; never unmaps a registered pool on error.
        self.context.close()
        self.stopped = True
        self.retired.value = True

    def close(self):
        self.close_requested.set()
        self.thread.join(5)
        if self.thread.is_alive():
            raise RuntimeError("cache copy thread is still active")
        if not self.stopped:
            raise RuntimeError("cache copy owner has not been safely retired") from self.error


def serve_copy(device_id, channel, pool, retired):
    service = CopyService.__new__(CopyService)
    try:
        service.__init__(device_id, channel, pool, retired)
    except BaseException:
        logger.exception("cache copy startup failed")
    thread = getattr(service, "thread", None)
    if thread is not None and thread.ident is not None:
        thread.join()
    if not retired.value:
        # Keep the context alive when the owner could not confirm retirement.
        logger.error("cache copy process has not safely retired")
        threading.Event().wait()
    if service.stopped:
        # Finish on the initializing thread before interpreter teardown unloads native libraries.
        service.context.finalize()
