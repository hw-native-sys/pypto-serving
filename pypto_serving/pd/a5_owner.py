# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Keep Fabric allocation ownership in the compute rank and route writes to the P data process."""

import ctypes as ct
from functools import partial
import logging
from multiprocessing import Pipe
import os
from threading import Event, Thread

from pypto_serving.tools.observe import record

from .a5_fabric import (
    FabricChannel,
    FabricDataProcess,
    FabricOwner,
    acl_function,
    check_acl,
    pack_native_fabric_descriptor,
)
from .transfer import Region, TransferError

logger = logging.getLogger(__name__)


class ChipService:
    def __init__(self, context, *, channel, parent, device):
        parent.close()
        self.channel = channel
        self.device = device
        self.acl = ct.CDLL("libascendcl.so")
        self.context = ct.c_void_p()
        get = acl_function(self.acl, "aclrtGetCurrentContext", ct.POINTER(ct.c_void_p))
        check_acl(get(ct.byref(self.context)), "aclrtGetCurrentContext")
        self.fabric = FabricOwner()
        # Temporary allocator hooks provided by examples/a5_pd/prepare_sdk_overlay.py.
        context.allocate_exportable = self.fabric.allocate
        context.free_exportable = self.fabric.free
        self.stopping = Event()
        self.thread = Thread(target=self.serve, name="pd-fabric-allocation", daemon=True)
        self.thread.start()

    def serve(self):
        try:
            if self.context.value:
                bind = acl_function(self.acl, "aclrtSetCurrentContext", ct.c_void_p)
                check_acl(bind(self.context), "aclrtSetCurrentContext")
            else:
                bind = acl_function(self.acl, "aclrtSetDevice", ct.c_int)
                check_acl(bind(self.device), "aclrtSetDevice")
            while not self.stopping.is_set():
                if not self.channel.poll(0.2):
                    continue
                operation, payload = self.channel.recv()
                if operation == "stop":
                    self.channel.send((None, None, False))
                    return
                try:
                    result = os.getpid() if operation == "probe" else getattr(self.fabric, operation)(**payload)
                except Exception as exc:
                    uncertain = exc.uncertain if isinstance(exc, TransferError) else not isinstance(exc, ValueError)
                    self.channel.send((None, str(exc), uncertain))
                    if uncertain:
                        return
                else:
                    self.channel.send((result, None, False))
        except (BrokenPipeError, EOFError):
            return
        except Exception as exc:
            self.channel.send((None, str(exc), True))

    def close(self):
        self.stopping.set()
        self.thread.join(4)
        if self.thread.is_alive():
            raise RuntimeError("A5 allocation service must stop before chip exit")
        self.fabric.native.require_clean_rollback()
        if self.fabric.allocations:
            raise RuntimeError("A5 allocation service still holds Fabric cache pools")
        self.channel.close()


class A5Owner:
    """Coordinate one compute allocation owner and its optional Prefill data process."""

    def __init__(self, settings, rank, device, *, native_export: bool = False):
        self.settings, self.rank = settings, rank
        self.native_export = bool(native_export)
        self.retained = {}
        self.exports = {}
        self.local_regions = []
        self.started = False
        self.data = None
        if self.native_export:
            self.child = None
            self.channel = None
            self.factory = None
        else:
            parent, self.child = Pipe()
            self.channel = FabricChannel(parent, settings.handoff_timeout, "Fabric allocation service")
            self.factory = partial(ChipService, channel=self.child, parent=parent, device=device)
            self.factory.allocates_exportable = True

    def start(self, device):
        if self.native_export:
            self.started = True
            if self.settings.role == "prefill":
                self.data = FabricDataProcess(self.rank, device, self.settings.handoff_timeout)
                if not 0 < self.data.pid < 1 << 31:
                    raise RuntimeError("Fabric data process identity is invalid")
                record(logger, "transfer.fabric.ready", rank=self.rank, device=device,
                       allocation_pid=os.getpid(), executor_pid=self.data.process.pid)
            return
        self.child.close()
        self.started = True
        owner_pid = self.channel.call("probe")
        if type(owner_pid) is not int or owner_pid <= 0:
            raise RuntimeError("compute rank allocation service failed to identify itself")
        if self.settings.role == "prefill":
            self.data = FabricDataProcess(self.rank, device, self.settings.handoff_timeout)
            if self.data.process.pid == owner_pid or not 0 < self.data.pid < 1 << 31:
                raise RuntimeError("Fabric data process identity does not match independent execution")
            record(logger, "transfer.fabric.ready", rank=self.rank, device=device,
                   allocation_pid=owner_pid, executor_pid=self.data.process.pid)

    def call(self, operation, **payload):
        if operation == "prepare":
            if self.data is not None:
                if not self.native_export:
                    self.authorize((self.data.pid,))
                self.data.channel.call("prepare", regions=tuple(self.local_regions))
            return None
        if operation == "install":
            regions = payload["regions"]
            if self.data is not None:
                self.data.channel.call("install", regions=regions)
            else:
                pids = source_data_pids(regions)
                if not self.native_export:
                    self.authorize(pids)
            return None
        if operation == "detach":
            if self.data is not None:
                self.data.channel.call("evict", peer=payload["peer"])
            return None
        if operation == "write":
            observation = payload["observation"]
            copies = payload["copies"]
            try:
                result = self.data.channel.call("write", peer=payload["peer"], copies=copies)
            except TransferError as exc:
                record(logger, "transfer.write_error", **observation, error=str(exc), uncertain=exc.uncertain)
                raise
            record(logger, "transfer.write", **observation, bytes=sum(copy.length for copy in copies), **result)
            return result
        raise ValueError(f"unsupported A5 rank operation {operation!r}")

    def authorize(self, pids):
        if self.native_export:
            if not pids or any(type(pid) is not int or not 0 < pid < 1 << 31 for pid in pids):
                raise ValueError("invalid Fabric data process identity")
            return
        self.channel.call("authorize", pids=pids)

    def describe(self, tensor):
        if self.native_export:
            address = tensor.data_ptr - tensor.byte_offset
            entry = self.exports.get(address)
            if entry is None:
                raise KeyError("tensor backing has not been exported via A5Owner.register")
            _, _, descriptor = entry
            return dict(fabric=descriptor, offset=tensor.byte_offset)
        return self.channel.call("register", base=tensor.data_ptr - tensor.byte_offset,
                                 capacity=int(tensor.buffer.nbytes), offset=tensor.byte_offset, extent=tensor.nbytes)

    def register(self, runtime, tensor, name):
        address = tensor.data_ptr - tensor.byte_offset
        if self.native_export:
            entry = self.exports.get(address)
            if entry is None:
                try:
                    exported = runtime.export_buffer(tensor, worker_id=self.rank)
                except Exception as exc:
                    leaked = getattr(exc, "exported", None)
                    if leaked is not None:
                        try:
                            runtime.release_export(leaked)
                        except Exception as rel_exc:
                            self.exports[address] = (runtime, leaked, b"")
                            raise TransferError(
                                f"failed to release partial Fabric export: {rel_exc}",
                                uncertain=True,
                            ) from exc
                    raise
                try:
                    descriptor = pack_native_fabric_descriptor(exported)
                except Exception as exc:
                    try:
                        runtime.release_export(exported)
                    except Exception as rel_exc:
                        self.exports[address] = (runtime, exported, b"")
                        raise TransferError(
                            f"failed to release Fabric export after descriptor failure: {rel_exc}",
                            uncertain=True,
                        ) from exc
                    raise
                entry = (runtime, exported, descriptor)
                self.exports[address] = entry
            _, _, descriptor = entry
            handle = dict(fabric=descriptor, offset=tensor.byte_offset)
        else:
            if address not in self.retained:
                worker = runtime._w
                token, _ = worker.retain_service_buffer(tensor.buffer)
                self.retained[address] = (worker, token)
            handle = self.describe(tensor)
        region = Region(self.settings.boot, self.rank, name, tensor.nbytes, handle)
        if self.data is not None:
            # The peer needs the caller PID for its write grant. Source descriptors
            # stay local to this node's data process.
            self.local_regions.append(region)
            return Region(region.boot, region.rank, name, region.extent, {"data_pid": self.data.pid})
        return region

    def release(self):
        if self.native_export:
            if self.data is not None and not self.data.stop_acknowledged:
                self.data.channel.call("release")
            for address, (runtime, exported, _) in tuple(self.exports.items()):
                runtime.release_export(exported)
                del self.exports[address]
            return
        if self.channel.connection.closed:
            return
        if self.data is not None and not self.data.stop_acknowledged:
            self.data.channel.call("release")
        # Confirm the allocator channel before dropping its buffer references.
        self.channel.call("probe")
        for address, (worker, token) in tuple(self.retained.items()):
            worker.release_service_buffer(token)
            del self.retained[address]

    def close(self, *, startup_failed=False):
        if self.native_export:
            if self.exports:
                raise TransferError("A5 allocation owner still holds cache references", uncertain=True)
            if self.data is not None:
                self.data.close(startup_failed=startup_failed)
                self.data = None
            return
        if self.channel.connection.closed:
            return
        if self.retained or self.channel.uncertain:
            raise TransferError("A5 allocation owner still holds cache references", uncertain=True)
        if self.data is not None:
            self.data.close(startup_failed=startup_failed)
            self.data = None
        if self.started:
            self.channel.call("stop")
        self.channel.connection.close()
        self.child.close()


def source_data_pids(regions):
    pids = {}
    for region in regions:
        pid = region.handle.get("data_pid")
        if (type(pid) is not int or not 0 < pid < 1 << 31
                or pids.setdefault(region.rank, pid) != pid):
            raise ValueError("inconsistent Fabric sender process identity")
    return tuple(sorted(set(pids.values())))
