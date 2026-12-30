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
from threading import Lock
from time import perf_counter

from pypto_serving.serving.utils.native_buffers import check_buffer_exports
from .hccs import Fabric
from .transfer import TransferError, acl_function, check_acl


class FabricStore(Fabric):
    """Map native buffer leases and execute bounded synchronous copies off the compute path."""

    alignment = 32
    verify_sender_registry = True

    @staticmethod
    def check_available():
        from pypto.language import tpush_to_aiv

        if "aiv_subblockid" not in signature(tpush_to_aiv).parameters:
            raise RuntimeError("A5 Fabric with the pinned Lib requires PyPTO #3611")
        check_buffer_exports()
        if not hasattr(Fabric.check_available().Batch, "submit_sync"):
            raise RuntimeError("rebuild PYPTO_PD_HCCS_LIBRARY for A5 Fabric V2")

    def __init__(self, rank, device):
        super().__init__()
        self.rank, self.device = rank, device
        self.sources = {}
        # Imports, copies and unmaps all use the same ACL context in the P data process.
        acl = ct.CDLL("libascendcl.so")
        p, n = ct.c_void_p, ct.c_size_t
        self.copy = acl_function(acl, "aclrtMemcpy", p, n, p, n, ct.c_int)
        self.finalize = acl_function(acl, "aclFinalize")
        check_acl(acl_function(acl, "aclInit", ct.c_char_p)(None), "initialize Fabric ACL")
        try:
            check_acl(acl_function(acl, "aclrtSetDevice", ct.c_int32)(device), "set Fabric device")
        except Exception as setup:
            try:
                check_acl(self.finalize(), "finalize Fabric ACL")
            except Exception as cleanup:
                raise TransferError(f"{setup} (cleanup failed: {cleanup})") from setup
            raise

    def prepare(self, regions):
        for region in regions:
            export = self._view(region)
            if export.device_id != self.device or region.rank != self.rank:
                raise ValueError("Fabric export belongs to a different rank or device")
            self.check_source(export)
            base = self._address(self.sources, region.handle["fabric"])
            self.register(region.boot, region.rank, region.name, base + region.handle["offset"], region.extent)

    def write(self, peer, copies):
        started = perf_counter()
        targets = self.targets.setdefault(peer, {})
        existing = set(targets)
        try:
            batch = self._batch(peer, copies, aligned_length=True)
        except Exception:
            # Do not disturb previously imported targets or retry an uncertain unmap.
            if not self.uncertain:
                for key in targets.keys() - existing:
                    self._unmap(targets, key)
            raise
        mapped = perf_counter()
        try:
            status = batch.submit_sync(ct.cast(self.copy, ct.c_void_p).value)
            check_acl(status, "copy Fabric V2", uncertain=True)
        except Exception as exc:
            self.uncertain = True
            if isinstance(exc, TransferError):
                raise
            raise TransferError(f"Fabric copy completion unknown: {exc}", uncertain=True) from exc
        completed = perf_counter()
        return dict(native_ms=(completed - mapped) * 1000, map_ms=(mapped - started) * 1000,
                    unmap_ms=0.0, ranges=len(copies), executor_pid=os.getpid(), executor_device=self.device)

    def release(self):
        super().release()
        for key in tuple(self.sources):
            self._unmap(self.sources, key)

    def stop(self):
        self.release()
        check_acl(self.finalize(), "finalize Fabric ACL", uncertain=True)


def _serve_data(channel, rank, device):
    with channel:
        try:
            store = FabricStore(rank, device)
            channel.send((os.getpid(), None, False))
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
            if self.pid != self.process.pid:
                raise TransferError("unexpected Fabric data process identity")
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
