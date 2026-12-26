# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Double-buffered DSpark prefill activations, uploaded outside the L3 lane."""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict
from math import prod
import multiprocessing as mp
from pathlib import Path
import threading

import torch

from pypto_serving.serving.memory.tiering.backend import endpoints
from pypto_serving.serving.memory.tiering.native import build_copy_library
from pypto_serving.serving.memory.tiering.pool import allocate_pool
from pypto_serving.serving.memory.tiering.simpler import descriptor_wire, serve_copy
from pypto_serving.serving.utils.native_buffers import check_buffer_exports

from .prefill_staging import PrefillEmbeddingSlot


class PrefillActivationUploads:
    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape
        self.row_bytes = prod(shape[2:]) * torch.bfloat16.itemsize
        self.slot_bytes = prod(shape) * torch.bfloat16.itemsize
        self.embeddings = (PrefillEmbeddingSlot(), PrefillEmbeddingSlot())
        self.pending = [[], []]
        # A slot is failed once one of its uploads reports an unknown
        # completion (its owner endpoint is quarantined from that point on),
        # and it is ready only after a fresh upload has completed for the
        # currently staged content. failed slots stay unavailable until
        # reset() retires the owners; non-ready slots reject device reads.
        self.failed = [False, False]
        self.ready = [False, False]
        # Serializes executor/owners/pending/failed/ready access between the
        # staging (ingress) thread, the dispatch (device) thread, and reset().
        # wait() only takes it to snapshot and commit, never while blocking.
        self._lock = threading.Lock()
        self.devices = []
        self.exports = []
        self.owners = []
        self.worker = self.pool = self.library = self.host = self.executor = None

    def start(self, worker, allocate, *, platform):
        from simpler.buffer_export import BufferExportError

        check_buffer_exports()
        self.worker = worker
        self.library, _ = build_copy_library(platform=platform, groups=())
        self.pool = allocate_pool(2 * self.slot_bytes)
        self.host = torch.frombuffer(self.pool.host_view(), dtype=torch.bfloat16).view(2, *self.shape)
        self.devices = [allocate(self.shape, torch.bfloat16, exportable=True) for _ in range(2)]
        wire = descriptor_wire(self.pool.to_descriptor())
        wire["copy_library"] = str(Path(self.library.name) / "libcache_copy.so")
        self._wire = wire
        context = mp.get_context("spawn")
        rank_endpoints = endpoints(context, self.shape[0])
        for rank, (device, endpoint) in enumerate(zip(worker.dc.device_ids, rank_endpoints, strict=True)):
            process = context.Process(target=serve_copy, name=f"prefill-upload-{rank}",
                                      args=(device, endpoint.child, wire, endpoint.stopped))
            process.start()
            self.owners.append((endpoint, process))
            endpoint.child.close()
        for rank, (endpoint, _) in enumerate(self.owners):
            endpoint.call("ready")
            for slot, tensor in enumerate(self.devices):
                try:
                    exported = worker.export_buffer(tensor.shards[rank], worker_id=rank)
                except BufferExportError as error:
                    self.exports.append(error.exported)
                    raise
                self.exports.append(exported)
                endpoint.call("register", (str(slot), asdict(exported)))
        self.executor = ThreadPoolExecutor(max_workers=len(self.owners), thread_name_prefix="prefill-upload")

    def _spawn_owners(self):
        context = mp.get_context("spawn")
        rank_endpoints = endpoints(context, self.shape[0])
        for rank, (device, endpoint) in enumerate(zip(self.worker.dc.device_ids, rank_endpoints, strict=True)):
            process = context.Process(target=serve_copy, name=f"prefill-upload-{rank}",
                                      args=(device, endpoint.child, self._wire, endpoint.stopped))
            process.start()
            self.owners.append((endpoint, process))
            endpoint.child.close()
        slots = len(self.devices)
        for rank, (endpoint, _) in enumerate(self.owners):
            endpoint.call("ready")
            for slot in range(slots):
                endpoint.call("register", (str(slot), asdict(self.exports[rank * slots + slot])))
        self.executor = ThreadPoolExecutor(max_workers=len(self.owners), thread_name_prefix="prefill-upload")

    def stage(self, slot, inputs):
        if self.failed[slot]:
            # The owner behind this slot is quarantined; retire it and start
            # fresh owners before the slot is staged again.
            self.reset()
        if self.failed[slot]:
            raise RuntimeError("prefill upload slot still unavailable after owner retirement")
        rows = inputs.physical_tokens
        target = self.staging_view(slot, rows)
        self.embeddings[slot].stage(target, inputs.group_lengths, inputs.groups,
                                    inputs.packed_offsets, inputs.embeddings)
        self.upload(slot, rows)

    def staging_view(self, slot, rows):
        # A cancelled plan can relinquish its scheduler slot while DMA still reads it.
        self.wait(slot)
        with self._lock:
            if self.failed[slot]:
                raise RuntimeError("prefill upload slot retired after a failed upload; call reset() before reuse")
            # Handing out writable staging memory invalidates the uploaded copy:
            # dispatch must wait for a fresh upload of the new content.
            self.ready[slot] = False
        ranks, maximum, *tail = self.shape
        if not 0 < rows <= maximum:
            raise ValueError("activation upload rows exceed staging capacity")
        return self.host[slot].view(-1)[:ranks * rows * prod(tail)].view(ranks, rows, *tail)

    def upload(self, slot, rows):
        with self._lock:
            pending = self.pending[slot]
            if pending or self.failed[slot] or not 0 < rows <= self.shape[1]:
                raise ValueError("activation upload requires an available slot and valid row extent")
            size = rows * self.row_bytes
            for rank, (endpoint, _) in enumerate(self.owners):
                offset = slot * self.slot_bytes + rank * size
                pending.append(self.executor.submit(endpoint.call, "upload", (str(slot), offset, size)))

    def wait(self, slot):
        with self._lock:
            pending = tuple(self.pending[slot])
        if not pending:
            return ()
        wait(pending)
        try:
            receipts = tuple(future.result() for future in pending)
        except Exception:
            with self._lock:
                # Once completion is unknown the owner endpoint is quarantined
                # and may still be reading the staging buffer, so the slot
                # must stay retired until reset() installs fresh owners.
                self.failed[slot] = True
                self.ready[slot] = False
                # upload() refuses while pending is non-empty, so no new
                # futures can have appeared since the snapshot.
                self.pending[slot].clear()
            raise
        with self._lock:
            self.pending[slot].clear()
            self.ready[slot] = True
        return receipts

    def device_tensor(self, slot):
        self.wait(slot)
        with self._lock:
            if self.failed[slot]:
                raise RuntimeError("prefill upload slot retired after a failed upload; call reset() before reuse")
            if not self.ready[slot]:
                raise RuntimeError("prefill upload slot requires a successful fresh upload before dispatch")
            return self.devices[slot]

    def reset(self):
        """Safely retire the upload owners after a failure and install fresh ones.

        A timed-out upload leaves its owner endpoint quarantined with
        completion unknown, so the only safe recovery is to stop the owners
        (forcefully when they no longer answer) and start replacements that
        re-register the same buffers. Slots without a proven-complete upload
        stay non-ready, so dispatch still requires a successful fresh upload.
        """
        if self.worker is None:
            raise RuntimeError("prefill activation uploads have not been started")
        for slot in range(len(self.pending)):
            with self._lock:
                drainable = bool(self.pending[slot]) and not self.failed[slot]
            if drainable:
                try:
                    self.wait(slot)
                except Exception:
                    with self._lock:
                        self.failed[slot] = True
                        self.ready[slot] = False
        with self._lock:
            if self.executor is not None:
                self.executor.shutdown(wait=False)
                self.executor = None
            for endpoint, process in self.owners:
                try:
                    endpoint.stop()
                except (RuntimeError, OSError, EOFError):
                    pass
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join(10)
                if process.is_alive() or not endpoint.stopped.value or process.exitcode != 0:
                    # Retirement is only confirmed when the owner acknowledged the
                    # stop and exited cleanly; a killed or unresponsive owner may
                    # still have DMA outstanding into the shared buffers, so they
                    # stay quarantined. serve_copy likewise refuses to exit when
                    # it cannot confirm retirement.
                    raise RuntimeError("prefill upload owner did not confirm retirement; buffers stay quarantined")
                endpoint.parent.close()
            self.owners.clear()
            slots = len(self.devices)
            if len(self.exports) != len(self.worker.dc.device_ids) * slots:
                raise RuntimeError("prefill upload exports are incomplete; cannot retire owners safely")
            try:
                self._spawn_owners()
            except Exception:
                # Replacement startup failed midway: some owners may be only
                # partially registered and the executor is gone, so neither
                # slot can be used until a complete reset succeeds.
                for slot in range(len(self.failed)):
                    self.failed[slot] = True
                    self.ready[slot] = False
                    self.pending[slot].clear()
                raise
            for slot in range(len(self.failed)):
                self.pending[slot].clear()
                if self.failed[slot]:
                    self.ready[slot] = False
                self.failed[slot] = False

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        for endpoint, process in self.owners:
            if not endpoint.stopped.value:
                try:
                    endpoint.stop()
                except (RuntimeError, OSError, EOFError):
                    process.join(10)
                    if process.exitcode != 0 or not endpoint.stopped.value:
                        raise
            process.join(10)
            if process.exitcode != 0 or not endpoint.stopped.value:
                raise RuntimeError("prefill upload owner did not retire normally")
            endpoint.parent.close()
        self.owners.clear()
        while self.exports:
            self.worker.release_export(self.exports[0])
            self.exports.pop(0)
        self.host = None
        if self.pool is not None:
            self.pool.close()
        if self.library is not None:
            self.library.cleanup()
