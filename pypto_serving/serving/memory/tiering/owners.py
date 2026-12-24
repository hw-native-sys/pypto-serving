# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Model-worker ownership of the DDR copy processes and their export leases."""

from dataclasses import asdict
import multiprocessing

from .simpler import serve_copy


class CacheCopyOwners:
    def __init__(self, endpoints, metadata, pool):
        self.endpoints, self.metadata, self.pool = endpoints, metadata, pool
        self.worker = None
        self.exports = []
        self.processes = []

    def start(self, worker, devices):
        self.worker = worker
        context = multiprocessing.get_context("spawn")
        pool = self.pool
        for rank, (endpoint, device) in enumerate(zip(self.endpoints, devices, strict=True)):
            process = context.Process(target=serve_copy, name=f"cache-copy-{rank}",
                                      args=(device, endpoint.child, pool, endpoint.stopped))
            endpoint.started.value = True
            try:
                process.start()
            except BaseException:
                endpoint.started.value = False
                raise
            self.processes.append(process)
            endpoint.child.close()
            if "ssd" in pool:
                pool["ssd"][0].close()
                pool = {name: value for name, value in pool.items() if name != "ssd"}
            endpoint.call("ready")

    def register(self, tensors, groups, tp, *, replicated=False):
        fields = dict.fromkeys(region[0] for regions in groups.values() for region in regions)
        for name in fields:
            for rank, (endpoint, shard) in enumerate(zip(self.endpoints, tensors[name].shards, strict=True)):
                self._register_shard(name, rank, endpoint, shard)
        self.metadata.put(dict(groups=groups, ranks=len(self.endpoints), tp=tp, replicated=replicated))

    def _register_shard(self, name, rank, endpoint, shard):
        from simpler.buffer_export import BufferExportError

        try:
            exported = self.worker.export_buffer(shard, worker_id=rank)
        except BufferExportError as error:
            self.exports.append(error.exported)
            raise
        self.exports.append(exported)
        endpoint.call("register", (name, asdict(exported)))

    def close(self):
        owners = tuple(zip(self.endpoints, self.processes))
        for endpoint, process in owners:
            if not endpoint.stopped.value:
                try:
                    endpoint.stop()
                except (RuntimeError, OSError, EOFError):
                    # A failed startup may still be rolling back after the ready deadline.
                    process.join(10)
                    if process.exitcode != 0 or not endpoint.stopped.value:
                        raise
        for endpoint, process in owners:
            process.join(10)
            if process.exitcode != 0 or not endpoint.stopped.value:
                raise RuntimeError("cache copy process did not retire normally")
        while self.exports:
            self.worker.release_export(self.exports[-1])
            self.exports.pop()
