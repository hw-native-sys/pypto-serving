# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark cache geometry and native Buffer leases for independent copy processes."""

from math import prod

from pypto_serving.serving.memory.tiering.owners import CacheCopyOwners


COMPONENTS = {
    "ori": ("kv_cache",), "cmp_c128": ("hca_cmp_kv",), "cmp_c4": ("csa_cmp_kv",),
    "idx": ("idx_kv_cache", "idx_kv_scale"), "hca_state": ("hca_compress_state",),
    "csa_state": ("csa_compress_state",), "csa_inner_state": ("csa_inner_compress_state",),
}


class CacheOffloadExtension(CacheCopyOwners):
    def __init__(self, runner, endpoints, metadata, pool, previous=None):
        super().__init__(endpoints, metadata, pool)
        self.runner = runner
        self.previous = previous(runner=runner) if previous is not None else None

    def __getattr__(self, name):
        return getattr(self.previous, name)

    def wrap_prepare(self, build):
        return self.previous.wrap_prepare(build) if self.previous is not None else build

    def wrap_dispatch(self, dispatch):
        return self.previous.wrap_dispatch(dispatch) if self.previous is not None else dispatch

    def wrap_capture(self, capture):
        return self.previous.wrap_capture(capture) if self.previous is not None else capture

    def allocation_options(self, scope, name=""):
        options = self.previous.allocation_options(scope, name) if self.previous is not None else {}
        return {**options, "exportable": True} if scope == "cache" else options

    def worker_ready(self):
        if self.previous is not None:
            self.previous.worker_ready()
        worker = self.runner._shared_l3_worker()
        self.start(worker, worker.dc.device_ids)

    def model_ready(self):
        tensors = self.runner._materialize_decode_device_cache()
        plan = self.runner._compiled.layer_plan
        layers = {
            "ori": len(plan),
            "cmp_c128": sum(layer.compress_ratio == 128 for layer in plan),
            "cmp_c4": sum(layer.compress_ratio == 4 for layer in plan),
        }
        layers.update(idx=layers["cmp_c4"], hca_state=layers["cmp_c128"],
                      csa_state=layers["cmp_c4"], csa_inner_state=layers["cmp_c4"])
        groups = {}
        for group, names in COMPONENTS.items():
            regions = []
            for name in names:
                tensor = tensors[name]
                shard = tensor.shards[0]
                shape = tuple(shard.shape)
                count = layers[group]
                if not count or shape[0] % count:
                    raise ValueError("invalid DSpark offload region geometry")
                blocks = shape[0] // count
                page_bytes = shard.nbytes // (count * blocks)
                if prod(shape) <= 0 or page_bytes * count * blocks != shard.nbytes:
                    raise ValueError("invalid DSpark offload extent")
                regions.append((name, count, blocks, page_bytes, 0))
            groups[group] = tuple(regions)
        self.register(tensors, groups, self.runner._compiled.layout.tp_size)

    def close(self):
        super().close()
        if self.previous is not None:
            self.previous.close()
