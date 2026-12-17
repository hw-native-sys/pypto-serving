# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DDR regions for the V4.1 packed, complete-history cache backings."""

from math import prod

from pypto_serving.serving.memory.tiering.owners import CacheCopyOwners

from .cache_pools import HISTORY_BACKINGS, packed_source_span


def history_regions(plan):
    family = plan.family_groups
    names = (family.c2a, family.c1a)
    groups = {name: [] for name in names}
    for spec in plan.buffers:
        if spec.name not in HISTORY_BACKINGS:
            continue
        for name in names:
            sources = plan.group_sources[name][HISTORY_BACKINGS[spec.name]]
            offset, (pages, *tail), item_bytes = packed_source_span(plan, spec, sources)
            groups[name].append((spec.name, len(sources), pages, prod(tail) * item_bytes, offset))
    for regions in groups.values():
        if {region[0] for region in regions} != HISTORY_BACKINGS.keys():
            raise ValueError("V4.1 DDR offload requires KV, index and index scale backings")
    return {name: tuple(regions) for name, regions in groups.items()}


class V41CacheOffload(CacheCopyOwners):
    def __init__(self, runner, endpoints, metadata, pool, *, fabric_owners=()):
        super().__init__(endpoints, metadata, pool)
        self.runner = runner
        self.fabric_owners = fabric_owners
        self.fabric_leases = []

    def model_ready(self):
        resources = self.runner.resources
        cache = resources.cache
        groups = history_regions(cache.plan)
        self.start(resources.worker, self.runner.device_ids)
        if self.fabric_owners:
            for owner, endpoint in zip(self.fabric_owners, self.endpoints, strict=True):
                owner.authorize((endpoint.call("fabric_pid"),))
        self.register({name: cache.full(name) for name in HISTORY_BACKINGS}, groups, tp=1)

    def _register_shard(self, name, rank, endpoint, shard):
        if not self.fabric_owners:
            return super()._register_shard(name, rank, endpoint, shard)
        handle = self.fabric_owners[rank].describe(shard)
        # DDR holds its own lease, independent of PD registry retirement.
        token, _ = self.worker._w.retain_service_buffer(shard.buffer)
        self.fabric_leases.append(token)
        endpoint.call("register", (name, handle, shard.nbytes))

    def close(self):
        super().close()
        while self.fabric_leases:
            self.worker._w.release_service_buffer(self.fabric_leases[-1])
            self.fabric_leases.pop()
