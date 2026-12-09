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

import torch

from pypto_serving.serving.memory.tiering.owners import CacheCopyOwners

HISTORY_BACKINGS = {
    "compressed_cache_pool": "compressed",
    "index_cache_pool": "index",
    "index_cache_scale_pool": "index",
}


def history_regions(plan):
    family = plan.family_groups
    names = (family.c2a, family.c1a)
    groups = {name: [] for name in names}
    for spec in plan.buffers:
        if spec.name not in HISTORY_BACKINGS:
            continue
        shapes = plan.source_shapes(spec.name)
        item_bytes = torch.empty((), dtype=spec.dtype).element_size()
        for name in names:
            sources = plan.group_sources[name][HISTORY_BACKINGS[spec.name]]
            first = sources[0]
            pages, *tail = shapes[first]
            if sources != tuple(range(first, first + len(sources))) or any(
                shapes[source] != shapes[first] for source in sources
            ):
                raise ValueError(f"{name} requires consecutive cache producers with the same page layout")
            offset = sum(prod(shape) for shape in shapes[:first]) * item_bytes
            groups[name].append((spec.name, len(sources), pages, prod(tail) * item_bytes, offset))
    for regions in groups.values():
        if {region[0] for region in regions} != HISTORY_BACKINGS.keys():
            raise ValueError("V4.1 DDR offload requires KV, index and index scale backings")
    return {name: tuple(regions) for name, regions in groups.items()}


class V41CacheOffload(CacheCopyOwners):
    def __init__(self, runner, endpoints, metadata, pool):
        super().__init__(endpoints, metadata, pool)
        self.runner = runner

    def model_ready(self):
        resources = self.runner.resources
        cache = resources.cache
        groups = history_regions(cache.plan)
        self.start(resources.worker, self.runner.device_ids)
        self.register({name: cache.full(name) for name in HISTORY_BACKINGS}, groups, tp=1)
