# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Expose only complete A3 C2A and C1A history pages to the local DDR tier."""

from mmap import PAGESIZE
import os
from types import SimpleNamespace

from pypto_serving.serving.memory.tiering.owners import CacheCopyOwners

from .cache_pools import HISTORY_FIELDS


def history_regions(layout):
    """Use the PD bank pitches, but export each complete backing only once."""
    geometry = {g.name: g for g in layout.pd_geometry()}
    groups = {}
    for group in ("c2a", "c1a"):
        regions = []
        for suffix, name in HISTORY_FIELDS:
            spec = geometry[f"{group}_{suffix}"]
            base = geometry[f"c2a_{suffix}"].extent if group == "c1a" else 0
            regions.append((name, len(spec.layers), spec.blocks, spec.page_bytes, base))
        groups[group] = tuple(regions)
    return groups


class A3CacheOffload(CacheCopyOwners):
    def __init__(self, runner, endpoints, metadata, pool):
        super().__init__(endpoints, metadata, pool)
        self.runner = runner

    def model_ready(self):
        runner = self.runner
        pools, tp = runner.cache_pools, runner.tp_size
        groups = history_regions(pools.layout)
        # Only share TP2 history on deployments with byte-identical peer pages.
        replicated = tp == 4 or (
            tp == 2 and runner.execution_role == "decode"
            and os.environ.get("PYPTO_V41_A3_TP2_REPLICATED_HISTORY") == "1"
        )
        copies = 1 if replicated else tp
        minimum = 0
        for name, spans in groups.items():
            size = sum(layers * width for _, layers, _, width, _ in spans)
            minimum += (2 if name == "c1a" else 1) * ((size + PAGESIZE - 1) // PAGESIZE * PAGESIZE)
        if self.pool["nbytes"] < minimum * copies:
            raise ValueError("A3 DDR budget cannot hold a complete history prefix")
        self.start(runner.worker, runner.device_ids)
        tensors = {name: SimpleNamespace(shards=pools.prefill_shards[name]) for _, name in HISTORY_FIELDS}
        self.register(tensors, groups, tp, replicated=replicated)
