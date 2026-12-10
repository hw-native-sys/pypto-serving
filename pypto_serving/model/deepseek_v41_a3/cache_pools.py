# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exportable native KV/index/state cache pools for DeepSeek V4.1 A3."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

import torch

from pypto_serving.config.types import KVCacheGroupSpec
from pypto_serving.pd.planner import Geometry

from .device_views import slice_device_tensor
from .weights import V41_A3_DEFAULTS, V41A3ModelDims

STATE_CAPACITY = 8
STATE_WIDTH = 1024
BLOCK_SIZE = 128

DECODE_CACHE_NAMES = {
    "window_cache": "window_cache_pool",
    "window_scales": "window_cache_scale_pool",
    "compressed_cache": "compressed_cache_pool",
    "compressed_scales": "compressed_cache_scale_pool",
    "index_cache": "index_cache_pool",
    "index_scales": "index_cache_scale_pool",
    "state_cache": "state_cache_pool",
}


@dataclass(frozen=True)
class A3CacheLayout:
    """Physical page counts and tensor shapes for the 7 native A3 cache buffers."""

    window_pages: int
    history_pages: int
    state_blocks: int
    window_usable_blocks: int
    c2a_usable_blocks: int
    c1a_usable_blocks: int
    window_layers: tuple[int, ...]
    c2a_layers: tuple[int, ...]
    c1a_layers: tuple[int, ...]
    dims: V41A3ModelDims = V41_A3_DEFAULTS

    @classmethod
    def from_groups(
        cls,
        groups: dict[str, KVCacheGroupSpec],
        *,
        request_slots: int,
        dims: V41A3ModelDims = V41_A3_DEFAULTS,
    ) -> A3CacheLayout:
        window_spec = groups["window"]
        c2a_spec = groups["c2a"]
        c1a_spec = groups["c1a"]
        if window_spec.num_blocks is None or c2a_spec.num_blocks is None or c1a_spec.num_blocks is None:
            raise ValueError("A3 cache groups require explicit num_blocks")
        # Reserve one trailing sentinel page in window and history pools for idle/padded rows.
        window_pages = window_spec.num_blocks + 1
        history_pages = max(c2a_spec.num_blocks, c1a_spec.num_blocks) + 1
        return cls(
            window_pages=window_pages,
            history_pages=history_pages,
            state_blocks=request_slots,
            window_usable_blocks=window_spec.num_blocks,
            c2a_usable_blocks=c2a_spec.num_blocks,
            c1a_usable_blocks=c1a_spec.num_blocks,
            window_layers=tuple(window_spec.layer_indices),
            c2a_layers=tuple(c2a_spec.layer_indices),
            c1a_layers=tuple(c1a_spec.layer_indices),
            dims=dims,
        )

    def prefill_specs(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        dims = self.dims
        kv_sources = len(dims.kv_source_layer_ids)
        c2a_sources = len(self.c2a_layers)
        return {
            "window_cache": ((dims.num_hidden_layers, self.window_pages, BLOCK_SIZE, 1, dims.head_dim), torch.uint8),
            "window_scales": ((dims.num_hidden_layers, self.window_pages, BLOCK_SIZE, 1, dims.head_dim // 32), torch.bfloat16),
            "compressed_cache": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.head_dim // 2), torch.uint8),
            "compressed_scales": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.head_dim // 16), torch.bfloat16),
            "index_cache": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.index_head_dim // 2), torch.uint8),
            "index_scales": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.index_head_dim // 32), torch.uint8),
            "state_cache": ((c2a_sources, self.state_blocks, STATE_CAPACITY, STATE_WIDTH), torch.float32),
        }

    def decode_shape(self, prefill_name: str) -> tuple[int, ...]:
        shape, _ = self.prefill_specs()[prefill_name]
        return (shape[0] * shape[1], *shape[2:])

    def pd_geometry(self) -> tuple[Geometry, ...]:
        specs = self.prefill_specs()
        entries: list[Geometry] = []
        for name, layers, blocks, tensor_name in (
            ("window_payload", self.window_layers, self.window_pages, "window_cache"),
            ("window_scale", self.window_layers, self.window_pages, "window_scales"),
            ("c2a_payload", self.c2a_layers, self.history_pages, "compressed_cache"),
            ("c2a_scale", self.c2a_layers, self.history_pages, "compressed_scales"),
            ("c2a_index", self.c2a_layers, self.history_pages, "index_cache"),
            ("c2a_index_scale", self.c2a_layers, self.history_pages, "index_scales"),
            ("c1a_payload", self.c1a_layers, self.history_pages, "compressed_cache"),
            ("c1a_scale", self.c1a_layers, self.history_pages, "compressed_scales"),
            ("c1a_index", self.c1a_layers, self.history_pages, "index_cache"),
            ("c1a_index_scale", self.c1a_layers, self.history_pages, "index_scales"),
            ("state", self.c2a_layers, self.state_blocks, "state_cache"),
        ):
            shape, dtype = specs[tensor_name]
            rows = shape[2]
            row_bytes = prod(shape[3:]) * torch.empty((), dtype=dtype).element_size()
            entries.append(Geometry(name, layers, blocks, rows, row_bytes, str(dtype)))
        return tuple(entries)


class A3CachePools:
    """Own the 7 exportable native device caches shared across Prefill, Decode, and PD RDMA."""

    def __init__(self, runtime, layout: A3CacheLayout, *, ranks: int = 16, exportable: bool = True):
        self.runtime = runtime
        self.layout = layout
        self.ranks = ranks
        self.exportable = exportable
        self.prefill_shards: dict[str, list] = {}
        self.decode_shards: dict[str, list] = {}
        self.reset_templates: dict[str, torch.Tensor] = {}

        specs = layout.prefill_specs()
        for name, (shape, dtype) in specs.items():
            # Per-page reset template (one page of rows; index_scales initializes to E8M0 1.0 = 127).
            page_shape = shape[2:]
            template = (
                torch.full(page_shape, 127, dtype=dtype)
                if name == "index_scales"
                else torch.zeros(page_shape, dtype=dtype)
            )
            self.reset_templates[name] = template

            shards = []
            for rank in range(ranks):
                tensor = runtime.alloc_tensor(shape, dtype, worker_id=rank, exportable=exportable)
                if name == "index_scales":
                    # Fill index_scales with E8M0 127 (scale 1.0) on startup so unused rows stay finite.
                    full_init = torch.full(shape, 127, dtype=dtype)
                    runtime.copy_to(tensor.data_ptr, full_init.data_ptr(), full_init.nbytes, worker_id=rank)
                else:
                    # Zero-initialize small state_cache; KV/scales are written before read or reset per page.
                    if name == "state_cache":
                        zeros = torch.zeros(shape, dtype=dtype)
                        runtime.copy_to(tensor.data_ptr, zeros.data_ptr(), zeros.nbytes, worker_id=rank)
                shards.append(tensor)
            self.prefill_shards[name] = shards
            decode_shape = layout.decode_shape(name)
            self.decode_shards[DECODE_CACHE_NAMES[name]] = [
                slice_device_tensor(shard, shape=decode_shape, dtype=dtype, byte_offset=0)
                for shard in shards
            ]

        self.pd_geometry = layout.pd_geometry()
        self.pd_regions = self._build_pd_regions()

    def _build_pd_regions(self) -> dict[str, SimpleNamespace]:
        """Expose native exportable cache slices directly to PD without staging copies."""
        specs = self.layout.prefill_specs()
        c2a_sources = len(self.layout.c2a_layers)
        c1a_sources = len(self.layout.c1a_layers)
        regions: dict[str, SimpleNamespace] = {}

        def _direct(pool_name: str, tensor_name: str) -> None:
            regions[pool_name] = SimpleNamespace(shards=list(self.prefill_shards[tensor_name]))

        _direct("window_payload", "window_cache")
        _direct("window_scale", "window_scales")
        _direct("state", "state_cache")

        for suffix, tensor_name in (
            ("payload", "compressed_cache"),
            ("scale", "compressed_scales"),
            ("index", "index_cache"),
            ("index_scale", "index_scales"),
        ):
            shape, dtype = specs[tensor_name]
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            source_bytes = prod(shape[1:]) * elem_bytes
            c2a_shape = (c2a_sources, *shape[1:])
            c1a_shape = (c1a_sources, *shape[1:])
            c1a_offset = c2a_sources * source_bytes
            base_shards = self.prefill_shards[tensor_name]
            regions[f"c2a_{suffix}"] = SimpleNamespace(
                shards=[
                    slice_device_tensor(shard, shape=c2a_shape, dtype=dtype, byte_offset=0)
                    for shard in base_shards
                ]
            )
            regions[f"c1a_{suffix}"] = SimpleNamespace(
                shards=[
                    slice_device_tensor(shard, shape=c1a_shape, dtype=dtype, byte_offset=c1a_offset)
                    for shard in base_shards
                ]
            )
        return regions

    def reset_state_slot(self, dp_rank: int, state_slot: int, *, tp_size: int = 4) -> None:
        """Zero a released request's state block across all C2A sources on its DP group."""
        template = self.reset_templates["state_cache"]
        nbytes = template.nbytes
        c2a_sources = len(self.layout.c2a_layers)
        state_blocks = self.layout.state_blocks
        for rank in range(dp_rank * tp_size, (dp_rank + 1) * tp_size):
            shard = self.prefill_shards["state_cache"][rank]
            for layer in range(c2a_sources):
                offset = (layer * state_blocks + state_slot) * nbytes
                self.runtime.copy_to(
                    shard.data_ptr,
                    template.data_ptr(),
                    nbytes,
                    dst_offset=offset,
                    worker_id=rank,
                )
