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

from dataclasses import dataclass, replace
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
C2A_BLOCK_TOKENS = 2 * BLOCK_SIZE
REPLAY_TOKENS = BLOCK_SIZE
# The private ring holds the terminal window while earlier rows use shared scratch.
PREFILL_TAIL_PAGES = 5
DRAFT_LAYERS = 3
DRAFT_CACHE_ROWS = 3 * BLOCK_SIZE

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
    include_draft_cache: bool = False
    compact_history: bool = False
    window_scratch: int = 0

    @classmethod
    def from_groups(
        cls,
        groups: dict[str, KVCacheGroupSpec],
        *,
        request_slots: int,
        dims: V41A3ModelDims = V41_A3_DEFAULTS,
        include_draft_cache: bool = False,
        compact_history: bool = False,
        window_scratch: int = 0,
    ) -> A3CacheLayout:
        window_spec = groups["window"]
        c2a_spec = groups["c2a"]
        c1a_spec = groups["c1a"]
        if window_spec.num_blocks is None or c2a_spec.num_blocks is None or c1a_spec.num_blocks is None:
            raise ValueError("A3 cache groups require explicit num_blocks")
        # Reserve one trailing sentinel page in window and history pools for idle/padded rows.
        window_pages = window_spec.num_blocks + window_scratch + 1
        # Dedicated P uses three single C2A banks and one double-width C1A bank.
        # Decode and mixed execution retain the original four equal banks.
        if compact_history and (len(c2a_spec.layer_indices), len(c1a_spec.layer_indices)) != (3, 1):
            raise ValueError("Compact A3 Prefill requires three C2A sources and one C1A source")
        c1a_pages = (c1a_spec.num_blocks + 1) // 2 if compact_history else c1a_spec.num_blocks
        history_pages = max(c2a_spec.num_blocks, c1a_pages) + 1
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
            include_draft_cache=include_draft_cache,
            compact_history=compact_history,
            window_scratch=window_scratch,
        )

    @property
    def c1a_pages(self) -> int:
        return self.history_pages * (2 if self.compact_history else 1)

    def prefill_specs(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        dims = self.dims
        kv_sources = len(dims.kv_source_layer_ids) + int(self.compact_history)
        c2a_sources = len(self.c2a_layers)
        specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "window_cache": ((dims.num_hidden_layers, self.window_pages, BLOCK_SIZE, 1, dims.head_dim), torch.uint8),
            "window_scales": ((dims.num_hidden_layers, self.window_pages, BLOCK_SIZE, 1, dims.head_dim // 32), torch.bfloat16),
            "compressed_cache": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.head_dim // 2), torch.uint8),
            "compressed_scales": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.head_dim // 16), torch.bfloat16),
            "index_cache": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.index_head_dim // 2), torch.uint8),
            "index_scales": ((kv_sources, self.history_pages, BLOCK_SIZE, 1, dims.index_head_dim // 32), torch.uint8),
            "state_cache": ((c2a_sources, self.state_blocks, STATE_CAPACITY, STATE_WIDTH), torch.float32),
        }
        if self.include_draft_cache:
            # Contiguous per-request-slot [3, 384, 512] BF16 blocks exposed as a 1-layer PD region.
            specs["draft_cache"] = (
                (1, self.state_blocks, DRAFT_LAYERS * DRAFT_CACHE_ROWS, dims.head_dim),
                torch.bfloat16,
            )
        return specs

    def allocation_bytes(self) -> int:
        """HBM occupied by the native allocations, including all sentinel pages."""
        return sum(prod(shape) * dtype.itemsize for shape, dtype in self.prefill_specs().values())

    def fit_history(self, budget: int, minimum: int) -> A3CacheLayout:
        """Fit whole C2A/C1A page pairs without changing request or block-table limits."""
        def at(pairs: int) -> A3CacheLayout:
            c1a = min(2 * pairs, self.c1a_usable_blocks)
            return replace(
                self, history_pages=(pairs if self.compact_history else c1a) + 1,
                c2a_usable_blocks=pairs, c1a_usable_blocks=c1a,
            )

        low, high = minimum, min(self.c2a_usable_blocks, (self.c1a_usable_blocks + 1) // 2)
        if high < low or at(low).allocation_bytes() > budget:
            raise RuntimeError(
                f"A3 Prefill cache needs {at(low).allocation_bytes()} bytes for one maximum-length prompt, "
                f"available budget={budget} bytes. Increase --npu-memory-utilization or reduce --max-model-len."
            )
        if self.allocation_bytes() <= budget:
            return self
        while low < high:
            mid = (low + high + 1) // 2
            if at(mid).allocation_bytes() <= budget:
                low = mid
            else:
                high = mid - 1
        return at(low)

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
            ("c1a_payload", self.c1a_layers, self.c1a_pages, "compressed_cache"),
            ("c1a_scale", self.c1a_layers, self.c1a_pages, "compressed_scales"),
            ("c1a_index", self.c1a_layers, self.c1a_pages, "index_cache"),
            ("c1a_index_scale", self.c1a_layers, self.c1a_pages, "index_scales"),
            ("state", self.c2a_layers, self.state_blocks, "state_cache"),
        ):
            shape, dtype = specs[tensor_name]
            rows = shape[2]
            row_bytes = prod(shape[3:]) * torch.empty((), dtype=dtype).element_size()
            entries.append(Geometry(name, layers, blocks, rows, row_bytes, str(dtype)))
        if self.include_draft_cache:
            shape, dtype = specs["draft_cache"]
            rows = shape[2]
            row_bytes = prod(shape[3:]) * torch.empty((), dtype=dtype).element_size()
            entries.append(Geometry("draft_kv", (0,), self.state_blocks, rows, row_bytes, str(dtype)))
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
                    # Zero-initialize small state_cache and draft_cache; KV/scales are written before read.
                    if name in ("state_cache", "draft_cache"):
                        zeros = torch.zeros(shape, dtype=dtype)
                        runtime.copy_to(tensor.data_ptr, zeros.data_ptr(), zeros.nbytes, worker_id=rank)
                shards.append(tensor)
            self.prefill_shards[name] = shards
            if name in DECODE_CACHE_NAMES:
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
        if self.layout.include_draft_cache:
            _direct("draft_kv", "draft_cache")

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
            c1a_shape = (c1a_sources, self.layout.c1a_pages, *shape[2:])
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

    def draft_cache_slot_shard(self, rank: int, state_slot: int):
        """Return a zero-copy [3, 384, 512] BF16 view of one request's draft_cache slot on ``rank``."""
        if not self.layout.include_draft_cache:
            raise RuntimeError("A3CachePools was initialized without draft_cache")
        if not 0 <= state_slot < self.layout.state_blocks:
            raise ValueError(f"draft_cache state_slot {state_slot} out of range [0, {self.layout.state_blocks})")
        slot_bytes = self.reset_templates["draft_cache"].nbytes
        return slice_device_tensor(
            self.prefill_shards["draft_cache"][rank],
            shape=(DRAFT_LAYERS, DRAFT_CACHE_ROWS, self.layout.dims.head_dim),
            dtype=torch.bfloat16,
            byte_offset=state_slot * slot_bytes,
        )

    def reset_draft_slot(self, dp_rank: int, state_slot: int, *, tp_size: int = 4) -> None:
        """Zero a released request's DSpark draft_cache slot across its DP group."""
        if not self.layout.include_draft_cache:
            return
        template = self.reset_templates["draft_cache"]
        nbytes = template.nbytes
        offset = state_slot * nbytes
        for rank in range(dp_rank * tp_size, (dp_rank + 1) * tp_size):
            shard = self.prefill_shards["draft_cache"][rank]
            self.runtime.copy_to(
                shard.data_ptr,
                template.data_ptr(),
                nbytes,
                dst_offset=offset,
                worker_id=rank,
            )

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
