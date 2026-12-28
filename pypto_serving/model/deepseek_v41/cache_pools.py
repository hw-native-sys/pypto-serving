# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Packed cache geometry, allocation and reset."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch


from pypto_serving.model.common.runner.buffer_set import alloc_device_buffer

from .task_args import (
    V41CacheGroups,
    validate_cache_groups,
)
from .topology import (
    MAX_PREFILL_TOKENS_PER_DP,
    MissingCompositeInterface,
)


_CACHE_GEOMETRY = {
    "BLOCK_SIZE": 128,
    "C2A_STORAGE_ROWS": 64,
    "C1A_STORAGE_ROWS": 128,
    "COMPRESSED_POOL_UNIT_ROWS": 64,
}

HISTORY_BACKINGS = {
    "compressed_cache_pool": "compressed",
    "index_cache_pool": "index",
    "index_cache_scale_pool": "index",
}


def validate_lib_cache_abi(abi):
    """Reject incompatible cache geometry before compilation or device allocation.

    Recent pypto-lib revisions removed the standalone ABI version and expose the
    logical block size as ``BLOCK_SIZE``.  Keep accepting the old
    ``LOGICAL_BLOCK_SIZE`` spelling while validating the geometry that actually
    determines cache addressing.
    """
    values = {}
    for name, expected in _CACHE_GEOMETRY.items():
        aliases = ("BLOCK_SIZE", "LOGICAL_BLOCK_SIZE") if name == "BLOCK_SIZE" else (name,)
        value = next((getattr(abi, alias) for alias in aliases if hasattr(abi, alias)), None)
        values[name] = value
    mismatches = {name: values[name] for name, expected in _CACHE_GEOMETRY.items()
                  if type(values[name]) is not int or values[name] != expected}
    if mismatches:
        raise MissingCompositeInterface(
            f"V4.1 requires cache geometry (128-token blocks, compact C2A pages, sliding windows); "
            f"incompatible pypto-lib constants: {mismatches}")


@dataclass(frozen=True)
class CacheBufferSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class DecodeCachePlan:
    primary_num_blocks: int
    family_groups: V41CacheGroups
    group_blocks: dict[str, int]
    physical_group_blocks: dict[str, int]
    group_sources: dict[str, dict[str, tuple[int, ...]]]
    buffers: tuple[CacheBufferSpec, ...]
    request_slots: int
    physical_request_slots: int
    window_scratch_pages: int = 0

    def source_shapes(self, name):
        """Describe page counts and physical row strides for each packed source."""
        spec = next(spec for spec in self.buffers if spec.name == name)
        if name == "window_cache_pool":
            pages = self.physical_group_blocks[self.family_groups.window]
            return ((pages, *spec.shape[2:]),) * len(self.group_sources[self.family_groups.window]["window"])
        if name.startswith(("compressed_cache_", "index_cache_")):
            family = "compressed" if name.startswith("compressed_") else "index"
            shapes = {}
            for group, rows in ((self.family_groups.c2a, 64), (self.family_groups.c1a, 128)):
                for source in self.group_sources[group][family]:
                    shapes[source] = (self.physical_group_blocks[group], rows, *spec.shape[3:])
            if set(shapes) != set(range(len(shapes))):
                raise ValueError("cache producer IDs must be contiguous")
            return tuple(shapes[source] for source in range(len(shapes)))
        if name == "state_cache_pool":
            count = spec.shape[1] // self.physical_request_slots
            return ((self.physical_request_slots, *spec.shape[2:]),) * count
        raise ValueError(f"unknown V4.1 cache field: {name}")


def packed_source_span(plan, spec, sources):
    """Return the byte offset, per-producer shape and element size of a contiguous span."""
    shapes = plan.source_shapes(spec.name)
    if not sources:
        raise ValueError("packed cache span requires at least one producer")
    first = sources[0]
    end = first + len(sources)
    if first < 0 or end > len(shapes) or sources != tuple(range(first, end)):
        raise ValueError("packed cache span requires consecutive producers")
    shape = shapes[first]
    if any(source_shape != shape for source_shape in shapes[first:end]):
        raise ValueError("packed cache span requires a consistent producer layout")
    item_bytes = torch.empty((), dtype=spec.dtype).element_size()
    return sum(math.prod(item) for item in shapes[:first]) * item_bytes, shape, item_bytes


_DEFAULT_A5_HBM_BYTES = 96 << 30
# V4.1 checkpoint weights (excl. Host Engram): ~12 GiB replicated/runtime headroom
# plus ~304 GiB total routed MoE sharded across EP (50 GiB/chip at EP8, 88 GiB/chip at EP4).
_DEFAULT_REPLICATED_AND_RUNTIME_RESERVE_BYTES = 12 << 30
_DEFAULT_ROUTED_WEIGHTS_TOTAL_BYTES = 304 << 30
_DEFAULT_NON_KV_RESERVE_BYTES = (
    _DEFAULT_REPLICATED_AND_RUNTIME_RESERVE_BYTES + _DEFAULT_ROUTED_WEIGHTS_TOTAL_BYTES // 8
)


def _default_non_kv_reserve_bytes(ep_size: int = 8) -> int:
    ep = max(1, int(ep_size))
    return _DEFAULT_REPLICATED_AND_RUNTIME_RESERVE_BYTES + _DEFAULT_ROUTED_WEIGHTS_TOTAL_BYTES // ep


def _hbm_kv_sizing_enabled() -> bool:
    raw = os.environ.get("PYPTO_V41_KV_HBM_SIZING", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def estimate_kv_memory_budget_bytes(
    *,
    npu_memory_utilization: float = 0.90,
    ring_heap_bytes: int = 0,
    total_hbm_bytes: int | None = None,
    weight_and_runtime_reserve_bytes: int | None = None,
    ep_size: int = 8,
) -> int | None:
    """Estimate per-chip HBM bytes available for V4.1 KV cache pools.

    Honors ``PYPTO_V41_KV_CACHE_HBM_BUDGET_GB`` when explicitly configured;
    otherwise derives the budget from ``npu_memory_utilization`` and chip HBM
    capacity minus EP-scaled weights, ring heap, and runtime activation headroom.
    Returns ``None`` when automatic estimation has no positive headroom (e.g.
    EP4 on a 96 GiB fallback) so callers fall back to slot-based sizing.
    """
    raw_gb = os.environ.get("PYPTO_V41_KV_CACHE_HBM_BUDGET_GB", "").strip()
    if raw_gb:
        return max(0, int(float(raw_gb) * (1 << 30)))
    if total_hbm_bytes is None:
        total_hbm_bytes = _DEFAULT_A5_HBM_BYTES
        try:
            if hasattr(torch, "npu") and torch.npu.is_available():
                _, total = torch.npu.mem_get_info()
                if int(total) > 0:
                    total_hbm_bytes = int(total)
        except Exception:
            pass
    if weight_and_runtime_reserve_bytes is None:
        weight_and_runtime_reserve_bytes = _default_non_kv_reserve_bytes(ep_size)
    util = max(0.1, min(0.98, float(npu_memory_utilization)))
    target = int(total_hbm_bytes * util)
    budget = target - int(weight_and_runtime_reserve_bytes) - max(0, int(ring_heap_bytes))
    if budget <= 0:
        return None
    return budget


def resolve_history_cache_blocks(
    *,
    slots: int,
    history_max_seq_blocks: int,
    c2a_sources: int,
    c1a_sources: int,
    compressed_cache_bytes: int,
    index_dim: int,
    index_cache_group: int,
    kv_memory_budget_bytes: int | None = None,
    fixed_overhead_bytes: int = 0,
    block_alignment: int = 128,
    explicit_kv_budget: bool = True,
) -> int:
    """Compute per-DP history (C2A/C1A) block capacity from HBM budget or request slots.

    Decouples prefix-cacheable history capacity from ``--max-num-seqs`` while
    respecting Simpler's uint32 contiguous tensor-descriptor stride ceiling
    ``(blocks + 1) * 64 * compressed_cache_bytes <= 2^32 - 1``.
    """
    compressed_row_bytes = 64 * compressed_cache_bytes
    max_compressed_blocks = ((1 << 32) - 1) // compressed_row_bytes - 1
    legacy_slots = min(slots, max(1, max_compressed_blocks // history_max_seq_blocks))
    legacy_blocks = legacy_slots * history_max_seq_blocks
    if kv_memory_budget_bytes is None or not _hbm_kv_sizing_enabled():
        return legacy_blocks
    bytes_per_block = (c2a_sources + 2 * c1a_sources) * 64 * (
        compressed_cache_bytes + index_dim // 2 + index_dim // index_cache_group
    )
    if bytes_per_block <= 0:
        return legacy_blocks
    usable = max(0, int(kv_memory_budget_bytes) - max(0, int(fixed_overhead_bytes)))
    raw_blocks = usable // bytes_per_block - 1
    min_one_req = min(max_compressed_blocks, history_max_seq_blocks)
    if raw_blocks < min_one_req:
        if not explicit_kv_budget:
            return legacy_blocks
        required = (min_one_req + 1) * bytes_per_block + max(0, int(fixed_overhead_bytes))
        raise ValueError(
            f"V4.1 KV cache HBM budget ({int(kv_memory_budget_bytes)} bytes) cannot fit one "
            f"max-length sequence ({required} bytes required)"
        )
    capped = min(raw_blocks, max_compressed_blocks)
    if block_alignment > 1 and capped >= block_alignment:
        aligned = (capped // block_alignment) * block_alignment
        if aligned >= min_one_req:
            capped = aligned
    return capped


def plan_decode_cache_pools(layers, groups, *, max_seq_len, primary_num_blocks,
                            request_slots, abi, max_prefill_tokens=MAX_PREFILL_TOKENS_PER_DP,
                            kv_memory_budget_bytes: int | None = None,
                            explicit_kv_budget: bool = True) -> DecodeCachePlan:
    """Match scheduler page capacities to decode_fwd's source-sliced pools.

    ``abi`` is the imported decode_fwd module from the selected lib revision.
    A single primary block count is returned to the grouped scheduler, which
    scales each group by its own max_blocks_per_seq. All shapes include the EP
    rank axis; each rank has a private copy of its DP partition's page IDs.
    """
    # V4.1 decode_fwd intentionally imports only EP_SIZE: DSpark is currently
    # compiled for TP1 and the lib module does not expose a TP_SIZE constant.
    # Use the selected serving topology as the source of truth instead of
    # reaching through an optional lib implementation detail.
    validate_lib_cache_abi(abi)
    abi_tp_size = int(getattr(abi, "TP_SIZE", 1))
    if abi_tp_size <= 0:
        raise ValueError(f"invalid V4.1 decode TP size: {abi_tp_size}")
    resolved = validate_cache_groups(tuple(layers), tuple(groups), max_seq_len,
                                     dp_size=abi.EP_SIZE // abi_tp_size)
    by_name = {group.name: group for group in groups}
    window = by_name[resolved.window]
    if groups[0].name != resolved.window:
        raise ValueError("window must be the primary scheduler cache group")
    if (type(primary_num_blocks) is not int or primary_num_blocks <= 0
            or primary_num_blocks % window.max_blocks_per_seq):
        raise ValueError("primary cache blocks must contain whole request slots")
    if type(request_slots) is not int or request_slots <= 0:
        raise ValueError("request slot capacity must be positive")
    slots = primary_num_blocks // window.max_blocks_per_seq
    kv_sources = sum(layer.kv_source == layer.layer_id for layer in layers)
    c2a_sources = sum(layer.mode == "c2a_full" for layer in layers)
    index_sources = sum(layer.index_source == layer.layer_id for layer in layers)
    if (abi.N_LAYERS, abi.KV_SOURCE_COUNT, abi.C2A_SOURCE_COUNT,
            abi.INDEX_SOURCE_COUNT, abi.BLOCK_SIZE) != (
                len(layers), kv_sources, c2a_sources, index_sources, 128):
        raise ValueError("decode cache source axes disagree with the layer schedule")
    c1a_sources = kv_sources - c2a_sources
    history_max_seq_blocks = max(
        by_name[resolved.c2a].max_blocks_per_seq,
        by_name[resolved.c1a].max_blocks_per_seq,
    )
    window_overhead_bytes = (
        len(layers) * (primary_num_blocks + 1) * abi.BLOCK_SIZE * abi.WINDOW_CACHE_BYTES
        + c2a_sources * (request_slots + 1) * abi.STATE_CAPACITY * abi.STATE_WIDTH * 4
    )
    history_blocks = resolve_history_cache_blocks(
        slots=slots,
        history_max_seq_blocks=history_max_seq_blocks,
        c2a_sources=c2a_sources,
        c1a_sources=c1a_sources,
        compressed_cache_bytes=abi.COMPRESSED_CACHE_BYTES,
        index_dim=abi.INDEX_DIM,
        index_cache_group=abi.INDEX_CACHE_GROUP,
        kv_memory_budget_bytes=kv_memory_budget_bytes,
        fixed_overhead_bytes=window_overhead_bytes,
        explicit_kv_budget=explicit_kv_budget,
    )
    group_blocks = {}
    for group in groups:
        blocks = primary_num_blocks if group.name == resolved.window else history_blocks
        if group.num_blocks is not None and group.num_blocks != blocks:
            raise ValueError(f"{group.name} cache capacity conflicts with the scheduler")
        group_blocks[group.name] = blocks
    physical_group_blocks = {name: blocks + 1 for name, blocks in group_blocks.items()}
    if type(max_prefill_tokens) is not int or not 0 < max_prefill_tokens <= MAX_PREFILL_TOKENS_PER_DP:
        raise ValueError("invalid prefill scratch capacity")
    kv_layers = tuple(layer for layer in layers if layer.kv_source == layer.layer_id)
    # Reindex layers own query weights and selections, but read their KV producer's keys.
    group_sources = {
        resolved.window: {"window": tuple(range(len(layers)))},
        resolved.c2a: {
            "compressed": tuple(i for i, layer in enumerate(kv_layers) if layer.mode.startswith("c2a_")),
            "index": tuple(i for i, layer in enumerate(kv_layers) if layer.mode.startswith("c2a_")),
        },
        resolved.c1a: {
            "compressed": tuple(i for i, layer in enumerate(kv_layers) if layer.mode.startswith("c1a_")),
            "index": tuple(i for i, layer in enumerate(kv_layers) if layer.mode.startswith("c1a_")),
        },
    }
    head, index, world = abi.HEAD_DIM, abi.INDEX_DIM, abi.EP_SIZE
    if (world not in (4, 8) or any(type(value) is not int or value <= 0 for value in
                       (head, index, abi.STATE_CAPACITY, abi.STATE_WIDTH))
            or index % abi.INDEX_CACHE_GROUP):
        raise ValueError("decode cache dimensions disagree with the V4.1 EP4/EP8 topology")
    block = abi.BLOCK_SIZE
    window_pages = physical_group_blocks[resolved.window]
    # Packed pools use 64-row units; a C1A physical page occupies two units.
    compressed_units = (
        len(group_sources[resolved.c2a]["compressed"]) * physical_group_blocks[resolved.c2a]
        + 2 * len(group_sources[resolved.c1a]["compressed"]) * physical_group_blocks[resolved.c1a])
    buffers = (
        CacheBufferSpec("window_cache_pool", (
            world, len(layers) * window_pages, block, 1, abi.WINDOW_CACHE_BYTES), torch.uint8),
        CacheBufferSpec("compressed_cache_pool", (
            world, compressed_units, 64, 1, abi.COMPRESSED_CACHE_BYTES), torch.uint8),
        CacheBufferSpec("index_cache_pool", (
            world, compressed_units, 64, 1, index // 2), torch.uint8),
        CacheBufferSpec("index_cache_scale_pool", (
            world, compressed_units, 64, 1, index // abi.INDEX_CACHE_GROUP),
                        torch.float8_e8m0fnu),
        CacheBufferSpec("state_cache_pool", (
            world, c2a_sources * (request_slots + 1), abi.STATE_CAPACITY, abi.STATE_WIDTH), torch.float32),
    )
    return DecodeCachePlan(primary_num_blocks, resolved, group_blocks, physical_group_blocks,
                           group_sources, buffers, request_slots, request_slots + 1, 0)


def make_state_reset_buffer(plan: DecodeCachePlan) -> torch.Tensor:
    """Create the worker-inherited zero row used when a request slot is freed."""
    shape = next(spec.shape for spec in plan.buffers if spec.name == "state_cache_pool")
    return torch.zeros((shape[0], *shape[2:]), dtype=torch.float32).share_memory_()


def make_cache_page_reset_buffers(plan: DecodeCachePlan) -> dict[str, torch.Tensor]:
    """Allocate one pre-fork zero page per cache payload/scale field."""
    result = {}
    for spec in plan.buffers:
        if spec.name == "state_cache_pool":
            continue
        page = torch.empty((spec.shape[0], *spec.shape[2:]), dtype=spec.dtype).share_memory_()
        page.view(torch.uint8).zero_()
        if spec.name in ("window_cache_pool", "compressed_cache_pool"):
            from models.deepseek_v4_1_flash.quant import unpack_quantized_cache

            _, factors = unpack_quantized_cache(page, spec.name == "compressed_cache_pool")
            factors.fill_(1)
        elif spec.name == "index_cache_scale_pool":
            page.view(torch.uint8).fill_(127)
        result[spec.name] = page
    return result


class DecodeFullCachePools:
    """One packed pool per field, with source views shared by prefill."""

    def __init__(self, worker, plan, state_reset, page_resets, *, exportable_fields=frozenset()):
        from pypto.runtime import StackedDeviceTensor

        self.worker, self.plan = worker, plan
        self.state_reset, self.page_resets = state_reset, page_resets
        self.tensors, self.source_counts, self._full = {}, {}, {}
        try:
            for spec in plan.buffers:
                shapes = plan.source_shapes(spec.name)
                if sum(math.prod(shape) for shape in shapes) != math.prod(spec.shape[1:]):
                    raise ValueError(f"{spec.name} packed cache source geometry is invalid")
                self.source_counts[spec.name] = len(shapes)
                base = alloc_device_buffer(worker, spec.shape, spec.dtype, stacked=True,
                                           exportable=spec.name in exportable_fields)
                self._full[spec.name] = base
                offset = 0
                for source, shape in enumerate(shapes):
                    shards = tuple(worker.view_tensor(shard, shape, byte_offset=offset, worker_id=rank)
                                   for rank, shard in enumerate(base.shards))
                    self.tensors[spec.name, source] = StackedDeviceTensor(
                        shards, (spec.shape[0], *shape), base.worker_ids)
                    offset += math.prod(shape) * torch.empty((), dtype=spec.dtype).element_size()
        except BaseException:
            self.close()
            raise

    def view(self, name: str, source: int):
        """Borrow one layer/producer pool with the same page IDs as decode."""
        if name not in self.source_counts:
            raise ValueError(f"unknown V4.1 cache pool: {name}")
        if type(source) is not int or not 0 <= source < self.source_counts[name]:
            raise ValueError("cache source is outside the resident pool")
        return self.tensors[name, source]

    def reset_state_slot(self, partition: int, slot: int):
        """Clear the three C2A pending-pair rows for one DP request slot."""
        world = self.plan.buffers[0].shape[0]
        if type(partition) is not int or not 0 <= partition < world:
            raise ValueError("invalid DP partition")
        if type(slot) is not int or not 0 <= slot < self.plan.physical_request_slots:
            raise ValueError("invalid compressor state slot")
        row = self.state_reset[0]
        row_bytes = row.numel() * row.element_size()
        source = self.state_reset[partition]
        for index in range(self.source_counts["state_cache_pool"]):
            state = self.view("state_cache_pool", index)
            shard = state.shards[partition]
            self.worker.copy_to(
                shard.data_ptr - shard.byte_offset, source.data_ptr(), row_bytes,
                dst_offset=shard.byte_offset + slot * row_bytes,
                worker_id=partition,
            )

    def reset_request(self, owner, *, padding=False):
        """Clear private recurrent state; immutable prefix KV survives release.

        Reassigned KV pages are overwritten before their rows become visible.
        Even an unreferenced page may remain in the prefix-cache hash table.
        """
        if self.page_resets is None:
            raise ValueError("request reset requires pre-fork cache page buffers")
        partition = owner.partition
        if type(partition) is not int or not 0 <= partition < self.plan.buffers[0].shape[0]:
            raise ValueError("invalid DP partition")
        if (type(owner.slot) is not int or
                (padding and owner.slot != self.plan.request_slots) or
                (not padding and not 0 <= owner.slot < self.plan.request_slots)):
            raise ValueError("request state slot is outside its cache family")
        if not padding:
            self.reset_state_slot(partition, owner.slot)
            return
        if set(owner.pages) != set(self.plan.group_sources):
            raise ValueError("request page families disagree with the cache plan")
        fields = {
            "window": ("window_cache_pool",),
            "compressed": ("compressed_cache_pool",),
            "index": ("index_cache_pool", "index_cache_scale_pool"),
        }
        specs = {spec.name: spec for spec in self.plan.buffers}
        for group, pages in owner.pages.items():
            limit = self.plan.physical_group_blocks[group] if padding else self.plan.group_blocks[group]
            if any(type(page) is not int or not 0 <= page < limit
                   for page in pages):
                raise ValueError("request page is outside its cache family")
            if padding and tuple(pages) != (self.plan.group_blocks[group],):
                raise ValueError("padding must use the dedicated cache page")
            for family, sources in self.plan.group_sources[group].items():
                for name in fields[family]:
                    spec = specs[name]
                    zero = self.page_resets[name]
                    page_bytes = zero[0].numel() * zero.element_size()
                    for source in sources:
                        target = self.view(name, source)
                        shard = target.shards[partition]
                        source_page_bytes = math.prod(target.shape[2:]) * zero.element_size()
                        for page in pages:
                            for offset in range(0, source_page_bytes, page_bytes):
                                self.worker.copy_to(
                                    shard.data_ptr - shard.byte_offset, zero[partition].data_ptr(), page_bytes,
                                    dst_offset=shard.byte_offset + page * source_page_bytes + offset,
                                    worker_id=partition,
                                )
        self.reset_state_slot(partition, owner.slot)

    def reset_padding(self, partition):
        from types import SimpleNamespace

        owner = SimpleNamespace(
            partition=partition, slot=self.plan.request_slots,
            pages={name: (blocks,) for name, blocks in self.plan.group_blocks.items()},
        )
        self.reset_request(owner, padding=True)

    def full(self, name):
        return self._full[name]

    def prefill_full_views(self):
        """Borrow lib prefill's source/page axes from the decode flat pools."""
        from pypto.runtime import StackedDeviceTensor

        plan = self.plan
        family = plan.family_groups
        window_pages = plan.physical_group_blocks[family.window]
        compressed_pages = plan.physical_group_blocks[family.c2a]
        if compressed_pages != plan.physical_group_blocks[family.c1a]:
            raise ValueError("lib prefill requires equal C2A and C1A logical page extents")
        names = {
            "window_cache": "window_cache_pool",
            "compressed_cache": "compressed_cache_pool",
            "index_cache": "index_cache_pool",
            "index_scales": "index_cache_scale_pool",
            "state_cache": "state_cache_pool",
        }
        compressed_sources = self.source_counts["compressed_cache_pool"]
        if compressed_sources != 4 or self.source_counts["index_cache_pool"] < compressed_sources:
            raise ValueError("lib prefill requires four shared compressed/index KV sources")
        result = {}
        for target, source in names.items():
            base = self.full(source)
            if target == "state_cache":
                pages = plan.physical_request_slots
            elif target == "window_cache":
                pages = window_pages
            else:
                pages = compressed_pages
            sources = base.shape[1] // pages
            if base.shape[1] != sources * pages:
                raise ValueError(f"{source} cannot be viewed with lib prefill source/page axes")
            shape = (sources, pages, *base.shape[2:])
            shards = tuple(self.worker.view_tensor(shard, shape, byte_offset=0, worker_id=rank)
                           for rank, shard in enumerate(base.shards))
            result[target] = StackedDeviceTensor(shards, (base.shape[0], *shape), base.worker_ids)
        return result

    def close(self):
        for tensor in reversed(tuple(self._full.values())):
            self.worker.free_stacked_tensor(tensor)
        self._full.clear()
        self.tensors.clear()
