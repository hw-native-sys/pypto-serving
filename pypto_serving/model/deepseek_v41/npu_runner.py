# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 npu runner."""

from __future__ import annotations

import ast
import ctypes
import importlib
import inspect
import json
import logging
import math
import os
import queue
import subprocess
import sys
import time
import zlib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Condition, Event, RLock, Thread
from types import MappingProxyType
from typing import Callable

import torch
from pypto.runtime import StackedDeviceTensor

from pypto_serving.tools.profile import profile_span

from pypto_serving.config.types import DecodeResult, ExecutorFatalError, KVCacheGroupSpec, PrefillResult, SamplingParams
from pypto_serving.model.common.runner.buffer_set import alloc_device_buffer

from .task_args import (
    ForwardStep,
    RequestLedger,
    RequestSlice,
    V41CacheGroups,
    build_cache_groups,
    plan_decoder_replay_batch,
    validate_cache_groups,
)
from .engram import EngramWindowSources, HostEngram
from .dspark_resources import (
    DSPARK_DRAFT_LAYERS,
    DSPARK_ENGRAM_HISTORY,
    DSPARK_MAIN_HIDDEN_SIZE,
    DSPARK_MAX_BATCH_PER_DP,
    DSPARK_WINDOW,
)
from .dspark_runtime import (
    DECODE_STAGE_ORDER,
    DSPARK_ROWS_PER_REQUEST,
    DSPARK_SPECULATIVE_TOKENS,
    DSparkDecodeDispatch,
    DSparkLoweredInputs,
    DSparkLoweringProvider,
    V41DSparkRuntime,
)
from .weight_loader import (
    _PACKED_QKV_FIELDS,
    _UNPACKED_QKV_FIELDS,
    DecodeWeightBank,
    DecodeWeightLayout,
    LayerPlan,
    RankPlacement,
    ResidentFullDecodeWeights,
    V41ExecutionPlan,
    V41WeightLoader,
    iter_decode_weight_slices,
    load_prepacked_bank,
    peak_rss_bytes,
    plan_layers,
)
from .weight_spec import pack_mx_scale


MAX_PREFILL_TOKENS_PER_DP = 4096


# cache_resources
_CACHE_GEOMETRY = {
    "BLOCK_SIZE": 128,
    "C2A_STORAGE_ROWS": 64,
    "C1A_STORAGE_ROWS": 128,
    "COMPRESSED_POOL_UNIT_ROWS": 64,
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


def cache_bytes_per_rank(plan: DecodeCachePlan) -> int:
    """Count the physical pool, including pages hidden from the scheduler."""
    return sum(torch.Size(spec.shape[1:]).numel() * torch.empty((), dtype=spec.dtype).element_size()
               for spec in plan.buffers)


def make_post_resident_cache_planner(layers, groups, *, max_seq_len, abi,
                                     utilization, max_request_slots,
                                     reserved_bytes_per_rank, requested_pages=None):
    """Build a V4-style post-resident cache planner for one persistent worker.

    The caller must charge every layer scratch allocation that follows cache
    allocation in ``reserved_bytes_per_rank``. Group capacities remain unset
    until the worker reports HBM; the scheduler sees only non-padding pages.
    """
    if (not isinstance(utilization, (float, int)) or not 0 < utilization <= 1
            or type(max_request_slots) is not int or max_request_slots <= 0
            or type(reserved_bytes_per_rank) is not int or reserved_bytes_per_rank <= 0
            or requested_pages is not None and (type(requested_pages) is not int or requested_pages <= 0)):
        raise ValueError("invalid post-resident cache budget")
    if any(group.num_blocks is not None for group in groups):
        raise ValueError("dynamic cache groups must not fix scheduler block counts")
    window_pages = groups[0].max_blocks_per_seq

    def plan_for_slots(slots):
        return plan_decode_cache_pools(
            layers, groups, max_seq_len=max_seq_len,
            primary_num_blocks=slots * window_pages,
            request_slots=slots, abi=abi)

    one, two = plan_for_slots(1), plan_for_slots(2)
    one_bytes, two_bytes = cache_bytes_per_rank(one), cache_bytes_per_rank(two)
    slot_bytes = two_bytes - one_bytes
    fixed_bytes = one_bytes - slot_bytes
    if slot_bytes <= 0 or fixed_bytes <= 0:
        raise ValueError("cache shape does not scale linearly with request slots")

    def choose(worker):
        budgets = []
        for rank in range(one.buffers[0].shape[0]):
            free_bytes, total_bytes = worker.device_memory_info(rank)
            if not 0 <= free_bytes <= total_bytes:
                raise ValueError("device memory report is inconsistent")
            used_bytes = total_bytes - free_bytes
            budgets.append(int(total_bytes * utilization) - used_bytes - reserved_bytes_per_rank)
        available = min(budgets)
        if available < fixed_bytes + slot_bytes:
            raise MemoryError("post-resident HBM cannot hold one V4.1 cache request slot")
        slots = min(max_request_slots, (available - fixed_bytes) // slot_bytes)
        if requested_pages is not None:
            slots = min(slots, requested_pages // window_pages)
        if slots < 1:
            raise MemoryError("configured cache pages cannot hold one V4.1 request slot")
        return slots, plan_for_slots

    return choose


def allocate_cache_with_retry(worker, requested_slots, plan_for_slots, state_reset, page_resets):
    """Release every cache family before retrying a smaller shared slot count."""
    if type(requested_slots) is not int or requested_slots <= 0:
        raise ValueError("requested cache slots must be positive")
    slots = requested_slots
    while True:
        try:
            return DecodeCachePools(worker, plan_for_slots(slots), state_reset, page_resets)
        except (MemoryError, RuntimeError) as exc:
            if slots == 1:
                raise RuntimeError("V4.1 cache allocation failed at the one-slot minimum") from exc
            slots = max(slots // 2, 1)


def plan_decode_cache_pools(layers, groups, *, max_seq_len, primary_num_blocks,
                            request_slots, abi, max_prefill_tokens=MAX_PREFILL_TOKENS_PER_DP) -> DecodeCachePlan:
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
    group_blocks = {}
    for group in groups:
        blocks = slots * group.max_blocks_per_seq
        if group.num_blocks is not None and group.num_blocks != blocks:
            raise ValueError(f"{group.name} cache capacity conflicts with the scheduler")
        group_blocks[group.name] = blocks
    physical_group_blocks = {name: blocks + 1 for name, blocks in group_blocks.items()}
    if type(max_prefill_tokens) is not int or not 0 < max_prefill_tokens <= MAX_PREFILL_TOKENS_PER_DP:
        raise ValueError("invalid prefill scratch capacity")

    kv_sources = sum(layer.kv_source == layer.layer_id for layer in layers)
    c2a_sources = sum(layer.mode == "c2a_full" for layer in layers)
    index_sources = sum(layer.index_source == layer.layer_id for layer in layers)
    if (abi.N_LAYERS, abi.KV_SOURCE_COUNT, abi.C2A_SOURCE_COUNT,
            abi.INDEX_SOURCE_COUNT, abi.BLOCK_SIZE) != (
                len(layers), kv_sources, c2a_sources, index_sources, 128):
        raise ValueError("decode cache source axes disagree with the layer schedule")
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


class DecodeCachePools:
    """Own cache handles; the caller must wait for all launches before close."""

    def __init__(self, worker, plan: DecodeCachePlan, state_reset: torch.Tensor,
                 page_resets: dict[str, torch.Tensor] | None = None):
        state_spec = next(spec for spec in plan.buffers if spec.name == "state_cache_pool")
        if (not isinstance(state_reset, torch.Tensor) or state_reset.device.type != "cpu"
                or state_reset.dtype != torch.float32 or not state_reset.is_shared()
                or not state_reset.is_contiguous()
                or tuple(state_reset.shape) != (state_spec.shape[0], *state_spec.shape[2:])
                or not bool((state_reset == 0).all())):
            raise ValueError("state reset rows must be shared zero FP32 buffers created before worker startup")
        self.worker = worker
        self.plan = plan
        self.state_reset = state_reset
        self.page_resets = page_resets
        if page_resets is not None:
            expected = {spec.name for spec in plan.buffers if spec.name != "state_cache_pool"}
            if set(page_resets) != expected:
                raise ValueError("cache page reset buffers must cover every cache field")
            for spec in plan.buffers:
                if spec.name == "state_cache_pool":
                    continue
                value = page_resets[spec.name]
                if (not isinstance(value, torch.Tensor) or not value.is_shared()
                        or not value.is_contiguous() or value.dtype != spec.dtype
                        or tuple(value.shape) != (spec.shape[0], *spec.shape[2:])):
                    raise ValueError(f"invalid pre-fork reset page for {spec.name}")
        self.tensors = {}
        self.source_counts = {}
        try:
            for spec in plan.buffers:
                shapes = plan.source_shapes(spec.name)
                if sum(math.prod(shape) for shape in shapes) != math.prod(spec.shape[1:]):
                    raise ValueError("cache source geometry disagrees with the resident pool")
                self.source_counts[spec.name] = len(shapes)
                for source, shape in enumerate(shapes):
                    self.tensors[spec.name, source] = alloc_device_buffer(
                        worker, (spec.shape[0], *shape), spec.dtype, stacked=True)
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

    def prefill_views(self, layer, *, kv_sources, index_sources, c2a_sources):
        """Resolve a layer's physical producer pools for its lib prefill entry."""
        result = {
            "window_cache": self.view("window_cache_pool", layer.layer_id),
        }
        if layer.mode == "swa":
            return result
        kv_slot = kv_sources.index(layer.kv_source)
        if layer.index_source not in index_sources:
            raise ValueError("layer index query source is missing")
        for name in ("compressed_cache", "index_cache", "index_cache_scale"):
            result[name] = self.view(name + "_pool", kv_slot)
        if layer.mode == "c2a_full":
            result["state_cache"] = self.view("state_cache_pool", c2a_sources.index(layer.layer_id))
        return result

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

    def close(self):
        for tensor in reversed(tuple(self.tensors.values())):
            self.worker.free_stacked_tensor(tensor)
        self.tensors.clear()


class DecodeFullCachePools(DecodeCachePools):
    """One packed pool per field, with source views shared by prefill."""

    def __init__(self, worker, plan, state_reset, page_resets):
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
                base = alloc_device_buffer(worker, spec.shape, spec.dtype, stacked=True)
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


# composite
class MissingCompositeInterface(NotImplementedError):
    """The selected lib revision cannot execute the requested serving segment."""


@dataclass(frozen=True)
class BuildOptions:
    """Worker-selected compilation settings passed unchanged to the adapter."""
    platform: str = "a5"
    pypto_build_dir: str | None = None


@dataclass(frozen=True)
class LayerState:
    """Opaque device state carried between composites, never converted on host."""
    residual: object
    pre_mix: object
    layout: str = "tp_replicated"


@dataclass(frozen=True)
class CompositeBindings:
    """Explicit adapter seam for a verified lib revision.

    Entries consume (LayerPlan, LayerState, step, resources, weights) and return
    LayerState. initialize consumes (embeddings, step, resources); output consumes
    (state, step, resources) and returns host logits or a sampled result in request order.
    The adapter owns device uploads and lib ABI binding. Serving never expands
    packed FP4 or calls the sub-operators of a complete layer.
    allocate consumes (plan, device_ids, runtime, BuildOptions), including the
    worker's build directory, and returns (resources,
    num_pages). It also prepares global weights needed by initialize/output.

    No default implementation fabricates results. A supplied adapter must handle
    all DP partitions collectively, including empty partitions, and retain input
    objects until wait() completes. reset_request must clear private recurrent state before reuse and preserve
    immutable cached KV pages after request release.
    """
    revision: str
    entries: Mapping[tuple[str, str], Callable]
    initialize: Callable
    output: Callable
    allocate: Callable
    prepare_weights: Callable
    reset_request: Callable
    wait: Callable
    close: Callable
    cache_groups: tuple = ()
    segment_topology: SegmentTopology | None = None
    input_layout: str = "tp_replicated"
    output_layout: str = "tp_replicated"
    decode_backbone: Callable | None = None
    prefill_backbone: Callable | None = None

    def require(self, layers: tuple[LayerPlan, ...], placement: RankPlacement) -> None:
        if not self.revision:
            raise ValueError("composite bindings must identify the validated lib revision")
        phases = tuple(phase for phase, backbone in (
            ("prefill", self.prefill_backbone), ("decode", self.decode_backbone),
        ) if not callable(backbone))
        missing = sorted({f"{phase}/{layer.mode}" for phase in phases
                          for layer in layers if not callable(self.entries.get((phase, layer.mode)))})
        if missing:
            raise MissingCompositeInterface("missing complete layer composites: " + ", ".join(missing))
        for name in ("initialize", "output", "allocate", "prepare_weights", "reset_request", "wait", "close"):
            if not callable(getattr(self, name)):
                raise MissingCompositeInterface(f"missing composite resource/output operation: {name}")
        if self.input_layout not in ("tp_replicated", "tp_local_token") or self.output_layout != self.input_layout:
            raise MissingCompositeInterface("layer entries must preserve their declared residual/pre_mix layout")
        if (placement.tp_size != 1 or placement.dp_size not in (4, 8)
                or placement.ep_size != placement.dp_size):
            raise ValueError("V4.1 serving requires TP1 with matching DP/EP size 4 or 8")


def load_composite_bindings(
    model_dir=None,
    max_seq_len=None,
    tokenizer=None,
    *,
    dp_size=None,
    lm_head_tp=None,
    dspark_lowering_provider=None,
    request_slots=1,
) -> CompositeBindings:
    """Resolve the model-specific contract without opening a device."""
    if model_dir is None or max_seq_len is None:
        raise ValueError("V4.1 composite bindings require a model directory and context length")
    return make_production_bindings(
        model_dir,
        max_seq_len,
        tokenizer=tokenizer,
        dp_size=dp_size,
        lm_head_tp=lm_head_tp,
        dspark_lowering_provider=dspark_lowering_provider,
        request_slots=request_slots,
    )


# decode_padding
def pad_single_decode(step: ForwardStep, embeddings: torch.Tensor, cache_plan):
    """Fill idle DP ranks for the collective; the ledger retains the original step."""
    if not isinstance(step, ForwardStep) or step.phase != "decode":
        raise ValueError("decode padding requires a decode ForwardStep")
    if (not isinstance(embeddings, torch.Tensor) or embeddings.device.type != "cpu"
            or embeddings.dtype != torch.bfloat16 or embeddings.ndim != 2
            or embeddings.shape[0] != len(step.token_ids)):
        raise ValueError("decode padding requires one packed BF16 embedding per token")
    dp_size = cache_plan.buffers[0].shape[0]
    counts = tuple(sum(len(request.token_ids) for request in step.requests
                       if request.partition == partition) for partition in range(dp_size))
    idle_partitions = tuple(partition for partition, count in enumerate(counts) if count == 0)
    if not idle_partitions:
        return step, embeddings, ()
    if (len(cache_plan.group_blocks) != 3 or
            set(cache_plan.group_blocks) != set(cache_plan.group_sources) or
            any(cache_plan.physical_group_blocks.get(group, 0) <= blocks
                for group, blocks in cache_plan.group_blocks.items()) or
            cache_plan.physical_request_slots <= cache_plan.request_slots):
        raise ValueError("decode filler requires all three reserved cache families")
    fillers = []
    existing_ids = {request.request_id for request in step.requests}
    for partition in idle_partitions:
        name = f"__v41_decode_padding_{partition}__"
        while name in existing_ids:
            name += "_"
        existing_ids.add(name)
        fillers.append(RequestSlice(
            request_id=name, partition=partition, state_slot=cache_plan.request_slots,
            start=0, token_ids=(step.requests[0].token_ids[0],), prompt_length=1,
            pages=MappingProxyType({group: (blocks,) for group, blocks in cache_plan.group_blocks.items()}),
        ))
    padded = ForwardStep(step.phase, (*step.requests, *fillers), step.epoch)
    filler_embeddings = embeddings[:1].expand(len(fillers), -1)
    return padded, torch.cat((embeddings, filler_embeddings), dim=0), idle_partitions


# input_preparation
def lookup_token_embeddings(
    loaders: Sequence[V41WeightLoader],
    token_ids: torch.Tensor,
    *,
    max_prepare_bytes: int = 256 << 20,
    max_rows_per_read: int = 64,
) -> torch.Tensor:
    """Return owned CPU BF16 rows with shape ``(*token_ids.shape, hidden_size)``.

    Supply one complete set of TP vocabulary shards from the same checkpoint,
    in any order. DP groups share this checkpoint table; token order and all
    leading dimensions are preserved, without duplicating rows for TP ranks.
    IDs must be CPU int32/int64 with at least one dimension. Empty inputs are
    allowed, but padding sentinels such as -1 are not vocabulary indices.

    Repeated IDs are read once. Adjacent unique rows in the same TP shard are
    read together, with at most max_rows_per_read rows per load_rows call.
    max_prepare_bytes bounds conservative preparation tensor storage, including
    the result, unique rows, indexing scratch and a read buffer; the loader's
    separate max_load_bytes still bounds its own read/conversion operation.
    Neither budget represents total process memory or previously returned data.
    """
    for value, name in ((max_prepare_bytes, "max_prepare_bytes"),
                        (max_rows_per_read, "max_rows_per_read")):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    shards = tuple(loaders)
    if not shards or any(not isinstance(loader, V41WeightLoader) for loader in shards):
        raise ValueError("embedding lookup requires V41WeightLoader TP shards")
    first = shards[0]
    if len(shards) != first.tp_size or {loader.tp_rank for loader in shards} != set(range(first.tp_size)):
        raise ValueError("embedding lookup requires exactly one loader per TP shard")
    if any(loader.model_dir != first.model_dir or loader.config != first.config
           or loader.tp_size != first.tp_size or loader.ep_size != first.ep_size for loader in shards):
        raise ValueError("embedding TP shards must use the same checkpoint and parallel sizes")
    if not isinstance(token_ids, torch.Tensor) or token_ids.layout != torch.strided:
        raise ValueError("token_ids must be a strided CPU tensor")
    if token_ids.device.type != "cpu" or token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("token_ids must be a CPU int32/int64 tensor")
    if token_ids.ndim == 0:
        raise ValueError("token_ids must have at least one dimension")

    hidden = first.config.hidden_size
    count = token_ids.numel()
    if count == 0:
        return torch.empty((*token_ids.shape, hidden), dtype=torch.bfloat16)
    # Bound allocations before flattening or sorting. Worst case every ID is
    # unique; count*128 allows conservative int64 indexing/sorting scratch.
    row_bytes = hidden * 2
    estimate = (2 * count + min(count, max_rows_per_read)) * row_bytes + count * 128
    if estimate > max_prepare_bytes:
        raise ValueError(
            f"embedding preparation requires estimated {estimate} bytes; budget={max_prepare_bytes}"
        )
    if bool(((token_ids < 0) | (token_ids >= first.config.vocab_size)).any()):
        raise ValueError("token_ids must be inside the checkpoint vocabulary")

    flat = token_ids.reshape(-1).to(torch.int64)
    unique, inverse = torch.unique(flat, sorted=True, return_inverse=True)
    unique_rows = torch.empty((unique.numel(), hidden), dtype=torch.bfloat16)
    by_rank = {loader.tp_rank: loader for loader in shards}
    shard_size = first.config.vocab_size // first.tp_size
    start = 0
    while start < unique.numel():
        token = int(unique[start])
        rank, local_row = divmod(token, shard_size)
        stop = start + 1
        limit = min(unique.numel(), start + max_rows_per_read, start + shard_size - local_row)
        while stop < limit and int(unique[stop]) == token + stop - start:
            stop += 1
        bundle = by_rank[rank].load_rows("embed.weight", local_row, local_row + stop - start)
        unique_rows[start:stop].copy_(bundle.weight)
        del bundle
        start = stop
    return unique_rows.index_select(0, inverse).reshape(*token_ids.shape, hidden)


# metadata
_MAX_REQUESTS_PER_DP = DSPARK_MAX_BATCH_PER_DP


def _validate_dp_capacity(partitions, token_counts, *, phase, dp_size):
    requests = [0] * dp_size
    tokens = [0] * dp_size
    for partition, count in zip(partitions, token_counts):
        if type(partition) is not int or not 0 <= partition < dp_size:
            raise ValueError(f"requests require an explicit DP cache partition in [0, {dp_size})")
        requests[partition] += 1
        tokens[partition] += count
    if any(count > _MAX_REQUESTS_PER_DP for count in requests):
        raise ValueError(f"V4.1 decode capacity is {_MAX_REQUESTS_PER_DP} requests per DP partition")
    if phase == "prefill" and any(count > MAX_PREFILL_TOKENS_PER_DP for count in tokens):
        raise ValueError("V4.1 lib supports at most 4096 prefill tokens per DP partition")


def validate_page_tables(rows, partitions, ends, groups, *, defer_ownership=False):
    """Copy private full-history page tables and reject active request aliases.

    Physical IDs are local to each DP partition. Without an explicit num_blocks
    the device allocator must check its actual capacity before launching work.
    Rolling groups require a position-to-ring-slot ABI and are not guessed here.
    """
    if not groups or any(not isinstance(group, KVCacheGroupSpec) for group in groups):
        raise MissingCompositeInterface("V4.1 requires explicit grouped cache specifications")
    if len({group.name for group in groups}) != len(groups):
        raise ValueError("cache group names must be unique")
    dp_size = groups[0].num_partitions
    if any(group.num_partitions != dp_size for group in groups):
        raise ValueError("V4.1 cache groups require the same DP partition count")
    if len(rows) != len(partitions) or len(rows) != len(ends):
        raise ValueError("page tables, partitions and request extents must have matching rows")
    required = {group.name for group in groups}
    owners, result = set(), []
    for pages, partition, end in zip(rows, partitions, ends):
        if type(partition) is not int or not 0 <= partition < dp_size:
            raise ValueError(f"requests require an explicit DP cache partition in [0, {dp_size})")
        if type(end) is not int or end <= 0:
            raise ValueError("cache request extent must be a positive integer")
        if not isinstance(pages, Mapping) or set(pages) != required:
            raise ValueError("request page tables must match the declared cache groups")
        copied = {}
        for group in groups:
            ids = pages[group.name]
            if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
                raise ValueError("a cache page table must be a sequence of physical IDs")
            ids = tuple(ids)
            if any(type(page) is not int or page < 0 for page in ids):
                raise ValueError("physical page IDs must be nonnegative integers")
            if group.num_blocks is not None and any(page >= group.num_blocks for page in ids):
                raise ValueError("physical page ID exceeds the configured cache pool")
            required_pages = math.ceil(end / group.spec.token_capacity)
            if group.sliding_window is not None:
                required_pages = min(required_pages, group.max_blocks_per_seq)
            if not required_pages <= len(ids) <= group.max_blocks_per_seq:
                raise ValueError("cache page table does not cover the request extent within its capacity")
            if len(set(ids)) != len(ids):
                raise ValueError("a full-history request must not alias its own cache pages")
            addresses = {(partition, group.name, page) for page in ids}
            if not defer_ownership and owners.intersection(addresses):
                raise ValueError("active requests must not share writable cache pages")
            owners.update(addresses)
            copied[group.name] = ids
        result.append(copied)
    return tuple(result)


def prefill_requests(batch, config, runtime, groups):
    """Build RequestLedger.begin_prefill items from the shared packed batch.

    seq_lens is the end of the current chunk; prompt_lens is the original total
    prompt length. Confusing them would mark the first chunk as terminal and
    prevent subsequent chunks from continuing their persistent state.
    """
    count = len(batch.request_ids)
    if not count or count > runtime.max_batch_size:
        raise ValueError("prefill request count exceeds the configured batch capacity")
    if any(not isinstance(key, str) or not key for key in batch.request_ids):
        raise ValueError("request IDs must be nonempty strings")
    if len(set(batch.request_ids)) != count:
        raise ValueError("prefill requests must have distinct IDs")
    for name in ("chunk_lens", "chunk_offsets", "chunk_starts", "seq_lens", "prompt_lens",
                 "block_ids_by_group", "read_block_ids_by_group", "cache_partitions"):
        if len(getattr(batch, name)) != count:
            raise ValueError(f"prefill {name} must contain one entry per request")
    tokens = batch.token_ids
    if not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu" or tokens.ndim != 1:
        raise ValueError("prefill token IDs must be a flat CPU tensor")
    if tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("prefill token IDs must use int32 or int64")
    if tokens.numel() > runtime.max_num_batched_tokens:
        raise ValueError("prefill tokens exceed the configured dispatch capacity")
    token_ids = tokens.tolist()
    if any(not 0 <= token < config.vocab_size for token in token_ids):
        raise ValueError("prefill token ID is outside the vocabulary")

    cursor, chunks = 0, []
    for size, offset, start, end, prompt in zip(
        batch.chunk_lens, batch.chunk_offsets, batch.chunk_starts, batch.seq_lens, batch.prompt_lens,
    ):
        if any(type(value) is not int for value in (size, offset, start, end, prompt)):
            raise ValueError("prefill offsets and lengths must be integers")
        if size <= 0 or offset != cursor or offset + size > len(token_ids):
            raise ValueError("prefill chunks must cover consecutive packed token spans")
        if not 0 <= start < end == start + size <= prompt <= min(
            runtime.max_seq_len, config.max_position_embeddings,
        ):
            raise ValueError("prefill chunk extent or total prompt length is invalid")
        if runtime.max_prefill_tokens_per_request is not None and size > runtime.max_prefill_tokens_per_request:
            raise ValueError("prefill chunk exceeds the per-request capacity")
        chunks.append(tuple(token_ids[offset:offset + size]))
        cursor += size
    if cursor != len(token_ids):
        raise ValueError("prefill chunk spans leave unclaimed packed tokens")
    _validate_dp_capacity(batch.cache_partitions, batch.chunk_lens, phase="prefill",
                          dp_size=groups[0].num_partitions)
    pages = validate_page_tables(
        batch.block_ids_by_group, batch.cache_partitions, batch.seq_lens, groups, defer_ownership=True,
    )
    return [
        (key, partition, start, chunk, prompt, table, read_pages)
        for key, partition, start, chunk, prompt, table, read_pages in zip(
            batch.request_ids, batch.cache_partitions, batch.chunk_starts, chunks, batch.prompt_lens, pages,
            batch.read_block_ids_by_group,
        )
    ]


def decode_requests(batch, config, runtime, groups):
    """Decode consumes exactly one supplied token per request; no padding rows."""
    count = len(batch.request_ids)
    if not count or count > min(runtime.max_batch_size, runtime.max_num_batched_tokens):
        raise ValueError("decode request count exceeds the configured batch capacity")
    if len(set(batch.request_ids)) != count or any(not isinstance(k, str) or not k for k in batch.request_ids):
        raise ValueError("decode requires distinct nonempty request IDs")
    tokens, lengths = batch.token_ids, batch.seq_lens
    for value in (tokens, lengths):
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype not in (
            torch.int32, torch.int64,
        ):
            raise ValueError("decode tokens and lengths must be CPU integer tensors")
    if tuple(tokens.shape) not in ((count,), (count, 1)) or tuple(lengths.shape) != (count,):
        raise ValueError("decode requires one token and one sequence length per request")
    ids, ends = tokens.reshape(-1).tolist(), lengths.tolist()
    if any(not 0 <= token < config.vocab_size for token in ids):
        raise ValueError("decode token ID is outside the vocabulary")
    if any(not 1 <= end <= min(runtime.max_seq_len, config.max_position_embeddings) for end in ends):
        raise ValueError("decode sequence length exceeds model capacity")
    if len(batch.cache_partitions) != count or len(batch.block_ids_by_group) != count:
        raise ValueError("decode requires one partition and grouped page table per request")
    _validate_dp_capacity(batch.cache_partitions, (1 for _ in range(count)), phase="decode",
                          dp_size=groups[0].num_partitions)
    pages = validate_page_tables(batch.block_ids_by_group, batch.cache_partitions, ends, groups,
                                 defer_ownership=True)
    return [(key, partition, end - 1, token, table)
            for key, partition, end, token, table in zip(
                batch.request_ids, batch.cache_partitions, ends, ids, pages)]


_SUPPORTED_LM_HEAD_TP_SIZES = (1, 2, 4, 8)


def _resolve_lm_head_tp(dp_size: int, lm_head_tp: int | None = None, *, world: int | None = None) -> int:
    """Resolve and validate V4.1 LM-head TP, defaulting to DP size."""
    if lm_head_tp is None:
        env_value = os.environ.get("PYPTO_DSV41_LM_HEAD_TP")
        if env_value not in (None, ""):
            try:
                lm_head_tp = int(env_value)
            except ValueError as exc:
                raise ValueError(
                    f"PYPTO_DSV41_LM_HEAD_TP must be one of {_SUPPORTED_LM_HEAD_TP_SIZES}"
                ) from exc
        else:
            lm_head_tp = dp_size
    target_world = dp_size if world is None else world
    if (type(lm_head_tp) is not int
            or lm_head_tp not in _SUPPORTED_LM_HEAD_TP_SIZES
            or target_world % lm_head_tp):
        raise ValueError(
            f"V4.1 LM-head TP must be in {_SUPPORTED_LM_HEAD_TP_SIZES} and divide world size "
            f"{target_world}, got {lm_head_tp}"
        )
    return lm_head_tp


@dataclass(frozen=True)
class SegmentTopology:
    tp: int = 1
    dp: int = 8
    local_capacity: int = 16
    lm_head_tp: int | None = None

    @classmethod
    def for_prefill(cls, *, dp: int, max_tokens: int, lm_head_tp: int | None = None):
        """Keep prefill rows independent of the fixed decode ABI."""
        if type(max_tokens) is not int or not 0 < max_tokens <= MAX_PREFILL_TOKENS_PER_DP:
            raise ValueError("V4.1 prefill capacity must be between 1 and 4096 tokens")
        # Shared MoE kernels retain decode's extent even for a smaller token budget.
        return cls(
            tp=1,
            dp=dp,
            local_capacity=max(
                cls.for_decode(dp=dp, lm_head_tp=lm_head_tp).local_capacity,
                (max_tokens + 15) // 16 * 16,
            ),
            lm_head_tp=lm_head_tp,
        )

    @classmethod
    def for_decode(cls, *, tp: int = 1, dp: int = 8, lm_head_tp: int | None = None):
        """Match the selected lib's six-row decode extent."""
        if type(tp) is not int or tp not in (1, 2, 4, 8):
            raise ValueError("unsupported decode TP size")
        decode_tokens = DSPARK_MAX_BATCH_PER_DP * DSPARK_ROWS_PER_REQUEST
        row_tile = 16
        local_rows = (decode_tokens + tp - 1) // tp
        return cls(
            tp=tp,
            dp=dp,
            local_capacity=(local_rows + row_tile - 1) // row_tile * row_tile,
            lm_head_tp=lm_head_tp,
        )

    def __post_init__(self):
        if self.tp not in (1, 2, 4, 8) or type(self.tp) is not int:
            raise ValueError("unsupported TP size")
        if type(self.dp) is not int or self.dp <= 0 or self.world not in (2, 4, 8):
            raise ValueError("TP * DP must be a supported EP size")
        if type(self.local_capacity) is not int or self.local_capacity <= 0:
            raise ValueError("local capacity must be positive")
        resolved_lm_head_tp = self.dp if self.lm_head_tp is None else self.lm_head_tp
        if (type(resolved_lm_head_tp) is not int
                or resolved_lm_head_tp not in _SUPPORTED_LM_HEAD_TP_SIZES
                or self.world % resolved_lm_head_tp):
            raise ValueError(
                f"V4.1 LM-head TP must be in {_SUPPORTED_LM_HEAD_TP_SIZES} and divide world size "
                f"{self.world}, got {resolved_lm_head_tp}"
            )
        object.__setattr__(self, "lm_head_tp", resolved_lm_head_tp)

    @property
    def world(self):
        return self.tp * self.dp

    @property
    def capacity(self):
        return self.tp * self.local_capacity

    def counts(self, group_counts):
        """Contiguous SP slabs; padded/empty ranks still participate in collectives."""
        if len(group_counts) != self.dp or any(
            type(n) is not int or not 0 <= n <= self.capacity for n in group_counts
        ):
            raise ValueError("one bounded active-token count is required per DP group")
        attention = tuple(n for n in group_counts for _ in range(self.tp))
        local = tuple(max(0, min(self.local_capacity, n - r * self.local_capacity))
                      for n in group_counts for r in range(self.tp))
        return attention, local


def load_segment_modules(lib_root, topology):
    """Use V4's explicit lib path and import-time topology, in a model worker.

    Never reload an already imported model with another topology/revision.
    Lib currently captures dimensions from argv when modules are imported.
    """
    root = Path(lib_root).resolve()
    package = "models.deepseek_v4_1_flash"
    expected = root / "models/deepseek_v4_1_flash/config.py"
    existing = None
    for name in ("config", package + ".config"):
        module = sys.modules.get(name)
        if module is not None:
            if Path(module.__file__).resolve() != expected or existing not in (None, module):
                raise RuntimeError("V41 lib from another checkout is already imported; use a fresh worker")
            existing = module
    old_argv = sys.argv[:]
    try:
        # The lib's model modules import sibling files by their top-level names.
        for path in (root, root / "models/deepseek_v4_1_flash"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        sys.argv = [old_argv[0], "--cp", "1", "--lm-head-tp", str(topology.lm_head_tp),
                    "--ep", str(topology.world)]
        config = existing or importlib.import_module("config")
        if Path(config.__file__).resolve() != expected:
            raise RuntimeError("import resolved to a different lib checkout")
        # Lib siblings import `config`; package imports must use that same
        # object. Prefill and Decode freeze their own, different MoE extents.
        sys.modules["config"] = sys.modules[package + ".config"] = config
        if (config.CP_SIZE, config.LM_HEAD_TP_SIZE, config.EP_SIZE, config.DP_SIZE) != (
            1, topology.lm_head_tp, topology.world, topology.dp
        ):
            raise ValueError("lib CP/LM-head/EP/DP topology disagrees with the serving topology")
        selected_batch = DSPARK_MAX_BATCH_PER_DP
        configured_batch = getattr(config, "_serving_decode_batch", None)
        if configured_batch is not None and configured_batch != selected_batch:
            raise RuntimeError("V4.1 decode capacity changed after import; use a fresh worker")
        if configured_batch is None and selected_batch != 12:
            # Lib entries freeze these shared dimensions when imported.
            if any(
                    Path(module.__file__).resolve().parent == expected.parent
                    for module in tuple(sys.modules.values())
                    if module is not config and getattr(module, "__file__", None)):
                raise RuntimeError("V4.1 decode entries are already imported; use a fresh worker")
            config.DECODE_BATCH = selected_batch
            config.DECODE_MAX_TOKENS = selected_batch * DSPARK_ROWS_PER_REQUEST
            config.set_moe_tokens((config.DECODE_MAX_TOKENS + 15) // 16 * 16)
            config.DECODE_INPUT_MAX_TOKENS = max(config.DECODE_MAX_TOKENS, config.MOE_TOKENS)
            config._serving_decode_batch = selected_batch
        if (root / "models/deepseek_v4_1_flash/engram.py").is_file():
            sys.argv.extend(("--engram-table-rows", str(max(config.FLASH.engram_num_embeddings))))
            importlib.import_module("engram")
        if not (root / "models/deepseek_v4_1_flash/moe.py").is_file():
            return None, None
        attention = importlib.import_module(package + ".prefill_swa")
        moe = importlib.import_module(package + ".moe")
        if moe.SKIP_SHARED_TEST or moe.SKIP_TRANSPORT_TEST:
            raise ValueError("cannot run serving with lib test-only MoE bypasses")
        return attention, moe
    finally:
        sys.argv = old_argv


def make_segment_worker(programs, run_config, inherited_host_tensors=(), *, window_sources=None):
    """Retain both programs' communication windows as in the V4 runner.

    Attention waits for (epoch - 1) * 2 before publishing the next phase.
    The runtime's default reset-on-reuse policy would erase that completion
    signal and stall the second layer. Each compiled program owns its windows.
    """
    from pypto.runtime import DistributedWorker

    class SegmentWorker(DistributedWorker):
        def _reset_persistent_domains(self, orch, domains, reset_buffers):
            # Preserve checkpoint-initialized host windows when resetting epochs.
            scratch = {name: domain for name, domain in domains.items() if not domain[0][-1]}
            super()._reset_persistent_domains(orch, scratch, reset_buffers)

    return SegmentWorker(
        [program.compiled for program in programs], config=run_config,
        persistent=True, reset_persistent_windows=False,
        inherited_host_tensors=inherited_host_tensors, window_sources=window_sources,
    )


# compressed_metadata
@dataclass(frozen=True)
class CompressedMetadata:
    position_ids: torch.Tensor
    request_ids: torch.Tensor
    query_start_loc: torch.Tensor
    compressed_lens: torch.Tensor
    compressed_slots: torch.Tensor
    compressed_rope_positions: torch.Tensor
    index_block_table: torch.Tensor
    state_block_table: torch.Tensor
    group_counts: tuple[int, ...]


def prepare_compressed_metadata(
    step: ForwardStep,
    topology: SegmentTopology,
    *,
    ratio: int,
    compressed_group: str,
    cache_pages: int,
    max_requests: int,
    state_blocks: int,
    max_prepare_bytes: int = 16 << 20,
) -> CompressedMetadata:
    """Lower full-history pages with joint KV/index physical page numbering.

    The resource allocator must use the same page IDs for compressed KV and
    index-key pools. C2A pages store 64 rows and C1A pages store 128. This does
    not select candidates/Top-K or materialize compressed attention indices.
    Those remain device outputs from the appropriate lib producer composite.

    Request IDs are local packed batch rows; state slots are stable ledger IDs.
    Replay rows before the shared prefix boundary retain normal reads and
    private state updates, but -1 write slots suppress both KV and index publication.
    Ratio-2 publishes only completed pairs, rotating them at the pair's first
    position. An odd-length chunk leaves its tail in the request's state block.
    The formulas match lib metadata.paged_slots/compressor_metadata at fbe92bfc.
    """
    with profile_span('v41.prepare_compressed_metadata', cat='v41.host', level='verbose'):
        if not isinstance(step, ForwardStep) or not isinstance(topology, SegmentTopology):
            raise ValueError("compressed metadata requires a ForwardStep and SegmentTopology")
        if type(ratio) is not int or ratio not in (1, 2):
            raise ValueError("compression ratio must be 1 or 2")
        storage_rows = 128 // ratio
        if (type(cache_pages) is not int or not 0 < cache_pages <= (2**31 - 1) // storage_rows
                or type(max_requests) is not int or max_requests <= 0
                or type(state_blocks) is not int or not 0 < state_blocks <= 2**31 - 1
                or type(max_prepare_bytes) is not int or max_prepare_bytes <= 0):
            raise ValueError("cache, request, state and allocation capacities must be positive and fit the ABI")
        if not isinstance(compressed_group, str) or not compressed_group:
            raise ValueError("compressed_group must identify a jointly numbered KV/index pool")
        if step.phase not in ("prefill", "decode"):
            raise ValueError("unsupported forward phase")
        groups = [[] for _ in range(topology.dp)]
        counts, owners, slots, names = [0] * topology.dp, {}, set(), set()
        columns = 1
        for request in step.requests:
            group, count = request.partition, len(request.token_ids)
            if (type(group) is not int or not 0 <= group < topology.dp or count <= 0
                    or type(request.start) is not int or not 0 <= request.start < request.end <= 2**31 - 1):
                raise ValueError("invalid compressed request partition or extent")
            if request.request_id in names:
                raise ValueError("duplicate request in forward step")
            names.add(request.request_id)
            if step.phase == "decode" and count != 1:
                raise ValueError("decode requires one token per request")
            if counts[group] + count > topology.capacity or len(groups[group]) >= max_requests:
                raise ValueError("compressed requests exceed token or request capacity")
            if type(request.state_slot) is not int or not 0 <= request.state_slot < state_blocks:
                raise ValueError("request state slot is outside the compressor pool")
            key = (group, request.state_slot)
            if ratio == 2 and key in slots:
                raise ValueError("requests must own distinct compressor state slots")
            slots.add(key)
            pages = request.pages.get(compressed_group)
            needed = (request.end // ratio + storage_rows - 1) // storage_rows
            if not isinstance(pages, (tuple, list)) or len(pages) < needed:
                raise ValueError("compressed pages must cover all completed history")
            for index, page in enumerate(pages):
                if type(page) is not int or not 0 <= page < cache_pages:
                    raise ValueError("compressed page is outside the joint KV/index pool")
                immutable = (index + 1) * 128 <= max(request.start, request.shared_prefix_tokens)
                previous = owners.get((group, page))
                if previous is not None and previous != (True, index):
                    raise ValueError("compressed requests may share only matching immutable prefix pages")
                if previous is not None and not immutable:
                    raise ValueError("compressed writable suffix pages must be private")
                owners[group, page] = (immutable, index)
            columns = max(columns, len(pages))
            groups[group].append((request, counts[group], tuple(pages)))
            counts[group] += count
        # Include DP scratch plus replicated TP outputs and conservative small work arrays.
        estimate = topology.dp * (topology.capacity * 40 + max_requests * (columns + 4) * 4) * (topology.tp + 1)
        if estimate > max_prepare_bytes:
            raise ValueError("compressed metadata exceeds its allocation budget")
        shape = (topology.dp, topology.capacity)
        positions = torch.zeros(shape, dtype=torch.int32)
        ids = torch.full(shape, -1, dtype=torch.int32)
        lens = torch.zeros(shape, dtype=torch.int32)
        writes = torch.full(shape, -1, dtype=torch.int64)
        rope = torch.full(shape, -1, dtype=torch.int32)
        starts = torch.zeros(topology.dp, max_requests + 1, dtype=torch.int32)
        tables = torch.full((topology.dp, max_requests, columns), -1, dtype=torch.int32)
        states = torch.full((topology.dp, max_requests, 1), -1, dtype=torch.int32)
        for group, requests in enumerate(groups):
            for batch_row, (request, offset, pages) in enumerate(requests):
                count = len(request.token_ids)
                section = slice(offset, offset + count)
                p = torch.arange(request.start, request.end, dtype=torch.int32)
                positions[group, section] = p
                ids[group, section] = batch_row
                lens[group, section] = (p + 1) // ratio
                if ratio == 2:
                    states[group, batch_row, 0] = request.state_slot
                if pages:
                    tables[group, batch_row, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
                starts[group, batch_row + 1:] = offset + count
                for local, position in enumerate(range(request.start, request.end)):
                    if (position + 1) % ratio == 0:
                        logical = position // ratio
                        if position >= request.shared_prefix_tokens:
                            writes[group, offset + local] = (
                                pages[logical // storage_rows] * storage_rows + logical % storage_rows)
                        rope[group, offset + local] = position + 1 - ratio
        def replicate(tensor):
            return tensor.repeat_interleave(topology.tp, dim=0)
        return CompressedMetadata(*(replicate(t) for t in (positions, ids, starts, lens, writes, rope, tables, states)),
                                  tuple(counts))


# decode_backbone
def compile_decode_fwd(compiler, entry, topology):
    """Compile the complete 40-layer backbone from its validated lib entry."""
    import pypto.language as pl

    annotation = inspect.signature(entry._func).parameters["attention_num_tokens"].annotation
    shape = tuple(getattr(annotation, "shape", ()))
    if shape == (topology.world,):
        program = compiler.compile("v41_decode_fwd", entry)
        counts_are_tensor = True
    elif not shape:
        program = compiler.compile("v41_decode_fwd", entry, attention_num_tokens=pl.RUNTIME)
        counts_are_tensor = False
    else:
        raise ValueError(f"unsupported decode attention_num_tokens shape: {shape}")
    return program, counts_are_tensor


def compile_decode_fwd_dspark(compiler, lib_root, topology):
    """Compile the consolidated DSpark decode entry."""
    if topology.tp != 1:
        raise MissingCompositeInterface("V4.1 DSpark currently requires TP1")
    load_segment_modules(lib_root, topology)
    module = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd_dspark")
    entry = module.l3_decode_fwd_dspark
    program = compiler.compile("v41_decode_fwd_dspark", entry)
    return {"decode": program}, {"decode": tuple(entry.param_names)}


_ENGRAM_WINDOW_PARAMS = frozenset(("engram_scales", "engram_payload"))


def _uses_external_engram_windows(*param_name_sets):
    """Return whether Engram-enabled HOST programs share external Host windows."""
    modes = set()
    for names in param_name_sets:
        if not names:
            continue
        name_set = set(names)
        window_params = _ENGRAM_WINDOW_PARAMS & name_set
        if window_params and window_params != _ENGRAM_WINDOW_PARAMS:
            raise MissingCompositeInterface(
                "V4.1 Engram external window ABI must declare both engram_scales and engram_payload"
            )
        if window_params or "engram_ids" in name_set:
            modes.add(bool(window_params))
    if len(modes) > 1:
        raise MissingCompositeInterface(
            "V4.1 prefill and decode Engram window ABIs disagree; "
            "all Engram programs must use shared external windows or internal windows"
        )
    return modes == {True}


def _bind_engram_window_arguments(arguments, param_names, engram, *, phase):
    """Bind shared external Engram DomainTensors when declared by the program ABI."""
    window_params = _ENGRAM_WINDOW_PARAMS & set(param_names)
    if not window_params:
        return
    if window_params != _ENGRAM_WINDOW_PARAMS:
        raise MissingCompositeInterface(
            f"V4.1 {phase} Engram ABI must declare both engram_scales and engram_payload"
        )
    if engram is None or engram.scales is None or engram.payload is None:
        raise MissingCompositeInterface(
            f"V4.1 {phase} requires shared external Engram Host windows"
        )
    arguments.update(engram_scales=engram.scales, engram_payload=engram.payload)


class DecodeForwardSegment:
    """Bind one full-backbone dispatch to resident weights, caches and metadata."""

    _METADATA = {
        "freqs_cos": "full_freqs_cos", "freqs_sin": "full_freqs_sin",
        "token_to_req_indices": "c2a_request_ids",
        "position_ids": "c2a_position_ids",
        "c2a_index_block_table": "c2a_index_block_table",
        "c1a_index_block_table": "c1a_index_block_table",
        "query_start_loc": "c2a_query_start_loc",
        "state_block_table": "c2a_state_block_table",
        "engram_ids": "engram_ids",
        "dspark_target_hidden": "dspark_target_hidden",
    }

    def __init__(self, worker, program, param_names, run_config, topology,
                 counts_are_tensor,
                 weights, cache, metadata, final, engram=None):
        self.worker, self.program = worker, program
        self.param_names = tuple(param_names)
        self.run_config, self.topology = run_config, topology
        self.counts_are_tensor = counts_are_tensor
        self.metadata = metadata
        self.arguments = self.bind_arguments(param_names, weights, cache, metadata, engram,
                                             counts_are_tensor=counts_are_tensor)
        self.failed = False

    @classmethod
    def bind_arguments(cls, param_names, weights, cache, metadata, engram, *, counts_are_tensor=False):
        excluded = _UNPACKED_QKV_FIELDS if "wqkv" in param_names else _PACKED_QKV_FIELDS
        arguments = {
            name: weights.full(name)
            for name in weights.layout_names
            if name not in excluded
        }
        arguments.update({name: cache.full(name) for name in cache._full})
        arguments.update({name: metadata.fields[source]
                          for name, source in cls._METADATA.items()})
        arguments.update({name: metadata.fields[name] for name in (
            "window_slots", "window_indices", "c2a_compressed_slots", "c1a_compressed_slots",
        )})
        if engram is not None and "engram_ids" in param_names:
            arguments.update(engram_ids=metadata.fields["engram_ids"],
                            engram_wkv=engram.wkv,
                            engram_wkv_scale=engram.wkv_scale,
                            engram_weight=engram.weight)
        _bind_engram_window_arguments(arguments, param_names, engram, phase="decode")
        arguments["moe_num_tokens"] = metadata.fields["moe_counts"]
        if counts_are_tensor:
            if metadata.topology.tp != 1:
                raise ValueError("decode attention counts share MoE rows only at TP1")
            arguments["attention_num_tokens"] = metadata.fields["moe_counts"]
        missing = set(param_names) - set(arguments) - {
            "x_hc", "pre_mix", "attention_num_tokens"}
        extra = set(arguments) - set(param_names)
        if missing or extra:
            raise ValueError(f"full decode ABI mismatch: missing={sorted(missing)} extra={sorted(extra)}")
        return arguments

    def run(self, state, *, group_counts):
        with profile_span('v41.DecodeForwardSegment.run', cat='v41.host', level='verbose'):
            if self.failed:
                raise RuntimeError("full decode failed; close the worker before retrying")
            if state.layout != "tp_local_token":
                raise ValueError("full decode requires TP-local state")
            if (len(group_counts) != self.topology.dp or
                    any(count <= 0 or count > self.topology.capacity for count in group_counts)):
                raise ValueError("full decode requires nonempty token rows within capacity on all DP ranks")
            if not self.counts_are_tensor and len(set(group_counts)) != 1:
                raise ValueError("scalar-count full decode requires equal token rows on all DP ranks")
            bound = dict(self.arguments, x_hc=state.residual, pre_mix=state.pre_mix)
            if not self.counts_are_tensor:
                bound["attention_num_tokens"] = ctypes.c_int32(group_counts[0])
            if not getattr(self.worker, "_persistent", False) or not hasattr(
                    self.worker, "_reset_persistent_windows"):
                raise RuntimeError("full decode requires a persistent worker")
            previous_reset = self.worker._reset_persistent_windows
            self.worker._reset_persistent_windows = False
            try:
                with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
                    self.worker.run(self.program.compiled,
                                    *(bound[name] for name in self.param_names), config=self.run_config)
            except BaseException:
                self.failed = True
                raise
            finally:
                self.worker._reset_persistent_windows = previous_reset
            return state


# npu_runner
@dataclass(frozen=True)
class V41PreparedDecode:
    """Prepared V4.1 DSpark decode plan owning one ping-pong Host buffer slot."""

    buffer_slot: int
    request_ids: tuple[str, ...]
    requests: tuple[tuple[str, int, int, int, Mapping[str, tuple[int, ...]]], ...]
    planned_drafts: Mapping[str, tuple[int, ...]]
    request_ranks: tuple[int, ...]
    request_rows: tuple[int, ...]
    bound_args: tuple[object, ...]
    optimistic: bool = True
    predecessor_upper_bounds: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({}),
    )


@dataclass(frozen=True)
class V41PendingDecode:
    """In-flight async V4.1 DSpark decode handle handed to the reclaim lane."""

    prepared: V41PreparedDecode
    step: ForwardStep
    handle: object
    model_id: str | None = None


class V41ModelRunner:
    """Own one collective session; missing entries fail before resource creation.

    This follows the shared runner lifecycle but deliberately does not inherit
    its generic K/V allocator: V4.1 pools include index and compressor state.
    """
    def __init__(self, plan: V41ExecutionPlan, bindings: CompositeBindings, *, device_ids, runtime,
                 build_options: BuildOptions = BuildOptions()):
        self.plan, self.bindings = plan, bindings
        self.device_ids = tuple(device_ids)
        if len(self.device_ids) != plan.placement.ep_size or len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError("one distinct physical device is required for each logical EP rank")
        if any(type(i) is not int or i < 0 for i in self.device_ids):
            raise ValueError("device IDs must be nonnegative integers")
        bindings.require(plan.layers, plan.placement)
        if len(plan.layers) == 40:
            self.cache_groups = validate_cache_groups(
                plan.layers, bindings.cache_groups, runtime.max_seq_len,
                dp_size=plan.placement.dp_size)
        else:
            self.cache_groups = None
        self.runtime = runtime
        self.build_options = build_options
        self.resources = None
        self.num_pages = None
        self.closed = False
        self.failed = False
        self.ledger = None
        self._lock = RLock()
        self._decode_cond = Condition(self._lock)
        self._in_flight_decodes = 0
        self._in_flight_decode_slots: set[int] = set()
        self._committed_upper_bounds: dict[str, int] = {}
        self._plans = None

    def preflight(self):
        if self.failed or getattr(self.resources, "failed", False):
            raise ExecutorFatalError("V4.1 runner failed; close the session before retrying")
        if self.closed:
            raise RuntimeError("runner is closed")
        if self.resources is not None:
            return self.num_pages
        try:
            resources, pages = self.bindings.allocate(
                self.plan, self.device_ids, self.runtime, self.build_options)
            self.resources = resources
            if resources is None or type(pages) is not int or pages <= 0:
                raise ValueError("composite allocator must return resources and a positive page capacity")
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(resources)
            self.num_pages = pages
        except Exception:
            self.failed = True
            self.close()
            raise
        return self.num_pages

    def _wait_for_in_flight_decodes(self) -> None:
        with self._decode_cond:
            while self._in_flight_decodes > 0:
                self._decode_cond.wait()

    @property
    def supports_device_decode_embedding(self) -> bool:
        return self.runtime.num_speculative_tokens == 5

    @property
    def supports_async_decode_prepare(self) -> bool:
        return (
            self.runtime.num_speculative_tokens == 5
            and self.resources is not None
            and bool(getattr(self.resources, "supports_async_dspark_prepare", False))
        )

    @property
    def supports_async_decode_reclaim(self) -> bool:
        return (
            self.runtime.num_speculative_tokens == 5
            and self.resources is not None
            and bool(getattr(self.resources, "supports_async_dspark_reclaim", False))
        )

    def prepared_decode_requires_token(self, prepared) -> bool:
        return not isinstance(prepared, V41PreparedDecode)

    def close(self):
        self._wait_for_in_flight_decodes()
        if self.closed:
            return
        if self.resources is not None:
            # Do not free or reuse storage if completion itself fails.
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(self.resources)
            self.bindings.close(self.resources)
            self.resources = None
        self.closed = True

    def _request_ledger(self):
        self.preflight()
        if self.ledger is None:
            self.ledger = RequestLedger(
                max_requests=self.bindings.cache_groups[0].max_requests_per_partition,
                max_seq_len=self.runtime.max_seq_len,
                partitions=self.plan.placement.dp_size,
                sliding_groups=tuple(g.name for g in self.bindings.cache_groups
                                     if g.sliding_window is not None))
        if getattr(self.resources, "dspark", None) is not None:
            self.resources.ledger = self.ledger
        return self.ledger

    def _reset_request(self, key, owner):
        with profile_span('v41.V41ModelRunner._reset_request', cat='v41.host', level='verbose'):
            self.bindings.reset_request(self.resources, key, owner)
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(self.resources)
            self.resources.release_request(key)

    def run_prefill(self, model, batch):
        with profile_span('v41.V41ModelRunner.run_prefill', cat='v41.host', level='verbose'):
            self._wait_for_in_flight_decodes()
            with self._lock:
                ledger = self._request_ledger()
                requests = prefill_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
                hits = batch.prefix_cache_hit_tokens
                if hits and len(hits) != len(batch.request_ids):
                    raise ValueError("prefix boundaries must contain one entry per prefill request")
                new_requests = tuple(key for key in batch.request_ids if key not in ledger.owners)
                step = ledger.begin_prefill(
                    requests, prefix_cache_hits=dict(zip(batch.request_ids, hits)),
                    sampling_params=batch.sampling_params,
                )
                return self._run_transaction(step, batch.input_embeddings, initialize_requests=new_requests)

    def _run_transaction(self, step, embeddings, *, initialize_requests=()):
        try:
            for key in initialize_requests:
                self._reset_request(key, self.ledger.owners[key])
            result = self._execute_step(step, embeddings)
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(self.resources)
            self.ledger.commit(step)
            return result
        except Exception as exc:
            if isinstance(exc, ExecutorFatalError):
                self.failed = self.ledger.poisoned = True
                raise
            try:
                with profile_span("v41.wait", cat="v41.host", level="verbose"):
                    self.bindings.wait(self.resources)
            except Exception:
                self.failed = True
                self.ledger.poisoned = True
                # Keep pending state and buffers owned: completion is unknown.
                raise
            self.ledger.abort(step, self._reset_request)
            raise

    def _rank_plans(self):
        if self._plans is None:
            self._plans = tuple(self.plan.for_rank(rank) for rank in range(self.plan.placement.ep_size))
        return self._plans

    def lookup_embeddings(self, token_ids):
        # A complete TP vocabulary exists in each DP group; read it once on host.
        with profile_span('v41.V41ModelRunner.lookup_embeddings', cat='v41.host', level='verbose'):
            plans = self._rank_plans()[:self.plan.placement.tp_size]
            return lookup_token_embeddings([plan.weights for plan in plans], token_ids)

    def _check_state(self, state):
        if not isinstance(state, LayerState) or state.residual is None or state.pre_mix is None:
            raise ValueError("composite must return both residual and delayed pre_mix")
        if state.layout != self.bindings.output_layout:
            raise ValueError("composite output token layout differs from the next layer input")
        return state

    def _run_layers(self, step, embeddings):
        with profile_span('v41.V41ModelRunner._run_layers', cat='v41.host', level='verbose'):
            config = self.plan.weights.config
            if embeddings is None:
                embeddings = self.lookup_embeddings(torch.tensor(step.token_ids, dtype=torch.int64))
            if (not isinstance(embeddings, torch.Tensor) or embeddings.device.type != "cpu"
                    or embeddings.dtype != torch.bfloat16
                    or tuple(embeddings.shape) != (len(step.token_ids), config.hidden_size)):
                raise ValueError("input embeddings must be packed CPU BF16 [active_tokens, hidden_size]")
            plans = self._rank_plans()
            state = self.bindings.initialize(embeddings, step, self.resources)
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(self.resources)
            self._check_state(state)
            backbone = (self.bindings.prefill_backbone if step.phase == "prefill"
                        else self.bindings.decode_backbone)
            if backbone is not None:
                state = backbone(state, step, self.resources, plans)
                with profile_span("v41.wait", cat="v41.host", level="verbose"):
                    self.bindings.wait(self.resources)
                return self._check_state(state)
            for layer in self.plan.layers:
                # The adapter chooses bounded staging or residency; payloads stay packed.
                weights = self.bindings.prepare_weights(plans, layer, self.resources)
                with profile_span("v41.wait", cat="v41.host", level="verbose"):
                    self.bindings.wait(self.resources)
                state = self.bindings.entries[(step.phase, layer.mode)](
                    layer, state, step, self.resources, weights)
                with profile_span("v41.wait", cat="v41.host", level="verbose"):
                    self.bindings.wait(self.resources)
                self._check_state(state)
            return state

    def _execute_step(self, step, embeddings):
        state = self._run_layers(step, embeddings)
        return self._finish_step(state, step)

    def _finish_step(self, state, step):
        with profile_span('v41.V41ModelRunner._finish_step', cat='v41.host', level='verbose'):
            output = self.bindings.output(state, step, self.resources)
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(self.resources)
            if isinstance(output, DecodeResult):
                return output
            logits = output.logits if isinstance(output, PrefillResult) else output
            shape = (len(step.requests), self.plan.weights.config.vocab_size)
            if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu"
                    or tuple(logits.shape) != shape or logits.dtype not in (
                        torch.float32, torch.bfloat16, torch.float16)):
                raise ValueError("output composite must return CPU logits [requests, vocabulary] in request order")
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("output composite returned non-finite logits")
            # Shared workers may sample after the next dispatch reuses device output
            # scratch. Keep returned host logits independent of adapter-owned buffers.
            with profile_span("v41.logits.clone", cat="v41.host", level="verbose"):
                owned_logits = logits.detach().clone()
            if step.phase == "prefill":
                if isinstance(output, PrefillResult):
                    return replace(output, logits=owned_logits)
                return PrefillResult(last_hidden=None, logits=owned_logits)
            return DecodeResult(hidden_states=None, logits=owned_logits)

    def run_decode(self, model, batch):
        with profile_span('v41.V41ModelRunner.run_decode', cat='v41.host', level='verbose'):
            self._wait_for_in_flight_decodes()
            with self._lock:
                ledger = self._request_ledger()
                requests = decode_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
                sampling = {}
                if (self.runtime.num_speculative_tokens == 0 and batch.allow_device_greedy_sampling
                        and not batch.stop_token_masks and not batch.constraint_states):
                    params = batch.sampling_params or (SamplingParams(temperature=0.0, top_p=1.0),) * len(requests)
                    sampling = dict(zip(batch.request_ids, params, strict=True))
                step = ledger.begin_decode(requests, sampling_params=sampling)
                return self._run_transaction(step, batch.hidden_states)

    def release_finished_requests(self, request_ids):
        with self._decode_cond:
            if self.ledger is None:
                return
            live_targets = [rid for rid in dict.fromkeys(request_ids) if rid in self.ledger.owners]
            if not live_targets:
                return
            while self._in_flight_decodes > 0:
                self._decode_cond.wait()
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(self.resources)
            self.ledger.release(live_targets, self._reset_request)
            bounds = getattr(self, "_committed_upper_bounds", None)
            if bounds is not None:
                for rid in live_targets:
                    bounds.pop(rid, None)

    def finalize_prefill(self, request_ids, sampled_token_ids, sampling_params=None):
        """Initialize proposal-first DSpark slot state from prefill anchors without L3 dispatch."""
        if self.runtime.num_speculative_tokens == 0:
            return
        if self.runtime.num_speculative_tokens != 5:
            raise ValueError("V4.1 DSpark requires num_speculative_tokens=5")
        if len(request_ids) != len(sampled_token_ids):
            raise ValueError("DSpark prefill finalization request and token counts must match")
        with self._lock:
            if self.resources is None or not hasattr(self.resources, "initialize_dspark_prefill"):
                raise MissingCompositeInterface("V4.1 resources do not expose DSpark prefill initialization")
            ledger = self._request_ledger()
            self.resources.initialize_dspark_prefill(
                ledger,
                tuple(request_ids),
                tuple(int(token) for token in sampled_token_ids),
            )

    def run_dspark_decode(self, request_ids, *, stages, accepted_counts=None,
                          last_sampled=None, lowered=None,
                          request_ranks=None):
        """Run one proposal-first DSpark decode round."""
        if self.runtime.num_speculative_tokens != 5:
            raise ValueError("V4.1 DSpark requires num_speculative_tokens=5")
        if not hasattr(self.resources, "run_dspark_decode"):
            raise MissingCompositeInterface("V4.1 resources do not expose DSpark stage dispatch")
        return self.resources.run_dspark_decode(
            request_ids, stages=stages, accepted_counts=accepted_counts,
            last_sampled=last_sampled, lowered=lowered, request_ranks=request_ranks,
        )

    def _resolve_prepared_decode_plan(
        self,
        ledger: RequestLedger,
        prepared: V41PreparedDecode,
        *,
        optimistic: bool,
    ) -> tuple[
        tuple[tuple[str, int, int, int, Mapping[str, tuple[int, ...]]], ...],
        Mapping[str, tuple[int, ...]],
    ]:
        """Rebase an optimistically prepared plan if a predecessor already committed."""
        rebased_requests = []
        rebased_drafts: dict[str, tuple[int, ...]] = {}
        ends = []
        changed = False
        for key, partition, start, token, pages in prepared.requests:
            owner = ledger.owners.get(key)
            if owner is None or owner.length < owner.prompt_length:
                raise ValueError("decode requires a completed prefill for the same request")
            if type(start) is not int or owner.partition != partition:
                raise ValueError("decode must continue at the committed position and DP partition")
            max_advance = ledger._in_flight_max_advance(key) if optimistic else 0
            min_advance = ledger._in_flight_min_advance(key) if optimistic else 0
            if owner.length <= start <= owner.length + max_advance:
                effective_start = start
            elif (
                key in prepared.predecessor_upper_bounds
                and owner.length + max_advance < start <= prepared.predecessor_upper_bounds[key]
            ):
                effective_start = owner.length + max_advance
                changed = True
            else:
                raise ValueError("decode must continue at the committed position and DP partition")
            state = self.resources.dspark.states.get(key)
            min_anchor = owner.length + min_advance
            count = (
                DSPARK_SPECULATIVE_TOKENS
                if min_anchor + DSPARK_SPECULATIVE_TOKENS < state.position_limit
                else 0
            )
            drafts = (0,) * count
            if drafts != prepared.planned_drafts.get(key):
                changed = True
            rebased_drafts[key] = drafts
            rebased_requests.append((key, partition, effective_start, token, pages))
            ends.append(min(state.position_limit, effective_start + 1 + count))
        if not changed:
            return prepared.requests, prepared.planned_drafts
        validate_page_tables(
            [pages for _, _, _, _, pages in rebased_requests],
            [partition for _, partition, _, _, _ in rebased_requests],
            ends,
            self.bindings.cache_groups,
            defer_ownership=True,
        )
        return tuple(rebased_requests), MappingProxyType(rebased_drafts)

    def _record_committed_upper_bounds(
        self, step: ForwardStep, accepted_counts: Sequence[int], prev_lengths: Mapping[str, int],
    ) -> None:
        bounds = getattr(self, "_committed_upper_bounds", None)
        if bounds is None:
            self._committed_upper_bounds = bounds = {}
        for req, count in zip(step.requests, accepted_counts, strict=True):
            if count < len(req.token_ids):
                bounds[req.request_id] = prev_lengths[req.request_id] + len(req.token_ids)
            else:
                bounds.pop(req.request_id, None)

    def _clear_committed_upper_bounds(self, step: ForwardStep) -> None:
        bounds = getattr(self, "_committed_upper_bounds", None)
        if bounds is not None:
            for req in step.requests:
                bounds.pop(req.request_id, None)

    def prepare_decode(self, model, batch, *, buffer_slot: int = 0) -> V41PreparedDecode:
        """Prepare one V4.1 DSpark decode step into a ping-pong Host buffer slot."""
        with profile_span("v41.V41ModelRunner.prepare_decode", cat="v41.host", level="verbose"):
            if self.runtime.num_speculative_tokens != 5:
                raise ValueError("V4.1 prepared decode requires num_speculative_tokens=5")
            if self.resources is None:
                raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
            with self._lock:
                if buffer_slot in self._in_flight_decode_slots:
                    raise RuntimeError(
                        f"DSpark decode buffer_slot {buffer_slot} is still in flight"
                    )
                ledger = self._request_ledger()
                requests = decode_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
                planned_drafts = {}
                predecessor_upper_bounds: dict[str, int] = {}
                committed_bounds = getattr(self, "_committed_upper_bounds", {})
                ends = []
                for key, _, start, _, _ in requests:
                    owner = ledger.owners.get(key)
                    if owner is None or owner.length < owner.prompt_length:
                        raise ValueError("decode requires a completed prefill for the same request")
                    max_advance = ledger._in_flight_max_advance(key)
                    upper_bound = max(
                        owner.length + max_advance,
                        committed_bounds.get(key, owner.length),
                    )
                    if upper_bound > owner.length:
                        predecessor_upper_bounds[key] = upper_bound
                    min_anchor = owner.length + ledger._in_flight_min_advance(key)
                    state = self.resources.dspark.states.get(key)
                    count = (DSPARK_SPECULATIVE_TOKENS
                             if min_anchor + DSPARK_SPECULATIVE_TOKENS < state.position_limit else 0)
                    planned_drafts[key] = (0,) * count
                    ends.append(min(state.position_limit, start + 1 + count))
                validate_page_tables(
                    batch.block_ids_by_group, batch.cache_partitions,
                    ends,
                    self.bindings.cache_groups,
                    defer_ownership=True,
                )
                ranks, rows, bound_args = self.resources.prepare_dspark_decode(
                    model=model, batch=batch, buffer_slot=buffer_slot, async_mode=True,
                )
                return V41PreparedDecode(
                    buffer_slot=buffer_slot,
                    request_ids=tuple(batch.request_ids),
                    requests=tuple(requests),
                    planned_drafts=MappingProxyType(planned_drafts),
                    request_ranks=ranks,
                    request_rows=rows,
                    bound_args=bound_args,
                    optimistic=True,
                    predecessor_upper_bounds=MappingProxyType(predecessor_upper_bounds),
                )

    def dispatch_prepared_decode(self, model, batch, prepared: V41PreparedDecode) -> V41PendingDecode:
        """Submit a prepared V4.1 DSpark decode step asynchronously without blocking."""
        with profile_span("v41.V41ModelRunner.dispatch_prepared_decode", cat="v41.host", level="verbose"):
            if not isinstance(prepared, V41PreparedDecode):
                raise TypeError("dispatch_prepared_decode requires a V41PreparedDecode plan")
            if self.resources is None:
                raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
            with self._lock:
                if self.failed or self.closed:
                    raise RuntimeError("cannot dispatch decode on a closed or failed runner")
                if prepared.buffer_slot in self._in_flight_decode_slots:
                    raise RuntimeError(
                        f"DSpark decode buffer_slot {prepared.buffer_slot} is already in flight"
                    )
                ledger = self._request_ledger()
                requests, planned_drafts = self._resolve_prepared_decode_plan(
                    ledger, prepared, optimistic=prepared.optimistic,
                )
                max_in_flight = len(self.resources.dspark_host_resources.decode_slots)
                step = ledger.begin_decode(
                    requests,
                    drafts=planned_drafts,
                    max_in_flight=max_in_flight,
                    optimistic=prepared.optimistic,
                )
                self._in_flight_decode_slots.add(prepared.buffer_slot)
                self._in_flight_decodes += 1
            try:
                handle = self.resources.submit_dspark_decode(prepared.bound_args)
            except BaseException as exc:
                with self._decode_cond:
                    self._in_flight_decode_slots.discard(prepared.buffer_slot)
                    self._in_flight_decodes -= 1
                    self._decode_cond.notify_all()
                    self.failed = True
                    if self.resources is not None:
                        self.resources.failed = True
                    self._clear_committed_upper_bounds(step)
                    try:
                        ledger.abort(step, self._reset_request)
                    except Exception:
                        ledger.poisoned = True
                if isinstance(exc, Exception) and not isinstance(exc, ExecutorFatalError):
                    raise ExecutorFatalError(f"V4.1 DSpark decode dispatch failed: {exc}") from exc
                raise
            return V41PendingDecode(
                prepared=prepared,
                step=step,
                handle=handle,
                model_id=getattr(getattr(model, "config", None), "model_id", None),
            )

    def reclaim_prepared_decode(self, pending: V41PendingDecode) -> DecodeResult:
        """Wait for an in-flight V4.1 DSpark decode handle, consume outputs, and commit."""
        with profile_span("v41.V41ModelRunner.reclaim_prepared_decode", cat="v41.host", level="verbose"):
            if not isinstance(pending, V41PendingDecode):
                raise TypeError("reclaim_prepared_decode requires a V41PendingDecode handle")
            prepared = pending.prepared
            result_error: BaseException | None = None
            try:
                with profile_span("v41.handle.result", cat="v41.host", level="verbose"):
                    pending.handle.result()
            except BaseException as exc:
                result_error = exc
            with self._decode_cond:
                try:
                    if result_error is not None:
                        raise result_error
                    if self.failed or self.resources is None or self.resources.failed:
                        raise RuntimeError("V4.1 runner failed before reclaim")
                    prev_lengths = {
                        req.request_id: self.ledger.owners[req.request_id].length
                        for req in pending.step.requests
                    }
                    result = self.resources.consume_dspark_decode_outputs(
                        prepared.request_ids,
                        prepared.request_ranks,
                        prepared.request_rows,
                        buffer_slot=prepared.buffer_slot,
                        validate_counts=lambda counts: self.ledger.validate_commit(
                            pending.step, accepted_counts=counts,
                        ),
                    )
                    accepted_counts = [len(tokens) for tokens in result.accepted_token_ids]
                    self.ledger.commit(
                        pending.step,
                        accepted_counts=accepted_counts,
                    )
                    self._record_committed_upper_bounds(pending.step, accepted_counts, prev_lengths)
                    return result
                except BaseException as exc:
                    self.failed = True
                    if self.resources is not None:
                        self.resources.failed = True
                    self._clear_committed_upper_bounds(pending.step)
                    if self.ledger is not None:
                        try:
                            self.ledger.abort(pending.step, self._reset_request)
                        except Exception:
                            self.ledger.poisoned = True
                    if isinstance(exc, Exception) and not isinstance(exc, ExecutorFatalError):
                        raise ExecutorFatalError(f"V4.1 DSpark decode reclaim failed: {exc}") from exc
                    raise
                finally:
                    self._in_flight_decode_slots.discard(prepared.buffer_slot)
                    self._in_flight_decodes -= 1
                    self._decode_cond.notify_all()

    def run_prepared_decode(self, model, batch, prepared: V41PreparedDecode) -> DecodeResult:
        """Synchronous fallback for executing a prepared V4.1 DSpark decode step."""
        with profile_span("v41.V41ModelRunner.run_prepared_decode", cat="v41.host", level="verbose"):
            if not isinstance(prepared, V41PreparedDecode):
                raise TypeError("run_prepared_decode requires a V41PreparedDecode plan")
            if self.resources is None:
                raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
            self._wait_for_in_flight_decodes()
            with self._lock:
                ledger = self._request_ledger()
                requests, planned_drafts = self._resolve_prepared_decode_plan(
                    ledger, prepared, optimistic=False,
                )
                step = ledger.begin_decode(
                    requests,
                    drafts=planned_drafts,
                    max_in_flight=1,
                    optimistic=False,
                )
                try:
                    prev_lengths = {
                        req.request_id: ledger.owners[req.request_id].length
                        for req in step.requests
                    }
                    self.resources.run_dspark_decode_bound(prepared.bound_args)
                    result = self.resources.consume_dspark_decode_outputs(
                        prepared.request_ids,
                        prepared.request_ranks,
                        prepared.request_rows,
                        buffer_slot=prepared.buffer_slot,
                        validate_counts=lambda counts: ledger.validate_commit(
                            step, accepted_counts=counts,
                        ),
                    )
                    with profile_span("v41.wait", cat="v41.host", level="verbose"):
                        self.bindings.wait(self.resources)
                    accepted_counts = [len(tokens) for tokens in result.accepted_token_ids]
                    ledger.commit(
                        step,
                        accepted_counts=accepted_counts,
                    )
                    self._record_committed_upper_bounds(step, accepted_counts, prev_lengths)
                    return result
                except Exception:
                    self._clear_committed_upper_bounds(step)
                    try:
                        with profile_span("v41.wait", cat="v41.host", level="verbose"):
                            self.bindings.wait(self.resources)
                    except Exception:
                        self.failed = ledger.poisoned = True
                        raise
                    ledger.abort(step, self._reset_request)
                    raise

    def lower_dspark_decode_batch(self, model, batch):
        """Lower one proposal-first decode batch through the resident provider."""
        if self.resources is None:
            raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
        with self._lock:
            ledger = self._request_ledger()
            requests = decode_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
            planned_drafts = {}
            for key, _, start, _, _ in requests:
                state = self.resources.dspark.states.get(key)
                count = (DSPARK_SPECULATIVE_TOKENS
                         if start + DSPARK_SPECULATIVE_TOKENS < state.position_limit else 0)
                planned_drafts[key] = (0,) * count
            validate_page_tables(
                batch.block_ids_by_group, batch.cache_partitions,
                [start + 1 + len(planned_drafts[key]) for key, _, start, _, _ in requests],
                self.bindings.cache_groups,
                defer_ownership=True,
            )
            step = ledger.begin_decode(requests, drafts=planned_drafts)
            try:
                return self.resources.lower_dspark_decode(model=model, batch=batch)
            except Exception:
                ledger.abort(step, self._reset_request)
                raise

    def run_dspark_decode_batch(self, batch):
        """Consume the typed DSpark decode payload from a serving batch."""
        dispatch = DSparkDecodeDispatch.from_batch(batch)
        with self._lock:
            ledger = self._request_ledger()
            step = ledger.pending
            if step is None or tuple(request.request_id for request in step.requests) != tuple(dispatch.request_ids):
                raise ValueError("DSpark decode requires its matching request transaction")
            try:
                result = self.run_dspark_decode(
                    dispatch.request_ids,
                    stages=dispatch.stages,
                    accepted_counts=dispatch.accepted_counts,
                    last_sampled=dispatch.last_sampled,
                    lowered=dispatch.lowered,
                    request_ranks=dispatch.request_ranks,
                )
                with profile_span("v41.wait", cat="v41.host", level="verbose"):
                    self.bindings.wait(self.resources)
                ledger.commit(step, accepted_counts=[len(tokens) for tokens in result.accepted_token_ids])
                return result
            except Exception as exc:
                if isinstance(exc, ExecutorFatalError):
                    self.failed = ledger.poisoned = True
                    raise
                try:
                    with profile_span("v41.wait", cat="v41.host", level="verbose"):
                        self.bindings.wait(self.resources)
                except Exception:
                    self.failed = ledger.poisoned = True
                    raise
                ledger.abort(step, self._reset_request)
                raise

def compile_prefill_fwd(compiler, lib_root, topology, *, dspark=False, short_tail=False):
    """Compile the lib's complete CED prefill at the serving row capacity."""
    decode_topology = SegmentTopology.for_decode(
        tp=topology.tp, dp=topology.dp, lm_head_tp=topology.lm_head_tp,
    )
    load_segment_modules(lib_root, decode_topology)
    moe_tokens = min(topology.local_capacity, 192)
    config = sys.modules["config"]
    previous_tokens = config.MOE_TOKENS
    # Lib captures the slab and routing strides when these siblings are imported.
    # Keep the decode graph's bindings while prefill imports its own kernels.
    siblings = ("gate", "expert_shared", "expert_routed", "mega_moe", "prefill_moe") if moe_tokens != previous_tokens else ()
    siblings += ("prefill_fwd",)
    saved = {name: sys.modules.pop(name) for name in siblings if name in sys.modules}
    previous_argv = sys.argv
    try:
        sys.argv = [previous_argv[0], "--tp", str(topology.tp),
                    "--lm-head-tp", str(topology.lm_head_tp),
                    "--ep", str(topology.world),
                    "--dp", str(topology.dp), "--capacity", str(topology.local_capacity),
                    "--moe-tokens", str(moe_tokens)]
        # The short entry has a separate import identity, so its static row
        # constants cannot overwrite the full prefill or generation-head graph.
        module = importlib.import_module("prefill_fwd" if short_tail else "models.deepseek_v4_1_flash.prefill_fwd")
        if (module.CAPACITY, module.RANKS, module.MOE_TOKENS) != (
                topology.local_capacity, topology.world, moe_tokens):
            raise ValueError("lib prefill_fwd was imported for another capacity, EP topology or MoE slab")
        sys.modules["prefill_fwd"] = module
        entry = module.l3_prefill_fwd_dspark if dspark else module.l3_prefill_fwd
        return compiler.compile("v41_prefill_tail" if short_tail else ("v41_prefill_fwd_dspark" if dspark else "v41_prefill_fwd"), entry), tuple(entry.param_names)
    finally:
        sys.argv = previous_argv
        for name in siblings:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        config.set_moe_tokens(previous_tokens)



# segment_inputs
@dataclass(frozen=True)
class SegmentInputs:
    residual: torch.Tensor
    pre_mix: torch.Tensor
    # Source indices into the original packed request order; -1 means padding.
    row_indices: torch.Tensor
    # (world rank, local row) in the original request order, for output selection.
    request_last_rows: tuple[tuple[int, int], ...]
    group_counts: tuple[int, ...]


def prepare_segment_inputs(
    embeddings: torch.Tensor,
    step: ForwardStep,
    topology: SegmentTopology,
    *,
    max_prepare_bytes: int = 4 << 30,
) -> SegmentInputs:
    """Pack fresh embedding inputs without depending on request batch order.

    Each DP group contains contiguous local-capacity TP slabs, including empty
    slabs. Padding is zero in both residual and pre_mix. row_indices supplies the
    same mapping for positions and other token metadata. This does not lower
    cache pages or initialize a production all-mode model adapter.
    """
    with profile_span('v41.prepare_segment_inputs', cat='v41.host', level='verbose'):
        if type(max_prepare_bytes) is not int or max_prepare_bytes <= 0:
            raise ValueError("max_prepare_bytes must be a positive integer")
        if not isinstance(step, ForwardStep) or not isinstance(topology, SegmentTopology):
            raise ValueError("segment input preparation requires a ForwardStep and SegmentTopology")
        if (not isinstance(embeddings, torch.Tensor) or embeddings.layout != torch.strided
                or embeddings.device.type != "cpu" or embeddings.dtype != torch.bfloat16
                or embeddings.ndim != 2 or embeddings.shape[1] <= 0):
            raise ValueError("embeddings must be packed CPU BF16 [active_tokens, hidden_size]")
        counts = [0] * topology.dp
        source_ranges, last_rows = [], []
        offset = 0
        request_ids = set()
        for request in step.requests:
            partition, count = request.partition, len(request.token_ids)
            if type(partition) is not int or not 0 <= partition < topology.dp or count <= 0:
                raise ValueError("requests require valid DP partitions and nonempty token slices")
            if request.request_id in request_ids:
                raise ValueError("duplicate request in forward step")
            request_ids.add(request.request_id)
            start = counts[partition]
            if start + count > topology.capacity:
                raise ValueError("DP token count exceeds segment capacity; split the step first")
            if step.phase == "decode" and count != 1:
                raise ValueError("decode requires one fresh token per request")
            source_ranges.append((partition, start, offset, count))
            owner, row = divmod(start + count - 1, topology.local_capacity)
            last_rows.append((partition * topology.tp + owner, row))
            counts[partition] += count
            offset += count
        if step.phase not in ("prefill", "decode") or embeddings.shape[0] != offset:
            raise ValueError("embedding rows must match a prefill/decode forward step")
        hidden = embeddings.shape[1]
        # Include output storage and the largest temporary expanded FP32 row block.
        allocated_rows = topology.world * topology.local_capacity
        estimate = allocated_rows * (4 * hidden * 4 + 4 * 4 + 8) + offset * hidden * 4
        if estimate > max_prepare_bytes:
            raise ValueError(f"segment preparation requires estimated {estimate} bytes; budget={max_prepare_bytes}")
        if not bool(torch.isfinite(embeddings).all()):
            raise ValueError("embeddings must be finite")
        residual = torch.zeros(topology.dp, topology.capacity, 4, hidden, dtype=torch.float32)
        pre_mix = torch.zeros(topology.dp, topology.capacity, 4, dtype=torch.float32)
        row_indices = torch.full((topology.dp, topology.capacity), -1, dtype=torch.int64)
        for partition, start, source, count in source_ranges:
            residual[partition, start:start + count].copy_(embeddings[source:source + count, None])
            pre_mix[partition, start:start + count, 0] = 1
            row_indices[partition, start:start + count] = torch.arange(source, source + count)
        return SegmentInputs(
            residual.reshape(topology.world, topology.local_capacity, 4, hidden),
            pre_mix.reshape(topology.world, topology.local_capacity, 4),
            row_indices.reshape(topology.world, topology.local_capacity),
            tuple(last_rows), tuple(counts),
        )


# swa_metadata
@dataclass(frozen=True)
class SwaWindowMetadata:
    positions: torch.Tensor
    window_slots: torch.Tensor
    window_indices: torch.Tensor
    group_counts: tuple[int, ...]
    window_restore_slots: torch.Tensor | None = None


class HostEngramResources:
    """Stage hash IDs and checkpoint sources for device-side Engram lookup."""

    def __init__(self, model_dir, topology, tokenizer, *, compiled_rows):
        loader = V41WeightLoader(model_dir, tp_size=1, tp_rank=0,
                                 ep_size=topology.world, ep_rank=0,
                                 max_load_bytes=8 << 30)
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))["text_config"]
        # Keep the scheduler's per-request history and prefix replay on the host.
        self.host = HostEngram(loader, tokenizer, config)
        self.window_sources = EngramWindowSources(
            loader.store, self.host.layout, topology.world,
            compiled_rows=compiled_rows,
        )
        layers = self.host.layout.layer_ids
        if len(layers) != 2:
            raise ValueError("V4.1 serving currently requires two Engram layers")
        wkv_values, scale_values, gate_values = [], [], []
        for layer in layers:
            wkv = loader.store.load_tensor(f"layers.{layer}.engram.wkv.weight")
            scale = loader.store.load_tensor(f"layers.{layer}.engram.wkv.scale")
            q = loader.store.load_tensor(f"layers.{layer}.engram.q_weight").float()
            k = loader.store.load_tensor(f"layers.{layer}.engram.k_weight").float()
            if tuple(wkv.shape) != (self.host.kv_out, self.host.layout.lookup_width) or tuple(scale.shape) != (
                    self.host.kv_out // 32, self.host.layout.lookup_width // 32):
                raise ValueError(f"unsupported Engram projection shape at layer {layer}")
            wkv_values.append(wkv.t().contiguous())
            scale_values.append(pack_mx_scale(scale.view(torch.uint8).t().repeat_interleave(32, dim=1))
                                 .view(torch.float8_e8m0fnu))
            gate_values.append((q * k).to(torch.float32))
        def shared(value):
            return value.unsqueeze(0).expand(topology.world, *value.shape).contiguous().share_memory_()
        self.wkv = shared(torch.stack(wkv_values))
        # The Engram ABI flattens the two layer scale matrices along the
        # group axis: [2 * (ENGRAM_K // 32), KV_OUT].  The weight and gate
        # tensors keep an explicit layer dimension, so their layouts cannot
        # be handled by the same stack operation.
        self.wkv_scale = shared(torch.cat(scale_values, dim=0))
        self.weight = shared(torch.stack(gate_values))
        self.token_map = self.host.token_map.to(torch.int32).contiguous().share_memory_()
        self.multipliers = self.host.multipliers.to(torch.int64).contiguous().share_memory_()
        self.primes = self.host.primes.reshape(len(layers), -1).to(torch.int32).contiguous().share_memory_()
        self.offsets = self.host.offsets.to(torch.int32).contiguous().share_memory_()

    @property
    def inherited_host_tensors(self):
        return (
            self.wkv, self.wkv_scale, self.weight,
            self.token_map, self.multipliers, self.primes, self.offsets,
        )

    def release_request(self, request_id):
        self.host.release_request(request_id)

    def stage_ids(self, target, step, topology, *, row_stride=None):
        with profile_span('v41.HostEngramResources.stage_ids', cat='v41.engram', level='verbose'):
            ids = target.view(topology.world, 2, topology.capacity, self.host.layout.hash_columns)
            ids.fill_(-1)
            offsets = [0] * topology.dp
            for request in step.requests:
                start = offsets[request.partition]
                if request.shared_prefix_tokens and request.request_id not in self.host.history:
                    self.host.begin_replay(request.request_id, max(0, request.shared_prefix_tokens - 128))
                count = len(request.token_ids)
                if start + count > topology.capacity:
                    raise ValueError("Engram rows must fit the current-token capacity")
                if row_stride is not None and count > row_stride:
                    raise ValueError("Engram active rows exceed the request stride")
                values = self.host.hash_ids(
                    request.token_ids, request.start, request_id=request.request_id,
                )
                for tp_rank in range(topology.tp):
                    rank = request.partition * topology.tp + tp_rank
                    ids[rank, :, start:start + count].copy_(values)
                offsets[request.partition] += count if row_stride is None else row_stride


class ResidentEngramWeights:
    def __init__(self, worker, host, *, external_domain=False):
        self.worker = worker
        self.host = host
        self._owned = []
        self._domain = None
        self.scales = None
        self.payload = None
        try:
            for value in (host.wkv, host.wkv_scale, host.weight):
                self._owned.append(worker.alloc_stacked_tensor(value))
            if external_domain:
                with host.window_sources.open() as sources:
                    self._domain = worker.create_comm_domain(
                        members=tuple(range(host.window_sources.ranks)),
                        buffers=host.window_sources.domain_buffer_specs(),
                        memory_source="host",
                        workspace_engines=(),
                        window_sources=sources,
                    )
                self.scales = self._domain.tensor("engram_scale")
                self.payload = self._domain.tensor("engram_payload")
        except BaseException:
            self.close()
            raise

    @property
    def wkv(self):
        return self._owned[0]

    @property
    def wkv_scale(self):
        return self._owned[1]

    @property
    def weight(self):
        return self._owned[2]

    def close(self):
        first_error = None
        if self._domain is not None:
            domain = self._domain
            self._domain = None
            self.scales = None
            self.payload = None
            try:
                domain.release()
            except BaseException as exc:
                first_error = exc
        for value in reversed(self._owned):
            try:
                self.worker.free_stacked_tensor(value)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        self._owned.clear()
        if first_error is not None:
            raise first_error


def gather_swa_rope_rows(
    metadata: SwaWindowMetadata,
    tables: tuple[torch.Tensor, torch.Tensor],
    *,
    max_prepare_bytes: int = 16 << 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather lib-built FP32 SWA tables in the same order as cache metadata.

    Like V4, the executor builds tables with the selected lib's host helper.
    This boundary only selects rows; it does not implement model-side RoPE.
    Padding receives identity rotation and does not index the table.
    """
    if not isinstance(metadata, SwaWindowMetadata) or len(tables) != 2:
        raise ValueError("SWA RoPE requires metadata and a cosine/sine table pair")
    positions, slots = metadata.positions, metadata.window_slots
    if (positions.device.type != "cpu" or positions.dtype != torch.int64 or positions.ndim != 2
            or slots.device.type != "cpu" or slots.dtype != torch.int64 or slots.shape != positions.shape):
        raise ValueError("SWA positions and slots must be matching CPU INT64 matrices")
    cos, sin = tables
    if any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != torch.float32
           or t.layout != torch.strided or t.ndim != 2 for t in tables):
        raise ValueError("SWA RoPE tables must be CPU FP32 matrices")
    if cos.shape != sin.shape or min(cos.shape) <= 0:
        raise ValueError("SWA cosine/sine tables must have matching nonempty shapes")
    estimate = positions.numel() * (cos.shape[1] * 4 * 4 + 32)
    if type(max_prepare_bytes) is not int or max_prepare_bytes <= 0 or estimate > max_prepare_bytes:
        raise ValueError("SWA RoPE preparation exceeds its allocation budget")
    active = slots >= 0
    selected = positions[active]
    if bool(((selected < 0) | (selected >= cos.shape[0])).any()):
        raise ValueError("active SWA position is outside the RoPE table")
    selected_cos, selected_sin = cos[selected], sin[selected]
    if not bool(torch.isfinite(selected_cos).all() and torch.isfinite(selected_sin).all()):
        raise ValueError("selected SWA RoPE rows must be finite")
    shape = (*positions.shape, cos.shape[1])
    rows_cos, rows_sin = torch.ones(shape, dtype=torch.float32), torch.zeros(shape, dtype=torch.float32)
    rows_cos[active], rows_sin[active] = selected_cos, selected_sin
    return rows_cos, rows_sin


def prepare_swa_window_metadata(
    step: ForwardStep,
    topology: SegmentTopology,
    *,
    cache_pages: int,
    window_group: str = "window",
    max_prepare_bytes: int = 32 << 20,
    scratch_base: int | None = None,
) -> SwaWindowMetadata:
    """Map each active row to a unique cache write and at most 128 causal reads.

    Page IDs address a partition-private cache of [pages, 128, 1, 512] payloads.
    Prefill writes into rank-local scratch while reading entry history from a
    private ring. Only the final 128 new rows are copied into that ring after
    attention finishes. Decode writes directly into the request's private ring.
    TP peers receive the same group-global metadata. No cache contents, RoPE,
    request ownership or completion state are changed by this host preparation.
    """
    with profile_span('v41.prepare_swa_window_metadata', cat='v41.host', level='verbose'):
        if not isinstance(step, ForwardStep) or not isinstance(topology, SegmentTopology):
            raise ValueError("SWA metadata requires a ForwardStep and SegmentTopology")
        if type(cache_pages) is not int or not 0 < cache_pages <= (2**31 - 1) // 128:
            raise ValueError("cache_pages must fit the INT32 window-index ABI")
        if type(max_prepare_bytes) is not int or max_prepare_bytes <= 0:
            raise ValueError("max_prepare_bytes must be a positive integer")
        if scratch_base is not None and (
            type(scratch_base) is not int or scratch_base < 0 or step.phase != "prefill"
            or scratch_base * 128 + topology.capacity > cache_pages * 128
        ):
            raise ValueError("prefill scratch must fit the window pool")
        if step.phase not in ("prefill", "decode"):
            raise ValueError("unsupported forward phase")
        counts, ranges, owners, requests = [0] * topology.dp, [], set(), set()
        for request in step.requests:
            group, count = request.partition, len(request.token_ids)
            if (type(group) is not int or not 0 <= group < topology.dp or count <= 0
                    or type(request.start) is not int or request.start < 0):
                raise ValueError("request partition, start and token count must be valid")
            if request.request_id in requests:
                raise ValueError("duplicate request in forward step")
            requests.add(request.request_id)
            if step.phase == "decode" and count != 1:
                raise ValueError("decode requires one token per request")
            if counts[group] + count > topology.capacity:
                raise ValueError("DP token count exceeds SWA capacity")
            pages = request.pages.get(window_group)
            if not isinstance(pages, (tuple, list)) or len(pages) < min(3, (request.end + 127) // 128):
                raise ValueError("SWA requires a complete private window ring")
            for page in pages:
                if type(page) is not int or not 0 <= page < cache_pages:
                    raise ValueError("SWA physical page is outside its partition cache pool")
                key = (group, page)
                if key in owners:
                    raise ValueError("SWA pages must be private; shared or repeated physical pages are unsupported")
                owners.add(key)
            ranges.append((group, counts[group], request.start, count, tuple(pages),
                           max(0, request.shared_prefix_tokens - 128),
                           request.read_pages.get(window_group, {})))
            counts[group] += count
        rows = topology.dp * topology.capacity
        estimate = rows * (128 * 4 + 2 * 8) * (topology.tp + 1)
        if estimate > max_prepare_bytes:
            raise ValueError(f"SWA metadata requires estimated {estimate} bytes; budget={max_prepare_bytes}")
        positions = torch.zeros(topology.dp, topology.capacity, dtype=torch.int64)
        slots = torch.full_like(positions, -1)
        restore = torch.full_like(positions, -1)
        indices = torch.full((topology.dp, topology.capacity, 128), -1, dtype=torch.int32)
        for group, row, start, count, pages, valid_from, read_pages in ranges:
            def ring_slot(position):
                if position < start and position // 128 in read_pages:
                    return read_pages[position // 128] * 128 + position % 128
                return pages[position // 128 % len(pages)] * 128 + position % 128
            if scratch_base is not None and count > 1:
                # The same cache address is visible to up to 128 consecutive queries.
                # Construct the address stream once, then copy its causal windows.
                section = slice(row, row + count)
                current = torch.arange(start, start + count, dtype=torch.int64)
                scratch = torch.arange(scratch_base * 128 + row,
                                       scratch_base * 128 + row + count, dtype=torch.int64)
                positions[group, section] = current
                slots[group, section] = scratch
                tail = min(count, 128)
                restore[group, row + count - tail:row + count] = torch.tensor(
                    [ring_slot(p) for p in range(start + count - tail, start + count)])
                first = max(valid_from, start - 127)
                history = [ring_slot(p) for p in range(first, start)]
                stream = torch.cat((torch.tensor(history, dtype=torch.int32),
                                    scratch[max(0, first - start):].int()))
                left = max(0, first - start)
                # Short windows at the start are left-aligned in the ABI.
                short = min(count, max(left, first + 127 - start))
                if short > left:
                    n = short - left
                    width = start + short - first
                    cols = torch.arange(width)
                    lengths = current[left:short] - first + 1
                    indices[group, row + left:row + short, :width] = torch.where(
                        cols < lengths[:, None], stream[:width], -1)
                if short < count:
                    offset = start + short - 127 - first
                    indices[group, row + short:row + count] = stream[offset:].unfold(0, 128, 1)
                continue
            for local in range(count):
                position = start + local
                positions[group, row + local] = position
                slots[group, row + local] = (ring_slot(position) if scratch_base is None
                                             else scratch_base * 128 + row + local)
                if scratch_base is not None and local >= count - 128:
                    restore[group, row + local] = ring_slot(position)
                visible = range(max(valid_from, position - 127), position + 1)
                addresses = [(scratch_base * 128 + row + p - start
                              if scratch_base is not None and p >= start else ring_slot(p)) for p in visible]
                indices[group, row + local, :len(addresses)] = torch.tensor(addresses, dtype=torch.int32)
        return SwaWindowMetadata(
            positions.repeat_interleave(topology.tp, dim=0),
            slots.repeat_interleave(topology.tp, dim=0),
            indices.repeat_interleave(topology.tp, dim=0), tuple(counts),
            restore.repeat_interleave(topology.tp, dim=0),
        )


# final_output
_SAMPLING_INPUTS = (
    "sampling_temperatures", "sampling_top_ks", "sampling_top_ps", "sampling_seeds", "sampling_positions",
)


def _stage_sampling(inputs, rank, rows, request_id, params, *, position, width, vocab_size,
                    include_positions: bool = True):
    """Bind the same policy and position-keyed draws for prefill and decode."""
    if params.temperature <= 0.0:
        return
    seed = zlib.crc32(request_id.encode()) if params.seed is None else params.seed
    top_k = params.top_k if params.top_k is not None and params.top_k > 0 else vocab_size
    inputs["sampling_temperatures"][rank, rows].fill_(max(params.temperature, 1e-5))
    inputs["sampling_top_ks"][rank, rows].fill_(min(top_k, vocab_size))
    inputs["sampling_top_ps"][rank, rows].fill_(params.top_p)
    inputs["sampling_seeds"][rank, rows].fill_(int(seed) & 0x3FFFFFFF)
    if include_positions:
        inputs["sampling_positions"][rank, rows] = torch.arange(position, position + width, dtype=torch.int32)


@dataclass(frozen=True)
class FinalOutputRows:
    indices: torch.Tensor
    locations: tuple[tuple[int, int], ...]


def prepare_final_output_rows(inputs: SegmentInputs, indices: torch.Tensor, *,
                              local_capacity: int) -> FinalOutputRows:
    """Stage final-token rows into a pre-fork shared buffer in request order."""
    if not isinstance(inputs, SegmentInputs) or type(local_capacity) is not int or local_capacity <= 0:
        raise ValueError("final output requires valid packed inputs and rank capacities")
    if (not isinstance(indices, torch.Tensor) or indices.device.type != "cpu"
            or indices.dtype != torch.int32 or indices.ndim != 2
            or min(indices.shape) <= 0 or not indices.is_contiguous() or not indices.is_shared()):
        raise ValueError("LM-head row indices must be a pre-fork shared CPU INT32 matrix")
    world, max_logit_rows = indices.shape
    if tuple(inputs.row_indices.shape) != (world, local_capacity):
        raise ValueError("final output row map differs from the layer-state layout")
    counts = [0] * world
    locations = []
    selected = set()
    for rank, row in inputs.request_last_rows:
        if (type(rank) is not int or not 0 <= rank < world or type(row) is not int
                or not 0 <= row < local_capacity or inputs.row_indices[rank, row] < 0):
            raise ValueError("request final row is absent from the packed layer state")
        if (rank, row) in selected:
            raise ValueError("two requests cannot select the same final token row")
        selected.add((rank, row))
        slot = counts[rank]
        if slot >= max_logit_rows:
            raise ValueError("request final rows exceed the lib LM-head capacity on one rank")
        counts[rank] += 1
        locations.append((rank, slot))
    indices.fill_(-1)
    for (rank, row), (_, slot) in zip(inputs.request_last_rows, locations):
        indices[rank, slot] = row
    return FinalOutputRows(indices, tuple(locations))


def collect_final_logits(logits: torch.Tensor, rows: FinalOutputRows) -> torch.Tensor:
    """Return owned CPU logits in request order after output completion."""
    with profile_span('v41.collect_final_logits', cat='v41.host', level='verbose'):
        if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu"
                or logits.ndim != 3 or logits.shape[:2] != rows.indices.shape
                or logits.dtype != torch.float32):
            raise ValueError("lib output must be CPU FP32 [rank, logit_row, vocabulary]")
        if not rows.locations:
            raise ValueError("final output requires at least one request")
        result = torch.stack([logits[rank, slot] for rank, slot in rows.locations]).clone()
        if not bool(torch.isfinite(result).all()):
            raise ValueError("lib output contains non-finite request logits")
        return result


# input_resources
@dataclass(frozen=True)
class InputHostResources:
    topology: SegmentTopology
    residual: torch.Tensor
    pre_mix: torch.Tensor

    @property
    def inherited_host_tensors(self):
        return self.residual, self.pre_mix


def make_input_host_resources(topology: SegmentTopology, hidden_size: int) -> InputHostResources:
    """Allocate shared staging before the persistent DistributedWorker forks."""
    if not isinstance(topology, SegmentTopology) or type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError("input staging requires a topology and positive hidden size")
    residual = torch.empty((topology.world, topology.local_capacity, 4, hidden_size),
                           dtype=torch.float32).share_memory_()
    pre_mix = torch.empty((topology.world, topology.local_capacity, 4),
                          dtype=torch.float32).share_memory_()
    return InputHostResources(topology, residual, pre_mix)


class InputStateRuntime:
    """Upload each packed step into fixed device handles for its phase capacity."""

    def __init__(self, worker, host: InputHostResources):
        if not isinstance(host, InputHostResources):
            raise ValueError("input state requires pre-fork host resources")
        for tensor in host.inherited_host_tensors:
            if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                    or tensor.dtype != torch.float32
                    or not tensor.is_shared() or not tensor.is_contiguous()):
                raise ValueError("input staging must be contiguous shared CPU FP32")
        topology = host.topology
        if (host.residual.shape[:3] != (topology.world, topology.local_capacity, 4)
                or host.pre_mix.shape != host.residual.shape[:-1]):
            raise ValueError("input staging shapes disagree with the TP-local layout")
        self.worker, self.host = worker, host
        self.failed = False
        self._resident = []
        try:
            self.residual = alloc_device_buffer(worker, host.residual.shape, torch.float32, stacked=True)
            self._resident.append(self.residual)
            self.pre_mix = alloc_device_buffer(worker, host.pre_mix.shape, torch.float32, stacked=True)
            self._resident.append(self.pre_mix)
        except BaseException:
            self.close()
            raise

    def stage(self, embeddings: torch.Tensor, step: ForwardStep) -> tuple[LayerState, SegmentInputs]:
        with profile_span('v41.InputStateRuntime.stage', cat='v41.host', level='verbose'):
            if self.failed:
                raise RuntimeError("input upload failed; recreate the worker before reuse")
            packed = prepare_segment_inputs(embeddings, step, self.host.topology)
            self.host.residual.copy_(packed.residual)
            self.host.pre_mix.copy_(packed.pre_mix)
            try:
                for source, destination in ((self.host.residual, self.residual),
                                            (self.host.pre_mix, self.pre_mix)):
                    for rank, shard in enumerate(destination.shards):
                        row = source[rank]
                        self.worker.copy_to(shard.data_ptr, row.data_ptr(),
                                            row.numel() * row.element_size(), worker_id=rank)
            except BaseException:
                self.failed = True
                raise
            inputs = SegmentInputs(self.host.residual, self.host.pre_mix,
                                   packed.row_indices, packed.request_last_rows, packed.group_counts)
            return LayerState(self.residual, self.pre_mix, "tp_local_token"), inputs

    def close(self):
        for tensor in reversed(self._resident):
            self.worker.free_stacked_tensor(tensor)
        self._resident.clear()


# prefill_layer_resources
# prefill_metadata_resources
def dspark_draft_context_rows(request, plan, row_offset):
    """Map a request's visible DSpark window onto Decoder output rows.

    The target taps (layers 37-39) are produced only for Decoder rows. Under
    bounded replay those rows are the request's replay interval rather than its
    full Encoder chunk, so the draft context must be indexed in that space.
    Return ``(row_slice, positions)`` or ``None`` when the chunk contributes
    no draft context.
    """
    window_start = max(0, request.prompt_length - DSPARK_WINDOW)
    keep_start = max(request.start, window_start)
    keep_end = request.end
    if keep_start >= keep_end:
        return None
    if plan is None:
        decoder_start, decoder_end = request.start, request.end
    elif plan.positions:
        decoder_start, decoder_end = plan.positions[0], plan.positions[-1] + 1
    else:
        decoder_start = decoder_end = request.start
    if keep_start < decoder_start or keep_end > decoder_end:
        raise RuntimeError("DSpark draft context exceeds the Decoder replay rows")
    row_slice = slice(row_offset + keep_start - decoder_start, row_offset + keep_end - decoder_start)
    return row_slice, torch.arange(keep_start, keep_end, dtype=torch.int64)


def _prefill_store_tail(slots: torch.Tensor, query_lens: Sequence[int], window: int = 128) -> torch.Tensor:
    """Keep only the last window of each request in the persistent SWA pool."""
    result = slots.clone()
    begin = 0
    for count in query_lens:
        result[begin:begin + max(0, count - window)] = -1
        begin += count
    result[begin:] = -1
    return result


def _make_prefill_swa_plan(
    window_indices: torch.Tensor,
    query_lens: Sequence[int],
    retained_counts: Sequence[int],
    history_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate physical SWA window indices into kv_work indices and packed history slots."""
    history = torch.full((history_capacity,), -1, dtype=torch.int32)
    indices = torch.full_like(window_indices, -1)
    row = h = 0
    for count, retained in zip(query_lens, retained_counts, strict=True):
        if count < 0 or retained < 0 or row + count > len(indices):
            raise ValueError("invalid packed prefill SWA request")
        if count == 0:
            continue
        if h + retained > history_capacity:
            raise ValueError("prefill history workspace is too small")
        first_history = window_indices[row, :retained]
        if retained:
            history[h:h + retained] = first_history
        t = torch.arange(count)[:, None]
        width = (retained + t + 1).clamp(max=128)
        lane = torch.arange(128)
        relative = t - width + 1 + lane
        logical = torch.where(
            relative < 0, h + retained + relative, history_capacity + row + relative,
        )
        live = (lane < width) & (window_indices[row:row + count] >= 0)
        if retained and bool((first_history < 0).any()):
            referenced = relative[live & (relative < 0)] + retained
            if bool((first_history[referenced] < 0).any()):
                raise ValueError("prefill query references an absent historical SWA row")
        indices[row:row + count] = torch.where(live, logical, -1).int()
        row += count
        h += retained
    return indices, history


def _fill_prefill_main_plan(
    main_out: torch.Tensor,
    inverse_out: torch.Tensor,
    *,
    query_lens: Sequence[int],
    end_positions: Sequence[int],
    block_table: torch.Tensor,
    ratio: int,
) -> None:
    """Populate contiguous physical compressed-cache rows and their inverse pool map."""
    main_out.fill_(-1)
    inverse_out.fill_(-1)
    page = 128 // ratio
    pool_rows = int(inverse_out.shape[0])
    main_capacity = int(main_out.shape[0])
    cursor = 0
    for req_idx, (count, end_pos) in enumerate(zip(query_lens, end_positions, strict=True)):
        if count == 0:
            continue
        logical_main = torch.arange(end_pos // ratio)
        if logical_main.numel() == 0:
            continue
        ids = block_table[req_idx, logical_main // page].long()
        physical = ids * page + logical_main % page
        num_rows = int(physical.numel())
        if bool((ids < 0).any()) or bool((physical >= pool_rows).any()) or cursor + num_rows > main_capacity:
            raise ValueError("compressed prefill cache plan exceeds its page table or workspace")
        main_out[cursor:cursor + num_rows] = physical.int()
        inverse_out[physical] = torch.arange(cursor, cursor + num_rows, dtype=torch.int32)
        cursor += num_rows


class PrefillMetadataResources:
    """Keep C2A and C1A page/length contracts separate for full forwards."""

    def __init__(self, topology, *, max_seq_len, max_requests, window_pages,
                 c2a_pages, c1a_pages, rope_tables, compressed_rope_tables,
                 full_hidden_size=None, dspark_hidden_size=None, engram_k=6144,
                 dspark_prefill=False, bounded_decoder_replay=False):
        if any(type(value) is not int or value <= 0 for value in
               (max_seq_len, max_requests, window_pages, c2a_pages, c1a_pages)):
            raise ValueError("prefill metadata capacities must be positive integers")
        for pair in (rope_tables, compressed_rope_tables):
            if (len(pair) != 2 or any(not isinstance(value, torch.Tensor) or
                value.device.type != "cpu" or value.dtype != torch.float32 or
                value.ndim != 2 or value.shape[0] < max_seq_len for value in pair)
                    or pair[0].shape != pair[1].shape):
                raise ValueError("prefill requires lib FP32 RoPE tables covering the model context")
        self.topology = topology
        self.max_requests = max_requests
        self.window_pages = window_pages
        self.window_scratch_base = None
        self.compressed_pages = {"c2a": c2a_pages, "c1a": c1a_pages}
        self.fields = {}
        self.full_hidden_size = full_hidden_size
        self.dspark_prefill = bool(dspark_prefill)
        if full_hidden_size is not None and (type(full_hidden_size) is not int or full_hidden_size <= 0):
            raise ValueError("full prefill hidden size must be positive")
        if dspark_hidden_size is not None and (
                type(dspark_hidden_size) is not int or dspark_hidden_size <= 0):
            raise ValueError("DSpark hidden size must be positive")
        self.dspark_hidden_size = dspark_hidden_size
        if type(bounded_decoder_replay) is not bool:
            raise ValueError("bounded decoder replay flag must be boolean")
        self.bounded_decoder_replay = bounded_decoder_replay

        def shared(name, shape, dtype, fill=0):
            value = torch.empty(shape, dtype=dtype).share_memory_()
            value.fill_(fill)
            self.fields[name] = value
            return value

        world, tokens, width = topology.world, topology.capacity, rope_tables[0].shape[1]
        if type(engram_k) is not int or engram_k <= 0 or engram_k % 256:
            raise ValueError("Engram width must be a positive multiple of the 256-wide hash head")
        shared("engram_ids", (world, 2 * tokens * engram_k // 256, 1), torch.int32, -1)
        shared("attention_counts", (world, 1), torch.int32)
        shared("moe_counts", (world,), torch.int32)
        shared("window_slots", (world, tokens), torch.int64, -1)
        shared("window_indices", (world, tokens, 128), torch.int32, -1)
        shared("window_restore_slots", (world, tokens), torch.int64, -1)
        for name in ("rope_cos", "rope_sin", "compressed_rope_cos", "compressed_rope_sin"):
            shared(name, (world, tokens, width), torch.float32)
        for name in ("c2a_compressed_rope_cos", "c2a_compressed_rope_sin"):
            shared(name, (world, tokens, width), torch.float32)
        for prefix in self.compressed_pages:
            block_tokens = 128
            # Columns cover one request's history; entries address the whole physical pool.
            table_pages = (max_seq_len + block_tokens - 1) // block_tokens
            for name, shape, dtype, fill in (
                ("position_ids", (world, tokens), torch.int32, 0),
                ("request_ids", (world, tokens), torch.int32, -1),
                ("query_start_loc", (world, max_requests + 1), torch.int32, 0),
                ("compressed_lens", (world, tokens), torch.int32, 0),
                ("compressed_slots", (world, tokens), torch.int64, -1),
                ("compressed_rope_positions", (world, tokens), torch.int32, -1),
                ("index_block_table", (world, max_requests, table_pages), torch.int32, -1),
                ("state_block_table", (world, max_requests, 1), torch.int32, -1),
            ):
                shared(prefix + "_" + name, shape, dtype, fill)
        self.tables = {}
        for prefix, pair in (("", rope_tables), ("compressed_", compressed_rope_tables)):
            for suffix, value in zip(("cos", "sin"), pair):
                target = shared(prefix + "freqs_" + suffix,
                                (world, max_seq_len, width), torch.float32)
                target.copy_(value[:max_seq_len].unsqueeze(0).expand_as(target))
            self.tables[prefix] = pair
        for suffix, base, compressed in zip(("cos", "sin"), rope_tables,
                                             compressed_rope_tables):
            tables = shared("full_freqs_" + suffix,
                            (world, 2, max_seq_len, width), torch.float32)
            tables[:, 0].copy_(base[:max_seq_len])
            tables[:, 1].copy_(compressed[:max_seq_len])
        if full_hidden_size is not None:
            shared("full_embedding", (world, tokens, full_hidden_size), torch.bfloat16)
            shared("full_embedding_ids", (world, tokens), torch.int64)
            shared("full_initial_pre", (world, tokens, 4), torch.float32)
            shared("full_identity_rows", (world, tokens), torch.int32, -1)
            shared("full_counts", (world, 2), torch.int32)
            shared("full_replay_rows", (world, tokens), torch.int32, -1)
            shared("full_position_ids", (world, 2, tokens), torch.int32, -1)
            shared("full_window_slots", (world, 2, tokens), torch.int64, -1)
            shared("full_window_indices", (world, 2, tokens, 128), torch.int32, -1)
            shared("full_token_requests", (world, 2, tokens), torch.int32, -1)
            shared("full_query_starts", (world, 2, max_requests + 1), torch.int32)
            shared("full_logit_rows", (world, 16), torch.int32, -1)
            hist_cap_max = max(1, max_requests * 127)
            main_cap_max = max(1, max_requests * max_seq_len)
            map_rows = max(1, c2a_pages * 64, c1a_pages * 128)
            shared("full_history_slots_buf", (world * 2 * hist_cap_max,), torch.int32, -1)
            shared("full_main_slots_buf", (world * 2 * 2 * main_cap_max,), torch.int32, -1)
            shared("full_main_map", (world, 2, 2, map_rows), torch.int32, -1)
            self._history_slots_view = self.fields["full_history_slots_buf"][:world * 2].view(world, 2, 1)
            self._main_slots_view = self.fields["full_main_slots_buf"][:world * 2 * 2].view(world, 2, 2, 1)
        else:
            self._history_slots_view = None
            self._main_slots_view = None
        if dspark_hidden_size is not None:
            shared("dspark_target_hidden", (world, tokens, dspark_hidden_size), torch.bfloat16)
        if self.dspark_prefill:
            shared("draft_num_tokens", (world, 1), torch.int32, 0)
            shared("draft_context_slots", (world, DSPARK_DRAFT_LAYERS, tokens), torch.int64, -1)
            shared("draft_context_rope_cos", (world, tokens, width), torch.float32, 0)
            shared("draft_context_rope_sin", (world, tokens, width), torch.float32, 0)

    @property
    def inherited_host_tensors(self):
        return tuple(self.fields.values())

    def _compressed_rope_rows(self, positions):
        cos, sin = self.tables["compressed_"]
        active = positions >= 0
        if bool((positions[active] >= cos.shape[0]).any()):
            raise ValueError("compressed RoPE position exceeds the lib table")
        result_cos = torch.ones((*positions.shape, cos.shape[1]), dtype=torch.float32)
        result_sin = torch.zeros_like(result_cos)
        result_cos[active] = cos[positions[active].long()]
        result_sin[active] = sin[positions[active].long()]
        return result_cos, result_sin

    def stage(self, step, engram=None):
        # DP8 at the maximum 4096-row capacity needs 33 MiB of SWA scratch.
        with profile_span('v41.PrefillMetadataResources.stage', cat='v41.host', level='verbose'):
            swa = prepare_swa_window_metadata(
                step, self.topology, cache_pages=self.window_pages, max_prepare_bytes=64 << 20,
                scratch_base=self.window_scratch_base if step.phase == "prefill" else None)
            self.fields["window_slots"].copy_(swa.window_slots)
            self.fields["window_indices"].copy_(swa.window_indices)
            self.fields["window_restore_slots"].copy_(swa.window_restore_slots)
            cos, sin = gather_swa_rope_rows(
                swa, self.tables[""], max_prepare_bytes=64 << 20)
            self.fields["rope_cos"].copy_(cos)
            self.fields["rope_sin"].copy_(sin)
            attention, moe = self.topology.counts(swa.group_counts)
            self.fields["attention_counts"][:, 0].copy_(torch.tensor(attention, dtype=torch.int32))
            self.fields["moe_counts"].copy_(torch.tensor(moe, dtype=torch.int32))
            if engram is not None:
                engram.stage_ids(self.fields["engram_ids"], step, self.topology)
            for prefix, ratio in (("c2a", 2), ("c1a", 1)):
                metadata = prepare_compressed_metadata(
                    step, self.topology, ratio=ratio, compressed_group=prefix,
                    cache_pages=self.compressed_pages[prefix], max_requests=self.max_requests,
                    state_blocks=self.max_requests,
                )
                if metadata.group_counts != swa.group_counts:
                    raise ValueError("SWA and compressed metadata token layouts disagree")
                for name in ("position_ids", "request_ids", "query_start_loc", "compressed_lens",
                             "compressed_slots", "compressed_rope_positions", "state_block_table"):
                    self.fields[prefix + "_" + name].copy_(getattr(metadata, name))
                table = self.fields[prefix + "_index_block_table"]
                source = metadata.index_block_table
                if source.shape[2] > table.shape[2]:
                    raise ValueError("compressed page table exceeds its pre-fork capacity")
                table.fill_(-1)
                table[:, :, :source.shape[2]].copy_(source)
                rows = self._compressed_rope_rows(metadata.compressed_rope_positions)
                if prefix == "c2a":
                    self.fields["c2a_compressed_rope_cos"].copy_(rows[0])
                    self.fields["c2a_compressed_rope_sin"].copy_(rows[1])
                else:
                    self.fields["compressed_rope_cos"].copy_(rows[0])
                    self.fields["compressed_rope_sin"].copy_(rows[1])
            return swa.group_counts

    def stage_full(self, step, embeddings, engram=None):
        """Lower one chunk into the two-stage lib prefill ABI using scheduler pages."""
        with profile_span('v41.PrefillMetadataResources.stage_full', cat='v41.host', level='verbose'):
            if self.full_hidden_size is None:
                raise ValueError("full prefill staging was not allocated before worker startup")
            if embeddings.shape[-1] != self.full_hidden_size:
                raise ValueError("full prefill embedding width disagrees with the checkpoint")
            counts = self.stage(step, engram)
            packed = prepare_segment_inputs(embeddings, step, self.topology)
            f = self.fields
            f["full_embedding"].zero_()
            active = packed.row_indices >= 0
            f["full_embedding"][active] = embeddings[packed.row_indices[active]]
            f["full_embedding_ids"].copy_(
                torch.arange(self.topology.capacity, dtype=torch.int64).expand(self.topology.world, -1))
            f["full_initial_pre"].zero_()
            f["full_initial_pre"][:, :, 0] = 1
            f["full_identity_rows"].fill_(-1)
            f["full_replay_rows"].fill_(-1)
            f["full_counts"].zero_()
            replay_plan = None
            if self.bounded_decoder_replay:
                replay_plan = plan_decoder_replay_batch(step.requests, self.topology.dp)
                _LOG.info(
                    "V4.1 bounded prefill replay: encoder=%s decoder=%s rows=%s",
                    replay_plan.encoder_counts, replay_plan.decoder_counts,
                    replay_plan.replay_rows,
                )
            self.decoder_replay_plan = replay_plan
            for rank, count in enumerate(counts):
                dp_rank = rank // self.topology.tp
                decoder_count = (replay_plan.decoder_counts[dp_rank]
                                 if replay_plan is not None else count)
                f["full_counts"][rank] = torch.tensor((count, decoder_count), dtype=torch.int32)
                f["full_identity_rows"][rank, :count] = torch.arange(count, dtype=torch.int32)
                rows = (replay_plan.replay_rows[dp_rank]
                        if replay_plan is not None else tuple(range(count)))
                if len(rows) != decoder_count:
                    raise RuntimeError("decoder replay row count disagrees with stage metadata")
                if rows:
                    f["full_replay_rows"][rank, :decoder_count] = torch.tensor(rows, dtype=torch.int32)
            for stage, family in enumerate(("c2a", "c1a")):
                f["full_position_ids"][:, stage].copy_(f[family + "_position_ids"])
                f["full_window_slots"][:, stage].copy_(f["window_slots"])
                f["full_window_indices"][:, stage].copy_(f["window_indices"])
                f["full_token_requests"][:, stage].copy_(f[family + "_request_ids"])
                f["full_query_starts"][:, stage].copy_(f[family + "_query_start_loc"])
            if replay_plan is not None:
                # Decoder metadata follows replay_rows, rather than the full
                # current chunk. Keep per-request query boundaries packed in
                # the same order as the scheduler's request list. The SWA
                # window is clipped at each request's fixed replay origin.
                f["full_position_ids"][:, 1].fill_(-1)
                f["full_window_slots"][:, 1].fill_(-1)
                f["full_window_indices"][:, 1].fill_(-1)
                f["full_token_requests"][:, 1].fill_(-1)
                f["full_query_starts"][:, 1].zero_()
                encoder_offsets = [0] * self.topology.dp
                decoder_offsets = [0] * self.topology.dp
                for request_index, (request, request_plan) in enumerate(zip(
                        step.requests, replay_plan.request_plans, strict=True)):
                    dp_rank = request.partition
                    source_rows = [encoder_offsets[dp_rank] + row
                                   for row in request_plan.replay_rows]
                    start = decoder_offsets[dp_rank]
                    end = start + len(source_rows)
                    for rank in range(dp_rank * self.topology.tp,
                                      (dp_rank + 1) * self.topology.tp):
                        if source_rows:
                            source = torch.tensor(source_rows, dtype=torch.long)
                            target = slice(start, end)
                            f["full_position_ids"][rank, 1, target] = f["c1a_position_ids"][rank, source]
                            f["full_window_slots"][rank, 1, target] = f["window_slots"][rank, source]
                            f["full_token_requests"][rank, 1, target] = f["c1a_request_ids"][rank, source]
                            for output_row, source_row in enumerate(source_rows, start=start):
                                position = int(f["c1a_position_ids"][rank, source_row])
                                window = f["window_indices"][rank, source_row]
                                full_start = max(
                                    0, request.shared_prefix_tokens - 128, position - 127)
                                drop = max(0, request_plan.replay_start - full_start)
                                valid = window[window >= 0]
                                bounded = valid[drop:]
                                f["full_window_indices"][rank, 1, output_row].fill_(-1)
                                f["full_window_indices"][rank, 1, output_row, :bounded.numel()] = bounded
                    decoder_offsets[dp_rank] = end
                    encoder_offsets[dp_rank] += len(request.token_ids)
                    for rank in range(dp_rank * self.topology.tp,
                                      (dp_rank + 1) * self.topology.tp):
                        # Query starts are local to each DP rank; derive the
                        # request's ordinal within that rank from prior rows.
                        ordinal = sum(1 for prior in step.requests[:request_index]
                                      if prior.partition == dp_rank) + 1
                        f["full_query_starts"][rank, 1, ordinal] = decoder_offsets[dp_rank]
            # Build #2047 prefill workspace plans (history_slots, main_slots,
            # main_map, tail-only window_slots, and kv_work window_indices) for
            # both stages, aligned across all ranks and both stages.
            dp_reqs: list[list[tuple[RequestSlice, object | None]]] = [
                [] for _ in range(self.topology.dp)
            ]
            for req_idx, request in enumerate(step.requests):
                req_plan = replay_plan.request_plans[req_idx] if replay_plan is not None else None
                dp_reqs[request.partition].append((request, req_plan))
            stage_specs: dict[tuple[int, int], tuple[list[int], list[int], list[int]]] = {}
            hist_cap = 1
            main_cap = 1
            for dp_rank, entries in enumerate(dp_reqs):
                enc_lens = [len(req.token_ids) for req, _ in entries]
                enc_ends = [req.end for req, _ in entries]
                enc_retained = [
                    min(req.start, 127)
                    if req.shared_prefix_tokens == 0
                    else max(0, min(req.start - max(0, req.shared_prefix_tokens - 128), 127))
                    for req, _ in entries
                ]
                stage_specs[(dp_rank, 0)] = (enc_lens, enc_retained, enc_ends)
                hist_cap = max(hist_cap, sum(enc_retained))
                main_cap = max(main_cap, sum(end // 2 for end in enc_ends), sum(enc_ends))
                if replay_plan is None:
                    stage_specs[(dp_rank, 1)] = (enc_lens, enc_retained, enc_ends)
                else:
                    dec_lens = [len(plan.replay_rows) for _, plan in entries]
                    dec_retained = []
                    row_cursor = 0
                    sample_rank = dp_rank * self.topology.tp
                    for dec_len in dec_lens:
                        if dec_len == 0:
                            dec_retained.append(0)
                        else:
                            first_live = int((f["full_window_indices"][sample_rank, 1, row_cursor] >= 0).sum())
                            dec_retained.append(max(0, first_live - 1))
                        row_cursor += dec_len
                    stage_specs[(dp_rank, 1)] = (dec_lens, dec_retained, enc_ends)
                    hist_cap = max(hist_cap, sum(dec_retained))
            world = self.topology.world
            self._history_slots_view = f["full_history_slots_buf"][:world * 2 * hist_cap].view(
                world, 2, hist_cap,
            )
            self._history_slots_view.fill_(-1)
            self._main_slots_view = f["full_main_slots_buf"][:world * 2 * 2 * main_cap].view(
                world, 2, 2, main_cap,
            )
            self._main_slots_view.fill_(-1)
            f["full_main_map"].fill_(-1)
            for dp_rank in range(self.topology.dp):
                for stage in (0, 1):
                    q_lens, retained_counts, end_positions = stage_specs[(dp_rank, stage)]
                    for rank in range(dp_rank * self.topology.tp, (dp_rank + 1) * self.topology.tp):
                        f["full_window_slots"][rank, stage].copy_(
                            _prefill_store_tail(f["full_window_slots"][rank, stage], q_lens, window=128)
                        )
                        ws_indices, history = _make_prefill_swa_plan(
                            f["full_window_indices"][rank, stage], q_lens, retained_counts, hist_cap,
                        )
                        f["full_window_indices"][rank, stage].copy_(ws_indices)
                        self._history_slots_view[rank, stage].copy_(history)
                        for family_idx, (prefix, ratio) in enumerate((("c2a", 2), ("c1a", 1))):
                            _fill_prefill_main_plan(
                                self._main_slots_view[rank, stage, family_idx],
                                f["full_main_map"][rank, stage, family_idx],
                                query_lens=q_lens,
                                end_positions=end_positions,
                                block_table=f[prefix + "_index_block_table"][rank],
                                ratio=ratio,
                            )
            f["full_logit_rows"].fill_(-1)
            stage_draft = "draft_context_slots" in f
            if stage_draft:
                f["draft_num_tokens"].zero_()
                f["draft_context_slots"].fill_(-1)
                f["draft_context_rope_cos"].zero_()
                f["draft_context_rope_sin"].zero_()
            per_rank = [0] * self.topology.world
            rows_per_rank = [0] * self.topology.world
            cos_table, sin_table = self.tables[""]
            request_index = 0
            for request in step.requests:
                rank = request.partition
                slot = per_rank[rank]
                if slot >= 16:
                    raise ValueError("full prefill supports at most 16 output requests per rank")
                plan = replay_plan.request_plans[request_index] if replay_plan is not None else None
                # Decoder rows (and therefore logits and DSpark target taps)
                # follow replay_rows rather than the full Encoder chunk.
                row_offset = rows_per_rank[rank]
                count = plan.decoder_count if plan is not None else len(request.token_ids)
                if count:
                    f["full_logit_rows"][rank, slot] = row_offset + count - 1
                if stage_draft:
                    if self.topology.tp != 1:
                        raise ValueError("DSpark prefill draft context KV requires TP1")
                    state_slot = request.state_slot
                    if not 0 <= state_slot < DSPARK_MAX_BATCH_PER_DP:
                        raise ValueError("DSpark prefill state slot exceeds draft cache capacity")
                    draft_rows = dspark_draft_context_rows(request, plan, row_offset)
                    if draft_rows is not None:
                        row_slice, positions = draft_rows
                        draft_slots = (
                            (state_slot * 3 + (positions // DSPARK_WINDOW) % 3) * DSPARK_WINDOW
                            + (positions % DSPARK_WINDOW)
                        )
                        f["draft_context_slots"][rank, :, row_slice] = draft_slots.unsqueeze(0)
                        f["draft_context_rope_cos"][rank, row_slice].copy_(cos_table[positions])
                        f["draft_context_rope_sin"][rank, row_slice].copy_(sin_table[positions])
                        f["draft_num_tokens"][rank, 0] += positions.numel()
                rows_per_rank[rank] += count
                per_rank[rank] += 1
                request_index += 1
            return counts, packed

    def full_arguments(self):
        if self.full_hidden_size is None:
            raise ValueError("full prefill staging was not allocated")
        f = self.fields
        names = {
            "embedding": "full_embedding", "embedding_ids": "full_embedding_ids",
            "initial_pre": "full_initial_pre", "identity_rows": "full_identity_rows",
            "counts": "full_counts", "replay_rows": "full_replay_rows",
            "logit_rows": "full_logit_rows",
            "position_ids": "full_position_ids", "freqs_cos": "full_freqs_cos",
            "freqs_sin": "full_freqs_sin", "window_slots": "full_window_slots",
            "window_indices": "full_window_indices",
            "main_map": "full_main_map",
            "token_to_req_indices": "full_token_requests",
            "query_start_loc": "full_query_starts",
            "c2a_index_block_table": "c2a_index_block_table",
            "c1a_index_block_table": "c1a_index_block_table",
            "c2a_compressed_slots": "c2a_compressed_slots",
            "c1a_compressed_slots": "c1a_compressed_slots",
            "state_block_table": "c2a_state_block_table",
        }
        for name in (
            "engram_ids", "dspark_target_hidden", "draft_num_tokens",
            "draft_context_slots", "draft_context_rope_cos", "draft_context_rope_sin",
        ):
            if name in f:
                names[name] = name
        result = {name: f[source] for name, source in names.items()}
        result["history_slots"] = self._history_slots_view
        result["main_slots"] = self._main_slots_view
        return result

    def dynamic_full_arguments(self):
        """Return per-step contiguous shared-memory views for dynamic prefill plans."""
        if self._history_slots_view is None or self._main_slots_view is None:
            return {}
        return {
            "history_slots": self._history_slots_view,
            "main_slots": self._main_slots_view,
        }

# final_output_resources
@dataclass(frozen=True)
class FinalOutputHostResources:
    norm_weight: torch.Tensor
    head_weight: torch.Tensor
    logit_row_indices: torch.Tensor
    logits: torch.Tensor
    sampled_ids: torch.Tensor
    sampling_temperatures: torch.Tensor
    sampling_top_ks: torch.Tensor
    sampling_top_ps: torch.Tensor
    sampling_seeds: torch.Tensor
    sampling_positions: torch.Tensor

    @property
    def inherited_host_tensors(self):
        return self.norm_weight, self.head_weight

    @property
    def all_host_tensors(self):
        return (self.norm_weight, self.head_weight, self.logit_row_indices,
                self.logits, self.sampled_ids, self.sampling_temperatures,
                self.sampling_top_ks, self.sampling_top_ps, self.sampling_seeds,
                self.sampling_positions)


def load_final_output_host_resources(model_dir, topology: SegmentTopology, *,
                                     max_logit_rows: int = 16, chunk_rows: int = 64,
                                     max_host_bytes: int = 16 << 30) -> FinalOutputHostResources:
    """Load one LM-head TP vocabulary shard at a time before the worker forks."""
    if (not isinstance(topology, SegmentTopology) or topology.tp != 1
            or topology.dp not in (4, 8)):
        raise ValueError("V4.1 final output requires TP1/DP4 or TP1/DP8 placement")
    if any(type(value) is not int or value <= 0 for value in
           (max_logit_rows, chunk_rows, max_host_bytes)):
        raise ValueError("final output capacities and memory budget must be positive")
    lm_head_tp = topology.lm_head_tp
    loader = V41WeightLoader(model_dir, tp_size=lm_head_tp, tp_rank=0,
                             ep_size=topology.world, ep_rank=0)
    vocab, hidden = loader.config.vocab_size, loader.config.hidden_size
    if vocab % lm_head_tp:
        raise ValueError("LM-head vocabulary must divide LM-head TP size")
    shard_rows = vocab // lm_head_tp
    sampled_pad = 8
    required_bytes = (topology.world * shard_rows * hidden * 2
                      + topology.world * hidden * 2
                      + topology.world * max_logit_rows * vocab * 4
                      + topology.world * max_logit_rows * (1 + sampled_pad) * 4
                      + topology.world * max_logit_rows * (2 * 4 + 3 * 4))
    if required_bytes > max_host_bytes:
        raise ValueError(f"final output host buffers require {required_bytes} bytes")

    norm = torch.empty((topology.world, hidden), dtype=torch.bfloat16).share_memory_()
    head = torch.empty((topology.world, hidden, shard_rows), dtype=torch.bfloat16).share_memory_()
    indices = torch.full((topology.world, max_logit_rows), -1, dtype=torch.int32).share_memory_()
    logits = torch.zeros((topology.world, max_logit_rows, vocab), dtype=torch.float32).share_memory_()
    sampled = torch.full((topology.world, max_logit_rows, sampled_pad), -1,
                         dtype=torch.int32).share_memory_()
    # Default to greedy for rows without a request sampling policy.
    sampling_temperatures = torch.zeros((topology.world, max_logit_rows), dtype=torch.float32).share_memory_()
    sampling_top_ks = torch.full((topology.world, max_logit_rows), vocab, dtype=torch.int32).share_memory_()
    sampling_top_ps = torch.ones((topology.world, max_logit_rows), dtype=torch.float32).share_memory_()
    sampling_seeds = torch.zeros((topology.world, max_logit_rows), dtype=torch.int32).share_memory_()
    sampling_positions = torch.zeros((topology.world, max_logit_rows), dtype=torch.int32).share_memory_()

    norm_value = loader.load("norm.weight").weight
    if norm_value.dtype != torch.bfloat16 or tuple(norm_value.shape) != (hidden,):
        raise ValueError("checkpoint final Norm weight disagrees with the lib output ABI")
    norm.copy_(norm_value.expand_as(norm))
    from models.deepseek_v4_1_flash.quant import pack_bf16_nz

    for tp_rank in range(lm_head_tp):
        rank_loader = (loader if tp_rank == 0 else V41WeightLoader(
            model_dir, tp_size=lm_head_tp, tp_rank=tp_rank,
            ep_size=topology.world, ep_rank=tp_rank))
        for start in range(0, shard_rows, chunk_rows):
            stop = min(start + chunk_rows, shard_rows)
            value = rank_loader.load_rows("head.weight", start, stop).weight
            if value.dtype != torch.bfloat16 or tuple(value.shape) != (stop - start, hidden):
                raise ValueError("checkpoint LM-head shard disagrees with the lib output ABI")
            head[tp_rank, :, start:stop].copy_(value.t())
        head[tp_rank].copy_(pack_bf16_nz(head[tp_rank]))
    for group in range(1, topology.world // lm_head_tp):
        for tp_rank in range(lm_head_tp):
            head[group * lm_head_tp + tp_rank].copy_(head[tp_rank])
    return FinalOutputHostResources(
        norm, head, indices, logits, sampled, sampling_temperatures,
        sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
    )


class FinalOutputWeights:
    """Keep output weights and optional decode logits resident.

    The host resources must exist before the shared DistributedWorker forks.
    The caller owns and closes the worker after this runtime releases its tensors.
    """

    def __init__(self, worker, topology: SegmentTopology, host: FinalOutputHostResources, *, device_logits=False):
        if not isinstance(host, FinalOutputHostResources) or not isinstance(topology, SegmentTopology):
            raise ValueError("final output requires host resources and a segment topology")
        world = topology.world
        if any(not tensor.is_shared() for tensor in host.all_host_tensors):
            raise ValueError("final output host buffers must be shared before worker creation")
        if (host.norm_weight.dtype != torch.bfloat16 or host.norm_weight.shape != (world, host.head_weight.shape[1])
                or host.head_weight.dtype != torch.bfloat16 or host.head_weight.shape[0] != world
                or host.logit_row_indices.dtype != torch.int32 or host.logit_row_indices.shape != (world, 16)
                or host.logits.dtype != torch.float32
                or host.logits.shape != (world, 16, host.head_weight.shape[-1] * topology.lm_head_tp)
                or host.sampled_ids.dtype != torch.int32 or host.sampled_ids.shape != (world, 16, 8)
                or host.sampling_temperatures.dtype != torch.float32
                or host.sampling_temperatures.shape != (world, 16)
                or host.sampling_top_ks.dtype != torch.int32
                or host.sampling_top_ks.shape != (world, 16)
                or host.sampling_top_ps.dtype != torch.float32
                or host.sampling_top_ps.shape != (world, 16)
                or host.sampling_seeds.dtype != torch.int32
                or host.sampling_seeds.shape != (world, 16)
                or host.sampling_positions.dtype != torch.int32
                or host.sampling_positions.shape != (world, 16)):
            raise ValueError("final output host buffers disagree with the lib TP1/DP ABI")
        self.worker, self.host, self.topology = worker, host, topology
        self._resident = []
        try:
            self.norm_weight = worker.alloc_stacked_tensor(host.norm_weight)
            self._resident.append(self.norm_weight)
            self.head_weight = worker.alloc_stacked_tensor(host.head_weight)
            self._resident.append(self.head_weight)
            self.device_logits = None
            if device_logits:
                self.device_logits = alloc_device_buffer(worker, host.logits.shape, host.logits.dtype, stacked=True)
                self._resident.append(self.device_logits)
            self.sampling_temperatures = worker.alloc_stacked_tensor(host.sampling_temperatures)
            self._resident.append(self.sampling_temperatures)
            self.sampling_top_ks = worker.alloc_stacked_tensor(host.sampling_top_ks)
            self._resident.append(self.sampling_top_ks)
            self.sampling_top_ps = worker.alloc_stacked_tensor(host.sampling_top_ps)
            self._resident.append(self.sampling_top_ps)
            self.sampling_seeds = worker.alloc_stacked_tensor(host.sampling_seeds)
            self._resident.append(self.sampling_seeds)
            self.sampling_positions = worker.alloc_stacked_tensor(host.sampling_positions)
            self._resident.append(self.sampling_positions)
        except BaseException:
            self.close()
            raise

    def close(self):
        for tensor in reversed(self._resident):
            self.worker.free_stacked_tensor(tensor)
        self._resident.clear()


class PrefillForwardSegment:
    """Run the lib's complete 40-layer prefill using resident decode weights."""

    def __init__(self, worker, program, param_names, run_config, topology,
                 weights, metadata, cache, final, engram=None, *,
                 dspark_weights=None, dspark_cache=None):
        self.worker, self.program = worker, program
        self.param_names = tuple(param_names)
        self.run_config, self.metadata = run_config, metadata
        self.failed = False
        self._owned = []
        try:
            self.residual = alloc_device_buffer(
                worker, (topology.world, topology.local_capacity, 4,
                         final.host.head_weight.shape[1]), torch.float32, stacked=True)
            self._owned.append(self.residual)
            self.pre_mix = alloc_device_buffer(
                worker, (topology.world, topology.local_capacity, 4),
                torch.float32, stacked=True)
            self._owned.append(self.pre_mix)
            self.arguments = dict(
                metadata.full_arguments(),
                **{
                    name: weights.full(name)
                    for name in weights.layout_names
                    if name not in _PACKED_QKV_FIELDS
                },
                **cache.prefill_full_views(),
                final_norm_weight=final.norm_weight, lm_head_weight=final.head_weight,
                x_hc_out=self.residual, pre_mix_out=self.pre_mix,
                logits=final.host.logits, sampled_ids=final.host.sampled_ids,
            )
            if ("dspark_target_hidden" in self.param_names
                    and "dspark_target_hidden" not in self.arguments):
                self.dspark_target_hidden = alloc_device_buffer(
                    worker, (topology.world, topology.local_capacity, DSPARK_MAIN_HIDDEN_SIZE),
                    torch.bfloat16, stacked=True)
                self._owned.append(self.dspark_target_hidden)
                self.arguments["dspark_target_hidden"] = self.dspark_target_hidden
            else:
                self.dspark_target_hidden = None
            if "draft_window_cache" in self.param_names:
                if dspark_weights is None or dspark_cache is None:
                    raise MissingCompositeInterface(
                        "V4.1 DSpark prefill requires resident draft weights and cache"
                    )
                self.arguments.update(
                    draft_main_proj_weight=dspark_weights.full("main_proj_weight"),
                    draft_main_proj_scale=dspark_weights.full("main_proj_scale"),
                    draft_main_norm_weight=dspark_weights.full("main_norm_weight"),
                    draft_wkv=dspark_weights.full("wkv"),
                    draft_wkv_scale=dspark_weights.full("wkv_scale"),
                    draft_kv_norm_weight=dspark_weights.full("kv_norm_weight"),
                    draft_window_cache=dspark_cache.window_cache,
                )
            # Keep the binding readable against one older cached prefill
            # artifact while the source tree tracks the current lib ABI.
            for name in _SAMPLING_INPUTS:
                if name in self.param_names:
                    self.arguments[name] = getattr(final, name)
            if engram is not None and "engram_ids" in param_names:
                self.arguments.update(engram_ids=metadata.fields["engram_ids"],
                                      engram_wkv=engram.wkv,
                                      engram_wkv_scale=engram.wkv_scale,
                                      engram_weight=engram.weight)
            elif "engram_ids" not in param_names:
                self.arguments.pop("engram_ids", None)
            _bind_engram_window_arguments(self.arguments, self.param_names, engram, phase="prefill")
            if len(self.param_names) != len(set(self.param_names)) or set(self.param_names) != set(self.arguments):
                missing = sorted(set(self.param_names) - set(self.arguments))
                extra = sorted(set(self.arguments) - set(self.param_names))
                raise ValueError(
                    f"lib full prefill ABI differs from the serving binding: "
                    f"missing={missing} extra={extra}"
                )
        except BaseException:
            self.close()
            raise

    def run(self, *, sampling_inputs=None):
        with profile_span('v41.PrefillForwardSegment.run', cat='v41.host', level='verbose'):
            if self.failed:
                raise RuntimeError("full prefill failed; recreate the worker before reuse")
            if not getattr(self.worker, "_persistent", False) or not hasattr(
                self.worker, "_reset_persistent_windows"
            ):
                raise RuntimeError("full prefill requires a persistent worker")
            previous_reset = self.worker._reset_persistent_windows
            self.worker._reset_persistent_windows = False
            try:
                arguments = dict(self.arguments)
                arguments.update(self.metadata.dynamic_full_arguments())
                if sampling_inputs is not None:
                    arguments.update(sampling_inputs)
                with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
                    self.worker.run(self.program.compiled,
                                    *(arguments[name] for name in self.param_names),
                                    config=self.run_config)
            except BaseException:
                self.failed = True
                raise
            finally:
                self.worker._reset_persistent_windows = previous_reset
            return LayerState(self.residual, self.pre_mix, "tp_local_token")

    def close(self):
        for tensor in reversed(self._owned):
            self.worker.free_stacked_tensor(tensor)
        self._owned.clear()


class _DSparkProjectionWeights(StackedDeviceTensor):
    """Resolve the compiler's singleton rank slice to one resident NZ shard."""

    def __init__(self, worker, shards, shape, worker_ids):
        from pypto.ir.param_info import block_nz_shape

        super().__init__(shards, shape, worker_ids)
        blocked_shape = tuple(block_nz_shape(shape[1:], self.dtype))
        self._blocked_views = tuple(
            worker.view_tensor(shard, blocked_shape, worker_id=rank)
            for shard, rank in zip(self.shards, self.worker_ids, strict=True)
        )

    def __getitem__(self, index):
        if isinstance(index, tuple) and index and isinstance(index[0], slice):
            rank = index[0]
            if (type(rank.start) is int and 0 <= rank.start < len(self.shards)
                    and rank.stop == rank.start + 1 and rank.step in (None, 1)):
                view = self._blocked_views[rank.start]
                full_axes = tuple(slice(0, size) for size in view.shape[1:])
                if index[1:] == full_axes:
                    return view
        return super().__getitem__(index)


class ResidentDSparkWeights:
    """Upload deferred DSpark weights one EP rank and layer at a time.

    The checkpoint contract deliberately exposes bounded ``load_layer_packed``
    reads.  Keep that property here: the worker owns the final ``[EP, 3, ...]``
    tensors while only one rank/layer temporary exists on the host.
    """

    def __init__(self, worker, model_dir, world, *, native_moe=False):
        from .dspark_weights import V41DSparkWeightContract
        from .weight_loader import V41WeightLoader

        self.worker = worker
        self.tensors = {}
        self._owned = []
        contracts = [
            V41DSparkWeightContract(V41WeightLoader(
                model_dir, tp_size=1, tp_rank=0, ep_size=world, ep_rank=rank,
                max_load_bytes=512 << 20, native_moe=native_moe,
            )) for rank in range(world)
        ]
        copy_pool = ThreadPoolExecutor(max_workers=world) if world > 1 else None
        try:
            # Heads are replicated over EP.  Read them once and upload one copy
            # to every rank; the three draft layers remain rank-local.
            heads = contracts[0].load_heads().tensors
            for name, value in heads.items():
                shards = []
                for rank in range(world):
                    shard = worker.alloc_tensor(tuple(value.shape), value.dtype, worker_id=rank)
                    self._owned.append((rank, shard))
                    shards.append(shard)
                self._copy_all_ranks(worker, shards, value, copy_pool=copy_pool)
                shape, worker_ids = (world, *value.shape), tuple(range(world))
                if name == "main_proj_weight":
                    self.tensors[name] = _DSparkProjectionWeights(worker, shards, shape, worker_ids)
                else:
                    self.tensors[name] = StackedDeviceTensor(shards, shape, worker_ids)

            layer_shapes = {}
            layer_handles = {}
            # Stream one draft layer at a time across EP ranks, overlapping
            # rank-local packing and per-rank H2D transfers.
            for layer in range(3):
                if copy_pool is not None:
                    per_rank_packed = list(copy_pool.map(
                        lambda contract: contract.load_layer_packed(layer).tensors, contracts,
                    ))
                else:
                    per_rank_packed = [contracts[0].load_layer_packed(layer).tensors]
                copy_jobs = []
                for rank, packed in enumerate(per_rank_packed):
                    for name, value in packed.items():
                        shape = tuple(value.shape)
                        previous = layer_shapes.get(name)
                        if previous is not None and previous != (shape, value.dtype):
                            raise ValueError(f"DSpark rank/layer shape mismatch for {name}")
                        layer_shapes[name] = (shape, value.dtype)
                        handles = layer_handles.setdefault(name, [None] * world)
                        if handles[rank] is None:
                            handles[rank] = worker.alloc_tensor(
                                (3, *shape), value.dtype, worker_id=rank)
                            self._owned.append((rank, handles[rank]))
                        copy_jobs.append((
                            handles[rank], value, rank,
                            layer * value.numel() * value.element_size(),
                        ))
                if copy_pool is not None:
                    by_rank = [[] for _ in range(world)]
                    for job in copy_jobs:
                        by_rank[job[2]].append(job)

                    def _upload_rank(jobs):
                        for dst, src, rank, offset in jobs:
                            self._copy(worker, dst, src, rank, offset=offset)

                    for _ in copy_pool.map(_upload_rank, by_rank):
                        pass
                    by_rank.clear()
                    job = None
                else:
                    for dst, src, rank, offset in copy_jobs:
                        self._copy(worker, dst, src, rank, offset=offset)
                packed = value = None
                del per_rank_packed, copy_jobs
            for name, (shape, dtype) in layer_shapes.items():
                handles = layer_handles[name]
                if any(handle is None for handle in handles):
                    raise ValueError(f"DSpark layer field {name} was not loaded for every EP rank")
                self.tensors[name] = StackedDeviceTensor(
                    tuple(handles), (world, 3, *shape), tuple(range(world)))
        except BaseException:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)
            self.close()
            raise
        finally:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)

    @classmethod
    def _copy_all_ranks(cls, worker, shards, source, *, offset=0, copy_pool=None):
        if copy_pool is not None:
            def _copy_rank(rank_and_shard):
                rank, shard = rank_and_shard
                cls._copy(worker, shard, source, rank, offset=offset)

            for _ in copy_pool.map(_copy_rank, enumerate(shards)):
                pass
        else:
            for rank, shard in enumerate(shards):
                cls._copy(worker, shard, source, rank, offset=offset)

    @staticmethod
    def _copy(worker, destination, source, rank, *, offset=0):
        destination_ptr = destination.data_ptr
        if callable(destination_ptr):
            destination_ptr = destination_ptr()
        worker.copy_to(
            destination_ptr, source.data_ptr(), source.numel() * source.element_size(),
            dst_offset=offset, worker_id=rank,
        )

    def full(self, name):
        return self.tensors[name]

    def close(self):
        for rank, tensor in reversed(self._owned):
            self.worker.free_tensor(tensor, worker_id=rank)
        self._owned.clear()
        self.tensors.clear()


class ResidentDSparkEmbedding:
    """Stream the full target embedding into one device shard per EP rank."""

    def __init__(self, worker, model_dir, world, *, chunk_rows=2048):
        from pypto.runtime import StackedDeviceTensor
        from .weight_loader import V41WeightLoader

        self.worker = worker
        self._owned = []
        first = V41WeightLoader(model_dir, tp_size=1, tp_rank=0, ep_size=world, ep_rank=0)
        vocab, hidden = first.config.vocab_size, first.config.hidden_size
        shards = []
        copy_pool = ThreadPoolExecutor(max_workers=world) if world > 1 else None
        try:
            for rank in range(world):
                shard = worker.alloc_tensor((vocab, hidden), torch.bfloat16, worker_id=rank)
                self._owned.append((rank, shard))
                shards.append(shard)
            row_bytes = hidden * 2
            for start in range(0, vocab, chunk_rows):
                stop = min(start + chunk_rows, vocab)
                value = first.load_rows("embed.weight", start, stop).weight
                if value.dtype != torch.bfloat16:
                    raise ValueError("DSpark target embedding must be BF16")
                ResidentDSparkWeights._copy_all_ranks(
                    worker, shards, value, offset=start * row_bytes, copy_pool=copy_pool,
                )
                del value
        except BaseException:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)
            self.close()
            raise
        finally:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)
        self.tensor = StackedDeviceTensor(tuple(shards), (world, vocab, hidden), tuple(range(world)))

    def close(self):
        for rank, tensor in reversed(self._owned):
            self.worker.free_tensor(tensor, worker_id=rank)
        self._owned.clear()
        self.tensor = None


class ResidentDSparkCache:
    """Private sliding-window KV pools for the three draft layers."""

    def __init__(self, worker, world, max_seq_len):
        from .dspark_resources import DSPARK_DRAFT_LAYERS, DSPARK_WINDOW
        from models.deepseek_v4_1_flash.config import WINDOW_CACHE_BYTES

        self.worker = worker
        blocks = DSPARK_MAX_BATCH_PER_DP * 3
        self.window_cache = alloc_device_buffer(
            worker, (world, DSPARK_DRAFT_LAYERS, blocks, DSPARK_WINDOW, 1, WINDOW_CACHE_BYTES),
            torch.uint8, stacked=True)

    def close(self):
        for name in ("window_cache",):
            tensor = getattr(self, name, None)
            if tensor is not None:
                self.worker.free_stacked_tensor(tensor)
                setattr(self, name, None)


@dataclass(frozen=True)
class _DSparkDeviceState:
    slot_ids: object
    generations: object
    tokens: object
    meta: object

    def __getitem__(self, name):
        return getattr(self, {"state_tokens": "tokens", "state_meta": "meta"}.get(name, name))


class ResidentDSparkBuffers:
    """Persistent device state, scratch, and RoPE buffers for proposal-first DSpark decode."""

    def __init__(self, worker, host_resources):
        from .dspark_resources import DSparkHostState

        self.worker = worker
        self.host = host_resources
        self._owned = []
        try:
            self.state = DSparkHostState(
                slot_ids=host_resources.state.slot_ids,
                generations=host_resources.state.generations,
                tokens=self._alloc(host_resources.state.tokens),
                meta=self._alloc(host_resources.state.meta),
            )
            self.decode_workspace = {
                name: self._alloc(host_resources.decode_workspace[name])
                for name in _DSPARK_RESIDENT_DECODE_SCRATCH
            }
            self.rope_tables = {
                name: self._alloc(value)
                for name, value in host_resources.rope_tables.items()
            }
        except BaseException:
            self.close()
            raise

    def _alloc(self, host):
        value = alloc_device_buffer(self.worker, tuple(host.shape), host.dtype, stacked=True)
        self._owned.append(value)
        self._copy(host, value)
        return value

    def _copy(self, host, device):
        if device is host:
            return
        for rank, shard in enumerate(device.shards):
            destination = shard.data_ptr
            if callable(destination):
                destination = destination()
            self.worker.copy_to(
                destination, host[rank].data_ptr(),
                host[rank].numel() * host.element_size(), dst_offset=0,
                worker_id=device.worker_ids[rank],
            )

    def _copy_slot_header(self, rank: int, slot: int) -> None:
        from .dspark_resources import _STATE_HEADER_WIDTH

        host = self.host.state
        tokens_row = host.tokens[rank, slot]
        tokens_bytes = tokens_row.numel() * tokens_row.element_size()
        tokens_shard = self.state.tokens.shards[rank]
        tokens_dst = tokens_shard.data_ptr() if callable(tokens_shard.data_ptr) else tokens_shard.data_ptr
        self.worker.copy_to(
            tokens_dst, tokens_row.data_ptr(), tokens_bytes,
            dst_offset=slot * tokens_bytes, worker_id=self.state.tokens.worker_ids[rank],
        )
        meta_row_bytes = host.meta.shape[2] * host.meta.element_size()
        meta_header = host.meta[rank, slot, :_STATE_HEADER_WIDTH]
        meta_shard = self.state.meta.shards[rank]
        meta_dst = meta_shard.data_ptr() if callable(meta_shard.data_ptr) else meta_shard.data_ptr
        self.worker.copy_to(
            meta_dst, meta_header.data_ptr(),
            meta_header.numel() * meta_header.element_size(),
            dst_offset=slot * meta_row_bytes, worker_id=self.state.meta.worker_ids[rank],
        )

    def initialize_slot(
        self, rank: int, slot: int, *, generation: int, prompt_length: int,
        anchor_token: int, position_limit: int, engram_history=None,
    ) -> None:
        self.host.state.initialize_slot(
            rank, slot, generation=generation, prompt_length=prompt_length,
            anchor_token=anchor_token, position_limit=position_limit,
            engram_history=engram_history,
        )
        self._copy_slot_header(rank, slot)

    def reset_slot(self, rank: int, slot: int, generation: int) -> None:
        self.host.state.reset_slot(rank, slot, generation=generation)
        self._copy_slot_header(rank, slot)

    def close(self):
        for tensor in reversed(self._owned):
            self.worker.free_stacked_tensor(tensor)
        self._owned.clear()


# resident_resources
# Names the Lib's proposal-first DSpark decode program exposes as resident
# device scratch. Only the tiny acceptance/width outputs return to the host.
_DSPARK_RESIDENT_DECODE_SCRATCH = frozenset((
    "x_hc", "pre_mix", "position_ids", "request_ids", "window_slots", "window_indices",
    "c2a_slots", "c1a_slots", "query_starts", "target_hidden_padded",
    "target_sampled_ids", "num_sampled", "anchor_ids", "first_query_positions",
    "context_slots", "context_rope_cos", "context_rope_sin", "query_rope_cos", "query_rope_sin",
    "draft_head_hidden", "draft_ids", "confidences", "committed",
))


class _DSparkOrchestratorRunner:
    """Adapt the lib's callable stage runner to resident serving resources."""

    def __init__(self, resources, phase="decode"):
        if phase != "decode":
            raise ValueError("DSpark proposal-first orchestrator only supports 'decode'")
        self.resources = resources
        self.expected = DECODE_STAGE_ORDER
        self.index = 0

    def __call__(self, _entry, arguments):
        if self.index >= len(self.expected):
            raise RuntimeError("V4.1 DSpark lib emitted more stages than its ABI")
        stage = self.expected[self.index]
        self.index += 1
        self.resources.dispatch_dspark(stage, arguments)

    def finish(self):
        if self.index != len(self.expected):
            raise RuntimeError(
                "V4.1 DSpark lib emitted an incomplete stage sequence: "
                f"{self.index}/{len(self.expected)}"
            )


class V41ResidentResources:
    """Own resident buffers and their shared host mappings until worker close.

    This is the resource lifetime for a production binding, not an executable
    binding by itself: the caller still has to lower every prefill/decode ABI
    argument and dispatch the compiled layer programs.
    """

    def __init__(self, programs, run_config, *, weight_bank, weight_layout, weight_slices, weight_param_names,
                 cache_plan, state_reset, page_resets, input_host, final_host,
                 prefill_host, topology, decode_head_program, decode_head_param_names,
                 engram_host=None,
                 decode_input_host=None, decode_host=None, worker_factory=make_segment_worker,
                 prefill_program=None, prefill_param_names=None, tail_program=None, tail_host=None,
                 dspark_programs=None, dspark_param_names=None, max_seq_len=None,
                 dspark_weight_contract=None, dspark_lowering_provider=None,
                 dspark_host_resources=None):
        if decode_host is not None and (decode_input_host is None or
                decode_host.topology != decode_input_host.topology):
            raise ValueError("decode metadata and input must share one TP-local topology")
        inherited = (input_host.inherited_host_tensors
                     + (() if decode_input_host is None else decode_input_host.inherited_host_tensors)
                     + prefill_host.inherited_host_tensors
                     + (() if tail_host is None else tail_host.inherited_host_tensors)
                     + (() if decode_host is None else decode_host.inherited_host_tensors)
                     + (() if engram_host is None else engram_host.inherited_host_tensors)
                     + final_host.all_host_tensors
                     + (() if dspark_host_resources is None
                        else dspark_host_resources.inherited_host_tensors())
                     + (state_reset, *page_resets.values()))
        if any(not tensor.is_shared() for tensor in inherited):
            raise ValueError("all inherited V4.1 host buffers must be shared before worker creation")
        if weight_bank is not None:
            weight_bank.finish(weight_param_names)
            inherited = tuple(weight_bank.tensors.values()) + inherited
        use_external_engram = (
            engram_host is not None
            and _uses_external_engram_windows(
                prefill_param_names,
                weight_param_names,
                (dspark_param_names or {}).get("decode"),
            )
        )
        worker_started = time.perf_counter()
        with ExitStack() as sources:
            worker_kwargs = {}
            if engram_host is not None and not use_external_engram:
                worker_kwargs["window_sources"] = sources.enter_context(engram_host.window_sources.open())
            self.worker = worker_factory(programs, run_config, inherited, **worker_kwargs)
            self._window_sources = sources.pop_all()
        _LOG.info("V4.1 distributed worker startup %.2fs", time.perf_counter() - worker_started)
        self.run_config = run_config
        self.host_resources = (input_host, decode_input_host, prefill_host, decode_host,
                               final_host, dspark_host_resources, state_reset, page_resets)
        self.prefill_host = prefill_host
        self._prefill_variants = ()
        self.engram_host = engram_host
        self.decode_host = decode_host
        self.dspark_host_resources = dspark_host_resources
        self.dspark_weights = None
        self.dspark_embedding = None
        self.dspark_cache = None
        self.dspark_buffers = None
        self.ledger = None
        self._dspark_generations = {}
        self._dspark_decode_arg_cache = {}
        self._dspark_decode_arg_cache_key = None
        self._owned = []
        self._step = None
        self._inputs = None
        self._output_rows = None
        self._group_counts = None
        self._prefill_fwd = None
        self._decode_fwd = None
        self._decode_binding = None
        self._first_dispatches = set()
        self._decode_head_program = decode_head_program
        self._decode_head_param_names = tuple(decode_head_param_names)
        self._weight_param_names = tuple(weight_param_names)
        self._prefill_binding = (prefill_program, prefill_param_names, run_config, prefill_host.topology)
        self.dspark_programs = dict(dspark_programs or {})
        self.dspark_param_names = dict(dspark_param_names or {})
        self._validate_resident_decode_contract()
        if self.dspark_programs:
            if type(max_seq_len) is not int or max_seq_len <= 0:
                raise ValueError("DSpark resources require a positive max_seq_len")
            self.dspark = V41DSparkRuntime(self, max_seq_len=max_seq_len)
        else:
            self.dspark = None
        self.weights = None
        self.dspark_weight_contract = dspark_weight_contract
        if dspark_lowering_provider is not None and not hasattr(
                dspark_lowering_provider, "lower_decode"):
            raise TypeError(
                "V4.1 DSpark lowering provider must expose lower_decode"
            )
        self.dspark_lowering_provider: DSparkLoweringProvider | None = dspark_lowering_provider
        self.failed = False
        self.closed = False
        try:
            with closing(weight_slices):
                self.weights = ResidentFullDecodeWeights(
                    self.worker, weight_layout, weight_param_names, weight_slices)
            _log_host_memory("backbone upload")
            self.input = self._own(InputStateRuntime(self.worker, input_host))
            self.decode_input = (None if decode_input_host is None else
                                 self._own(InputStateRuntime(self.worker, decode_input_host)))
            self.final = self._own(FinalOutputWeights(
                self.worker, topology, final_host, device_logits=not self.dspark_programs,
            ))
            self._decode_head_arguments = {
                "x_hc": None,
                "pre_mix": None,
                "final_norm_weight": self.final.norm_weight,
                "lm_head_weight": self.final.head_weight,
                "logit_rows": final_host.logit_row_indices,
                "sampling_temperatures": self.final.sampling_temperatures,
                "sampling_top_ks": self.final.sampling_top_ks,
                "sampling_top_ps": self.final.sampling_top_ps,
                "sampling_seeds": self.final.sampling_seeds,
                "sampling_positions": self.final.sampling_positions,
                "logits": final_host.logits,
                "sampled_ids": final_host.sampled_ids,
            }
            head_params = set(self._decode_head_param_names)
            if (len(head_params) != len(self._decode_head_param_names)
                    or head_params != self._decode_head_arguments.keys()):
                missing = sorted(head_params - self._decode_head_arguments.keys())
                extra = sorted(self._decode_head_arguments.keys() - head_params)
                raise MissingCompositeInterface(
                    "V4.1 generation-head ABI differs from the serving binding "
                    f"(declared={self._decode_head_param_names}, missing={missing}, extra={extra})"
                )
            engram_started = time.perf_counter()
            self.engram = (None if engram_host is None else self._own(
                ResidentEngramWeights(self.worker, engram_host, external_domain=use_external_engram)))
            if use_external_engram:
                _LOG.info("V4.1 engram host domain %.2fs", time.perf_counter() - engram_started)
                _log_host_memory("engram host domain")
            cache_dspark_started = time.perf_counter()
            if callable(cache_plan):
                slots, plan_for_slots = cache_plan(self.worker)
                cache = allocate_cache_with_retry(
                    self.worker, slots, plan_for_slots, state_reset, page_resets)
            else:
                cache = DecodeFullCachePools(self.worker, cache_plan, state_reset, page_resets)
            self.cache = self._own(cache)
            plan = cache.plan
            prefill_host.window_pages = plan.physical_group_blocks[plan.family_groups.window]
            prefill_host.window_scratch_base = None
            for metadata_host in (prefill_host, decode_host):
                if metadata_host is not None:
                    metadata_host.compressed_pages = {
                        family: plan.physical_group_blocks[getattr(plan.family_groups, family)]
                        for family in ("c2a", "c1a")
                    }
            if self.dspark_host_resources is not None:
                if dspark_weight_contract is None:
                    raise MissingCompositeInterface(
                        "V4.1 DSpark resources require the deferred checkpoint contract"
                    )
                self.dspark_weights = self._own(
                    ResidentDSparkWeights(self.worker, dspark_weight_contract.loader.model_dir,
                                          topology.world, native_moe=weight_layout.native_moe)
                )
                self.dspark_embedding = self._own(
                    ResidentDSparkEmbedding(self.worker, dspark_weight_contract.loader.model_dir,
                                            topology.world)
                )
                self.dspark_cache = self._own(
                    ResidentDSparkCache(self.worker, topology.world, max_seq_len)
                )
                self.dspark_buffers = self._own(
                    ResidentDSparkBuffers(self.worker, self.dspark_host_resources)
                )
            _LOG.info("V4.1 cache and dspark setup %.2fs", time.perf_counter() - cache_dspark_started)
            if prefill_program is not None:
                if prefill_param_names is None or prefill_host.full_hidden_size is None:
                    raise ValueError("full prefill binding requires its ABI and metadata")
                self._activate_prefill()
                if tail_host is not None:
                    tail_host.window_pages = prefill_host.window_pages
                    tail_host.window_scratch_base = prefill_host.window_scratch_base
                    tail_host.compressed_pages = prefill_host.compressed_pages.copy()
                    tail = self._own(PrefillForwardSegment(
                        self.worker, tail_program, prefill_param_names, run_config, tail_host.topology,
                        self.weights, tail_host, self.cache, self.final, self.engram,
                        dspark_weights=self.dspark_weights, dspark_cache=self.dspark_cache))
                    self._prefill_variants = ((prefill_host, self._prefill_fwd), (tail_host, tail))
            if decode_host is not None:
                plan = cache.plan
                if decode_host.max_requests < plan.physical_request_slots:
                    raise ValueError("decode metadata must reserve the filler state slot")
                if decode_host.window_pages < plan.physical_group_blocks[plan.family_groups.window]:
                    raise ValueError("decode window metadata must cover the filler page")
                for family in ("c2a", "c1a"):
                    group = getattr(plan.family_groups, family)
                    if decode_host.compressed_pages[family] < plan.physical_group_blocks[group]:
                        raise ValueError(f"decode {family} metadata must cover the filler page")
            if weight_bank is not None:
                self.worker.release_inherited_host_tensor_refs()
        except BaseException:
            self.close()
            raise

    def _own(self, resource):
        self._owned.append(resource)
        return resource

    def dspark_state_generation(self, rank: int, slot: int) -> int:
        """Return the generation currently reserved for one local state slot."""
        return self._dspark_generations.get((rank, slot), 1)

    @property
    def supports_device_dspark_state(self) -> bool:
        params = self.dspark_param_names.get("decode")
        if not params:
            return False
        param_set = set(params)
        return "engram_history" not in param_set and "sampling_positions" not in param_set

    @property
    def supports_async_dspark_prepare(self) -> bool:
        return (
            self.dspark is not None
            and self.dspark_host_resources is not None
            and len(self.dspark_host_resources.decode_slots) >= 2
            and "decode" in self.dspark_programs
            and self.supports_device_dspark_state
        )

    @property
    def supports_async_dspark_reclaim(self) -> bool:
        return self.supports_async_dspark_prepare and callable(getattr(self.worker, "submit", None))

    def _build_dspark_target_model(self, resources, *, slot_buffers=None):
        from .dspark_resources import _TARGET_DYNAMIC_KEYS

        arguments = DecodeForwardSegment.bind_arguments(
            self._weight_param_names, self.weights, self.cache, self.decode_host, self.engram,
        )
        target = {name: value for name, value in arguments.items()
                  if name not in _TARGET_DYNAMIC_KEYS}
        target["embedding_weight"] = self.dspark_embedding.tensor
        target.update(final_norm_weight=self.final.norm_weight, lm_head_weight=self.final.head_weight)
        workspace = slot_buffers.workspace if slot_buffers is not None else resources.decode_workspace
        tables = slot_buffers.cache_tables if slot_buffers is not None else resources.cache_tables
        for name in ("attention_num_tokens", "moe_num_tokens", "state_block_table"):
            target[name] = workspace[name]
        target["c2a_index_block_table"] = tables["target_c2a"]
        target["c1a_index_block_table"] = tables["target_c1a"]
        if self.engram_host is not None:
            target.update(
                engram_token_map=self.engram_host.token_map,
                engram_multipliers=self.engram_host.multipliers,
                engram_primes=self.engram_host.primes,
                engram_offsets=self.engram_host.offsets,
            )
        return target

    def _resolve_dspark_state(self, request_id):
        """Resolve the stable scheduler slot before/after bootstrap."""
        if self.dspark is not None and request_id in self.dspark.states.requests:
            state = self.dspark.states.get(request_id)
            return state.slot, state.generation
        if self.ledger is None or request_id not in self.ledger.owners:
            raise MissingCompositeInterface(
                f"V4.1 DSpark request {request_id!r} has no scheduler state"
            )
        owner = self.ledger.owners[request_id]
        generation = self._dspark_generations.setdefault((owner.partition, owner.slot), 1)
        return owner.slot, generation

    @staticmethod
    def _host_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        return torch.as_tensor(value)

    def _stage_dspark_tables(self, resources, batch, request_ranks, request_rows, *, slot_buffers=None):
        tables = slot_buffers.cache_tables if slot_buffers is not None else resources.cache_tables
        for value in tables.values():
            value.fill_(-1)
        if not getattr(batch, "block_ids_by_group", None):
            raise MissingCompositeInterface(
                "V4.1 DSpark requires scheduler block_ids_by_group for all cache families"
            )
        families = self.cache.plan.family_groups
        window_name, c2a_name, c1a_name = families.window, families.c2a, families.c1a
        for index, (rank, row) in enumerate(zip(request_ranks, request_rows, strict=True)):
            if not 0 <= rank < resources.layout.dp_size or not 0 <= row < DSPARK_MAX_BATCH_PER_DP:
                raise ValueError("DSpark batch row exceeds the selected DP topology")
            groups = batch.block_ids_by_group[index]
            for name, target in ((window_name, tables["target_window"]),
                                 (c1a_name, tables["target_c1a"])):
                pages = tuple(groups.get(name, ()))
                if not pages:
                    raise MissingCompositeInterface(f"DSpark request is missing {name} pages")
                if len(pages) > target.shape[-1]:
                    raise ValueError(f"DSpark {name} page table exceeds its ABI capacity")
                target[rank, row, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
            pages = tuple(groups.get(c2a_name, ()))
            if not pages:
                raise MissingCompositeInterface(f"DSpark request is missing {c2a_name} pages")
            if len(pages) > tables["target_c2a"].shape[-1]:
                raise ValueError("DSpark C2A page table exceeds its ABI capacity")
            tables["target_c2a"][rank, row, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
            draft = tables["draft"]
            slot, _generation = self._resolve_dspark_state(batch.request_ids[index])
            if not 0 <= slot < DSPARK_MAX_BATCH_PER_DP:
                raise ValueError("DSpark draft cache slot exceeds its capacity")
            # Target page IDs belong to another allocation. Draft pages follow
            # the stable state slot, even when the request's batch row changes.
            pages_per_slot = draft.shape[-1]
            draft[rank, :, row] = torch.arange(
                slot * pages_per_slot, (slot + 1) * pages_per_slot, dtype=torch.int32)

    def _stage_dspark_decode(self, resources, batch, *, buffer_slot: int = 0, async_mode: bool = False):
        with profile_span('v41.V41ResidentResources._stage_dspark_decode', cat='v41.host', level='verbose'):
            request_ids = tuple(batch.request_ids)
            partitions = tuple(int(value) for value in batch.cache_partitions)
            if len(partitions) != len(request_ids):
                raise ValueError("DSpark decode partitions must match request order")
            rows_by_rank = {}
            request_rows = []
            for rank in partitions:
                row = rows_by_rank.get(rank, 0)
                rows_by_rank[rank] = row + 1
                request_rows.append(row)
            slot_buffers = resources.decode_slot(buffer_slot)
            workspace = slot_buffers.workspace
            device_state = self.supports_device_dspark_state
            zero_names = (
                "active_widths", "accepted_ids", "accepted_counts", "last_sampled",
                "attention_num_tokens", "moe_num_tokens", "sampling_temperatures",
                "sampling_seeds",
            )
            if not device_state:
                zero_names = (*zero_names, "sampling_positions")
            for name in zero_names:
                workspace[name].zero_()
            sampling_params = batch.sampling_params
            if sampling_params and len(sampling_params) != len(request_ids):
                raise ValueError("DSpark decode sampling parameters must match request order")
            workspace["sampling_top_ks"].fill_(resources.layout.vocab_size)
            workspace["sampling_top_ps"].fill_(1.0)
            workspace["state_block_table"].fill_(-1)
            if not device_state:
                workspace["engram_history"].fill_(-1)
            slot_buffers.slot_ids.fill_(-1)
            slot_buffers.generations.zero_()
            tokens = self._host_tensor(batch.token_ids).reshape(-1).tolist()
            # DecodeBatch.seq_lens includes the sampled anchor token, as in
            # decode_requests; the anchor sits at seq_len - 1.
            positions = [int(end) - 1 for end in self._host_tensor(batch.seq_lens).reshape(-1).tolist()]
            if len(tokens) != len(request_ids) or len(positions) != len(request_ids):
                raise ValueError("DSpark decode token and position rows must match requests")
            for index, (request_id, rank, row) in enumerate(
                    zip(request_ids, partitions, request_rows, strict=True)):
                if not 0 <= rank < resources.layout.dp_size or row >= DSPARK_MAX_BATCH_PER_DP:
                    raise ValueError("DSpark batch row exceeds the selected DP topology")
                request_state = self.dspark.states.get(request_id)
                if async_mode:
                    if not 0 <= positions[index] < request_state.position_limit:
                        raise ValueError("DSpark active target rows exceed the request position limit")
                    sampling_width = DSPARK_ROWS_PER_REQUEST
                else:
                    if positions[index] != request_state.anchor:
                        raise ValueError("DSpark scheduler position disagrees with the committed anchor")
                    if request_state.anchor_token is not None and int(tokens[index]) != request_state.anchor_token:
                        raise ValueError("DSpark scheduler token disagrees with the committed anchor")
                    width = 1 + request_state.planned_draft_count
                    if not 0 <= positions[index] < positions[index] + width <= request_state.position_limit:
                        raise ValueError("DSpark active target rows exceed the request position limit")
                    sampling_width = width
                slot, generation = self._resolve_dspark_state(request_id)
                slot_buffers.slot_ids[rank, row] = slot
                slot_buffers.generations[rank, row] = generation
                if sampling_params:
                    start = row * DSPARK_ROWS_PER_REQUEST
                    # Key each draw by the predicted token position, including
                    # positions that the verifier may revisit after a mismatch.
                    _stage_sampling(
                        workspace, rank, slice(start, start + sampling_width), request_id,
                        sampling_params[index],
                        position=positions[index] + 1, width=sampling_width,
                        vocab_size=resources.layout.vocab_size,
                        include_positions=not device_state,
                    )
                workspace["state_block_table"][rank, row, 0] = slot
                workspace["attention_num_tokens"][rank] = (row + 1) * DSPARK_ROWS_PER_REQUEST
                workspace["moe_num_tokens"][rank] = (row + 1) * DSPARK_ROWS_PER_REQUEST
                if not device_state and self.engram_host is not None:
                    history = self.engram_host.host.engram_history_row(request_id, positions[index])
                    workspace["engram_history"][rank, row] = torch.tensor(history, dtype=torch.int32)
            self._stage_dspark_tables(resources, batch, partitions, request_rows, slot_buffers=slot_buffers)
            return tuple(partitions), tuple(request_rows)

    def initialize_dspark_prefill(self, ledger, request_ids, sampled_token_ids):
        """Initialize proposal-first slot state directly after prefill sampling."""
        with profile_span("v41.V41ResidentResources.initialize_dspark_prefill", cat="v41.host", level="verbose"):
            if self.dspark is None:
                raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
            if self.dspark_host_resources is None:
                raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
            position_limit = self.dspark.states.position_limit
            for request_id, token_id in zip(request_ids, sampled_token_ids, strict=True):
                owner = ledger.owners.get(request_id)
                if owner is None:
                    raise MissingCompositeInterface(
                        f"V4.1 DSpark request {request_id!r} has no scheduler state"
                    )
                if owner.length != owner.prompt_length:
                    raise ValueError(
                        f"DSpark prefill initialization requires a completed prompt for {request_id!r}"
                    )
                rank, slot = owner.partition, owner.slot
                generation = self._dspark_generations.setdefault((rank, slot), 1)
                engram_history = (
                    self.engram_host.host.engram_history_row(request_id, owner.prompt_length)
                    if self.engram_host is not None else None
                )
                if self.dspark_buffers is not None:
                    self.dspark_buffers.initialize_slot(
                        rank, slot, generation=generation,
                        prompt_length=owner.prompt_length,
                        anchor_token=int(token_id),
                        position_limit=position_limit,
                        engram_history=engram_history,
                    )
                else:
                    self.dspark_host_resources.state.initialize_slot(
                        rank, slot, generation=generation,
                        prompt_length=owner.prompt_length,
                        anchor_token=int(token_id),
                        position_limit=position_limit,
                        engram_history=engram_history,
                    )
                self.dspark.record_prefill(
                    request_id, slot=slot, generation=generation,
                    prompt_length=owner.prompt_length,
                    anchor=owner.prompt_length,
                    anchor_token=int(token_id),
                )

    def _dspark_payload(self, *, model, batch, phase, resources, **extra):
        from .dspark_resources import _DRAFT_MODEL_KEYS, _MARKOV_MODEL_KEYS

        if phase != "decode":
            raise ValueError("DSpark proposal-first payload builder only supports 'decode'")
        if resources is not self.dspark_host_resources:
            raise ValueError("DSpark payload resources do not belong to this resident worker")
        if self.dspark_weights is None or self.dspark_embedding is None or self.dspark_cache is None:
            raise MissingCompositeInterface("resident DSpark weights/cache are not initialized")
        draft = {name: self.dspark_weights.full(name) for name in _DRAFT_MODEL_KEYS
                  if name in self.dspark_weights.tensors}
        draft["embedding_weight"] = self.dspark_embedding.tensor
        draft["window_cache"] = self.dspark_cache.window_cache
        heads = self.dspark_weights
        markov = {name: heads.full(name) for name in _MARKOV_MODEL_KEYS
                  if name in heads.tensors}
        markov["lm_head_weight"] = self.final.head_weight
        ranks, rows = self._stage_dspark_decode(resources, batch)
        workspace = resources.decode_workspace
        target = self._build_dspark_target_model(resources)
        outputs = {name: workspace[name] for name in (
            "accepted_counts", "accepted_ids", "last_sampled", "active_widths")}
        outputs["request_rows"] = rows
        return DSparkLoweredInputs(
            state=resources.state, workspace=workspace, target_model=target,
            draft_model=draft, markov_model=markov,
            cache_tables=resources.cache_tables, rope_tables=resources.rope_tables,
            outputs=outputs, request_ranks=ranks,
        )

    def lower_dspark_decode(self, *, model, batch):
        """Lower one decode batch through the serving-owned provider."""
        provider = self.dspark_lowering_provider
        if provider is None:
            raise MissingCompositeInterface(
                "V4.1 DSpark decode lowering provider is not configured; "
                "serving must bind target/draft/Markov state and outputs"
            )
        dispatch = provider.lower_decode(model=model, batch=batch)
        if not isinstance(dispatch, DSparkDecodeDispatch):
            if isinstance(dispatch, Mapping):
                dispatch = DSparkDecodeDispatch.from_batch(
                    type("DSparkBatch", (), {"dspark_stages": dispatch})()
                )
            else:
                raise TypeError("DSpark decode lowering provider must return DSparkDecodeDispatch")
        if dispatch.lowered is None:
            raise MissingCompositeInterface(
                "V4.1 DSpark decode lowering provider returned no complete lowered inputs"
            )
        return dispatch

    def _activate_prefill(self):
        with profile_span('v41.V41ResidentResources._activate_prefill', cat='v41.host', level='verbose'):
            if self._prefill_fwd is not None:
                return
            program, names, run_config, topology = self._prefill_binding
            if program is None:
                raise RuntimeError("full prefill was not registered")
            self._prefill_fwd = PrefillForwardSegment(
                self.worker, program, names, run_config, topology,
                self.weights, self.prefill_host, self.cache, self.final, self.engram,
                dspark_weights=self.dspark_weights, dspark_cache=self.dspark_cache)

    def _activate_decode(self):
        with profile_span('v41.V41ResidentResources._activate_decode', cat='v41.host', level='verbose'):
            if self._decode_fwd is not None:
                return
            if self._decode_binding is None:
                raise RuntimeError("full decode was not registered")
            program, names, run_config, counts_are_tensor = self._decode_binding
            self._decode_fwd = DecodeForwardSegment(
                self.worker, program, names, run_config, self.decode_host.topology,
                counts_are_tensor, self.weights, self.cache, self.decode_host, self.final, self.engram)

    def begin_step(self, embeddings, step):
        with profile_span('v41.V41ResidentResources.begin_step', cat='v41.host', level='verbose'):
            if self.closed or self._step is not None:
                raise RuntimeError("V4.1 worker is closed or a step is already active")
            if step.phase == "prefill" and self._prefill_binding[0] is not None:
                self._activate_prefill()
                if self._prefill_variants:
                    full, tail = self._prefill_variants
                    counts = [0] * tail[0].topology.dp
                    for request in step.requests:
                        counts[request.partition] += len(request.token_ids)
                    self.prefill_host, self._prefill_fwd = tail if max(counts) <= tail[0].topology.capacity else full
            elif step.phase == "decode":
                self._activate_decode()
            dispatch_step = step
            if step.phase == "decode":
                dispatch_step, embeddings, padding_partitions = pad_single_decode(
                    step, embeddings, self.cache.plan)
                for partition in padding_partitions:
                    self.cache.reset_padding(partition)
            host = self.prefill_host if step.phase == "prefill" else self.decode_host
            if step.phase == "prefill" and self._prefill_fwd is not None:
                # Full prefill binds its own embedding. Only the row mapping is
                # consumed here; segmented residual and pre-mix uploads are unused.
                counts, inputs = host.stage_full(dispatch_step, embeddings, self.engram_host)
                state = LayerState(inputs.residual, inputs.pre_mix, "tp_local_token")
            else:
                counts = host.stage(dispatch_step, self.engram_host) if host is not None else None
                input_runtime = self.decode_input if step.phase == "decode" else self.input
                if input_runtime is None:
                    raise ValueError("decode requires its own TP-local input capacity")
                state, inputs = input_runtime.stage(embeddings, dispatch_step)
            if dispatch_step is not step:
                inputs = replace(inputs, request_last_rows=inputs.request_last_rows[:len(step.requests)])
            self._output_rows = prepare_final_output_rows(
                inputs, self.final.host.logit_row_indices,
                local_capacity=inputs.row_indices.shape[1],
            )
            if step.phase != "decode" or not step.sampling_params:
                self.final.host.logits.zero_()
            self.final.host.sampled_ids.fill_(-1)
            self._step, self._inputs = step, inputs
            self._group_counts = counts
            return state

    def run_prefill_fwd(self, state, step):
        if (self.closed or step is not self._step or step.phase != "prefill"
                or self._prefill_fwd is None):
            raise ValueError("full prefill requires the active prefill step")
        sampling_inputs = None
        if step.sampling_params:
            if not all(name in self._prefill_fwd.arguments for name in _SAMPLING_INPUTS):
                raise MissingCompositeInterface("V4.1 prefill requires the lib sampling inputs")
            sampling_inputs = self._stage_output_sampling(step)
        state = self._prefill_fwd.run(sampling_inputs=sampling_inputs)
        self._record_first_dispatch("prefill")
        return state

    def _record_first_dispatch(self, phase):
        if phase not in self._first_dispatches:
            _log_host_memory(f"first {phase}")
            self._first_dispatches.add(phase)

    def _stage_output_sampling(self, step):
        """Stage controls at the LM-head output slots in absolute token positions."""
        vocab_size = self.final.host.logits.shape[-1]
        inputs = {name: getattr(self.final.host, name) for name in _SAMPLING_INPUTS}
        inputs["sampling_temperatures"].zero_()
        inputs["sampling_top_ks"].fill_(vocab_size)
        inputs["sampling_top_ps"].fill_(1.0)
        inputs["sampling_seeds"].zero_()
        inputs["sampling_positions"].zero_()
        for request, (rank, row) in zip(step.requests, self._output_rows.locations, strict=True):
            params = step.sampling_params.get(request.request_id)
            if params is not None:
                _stage_sampling(inputs, rank, slice(row, row + 1), request.request_id, params,
                                position=request.end, width=1, vocab_size=vocab_size)
        return inputs

    def bind_decode_fwd(self, program, param_names, run_config, counts_are_tensor):
        if (self.closed or self._decode_binding is not None or self._step is not None
                or self.decode_host is None):
            raise RuntimeError("full decode requires an idle worker and decode metadata")
        self._decode_binding = (program, tuple(param_names), run_config, counts_are_tensor)
        if self._prefill_binding[0] is None:
            self._activate_decode()
        return self._decode_fwd

    def _validate_resident_decode_contract(self):
        """Validate resident scratch names against the current serving ABI."""
        if not self.dspark_programs or self.dspark_host_resources is None:
            return
        from .dspark_runtime import _DECODE_WORKSPACE_KEYS

        layout = self.dspark_host_resources.layout
        missing_layout = _DSPARK_RESIDENT_DECODE_SCRATCH - set(layout.decode_shapes)
        missing_runtime = _DSPARK_RESIDENT_DECODE_SCRATCH - set(_DECODE_WORKSPACE_KEYS)
        if missing_layout or missing_runtime:
            raise MissingCompositeInterface(
                "V4.1 resident decode scratch is outside the current workspace ABI: "
                f"layout={sorted(missing_layout)} runtime={sorted(missing_runtime)}"
            )
        missing_params = (_DSPARK_RESIDENT_DECODE_SCRATCH
                          - set(self.dspark_param_names.get("decode", ())))
        if missing_params:
            raise MissingCompositeInterface(
                "V4.1 decode program does not expose resident scratch parameters: "
                + ", ".join(sorted(missing_params))
            )
        for name in _DSPARK_RESIDENT_DECODE_SCRATCH:
            value = self.dspark_host_resources.decode_workspace.get(name)
            expected = (tuple(layout.decode_shapes[name]), layout.decode_dtypes[name])
            actual = None if value is None else (tuple(value.shape), value.dtype)
            if actual != expected:
                raise MissingCompositeInterface(
                    f"V4.1 resident decode scratch {name!r} has invalid layout: "
                    f"expected={expected}, actual={actual}"
                )

    def run_decode_fwd(self, state, step):
        if (self.closed or step is not self._step or step.phase != "decode"
                or self._decode_fwd is None):
            raise ValueError("full decode requires the active decode step")
        state = self._decode_fwd.run(state, group_counts=self._group_counts)
        self._record_first_dispatch("decode")
        head_arguments = dict(self._decode_head_arguments, x_hc=state.residual, pre_mix=state.pre_mix)
        if step.sampling_params:
            head_arguments.update(self._stage_output_sampling(step), logits=self.final.device_logits)
        self.worker.run(
            self._decode_head_program.compiled,
            *(head_arguments[name] for name in self._decode_head_param_names),
            config=self.run_config,
        )
        return state

    def dispatch_dspark(self, stage, arguments):
        """Dispatch one compiled DSpark composite with an exact ABI check.

        The request scheduler supplies the resident tensors and state for a
        stage.  Keeping this narrow boundary lets the lib's
        ``decode_fwd_dspark`` orchestrator remain the owner of stage ordering;
        serving does not rebuild the drafter or Markov graph from small ops.
        """
        with profile_span('v41.V41ResidentResources.dispatch_dspark', cat='v41.host', level='verbose'):
            if self.closed or self.failed:
                raise RuntimeError("cannot dispatch DSpark on a closed or failed worker")
            try:
                program = self.dspark_programs[stage]
                param_names = self.dspark_param_names[stage]
            except KeyError as exc:
                raise MissingCompositeInterface(f"DSpark stage is not compiled: {stage}") from exc
            supplied = set(arguments)
            required = set(param_names)
            if supplied != required:
                raise ValueError(
                    f"DSpark stage {stage} ABI mismatch: "
                    f"missing={sorted(required - supplied)} extra={sorted(supplied - required)}"
                )
            bound = arguments
            if stage == "decode" and self.dspark_buffers is not None:
                # Keep state, RoPE tables, and decode scratch resident on device.
                # Only the small acceptance/width outputs return to the host.
                bound = dict(arguments)
                bound["state_tokens"] = self.dspark_buffers.state.tokens
                bound["state_meta"] = self.dspark_buffers.state.meta
                bound["draft_cos"] = self.dspark_buffers.rope_tables["draft_cos"]
                bound["draft_sin"] = self.dspark_buffers.rope_tables["draft_sin"]
                for name in _DSPARK_RESIDENT_DECODE_SCRATCH:
                    bound[name] = self.dspark_buffers.decode_workspace[name]
            with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
                self.worker.run(program.compiled,
                                *(bound[name] for name in param_names), config=self.run_config)

    def _dspark_decode_cache_key(self):
        return (
            id(self.dspark_host_resources),
            id(self.dspark_buffers),
            id(self.dspark_weights),
            id(self.dspark_embedding),
            id(self.dspark_cache),
            id(self.dspark_programs.get("decode")),
        )

    def _get_or_build_dspark_decode_args(self, buffer_slot: int) -> tuple[object, ...]:
        """Pre-bind invariant weights, caches, resident state/scratch, and slot buffers."""
        cache_key = self._dspark_decode_cache_key()
        if self._dspark_decode_arg_cache_key != cache_key:
            self._dspark_decode_arg_cache.clear()
            self._dspark_decode_arg_cache_key = cache_key
        cached = self._dspark_decode_arg_cache.get(buffer_slot)
        if cached is not None:
            return cached
        from .dspark_resources import _DRAFT_MODEL_KEYS, _MARKOV_MODEL_KEYS

        if self.dspark_host_resources is None:
            raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
        if self.dspark_weights is None or self.dspark_embedding is None or self.dspark_cache is None:
            raise MissingCompositeInterface("resident DSpark weights/cache are not initialized")
        try:
            param_names = self.dspark_param_names["decode"]
        except KeyError as exc:
            raise MissingCompositeInterface("DSpark stage is not compiled: decode") from exc
        resources = self.dspark_host_resources
        slot_buffers = resources.decode_slot(buffer_slot)
        target = self._build_dspark_target_model(resources, slot_buffers=slot_buffers)
        draft = {name: self.dspark_weights.full(name) for name in _DRAFT_MODEL_KEYS
                 if name in self.dspark_weights.tensors}
        draft["embedding_weight"] = self.dspark_embedding.tensor
        draft["window_cache"] = self.dspark_cache.window_cache
        markov = {name: self.dspark_weights.full(name) for name in _MARKOV_MODEL_KEYS
                  if name in self.dspark_weights.tensors}
        markov["lm_head_weight"] = self.final.head_weight
        arguments = dict(slot_buffers.workspace)
        arguments.update({name: value for name, value in target.items() if name not in (
            "embedding_weight", "attention_num_tokens", "moe_num_tokens",
        )})
        arguments.update(
            slot_ids=slot_buffers.slot_ids,
            generations=slot_buffers.generations,
            state_tokens=resources.state.tokens,
            state_meta=resources.state.meta,
            target_embedding_weight=target["embedding_weight"],
            target_window_table=slot_buffers.cache_tables["target_window"],
            target_c2a_table=slot_buffers.cache_tables["target_c2a"],
            target_c1a_table=slot_buffers.cache_tables["target_c1a"],
            c2a_index_block_table=slot_buffers.cache_tables["target_c2a"],
            c1a_index_block_table=slot_buffers.cache_tables["target_c1a"],
            draft_table=slot_buffers.cache_tables["draft"],
            draft_cos=resources.rope_tables["draft_cos"],
            draft_sin=resources.rope_tables["draft_sin"],
            attention_num_tokens=target["attention_num_tokens"],
            moe_num_tokens=target["moe_num_tokens"],
        )
        arguments.update({"draft_" + name: value for name, value in draft.items()})
        arguments.update({"markov_" + name: value for name, value in markov.items()})
        if self.dspark_buffers is not None:
            arguments["state_tokens"] = self.dspark_buffers.state.tokens
            arguments["state_meta"] = self.dspark_buffers.state.meta
            arguments["draft_cos"] = self.dspark_buffers.rope_tables["draft_cos"]
            arguments["draft_sin"] = self.dspark_buffers.rope_tables["draft_sin"]
            for name in _DSPARK_RESIDENT_DECODE_SCRATCH:
                arguments[name] = self.dspark_buffers.decode_workspace[name]
        missing = [name for name in param_names if name not in arguments]
        if missing:
            raise ValueError(f"DSpark stage decode ABI mismatch: missing={sorted(missing)}")
        bound_tuple = tuple(arguments[name] for name in param_names)
        self._dspark_decode_arg_cache[buffer_slot] = bound_tuple
        return bound_tuple

    def prepare_dspark_decode(self, *, model, batch, buffer_slot: int = 0, async_mode: bool = True):
        """Stage per-step Host metadata into ``buffer_slot`` and return cached L3 args."""
        with profile_span("v41.V41ResidentResources.prepare_dspark_decode", cat="v41.host", level="verbose"):
            if self.dspark is None:
                raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
            if self.dspark_host_resources is None:
                raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
            ranks, rows = self._stage_dspark_decode(
                self.dspark_host_resources, batch,
                buffer_slot=buffer_slot, async_mode=async_mode,
            )
            bound_args = self._get_or_build_dspark_decode_args(buffer_slot)
            return ranks, rows, bound_args

    def submit_dspark_decode(self, bound_args: tuple[object, ...]):
        """Submit one pre-bound DSpark decode L3 run asynchronously."""
        with profile_span("v41.worker.submit", cat="v41.host", level="verbose"):
            if self.closed or self.failed:
                raise RuntimeError("cannot dispatch DSpark on a closed or failed worker")
            try:
                program = self.dspark_programs["decode"]
            except KeyError as exc:
                raise MissingCompositeInterface("DSpark stage is not compiled: decode") from exc
            handle = self.worker.submit(program.compiled, *bound_args, config=self.run_config)
            try:
                self._record_first_dispatch("DSpark decode")
            except Exception:
                _LOG.debug("Ignoring first-dispatch log error after DSpark submit", exc_info=True)
            return handle

    def run_dspark_decode_bound(self, bound_args: tuple[object, ...]) -> None:
        """Synchronously execute one pre-bound DSpark decode L3 run."""
        with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
            if self.closed or self.failed:
                raise RuntimeError("cannot dispatch DSpark on a closed or failed worker")
            try:
                program = self.dspark_programs["decode"]
            except KeyError as exc:
                raise MissingCompositeInterface("DSpark stage is not compiled: decode") from exc
            self.worker.run(program.compiled, *bound_args, config=self.run_config)
            self._record_first_dispatch("DSpark decode")

    def consume_dspark_decode_outputs(
        self,
        request_ids,
        ranks,
        rows,
        *,
        buffer_slot: int = 0,
        validate_counts=None,
    ) -> DecodeResult:
        """Read compact Host outputs directly from ``buffer_slot`` and commit DSpark state."""
        with profile_span("v41.V41ResidentResources.consume_dspark_decode_outputs", cat="v41.host", level="verbose"):
            if self.dspark is None:
                raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
            if self.dspark_host_resources is None:
                raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
            workspace = self.dspark_host_resources.decode_slot(buffer_slot).workspace
            counts_tensor = workspace["accepted_counts"]
            accepted_tensor = workspace["accepted_ids"]
            sampled_tensor = workspace["last_sampled"]
            widths_tensor = workspace["active_widths"]
            accepted, counts, sampled, proposed_counts, raw_updates = [], [], [], [], []
            for request_id, rank, row in zip(request_ids, ranks, rows, strict=True):
                count = int(self._dspark_output_row(
                    counts_tensor, rank=rank, row=row, kind="accepted_counts"))
                if not 1 <= count <= DSPARK_ROWS_PER_REQUEST:
                    raise ValueError(f"DSpark accepted count for {request_id!r} is outside [1, 6]")
                width = int(self._dspark_output_row(
                    widths_tensor, rank=rank, row=row, kind="active_widths"))
                if not 1 <= width <= DSPARK_ROWS_PER_REQUEST:
                    raise ValueError(f"DSpark active width for {request_id!r} is outside [1, 6]")
                if count > width:
                    raise ValueError(
                        f"DSpark accepted count {count} exceeds active width {width} for {request_id!r}"
                    )
                ids = self._dspark_output_row(
                    accepted_tensor, rank=rank, row=row, kind="accepted_ids")
                self._validate_dspark_token_row(
                    ids, kind="accepted_ids", minimum=DSPARK_ROWS_PER_REQUEST)
                token_ids = [int(token) for token in ids[:count].tolist()]
                sampled_token = int(self._dspark_output_row(
                    sampled_tensor, rank=rank, row=row, kind="last_sampled"))
                state = self.dspark.states.get(request_id)
                state.validate_accept(count, sampled_token)
                proposed_counts.append(width - 1)
                if state.anchor_token is not None:
                    raw_updates.append((request_id, state.anchor, (state.anchor_token, *token_ids[:-1])))
                accepted.append(token_ids)
                counts.append(count)
                sampled.append(sampled_token)
            if validate_counts is not None:
                validate_counts(counts)
            self.dspark.apply_decode_outputs(
                request_ids, accepted_counts=counts, last_sampled=sampled,
            )
            if self.engram_host is not None:
                for request_id, start_pos, raw_tokens in raw_updates:
                    self.engram_host.host.append_raw_tokens(request_id, start_pos, raw_tokens)
            return DecodeResult(
                hidden_states=None, logits=None,
                accepted_token_ids=accepted,
                num_draft_tokens=proposed_counts,
            )

    def _run_dspark_orchestrator(self, lowered: DSparkLoweredInputs, *, phase: str = "decode") -> None:
        """Run the proposal-first DSpark decode entry against resident stages."""
        with profile_span('v41.V41ResidentResources._run_dspark_orchestrator', cat='v41.host', level='verbose'):
            if not isinstance(lowered, DSparkLoweredInputs):
                raise TypeError("DSpark orchestration requires lowered serving inputs")
            try:
                lowered.validate(phase=phase)
            except (TypeError, ValueError) as exc:
                raise MissingCompositeInterface(str(exc)) from exc
            required_mappings = (
                ("target_model", lowered.target_model),
                ("draft_model", lowered.draft_model),
                ("markov_model", lowered.markov_model),
                ("cache_tables", lowered.cache_tables),
                ("rope_tables", lowered.rope_tables),
            )
            missing = [name for name, mapping in required_mappings if not mapping]
            if missing:
                raise MissingCompositeInterface(
                    "V4.1 DSpark lowering is missing mappings: " + ", ".join(missing)
                )
            runner = _DSparkOrchestratorRunner(self, phase)
            try:
                runner(None, self._dspark_decode_arguments(lowered))
                runner.finish()
            except MissingCompositeInterface:
                raise
            except BaseException as exc:
                self.failed = True
                raise ExecutorFatalError(f"V4.1 DSpark {phase} orchestration failed: {exc}") from exc

    def _dspark_decode_arguments(self, lowered):
        """Bind the Lib proposal-first decode composite without rebuilding its device graph."""
        target = lowered.target_model
        rope = lowered.rope_tables
        # The provider's immutable RoPE tables were uploaded at worker startup.
        if self.dspark_buffers is not None and all(
                rope[name] is self.dspark_buffers.host.rope_tables[name]
                for name in ("draft_cos", "draft_sin")):
            rope = self.dspark_buffers.rope_tables
        arguments = dict(lowered.workspace)
        arguments.update({name: value for name, value in target.items() if name not in (
            "embedding_weight", "attention_num_tokens", "moe_num_tokens",
        )})
        arguments.update(
            slot_ids=lowered.state.slot_ids, generations=lowered.state.generations,
            state_tokens=lowered.state.tokens, state_meta=lowered.state.meta,
            target_embedding_weight=target["embedding_weight"],
            target_window_table=lowered.cache_tables["target_window"],
            target_c2a_table=lowered.cache_tables["target_c2a"],
            target_c1a_table=lowered.cache_tables["target_c1a"],
            c2a_index_block_table=lowered.cache_tables["target_c2a"],
            c1a_index_block_table=lowered.cache_tables["target_c1a"],
            draft_table=lowered.cache_tables["draft"],
            draft_cos=rope["draft_cos"], draft_sin=rope["draft_sin"],
            attention_num_tokens=target["attention_num_tokens"], moe_num_tokens=target["moe_num_tokens"],
        )
        arguments.update({"draft_" + name: value for name, value in lowered.draft_model.items()})
        arguments.update({"markov_" + name: value for name, value in lowered.markov_model.items()})
        return {name: arguments[name] for name in self.dspark_param_names["decode"]}

    def _read_dspark_output(self, lowered, name):
        """Return an owned CPU copy of one device-produced DSpark output."""
        with profile_span('v41.V41ResidentResources._read_dspark_output', cat='v41.host', level='verbose'):
            if name in _DSPARK_RESIDENT_DECODE_SCRATCH:
                if (self.dspark_buffers is None
                        or lowered.workspace is not self.dspark_host_resources.decode_workspace):
                    raise MissingCompositeInterface(
                        f"V4.1 resident decode output {name!r} has an invalid workspace binding"
                    )
                value = self.dspark_buffers.decode_workspace[name]
            else:
                value = lowered.outputs.get(name, lowered.workspace.get(name))
            if value is None:
                raise MissingCompositeInterface(
                    f"V4.1 DSpark output lowering is missing {name!r}"
                )
            if callable(value):
                value = value()
            if isinstance(value, torch.Tensor):
                if value.device.type != "cpu":
                    raise MissingCompositeInterface(
                        f"V4.1 DSpark output {name!r} needs a serving readback buffer"
                    )
                return value.detach().clone()
            from pypto.runtime import StackedDeviceTensor

            shards = getattr(value, "shards", None)
            if shards is None or not isinstance(value, StackedDeviceTensor):
                raise TypeError(f"V4.1 DSpark output {name!r} is not a tensor")
            result = torch.empty(tuple(value.shape), dtype=value.dtype).share_memory_()
            for rank, shard in enumerate(shards):
                destination = result[rank]
                self.worker.copy_from(
                    destination.data_ptr(), shard.data_ptr,
                    destination.numel() * destination.element_size(),
                    src_offset=0, worker_id=value.worker_ids[rank],
                )
            return result

    @staticmethod
    def _dspark_output_row(value, *, rank, row, kind):
        vector_output = kind in ("accepted_ids",)
        if value.ndim == 1:
            # Single-request lowering may expose a token vector directly.
            if vector_output:
                if row != 0:
                    raise ValueError(f"DSpark {kind} row is outside the output")
                return value
            if row >= value.shape[0]:
                raise ValueError(f"DSpark {kind} row is outside the output")
            return value[row]
        if vector_output and value.ndim == 2:
            if row >= value.shape[0]:
                raise ValueError(f"DSpark {kind} row is outside the output")
            return value[row]
        if value.ndim >= 2:
            if rank >= value.shape[0] or row >= value.shape[1]:
                raise ValueError(f"DSpark {kind} rank/row is outside the output")
            return value[rank, row]
        raise ValueError("DSpark output tensor must have at least one dimension")

    @staticmethod
    def _validate_dspark_token_row(value, *, kind, minimum):
        if getattr(value, "ndim", None) != 1 or value.shape[0] < minimum:
            raise ValueError(
                f"DSpark {kind} output must be a token vector with at least "
                f"{minimum} entries"
            )

    def _dspark_request_rows(self, lowered, count):
        ranks = lowered.request_ranks
        if ranks is None:
            ranks = tuple(range(count))
        if len(ranks) != count or any(type(rank) is not int or rank < 0 for rank in ranks):
            raise ValueError("DSpark request_ranks must match request order")
        explicit = lowered.outputs.get("request_rows")
        if explicit is None:
            explicit = lowered.workspace.get("request_rows")
        if explicit is not None:
            if len(explicit) != count:
                raise ValueError("DSpark request_rows must match request order")
            if any(type(row) is not int or row < 0 for row in explicit):
                raise ValueError("DSpark request_rows must be nonnegative integers")
            rows = tuple(explicit)
        else:
            next_row = {}
            rows = []
            for rank in ranks:
                rows.append(next_row.get(rank, 0))
                next_row[rank] = rows[-1] + 1
            rows = tuple(rows)
        return tuple(ranks), rows

    def run_dspark_decode(self, request_ids, *, stages, accepted_counts=None,
                          last_sampled=None, lowered=None, request_ranks=None):
        if self.dspark is None:
            raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
        if lowered is None:
            raise MissingCompositeInterface(
                "V4.1 DSpark decode output lowering is not implemented: "
                "serving must bind target decode, acceptance, draft/Markov outputs "
                "and return DecodeResult"
            )
        if request_ranks is not None and lowered.request_ranks is None:
            lowered = replace(lowered, request_ranks=tuple(request_ranks))
        try:
            for request_id in request_ids:
                self.dspark.states.get(request_id)
            self._run_dspark_orchestrator(lowered, phase="decode")
            self._record_first_dispatch("DSpark decode")
            counts_tensor = self._read_dspark_output(lowered, "accepted_counts")
            accepted_tensor = self._read_dspark_output(lowered, "accepted_ids")
            sampled_tensor = self._read_dspark_output(lowered, "last_sampled")
            widths_tensor = self._read_dspark_output(lowered, "active_widths")
            ranks, rows = self._dspark_request_rows(lowered, len(request_ids))
            accepted, counts, sampled, proposed_counts, raw_updates = [], [], [], [], []
            for request_id, rank, row in zip(request_ids, ranks, rows, strict=True):
                count = int(self._dspark_output_row(
                    counts_tensor, rank=rank, row=row, kind="accepted_counts"))
                if not 1 <= count <= DSPARK_ROWS_PER_REQUEST:
                    raise ValueError(f"DSpark accepted count for {request_id!r} is outside [1, 6]")
                width = int(self._dspark_output_row(
                    widths_tensor, rank=rank, row=row, kind="active_widths"))
                if not 1 <= width <= DSPARK_ROWS_PER_REQUEST:
                    raise ValueError(f"DSpark active width for {request_id!r} is outside [1, 6]")
                if count > width:
                    raise ValueError(
                        f"DSpark accepted count {count} exceeds active width {width} for {request_id!r}"
                    )
                ids = self._dspark_output_row(
                    accepted_tensor, rank=rank, row=row, kind="accepted_ids")
                self._validate_dspark_token_row(
                    ids, kind="accepted_ids", minimum=DSPARK_ROWS_PER_REQUEST)
                token_ids = [int(token) for token in ids[:count].tolist()]
                sampled_token = int(self._dspark_output_row(
                    sampled_tensor, rank=rank, row=row, kind="last_sampled"))
                state = self.dspark.states.get(request_id)
                state.validate_accept(count, sampled_token)
                proposed_counts.append(width - 1)
                if state.anchor_token is not None:
                    raw_updates.append((request_id, state.anchor, (state.anchor_token, *token_ids[:-1])))
                accepted.append(token_ids)
                counts.append(count)
                sampled.append(sampled_token)
            self.dspark.apply_decode_outputs(
                request_ids, accepted_counts=counts, last_sampled=sampled,
            )
            if self.engram_host is not None:
                for request_id, start_pos, raw_tokens in raw_updates:
                    self.engram_host.host.append_raw_tokens(request_id, start_pos, raw_tokens)
            return DecodeResult(
                hidden_states=None, logits=None,
                accepted_token_ids=accepted,
                num_draft_tokens=proposed_counts,
            )
        except BaseException:
            self.failed = True
            raise

    def finish_step(self, state, step):
        with profile_span('v41.V41ResidentResources.finish_step', cat='v41.host', level='verbose'):
            if self.closed or step is not self._step:
                raise ValueError("final output must use the active request step")
            try:
                if step.sampling_params:
                    sampled = torch.stack([
                        self.final.host.sampled_ids[rank, row, 0]
                        for rank, row in self._output_rows.locations
                    ])
                    active = sampled if step.phase == "decode" else sampled[torch.tensor(step.terminal_prefill)]
                    if bool(((active < 0) | (active >= self.final.host.logits.shape[-1])).any()):
                        raise ValueError(f"V4.1 {step.phase} returned an invalid sampled token")
                    if step.phase == "decode":
                        return DecodeResult(hidden_states=None, logits=None, sampled_token_ids=sampled)
                    logits = collect_final_logits(self.final.host.logits, self._output_rows)
                    return PrefillResult(last_hidden=None, logits=logits, sampled_token_ids=sampled)
                return collect_final_logits(self.final.host.logits, self._output_rows)
            finally:
                self._step = self._inputs = self._group_counts = self._output_rows = None

    def reset_request(self, key, owner):
        self._step = self._inputs = self._group_counts = self._output_rows = None
        self.cache.reset_request(owner)
        if self.dspark is not None:
            self.dspark.release((key,))
            if getattr(self, "dspark_host_resources", None) is not None:
                rank, slot = owner.partition, owner.slot
                generation = self.dspark_state_generation(rank, slot) + 1
                self._dspark_generations[rank, slot] = generation
                if self.dspark_buffers is not None:
                    self.dspark_buffers.reset_slot(rank, slot, generation)
                else:
                    self.dspark_host_resources.state.reset_slot(rank, slot, generation=generation)
                host = self.dspark_host_resources
                released = host.state.slot_ids[rank] == slot
                host.state.slot_ids[rank, released] = -1
                host.state.generations[rank, released] = 0
                host.cache_tables["draft"][rank, :, released] = -1
                # Slot-owned pages can be reused after this synchronous reset:
                # prefill overwrites the visible draft window before decode
                # activates the new generation, so stale KV rows stay unreachable.

    def release_request(self, request_id):
        if self.engram_host is not None:
            self.engram_host.release_request(request_id)

    def close(self):
        if self.closed:
            return
        self._step = self._inputs = self._group_counts = self._output_rows = None
        try:
            if self._prefill_variants:
                self.prefill_host, self._prefill_fwd = self._prefill_variants[0]
                self._prefill_variants = ()
            if self._prefill_fwd is not None:
                self._prefill_fwd.close()
                self._prefill_fwd = None
            if self.weights is not None:
                self.weights.close()
                self.weights = None
            for resource in reversed(self._owned):
                resource.close()
        finally:
            try:
                self.worker.close()
            finally:
                self._window_sources.close()
                self.closed = True
                self._owned.clear()


# production_binding
_LOG = logging.getLogger(__name__)


def _log_host_memory(phase):
    def read_kib(path, field):
        with open(path, encoding="utf-8") as info:
            for line in info:
                name, _, value = line.partition(":")
                if name == field:
                    return int(value.split()[0])
        raise ValueError(f"{field} missing from {path}")

    try:
        rss = read_kib("/proc/self/status", "VmRSS")
        available = read_kib("/proc/meminfo", "MemAvailable")
        shm = os.statvfs("/dev/shm")
    except (OSError, ValueError) as exc:
        _LOG.debug("V4.1 host memory snapshot unavailable: %s", exc)
        return
    _LOG.info("V4.1 host memory after %s: RSS %.1f GiB, MemAvailable %.1f GiB, /dev/shm free %.1f GiB",
              phase, rss / (1 << 20), available / (1 << 20), shm.f_bavail * shm.f_frsize / (1 << 30))


def _lib_root():
    configured = os.environ.get("PYPTO_LIB_ROOT")
    root = Path(configured) if configured else Path.cwd() / "pypto-lib"
    root = root.resolve()
    if not (root / "models/deepseek_v4_1_flash/decode_fwd.py").is_file():
        raise MissingCompositeInterface(
            f"V4.1 decode_fwd is absent under {root}; set PYPTO_LIB_ROOT "
            "to a lib checkout containing the complete decode entry")
    return root


def selected_decode_topology(lib_root=None, *, dp_size=None, lm_head_tp=None):
    """Reject a lib whose import-time decode extent differs from this adapter."""
    root = _lib_root() if lib_root is None else Path(lib_root).resolve()
    config = root / "models/deepseek_v4_1_flash/config.py"
    try:
        module = ast.parse(config.read_text(encoding="utf-8"), filename=str(config))
    except (OSError, SyntaxError) as exc:
        raise MissingCompositeInterface(f"cannot read V4.1 lib decode config: {config}") from exc
    values = {}
    for statement in module.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if not isinstance(target, ast.Name) or target.id not in (
                "DECODE_BATCH", "DSPARK_SPEC_TOKENS", "DECODE_SEQ", *_CACHE_GEOMETRY,
                "LOGICAL_BLOCK_SIZE"):
            continue
        if target.id in values:
            raise MissingCompositeInterface(f"duplicate V4.1 lib decode config: {target.id}")
        values[target.id] = statement.value
    from types import SimpleNamespace

    cache_values = {name: value.value for name, value in values.items()
                    if name in _CACHE_GEOMETRY and isinstance(value, ast.Constant)}
    if "BLOCK_SIZE" not in cache_values and "LOGICAL_BLOCK_SIZE" in values:
        value = values["LOGICAL_BLOCK_SIZE"]
        if isinstance(value, ast.Constant):
            cache_values["LOGICAL_BLOCK_SIZE"] = value.value
    validate_lib_cache_abi(SimpleNamespace(**cache_values))
    batch = values.get("DECODE_BATCH")
    spec = values.get("DSPARK_SPEC_TOKENS")
    rows = values.get("DECODE_SEQ")
    if (not isinstance(batch, ast.Constant) or type(batch.value) is not int or batch.value != 12
            or not isinstance(spec, ast.Constant) or type(spec.value) is not int or spec.value != 5
            or not isinstance(rows, ast.BinOp) or not isinstance(rows.op, ast.Add)
            or not isinstance(rows.left, ast.Name) or rows.left.id != "DSPARK_SPEC_TOKENS"
            or not isinstance(rows.right, ast.Constant) or rows.right.value != 1):
        raise MissingCompositeInterface("V4.1 serving requires the lib's 12-request, six-row decode ABI")
    if dp_size is None:
        dp_size = int(os.environ.get("PYPTO_DSV41_DP_SIZE", "8"))
    if dp_size not in (4, 8):
        raise ValueError("V4.1 DSpark serving supports DP4/EP4 or DP8/EP8")
    resolved_lm_head_tp = _resolve_lm_head_tp(dp_size, lm_head_tp)
    return SegmentTopology.for_decode(tp=1, dp=dp_size, lm_head_tp=resolved_lm_head_tp)


def _revision(root):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        # CI and packaged deployments may provide a source archive without a
        # .git directory.  The selected source path is still validated by the
        # ABI checks above; callers may provide a provenance value explicitly.
        return os.environ.get("PYPTO_LIB_REVISION", "archive")


def _sources(layers):
    return (
        tuple(layer.layer_id for layer in layers if layer.kv_source == layer.layer_id),
        tuple(layer.layer_id for layer in layers if layer.index_source == layer.layer_id),
        tuple(layer.layer_id for layer in layers if layer.mode == "c2a_full"),
    )


def _check_runtime_binaries(platform):
    from simpler_setup.runtime_builder import RuntimeBuilder

    builder = RuntimeBuilder(platform=platform)
    for runtime in ("host_build_graph", "tensormap_and_ringbuffer"):
        builder.get_binaries(runtime)


def prefill_ring_heap(capacity):
    """Size the four power-of-two ring heaps for the configured prefill capacity.

    A 4K attention scope needs 4 GiB in ring 1 while ring 3 only needs 2 GiB.
    Smaller capacities (<= 2K, such as 1024-token chunked prefill) do not need
    the 4 GiB ring 3 budget, reclaiming 4 GiB/rank across both resource sets
    for DP4 weights and DP8 long-context KV cache.
    """
    attention_heap = max(2 << 30, capacity * (1 << 20))
    if capacity <= 2048:
        return (2 << 30, attention_heap, 2 << 30, 2 << 30)
    return (2 << 30, attention_heap, 2 << 30, (6 << 30) - attention_heap)


def _prefetch_layer_slices(slices_iterable, *, max_buffered_slices=64):
    """Overlap CPU load/pack of layer i+1 with H2D upload of layer i."""
    sentinel = object()
    ready: queue.Queue = queue.Queue(maxsize=max_buffered_slices)
    stop = Event()
    error: list[BaseException] = []

    def _producer():
        try:
            with closing(slices_iterable) as slices:
                for item in slices:
                    while not stop.is_set():
                        try:
                            ready.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
        except BaseException as exc:
            error.append(exc)
        finally:
            while True:
                try:
                    ready.put(sentinel, timeout=0.05)
                    break
                except queue.Full:
                    if stop.is_set():
                        break

    worker_thread = Thread(target=_producer, name="v41-weight-prefetch", daemon=True)
    worker_thread.start()
    try:
        while True:
            item = ready.get()
            if item is sentinel:
                break
            yield item
        if error:
            raise error[0]
    finally:
        stop.set()
        while True:
            try:
                ready.get_nowait()
            except queue.Empty:
                break
        worker_thread.join()


def _stream_decode_weight_slices(model_dir, layout, topology):
    started = time.perf_counter()
    previous_threads = torch.get_num_threads()
    if previous_threads < 8:
        torch.set_num_threads(8)
    try:
        slices = iter_decode_weight_slices(
            model_dir, topology, parallel_experts=True, native_moe=layout.native_moe,
        )
        with closing(_prefetch_layer_slices(slices)) as prefetched:
            for item in prefetched:
                yield item
                if item.name == "hc_attn_fn":
                    _LOG.info("V4.1 checkpoint layer %d/%d uploaded", item.slot + 1, layout.layers)
                del item
    finally:
        if previous_threads < 8:
            torch.set_num_threads(previous_threads)
    _LOG.info("V4.1 streamed backbone weight load and upload %.2fs", time.perf_counter() - started)
    peak_rss = peak_rss_bytes()
    if peak_rss is not None:
        _LOG.info("V4.1 streamed backbone upload peak RSS %.1f GiB", peak_rss / (1 << 30))


def make_production_bindings(
    model_dir,
    max_seq_len,
    *,
    tokenizer=None,
    dp_size=None,
    lm_head_tp=None,
    dspark_lowering_provider=None,
    request_slots=1,
):
    model_dir = Path(model_dir).resolve()
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    layers = plan_layers(raw)
    dp_size = (int(os.environ.get("PYPTO_DSV41_DP_SIZE", "8"))
               if dp_size is None else dp_size)
    if dp_size not in (4, 8):
        raise ValueError("PYPTO_DSV41_DP_SIZE must be 4 or 8")
    groups = build_cache_groups(layers, max_seq_len, dp_size=dp_size, request_slots=request_slots)
    root = _lib_root()
    revision = _revision(root)
    topology = selected_decode_topology(root, dp_size=dp_size, lm_head_tp=lm_head_tp)

    def allocate(plan, device_ids, runtime, options):
        from pypto_serving.model.common.compiler.compiler import KernelCompiler
        from pypto_serving.model.common.executor.utils import build_pypto_run_config

        if (DSPARK_MAX_BATCH_PER_DP != 12
                and max((runtime.max_batch_size + topology.dp - 1) // topology.dp,
                        request_slots) > DSPARK_MAX_BATCH_PER_DP):
            raise ValueError(
                "configured request capacity exceeds PYPTO_V41_DECODE_BATCH_PER_DP")
        if Path(plan.weights.model_dir).resolve() != model_dir or tuple(plan.layers) != layers:
            raise ValueError("V4.1 binding and execution plan refer to different checkpoints")
        if runtime.max_seq_len != max_seq_len or runtime.kv_cache_groups != groups:
            raise ValueError("V4.1 scheduler and resident cache contracts differ")
        if len(device_ids) != topology.dp or options.platform != "a5":
            raise ValueError(f"V4.1 production binding requires {topology.dp} A5 devices")
        _check_runtime_binaries(options.platform)
        dspark_weight_contract = None
        if runtime.num_speculative_tokens:
            from .dspark_weights import V41DSparkWeightContract

            dspark_loader = V41WeightLoader(
                model_dir, tp_size=topology.tp, tp_rank=0,
                ep_size=topology.world, ep_rank=0, max_load_bytes=512 << 20,
            )
            dspark_weight_contract = V41DSparkWeightContract(dspark_loader)
            # Validate the index before compiling or allocating the worker. The
            # large three-layer draft bank is intentionally packed lazily by
            # the stage-argument provider and is never materialized here.
            dspark_weight_contract.validate_index()
        prefill_topology = SegmentTopology.for_prefill(
            dp=topology.dp,
            max_tokens=min(runtime.max_num_batched_tokens, MAX_PREFILL_TOKENS_PER_DP),
            lm_head_tp=topology.lm_head_tp,
        )
        run_config = replace(
            build_pypto_run_config(
                platform=options.platform,
                device_ids=device_ids,
                pypto_build_dir=options.pypto_build_dir,
            ),
            ring_heap=(runtime.ring_heap if runtime.ring_heap is not None
                       else prefill_ring_heap(prefill_topology.capacity)),
            # DP4's 8K prefill can exhaust ring 2's default dependency pool.
            ring_dep_pool=(runtime.ring_dep_pool if runtime.ring_dep_pool is not None else
                           ((16384, 16384, 32764, 16384) if topology.dp == 4 else None)),
        )
        compiler = KernelCompiler(run_config=run_config, canonicalize_devices=True)
        load_segment_modules(root, topology)
        abi = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd")
        validate_lib_cache_abi(abi)
        decode_entry = abi.l3_decode_fwd
        decode_names = tuple(decode_entry.param_names)
        kv_sources, index_sources, c2a_sources = _sources(layers)
        layout = DecodeWeightLayout.from_lib(abi, tp_size=topology.tp)
        if (layout.layers, layout.kv_sources, layout.index_sources,
                layout.c2a_sources, layout.world) != (
                    len(layers), len(kv_sources), len(index_sources), len(c2a_sources), topology.world):
            raise ValueError("V4.1 checkpoint source axes disagree with the selected lib")
        DecodeWeightBank.validate_abi(decode_names)

        startup_started = time.perf_counter()
        use_dspark = bool(runtime.num_speculative_tokens)
        if use_dspark:
            decode = None
            decode_counts_are_tensor = False
            dspark_programs, dspark_param_names = compile_decode_fwd_dspark(compiler, root, topology)
        else:
            decode, decode_counts_are_tensor = compile_decode_fwd(compiler, decode_entry, topology)
            dspark_programs, dspark_param_names = {}, {}
        prefill, prefill_names = compile_prefill_fwd(
            compiler, root, prefill_topology, dspark=use_dspark,
        )
        tail_topology = None
        tail_program = None
        if prefill_topology.capacity == 512 and topology.world != 4:
            tail_topology = SegmentTopology.for_prefill(dp=topology.dp, max_tokens=192)
            tail_program, tail_names = compile_prefill_fwd(compiler, root, tail_topology, short_tail=True, dspark=use_dspark)
            if tail_names != prefill_names:
                raise MissingCompositeInterface("short and full prefill must share argument names")
        head_entry = importlib.import_module("models.deepseek_v4_1_flash.prefill_fwd").l3_generation_head
        decode_head_param_names = tuple(head_entry.param_names)
        decode_head = compiler.compile("v41_generation_head", head_entry)
        _LOG.info("V4.1 kernel preparation %.2fs", time.perf_counter() - startup_started)
        _log_host_memory("JIT")

        rope = importlib.import_module("models.deepseek_v4_1_flash.rope_tables")
        swa_tables = rope.precompute_rope_tables(max_seq_len, False)
        compressed_tables = rope.precompute_rope_tables(max_seq_len, True)
        cache_plan = plan_decode_cache_pools(
            layers, groups, max_seq_len=max_seq_len,
            primary_num_blocks=groups[0].max_blocks_per_seq * request_slots,
            request_slots=request_slots, abi=abi,
        )
        if (runtime.total_kv_pages is not None and
                runtime.total_kv_pages < cache_plan.primary_num_blocks):
            raise ValueError("configured cache pages cannot hold one V4.1 request")
        resets = make_cache_page_reset_buffers(cache_plan)
        state_reset = make_state_reset_buffer(cache_plan)
        family = cache_plan.family_groups
        host_kwargs = dict(
            max_seq_len=max_seq_len,
            max_requests=cache_plan.physical_request_slots,
            window_pages=cache_plan.physical_group_blocks[family.window],
            c2a_pages=cache_plan.physical_group_blocks[family.c2a],
            c1a_pages=cache_plan.physical_group_blocks[family.c1a],
            rope_tables=swa_tables,
            compressed_rope_tables=compressed_tables,
            engram_k=getattr(abi, "ENGRAM_K", 6144),
            dspark_hidden_size=getattr(abi, "DSPARK_MAIN_IN", None),
            bounded_decoder_replay=runtime.bounded_decoder_replay,
        )
        decode_host = PrefillMetadataResources(topology, **host_kwargs)
        input_host = make_input_host_resources(prefill_topology, plan.weights.config.hidden_size)
        decode_input_host = make_input_host_resources(topology, plan.weights.config.hidden_size)
        final_host = load_final_output_host_resources(model_dir, topology)
        prefill_host_kwargs = dict(host_kwargs, dspark_hidden_size=None)
        prefill_host = PrefillMetadataResources(
            prefill_topology, **prefill_host_kwargs,
            full_hidden_size=plan.weights.config.hidden_size,
            dspark_prefill=use_dspark,
        )
        tail_host = None if tail_topology is None else PrefillMetadataResources(
            tail_topology, **prefill_host_kwargs, full_hidden_size=plan.weights.config.hidden_size,
            dspark_prefill=use_dspark)
        engram_host = None
        if "engram_ids" in set(decode_names) | set(prefill_names):
            tokenizer_adapter = tokenizer
            if tokenizer_adapter is None:
                from pypto_serving.model.tokenizer import load_tokenizer

                tokenizer_adapter = load_tokenizer(model_dir)
            tokenizer_impl = getattr(tokenizer_adapter, "tokenizer", tokenizer_adapter)
            tokenizer_impl = getattr(tokenizer_impl, "_tokenizer", tokenizer_impl)
            engram_host = HostEngramResources(
                model_dir, topology, tokenizer_impl,
                compiled_rows=abi.ENGRAM_ROWS,
            )
        dspark_host = None
        if use_dspark:
            from .dspark_resources import DSparkResourceLayout, allocate_dspark_host_resources

            engram_history = (
                engram_host.host.layout.max_ngram_size - 1
                if engram_host is not None else DSPARK_ENGRAM_HISTORY
            )
            dspark_host = allocate_dspark_host_resources(DSparkResourceLayout(
                dp_size=topology.dp, max_seq_len=max_seq_len,
                vocab_size=plan.weights.config.vocab_size,
                engram_history=engram_history,
            ))
            # Reuse the already validated target RoPE table.  The draft ABI
            # uses the same 32-wide adjacent-pair table as the target.
            dspark_host.rope_tables["draft_cos"].copy_(decode_host.fields["freqs_cos"])
            dspark_host.rope_tables["draft_sin"].copy_(decode_host.fields["freqs_sin"])
        programs_by_id = {}
        for program in (prefill, decode, decode_head, *dspark_programs.values()):
            if program is not None:
                programs_by_id.setdefault(id(program.compiled), program)
        if tail_program is not None:
            programs_by_id[id(tail_program.compiled)] = tail_program
        programs = tuple(programs_by_id.values())
        bank = load_prepacked_bank(model_dir, layout, decode_names)
        weight_slices = (bank.iter_slices() if bank is not None
                         else _stream_decode_weight_slices(model_dir, layout, topology))
        resident_started = time.perf_counter()
        resident = V41ResidentResources(
            programs, run_config, weight_bank=bank, weight_layout=layout,
            weight_slices=weight_slices, weight_param_names=decode_names,
            cache_plan=cache_plan, state_reset=state_reset, page_resets=resets,
            input_host=input_host, decode_input_host=decode_input_host,
            prefill_host=prefill_host, decode_host=decode_host,
            final_host=final_host,
            engram_host=engram_host,
            topology=topology, prefill_program=prefill, prefill_param_names=prefill_names,
            tail_host=tail_host, tail_program=tail_program,
            dspark_programs=dspark_programs, dspark_param_names=dspark_param_names,
            max_seq_len=max_seq_len,
            dspark_weight_contract=dspark_weight_contract,
            dspark_lowering_provider=dspark_lowering_provider,
            dspark_host_resources=dspark_host,
            decode_head_program=decode_head,
            decode_head_param_names=decode_head_param_names,
        )
        del bank
        _LOG.info("V4.1 resident upload and allocation %.2fs",
                  time.perf_counter() - resident_started)
        _log_host_memory("resident upload")
        try:
            if decode is not None:
                resident.bind_decode_fwd(decode, decode_names, run_config, decode_counts_are_tensor)
            if dspark_host is not None and dspark_lowering_provider is None:
                from .dspark_resources import V41DSparkLoweringProvider

                resident.dspark_lowering_provider = V41DSparkLoweringProvider(
                    dspark_host, payload_builder=resident._dspark_payload,
                    state_resolver=resident._resolve_dspark_state,
                    target_param_names=decode_names,
                    decode_param_names=dspark_param_names["decode"],
                )
        except BaseException:
            resident.close()
            raise
        return resident, cache_plan.primary_num_blocks

    return CompositeBindings(
        revision=revision,
        entries={},
        initialize=lambda embeddings, step, resources: resources.begin_step(embeddings, step),
        output=lambda state, step, resources: resources.finish_step(state, step),
        allocate=allocate,
        prepare_weights=lambda plans, layer, resources: None,
        reset_request=lambda resources, key, owner: resources.reset_request(key, owner),
        wait=lambda resources: None,
        close=lambda resources: resources.close(),
        cache_groups=groups,
        segment_topology=topology,
        input_layout="tp_local_token",
        output_layout="tp_local_token",
        prefill_backbone=lambda state, step, resources, plans: resources.run_prefill_fwd(
            state, step),
        decode_backbone=lambda state, step, resources, plans: resources.run_decode_fwd(
            state, step),
    )
