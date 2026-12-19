# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host input packing and scheduler metadata."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch

_INT_TYPE_SET = {int}
_SWA_LANE_I32 = np.arange(128, dtype=np.int32)

from pypto_serving.tools.profile import profile_span

from pypto_serving.model.common.runner.buffer_set import alloc_device_buffer

from .task_args import (
    ForwardStep,
    RequestSlice,
    plan_decoder_replay_batch,
)
from .engram import EngramWindowSources, HostEngram
from .engram_gather import (
    ENGRAM_K,
    ENGRAM_PREFILL_SLOTS,
    ENGRAM_SCALE_K,
    PrefillEngramGatherer,
    is_prefill_gathered_enabled,
)
from .dspark_resources import (
    DSPARK_DRAFT_LAYERS,
    DSPARK_DRAFT_PAGES_PER_SLOT,
    DSPARK_WINDOW,
)
from .weight_loader import (
    V41WeightLoader,
)
from .weight_spec import pack_mx_scale
from .topology import (
    SAMPLING_EPS,
    LayerState,
    SegmentTopology,
    _LOG,
)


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


@dataclass(frozen=True)
class CompressedMetadata:
    position_ids: torch.Tensor | None
    request_ids: torch.Tensor | None
    query_start_loc: torch.Tensor | None
    compressed_slots: torch.Tensor
    index_block_table: torch.Tensor
    state_block_table: torch.Tensor | None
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
        counts, slots, names = [0] * topology.dp, set(), set()
        group_page_sets = [None] * topology.dp
        group_has_overlap = [False] * topology.dp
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
            n_pages = len(pages)
            if n_pages:
                if not (set(map(type, pages)) <= _INT_TYPE_SET
                        and 0 <= min(pages) and max(pages) < cache_pages):
                    raise ValueError("compressed page is outside the joint KV/index pool")
                page_set = set(pages)
                if len(page_set) != n_pages:
                    group_has_overlap[group] = True
                else:
                    seen = group_page_sets[group]
                    if seen is None:
                        group_page_sets[group] = page_set
                    elif not seen.isdisjoint(page_set):
                        group_has_overlap[group] = True
                    else:
                        seen.update(page_set)
                pages_arr = np.fromiter(pages, dtype=np.int32, count=n_pages)
            else:
                pages_arr = np.empty(0, dtype=np.int32)
            columns = max(columns, n_pages)
            groups[group].append((request, counts[group], pages, pages_arr))
            counts[group] += count
        for group, has_overlap in enumerate(group_has_overlap):
            if not has_overlap:
                continue
            owners = {}
            for request, _, pages, _ in groups[group]:
                immutable_limit = max(request.start, request.shared_prefix_tokens)
                for index, page in enumerate(pages):
                    immutable = (index + 1) * 128 <= immutable_limit
                    previous = owners.get(page)
                    if previous is not None and previous != (True, index):
                        raise ValueError("compressed requests may share only matching immutable prefix pages")
                    if previous is not None and not immutable:
                        raise ValueError("compressed writable suffix pages must be private")
                    owners[page] = (immutable, index)
        # Include DP scratch plus replicated TP outputs and conservative small work arrays.
        estimate = topology.dp * (topology.capacity * 40 + max_requests * (columns + 4) * 4) * (topology.tp + 1)
        if estimate > max_prepare_bytes:
            raise ValueError("compressed metadata exceeds its allocation budget")
        shape = (topology.dp, topology.capacity)
        positions = torch.empty(shape, dtype=torch.int32) if ratio == 2 else None
        ids = torch.empty(shape, dtype=torch.int32) if ratio == 2 else None
        writes = torch.empty(shape, dtype=torch.int64)
        starts = torch.empty((topology.dp, max_requests + 1), dtype=torch.int32) if ratio == 2 else None
        tables = torch.empty((topology.dp, max_requests, columns), dtype=torch.int32)
        states = torch.empty((topology.dp, max_requests, 1), dtype=torch.int32) if ratio == 2 else None
        np_positions = positions.numpy() if positions is not None else None
        np_ids = ids.numpy() if ids is not None else None
        np_writes = writes.numpy()
        np_starts = starts.numpy() if starts is not None else None
        np_tables = tables.numpy()
        np_states = states.numpy() if states is not None else None
        if np_positions is not None:
            np_positions.fill(0)
            np_ids.fill(-1)
            np_starts.fill(0)
            np_states.fill(-1)
        np_writes.fill(-1)
        np_tables.fill(-1)
        for group, requests in enumerate(groups):
            for batch_row, (request, offset, _pages, pages_arr) in enumerate(requests):
                count = len(request.token_ids)
                section = slice(offset, offset + count)
                if ratio == 2:
                    np_positions[group, section] = np.arange(request.start, request.end, dtype=np.int32)
                    np_ids[group, section] = batch_row
                    np_starts[group, batch_row + 1:] = offset + count
                    np_states[group, batch_row, 0] = request.state_slot
                if pages_arr.size:
                    np_tables[group, batch_row, :pages_arr.size] = pages_arr
                p64 = np.arange(request.start, request.end, dtype=np.int64)
                if ratio == 1:
                    publish = p64 >= request.shared_prefix_tokens
                else:
                    publish = ((p64 & 1) == 1) & (p64 >= request.shared_prefix_tokens)
                if publish.any():
                    logical = p64[publish] if ratio == 1 else (p64[publish] >> 1)
                    page_idx = logical // storage_rows
                    np_writes[group, section][publish] = (
                        pages_arr[page_idx].astype(np.int64) * storage_rows + (logical % storage_rows)
                    )
        def replicate(tensor):
            if tensor is None or topology.tp == 1:
                return tensor
            return tensor.repeat_interleave(topology.tp, dim=0)
        return CompressedMetadata(*(replicate(t) for t in (positions, ids, starts, writes, tables, states)),
                                  tuple(counts))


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
        raw_wkv = torch.stack(wkv_values)
        # The Engram ABI flattens the two layer scale matrices along the
        # group axis: [2 * (ENGRAM_K // 32), KV_OUT].  The weight and gate
        # tensors keep an explicit layer dimension, so their layouts cannot
        # be handled by the same stack operation.
        raw_wkv_scale = torch.cat(scale_values, dim=0)
        try:
            pack_engram_projection = importlib.import_module(
                "models.deepseek_v4_1_flash.engram"
            ).pack_engram_projection
        except (ImportError, AttributeError):
            pack_engram_projection = None
        if pack_engram_projection is not None:
            raw_wkv, raw_wkv_scale = pack_engram_projection(raw_wkv, raw_wkv_scale)
        def shared(value):
            return value.unsqueeze(0).expand(topology.world, *value.shape).contiguous().share_memory_()
        self.wkv = shared(raw_wkv)
        self.wkv_scale = shared(raw_wkv_scale)
        self.weight = shared(torch.stack(gate_values))
        self.token_map = self.host.token_map.to(torch.int32).contiguous().share_memory_()
        self.multipliers = self.host.multipliers.to(torch.int64).contiguous().share_memory_()
        self.primes = self.host.primes.reshape(len(layers), -1).to(torch.int32).contiguous().share_memory_()
        self.offsets = self.host.offsets.to(torch.int32).contiguous().share_memory_()
        self._staged_rows: dict[tuple[int, int, tuple[int, ...]], list[int]] = {}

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
            ids_np = ids.numpy()
            cache_key = (id(target), target.data_ptr(), tuple(target.shape))
            staged_rows = getattr(self, "_staged_rows", None)
            if staged_rows is None:
                staged_rows = {}
                self._staged_rows = staged_rows
            prev_rows = staged_rows.get(cache_key)
            if prev_rows is None or len(prev_rows) != topology.dp:
                ids_np.fill(-1)
                prev_rows = [0] * topology.dp
            offsets = [0] * topology.dp
            try:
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
                    values_np = values.numpy()
                    for tp_rank in range(topology.tp):
                        rank = request.partition * topology.tp + tp_rank
                        ids_np[rank, :, start:start + count] = values_np
                        if row_stride is not None and count < row_stride:
                            ids_np[rank, :, start + count:start + row_stride].fill(-1)
                    offsets[request.partition] += count if row_stride is None else row_stride
                for dp_rank, used in enumerate(offsets):
                    prev_used = prev_rows[dp_rank]
                    if used < prev_used:
                        for tp_rank in range(topology.tp):
                            rank = dp_rank * topology.tp + tp_rank
                            ids_np[rank, :, used:prev_used].fill(-1)
                staged_rows[cache_key] = offsets
            except BaseException:
                staged_rows.pop(cache_key, None)
                raise

    def stage_ids_preview(self, target, step, topology, tails_by_req, *, row_stride=None):
        """Stage Engram hash IDs into ``target`` off the device lane without mutating history."""
        with profile_span("v41.HostEngramResources.stage_ids_preview", cat="v41.engram", level="verbose"):
            ids = target.view(topology.world, 2, topology.capacity, self.host.layout.hash_columns)
            ids_np = ids.numpy()
            cache_key = (id(target), target.data_ptr(), tuple(target.shape))
            staged_rows = getattr(self, "_staged_rows", None)
            if staged_rows is None:
                staged_rows = {}
                self._staged_rows = staged_rows
            prev_rows = staged_rows.get(cache_key)
            if prev_rows is None or len(prev_rows) != topology.dp:
                prev_rows = None
            offsets = [0] * topology.dp
            commits = []
            try:
                for request in step.requests:
                    start = offsets[request.partition]
                    count = len(request.token_ids)
                    if start + count > topology.capacity:
                        raise ValueError("Engram rows must fit the current-token capacity")
                    if row_stride is not None and count > row_stride:
                        raise ValueError("Engram active rows exceed the request stride")
                    values, compressed_chunk = self.host.preview_hash_ids(
                        request.token_ids,
                        tails_by_req.get(request.request_id),
                    )
                    values_np = values.numpy()
                    for tp_rank in range(topology.tp):
                        rank = request.partition * topology.tp + tp_rank
                        ids_np[rank, :, start:start + count] = values_np
                        if row_stride is not None and count < row_stride:
                            ids_np[rank, :, start + count:start + row_stride].fill(-1)
                    offsets[request.partition] += count if row_stride is None else row_stride
                    commits.append((
                        request.request_id,
                        request.start,
                        request.token_ids,
                        compressed_chunk,
                        request.shared_prefix_tokens,
                    ))
                for dp_rank, written in enumerate(offsets):
                    clear_end = topology.capacity if prev_rows is None else prev_rows[dp_rank]
                    if written < clear_end:
                        for tp_rank in range(topology.tp):
                            rank = dp_rank * topology.tp + tp_rank
                            ids_np[rank, :, written:clear_end].fill(-1)
                staged_rows[cache_key] = offsets
            except BaseException:
                staged_rows.pop(cache_key, None)
                raise
            return tuple(commits)

    def commit_staged_ids(self, commits) -> None:
        """Commit pre-staged Engram chunk histories onto the device lane."""
        with profile_span("v41.HostEngramResources.commit_staged_ids", cat="v41.engram", level="verbose"):
            for request_id, start, token_ids, compressed_chunk, shared in commits:
                self.host.commit_pre_hashed(
                    request_id,
                    start,
                    token_ids,
                    compressed_chunk,
                    shared_prefix_tokens=shared,
                )


class ResidentEngramWeights:
    def __init__(self, worker, host, *, external_domain=False, prefill_capacity=None):
        self.worker = worker
        self.host = host
        self._owned = []
        self._domain = None
        self._prefill_gather_domain = None
        self.scales = None
        self.payload = None
        self.prefill_scales = None
        self.prefill_payload = None
        self.prefill_gatherer = None
        try:
            for value in (host.wkv, host.wkv_scale, host.weight):
                self._owned.append(worker.alloc_stacked_tensor(value))
            if external_domain:
                storage = os.environ.get("PYPTO_V41_ENGRAM_STORAGE", "host").strip().lower()
                if storage not in ("host", "device"):
                    raise ValueError(f"unsupported PYPTO_V41_ENGRAM_STORAGE: {storage!r}")
                if storage == "device":
                    self._domain = worker.create_comm_domain(
                        members=tuple(range(host.window_sources.ranks)),
                        buffers=host.window_sources.domain_buffer_specs(),
                        memory_source="device",
                        workspace_engines=(),
                        window_sources=None,
                    )
                else:
                    with host.window_sources.open() as sources:
                        self._domain = worker.create_comm_domain(
                            members=tuple(range(host.window_sources.ranks)),
                            buffers=host.window_sources.domain_buffer_specs(),
                            memory_source="host",
                            workspace_engines=(),
                            window_sources=sources,
                        )
                self.scales = self._domain.tensor("engram_scales")
                self.payload = self._domain.tensor("engram_payload")
                if storage == "host" and is_prefill_gathered_enabled() and prefill_capacity:
                    from pypto import DataType
                    from pypto.runtime import DomainBufferSpec

                    ranks = host.window_sources.ranks
                    gather_rows = ENGRAM_PREFILL_SLOTS * 2 * int(prefill_capacity)
                    zero_scales = torch.zeros((gather_rows, ENGRAM_SCALE_K), dtype=torch.uint8)
                    zero_payload = torch.zeros((gather_rows, ENGRAM_K), dtype=torch.uint8)
                    self._prefill_gather_domain = worker.create_comm_domain(
                        members=tuple(range(ranks)),
                        buffers=(
                            DomainBufferSpec("engram_scales", (gather_rows, ENGRAM_SCALE_K), DataType.UINT8),
                            DomainBufferSpec("engram_payload", (gather_rows, ENGRAM_K), DataType.UINT8),
                        ),
                        memory_source="host",
                        workspace_engines=(),
                        window_sources={
                            "engram_scales": [zero_scales] * ranks,
                            "engram_payload": [zero_payload] * ranks,
                        },
                    )
                    self.prefill_scales = self._prefill_gather_domain.tensor("engram_scales")
                    self.prefill_payload = self._prefill_gather_domain.tensor("engram_payload")
                    self.prefill_gatherer = PrefillEngramGatherer(
                        self._domain,
                        self._prefill_gather_domain,
                        ranks=ranks,
                        shard_rows=host.window_sources.shard_rows,
                        capacity=int(prefill_capacity),
                    )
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
        self.prefill_gatherer = None
        if self._prefill_gather_domain is not None:
            domain = self._prefill_gather_domain
            self._prefill_gather_domain = None
            self.prefill_scales = None
            self.prefill_payload = None
            try:
                domain.release()
            except BaseException as exc:
                first_error = exc
        if self._domain is not None:
            domain = self._domain
            self._domain = None
            self.scales = None
            self.payload = None
            try:
                domain.release()
            except BaseException as exc:
                if first_error is None:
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


_MAIN_PLAN_LANES: dict[int, np.ndarray] = {
    64: np.arange(64, dtype=np.int32),
    128: np.arange(128, dtype=np.int32),
}
_MAIN_PLAN_ARANGE: np.ndarray = np.arange(262144, dtype=np.int32)


def _main_plan_arange(length: int) -> np.ndarray:
    global _MAIN_PLAN_ARANGE
    if length > _MAIN_PLAN_ARANGE.shape[0]:
        new_len = max(length, _MAIN_PLAN_ARANGE.shape[0] * 2)
        _MAIN_PLAN_ARANGE = np.arange(new_len, dtype=np.int32)
    return _MAIN_PLAN_ARANGE[:length]


def _clear_main_map_entries(
    inverse_out: torch.Tensor,
    entries: Sequence[tuple[int, np.ndarray | None, tuple[int, int] | None]],
) -> None:
    inv_np = inverse_out.numpy()
    pool_rows = inv_np.shape[0]
    for page, full_blks, tail in entries:
        if full_blks is not None and full_blks.size:
            pool_blocks = pool_rows // page
            inv_np[:pool_blocks * page].reshape(pool_blocks, page)[full_blks] = -1
        if tail is not None:
            inv_np[tail[0]:tail[1]] = -1


def _copy_main_map_entries(
    dst: torch.Tensor,
    src: torch.Tensor,
    entries: Sequence[tuple[int, np.ndarray | None, tuple[int, int] | None]],
) -> None:
    dst_np = dst.numpy()
    src_np = src.numpy()
    pool_rows = dst_np.shape[0]
    for page, full_blks, tail in entries:
        if full_blks is not None and full_blks.size:
            pool_blocks = pool_rows // page
            dst_2d = dst_np[:pool_blocks * page].reshape(pool_blocks, page)
            src_2d = src_np[:pool_blocks * page].reshape(pool_blocks, page)
            dst_2d[full_blks] = src_2d[full_blks]
        if tail is not None:
            dst_np[tail[0]:tail[1]] = src_np[tail[0]:tail[1]]


def _pack_c1a_store_slots_int32(
    slots_np: np.ndarray,
    out_np: np.ndarray,
    cache_rows: int,
) -> None:
    """Pack [world, capacity] C1A write slots to INT32 matching pypto-lib#2305."""
    valid = (slots_np >= 0) & (slots_np < cache_rows)
    writers = np.where(valid, slots_np, -1).astype(np.int32, copy=False)
    for r in range(writers.shape[0]):
        row = writers[r]
        if row.size > 1 and np.any(row[1:] <= row[:-1]):
            row = row.copy()
            order = np.argsort(row, kind="stable")
            ordered = row[order]
            dup = (ordered[:-1] >= 0) & (ordered[:-1] == ordered[1:])
            if np.any(dup):
                row[order[:-1][dup]] = -1
        out_np[r] = row


def _prefill_shape_bucketing_enabled() -> bool:
    raw = os.environ.get("PYPTO_V41_PREFILL_SHAPE_BUCKETING", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    pgo_mode = os.environ.get("PYPTO_V41_PREFILL_CALENDAR_PGO_MODE", "").strip().lower()
    return pgo_mode not in ("", "off", "0_off", "none")


def _bucket_pow2(value: int, *, min_val: int, max_val: int) -> int:
    target = max(int(value), int(min_val))
    if target >= max_val:
        return int(max_val)
    p = 1 << (target - 1).bit_length()
    return min(p, int(max_val))


def _fill_prefill_main_plan(
    main_out: torch.Tensor,
    inverse_out: torch.Tensor,
    *,
    query_lens: Sequence[int],
    end_positions: Sequence[int],
    block_table: torch.Tensor,
    ratio: int,
    pre_filled: bool = False,
    write_map: bool = True,
) -> list[tuple[int, np.ndarray | None, tuple[int, int] | None]]:
    """Populate contiguous physical compressed-cache rows and their inverse pool map."""
    if not pre_filled:
        main_out.fill_(-1)
        if write_map:
            inverse_out.fill_(-1)
    page = 128 // ratio
    pool_rows = int(inverse_out.shape[0])
    main_capacity = int(main_out.shape[0])
    fast_numpy = (
        page in _MAIN_PLAN_LANES
        and main_out.device.type == "cpu"
        and inverse_out.device.type == "cpu"
        and block_table.device.type == "cpu"
        and main_out.dtype == torch.int32
        and inverse_out.dtype == torch.int32
        and block_table.dtype == torch.int32
        and main_out.is_contiguous()
        and inverse_out.is_contiguous()
        and block_table.is_contiguous()
    )
    dirty_entries: list[tuple[int, np.ndarray | None, tuple[int, int] | None]] = []
    if fast_numpy:
        lane = _MAIN_PLAN_LANES[page]
        m_np = main_out.numpy()
        bt_np = block_table.numpy()
        if write_map:
            inv_np = inverse_out.numpy()
            pool_blocks = pool_rows // page
            inv_2d = inv_np[:pool_blocks * page].reshape(pool_blocks, page)
        total_rows = sum(end_pos // ratio for count, end_pos in zip(query_lens, end_positions, strict=True) if count)
        if total_rows > main_capacity:
            raise ValueError("compressed prefill cache plan exceeds its page table or workspace")
        arange_all = _main_plan_arange(total_rows) if write_map else None
        cursor = 0
        for req_idx, (count, end_pos) in enumerate(zip(query_lens, end_positions, strict=True)):
            if count == 0:
                continue
            num_rows = end_pos // ratio
            if num_rows == 0:
                continue
            full_blks = num_rows // page
            rem = num_rows - full_blks * page
            needed_blks = full_blks + (1 if rem else 0)
            if needed_blks > bt_np.shape[1]:
                raise ValueError("compressed prefill cache plan exceeds its page table or workspace")
            blk_ids_written: np.ndarray | None = None
            tail_written: tuple[int, int] | None = None
            if full_blks:
                blk_ids = bt_np[req_idx, :full_blks]
                if int(blk_ids.min()) < 0 or (write_map and int(blk_ids.max()) >= pool_blocks):
                    raise ValueError("compressed prefill cache plan exceeds its page table or workspace")
                full_rows = full_blks * page
                m_2d = m_np[cursor:cursor + full_rows].reshape(full_blks, page)
                np.add(blk_ids[:, None] * page, lane[None, :], out=m_2d)
                if write_map:
                    inv_2d[blk_ids] = arange_all[cursor:cursor + full_rows].reshape(full_blks, page)
                    blk_ids_written = blk_ids.copy()
                cursor += full_rows
            if rem:
                b_last = int(bt_np[req_idx, full_blks])
                if b_last < 0 or (write_map and b_last * page + rem > pool_rows):
                    raise ValueError("compressed prefill cache plan exceeds its page table or workspace")
                base = b_last * page
                np.add(base, lane[:rem], out=m_np[cursor:cursor + rem])
                if write_map:
                    inv_np[base:base + rem] = arange_all[cursor:cursor + rem]
                    tail_written = (base, base + rem)
                cursor += rem
            if write_map:
                dirty_entries.append((page, blk_ids_written, tail_written))
        return dirty_entries

    cursor = 0
    for req_idx, (count, end_pos) in enumerate(zip(query_lens, end_positions, strict=True)):
        if count == 0:
            continue
        num_rows = end_pos // ratio
        if num_rows == 0:
            continue
        if cursor + num_rows > main_capacity:
            raise ValueError("compressed prefill cache plan exceeds its page table or workspace")
        logical_main = torch.arange(num_rows, dtype=torch.int64)
        ids = block_table[req_idx, logical_main // page].long()
        physical = ids * page + (logical_main % page)
        if bool((ids < 0).any()) or bool((physical >= pool_rows).any()):
            raise ValueError("compressed prefill cache plan exceeds its page table or workspace")
        main_out[cursor:cursor + num_rows] = physical.int()
        inverse_out[physical] = torch.arange(cursor, cursor + num_rows, dtype=torch.int32)
        cursor += num_rows
    return dirty_entries


def _make_prefill_swa_plan(
    window_indices: torch.Tensor,
    query_lens: Sequence[int],
    retained_counts: Sequence[int],
    history_capacity: int,
    *,
    indices_out: torch.Tensor | None = None,
    history_out: torch.Tensor | None = None,
    clear_tail: bool = True,
    trusted_dense_windows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate physical SWA window indices into kv_work indices and packed history slots."""
    if history_out is None:
        history = torch.empty((history_capacity,), dtype=torch.int32)
    else:
        history = history_out
    np_hist = history.numpy()
    np_hist.fill(-1)
    in_place = indices_out is not None and indices_out.data_ptr() == window_indices.data_ptr()
    if indices_out is None:
        indices = torch.empty_like(window_indices)
        np_out = indices.numpy()
        np_out.fill(-1)
    else:
        indices = indices_out
        np_out = indices.numpy()
        if not in_place:
            np_out.fill(-1)
    np_src = window_indices.numpy()
    lane = _SWA_LANE_I32
    row = h = 0
    for count, retained in zip(query_lens, retained_counts, strict=True):
        if count < 0 or retained < 0 or row + count > len(indices):
            raise ValueError("invalid packed prefill SWA request")
        if count == 0:
            continue
        if h + retained > history_capacity:
            raise ValueError("prefill history workspace is too small")
        src_block = np_src[row:row + count]
        if retained:
            first_history = src_block[0, :retained].copy()
            np_hist[h:h + retained] = first_history
        else:
            first_history = None
        seq = np.empty(retained + count, dtype=np.int32)
        if retained:
            seq[:retained] = np.arange(h, h + retained, dtype=np.int32)
        seq[retained:] = np.arange(history_capacity + row, history_capacity + row + count, dtype=np.int32)
        short = min(count, max(0, 127 - retained))
        start_off = max(0, retained - 127)
        if short == 0 and (trusted_dense_windows or int(src_block.min()) >= 0):
            np_out[row:row + count] = sliding_window_view(seq[start_off:], 128)
        else:
            src_ge0 = src_block >= 0
            if retained and first_history is not None and bool((first_history < 0).any()):
                t = np.arange(count, dtype=np.int32)[:, None]
                width = np.minimum(retained + t + 1, 128)
                relative = t - width + 1 + lane
                live = (lane < width) & src_ge0
                referenced = relative[live & (relative < 0)] + retained
                if referenced.size and bool((first_history[referenced] < 0).any()):
                    raise ValueError("prefill query references an absent historical SWA row")
            if short > 0:
                short_w = retained + short
                out_short = np_out[row:row + short]
                if short_w < 128:
                    out_short[:, short_w:] = -1
                widths = (retained + np.arange(short, dtype=np.int32) + 1)[:, None]
                live_short = (lane[:short_w] < widths) & src_ge0[:short, :short_w]
                out_short[:, :short_w] = np.where(live_short, seq[:short_w], -1)
            if short < count:
                full_win = sliding_window_view(seq[start_off:], 128)
                if bool(src_ge0[short:].all()):
                    np_out[row + short:row + count] = full_win
                else:
                    np_out[row + short:row + count] = np.where(src_ge0[short:], full_win, -1)
        row += count
        h += retained
    if clear_tail and in_place and row < len(indices):
        np_out[row:] = -1
    return indices, history


def _prefill_store_tail(slots: torch.Tensor, query_lens: Sequence[int], window: int = 128) -> torch.Tensor:
    """Keep only the last window of each request in the persistent SWA pool."""
    result = slots.clone()
    _prefill_store_tail_inplace(result, query_lens, window=window)
    return result


def _prefill_store_tail_inplace(
    slots: torch.Tensor, query_lens: Sequence[int], window: int = 128, *, clear_tail: bool = True,
) -> None:
    """In-place version of _prefill_store_tail."""
    target = slots.numpy() if slots.device.type == "cpu" and slots.is_contiguous() else slots
    begin = 0
    for count in query_lens:
        drop = max(0, count - window)
        if drop:
            target[begin:begin + drop] = -1
        begin += count
    if clear_tail and begin < len(slots):
        target[begin:] = -1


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
        positions = torch.empty((topology.dp, topology.capacity), dtype=torch.int64)
        slots = torch.empty_like(positions)
        restore = torch.empty_like(positions)
        indices = torch.empty((topology.dp, topology.capacity, 128), dtype=torch.int32)
        np_positions = positions.numpy()
        np_slots = slots.numpy()
        np_restore = restore.numpy()
        np_indices = indices.numpy()
        np_positions.fill(0)
        np_slots.fill(-1)
        np_restore.fill(-1)
        for group, row, start, count, pages, valid_from, read_pages in ranges:
            n_pages = len(pages)
            pages_i64 = np.asarray(pages, dtype=np.int64)

            def ring_slots_vec(pos_arr: np.ndarray, *, allow_read_pages: bool = True) -> np.ndarray:
                blocks = pos_arr >> 7
                res_arr = pages_i64[blocks % n_pages] * 128 + (pos_arr & 127)
                if allow_read_pages and read_pages:
                    for blk, phys in read_pages.items():
                        mask = (pos_arr < start) & (blocks == blk)
                        if mask.any():
                            res_arr[mask] = phys * 128 + (pos_arr[mask] & 127)
                return res_arr

            if count > 1:
                section = slice(row, row + count)
                current = np.arange(start, start + count, dtype=np.int64)
                np_positions[group, section] = current
                if scratch_base is not None:
                    base_slot = scratch_base * 128 + row
                    active_slots = np.arange(base_slot, base_slot + count, dtype=np.int64)
                    tail = min(count, 128)
                    tail_pos = np.arange(start + count - tail, start + count, dtype=np.int64)
                    np_restore[group, row + count - tail:row + count] = ring_slots_vec(
                        tail_pos, allow_read_pages=False,
                    )
                else:
                    active_slots = ring_slots_vec(current, allow_read_pages=False)
                np_slots[group, section] = active_slots
                first = max(valid_from, start - 127)
                if first < start + count:
                    hist_len = max(0, start - first)
                    act_start = max(0, first - start)
                    if act_start > 0:
                        np_indices[group, row:row + act_start] = -1
                    stream = np.empty(hist_len + (count - act_start), dtype=np.int32)
                    if hist_len > 0:
                        hist_pos = np.arange(first, start, dtype=np.int64)
                        stream[:hist_len] = ring_slots_vec(hist_pos, allow_read_pages=True).astype(np.int32)
                    stream[hist_len:] = active_slots[act_start:].astype(np.int32)
                    left = act_start
                    short = min(count, max(left, first + 127 - start))
                    if short > left:
                        width = start + short - first
                        cols = np.arange(width, dtype=np.int64)
                        lengths = current[left:short] - first + 1
                        np_indices[group, row + left:row + short, :width] = np.where(
                            cols < lengths[:, None], stream[:width], -1,
                        )
                        if width < 128:
                            np_indices[group, row + left:row + short, width:] = -1
                    if short < count:
                        offset = start + short - 127 - first
                        np_indices[group, row + short:row + count] = sliding_window_view(stream[offset:], 128)
                else:
                    np_indices[group, row:row + count] = -1
                continue
            position = start
            np_positions[group, row] = position
            pos_single = np.array([position], dtype=np.int64)
            ring_pos = int(ring_slots_vec(pos_single, allow_read_pages=False)[0])
            np_slots[group, row] = ring_pos if scratch_base is None else scratch_base * 128 + row
            if scratch_base is not None:
                np_restore[group, row] = ring_pos
            np_indices[group, row] = -1
            vis_start = max(valid_from, position - 127)
            if vis_start <= position:
                vis_pos = np.arange(vis_start, position + 1, dtype=np.int64)
                addrs = ring_slots_vec(vis_pos, allow_read_pages=True).astype(np.int32)
                if scratch_base is not None:
                    addrs[-1] = scratch_base * 128 + row
                np_indices[group, row, :addrs.size] = addrs
        for group, used in enumerate(counts):
            if used < topology.capacity:
                np_indices[group, used:] = -1
        if topology.tp == 1:
            return SwaWindowMetadata(positions, slots, indices, tuple(counts), restore)
        return SwaWindowMetadata(
            positions.repeat_interleave(topology.tp, dim=0),
            slots.repeat_interleave(topology.tp, dim=0),
            indices.repeat_interleave(topology.tp, dim=0), tuple(counts),
            restore.repeat_interleave(topology.tp, dim=0),
        )


@dataclass(frozen=True)
class FinalOutputRows:
    indices: torch.Tensor
    locations: tuple[tuple[int, int], ...]


def prepare_final_output_rows(request_last_rows, indices: torch.Tensor, *,
                              local_capacity: int) -> FinalOutputRows:
    """Stage final-token rows into a pre-fork shared buffer in request order."""
    if type(local_capacity) is not int or local_capacity <= 0:
        raise ValueError("final output requires valid packed inputs and rank capacities")
    if (not isinstance(indices, torch.Tensor) or indices.device.type != "cpu"
            or indices.dtype != torch.int32 or indices.ndim != 2
            or min(indices.shape) <= 0 or not indices.is_contiguous() or not indices.is_shared()):
        raise ValueError("LM-head row indices must be a pre-fork shared CPU INT32 matrix")
    world, max_logit_rows = indices.shape
    counts = [0] * world
    locations = []
    selected = set()
    for rank, row in request_last_rows:
        if (type(rank) is not int or not 0 <= rank < world or type(row) is not int
                or not 0 <= row < local_capacity):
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
    for (rank, row), (_, slot) in zip(request_last_rows, locations):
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
                           dtype=torch.bfloat16).share_memory_()
    pre_mix = torch.empty((topology.world, topology.local_capacity, 4),
                          dtype=torch.float32).share_memory_()
    return InputHostResources(topology, residual, pre_mix)


class InputStateRuntime:
    """Upload each packed step into fixed device handles for its phase capacity."""

    def __init__(self, worker, host: InputHostResources):
        if not isinstance(host, InputHostResources):
            raise ValueError("input state requires pre-fork host resources")
        for tensor, expected_dtype in ((host.residual, torch.bfloat16), (host.pre_mix, torch.float32)):
            if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                    or tensor.dtype != expected_dtype
                    or not tensor.is_shared() or not tensor.is_contiguous()):
                raise ValueError("input staging must be contiguous shared CPU BF16 residual and FP32 pre_mix")
        topology = host.topology
        if (host.residual.shape[:3] != (topology.world, topology.local_capacity, 4)
                or host.pre_mix.shape != host.residual.shape[:-1]):
            raise ValueError("input staging shapes disagree with the TP-local layout")
        self.worker, self.host = worker, host
        self.failed = False
        self._resident = []
        try:
            self.residual = alloc_device_buffer(worker, host.residual.shape, torch.bfloat16, stacked=True)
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


class PrefillMetadataResources:
    """Keep C2A and C1A page/length contracts separate for full forwards."""

    def __init__(self, topology, *, max_seq_len, max_requests, window_pages,
                 c2a_pages, c1a_pages, rope_tables, compressed_rope_tables,
                 full_hidden_size=None, dspark_hidden_size=None, engram_k=6144,
                 dspark_prefill=False, bounded_decoder_replay=False,
                 allocate_rope_tables=True, allocate_full_embedding=True):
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
        self.max_seq_len = max_seq_len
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
            if fill is not None:
                value.fill_(fill)
            self.fields[name] = value
            return value

        world, tokens, width = topology.world, topology.capacity, rope_tables[0].shape[1]
        if type(engram_k) is not int or engram_k <= 0 or engram_k % 256:
            raise ValueError("Engram width must be a positive multiple of the 256-wide hash head")
        shared("engram_ids", (world, 2 * tokens * engram_k // 256, 1), torch.int32, -1)
        if full_hidden_size is None:
            shared("moe_counts", (world,), torch.int32)
        shared("window_slots", (world, tokens), torch.int64, -1)
        shared("window_indices", (world, tokens, 128), torch.int32, -1)
        shared("window_restore_slots", (world, tokens), torch.int64, -1)
        self._active_index_tables = {}
        for prefix in self.compressed_pages:
            block_tokens = 128
            # Columns cover one request's history; entries address the whole physical pool.
            table_pages = (max_seq_len + block_tokens - 1) // block_tokens
            for name, shape, dtype, fill in (
                ("position_ids", (world, tokens), torch.int32, 0),
                ("request_ids", (world, tokens), torch.int32, -1),
                ("query_start_loc", (world, max_requests + 1), torch.int32, 0),
                ("compressed_slots", (world, tokens), torch.int64, -1),
                ("index_block_table", (world, max_requests, table_pages), torch.int32, -1),
                ("state_block_table", (world, max_requests, 1), torch.int32, -1),
            ):
                if prefix == "c2a" or name in ("compressed_slots", "index_block_table"):
                    shared(prefix + "_" + name, shape, dtype, fill)
            if full_hidden_size is not None and prefix == "c1a":
                shared("full_c1a_compressed_slots", (world, tokens), torch.int32, -1)
            if full_hidden_size is not None:
                key = prefix + "_index_block_table"
                self._active_index_tables[key] = self.fields[key].view(-1)[:world * max_requests].view(
                    world, max_requests, 1,
                )
        self.tables = {"": rope_tables}
        self.compressed_tables = compressed_rope_tables
        if allocate_rope_tables:
            for suffix, base, compressed in zip(("cos", "sin"), rope_tables,
                                                 compressed_rope_tables):
                tables = shared("full_freqs_" + suffix,
                                (world, 2, max_seq_len, width), torch.float32)
                tables[:, 0].copy_(base[:max_seq_len])
                tables[:, 1].copy_(compressed[:max_seq_len])
            qkv_rope = shared("qkv_rope_tables", (world, 2, max_seq_len, 2 * width), torch.float32)
            qkv_rope[:, 0].copy_(torch.cat(
                (rope_tables[0][:max_seq_len], rope_tables[1][:max_seq_len]), dim=-1,
            ))
            qkv_rope[:, 1].copy_(torch.cat(
                (compressed_rope_tables[0][:max_seq_len], compressed_rope_tables[1][:max_seq_len]), dim=-1,
            ))
        shared("decode_window_slots", (world, tokens), torch.int32, -1)
        if full_hidden_size is not None:
            if allocate_full_embedding:
                shared("full_embedding", (world, tokens, full_hidden_size), torch.bfloat16)
            embedding_ids = shared("full_embedding_ids", (world, tokens), torch.int64)
            embedding_ids.copy_(
                torch.arange(tokens, dtype=torch.int64).expand(world, -1))
            initial_pre = shared("full_initial_pre", (world, tokens, 4), torch.float32)
            initial_pre.zero_()
            initial_pre[:, :, 0] = 1
            self._full_row_ids = torch.arange(tokens, dtype=torch.int32)
            shared("full_identity_rows", (world, tokens), torch.int32, -1)
            shared("full_counts", (world, 2), torch.int32)
            shared("full_replay_rows", (world, tokens), torch.int32, -1)
            shared("full_position_ids", (world, 2, tokens), torch.int32, -1)
            shared("full_window_slots", (world, 2, tokens), torch.int64, -1)
            shared("full_window_indices", (world, 2, tokens, 128), torch.int32, -1)
            shared("full_token_requests", (world, 2, tokens), torch.int32, -1)
            shared("full_query_starts", (world, 2, max_requests + 1), torch.int32)
            max_logit_rows = (max_requests + 15) // 16 * 16
            self._full_logit_rows_cap = max_logit_rows
            shared("full_logit_rows", (world, max_logit_rows), torch.int32, -1)
            shared("full_sampled_ids", (world, max_logit_rows, 8), torch.int32, -1)
            shared("full_sampling_temperatures", (world, max_logit_rows), torch.float32, SAMPLING_EPS)
            shared("full_sampling_top_ks", (world, max_logit_rows), torch.int32, -1)
            shared("full_sampling_top_ps", (world, max_logit_rows), torch.float32, 1.0)
            shared("full_sampling_seeds", (world, max_logit_rows), torch.int64, 0)
            shared("full_sampling_positions", (world, max_logit_rows), torch.int32, 0)
            hist_cap_max = max(1, max_requests * 127)
            main_cap_max = max(1, max_requests * max_seq_len)
            map_rows = max(1, c2a_pages * 64, c1a_pages * 128)
            # Defer faulting multi-GiB dynamic plan backing buffers until stage_full
            # fills the active per-step slices.
            shared("full_history_slots_buf", (world * 2 * hist_cap_max,), torch.int32, None)
            shared("full_main_slots_buf", (world * 2 * 2 * main_cap_max,), torch.int32, None)
            shared("full_main_map", (world, 2, 2, map_rows), torch.int32, None)
            self._main_map_view = self.fields["full_main_map"].view(-1)[:world * 4].view(world, 2, 2, 1)
            self._main_map_view.fill_(-1)
            self._history_slots_view = self.fields["full_history_slots_buf"][:world * 2].view(world, 2, 1)
            self._history_slots_view.fill_(-1)
            self._main_slots_view = self.fields["full_main_slots_buf"][:world * 2 * 2].view(world, 2, 2, 1)
            self._main_slots_view.fill_(-1)
            self._stage1_dirty_rows = [0] * world
        else:
            self._history_slots_view = None
            self._main_slots_view = None
            self._stage1_dirty_rows = []
        if dspark_hidden_size is not None:
            shared("dspark_target_hidden", (world, tokens, dspark_hidden_size), torch.bfloat16)
        if self.dspark_prefill:
            shared("draft_num_tokens", (world, 1), torch.int32, 0)
            shared("draft_context_slots", (world, DSPARK_DRAFT_LAYERS, tokens), torch.int64, -1)
            shared("draft_context_rope_cos", (world, tokens, width), torch.float32, 0)
            shared("draft_context_rope_sin", (world, tokens, width), torch.float32, 0)
        self._draft_dirty_end = [0] * world
        self._draft_dirty_ranges = [(tokens, 0)] * world

    @property
    def inherited_host_tensors(self):
        return tuple(self.fields.values())

    def stage(self, step, engram=None):
        # DP8 at the maximum 4096-row capacity needs 33 MiB of SWA scratch.
        with profile_span('v41.PrefillMetadataResources.stage', cat='v41.host', level='verbose'):
            swa = prepare_swa_window_metadata(
                step, self.topology, cache_pages=self.window_pages, max_prepare_bytes=64 << 20,
                scratch_base=self.window_scratch_base if step.phase == "prefill" else None)
            np.copyto(self.fields["window_slots"].numpy(), swa.window_slots.numpy())
            np.copyto(self.fields["decode_window_slots"].numpy(), swa.window_slots.numpy())
            np.copyto(self.fields["window_indices"].numpy(), swa.window_indices.numpy())
            np.copyto(self.fields["window_restore_slots"].numpy(), swa.window_restore_slots.numpy())
            if self.full_hidden_size is None:
                _, moe = self.topology.counts(swa.group_counts)
                self.fields["moe_counts"].numpy()[:] = moe
            if engram is not None:
                engram.stage_ids(self.fields["engram_ids"], step, self.topology)
            for prefix, ratio in (("c2a", 2), ("c1a", 1)):
                metadata = prepare_compressed_metadata(
                    step, self.topology, ratio=ratio, compressed_group=prefix,
                    cache_pages=self.compressed_pages[prefix], max_requests=self.max_requests,
                    state_blocks=self.max_requests,
                    max_prepare_bytes=64 << 20,
                )
                if metadata.group_counts != swa.group_counts:
                    raise ValueError("SWA and compressed metadata token layouts disagree")
                names = ("position_ids", "request_ids", "query_start_loc", "state_block_table") if prefix == "c2a" else ()
                for name in (*names, "compressed_slots"):
                    np.copyto(self.fields[prefix + "_" + name].numpy(), getattr(metadata, name).numpy())
                if prefix == "c1a" and "full_c1a_compressed_slots" in self.fields:
                    _pack_c1a_store_slots_int32(
                        metadata.compressed_slots.numpy(),
                        self.fields["full_c1a_compressed_slots"].numpy(),
                        self.compressed_pages["c1a"] * 128,
                    )
                table = self.fields[prefix + "_index_block_table"]
                source = metadata.index_block_table
                if source.shape[2] > table.shape[2]:
                    raise ValueError("compressed page table exceeds its pre-fork capacity")
                if self.full_hidden_size is None:
                    table_np = table.numpy()
                    table_np.fill(-1)
                    table_np[:, :, :source.shape[2]] = source.numpy()
                else:
                    last = max((req.end for req in step.requests), default=0)
                    width = min(source.shape[2], max(1, (last + 127) // 128))
                    if _prefill_shape_bucketing_enabled():
                        bucket_w = _bucket_pow2(width, min_val=32, max_val=table.shape[2])
                        view = table.view(-1)[:source.shape[0] * source.shape[1] * bucket_w].view(
                            source.shape[0], source.shape[1], bucket_w,
                        )
                        view_np = view.numpy()
                        if bucket_w > width:
                            view_np[:, :, width:] = -1
                        view_np[:, :, :width] = source.numpy()[:, :, :width]
                        self._active_index_tables[prefix + "_index_block_table"] = view
                    else:
                        active = source[:, :, :width]
                        view = table.view(-1)[:active.numel()].view_as(active)
                        view.numpy()[:] = active.numpy()
                        self._active_index_tables[prefix + "_index_block_table"] = view
            return swa.group_counts

    def stage_full(self, step, embeddings=None, engram=None):
        """Lower one chunk into the two-stage lib prefill ABI using scheduler pages."""
        with profile_span('v41.PrefillMetadataResources.stage_full', cat='v41.host', level='verbose'):
            if self.full_hidden_size is None:
                raise ValueError("full prefill staging was not allocated before worker startup")
            if embeddings is not None:
                fields = getattr(self, "fields", None)
                if fields is not None and "full_embedding" not in fields:
                    raise ValueError("full prefill host embedding buffer was not allocated")
                if (not isinstance(embeddings, torch.Tensor) or embeddings.layout != torch.strided
                        or embeddings.device.type != "cpu" or embeddings.dtype != torch.bfloat16
                        or embeddings.ndim != 2):
                    raise ValueError("embeddings must be packed CPU BF16 [active_tokens, hidden_size]")
                if embeddings.shape[1] != self.full_hidden_size:
                    raise ValueError("full prefill embedding width disagrees with the checkpoint")
                if self.topology.tp == 1:
                    if embeddings.shape[0] != sum(len(req.token_ids) for req in step.requests):
                        raise ValueError("prefill embeddings do not match request rows")
                    if not bool(torch.isfinite(embeddings).all()):
                        raise ValueError("embeddings must be finite")
                else:
                    packed = prepare_segment_inputs(embeddings, step, self.topology)
            counts = self.stage(step, engram)
            f = self.fields
            if embeddings is None:
                emb_ids_np = f["full_embedding_ids"].view(
                    self.topology.dp, self.topology.tp, self.topology.capacity,
                ).numpy()
                cursors = [0] * self.topology.dp
                for request in step.requests:
                    dp_rank = request.partition
                    count = len(request.token_ids)
                    start = cursors[dp_rank]
                    emb_ids_np[dp_rank, :, start:start + count] = np.fromiter(
                        request.token_ids, dtype=np.int64, count=count,
                    )
                    cursors[dp_rank] = start + count
                for dp_rank, used in enumerate(cursors):
                    if used < self.topology.capacity:
                        emb_ids_np[dp_rank, :, used:] = 0
            elif self.topology.tp == 1:
                target = f["full_embedding"]
                cursors = [0] * self.topology.world
                source = 0
                for request in step.requests:
                    rank = request.partition
                    count = len(request.token_ids)
                    start = cursors[rank]
                    end = start + count
                    target[rank, start:end].copy_(embeddings[source:source + count])
                    cursors[rank] = end
                    source += count
                if tuple(cursors) != tuple(counts) or source != len(embeddings):
                    raise ValueError("prefill embeddings do not match staged request rows")
                for rank, count in enumerate(cursors):
                    target[rank, count:].zero_()
            else:
                f["full_embedding"].zero_()
                active = packed.row_indices >= 0
                f["full_embedding"][active] = embeddings[packed.row_indices[active]]
            self._last_group_counts = tuple(counts)
            np_identity = f["full_identity_rows"].numpy()
            np_replay = f["full_replay_rows"].numpy()
            np_counts = f["full_counts"].numpy()
            np_row_ids = self._full_row_ids.numpy()
            np_identity.fill(-1)
            np_replay.fill(-1)
            np_counts.fill(0)
            replay_plan = None
            if self.bounded_decoder_replay:
                replay_plan = plan_decoder_replay_batch(step.requests, self.topology.dp)
                _LOG.debug(
                    "V4.1 bounded prefill replay: encoder=%s decoder=%s rows=%s",
                    replay_plan.encoder_counts, replay_plan.decoder_counts,
                    replay_plan.replay_rows,
                )
            self.decoder_replay_plan = replay_plan
            for rank, count in enumerate(counts):
                dp_rank = rank // self.topology.tp
                decoder_count = (replay_plan.decoder_counts[dp_rank]
                                 if replay_plan is not None else count)
                np_counts[rank, 0] = count
                np_counts[rank, 1] = decoder_count
                if count:
                    np_identity[rank, :count] = np_row_ids[:count]
                if replay_plan is None:
                    if decoder_count:
                        np_replay[rank, :decoder_count] = np_row_ids[:decoder_count]
                else:
                    rows = replay_plan.replay_rows[dp_rank]
                    if len(rows) != decoder_count:
                        raise RuntimeError("decoder replay row count disagrees with stage metadata")
                    if decoder_count:
                        if rows[0] == 0 and rows[-1] == decoder_count - 1:
                            np_replay[rank, :decoder_count] = np_row_ids[:decoder_count]
                        else:
                            np_replay[rank, :decoder_count] = np.fromiter(
                                rows, dtype=np.int32, count=decoder_count,
                            )
            world = self.topology.world
            capacity = self.topology.capacity
            np_full_pos = f["full_position_ids"].numpy()
            np_full_wslots = f["full_window_slots"].numpy()
            np_full_wind = f["full_window_indices"].numpy()
            np_full_treq = f["full_token_requests"].numpy()
            np_full_qstarts = f["full_query_starts"].numpy()
            np_c2a_pos = f["c2a_position_ids"].numpy()
            np_wslots = f["window_slots"].numpy()
            np_wind = f["window_indices"].numpy()
            np_c2a_req = f["c2a_request_ids"].numpy()
            np_c2a_qstarts = f["c2a_query_start_loc"].numpy()
            np_full_pos[:, 0] = np_c2a_pos
            np_full_wslots[:, 0] = np_wslots
            np_full_wind[:, 0] = np_wind
            np_full_treq[:, 0] = np_c2a_req
            np_full_qstarts[:, 0] = np_c2a_qstarts
            stage1_dirty = getattr(self, "_stage1_dirty_rows", None)
            if stage1_dirty is None or len(stage1_dirty) != world:
                stage1_dirty = [capacity] * world
                self._stage1_dirty_rows = stage1_dirty
            dp_stage1_same_swa = [replay_plan is None] * self.topology.dp
            if replay_plan is None:
                np_full_pos[:, 1] = np_c2a_pos
                np_full_treq[:, 1] = np_c2a_req
                np_full_qstarts[:, 1] = np_c2a_qstarts
                self._stage1_dirty_rows = [capacity] * world
            else:
                # Detect DP ranks where stage 1's SWA window plan is identical to stage 0
                # (all requests replay all rows with zero SWA clipping), avoiding a full
                # 16 MiB raw window_indices copy and duplicate _make_prefill_swa_plan pass.
                dp_stage1_same_swa = [True] * self.topology.dp
                for request, request_plan in zip(
                        step.requests, replay_plan.request_plans, strict=True):
                    dp_rank = request.partition
                    if not dp_stage1_same_swa[dp_rank]:
                        continue
                    req_len = len(request.token_ids)
                    rrows = request_plan.replay_rows
                    if (len(rrows) != req_len
                            or (req_len > 0 and (rrows[0] != 0 or rrows[-1] != req_len - 1))):
                        dp_stage1_same_swa[dp_rank] = False
                        continue
                    min_origin = max(0, request.shared_prefix_tokens - 128)
                    full_start = max(min_origin, request.start - 127)
                    if request_plan.replay_start > full_start:
                        dp_stage1_same_swa[dp_rank] = False
                # Decoder metadata follows replay_rows, rather than the full
                # current chunk. Keep per-request query boundaries packed in
                # the same order as the scheduler's request list. The SWA
                # window is clipped at each request's fixed replay origin.
                np_full_qstarts[:, 1].fill(0)
                encoder_offsets = [0] * self.topology.dp
                decoder_offsets = [0] * self.topology.dp
                dp_ordinals = [0] * self.topology.dp
                try:
                    for request, request_plan in zip(
                            step.requests, replay_plan.request_plans, strict=True):
                        dp_rank = request.partition
                        replay_rows = request_plan.replay_rows
                        enc_base = encoder_offsets[dp_rank]
                        num_replay = len(replay_rows)
                        start = decoder_offsets[dp_rank]
                        end = start + num_replay
                        if num_replay:
                            first_src = enc_base + replay_rows[0]
                            last_src = enc_base + replay_rows[-1]
                            is_contiguous = (
                                last_src - first_src + 1 == num_replay
                                and (
                                    num_replay <= 2
                                    or replay_rows == tuple(range(replay_rows[0], replay_rows[-1] + 1))
                                )
                            )
                            source = (
                                slice(first_src, last_src + 1)
                                if is_contiguous
                                else np.fromiter(
                                    (enc_base + row for row in replay_rows),
                                    dtype=np.intp,
                                    count=num_replay,
                                )
                            )
                            target = slice(start, end)
                            min_origin = max(0, request.shared_prefix_tokens - 128)
                            skip_swa_copy = dp_stage1_same_swa[dp_rank]
                            for rank in range(dp_rank * self.topology.tp,
                                              (dp_rank + 1) * self.topology.tp):
                                np_full_pos[rank, 1, target] = np_c2a_pos[rank, source]
                                np_full_treq[rank, 1, target] = np_c2a_req[rank, source]
                                if skip_swa_copy:
                                    continue
                                np_full_wslots[rank, 1, target] = np_wslots[rank, source]
                                src_win = np_wind[rank, source]
                                np_full_wind[rank, 1, target] = src_win
                                if is_contiguous:
                                    # Downstream _make_prefill_swa_plan reads only row 0 for retained
                                    # history and clamps subsequent contiguous rows to `retained + t + 1`,
                                    # so clipping row 0 alone produces bit-identical kv_work indices.
                                    pos0 = int(np_c2a_pos[rank, first_src])
                                    full_start = max(min_origin, pos0 - 127)
                                    drop = request_plan.replay_start - full_start
                                    if drop > 0:
                                        window = np_full_wind[rank, 1, start]
                                        valid = window[window >= 0]
                                        bounded = valid[drop:]
                                        window.fill(-1)
                                        if bounded.size:
                                            window[:bounded.size] = bounded
                                else:
                                    clip_limit = request_plan.replay_start + 127
                                    pos_slice = np_c2a_pos[rank, source]
                                    need_clip = np.flatnonzero(pos_slice < clip_limit)
                                    for rel_idx in need_clip.tolist():
                                        position = int(pos_slice[rel_idx])
                                        full_start = max(min_origin, position - 127)
                                        drop = request_plan.replay_start - full_start
                                        if drop > 0:
                                            window = src_win[rel_idx]
                                            valid = window[window >= 0]
                                            bounded = valid[drop:]
                                            out_row = start + rel_idx
                                            np_full_wind[rank, 1, out_row].fill(-1)
                                            if bounded.size:
                                                np_full_wind[rank, 1, out_row, :bounded.size] = bounded
                        decoder_offsets[dp_rank] = end
                        encoder_offsets[dp_rank] += len(request.token_ids)
                        dp_ordinals[dp_rank] += 1
                        ordinal = dp_ordinals[dp_rank]
                        for rank in range(dp_rank * self.topology.tp,
                                          (dp_rank + 1) * self.topology.tp):
                            np_full_qstarts[rank, 1, ordinal] = decoder_offsets[dp_rank]
                    for dp_rank, used in enumerate(decoder_offsets):
                        skip_swa_tail = dp_stage1_same_swa[dp_rank] and used > 0
                        for rank in range(dp_rank * self.topology.tp,
                                          (dp_rank + 1) * self.topology.tp):
                            prev_used = stage1_dirty[rank]
                            if used < prev_used:
                                tail = slice(used, prev_used)
                                np_full_pos[rank, 1, tail].fill(-1)
                                np_full_treq[rank, 1, tail].fill(-1)
                                if not skip_swa_tail:
                                    np_full_wslots[rank, 1, tail].fill(-1)
                                    np_full_wind[rank, 1, tail].fill(-1)
                            stage1_dirty[rank] = used
                except BaseException:
                    self._stage1_dirty_rows = [capacity] * world
                    raise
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
                if dp_stage1_same_swa[dp_rank]:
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
                            first_live = int(np.count_nonzero(np_full_wind[sample_rank, 1, row_cursor] >= 0))
                            dec_retained.append(max(0, first_live - 1))
                        row_cursor += dec_len
                    stage_specs[(dp_rank, 1)] = (dec_lens, dec_retained, enc_ends)
                    hist_cap = max(hist_cap, sum(dec_retained))
            bucket_shapes = _prefill_shape_bucketing_enabled()
            if bucket_shapes:
                hist_cap_max = f["full_history_slots_buf"].numel() // (world * 2)
                main_cap_max = f["full_main_slots_buf"].numel() // (world * 4)
                hist_cap = _bucket_pow2(hist_cap, min_val=128, max_val=hist_cap_max)
                main_cap = _bucket_pow2(main_cap, min_val=4096, max_val=main_cap_max)
            self._history_slots_view = f["full_history_slots_buf"][:world * 2 * hist_cap].view(
                world, 2, hist_cap,
            )
            np_hist_view = self._history_slots_view.numpy()
            np_hist_view.fill(-1)
            self._main_slots_view = f["full_main_slots_buf"][:world * 2 * 2 * main_cap].view(
                world, 2, 2, main_cap,
            )
            np_main_view = self._main_slots_view.numpy()
            np_main_view.fill(-1)
            storage = f["full_main_map"]
            if bucket_shapes:
                rows = 1
                self._main_map_view = storage.view(-1)[:world * 2 * 2].view(world, 2, 2, 1)
                self._main_map_view.numpy().fill(-1)
                self._main_map_dirty_rows = None
                self._main_map_dirty_slices = None
            else:
                c2a_w = self._active_index_tables["c2a_index_block_table"].shape[2]
                c1a_w = self._active_index_tables["c1a_index_block_table"].shape[2]
                c2a_max = max(
                    (max(req.pages["c2a"][:c2a_w]) for req in step.requests if req.pages.get("c2a")),
                    default=-1,
                )
                c1a_max = max(
                    (max(req.pages["c1a"][:c1a_w]) for req in step.requests if req.pages.get("c1a")),
                    default=-1,
                )
                c2a_end = (c2a_max + 1) * 64
                c1a_end = (c1a_max + 1) * 128
                rows = max(1, c2a_end, c1a_end)
                self._main_map_view = storage.view(-1)[:world * 2 * 2 * rows].view(world, 2, 2, rows)
                prev_map_rows = getattr(self, "_main_map_dirty_rows", None)
                prev_map_dirty = getattr(self, "_main_map_dirty_slices", None)
                if prev_map_rows == rows and prev_map_dirty is not None:
                    for (d_rank, d_stage, d_fam), d_entries in prev_map_dirty.items():
                        _clear_main_map_entries(self._main_map_view[d_rank, d_stage, d_fam], d_entries)
                else:
                    self._main_map_view.numpy().fill(-1)
            new_map_dirty: dict[tuple[int, int, int], list[tuple[int, np.ndarray | None, tuple[int, int] | None]]] = {}
            try:
                for dp_rank in range(self.topology.dp):
                    enc_active_mask = tuple(bool(c) for c in stage_specs[(dp_rank, 0)][0])
                    for stage in (0, 1):
                        q_lens, retained_counts, end_positions = stage_specs[(dp_rank, stage)]
                        active_stage = any(q_lens)
                        same_as_stage0 = stage == 1 and dp_stage1_same_swa[dp_rank]
                        same_main_as_stage0 = (
                            stage == 1
                            and active_stage
                            and tuple(bool(c) for c in q_lens) == enc_active_mask
                        )
                        clear_tail = stage == 0 or replay_plan is None
                        for rank in range(dp_rank * self.topology.tp, (dp_rank + 1) * self.topology.tp):
                            if not active_stage:
                                if clear_tail:
                                    np_full_wslots[rank, stage].fill(-1)
                                    np_full_wind[rank, stage].fill(-1)
                                continue
                            if same_as_stage0:
                                np.copyto(np_full_wslots[rank, 1], np_full_wslots[rank, 0])
                                np.copyto(np_full_wind[rank, 1], np_full_wind[rank, 0])
                                np.copyto(np_hist_view[rank, 1], np_hist_view[rank, 0])
                            else:
                                _prefill_store_tail_inplace(
                                    f["full_window_slots"][rank, stage], q_lens, window=128,
                                    clear_tail=clear_tail,
                                )
                                _make_prefill_swa_plan(
                                    f["full_window_indices"][rank, stage], q_lens, retained_counts, hist_cap,
                                    indices_out=f["full_window_indices"][rank, stage],
                                    history_out=self._history_slots_view[rank, stage],
                                    clear_tail=clear_tail,
                                    trusted_dense_windows=True,
                                )
                            if same_main_as_stage0:
                                np.copyto(np_main_view[rank, 1], np_main_view[rank, 0])
                                for family_idx in (0, 1):
                                    s0_entries = new_map_dirty.get((rank, 0, family_idx))
                                    if s0_entries:
                                        _copy_main_map_entries(
                                            self._main_map_view[rank, 1, family_idx],
                                            self._main_map_view[rank, 0, family_idx],
                                            s0_entries,
                                        )
                                        new_map_dirty[(rank, 1, family_idx)] = s0_entries
                            else:
                                for family_idx, (prefix, ratio) in enumerate((("c2a", 2), ("c1a", 1))):
                                    entries = _fill_prefill_main_plan(
                                        self._main_slots_view[rank, stage, family_idx],
                                        self._main_map_view[rank, stage, family_idx],
                                        query_lens=q_lens,
                                        end_positions=end_positions,
                                        block_table=self._active_index_tables[prefix + "_index_block_table"][rank],
                                        ratio=ratio,
                                        pre_filled=True,
                                        write_map=not bucket_shapes,
                                    )
                                    if entries:
                                        new_map_dirty[(rank, stage, family_idx)] = entries
                if not bucket_shapes:
                    self._main_map_dirty_rows = rows
                    self._main_map_dirty_slices = new_map_dirty
            except BaseException:
                self._main_map_dirty_rows = None
                self._main_map_dirty_slices = None
                raise
            np_logit_rows = f["full_logit_rows"].numpy()
            np_logit_rows.fill(-1)
            stage_draft = "draft_context_slots" in f
            draft_dirty_ranges = getattr(self, "_draft_dirty_ranges", None)
            draft_dirty_end = getattr(self, "_draft_dirty_end", None)
            if (draft_dirty_ranges is None or len(draft_dirty_ranges) != world
                    or draft_dirty_end is None or len(draft_dirty_end) != world):
                draft_dirty_ranges = [(0, capacity)] * world
                draft_dirty_end = [capacity] * world
                self._draft_dirty_ranges = draft_dirty_ranges
                self._draft_dirty_end = draft_dirty_end
            if stage_draft:
                np_draft_num = f["draft_num_tokens"].numpy()
                np_draft_slots = f["draft_context_slots"].numpy()
                np_draft_cos = f["draft_context_rope_cos"].numpy()
                np_draft_sin = f["draft_context_rope_sin"].numpy()
                np_draft_num.fill(0)
                for rank in range(world):
                    prev_start, prev_end = draft_dirty_ranges[rank]
                    if draft_dirty_end[rank] > prev_end:
                        prev_start, prev_end = 0, draft_dirty_end[rank]
                    if prev_start < prev_end:
                        np_draft_slots[rank, :, prev_start:prev_end].fill(-1)
                        np_draft_cos[rank, prev_start:prev_end].fill(0.0)
                        np_draft_sin[rank, prev_start:prev_end].fill(0.0)
                        draft_dirty_ranges[rank] = (capacity, 0)
                        draft_dirty_end[rank] = 0
            per_rank = [0] * world
            rows_per_rank = [0] * world
            cos_table, sin_table = self.tables[""]
            cos_np = cos_table.numpy()
            sin_np = sin_table.numpy()
            request_index = 0
            try:
                for request in step.requests:
                    rank = request.partition
                    slot = per_rank[rank]
                    if slot >= self._full_logit_rows_cap:
                        raise ValueError(
                            f"full prefill supports at most {self._full_logit_rows_cap} output requests per rank"
                        )
                    plan = replay_plan.request_plans[request_index] if replay_plan is not None else None
                    # Decoder rows (and therefore logits and DSpark target taps)
                    # follow replay_rows rather than the full Encoder chunk.
                    row_offset = rows_per_rank[rank]
                    count = plan.decoder_count if plan is not None else len(request.token_ids)
                    if count:
                        np_logit_rows[rank, slot] = row_offset + count - 1
                    if stage_draft:
                        if self.topology.tp != 1:
                            raise ValueError("DSpark prefill draft context KV requires TP1")
                        state_slot = request.state_slot
                        if not 0 <= state_slot < self.topology.decode_batch:
                            raise ValueError("DSpark prefill state slot exceeds draft cache capacity")
                        draft_rows = dspark_draft_context_rows(request, plan, row_offset)
                        if draft_rows is not None:
                            row_slice, positions = draft_rows
                            pos_np = positions.numpy()
                            draft_slots = (
                                (state_slot * DSPARK_DRAFT_PAGES_PER_SLOT
                                 + (pos_np // DSPARK_WINDOW) % DSPARK_DRAFT_PAGES_PER_SLOT) * DSPARK_WINDOW
                                + (pos_np % DSPARK_WINDOW)
                            )
                            np_draft_slots[rank, :, row_slice] = draft_slots[None, :]
                            np_draft_cos[rank, row_slice] = cos_np[pos_np]
                            np_draft_sin[rank, row_slice] = sin_np[pos_np]
                            np_draft_num[rank, 0] += pos_np.size
                            cur_start, cur_end = draft_dirty_ranges[rank]
                            if row_slice.start < cur_start:
                                cur_start = row_slice.start
                            if row_slice.stop > cur_end:
                                cur_end = row_slice.stop
                            draft_dirty_ranges[rank] = (cur_start, cur_end)
                            if cur_end > draft_dirty_end[rank]:
                                draft_dirty_end[rank] = cur_end
                    rows_per_rank[rank] += count
                    per_rank[rank] += 1
                    request_index += 1
            except BaseException:
                if stage_draft:
                    self._draft_dirty_ranges = [(0, capacity)] * world
                    self._draft_dirty_end = [capacity] * world
                raise
            return counts

    def full_arguments(self, *, c1a_slots_int32: bool = False):
        if self.full_hidden_size is None:
            raise ValueError("full prefill staging was not allocated")
        f = self.fields
        names = {
            "embedding_ids": "full_embedding_ids",
            "initial_pre": "full_initial_pre", "identity_rows": "full_identity_rows",
            "counts": "full_counts", "replay_rows": "full_replay_rows",
            "logit_rows": "full_logit_rows",
            "position_ids": "full_position_ids", "window_slots": "full_window_slots",
            "window_indices": "full_window_indices",
            "token_to_req_indices": "full_token_requests",
            "query_start_loc": "full_query_starts",
            "c2a_compressed_slots": "c2a_compressed_slots",
            "c1a_compressed_slots": (
                "full_c1a_compressed_slots"
                if c1a_slots_int32 and "full_c1a_compressed_slots" in f
                else "c1a_compressed_slots"
            ),
            "state_block_table": "c2a_state_block_table",
        }
        if "full_freqs_cos" in f and "full_freqs_sin" in f:
            names["freqs_cos"] = "full_freqs_cos"
            names["freqs_sin"] = "full_freqs_sin"
        if "full_embedding" in f:
            names["embedding"] = "full_embedding"
        for name in (
            "engram_ids", "dspark_target_hidden", "draft_num_tokens",
            "draft_context_slots", "draft_context_rope_cos", "draft_context_rope_sin",
        ):
            if name in f:
                names[name] = name
        result = {name: f[source] for name, source in names.items()}
        result.update(self.dynamic_full_arguments())
        return result

    def dynamic_full_arguments(self):
        """Return per-step contiguous shared-memory views for dynamic prefill plans."""
        if self._history_slots_view is None or self._main_slots_view is None:
            return {}
        return {
            "history_slots": self._history_slots_view,
            "main_slots": self._main_slots_view,
            **self._active_index_tables,
            "main_map": self._main_map_view,
        }
