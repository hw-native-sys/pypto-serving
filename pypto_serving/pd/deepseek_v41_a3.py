# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 packed cache ABI at the boundary between the two model nodes."""

from collections import OrderedDict
from math import prod
from types import SimpleNamespace

import torch

from .planner import Geometry, rank_mapping
from .protocol import Component, Contract, Prefix, Topology, digest
from .worker import WorkerRuntime


# The graph packs both families into one native allocation per tensor. Index
# queries have eight weight slices, but index keys have the same four producers as KV.
POOLS = {
    "window_payload": ("window", "window_cache"),
    "window_scale": ("window", "window_scales"),
    **{f"{group}_{suffix}": (group, tensor)
       for group in ("c2a", "c1a")
       for suffix, tensor in (("payload", "compressed_cache"), ("scale", "compressed_scales"),
                              ("index", "index_cache"), ("index_scale", "index_scales"))},
    "state": ("state", "state_cache"),
}
COMPONENTS = tuple(Component(name, group, group, final=group == "state")
                   for name, (group, _) in POOLS.items())


class DeepSeekV41A3:
    partial_pages = True
    requires_speculative_pd = False
    needs_prompt_history = True

    def contract(self, model, geometry):
        by_name = {g.name: g for g in geometry}
        if len(geometry) != len(POOLS) or by_name.keys() != POOLS.keys():
            raise ValueError("incomplete A3 cache and state geometry")
        owners = {}
        tensor_layouts = {}
        for name, (group, tensor) in POOLS.items():
            g = by_name[name]
            if not g.layers or min(g.blocks, g.rows, g.row_bytes) < 1:
                raise ValueError("empty A3 region")
            if min(g.layers) < 0 or len(set(g.layers)) != len(g.layers):
                raise ValueError("invalid A3 layer owners")
            owner_layout = g.layers, g.blocks, g.rows
            if owners.setdefault(group, owner_layout) != owner_layout:
                raise ValueError("A3 components within one scheduler group must share page ownership")
            native_row = g.dtype, g.row_bytes
            if tensor_layouts.setdefault(tensor, native_row) != native_row:
                raise ValueError("A3 components from one native tensor have incompatible rows")
            if group != "state" and g.rows != (64 if group == "c2a" else 128):
                raise ValueError("invalid A3 physical page stride")
        state = by_name["state"]
        if state.layers != by_name["c2a_payload"].layers:
            raise ValueError("A3 recurrent state must follow C2A layer order")
        layout = tuple(by_name[name].layout for name in POOLS)
        return Contract("deepseek-v41-a3-target", model,
                        digest(("tp4-dp4-ep16-v1", layout, state.blocks)), COMPONENTS)

    @staticmethod
    def mapping(source, destination, source_partition, destination_partition):
        if source != Topology.for_tp(16, 4) or destination != source:
            raise ValueError("A3 requires TP4/DP4 on both nodes")
        return rank_mapping(source, destination, source_partition, destination_partition)

    def validate_mapping(self, source, destination, placement, mapping):
        if not mapping or self.mapping(source, destination, source.partition(mapping[0][0]),
                                       placement.partition) != mapping:
            raise ValueError("incorrect A3 TP rank mapping")

    @staticmethod
    def state_ranges(groups, end):
        # State is a private slot outside the scheduler page groups.
        return {}

    @staticmethod
    def prefix_spec(tokens, cache):
        hashes = (cache.compute_group_block_hashes(list(tokens), group_names=("c2a", "c1a"))
                  if cache.enable_prefix_cache else {})
        return Prefix(len(tokens), 128, {k: tuple(h.hex() for h in v) for k, v in hashes.items()})

    @staticmethod
    def validate(config):
        if not 0 <= config.temperature < float("inf") or not 0 < config.top_p <= 1:
            raise ValueError("A3 sampling needs a finite nonnegative temperature and top_p in (0, 1]")

    @staticmethod
    def worker_factory(**kwargs):
        return A3Extension(**kwargs)


class A3Extension:
    """Bridge scheduler pages and the packed graph's request-private, contiguous page tables."""

    ranks = 16
    tp = 4

    def __init__(self, *, runner, settings, progress_channel=None):
        self.runner = runner
        self.packed = runner._session
        self.graphs = self.packed.graphs
        self._regions = {}
        self._geometry = []
        self._source_layers = {}
        self.cache_prefix = False
        self.checkpoints = OrderedDict()
        self.ready_states = {}
        self.pending = {}
        self.transfer = WorkerRuntime(settings, self, progress_channel)

    def worker(self):
        return self.graphs.runtime

    def worker_ready(self):
        self.transfer.worker_ready()
        self.worker()._w._ensure_comm_base()

    def geometry(self):
        if not self._regions:
            self._allocate_regions()
        return tuple(self._geometry)

    def regions(self):
        self.geometry()
        return self._regions

    def _allocate_regions(self):
        from models.deepseek_v4_1_flash_a3.config import FLASH

        sources = FLASH.kv_source_layer_ids
        groups = self.runner.groups
        for name, (group, tensor) in POOLS.items():
            image = self.graphs.host_cache[0][tensor]
            if group == "state":
                layers = groups["c2a"].layer_indices
                blocks, rows = image.shape[1:3]
                source_indices = tuple(range(len(layers)))
            else:
                spec = groups[group]
                layers, blocks, rows = spec.layer_indices, spec.num_blocks, spec.spec.storage_block_size
                source_indices = (layers if group == "window" else tuple(sources.index(i) for i in layers))
            if max(source_indices) >= image.shape[0]:
                raise ValueError("A3 native cache producer exceeds the allocated tensor")
            shape = (len(layers), blocks, rows, *image.shape[3:])
            self._source_layers[name] = source_indices
            self._geometry.append(Geometry(name, layers, blocks, rows,
                prod(shape[3:]) * image.element_size(), str(image.dtype)))
            shards = [self.worker().alloc_tensor(shape, image.dtype, worker_id=rank, exportable=True)
                      for rank in range(self.ranks)]
            self._regions[name] = SimpleNamespace(shards=shards)

    def page_spans(self, tables, start, end, *, final):
        """Snapshot scheduler page mappings without consulting mutable request slots."""
        spans = []
        for g in self.geometry():
            group, _ = POOLS[g.name]
            if group == "state":
                if final:
                    spans.append((g, 0, 0, g.rows))
                continue
            ratio = 2 if group == "c2a" else 1
            first_page = start // 128
            first_row = start // ratio
            if group == "window":
                if not final:
                    continue
                first_page = max(0, (end - 1) // 128 - 1, (end + 127) // 128 - len(tables[group]))
                first_row = first_page * g.rows
            for page in range(first_page, (end + 127) // 128):
                row = max(0, first_row - page * g.rows)
                count = min(g.rows, end // ratio - page * g.rows) - row
                if count <= 0:
                    continue
                destination = tables[group][page % len(tables[group]) if group == "window" else page]
                if not 0 <= destination < g.blocks:
                    raise ValueError("A3 scheduler page outside transfer allocation")
                spans.append((g, page * g.rows + row, destination * g.rows + row, count))
        return tuple(spans)

    def copy_pages(self, handle, tables, start, end, *, final, publish, spans=None):
        if spans is None:
            spans = self.page_spans(tables, start, end, final=final)
        base = handle.slot * ((self.packed.context + 127) // 128)
        for g, native_row, transfer_row, count in spans:
            group, tensor = POOLS[g.name]
            image = self.graphs.host_cache[0][tensor]
            if group == "state":
                native_row = transfer_row = handle.slot * g.rows
            else:
                native_row += base * image.shape[2]
            buf = torch.empty(count * g.row_bytes, dtype=torch.uint8)
            for rank in range(handle.dp * self.tp, (handle.dp + 1) * self.tp):
                native = self.graphs.ranks[0][rank][tensor]
                stage = self._regions[g.name].shards[rank]
                for layer, source in enumerate(self._source_layers[g.name]):
                    a = (source * image.shape[1] * image.shape[2] + native_row) * g.row_bytes
                    b = (layer * g.blocks * g.rows + transfer_row) * g.row_bytes
                    src, off, dst, target = (native, a, stage, b) if publish else (stage, b, native, a)
                    self.worker().copy_from(buf.data_ptr(), src.data_ptr, buf.numel(),
                                            worker_id=rank, src_offset=off)
                    self.worker().copy_to(dst.data_ptr, buf.data_ptr(), buf.numel(),
                                          worker_id=rank, dst_offset=target)

    def _checkpoint_images(self, handle, boundary, images=None):
        """Move one window page and the recurrent state between a private slot and host memory."""
        pages_per_slot = (self.packed.context + 127) // 128
        window_page = handle.slot * pages_per_slot + boundary // 128 - 1
        saving = images is None
        if saving:
            images = {}
        for tensor, block in (("window_cache", window_page), ("window_scales", window_page),
                              ("state_cache", handle.slot)):
            template = self.graphs.host_cache[0][tensor]
            row_bytes = template[0, 0].nbytes
            for rank in range(handle.dp * self.tp, (handle.dp + 1) * self.tp):
                ptr = self.graphs.ranks[0][rank][tensor].data_ptr
                if saving:
                    images[rank, tensor] = torch.empty((template.shape[0], row_bytes), dtype=torch.uint8)
                image = images[rank, tensor]
                for layer in range(template.shape[0]):
                    offset = (layer * template.shape[1] + block) * row_bytes
                    if saving:
                        self.worker().copy_from(image[layer].data_ptr(), ptr, row_bytes,
                                                worker_id=rank, src_offset=offset)
                    else:
                        self.worker().copy_to(ptr, image[layer].data_ptr(), row_bytes,
                                              worker_id=rank, dst_offset=offset)
        return images

    def restore_prefix(self, handle, tokens, tables):
        boundary = len(tokens)
        if not boundary or boundary % 128:
            raise ValueError("A3 prefix must end at a full source page")
        key = handle.dp, tables["c1a"][boundary // 128 - 1]
        images = self.checkpoints.get(key)
        if images is None:
            # A hash hit can outlive its rolling-state checkpoint. Reconstruct
            # the private slot, without writing into any shared scheduler pages.
            capacity = self.packed.capacities[0]
            for start in range(0, boundary, capacity):
                self.packed.advance_batch("prefill", [(handle, tokens[start:start + capacity])])
            return
        self.checkpoints.move_to_end(key)
        self.copy_pages(handle, tables, 0, boundary, final=False, publish=False)
        self._checkpoint_images(handle, boundary, images)
        record = self.packed._lookup(handle)
        base = handle.slot * ((self.packed.context + 127) // 128)
        record.pages = list(range(base, base + boundary // 128))
        self.graphs.engram.hash_ids(tokens, request_id=handle)
        record.committed = boundary

    def _publish_checkpoint(self, handle, tables, start, end):
        # Invalidate old images before the scheduler may publish a reused block.
        for page in range(start // 128, (end + 127) // 128):
            self.checkpoints.pop((handle.dp, tables["c1a"][page]), None)
        if end % 128 == 0:
            key = handle.dp, tables["c1a"][end // 128 - 1]
            self.checkpoints[key] = self._checkpoint_images(handle, end)
            if len(self.checkpoints) > self.packed.slots * (self.ranks // self.tp):
                self.checkpoints.popitem(last=False)

    def publish(self, batch, plans=None):
        for rid, start, end, length, tables in zip(batch.request_ids, batch.chunk_starts, batch.seq_lens,
                                                  batch.prompt_lens, batch.block_ids_by_group, strict=True):
            handle = self.runner._handles[rid]
            self.copy_pages(handle, tables, start, end, final=end == length, publish=True,
                            spans=plans[rid] if plans is not None else None)
            if self.cache_prefix:
                self._publish_checkpoint(handle, tables, start, end)
            if end == length:
                self.ready_states[rid] = handle

    def source_state(self, rid):
        return {"state": self.ready_states[rid].slot}

    def reset_partial_pages(self, partition, length, blocks):
        """Initialize only the unused rows of the reservation's private prompt tail."""
        tail = length % 128
        if not tail:
            return
        for g in self.geometry():
            group, tensor = POOLS[g.name]
            if group == "state":
                continue
            block = blocks[group]
            if not 0 <= block < g.blocks:
                raise ValueError("invalid A3 partial page")
            first = tail // (2 if group == "c2a" else 1)
            initial = self.graphs.host_io["reset_" + tensor][first:g.rows]
            for rank in range(partition * self.tp, (partition + 1) * self.tp):
                target = self._regions[g.name].shards[rank]
                for layer in range(len(g.layers)):
                    row = (layer * g.blocks + block) * g.rows + first
                    self.worker().copy_to(target.data_ptr, initial.data_ptr(), initial.nbytes,
                                          worker_id=rank, dst_offset=row * g.row_bytes)

    def handle(self, operation, value):
        if operation == "discard_state":
            self.runner.release((value,))
            return None
        if operation != "reserve_state":
            raise ValueError("unknown A3 PD operation")
        rid = value["request"]
        tokens = value["tokens"]
        if len(tokens) != value["prompt_len"]:
            raise ValueError("invalid A3 prompt history")
        self.reset_partial_pages(value["partition"], len(tokens), value["tail_blocks"])
        handle = self.packed.admit(rid, value["partition"], len(tokens))
        self.runner._handles[rid] = handle
        self.pending[rid] = tokens
        return {"state": handle.slot}

    def restore(self, batch):
        for row, rid in enumerate(batch.request_ids):
            if rid not in self.pending:
                continue
            if rid not in batch.initial_request_ids:
                raise ValueError("A3 Decode requires a committed initial handoff")
            handle = self.runner._handles[rid]
            tokens = self.pending[rid]
            record = self.packed._lookup(handle)
            pages = (len(tokens) + 127) // 128
            base = handle.slot * ((self.packed.context + 127) // 128)
            record.pages = list(range(base, base + pages))
            self.copy_pages(handle, batch.block_ids_by_group[row], 0, len(tokens), final=True, publish=False)
            self.graphs.engram.hash_ids(tokens, request_id=handle)
            record.committed = len(tokens)
            del self.pending[rid]

    def set_profile_active(self, active):
        for owner in self.transfer.owners:
            owner.call("profile", active=active)
