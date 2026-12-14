# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Zero-copy native cache ABI at the PD boundary for DeepSeek V4.1 A3."""

from __future__ import annotations

from collections import OrderedDict
import threading

import torch

from pypto_serving.pd.planner import rank_mapping
from pypto_serving.pd.protocol import Component, Contract, Prefix, Topology, digest
from pypto_serving.pd.worker import WorkerRuntime


# Native w8a8 buffers: window_cache/window_scales hold all 40 layers; compressed/index
# buffers pack 3 C2A sources + 1 C1A source into one exportable allocation per tensor
# and expose zero-copy sub-regions via byte_offset; state_cache holds 3 C2A sources.
POOLS = {
    "window_payload": ("window", "window_cache"),
    "window_scale": ("window", "window_scales"),
    **{
        f"{group}_{suffix}": (group, tensor)
        for group in ("c2a", "c1a")
        for suffix, tensor in (
            ("payload", "compressed_cache"),
            ("scale", "compressed_scales"),
            ("index", "index_cache"),
            ("index_scale", "index_scales"),
        )
    },
    "state": ("state", "state_cache"),
}
COMPONENTS = tuple(
    Component(name, group, group, final=group == "state")
    for name, (group, _) in POOLS.items()
)
DSPARK_POOLS = {
    **POOLS,
    "draft_kv": ("draft_kv", "draft_cache"),
}
DSPARK_COMPONENTS = (
    *COMPONENTS,
    Component("draft_kv", "draft_kv", "draft_kv", final=True),
)
DSPARK_DRAFT_KV_ROWS = 3 * 384


class DeepSeekV41A3:
    partial_pages = True
    requires_speculative_pd = False
    needs_prompt_history = True

    def contract(self, model, geometry):
        by_name = {g.name: g for g in geometry}
        if len(geometry) == len(POOLS) and by_name.keys() == POOLS.keys():
            pools, components = POOLS, COMPONENTS
            contract_name, contract_tag = "deepseek-v41-a3-target", "a3-ep16-v2"
        elif len(geometry) == len(DSPARK_POOLS) and by_name.keys() == DSPARK_POOLS.keys():
            pools, components = DSPARK_POOLS, DSPARK_COMPONENTS
            contract_name, contract_tag = "deepseek-v41-a3-dspark-k5", "a3-ep16-dspark-k5-v1"
        else:
            raise ValueError("incomplete A3 cache and state geometry")
        owners = {}
        tensor_layouts = {}
        for name, (group, tensor) in pools.items():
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
            if group == "draft_kv":
                if g.layers != (0,) or g.rows != DSPARK_DRAFT_KV_ROWS:
                    raise ValueError("invalid A3 DSpark draft_kv geometry")
            elif group != "state" and g.rows != 128:
                raise ValueError("invalid A3 physical page stride")
        state = by_name["state"]
        if state.layers != by_name["c2a_payload"].layers:
            raise ValueError("A3 recurrent state must follow C2A layer order")
        if "draft_kv" in by_name and by_name["draft_kv"].blocks != state.blocks:
            raise ValueError("A3 DSpark draft_kv must match state slot capacity")
        layout = tuple(by_name[name].layout for name in pools)
        return Contract(
            contract_name,
            model,
            digest((contract_tag, layout)),
            components,
        )

    @staticmethod
    def drafter_capacity(geometry):
        return next(region.blocks for region in geometry if region.name == "state")

    @staticmethod
    def _validate_topology(topology):
        valid = tuple(Topology.for_tp(16, tp) for tp in (1, 2, 4))
        if topology not in valid:
            raise ValueError("A3 requires EP16 with TP in (1, 2, 4)")

    @classmethod
    def mapping(cls, source, destination, source_partition, destination_partition):
        cls._validate_topology(source)
        cls._validate_topology(destination)
        return rank_mapping(source, destination, source_partition, destination_partition)

    def validate_mapping(self, source, destination, placement, mapping):
        if not mapping or self.mapping(
            source, destination, source.partition(mapping[0][0]), placement.partition
        ) != mapping:
            raise ValueError("incorrect A3 TP rank mapping")

    @staticmethod
    def state_ranges(groups, end):
        # State is a private slot outside the scheduler page groups.
        return {}

    @staticmethod
    def prefix_spec(tokens, cache):
        hashes = (
            cache.compute_group_block_hashes(list(tokens), group_names=("c2a", "c1a"))
            if cache.enable_prefix_cache
            else {}
        )
        alignment = getattr(cache, "group_prefix_cache_alignment", 256)
        return Prefix(len(tokens), alignment, {k: tuple(h.hex() for h in v) for k, v in hashes.items()})

    @staticmethod
    def validate(config):
        if not 0 <= config.temperature < float("inf") or not 0 < config.top_p <= 1:
            raise ValueError("A3 sampling needs a finite nonnegative temperature and top_p in (0, 1]")

    @staticmethod
    def worker_factory(**kwargs):
        return A3Extension(**kwargs)


class A3Extension:
    """Expose native exportable A3 cache pools directly to Mooncake RDMA with zero bounce copies."""

    ranks = 16
    tp = 4

    def __init__(self, *, runner, settings, progress_channel=None):
        self.runner = runner
        self.ranks = runner.ep_size
        self.tp = runner.tp_size
        self.cache_prefix = False
        self.checkpoints: OrderedDict = OrderedDict()
        self._state_lock = threading.Lock()
        self.ready_states: dict[str, int] = {}
        self.pending: dict[str, tuple[int, ...]] = {}
        self.transfer = WorkerRuntime(settings, self, progress_channel)

    def worker(self):
        return self.runner.worker

    def worker_ready(self):
        self.transfer.worker_ready()
        self.worker()._w._ensure_comm_base()

    def geometry(self):
        return self.runner.cache_pools.pd_geometry

    def regions(self):
        return self.runner.cache_pools.pd_regions

    def _checkpoint_images(self, dp_rank: int, state_slot: int, window_block: int, images=None):
        """Move one rolling window page and one C2A state block between NPU and host memory."""
        saving = images is None
        if saving:
            images = {}
        pools = self.runner.cache_pools
        entries = [
            ("window_cache", window_block),
            ("window_scales", window_block),
            ("state_cache", state_slot),
        ]
        if getattr(self.runner, "has_draft_cache", False):
            entries.append(("draft_cache", state_slot))
        for tensor_name, block in entries:
            shape, dtype = pools.layout.prefill_specs()[tensor_name]
            layers, blocks = shape[0], shape[1]
            page_bytes = pools.reset_templates[tensor_name].nbytes
            for rank in range(dp_rank * self.tp, (dp_rank + 1) * self.tp):
                ptr = pools.prefill_shards[tensor_name][rank].data_ptr
                if saving:
                    images[rank, tensor_name] = torch.empty((layers, page_bytes), dtype=torch.uint8)
                image = images[rank, tensor_name]
                for layer in range(layers):
                    offset = (layer * blocks + block) * page_bytes
                    if saving:
                        self.worker().copy_from(
                            image[layer].data_ptr(), ptr, page_bytes, worker_id=rank, src_offset=offset
                        )
                    else:
                        self.worker().copy_to(
                            ptr, image[layer].data_ptr(), page_bytes, worker_id=rank, dst_offset=offset
                        )
        return images

    def restore_prefix(self, request_id: str, dp_rank: int, state_slot: int, tokens, tables) -> bool:
        """Restore rolling window & C2A state from checkpoint if cached; c2a/c1a stay zero-copy in place.

        Returns True if the checkpoint was restored, or False if evicted and the caller
        must replay prefill chunks to reconstruct rolling window/state.
        """
        boundary = len(tokens)
        alignment = self.runner.prefix_alignment
        if not boundary or boundary % alignment:
            raise ValueError(f"A3 prefix must end at a multiple of {alignment} tokens")
        key = dp_rank, tables["c1a"][boundary // 128 - 1]
        images = self.checkpoints.get(key)
        if images is None:
            return False
        self.checkpoints.move_to_end(key)
        window_table = tables["window"]
        window_block = window_table[(boundary // 128 - 1) % len(window_table)]
        self._checkpoint_images(dp_rank, state_slot, window_block, images)
        self.runner.engram.hash_ids(tokens, request_id=request_id)
        return True

    def _publish_checkpoint(self, dp_rank: int, state_slot: int, tables, start: int, end: int) -> None:
        for page in range(start // 128, (end + 127) // 128):
            self.checkpoints.pop((dp_rank, tables["c1a"][page]), None)
        alignment = self.runner.prefix_alignment
        if end % alignment == 0 and end > 0:
            window_table = tables["window"]
            window_block = window_table[(end // 128 - 1) % len(window_table)]
            key = dp_rank, tables["c1a"][end // 128 - 1]
            self.checkpoints[key] = self._checkpoint_images(dp_rank, state_slot, window_block)
            limit = self.runner.request_slots * (self.ranks // self.tp)
            if len(self.checkpoints) > limit:
                self.checkpoints.popitem(last=False)

    def publish(self, batch) -> None:
        """Record completed prefill chunks; native KV pages are already in place for zero-copy RDMA."""
        for rid, start, end, length, tables in zip(
            batch.request_ids,
            batch.chunk_starts,
            batch.seq_lens,
            batch.prompt_lens,
            batch.block_ids_by_group,
            strict=True,
        ):
            state = self.runner.request_state(rid)
            if self.cache_prefix:
                self._publish_checkpoint(state.dp, state.state_slot, tables, start, end)
            if end == length:
                with self._state_lock:
                    self.ready_states[rid] = state.state_slot

    def source_state(self, rid: str) -> dict[str, int]:
        with self._state_lock:
            slot = self.ready_states[rid]
        if getattr(self.runner, "has_draft_cache", False):
            return {"state": slot, "draft_kv": slot}
        return {"state": slot}

    def reset_partial_pages(self, partition: int, length: int, blocks: dict[str, int]) -> None:
        """Initialize only the unused trailing rows of partial pages directly in native caches."""
        pools = self.runner.cache_pools
        regions = self.regions()
        for g in self.geometry():
            group, tensor_name = DSPARK_POOLS[g.name]
            if group in ("state", "draft_kv"):
                continue
            token_capacity = 256 if group == "c2a" else 128
            tail = length % token_capacity
            if not tail:
                continue
            if group not in blocks:
                raise ValueError(f"missing partial block for A3 group {group!r}")
            block = blocks[group]
            if not 0 <= block < g.blocks:
                raise ValueError("invalid A3 partial page")
            first = tail // (2 if group == "c2a" else 1)
            if first >= g.rows:
                continue
            initial = pools.reset_templates[tensor_name][first:g.rows].contiguous()
            for rank in range(partition * self.tp, (partition + 1) * self.tp):
                target = regions[g.name].shards[rank]
                base_offset = int(getattr(target, "byte_offset", 0))
                base_ptr = target.data_ptr - base_offset
                for layer in range(len(g.layers)):
                    row = (layer * g.blocks + block) * g.rows + first
                    self.worker().copy_to(
                        base_ptr,
                        initial.data_ptr(),
                        initial.nbytes,
                        worker_id=rank,
                        dst_offset=base_offset + row * g.row_bytes,
                    )

    def handle(self, operation: str, value):
        if operation == "discard_state":
            self.runner.release((value,))
            return None
        if operation != "reserve_state":
            raise ValueError("unknown A3 PD operation")
        rid = value["request"]
        tokens = tuple(value["tokens"])
        if len(tokens) != value["prompt_len"]:
            raise ValueError("invalid A3 prompt history")
        partition = value["partition"]
        state = self.runner.reserve_request(rid, partition, len(tokens))
        if state is None:
            return {"capacity_exhausted": True}
        try:
            self.reset_partial_pages(partition, len(tokens), value["tail_blocks"])
        except Exception:
            self.runner.release((rid,))
            raise
        self.pending[rid] = tokens
        if getattr(self.runner, "has_draft_cache", False):
            return {"state": state.state_slot, "draft_kv": state.state_slot}
        return {"state": state.state_slot}

    def restore(self, batch) -> None:
        """Finalize handed-off Decode requests; KV pages were already RDMA-written into native pools."""
        handoffs = {rid for rid, _ in getattr(batch, "prefill_first_tokens", ())}
        for rid in batch.request_ids:
            if rid not in self.pending:
                continue
            if rid not in handoffs:
                raise ValueError("A3 Decode requires a committed initial handoff")
            tokens = self.pending.pop(rid)
            self.runner.engram.hash_ids(tokens, request_id=rid)
            self.runner.mark_committed(rid, len(tokens))

    def release_request(self, request_id: str) -> None:
        with self._state_lock:
            self.ready_states.pop(request_id, None)
        self.pending.pop(request_id, None)

    def set_profile_active(self, active: bool) -> None:
        for owner in self.transfer.owners:
            owner.call("profile", active=active)
