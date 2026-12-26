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

from contextlib import nullcontext
import logging
from math import ceil
import threading

from pypto_serving.pd.adapter import A3Adapter
from pypto_serving.pd.load_balancing import decode_prefix_score
from pypto_serving.pd.planner import rank_mapping
from pypto_serving.pd.protocol import Component, Contract, Prefix, Topology, digest
from pypto_serving.pd.worker import WorkerRuntime

from .cache_pools import BLOCK_SIZE, C2A_BLOCK_TOKENS, HISTORY_FIELDS, REPLAY_TOKENS
from .dspark import DSPARK_SPEC_TOKENS
from .lib_loader import fused_dspark_max_reqs
from .serving_config import A3_MAX_PREFILL_TOKENS

# Native w8a8 buffers: window_cache/window_scales hold all 40 layers; compressed/index
# buffers pack 3 C2A sources + 1 C1A source into one exportable allocation per tensor
# and expose zero-copy sub-regions via byte_offset; state_cache holds 3 C2A sources.
POOLS = {
    "window_payload": ("window", "window_cache"),
    "window_scale": ("window", "window_scales"),
    **{
        f"{group}_{suffix}": (group, tensor)
        for group in ("c2a", "c1a")
        for suffix, tensor in HISTORY_FIELDS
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


def _history_score(backend, dp, work, chunks, hit, needs_load, size):
    # Unique TP4 bytes through the last reader, including time queued behind STORE.
    ready = 0
    if needs_load:
        reads, writes, direction, active, elapsed = backend.load_backlog(dp, size)
        read_rate, write_rate = 640_000, 850_000  # bytes/ms
        remaining = max(0, active / (read_rate if direction == "load" else write_rate) - elapsed)
        # The measured A3 median step is 840 ms. Even a shared LOAD needs a publication boundary.
        ready = max(1, ceil((remaining + reads / read_rate + writes / write_rate) / 840))
    return max(work, ready) + chunks, -hit, needs_load, size, work


class DeepSeekV41A3(A3Adapter):
    overlap_decode_restore = True
    partial_pages = True
    needs_prompt_history = True

    def prefill_options(self, engine_config):
        runtime = engine_config.runtime_config
        options = engine_config.executor_kwargs
        if (
            not engine_config.enable_prefix_cache or engine_config.resolve_dplb()
            or runtime.num_speculative_tokens != DSPARK_SPEC_TOKENS or not runtime.prefix_cache_replay_before_hit
            or runtime.prefill_chunk_alignment != C2A_BLOCK_TOKENS
            or runtime.speculative_prefix_cache_replay_tokens != REPLAY_TOKENS
        ):
            return {}, {}
        scheduling = {}
        if (
            options.get("dp_size") == 4 and engine_config.max_num_running_reqs == 32
            and runtime.max_num_batched_tokens_per_partition == A3_MAX_PREFILL_TOKENS
            and runtime.max_prefill_tokens_per_request == A3_MAX_PREFILL_TOKENS
        ):
            if runtime.kv_offload_bytes and options.get("tp_size") == 4:
                # Shared history allows binding up to the physical slot limit.
                scheduling = dict(short_turns=True, tiered_score=_history_score)
            elif not runtime.kv_offload_bytes:
                scheduling = dict(binding_limit=16, prefer_hbm=True, short_turns=True)
        logging.getLogger(__name__).info(
            "[a3-prefill] binding_limit=%d prefer_hbm=%s short_turns=%s tiered=%s",
            scheduling.get("binding_limit", engine_config.max_num_running_reqs),
            scheduling.get("prefer_hbm", False),
            scheduling.get("short_turns", False), "tiered_score" in scheduling,
        )
        return scheduling, {}

    @staticmethod
    def decode_score(cache, requests, config):
        if (
            (
                (cache.group_partition_count == 16 and config.max_num_running_reqs == 64)
                or (cache.group_partition_count == 8 and config.max_num_running_reqs in (64, 96, 128))
            )
            and cache.enable_prefix_cache and not cache.enable_dplb
            and config.runtime_config.num_speculative_tokens == DSPARK_SPEC_TOKENS
        ):
            # Cap TP2/DP8 prefix affinity at fused_dspark_max_reqs(80)=12 per partition
            # so hot prefixes spill before pushing the whole node into synchronous fallback.
            soft_cap = fused_dspark_max_reqs(80) if cache.group_partition_count == 8 else None
            return decode_prefix_score(cache, requests, A3_MAX_PREFILL_TOKENS, soft_cap=soft_cap)
        return None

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
    def state_slot_capacity(geometry):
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
    """Expose native exportable A3 cache pools to the selected transfer provider with zero bounce copies."""

    def __init__(self, *, runner, settings, progress_channel=None):
        self.runner = runner
        self.ranks = runner.ep_size
        self.tp = runner.tp_size
        self._state_lock = threading.Lock()
        self.ready_states: dict[str, int] = {}
        self.pending: dict[str, tuple[int, ...]] = {}
        self.transfer = WorkerRuntime(settings, self, progress_channel)

    def worker(self):
        return self.runner.worker

    def worker_ready(self):
        self.transfer.worker_ready()
        self.worker()._w._ensure_comm_base()

    def model_ready(self):
        if self.runner.cache_offload is None:
            raise RuntimeError("V4.1 A3 PD cache offload is not configured")
        self.runner.cache_offload.model_ready()

    def geometry(self):
        return self.runner.cache_pools.pd_geometry

    def regions(self):
        return self.runner.cache_pools.pd_regions

    def publish(self, batch) -> None:
        """Expose only completed requests' state and draft slots for handoff."""
        ready = {
            rid: self.runner.request_state(rid).state_slot
            for rid, end, length in zip(batch.request_ids, batch.seq_lens, batch.prompt_lens, strict=True)
            if end == length
        }
        if ready:
            with self._state_lock:
                self.ready_states.update(ready)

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
        control = getattr(self.runner, "device_control", None)
        with control() if callable(control) else nullcontext():
            for g in self.geometry():
                group, tensor_name = DSPARK_POOLS[g.name]
                if group in ("state", "draft_kv"):
                    continue
                token_capacity = C2A_BLOCK_TOKENS if group == "c2a" else BLOCK_SIZE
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
        reserved_gen = getattr(state, "generation", None)
        runner_lock = getattr(self.runner, "_lock", None)
        state_lock = getattr(self, "_state_lock", None)
        use_deferred_reset = bool(
            getattr(self.runner, "fused_dspark", False)
            and hasattr(self.runner, "record_pending_partial_reset")
        )
        try:
            if not use_deferred_reset:
                self.reset_partial_pages(partition, len(tokens), value["tail_blocks"])
            # Serialize pending registration with A3ModelRunner.release() using the same
            # runner._lock -> extension._state_lock order and verify slot identity/generation.
            with runner_lock if runner_lock is not None else nullcontext():
                requests = getattr(self.runner, "_requests", None)
                if requests is not None:
                    current = requests.get(rid)
                    if current is not state or getattr(current, "generation", None) != reserved_gen:
                        raise RuntimeError(
                            f"A3 reserved state for {rid!r} was released before handoff registration"
                        )
                if use_deferred_reset:
                    self.runner.record_pending_partial_reset(rid, len(tokens), value["tail_blocks"])
                with state_lock if state_lock is not None else nullcontext():
                    self.pending[rid] = tokens
        except Exception:
            should_release = True
            with runner_lock if runner_lock is not None else nullcontext():
                requests = getattr(self.runner, "_requests", None)
                if requests is not None:
                    current = requests.get(rid)
                    should_release = (
                        current is state and getattr(current, "generation", None) == reserved_gen
                    )
            if should_release:
                self.runner.release((rid,))
            raise
        if getattr(self.runner, "has_draft_cache", False):
            return {"state": state.state_slot, "draft_kv": state.state_slot}
        return {"state": state.state_slot}

    def restore(self, batch) -> None:
        """Finalize handed-off Decode requests; KV pages were already RDMA-written into native pools."""
        handoffs = {rid: tok for rid, tok in getattr(batch, "prefill_first_tokens", ())}
        to_seed: list[tuple[str, tuple[int, ...], int]] = []
        state_lock = getattr(self, "_state_lock", None)
        with state_lock if state_lock is not None else nullcontext():
            for rid in batch.request_ids:
                if rid not in self.pending:
                    continue
                if rid not in handoffs:
                    raise ValueError("A3 Decode requires a committed initial handoff")
                to_seed.append((rid, self.pending[rid], handoffs[rid]))
        for rid, tokens, first_token in to_seed:
            self.runner.seed_handoff_request(rid, tokens, first_token=first_token)
            with state_lock if state_lock is not None else nullcontext():
                if self.pending.get(rid) is tokens:
                    self.pending.pop(rid, None)

    def release_request(self, request_id: str) -> None:
        state_lock = getattr(self, "_state_lock", None)
        with state_lock if state_lock is not None else nullcontext():
            self.ready_states.pop(request_id, None)
            self.pending.pop(request_id, None)

    def set_profile_active(self, active: bool) -> None:
        for owner in self.transfer.owners:
            owner.call("profile", active=active)
