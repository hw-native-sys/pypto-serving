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
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import count
import logging
import threading

import torch

from pypto_serving.pd.adapter import MooncakeAdapter
from pypto_serving.pd.load_balancing import decode_prefix_score
from pypto_serving.pd.planner import rank_mapping
from pypto_serving.pd.protocol import Component, Contract, Prefix, Topology, digest
from pypto_serving.pd.transfer import TransferError
from pypto_serving.pd.worker import WorkerRuntime

from .cache_pools import BLOCK_SIZE, PREFILL_TAIL_PAGES
from .device_views import await_all_results
from .dspark import DSPARK_SPEC_TOKENS
from .serving_config import A3_MAX_PREFILL_TOKENS

_MIN_PREFIX_CHECKPOINTS = 512
_ALIGNED_PREFIX_CHECKPOINTS = 1280
_CHECKPOINT_INTERVAL = 32 * 1024
_PREFIX_CHECKPOINTS_PER_SLOT = 8
_C2A_BLOCK_TOKENS = BLOCK_SIZE * 2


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


class DeepSeekV41A3(MooncakeAdapter):
    partial_pages = True
    needs_prompt_history = True

    def prefill_options(self, engine_config):
        runtime = engine_config.runtime_config
        options = engine_config.executor_kwargs
        if (
            not engine_config.enable_prefix_cache or engine_config.resolve_dplb() or runtime.kv_offload_bytes
            or runtime.num_speculative_tokens != DSPARK_SPEC_TOKENS or not runtime.prefix_cache_replay_before_hit
            or runtime.prefill_chunk_alignment != _C2A_BLOCK_TOKENS
            or runtime.speculative_prefix_cache_replay_tokens != _C2A_BLOCK_TOKENS
        ):
            return {}, {}
        scheduling = {}
        if (
            options.get("dp_size") == 4 and engine_config.max_num_running_reqs == 32
            and runtime.max_num_batched_tokens_per_partition == A3_MAX_PREFILL_TOKENS
            and runtime.max_prefill_tokens_per_request == A3_MAX_PREFILL_TOKENS
        ):
            scheduling = dict(binding_limit=16, prefer_hbm=True, short_turns=True)
        logging.getLogger(__name__).info(
            "[a3-prefill] binding_limit=%d prefer_hbm=%s aligned_replay=True short_turns=%s",
            scheduling.get("binding_limit", engine_config.max_num_running_reqs),
            scheduling.get("prefer_hbm", False),
            scheduling.get("short_turns", False),
        )
        return scheduling, dict(aligned_replay=True)

    @staticmethod
    def decode_score(cache, requests, config):
        if (
            cache.group_partition_count == 16 and config.max_num_running_reqs == 64
            and cache.enable_prefix_cache and not cache.enable_dplb and cache.tiering is None
            and config.runtime_config.num_speculative_tokens == DSPARK_SPEC_TOKENS
        ):
            return decode_prefix_score(cache, requests, A3_MAX_PREFILL_TOKENS)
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
    """Expose native exportable A3 cache pools directly to Mooncake RDMA with zero bounce copies."""

    ranks = 16
    tp = 4
    aligned_replay = False
    _checkpoint_pool: ThreadPoolExecutor | None = None

    def __init__(self, *, runner, settings, progress_channel=None, aligned_replay=False):
        self.runner = runner
        self.ranks = runner.ep_size
        self.tp = runner.tp_size
        self.aligned_replay = (
            aligned_replay and runner.capture_prefill_tail and runner.prefix_alignment == _C2A_BLOCK_TOKENS
        )
        self.cache_prefix = False
        self.checkpoints: OrderedDict = OrderedDict()
        self._window_snapshots = None
        self._image_ids = count()
        self._image_counts = {}
        self._state_lock = threading.Lock()
        self.ready_states: dict[str, int] = {}
        self.pending: dict[str, tuple[int, ...]] = {}
        self._checkpoint_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.ranks, thread_name_prefix="a3-ckpt")
            if self.ranks > 1
            else None
        )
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
        saving = images is None
        if saving:
            images = {}
        self._copy_checkpoints([(dp_rank, state_slot, window_block, images)], saving=saving)
        return images

    def _copy_checkpoints(self, items, *, saving: bool) -> None:
        """Use the same layout in both directions, serial within a rank and parallel across ranks."""
        # Pick once. A later registration must never reinterpret a legacy image.
        if getattr(self, "_window_snapshots", None) is None:
            transfer = getattr(self, "transfer", None)
            self._window_snapshots = (
                self.aligned_replay and transfer is not None and transfer.registry is not None
                and transfer.settings.provider == "mooncake" and transfer.settings.prefill_swa_2d
            )
        if self._window_snapshots:
            self._copy_windows(items, saving)
            return
        pools = self.runner.cache_pools
        specs = pools.layout.prefill_specs()
        jobs = {}
        for dp, state_slot, window_block, images in items:
            entries = [("window_cache", window_block), ("window_scales", window_block)]
            if not self.aligned_replay:
                entries.append(("state_cache", state_slot))
                if getattr(self.runner, "has_draft_cache", False):
                    entries.append(("draft_cache", state_slot))
            for name, block in entries:
                layers, blocks = specs[name][0][:2]
                size = pools.reset_templates[name].nbytes
                for rank in range(dp * self.tp, (dp + 1) * self.tp):
                    if saving:
                        images[rank, name] = torch.empty((layers, size), dtype=torch.uint8)
                    jobs.setdefault(rank, []).append((name, block, blocks, size, images[rank, name]))

        def copy_rank(rank: int) -> None:
            worker = self.worker()
            for name, block, blocks, size, image in jobs[rank]:
                ptr = pools.prefill_shards[name][rank].data_ptr
                for layer in range(image.shape[0]):
                    offset = (layer * blocks + block) * size
                    if saving:
                        worker.copy_from(image[layer].data_ptr(), ptr, size, worker_id=rank, src_offset=offset)
                    else:
                        worker.copy_to(ptr, image[layer].data_ptr(), size, worker_id=rank, dst_offset=offset)

        self._run_checkpoint_jobs(jobs, copy_rank)

    def _copy_windows(self, items, saving):
        """One command per rank. Keep the existing LRU as the only image directory."""
        transfer = self.transfer
        transfer._check_accepting()
        pools = self.runner.cache_pools
        layout = (len(pools.layout.window_layers), pools.layout.window_pages,
                  pools.reset_templates["window_cache"].nbytes, pools.reset_templates["window_scales"].nbytes)
        jobs = {}
        live = {}
        if saving:
            for (dp, _), image in self.checkpoints.items():
                live.setdefault(dp, []).append(image["id"])
            # Also reclaim evictions in groups not publishing in this round.
            for dp, old in self._image_counts.items():
                if old > len(live.get(dp, ())):
                    jobs[dp] = []
        for dp, _, block, image in items:
            if saving:
                image["id"] = next(self._image_ids)
            jobs.setdefault(dp, []).append((image["id"], block))

        def copy_rank(rank):
            dp = rank // self.tp
            transfer.owners[rank].call("window_snapshot", layout=layout, items=jobs[dp],
                                       live=live.get(dp, ()) if saving else None)

        ranks = [rank for dp in jobs for rank in range(dp * self.tp, (dp + 1) * self.tp)]
        try:
            self._run_checkpoint_jobs(ranks, copy_rank)
        except BaseException as exc:
            if any(transfer.owners[rank].uncertain for rank in ranks):
                transfer.uncertain = True
                transfer.gate.leave(exc)
            raise
        if saving:
            for dp, batch in jobs.items():
                self._image_counts[dp] = len(live.get(dp, ())) + len(batch)

    def _run_checkpoint_jobs(self, jobs, copy_rank):
        control = getattr(self.runner, "device_control", None)
        with control() if callable(control) else nullcontext():
            if self._checkpoint_pool is not None and len(jobs) > 1:
                futures = []
                try:
                    for rank in jobs:
                        futures.append(self._checkpoint_pool.submit(copy_rank, rank))
                finally:
                    await_all_results(futures)
            else:
                for rank in jobs:
                    copy_rank(rank)

    def _checkpoint_limit(self) -> int:
        # Hold enough rolling checkpoints for high-concurrency multi-turn sessions
        return max(
            _ALIGNED_PREFIX_CHECKPOINTS if self.aligned_replay else _MIN_PREFIX_CHECKPOINTS,
            self.runner.request_slots * (self.ranks // self.tp) * _PREFIX_CHECKPOINTS_PER_SLOT,
        )

    def _restore_window(self, request_id, table, page):
        if getattr(self.runner, "shared_window", False):
            state = self.runner.request_state(request_id)
            if page < (state.prompt_len + BLOCK_SIZE - 1) // BLOCK_SIZE - PREFILL_TAIL_PAGES:
                state.window_tail = self.runner.cache_layout.window_usable_blocks + 2 * state.state_slot
                return state.window_tail
        return table[page % len(table)]

    def restore_prefix_partial(
        self, request_id: str, dp_rank: int, state_slot: int, tokens, tables
    ) -> int:
        """Restore the nearest cached rolling checkpoint at or before ``len(tokens)``.

        Returns the number of restored prefix tokens (a multiple of ``prefix_alignment``),
        or ``0`` when no earlier checkpoint exists in the LRU cache. Callers only need
        to replay the tail ``tokens[restored:]`` instead of the entire prefix.
        """
        boundary = len(tokens)
        alignment = self.runner.prefix_alignment
        if not boundary or boundary % alignment:
            raise ValueError(f"A3 prefix must end at a multiple of {alignment} tokens")
        c1a_table = tables["c1a"]
        window_table = tables["window"]
        for pos in range(boundary, alignment - 1, -alignment):
            page = pos // 128 - 1
            if page >= len(c1a_table):
                continue
            key = (dp_rank, c1a_table[page])
            images = self.checkpoints.get(key)
            if images is None:
                continue
            self.checkpoints.move_to_end(key)
            window_block = self._restore_window(request_id, window_table, page)
            self._checkpoint_images(dp_rank, state_slot, window_block, images)
            self.runner._commit_engram_history(tokens[:pos], 0, request_id)
            return pos
        return 0

    def restore_prefix(self, request_id: str, dp_rank: int, state_slot: int, tokens, tables) -> bool:
        """Restore rolling window & C2A state from exact-boundary checkpoint if cached."""
        boundary = len(tokens)
        alignment = self.runner.prefix_alignment
        if not boundary or boundary % alignment:
            raise ValueError(f"A3 prefix must end at a multiple of {alignment} tokens")
        key = dp_rank, tables["c1a"][boundary // BLOCK_SIZE - 1]
        images = self.checkpoints.get(key)
        if images is None:
            return False
        self.checkpoints.move_to_end(key)
        window_table = tables["window"]
        window_block = self._restore_window(request_id, window_table, boundary // BLOCK_SIZE - 1)
        self._checkpoint_images(dp_rank, state_slot, window_block, images)
        self.runner._commit_engram_history(tokens, 0, request_id)
        return True

    def save_prefix_checkpoint(self, dp_rank: int, state_slot: int, tables, end: int, tail=None) -> None:
        """Save one aligned rolling checkpoint (e.g. at the end of an incremental prefix replay)."""
        if not self.cache_prefix:
            return
        alignment = self.runner.prefix_alignment
        if end <= 0 or end % alignment != 0:
            return
        page = end // 128 - 1
        key = (dp_rank, tables["c1a"][page])
        window_table = tables["window"]
        window_block = window_table[page % len(window_table)] if tail is None else tail
        self.checkpoints.pop(key, None)
        self._save_checkpoints({key: (dp_rank, state_slot, window_block, {})})

    def _publish_checkpoints_batch(
        self, items: list[tuple[int, int, dict[str, tuple[int, ...]], int, int, int]]
    ) -> None:
        """Invalidate reused history pages before publishing any new, fully copied images."""
        alignment = self.runner.prefix_alignment
        for dp, _, tables, start, end, _ in items:
            for page in range(start // BLOCK_SIZE, (end + BLOCK_SIZE - 1) // BLOCK_SIZE):
                self.checkpoints.pop((dp, tables["c1a"][page]), None)

        pending = {}
        for dp, slot, tables, start, end, length in items:
            points = []
            # Only the live chunk boundary still owns its SWA page. Never round
            # back into scratch or split a chunk just to hit a 32K multiple.
            crossed = self.aligned_replay and start // _CHECKPOINT_INTERVAL < end // _CHECKPOINT_INTERVAL
            if end > 0 and end % alignment == 0 and (crossed or length - end < self.runner.prefill_capacity):
                points.append(end)
            if self.aligned_replay and end == length:
                # The next turn replays one alignment before its hit. Only SWA survives
                # at this earlier point: never snapshot the terminal state/draft as its own.
                tail = (length // alignment - 1) * alignment
                if tail > 0:
                    points.append(tail)
            ring = tables["window"]
            for pos in points:
                page = pos // BLOCK_SIZE - 1
                if (end + BLOCK_SIZE - 1) // BLOCK_SIZE - page > len(ring):
                    continue  # The private ring no longer holds this absolute SWA page.
                key = dp, tables["c1a"][page]
                if key not in self.checkpoints and ring[page % len(ring)] >= 0:
                    pending[key] = (dp, slot, ring[page % len(ring)], {})

        if pending:
            self._save_checkpoints(pending)

    def _save_checkpoints(self, pending):
        try:
            if len(pending) == 1:
                key, (dp, slot, block, _) = next(iter(pending.items()))
                self.checkpoints[key] = self._checkpoint_images(dp, slot, block)
            else:
                self._copy_checkpoints(pending.values(), saving=True)
                for key, (_, _, _, images) in pending.items():
                    self.checkpoints[key] = images
        except TransferError as exc:
            # A failed save is a future cache miss. A failed restore must still abort the request.
            if not self._window_snapshots or exc.uncertain or self.transfer.uncertain:
                raise
            logging.getLogger(__name__).warning("Skipping incomplete SWA checkpoints: %s", exc)
            return
        limit = self._checkpoint_limit()
        while len(self.checkpoints) > limit:
            self.checkpoints.popitem(last=False)

    def publish(self, batch) -> None:
        """Record completed prefill chunks; native KV pages are already in place for zero-copy RDMA."""
        checkpoint_items: list[tuple[int, int, dict[str, tuple[int, ...]], int, int, int]] = []
        ready_updates: list[tuple[str, int]] = []
        prefix_hits = getattr(batch, "prefix_cache_hit_tokens", ()) if self.aligned_replay else ()
        requests = zip(
            batch.request_ids,
            batch.chunk_starts,
            batch.seq_lens,
            batch.prompt_lens,
            batch.block_ids_by_group,
            strict=True,
        )
        for i, (rid, start, end, length, tables) in enumerate(requests):
            state = self.runner.request_state(rid)
            if self.cache_prefix:
                # Match prepare_prefill's write mask. Replayed history still owns its checkpoint.
                write_start = max(start, prefix_hits[i]) if prefix_hits else start
                if getattr(state, "window_tail", None) is not None:
                    # Only the checkpoint sees this live boundary. Keep the original PD snapshot immutable.
                    ring = list(tables["window"])
                    ring[(end // BLOCK_SIZE - 1) % len(ring)] = state.window_tail
                    tables = {**tables, "window": ring}
                checkpoint_items.append((state.dp, state.state_slot, tables, write_start, end, length))
            if end == length:
                ready_updates.append((rid, state.state_slot))
        if checkpoint_items:
            self._publish_checkpoints_batch(checkpoint_items)
        if ready_updates:
            with self._state_lock:
                for rid, slot in ready_updates:
                    self.ready_states[rid] = slot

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
                token_capacity = _C2A_BLOCK_TOKENS if group == "c2a" else BLOCK_SIZE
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
