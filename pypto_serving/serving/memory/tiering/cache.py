# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cache-manager integration: immutable publication and shared HBM/DDR prefix lookup."""

import asyncio
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
import time

from pypto_serving.observability import pd_diag

from ..kv_cache import KVCacheCapacityError
from .archive import FilePage, FileReadError
from .manager import CacheTier, Page

logger = logging.getLogger(__name__)
_OFFLOADED = (Page, FilePage)


class RestoreCancelled(ValueError):
    """This waiter stopped waiting, independently of the shared LOAD."""


@dataclass
class RestorePins:
    snapshot: object
    remaining: int


@dataclass(slots=True)
class Load:
    page: Page | FilePage
    block: object
    partition: int
    pins: RestorePins
    future: object
    waiters: frozenset[str]
    ready: bool = False
    request: str | None = None
    failed: bool = False


@dataclass
class PendingPrefix:
    hashes: dict
    tokens: int
    boundary: int
    partition: int
    snapshot: object
    loads: tuple
    started_ns: int = 0
    diag_started_ns: int | None = None
    remaining: int = 0
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    on_complete: Callable[[str, bool], None] | None = None
    failed: bool = False


class TieredCache:
    def __init__(self, cache, backend, capacity, *, trace=None, notify=None, diag_prefill=False):
        self.cache, self.backend = cache, backend
        self.fanout = getattr(backend, "fanout", 1)
        self.trace = trace
        self.diag_prefill = diag_prefill
        self.tier = CacheTier(capacity, backend, cache.release_group_block_snapshot, trace=trace, notify=notify)
        self.archive = None
        self.pending, self.loads = {}, {}
        self.quarantined = []

    def capture(self, name, partition, block):
        # Rolling pages are reusable only with a confirmed joint checkpoint.
        if self.cache._group_pools[name].spec.sliding_window is None:
            self._capture(name, partition, block)

    def _capture(self, name, partition, block):
        key = name, block.block_hash
        if key in self.tier.pages:
            return
        pool = self.cache._group_pools[name]
        source = name, partition, pool.local_block_id(block)
        pin = self.cache.pin_cached_group_blocks({name: (block,)}, partition)
        self.tier.capture(key, source, self.backend.size(source), pin, charge=self.backend.footprint(source))

    def reserve_decode(self, request, partitions, **requirements):
        """Claim the exact LOAD targets and remote suffix in one scheduler turn."""
        hashes = requirements["prefix_block_hashes"]
        tokens = requirements["prompt_token_count"]
        match = self.match_prefix(hashes, tokens, groups=requirements["shareable_group_names"],
                                  partitions=partitions, token_count=tokens, load_tokens=tokens,
                                  placement_score=requirements.get("placement_score"))
        _, hit, owner = match
        reservation = None

        def claim(tables):
            nonlocal reservation
            reservation = self.cache.reserve_group_cache(
                request, request, partitions=partitions, restoring_prefix=(tables, hit, owner), **requirements)

        self.start_restore(request, hashes, tokens, match, reserve_step=claim,
                           on_complete=self.cache.reservations.finish_restore)
        if reservation is not None:
            return reservation
        return self.cache.reserve_group_cache(
            request, request, partitions=partitions, preferred_partition=owner, **requirements)

    async def wait_restore(self, request):
        """Join the LOAD already promised to a remote sender. Never rematch on cancellation."""
        pending = self.pending.get(request)
        if pending is not None:
            while pending.remaining and self.pending.get(request) is pending:
                if self.tier.error:
                    raise RuntimeError("DDR work is quarantined") from self.tier.error
                pending.changed.clear()
                await pending.changed.wait()
            if pending.failed:
                raise RuntimeError("promised prefix could not be restored")
        lease = self.cache.group_cache_reservation(request)
        if lease is None or lease.restore_pending:
            raise RestoreCancelled("request cancelled during cache restore")

    async def restore(
        self, request, hashes, tokens, *, maximum, groups=None, partitions=None, cancelled=lambda: False,
        placement_score=None,
    ) -> int | None:
        try:
            while True:
                if cancelled():
                    raise RestoreCancelled("request cancelled during cache restore")
                ready, destination = self.prepare(
                    request, hashes, tokens, maximum=maximum, groups=groups, partitions=partitions,
                    allocation_tokens=tokens if self.cache.enable_dplb else None, placement_score=placement_score)
                if ready:
                    return destination
                pending = self.pending[request]
                pending.changed.clear()
                if pending.remaining:
                    await pending.changed.wait()
                if self.pending.get(request) is not pending:
                    raise RestoreCancelled("request cancelled during cache restore")
        except BaseException:
            self.cancel(request)
            raise

    def publish_checkpoint(self, hashes, tokens, partition, boundary):
        identity = boundary, tuple(sorted(
            (name, values[boundary // self.cache._group_pools[name].spec.spec.token_capacity - 1])
            for name, values in hashes.items() if values))
        checkpoints = self.cache._group_checkpoints
        local = (partition, *identity)
        if (local not in checkpoints.checkpoints or identity in self.tier.units
                or identity in self.tier.pending_units):
            return
        keys = []
        for name, (values, end) in checkpoints.histories[local].items():
            pool = self.cache._group_pools[name]
            for value in values[:end]:
                key = name, value
                if key not in self.tier.pages:
                    self._capture(name, partition, pool.hash_to_block[partition, value])
                keys.append(key)
        for name, block_id in checkpoints.checkpoints[local]:
            block = self.cache._group_pools[name].blocks[block_id]
            self._capture(name, partition, block)
            keys.append((name, block.block_hash))
        self.tier.publish(identity, keys)

    def progress(self):
        try:
            self._progress()
        except BaseException as error:
            self.tier.error = error
            self.wake()
            raise

    def wake(self):
        """Recheck existing restore waiters; this is not a completion or stop proof."""
        for pending in self.pending.values():
            pending.changed.set()

    def _progress(self):
        self.tier.pump()
        if self.archive is not None:
            self.archive.pump()
        reaped_pages = reaped_bytes = published_pages = 0
        requests = set()
        ready = []
        for key in self._completed_loads():
            load = self.loads.get(key)
            if load is None or load.ready:
                continue
            try:
                self.tier.completed(load.future, load.page.size * self.fanout)
            except FileReadError:
                # The reader stopped before H2D. Any intact HBM prefix remains usable.
                load.failed = True
            except BaseException as error:
                if self.trace is not None:
                    self.trace.emit("restore_failed", requests=sorted(load.waiters),
                                    error_type=type(error).__name__, native_completed=False)
                raise
            if not load.failed and load.waiters:
                pool = self.cache._group_pools[key[1]]
                self.cache._cache_group_block(pool, load.partition, load.block, key[2])
                published_pages += 1
            if not load.failed:
                self.tier.counters["loads"] += 1
                self.tier.counters["loaded_bytes"] += load.page.size * self.fanout
            if isinstance(load.page, Page):
                self.tier.release((load.page,))
            load.ready = True
            if self.trace is not None:
                reaped_pages += 1
                if not load.failed:
                    reaped_bytes += load.page.size * self.fanout
                requests.update(load.waiters)
            for request in load.waiters:
                pending = self.pending[request]
                pending.failed |= load.failed
                pending.remaining -= 1
                if pending.remaining == 0:
                    pending.changed.set()
                    if pending.on_complete is not None:
                        ready.append((request, pending))
            if not load.waiters:
                self._finish_load(key)
        for request, pending in ready:
            self._complete_restore(request, pending)
        if self.trace is not None:
            if reaped_pages:
                self.trace.emit("load_reaped", pages=reaped_pages, bytes=reaped_bytes,
                                published_pages=published_pages, requests=sorted(requests))
            self.trace.snapshot(self)

    def _completed_loads(self):
        for handle, partition in self.backend.pop_completed("load"):
            yield partition, *self.tier.by_handle[handle].key
        if self.archive is not None:
            yield from self.archive.pop_loaded()

    def _lookup(self, pool, partition, value):
        resident = pool.hash_to_block.get((partition, value))
        if resident is not None:
            return resident
        key = pool.spec.name, value
        page = self.tier.lookup(key)
        return self.archive.lookup(key) if page is None and self.archive is not None else page

    def _restore_score(self, selected, tables, pressure, shared_cost=None, *, boundary=0,
                       token_count=None, capacity_checked=False, ranks=None, placement=False):
        resident_free = Counter()
        if shared_cost is None:
            total = 0
            fresh_bytes = 0
            fresh_pages = Counter()
            for name, pages in tables.items():
                for page in pages:
                    if isinstance(page, _OFFLOADED):
                        total += page.size
                        if (selected, *page.key) not in self.loads:
                            fresh_pages[name] += 1
                            fresh_bytes += page.size
                    elif token_count is None and page is not None and not page.ref_cnt:
                        resident_free[name] += 1
        else:
            total, fresh_pages = shared_cost
            fresh_bytes = total  # Shared cost is only used for groups without in-flight loads.
        if not capacity_checked and token_count is not None:
            if not self.cache.can_place_group_prefix(selected, tables, boundary, token_count, fresh_pages):
                return None
        elif not capacity_checked and any(self.cache._group_pools[name].num_free_blocks_in(selected) <
                 count + resident_free[name] + 1 for name, count in fresh_pages.items()):
            return None
        if placement:
            return total, fresh_bytes
        if ranks is not None:
            return total, fresh_bytes, ranks[selected]
        return (
            total, sum(fresh_pages.values()), pressure[selected],
            (selected - self.cache._next_group_partition) % self.cache.group_partition_count,
        )

    def _ddr_only_partitions(self, hashes, maximum, partitions=None):
        """Identify destinations with identical logical tables from DDR alone."""
        remaining = set(range(self.cache.group_partition_count) if partitions is None else partitions)
        for name, values in hashes.items():
            pool = self.cache._group_pools[name]
            bound = min(len(values), maximum // pool.spec.spec.token_capacity)
            index = pool.hash_to_block
            if bound <= 0 or not index:
                continue
            if len(index) < bound * len(remaining):
                wanted = set(values[:bound])
                remaining.difference_update(owner for owner, value in index if value in wanted)
            else:
                relevant = values[:bound]
                remaining = {owner for owner in remaining if not any((owner, value) in index for value in relevant)}
            if not remaining:
                break
        return remaining

    def _select(self, hashes, maximum, groups, partition, boundaries, partitions, token_count,
                load_tokens, prefill_target, probe_slot_blocked_prefixes, candidate_filter=None, placement_score=None):
        pressure = Counter(self.cache._group_request_partitions.values())
        pressure.update(value.partition for rid, value in self.pending.items()
                        if rid not in self.cache._group_request_partitions)
        allocation_tokens = token_count if self.cache.enable_dplb else None
        capacity_checked = prefill_target is not None or allocation_tokens is not None
        ddr_only = (self._ddr_only_partitions(hashes, maximum, partitions)
                    if partition is None and not capacity_checked and candidate_filter is None else set())
        loading = {key[0] for key in self.loads} if ddr_only else set()
        shared_cost = None
        ranks = None
        if self.cache.enable_dplb:
            owners = list(range(self.cache.group_partition_count) if partitions is None else partitions)
            ranks = {owner: rank for rank, owner in enumerate(
                self.cache._rank_group_partitions(owners, load_tokens or maximum),
            )}

        def score(selected, tables, boundary):
            nonlocal shared_cost
            shared = selected in ddr_only and selected not in loading
            if shared and shared_cost is None:
                shared_cost = (sum(page.size for pages in tables.values() for page in pages if page is not None),
                               {name: sum(page is not None for page in pages)
                                for name, pages in tables.items() if any(page is not None for page in pages)})
            return self._restore_score(selected, tables, pressure, shared_cost if shared else None,
                                       boundary=boundary, token_count=token_count, ranks=ranks,
                                       capacity_checked=capacity_checked, placement=placement_score is not None)

        return self.cache.select_group_prefix_blocks(
            hashes, max_cache_hit_tokens=maximum, shareable_group_names=groups, partition=partition,
            lookup=self._lookup, shared_checkpoint_boundaries=boundaries, score=score,
            equivalent_partitions=ddr_only, partitions=partitions, load_tokens=load_tokens,
            allocation_tokens=allocation_tokens, prefill_target=prefill_target,
            page_needs_block=self._page_needs_block,
            probe_slot_blocked_prefixes=probe_slot_blocked_prefixes,
            candidate_filter=candidate_filter, placement_score=placement_score,
        )

    def _page_needs_block(self, partition, page):
        return (partition, *page.key) not in self.loads if isinstance(page, _OFFLOADED) else not page.ref_cnt

    def prepare(self, request, hashes, tokens, *, maximum, groups=None, partition=None,
                partitions=None, allocation_tokens=None, prefill_target=None,
                probe_slot_blocked_prefixes=False, candidate_filter=None, placement_score=None) -> tuple[bool, int | None]:
        """Report readiness and the partition of a completed restore, if any."""
        started_ns = time.monotonic_ns() if self.trace is not None else 0
        if self.tier.error:
            raise RuntimeError("DDR work is quarantined") from self.tier.error
        pending = self.pending.get(request)
        if pending is not None:
            if pending.remaining:
                return False, None
            self._complete_restore(request, pending)
            return True, None if pending.failed else pending.partition
        match = self.match_prefix(hashes, maximum, groups=groups, partition=partition,
                                  partitions=partitions, load_tokens=tokens,
                                  token_count=tokens if partitions is not None else allocation_tokens,
                                  prefill_target=prefill_target,
                                  probe_slot_blocked_prefixes=probe_slot_blocked_prefixes,
                                  candidate_filter=candidate_filter, placement_score=placement_score)
        return self.start_restore(
            request, hashes, tokens, match, started_ns=started_ns,
            headroom=int(partitions is None and prefill_target is None and allocation_tokens is None),
        )

    def matching_checkpoint_boundaries(self, hashes, maximum):
        """Read the DDR checkpoint boundaries shared by all destination partitions."""
        sizes = {name: self.cache._group_pools[name].spec.spec.token_capacity for name in hashes}
        return {
            boundary for boundary, identity in self.tier.units if boundary <= maximum and
            all(name in sizes and boundary // sizes[name] <= len(hashes[name]) and
                hashes[name][boundary // sizes[name] - 1] == value for name, value in identity)
        }

    @property
    def has_offloaded_pages(self) -> bool:
        return bool(self.tier.pages or (self.archive is not None and self.archive.entries))

    def match_prefix(self, hashes, maximum, *, groups=None, partition=None, score=True,
                     partitions=None, token_count=None, checkpoint_boundaries=None,
                     load_tokens=None, prefill_target=None, probe_slot_blocked_prefixes=False,
                     candidate_filter=None, placement_score=None):
        """Read a candidate, reusing DDR boundaries only within the same selection pass."""
        if maximum <= 0 or not self.has_offloaded_pages:
            return {}, 0, None
        boundaries = (self.matching_checkpoint_boundaries(hashes, maximum)
                      if checkpoint_boundaries is None else checkpoint_boundaries)
        if score:
            return self._select(hashes, maximum, groups, partition, boundaries, partitions, token_count,
                                load_tokens, prefill_target, probe_slot_blocked_prefixes, candidate_filter,
                                placement_score)
        return self.cache.select_group_prefix_blocks(
            hashes, max_cache_hit_tokens=maximum, shareable_group_names=groups, partition=partition,
            lookup=self._lookup, shared_checkpoint_boundaries=boundaries, partitions=partitions,
            candidate_filter=candidate_filter,
        )

    def restore_demand(self, tables, partition):
        """Count new targets and bytes for this destination, reusing in-flight LOAD."""
        fresh = Counter()
        size = 0
        needs_load = False
        for name, values in tables.items():
            for page in values:
                if isinstance(page, _OFFLOADED):
                    needs_load = True
                    if (partition, *page.key) not in self.loads:
                        fresh[name] += 1
                        size += page.size
        return fresh, size, needs_load

    def prefix_page_demand(self, partition, page):
        """Count capacity, fresh copy bytes and pending data for a full-history page."""
        required = self._page_needs_block(partition, page)
        offloaded = isinstance(page, _OFFLOADED)
        return required, page.size if offloaded and required else 0, offloaded

    def restore_queue_rounds(self, partition):
        load_queued = any(load.partition == partition and not load.ready for load in self.loads.values())
        store_queued = any(page.source[1] == partition for page in self.tier.inflight.values())
        return int(load_queued) + int(store_queued)

    def touch_prefix(self, tables):
        self.tier.touch_many(
            page.key if isinstance(page, _OFFLOADED) else (name, page.block_hash)
            for name, values in tables.items() for page in values if page is not None
        )

    def start_restore(self, request, hashes, tokens, match, *, reserve_step=None, started_ns=0, headroom=1,
                      on_complete=None) -> tuple[bool, int | None]:
        """Reserve pages before starting LOAD and report readiness and the usable partition."""
        tables, boundary, selected = match
        if not boundary:
            return True, None
        if self.tier.error:
            raise RuntimeError("DDR work is quarantined") from self.tier.error
        if self.trace is not None and not started_ns:
            started_ns = time.monotonic_ns()
        # Selection returns physical ring slots. Freeze logical page order for
        # delayed resident/restore pins before filtering holes or DDR entries.
        ordered = dict(tables)
        for name, values in ordered.items():
            spec = self.cache._group_pools[name].spec
            if spec.sliding_window is not None:
                ordered[name] = tuple(reversed(tuple(self.cache._group_tail(
                    values, boundary // spec.spec.token_capacity))))
        self.touch_prefix(ordered)
        resident, missing = {}, {}
        for name, values in ordered.items():
            local = resident[name] = []
            for page in values:
                if isinstance(page, _OFFLOADED):
                    missing[(selected, *page.key)] = page
                elif page is not None:
                    local.append(page)
        if not missing:
            return True, selected
        shared = {key: self.loads[key] for key in missing.keys() & self.loads.keys()}
        fresh = {key: page for key, page in missing.items() if key not in shared} if shared else missing
        source_pin = self.cache.pin_cached_group_blocks(resident, selected)
        targets, target_pin = {}, None
        diag_started = (
            pd_diag.now_ns()
            if pd_diag.ENABLED and (self.diag_prefill or pd_diag.standalone())
            else None
        )
        try:
            if fresh:
                targets, target_pin = self.cache.reserve_group_restore_pages(
                    tuple(page.key for page in fresh.values()), selected,
                    headroom=headroom if reserve_step is None else 0)
            if reserve_step is not None:
                targets.update((load.page.key, load.block) for load in shared.values())
                reserve_step({
                    name: [targets[page.key] if isinstance(page, _OFFLOADED) else page for page in values]
                    for name, values in tables.items()
                })
        except BaseException as error:
            self.cache.release_group_block_snapshot(source_pin)
            if target_pin is not None:
                self.cache.release_group_block_snapshot(target_pin)
            if isinstance(error, KVCacheCapacityError) and reserve_step is None:
                if self.trace is not None:
                    self.trace.emit("restore_skipped", request_id=request, reason="hbm_capacity",
                                    prefix_tokens=boundary, partition=selected)
                return True, None
            raise

        try:
            if fresh:
                self._start_loads(request, fresh, targets, selected, RestorePins(target_pin, len(fresh)))
            # Fresh loads have no completion until progress runs on this same loop.
            for load in shared.values():
                load.waiters |= {request}
            pending = self.pending[request] = PendingPrefix(hashes, tokens, boundary, selected, source_pin,
                tuple(missing), started_ns=started_ns, diag_started_ns=diag_started,
                remaining=len(missing) - sum(load.ready for load in shared.values()), on_complete=on_complete,
                failed=any(load.failed for load in shared.values()))
            if self.trace is not None:
                counts = {}
                for key in missing:
                    counts[key[1]] = counts.get(key[1], 0) + 1
                self.trace.emit("restore_start", request_id=request, prompt_tokens=tokens,
                    prefix_tokens=boundary, partition=selected, pages=len(missing),
                    new_pages=len(fresh), groups=counts,
                    restore_bytes=sum(page.size for page in missing.values()) * self.fanout,
                    ssd_pages=sum(isinstance(self.loads[key].page, FilePage) for key in missing),
                    shared_with=sorted({load.request for load in shared.values()}),
                    prepare_ns=time.monotonic_ns()-started_ns)
            logger.info("kv_offload_restore request_id=%s prefix_tokens=%d partition=%d pages=%d",
                        request, boundary, selected, len(missing))
            if pending.on_complete is not None and not pending.remaining:
                self._complete_restore(request, pending)
            return False, None
        except BaseException as error:
            # Once submitted, native LOAD owns its targets even if later submission fails.
            self.quarantined.append((source_pin, target_pin, tuple(fresh)))
            self.tier.error = error
            if self.trace is not None:
                self.trace.emit("restore_failed", requests=[request], error_type=type(error).__name__,
                                native_completed=False)
            raise

    def _start_loads(self, request, fresh, targets, selected, pins):
        # Share a single immutable waiter across the batch. Subset joins and
        # cancellations replace the set only on the pages they affect.
        waiters = frozenset((request,))
        ddr = []
        for key, page in fresh.items():
            name, _ = page.key
            block = targets[page.key]
            destination = name, selected, self.cache._group_pools[name].local_block_id(block)
            if isinstance(page, FilePage):
                future = self.archive.load(page, destination, request)
                self.loads[key] = Load(page, block, selected, pins, future, waiters, request=request)
            else:
                ddr.append((page, destination))
        if ddr:
            self.tier.acquire(page.key for page, _ in ddr)
            futures = self.tier.load(ddr, request=request)
            for (page, _), future in zip(ddr, futures, strict=True):
                self.loads[(selected, *page.key)] = Load(page, targets[page.key], selected, pins, future,
                                                         waiters, request=request)

    def _finish_load(self, key):
        load = self.loads.pop(key)
        load.pins.remaining -= 1
        if load.pins.remaining == 0:
            self.cache.release_group_block_snapshot(load.pins.snapshot)

    def _complete_restore(self, request, pending):
        if not pending.failed:
            self.cache._protect_group_checkpoint(None, pending.hashes, pending.tokens,
                                                 pending.partition, {}, pending.boundary)
        self.cancel(request, completed=not pending.failed)
        if pending.on_complete is not None:
            pending.on_complete(request, not pending.failed)

    def cancel(self, request, *, completed=False):
        pending = self.pending.pop(request, None)
        if pending is None:
            return
        pending.changed.set()
        self.cache.release_group_block_snapshot(pending.snapshot)
        remaining = 0
        for key in pending.loads:
            load = self.loads[key]
            remaining += not load.ready
            if load.ready and len(load.waiters) == 1:
                self._finish_load(key)
            else:
                load.waiters -= {request}
        if completed and pending.diag_started_ns is not None:
            pd_diag.interval("kv.ddr_restore", pending.diag_started_ns, rid=request,
                             pages=len(pending.loads), prefix_tokens=pending.boundary)
        if self.trace is not None:
            event = "restore_ready" if completed else "restore_fallback" if pending.failed else "restore_cancelled"
            self.trace.emit(event,
                request_id=request, prefix_tokens=pending.boundary, partition=pending.partition,
                started_ns=pending.started_ns, elapsed_ns=time.monotonic_ns()-pending.started_ns,
                pages=len(pending.loads),
                unconfirmed_pages=remaining)

    def begin_close(self):
        for request in tuple(self.pending):
            self.cancel(request)
        if self.archive is not None:
            self.archive.begin_close()
        self.tier.begin_close()

    def close_ready(self):
        self.progress()
        return not self.loads and (self.archive is None or self.archive.idle()) and self.tier.close_ready()
