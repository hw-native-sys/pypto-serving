# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Assign Prefill requests globally and run ready work in partition order."""

from collections import defaultdict, deque
from dataclasses import replace
from enum import Enum, auto
from itertools import chain, islice
from math import ceil

from pypto_serving.serving.memory.kv_cache import KVCacheCapacityError
from pypto_serving.serving.sched.scheduler import RequestStatus, ScheduledRequest, Scheduler


class _Assignment(Enum):
    ASSIGNED = auto()
    BLOCKED = auto()
    WAIT_FOR_PREFIX = auto()


class PrefillScheduler(Scheduler):
    def __init__(self, *, config, kv_cache_manager, waiting_window=5, binding_limit=None, prefer_hbm=False,
                 short_turns=False, tiered_score=None, fill_gaps=False, jit_hbm=False):
        super().__init__(replace(config, stop_after_prefill=True), kv_cache_manager)
        # Limit early placement, not the physical slots or the ready/continuation queues.
        if binding_limit is not None and (type(binding_limit) is not int or binding_limit < 1):
            raise ValueError("Prefill binding limit must be a positive integer")
        self._binding_limit = min(config.max_num_running_reqs, binding_limit or config.max_num_running_reqs)
        self._prefer_hbm = prefer_hbm
        self._short_turns = short_turns
        self._tiered_score = tiered_score
        self._progress = {}  # request -> (chunks since last yield, turns yielded)
        self._fill_gaps = fill_gaps
        self._jit_hbm = jit_hbm
        self._jit_queues = defaultdict(deque)
        self._jit_cold = deque()
        self._jit_classified: set[str] = set()
        self._jit_enqueued_seq: dict[str, int] = {}
        self._jit_seq = 0
        self._jit_warm_streak: defaultdict[int, int] = defaultdict(int)
        self.held_with_inflight_chunk: set[str] = set()
        if type(waiting_window) is not int or waiting_window < 1:
            raise ValueError("Prefill waiting window must be a positive integer")
        self.waiting_window = waiting_window
        self._displaced = {}
        self._waiting_head = None
        self._lookahead = 0
        self._next_partition = 0
        self._blocked = None
        self._prepared = {}
        self._ready = defaultdict(deque)
        self._after_dispatch = None
        self._deferred_plan = None
        self._hbm_fallback = set()

    @property
    def num_waiting_reqs(self):
        return len(self.waiting) + len(self._prepared)

    def prioritize_new(self, request_id):
        # Called synchronously by on_queued immediately after add_request.
        if self.waiting[-1].request_id != request_id:
            raise RuntimeError("Prefill retry was not at the tail of waiting")
        if self.waiting[0].request_id == self._waiting_head:
            self._displaced[self._waiting_head] = self._lookahead
        self.waiting.rotate(1)

    def _schedule(self, output, *, allow_reject_stalled):
        cache = self.kv_cache_manager
        tokens = self.config.max_prefill_tokens_per_request or self.config.max_num_scheduled_tokens
        rows = min((group.max_requests_per_partition for group in cache.group_specs
                    if group.max_requests_per_partition is not None), default=self.config.max_num_running_reqs)
        # This is a single selection pass, not a second request/owner lifecycle.
        partitions = cache.group_partition_count if cache.has_groups else 1
        self._remaining = [tokens] * partitions
        self._rows = [rows] * partitions
        self._continuing = {}
        self._yielding = {}
        self._admitted_partitions = set()
        self._tails = set()
        self._after_dispatch = None
        self._deferred_plan = None
        self._chunk = self._single_prefill_dispatch_limit()
        for request in self.running:
            if (request.status == RequestStatus.RUNNING and request.is_prefill
                    and not request.prefill_complete and not request.terminal_prefill_in_flight):
                partition = request.cache_partition if cache.has_groups else 0
                self._continuing.setdefault(partition, request.request_id)
                if self._continuing[partition] != request.request_id:
                    continue
                if request.scheduling_held:
                    self._remaining[partition] = 0
                elif self._short_turns and self._reserve_short_turn(request, partition):
                    self._remaining[partition] = 0
        # A pending send can free pages even with no compute batch in flight.
        return super()._schedule(output, allow_reject_stalled=False)

    def _jit_hbm_active(self):
        cache = self.kv_cache_manager
        return (
            self._jit_hbm
            and cache.has_groups
            and cache.tiering is None
            and not cache.enable_dplb
            and not self._requires_single_prefill_dispatch()
        )

    def _classify_jit_hbm(self, request):
        """Return the warm HBM partition saving at least one chunk, or None if cold."""
        boundary = request.group_checkpoint_boundary
        if not boundary:
            return None
        cache = self.kv_cache_manager
        _, hit, partition = cache.select_group_prefix_blocks(
            request.group_block_hashes,
            max_cache_hit_tokens=boundary,
            probe_slot_blocked_prefixes=True,
        )
        if not hit or partition is None:
            return None
        start = self._prefill_start(request, hit)
        warm_rounds = self._prefill_rounds(start, request.num_prefill_tokens - start)
        cold_rounds = self._prefill_rounds(0, request.num_prefill_tokens)
        return partition if warm_rounds < cold_rounds else None

    def _index_jit_waiting(self, budget=32):
        """Amortize per-request prefix classification into O(1) per-DP software queues."""
        classified = 0
        for request in self.waiting:
            rid = request.request_id
            if rid in self._jit_classified:
                continue
            self._jit_classified.add(rid)
            self._jit_enqueued_seq[rid] = self._jit_seq
            self._jit_seq += 1
            part = self._classify_jit_hbm(request)
            if part is None:
                self._jit_cold.append(rid)
            else:
                self._jit_queues[part].append(rid)
            classified += 1
            if classified >= budget:
                break

    def _peek_jit_candidate(self, queue):
        while queue:
            rid = queue[0]
            req = self.requests.get(rid)
            if req is not None and req.status == RequestStatus.WAITING and not req.scheduling_held:
                return req
            queue.popleft()
            self._jit_classified.discard(rid)
            self._jit_enqueued_seq.pop(rid, None)
        return None

    def _pop_jit_candidate(self, queue):
        req = self._peek_jit_candidate(queue)
        if req is not None:
            queue.popleft()
        return req

    def _reserve_short_turn(self, request, partition):
        chunks, turns = self._progress.get(request.request_id, (0, 0))
        if chunks < 4 or turns >= 8 or request.num_new_tokens_needed <= self._chunk:
            return False
        if self._jit_hbm_active():
            self._index_jit_waiting(budget=16)
            cache = self.kv_cache_manager
            q = self._jit_queues.get(partition)
            if not q:
                return False
            for rid in islice(q, 8):
                other = self.requests.get(rid)
                if (other is None or other.status != RequestStatus.WAITING
                        or other.scheduling_held or not other.group_checkpoint_boundary):
                    continue
                _, hit, _ = cache.select_group_prefix_blocks(
                    other.group_block_hashes,
                    max_cache_hit_tokens=other.group_checkpoint_boundary,
                    partition=partition,
                )
                if not hit:
                    continue
                start = self._prefill_start(other, hit)
                if 0 < other.num_prefill_tokens - start <= self._chunk:
                    self._yielding[partition] = (request.request_id, self._chunk)
                    return True
            return False
        ready = self._ready.get(partition)
        if not ready:
            return False
        # Pack only already-bound, single-step hits. Keep the continuation's
        # pages and leave the other ready entries in their original order.
        selected = []
        used = 0
        for key in ready:
            step = self._prepared[key]
            other = step.request
            if (other.prefix_cache_hit_tokens and not other.scheduling_held and not other.status.is_finished
                    and step.num_new_tokens == other.num_new_tokens_needed
                    and used + step.num_new_tokens <= self._chunk):
                selected.append(key)
                used += step.num_new_tokens
        if not selected:
            return False
        for key in reversed(selected):
            ready.remove(key)
            ready.appendleft(key)
        self._yielding[partition] = (request.request_id, used)
        return True

    def _available_bindings(self):
        total_bound = len(self.running) + len(self._prepared)
        physical = self.config.max_num_running_reqs - total_bound
        if self._requires_single_prefill_dispatch():
            return min(physical, self._binding_limit - total_bound)
        active = sum(1 for request in self.running if not request.prefill_complete) + len(self._prepared)
        return min(physical, self._binding_limit - active)

    def _can_admit_waiting(self):
        return self._available_bindings() > 0 and any(
            self._can_admit_waiting_partition(p) for p in range(len(self._remaining))
        )

    def _can_admit_waiting_partition(self, partition):
        return self._remaining[partition] > 0 and self._rows[partition] > 0 and partition not in self._continuing

    def _track_waiting_head(self, request):
        if request.request_id != self._waiting_head:
            self._waiting_head = request.request_id
            self._lookahead = self._displaced.pop(request.request_id, self.waiting_window - 1)

    def _can_scan_waiting(self, deferred):
        self._track_waiting_head((deferred or self.waiting)[0])
        return len(deferred) <= self._lookahead

    def _stop_after_waiting_admission(self, *, bypassed):
        if bypassed:
            self._lookahead -= 1
        return bypassed

    def _group_budget(self, partition, token_budget):
        if self._rows[partition] <= 0 or partition in self._continuing:
            return 0
        return min(token_budget, self._remaining[partition])

    def _schedule_waiting(self, output, token_budget, *, partition_token_budgets=None):
        cache = self.kv_cache_manager
        if not cache.has_groups or self._requires_single_prefill_dispatch():
            return super()._schedule_waiting(output, token_budget, partition_token_budgets=partition_token_budgets)
        for partition, (_, used) in self._yielding.items():
            self._continuing.pop(partition)
            self._remaining[partition] = used
        if partition_token_budgets is not None:
            for partition, available in partition_token_budgets.items():
                self._remaining[partition] = min(self._remaining[partition], available)
        if self._jit_hbm_active():
            token_budget = self._schedule_jit_hbm(output, token_budget)
            for partition, (key, _) in self._yielding.items():
                if partition in self._admitted_partitions:
                    self._progress[key] = (0, self._progress[key][1] + 1)
            return output
        # Restore can complete during assignment. Requeue failed steps here
        # after their original waiting entries have been removed.
        for request_id in self._hbm_fallback:
            step = self._prepared.get(request_id)
            if step is not None:
                self._release_waiting_prefix_blocks(step.request)
                self.waiting.appendleft(step.request)
        token_budget = self._take_ready(output, token_budget)
        for partition, (key, _) in self._yielding.items():
            if partition in self._admitted_partitions:
                self._progress[key] = (0, self._progress[key][1] + 1)
        self._assign_waiting(token_budget, output=output)
        return output

    def _schedule_jit_hbm(self, output, token_budget):
        """Fill every idle DP partition O(1) from per-DP software queues, binding JIT."""
        cache = self.kv_cache_manager
        count = cache.group_partition_count
        if not self.waiting or not token_budget or len(self.running) >= self.config.max_num_running_reqs:
            return token_budget
        idle_mask = tuple(self._group_budget(p, token_budget) > 0 for p in range(count))
        if not any(idle_mask):
            return token_budget
        # Classify newly arrived waiting requests in bounded O(1) batches so the
        # event loop never stalls under large arrival bursts.
        self._index_jit_waiting(budget=max(32, count * 4))
        admission_state = (self._admission_state(), idle_mask)
        if self._blocked == admission_state:
            return token_budget

        work, headroom = self._group_loads()
        admitted_any = False
        order = tuple((self._next_partition + offset) % count for offset in range(count))
        for partition in order:
            if not token_budget or len(self.running) >= self.config.max_num_running_reqs:
                break
            yielding = partition in self._yielding
            while (budget := self._group_budget(partition, token_budget)) > 0:
                if len(self.running) >= self.config.max_num_running_reqs:
                    break
                placed = False
                warm_q = self._jit_queues.get(partition)
                cold_head = None if yielding else self._peek_jit_candidate(self._jit_cold)
                warm_head = self._peek_jit_candidate(warm_q) if warm_q else None
                # Bound warm-over-cold bypasses per DP partition so cold prompts
                # never starve behind continuous warm arrivals.
                cold_due = (
                    cold_head is not None
                    and (
                        warm_head is None
                        or (
                            self._jit_warm_streak[partition] >= 4
                            and self._jit_enqueued_seq.get(cold_head.request_id, 0)
                            < self._jit_enqueued_seq.get(warm_head.request_id, 0)
                        )
                    )
                )
                if cold_due:
                    req = self._pop_jit_candidate(self._jit_cold)
                    if req is not None:
                        step = self._try_bind_jit_request(
                            output, req, partition, budget, headroom[partition], yielding=False,
                        )
                        if step is None:
                            self._jit_cold.appendleft(req.request_id)
                        else:
                            placed = True
                            admitted_any = True
                            self._jit_warm_streak[partition] = 0
                            token_budget -= step.num_new_tokens
                            self._update_jit_headroom(req, step, partition, headroom)
                if placed:
                    continue
                # 1. Prefer warm requests already classified to this DP partition.
                deferred_warm = []
                while warm_q:
                    req = self._pop_jit_candidate(warm_q)
                    if req is None:
                        break
                    step = self._try_bind_jit_request(
                        output, req, partition, budget, headroom[partition], yielding=yielding,
                    )
                    if step is None:
                        deferred_warm.append(req.request_id)
                        if not yielding or len(deferred_warm) >= 8:
                            break
                        continue
                    placed = True
                    admitted_any = True
                    if cold_head is not None:
                        self._jit_warm_streak[partition] += 1
                    else:
                        self._jit_warm_streak[partition] = 0
                    token_budget -= step.num_new_tokens
                    self._update_jit_headroom(req, step, partition, headroom)
                    break
                for rid in reversed(deferred_warm):
                    warm_q.appendleft(rid)
                if placed:
                    continue
                if yielding or cold_due:
                    break
                # 2. Otherwise pull a cold request onto this idle DP partition.
                req = self._pop_jit_candidate(self._jit_cold)
                if req is None:
                    break
                step = self._try_bind_jit_request(
                    output, req, partition, budget, headroom[partition], yielding=False,
                )
                if step is None:
                    self._jit_cold.appendleft(req.request_id)
                    break
                admitted_any = True
                self._jit_warm_streak[partition] = 0
                token_budget -= step.num_new_tokens
                self._update_jit_headroom(req, step, partition, headroom)
            if partition in self._admitted_partitions:
                self._next_partition = (partition + 1) % count

        if not admitted_any and not output.scheduled_requests:
            self._blocked = admission_state
        return token_budget

    def _try_bind_jit_request(self, output, request, partition, budget, part_headroom, *, yielding):
        cache = self.kv_cache_manager
        boundary = request.group_checkpoint_boundary
        match = (
            cache.select_group_prefix_blocks(
                request.group_block_hashes, max_cache_hit_tokens=boundary, partition=partition,
            )
            if boundary
            else ({}, 0, partition)
        )
        tables, hit, _ = match if match[1] else ({}, 0, partition)
        start = self._prefill_start(request, hit)
        suffix = request.num_prefill_tokens - start
        if yielding and (not hit or suffix > budget):
            return None
        chunk = super()._limit_scheduled_tokens(request, budget, computed=start, partition=partition)
        if not chunk or chunk > budget:
            return None
        end = start + chunk
        full = cache.required_group_block_counts(request.num_prefill_tokens)
        first_blocks = cache.required_group_block_counts(end)
        margin = {name: max(part_headroom.get(name, 0), cnt - first_blocks[name]) for name, cnt in full.items()}
        if not cache.can_place_group_prefix(partition, tables, hit, end, headroom=margin):
            return None
        first = ScheduledRequest(request, chunk, True)
        try:
            if hit:
                self._record_waiting_group_prefix(request, cache.claim_group_prefix_blocks(
                    request.request_id, tables, hit, partition, load_tokens=request.num_prompt_tokens,
                ))
            else:
                self._record_waiting_group_prefix(request, ({}, 0, partition))
            if not self._try_allocate_request_blocks(request, chunk, scheduled=first):
                raise KVCacheCapacityError("Prefill JIT step no longer fits")
        except KVCacheCapacityError:
            self._release_waiting_prefix_blocks(request)
            return None
        except BaseException:
            self._release_waiting_prefix_blocks(request)
            raise
        self.waiting.remove(request)
        self._jit_classified.discard(request.request_id)
        self._jit_enqueued_seq.pop(request.request_id, None)
        return first if self._add_prefill_to_batch(first, output) else None

    def _update_jit_headroom(self, request, step, partition, headroom):
        self._admitted_partitions.add(partition)
        if request.num_computed_tokens + step.num_new_tokens < request.num_prefill_tokens:
            cache = self.kv_cache_manager
            for name, target in cache.required_group_block_counts(request.num_prefill_tokens).items():
                growth = target - len(request.allocated_group_block_ids.get(name, ()))
                headroom[partition][name] = max(headroom[partition].get(name, 0), growth)

    def _take_ready(self, output, token_budget):
        cache = self.kv_cache_manager
        for partition in range(cache.group_partition_count):
            ready = self._ready.get(partition)
            while ready:
                step = self._prepared[ready[0]]
                if step.num_new_tokens > self._group_budget(partition, token_budget):
                    break
                del self._prepared[ready.popleft()]
                if self._add_prefill_to_batch(step, output):
                    self._admitted_partitions.add(partition)
                    token_budget -= step.num_new_tokens
        return token_budget

    def prepare_after_dispatch(self):
        """Continue admission after the current compute batch is published."""
        if self._after_dispatch is not None:
            wait_for_prefix = self._after_dispatch
            self._after_dispatch = None
            try:
                self._assign_waiting(0, wait_for_prefix=wait_for_prefix)
            finally:
                self._deferred_plan = None

    def _admission_state(self):
        cache = self.kv_cache_manager
        return (
            tuple(request.request_id for request in islice(self.waiting, self._lookahead + 1)),
            tuple(cache.group_admission_state(p) for p in range(cache.group_partition_count)),
            cache.tiering.tier.revision if cache.tiering is not None else 0,
        )

    def _assign_waiting(self, token_budget, *, output=None, wait_for_prefix=None):
        while self.waiting and self._available_bindings() > 0:
            head = self.waiting[0]
            self._track_waiting_head(head)
            busy_prefix_partitions = self._busy_prefix_partitions(output) if wait_for_prefix is None else wait_for_prefix
            admission_state = (self._admission_state(), busy_prefix_partitions)
            if self._blocked == admission_state:
                return
            join_batch = output is not None and bool(output.scheduled_requests)
            fill = self._fill_gaps and output is not None and self._lookahead > 0 and len(self.waiting) > 1
            if (join_batch or fill) and not any(self._group_budget(p, token_budget) and not self._ready.get(p)
                                                for p in range(len(self._remaining))):
                if join_batch:
                    self._after_dispatch = busy_prefix_partitions
                    return
                fill = False
            admission = self._try_assign(head, token_budget, join_batch=join_batch or fill,
                                         wait_for_prefix=busy_prefix_partitions)
            if admission is None:
                # The best partition is busy. Only a request that finishes
                # this round may use a gap. Never bind the skipped head.
                if fill and self._try_bypass(
                    output, token_budget, join_batch=True, finish_only=True
                ) is _Assignment.ASSIGNED:
                    return
                if join_batch:
                    self._after_dispatch = busy_prefix_partitions
                    return
                # No batch to publish. Consume the deferred head plan now.
                admission = self._try_assign(head, token_budget, join_batch=False)
            if admission is _Assignment.ASSIGNED:
                self.waiting.popleft()
                if output is not None:
                    token_budget = self._take_ready(output, token_budget)
                continue
            finish_only = admission is _Assignment.WAIT_FOR_PREFIX
            if finish_only and self._available_bindings() <= 1:
                # A finished Prefill keeps its slot until handoff completes.
                if output is not None and not output.scheduled_requests:
                    self._blocked = admission_state
                return
            if self._try_bypass(output, token_budget, join_batch=join_batch, finish_only=finish_only) is None:
                self._after_dispatch = busy_prefix_partitions
                return
            # An idle engine may poll repeatedly before any group progresses.
            if output is not None and not output.scheduled_requests:
                self._blocked = (self._admission_state(), busy_prefix_partitions)
            return

    def _try_bypass(self, output, token_budget, *, join_batch, finish_only):
        for request in islice(self.waiting, 1, self._lookahead + 1):
            bypass = self._try_assign(request, token_budget, join_batch=join_batch, finish_only=finish_only)
            if bypass is None:
                return None
            if bypass is _Assignment.ASSIGNED:
                self._deferred_plan = None
                self.waiting.remove(request)
                self._lookahead -= 1
                if output is not None:
                    self._take_ready(output, token_budget)
                return bypass
        return _Assignment.BLOCKED

    def _busy_prefix_partitions(self, output):
        if not self.kv_cache_manager.enable_dplb or not self._continuing:
            return frozenset()
        advances = defaultdict(int)
        if output is not None:
            for step in output.scheduled_requests:
                advances[step.request.request_id] += step.num_new_tokens
        partitions = set()
        for partition, blocker in self._continuing.items():
            active = self.requests[blocker]
            advance = advances[blocker]
            left = active.num_prefill_tokens - active.num_computed_tokens - advance
            if 0 < left <= self._chunk and (advance or blocker in self.held_with_inflight_chunk):
                partitions.add(partition)
        return frozenset(partitions)

    def _prefill_rounds(self, start, remaining, first=None):
        """Count a partial first page only when it shortens a nonterminal dispatch."""
        alignment = self.config.prefill_chunk_alignment
        if (not self.config.prefix_cache_replay_before_hit
                or self.config.speculative_prefix_cache_replay_tokens % alignment == 0):
            return ceil(remaining / self._chunk)
        if first is None:
            if remaining <= self._chunk:
                return int(remaining > 0)
            first = self._chunk - (start + self._chunk) % alignment
        rest = remaining - first
        if rest <= self._chunk:
            return 1 + int(rest > 0)
        stride = self._chunk - self._chunk % alignment
        return 2 + ceil((rest - self._chunk) / max(1, stride))

    def _group_loads(self):
        cache = self.kv_cache_manager
        work = [0] * cache.group_partition_count
        headroom = [{} for _ in work]
        rolling = {group.name for group in cache.group_specs
                   if group.sliding_window is not None and group.prefix_cacheable}
        assigned = chain(self.running, (step.request for step in self._prepared.values()))
        for request in assigned:
            if not request.is_prefill or request.prefill_complete or request.status.is_finished:
                continue
            partition = request.cache_partition
            first = self._prepared.get(request.request_id)
            work[partition] += self._prefill_rounds(
                request.num_computed_tokens, request.num_new_tokens_needed, first.num_new_tokens if first else None
            )
            if (request.request_id in self._tails or
                    (first is not None and request.num_computed_tokens + first.num_new_tokens >= request.num_prefill_tokens)):
                continue
            for name, target in cache.required_group_block_counts(request.num_prefill_tokens).items():
                # Only shared rings need a replacement generation. Private
                # rings overwrite their own slots after the initial growth.
                growth = target if name in rolling else target - len(request.allocated_group_block_ids.get(name, ()))
                headroom[partition][name] = max(headroom[partition].get(name, 0), growth)
        return work, headroom

    def _candidate(self, request, match, token_budget, full, headroom, *, occupied, resident=False, history=None):
        tables, hit, partition = match
        cache = self.kv_cache_manager
        tiering = cache.tiering
        fresh, size, needs_load = (tiering.restore_demand(tables, partition)
                                   if tiering is not None and not resident else (None, 0, False))
        history_demand = None
        if history:
            def measure(page):
                return tiering.prefix_page_demand(partition, page) if tiering is not None else (not page.ref_cnt, 0, False)

            history_demand, history_bytes, history_load = cache.group_prefix_history_demand(history, hit, measure)
            size += history_bytes
            needs_load |= history_load
        start = self._prefill_start(request, hit)
        # Once a waiting request is admitted, plan the next request as if
        # that step were still queued so it keeps its original chunk size.
        budget = 0
        if not (needs_load or self._ready.get(partition) or partition in self._admitted_partitions):
            budget = self._group_budget(partition, token_budget)
        chunk = (super()._limit_scheduled_tokens(request, budget, computed=start)
                 or super()._limit_scheduled_tokens(request, self._chunk, computed=start))
        if not chunk:
            return None
        end = start + chunk
        first = cache.required_group_block_counts(end)
        # Any of the pending restores can become runnable first. Leave room
        # for one continuation per partition without allocating its suffix.
        margin = {name: max(headroom.get(name, 0), count - first[name]) for name, count in full.items()}
        if occupied and end < request.num_prefill_tokens:
            for group in cache.group_specs:
                if group.sliding_window is not None and group.prefix_cacheable:
                    margin[group.name] = max(margin[group.name], full[group.name])
        if not cache.can_place_group_prefix(
            partition, tables, hit, end, fresh, headroom=None if cache.enable_dplb and not occupied else margin,
            history_demand=history_demand,
        ):
            return None
        return match, chunk, needs_load, size

    def _resident_placement(self, request, token_budget, full, work, headroom, partitions):
        boundary = request.group_checkpoint_boundary
        eligible = tuple(p for p in partitions if (not work[p] and not self._ready.get(p)
                                                  and self._group_budget(p, token_budget)))
        if not eligible:
            return None
        match = self.kv_cache_manager.select_group_prefix_blocks(
            request.group_block_hashes, max_cache_hit_tokens=boundary, partitions=eligible,
            load_tokens=request.num_prompt_tokens,
        )
        _, hit, partition = match
        if hit < self._chunk:
            return None
        # An idle HBM hit already needs the minimum number of rounds. A
        # destination that needs DDR cannot finish sooner, even at the maximum hit.
        last_start = self._prefill_start(request, boundary)
        start = self._prefill_start(request, hit)
        if self._prefill_rounds(start, request.num_prefill_tokens - start) > self._prefill_rounds(
            last_start, request.num_prefill_tokens - last_start
        ):
            return None
        plan = self._candidate(request, match, token_budget, full, headroom[partition],
                               occupied=False, resident=True)
        if plan is not None and plan[1] <= self._group_budget(partition, token_budget):
            return plan
        return None

    def _choose_placement(self, request, token_budget, *, wait_for_prefix=(), finish_only=False):
        cache = self.kv_cache_manager
        tiering = cache.tiering
        boundary = request.group_checkpoint_boundary
        hashes = request.group_block_hashes
        full = cache.required_group_block_counts(request.num_prefill_tokens)
        work, headroom = self._group_loads()
        count = cache.group_partition_count
        partitions = tuple((self._next_partition + offset) % count for offset in range(count))
        if cache.enable_dplb:
            partitions = cache._rank_group_partitions(partitions, request.num_prompt_tokens)
        boundaries = None
        if (boundary and tiering is not None and tiering.has_offloaded_pages
                and request.request_id not in self._hbm_fallback):
            if token_budget and not wait_for_prefix and not finish_only:
                resident = self._resident_placement(request, token_budget, full, work, headroom, partitions)
                if resident is not None:
                    return resident
            boundaries = tiering.matching_checkpoint_boundaries(hashes, boundary)
        handoff_partitions = (
            {r.cache_partition for r in self.running if r.prefill_complete and r.cache_partition is not None}
            if self._prefer_hbm and boundaries is None and boundary and not cache.enable_dplb
            else frozenset()
        )
        best, best_score = None, None
        deferred, deferred_score = None, None
        warm_wait = False
        blocked_warm_rounds = None
        for offset, partition in enumerate(partitions):
            candidate = None

            def feasible(owner, tables, hit, history):
                nonlocal candidate
                candidate = self._candidate(request, (tables, hit, owner), token_budget, full,
                                            headroom[owner], occupied=bool(work[owner]), history=history)
                return candidate is not None

            candidate_filter = feasible if cache.enable_dplb else None
            match = ({}, 0, partition)
            if boundaries is not None:
                match = tiering.match_prefix(hashes, boundary, partition=partition, score=False,
                                             checkpoint_boundaries=boundaries, candidate_filter=candidate_filter)
            elif boundary:
                match = cache.select_group_prefix_blocks(
                    hashes, max_cache_hit_tokens=boundary, partition=partition,
                    candidate_filter=candidate_filter,
                    probe_slot_blocked_prefixes=partition in handoff_partitions,
                )
            if not match[1]:
                match = {}, 0, partition
            if match[1] and candidate is not None:
                candidate = (match, *candidate[1:])
            else:
                candidate = self._candidate(request, match, token_budget, full, headroom[partition],
                                            occupied=bool(work[partition]))
            if candidate is None and match[1] and partition in handoff_partitions:
                blocked_start = self._prefill_start(request, match[1])
                blocked_rounds = self._prefill_rounds(blocked_start, request.num_prefill_tokens - blocked_start)
                if blocked_warm_rounds is None or blocked_rounds < blocked_warm_rounds:
                    blocked_warm_rounds = blocked_rounds
            if self._tiered_score and boundaries is not None and match[1] and (
                    candidate is None or (finish_only and candidate[2])):
                # A shorter resident prefix can fit when a restore cannot.
                local = cache.select_group_prefix_blocks(hashes, max_cache_hit_tokens=boundary, partition=partition)
                if local[1]:
                    candidate = self._candidate(request, local, token_budget, full, headroom[partition],
                                                occupied=bool(work[partition]), resident=True)
            if candidate is None:
                candidate = self._candidate(request, ({}, 0, partition), token_budget, full, headroom[partition],
                                            occupied=bool(work[partition]))
            if candidate is None:
                continue
            (_, hit, _), _, needs_load, size = candidate
            runnable = candidate[1] <= self._group_budget(partition, token_budget) and not self._ready.get(partition)
            start = self._prefill_start(request, hit)
            suffix = request.num_prefill_tokens - start
            if finish_only and (not runnable or needs_load or candidate[1] < suffix):
                continue
            chunks = self._prefill_rounds(start, suffix, candidate[1])
            if self._tiered_score and tiering is not None:
                score = self._tiered_score(tiering.backend, partition, work[partition], chunks, hit, needs_load, size)
            elif self._prefer_hbm:
                # Prefer an idle DP over a fully replayed hit or one block saved on a
                # full-size prompt with no fewer chunks. Keep affinity when all DPs are busy.
                weak_hit = not start or (
                    start <= self.config.prefill_chunk_alignment
                    and request.num_prefill_tokens >= self._chunk
                    and chunks == self._prefill_rounds(0, request.num_prefill_tokens)
                )
                score = (0 if weak_hit else -hit, bool(work[partition]), -hit, work[partition], offset)
            else:
                # LOAD can run while earlier chunks execute. At this scale one
                # compute round is about 700 ms and copy throughput is 6.6 GB/s.
                copy = (max(1, size / 4.62e9) + tiering.restore_queue_rounds(partition)) if needs_load else 0
                score = (max(work[partition], copy) + chunks, -hit, size, offset)
                if not runnable and not needs_load:
                    if not cache.enable_dplb and (deferred_score is None or score < deferred_score):
                        deferred, deferred_score = candidate, score
                    elif partition in wait_for_prefix and hit and suffix <= self._chunk:
                        warm_wait = True
                    continue
            if best_score is None or score < best_score:
                best, best_score = candidate, score
        if blocked_warm_rounds is not None:
            if best is None:
                return _Assignment.WAIT_FOR_PREFIX
            (_, hit, _), chunk, _, _ = best
            start = self._prefill_start(request, hit)
            if self._prefill_rounds(start, request.num_prefill_tokens - start, chunk) > blocked_warm_rounds:
                return _Assignment.WAIT_FOR_PREFIX
        if warm_wait:
            if best is None:
                return _Assignment.WAIT_FOR_PREFIX
            (_, hit, _), chunk, _, _ = best
            if request.num_prefill_tokens - self._prefill_start(request, hit) > chunk + 2 * self._chunk:
                return _Assignment.WAIT_FOR_PREFIX
        return best if best is not None else deferred

    def _try_assign(self, request, token_budget, *, join_batch, wait_for_prefix=(), finish_only=False):
        cache = self.kv_cache_manager
        tiering = cache.tiering
        if tiering is not None and tiering.tier.error:
            raise RuntimeError("DDR work is quarantined") from tiering.tier.error
        if self._deferred_plan is not None and self._deferred_plan[0] is request:
            _, plan = self._deferred_plan
            self._deferred_plan = None
        elif not wait_for_prefix and not finish_only:
            plan = self._choose_placement(request, token_budget)
        else:
            plan = self._choose_placement(request, token_budget, wait_for_prefix=wait_for_prefix,
                                          finish_only=finish_only)
        if plan is _Assignment.WAIT_FOR_PREFIX:
            return plan
        if plan is None:
            return _Assignment.BLOCKED
        match, chunk, needs_load, _ = plan
        tables, hit, partition = match
        if join_batch and (needs_load or self._ready.get(partition)
                           or chunk > self._group_budget(partition, token_budget)):
            # The engine publishes the batch and resumes this pass synchronously
            # on the same thread. No cache progress can invalidate these tables.
            if self.waiting[0] is request:
                self._deferred_plan = request, plan
            return None
        request_id = request.request_id
        first = ScheduledRequest(request, chunk, True)

        def reserve_step(blocks):
            if hit:
                self._record_waiting_group_prefix(request, cache.claim_group_prefix_blocks(
                    request_id, blocks, hit, partition, load_tokens=request.num_prompt_tokens,
                ))
            elif self.config.enable_prefix_cache:
                self._record_waiting_group_prefix(request, ({}, 0, partition))
            else:
                request.cache_partition = partition
            if not self._try_allocate_request_blocks(request, chunk, scheduled=first):
                raise KVCacheCapacityError("Prefill first step no longer fits")
            self._prepared[request_id] = first

        try:
            if needs_load:
                tiering.start_restore(request_id, request.group_block_hashes, request.num_prompt_tokens,
                                      match, reserve_step=reserve_step, on_complete=self._restore_complete)
            else:
                if tiering is not None:
                    tiering.touch_prefix(tables)
                reserve_step(tables)
                self._mark_ready(request_id)
                self._hbm_fallback.discard(request_id)
        except KVCacheCapacityError:
            # A failed gap fill may have changed the head's candidate pages.
            self._deferred_plan = None
            self._release_waiting_prefix_blocks(request)
            return _Assignment.BLOCKED
        except BaseException:
            self._release_waiting_prefix_blocks(request)
            raise
        self._next_partition = (partition + 1) % cache.group_partition_count
        return _Assignment.ASSIGNED

    def _restore_complete(self, request_id, succeeded):
        if succeeded:
            self._mark_ready(request_id)
        else:
            self._hbm_fallback.add(request_id)
            self._blocked = None

    def _mark_ready(self, request_id):
        partition = self._prepared[request_id].request.cache_partition
        self._ready[partition].append(request_id)
        self._blocked = None

    def _free_request_blocks(self, request):
        request_id = request.request_id
        self._displaced.pop(request_id, None)
        self._progress.pop(request_id, None)
        self._jit_classified.discard(request_id)
        self._jit_enqueued_seq.pop(request_id, None)
        if request.status.is_finished:
            self._hbm_fallback.discard(request_id)
        step = self._prepared.pop(request_id, None)
        if step is not None:
            ready = self._ready.get(request.cache_partition)
            if ready and request_id in ready:
                ready.remove(request_id)
            self._release_scheduled_group_blocks(step)
        self._blocked = None
        super()._free_request_blocks(request)

    def _limit_scheduled_tokens(self, request, token_budget, *, computed=None, partition=None):
        if partition is None:
            partition = request.cache_partition if self.kv_cache_manager.has_groups else 0
        if partition is None:
            available = max((tokens for part, tokens in enumerate(self._remaining)
                             if self._can_admit_waiting_partition(part)), default=0)
        elif (self._rows[partition] <= 0
              or self._continuing.get(partition, request.request_id) != request.request_id):
            return 0
        else:
            available = self._remaining[partition]
        return super()._limit_scheduled_tokens(
            request, min(token_budget, available), computed=computed, partition=partition,
        )

    def _try_allocate_request_blocks(self, request, num_new_tokens, *, scheduled=None):
        partitions = None
        if self.kv_cache_manager.has_groups and request.cache_partition is None:
            partitions = [partition for partition, tokens in enumerate(self._remaining)
                          if tokens >= num_new_tokens and self._can_admit_waiting_partition(partition)]
        return super()._try_allocate_request_blocks(
            request, num_new_tokens, scheduled=scheduled, partitions=partitions,
        )

    def _on_scheduled(self, scheduled):
        self._blocked = None
        partition = scheduled.cache_partition if self.kv_cache_manager.has_groups else 0
        self._rows[partition] -= 1
        if scheduled.num_computed_tokens + scheduled.num_new_tokens < scheduled.request.num_prefill_tokens:
            self._continuing[partition] = scheduled.request.request_id
            self._remaining[partition] = 0
            if self._short_turns:
                req = scheduled.request
                if req.num_prefill_tokens - self._prefill_start(req, req.prefix_cache_hit_tokens) >= 65536:
                    chunks, turns = self._progress.get(req.request_id, (0, 0))
                    self._progress[req.request_id] = (chunks + 1, turns)
        else:
            self._continuing.pop(partition, None)
            self._remaining[partition] -= scheduled.num_new_tokens
            self._tails.add(scheduled.request.request_id)

    def _preempt_lowest_priority(self, *args):
        return None  # Backpressure must not evict a continuation to open another context.
