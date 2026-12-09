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
from itertools import chain, islice
from math import ceil

from pypto_serving.serving.memory.kv_cache import KVCacheCapacityError
from pypto_serving.serving.sched.scheduler import RequestStatus, ScheduledRequest, Scheduler


class PrefillScheduler(Scheduler):
    def __init__(self, *, config, kv_cache_manager, waiting_window=5):
        kv_cache_manager.dplb_role = "prefill"
        super().__init__(replace(config, stop_after_prefill=True), kv_cache_manager)
        self.held_with_inflight_chunk: set[str] = set()
        if type(waiting_window) is not int or waiting_window < 1:
            raise ValueError("Prefill waiting window must be a positive integer")
        self.waiting_window = waiting_window
        self._waiting_head = None
        self._lookahead = 0
        self._next_partition = 0
        self._blocked = None
        self._prepared = {}
        self._ready = defaultdict(deque)

    @property
    def num_waiting_reqs(self):
        return len(self.waiting) + len(self._prepared)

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
        self._chunk = self._single_prefill_dispatch_limit()
        for request in self.running:
            if (request.status == RequestStatus.RUNNING and request.is_prefill
                    and not request.prefill_complete and not request.terminal_prefill_in_flight):
                partition = request.cache_partition if cache.has_groups else 0
                self._continuing.setdefault(partition, request.request_id)
                if self._continuing[partition] == request.request_id and request.scheduling_held:
                    self._remaining[partition] = 0
        # A pending send can free pages even with no compute batch in flight.
        return super()._schedule(output, allow_reject_stalled=False)

    def _can_admit_waiting(self):
        return any(self._can_admit_waiting_partition(p) for p in range(len(self._remaining)))

    def _can_admit_waiting_partition(self, partition):
        return self._remaining[partition] > 0 and self._rows[partition] > 0 and partition not in self._continuing

    def _track_waiting_head(self, request):
        if request.request_id != self._waiting_head:
            self._waiting_head = request.request_id
            self._lookahead = self.waiting_window - 1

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
        if partition_token_budgets is not None:
            for partition, available in partition_token_budgets.items():
                self._remaining[partition] = min(self._remaining[partition], available)
        self._assign_waiting(output, token_budget)
        for partition in range(cache.group_partition_count):
            ready = self._ready.get(partition)
            while ready:
                step = self._prepared[ready[0]]
                if step.num_new_tokens > self._group_budget(partition, token_budget):
                    break
                del self._prepared[ready.popleft()]
                if self._add_prefill_to_batch(step, output):
                    token_budget -= step.num_new_tokens
        return output

    def _admission_state(self):
        cache = self.kv_cache_manager
        return (
            tuple(request.request_id for request in islice(self.waiting, self._lookahead + 1)),
            tuple(cache.group_admission_state(p) for p in range(cache.group_partition_count)),
            cache.tiering.tier.revision if cache.tiering is not None else 0,
        )

    def _assign_waiting(self, output, token_budget):
        while self.waiting and len(self.running) + len(self._prepared) < self.config.max_num_running_reqs:
            available = token_budget
            for partition, ready in self._ready.items():
                budget = self._group_budget(partition, available)
                rows = self._rows[partition]
                for request_id in islice(ready, rows):
                    step = self._prepared[request_id]
                    if step.num_new_tokens > budget:
                        break
                    available -= step.num_new_tokens
                    budget -= step.num_new_tokens
                    if step.request.num_computed_tokens + step.num_new_tokens < step.request.num_prefill_tokens:
                        break
            head = self.waiting[0]
            self._track_waiting_head(head)
            wait_for_prefix = self._busy_prefix_partition(output)
            admission_state = (self._admission_state(), wait_for_prefix)
            if self._blocked == admission_state:
                return
            if self._try_assign(head, available, wait_for_prefix=wait_for_prefix):
                self.waiting.popleft()
                continue
            for request in islice(self.waiting, 1, self._lookahead + 1):
                if self._try_assign(request, available, finish_only=wait_for_prefix is not None):
                    self.waiting.remove(request)
                    self._lookahead -= 1
                    break
            # An idle engine may poll repeatedly before any group progresses.
            self._blocked = (self._admission_state(), wait_for_prefix)
            return

    def _busy_prefix_partition(self, output):
        if not self.kv_cache_manager.enable_dplb or len(self._continuing) != 1:
            return None
        partition, blocker = next(iter(self._continuing.items()))
        active = self.requests[blocker]
        advance = sum(step.num_new_tokens for step in output.scheduled_requests if step.request is active)
        left = active.num_prefill_tokens - active.num_computed_tokens - advance
        if 0 < left <= self._chunk and (advance or blocker in self.held_with_inflight_chunk):
            return partition
        return None

    def _group_loads(self):
        cache = self.kv_cache_manager
        work = [0] * cache.group_partition_count
        headroom = [{} for _ in work]
        rolling = {group.name for group in cache.group_specs if group.sliding_window is not None}
        assigned = chain(self.running, (step.request for step in self._prepared.values()))
        for request in assigned:
            if not request.is_prefill or request.status.is_finished:
                continue
            partition = request.cache_partition
            work[partition] += ceil(request.num_new_tokens_needed / self._chunk)
            first = self._prepared.get(request.request_id)
            if first is not None and request.num_computed_tokens + first.num_new_tokens >= request.num_prefill_tokens:
                continue
            for name, target in cache.required_group_block_counts(request.num_prefill_tokens).items():
                # Prepared reads can share a rolling generation with a
                # continuation. Leave space to replace that generation.
                growth = target if name in rolling else target - len(request.allocated_group_block_ids.get(name, ()))
                headroom[partition][name] = max(headroom[partition].get(name, 0), growth)
        return work, headroom

    def _candidate(self, request, match, token_budget, full, headroom, *, occupied):
        tables, hit, partition = match
        cache = self.kv_cache_manager
        tiering = cache.tiering
        fresh, size, needs_load = tiering.restore_demand(tables, partition) if tiering is not None else (None, 0, False)
        start = self._prefill_start(request, hit)
        budget = 0 if needs_load or self._ready.get(partition) else self._group_budget(partition, token_budget)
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
                if group.sliding_window is not None:
                    margin[group.name] = max(margin[group.name], full[group.name])
        if not cache.can_place_group_prefix(
            partition, tables, hit, end, fresh, headroom=None if cache.enable_dplb and not occupied else margin,
        ):
            return None
        return match, chunk, needs_load, size

    def _choose_placement(self, request, token_budget, *, wait_for_prefix=None, finish_only=False,
                          observation=None):
        cache = self.kv_cache_manager
        tiering = cache.tiering
        boundary = request.group_checkpoint_boundary
        hashes = request.group_block_hashes
        boundaries = tiering.matching_checkpoint_boundaries(hashes, boundary) if (
            boundary and tiering is not None and tiering.tier.pages
        ) else None
        full = cache.required_group_block_counts(request.num_prefill_tokens)
        work, headroom = self._group_loads()
        best, best_score = None, None
        warm_wait = False
        partitions = [(self._next_partition + offset) % cache.group_partition_count
                      for offset in range(cache.group_partition_count)]
        if cache.enable_dplb:
            partitions = cache._rank_group_partitions(partitions, request.num_prompt_tokens)
        scores = {} if observation is not None else None
        for offset, partition in enumerate(partitions):
            match = ({}, 0, partition)
            if boundaries is not None:
                match = tiering.match_prefix(hashes, boundary, partition=partition, score=False,
                                             checkpoint_boundaries=boundaries)
            elif boundary:
                match = cache.select_group_prefix_blocks(hashes, max_cache_hit_tokens=boundary,
                                                        partition=partition)
            if not match[1]:
                match = {}, 0, partition
            candidate = self._candidate(request, match, token_budget, full, headroom[partition],
                                        occupied=bool(work[partition]))
            while cache.enable_dplb and candidate is None and match[1]:
                maximum = match[1] - cache.group_prefix_cache_alignment
                if boundaries is not None:
                    match = tiering.match_prefix(hashes, maximum, partition=partition, score=False,
                                                 checkpoint_boundaries=boundaries)
                else:
                    match = cache.select_group_prefix_blocks(hashes, max_cache_hit_tokens=maximum,
                                                            partition=partition)
                if match[1]:
                    candidate = self._candidate(request, match, token_budget, full, headroom[partition],
                                                occupied=bool(work[partition]))
            if candidate is None:
                candidate = self._candidate(request, ({}, 0, partition), token_budget, full, headroom[partition],
                                            occupied=bool(work[partition]))
            if candidate is None:
                continue
            (_, hit, _), _, needs_load, size = candidate
            runnable = candidate[1] <= self._group_budget(partition, token_budget) and not self._ready.get(partition)
            suffix = request.num_prefill_tokens - self._prefill_start(request, hit)
            if not runnable and not needs_load:
                if observation is not None:
                    row = observation["groups"][partition]
                    row["exclusion_reasons"].append("scheduler_partition_limit")
                    row["feasible"] = False
                if partition == wait_for_prefix and hit and suffix <= self._chunk:
                    warm_wait = True
                continue
            if finish_only and (not runnable or needs_load or candidate[1] < suffix):
                continue
            # LOAD can run while earlier chunks execute. At this scale one
            # compute round is about 700 ms and copy throughput is 6.6 GB/s.
            copy = (max(1, size / 4.62e9) + tiering.restore_queue_rounds(partition)) if needs_load else 0
            chunks = ceil((request.num_prefill_tokens - self._prefill_start(request, hit)) / self._chunk)
            score = (max(work[partition], copy) + chunks, -hit, size, offset)
            if scores is not None:
                scores[partition] = score
                observation["groups"][partition].update(prefix_hit_tokens=hit, restore_bytes=size)
            if best_score is None or score < best_score:
                best, best_score = candidate, score
        if warm_wait and best is not None:
            (_, hit, _), chunk, _, _ = best
            if request.num_prefill_tokens - self._prefill_start(request, hit) > chunk + 2 * self._chunk:
                return None
        if observation is not None:
            observation.update(scores=scores, candidates=sorted(scores), ranked=sorted(scores, key=scores.__getitem__),
                               score_order="ascending_lexicographic", reason="pd_prefill_estimated_rounds")
        return best

    def _try_assign(self, request, token_budget, *, wait_for_prefix=None, finish_only=False):
        cache = self.kv_cache_manager
        tiering = cache.tiering
        if tiering is not None and tiering.tier.error:
            raise RuntimeError("DDR work is quarantined") from tiering.tier.error
        observation = cache._dfx_prefix_observation(
            request.group_checkpoint_boundary or 0, request.num_prompt_tokens, None, None,
        )
        if wait_for_prefix is None and not finish_only and observation is None:
            plan = self._choose_placement(request, token_budget)
        else:
            plan = self._choose_placement(request, token_budget, wait_for_prefix=wait_for_prefix,
                                          finish_only=finish_only, observation=observation)
        if plan is None:
            return False
        match, chunk, needs_load, _ = plan
        tables, hit, partition = match
        request_id = request.request_id
        first = ScheduledRequest(request, chunk, True)
        if observation is not None:
            observation.update(cache.dplb_dfx.begin_decision(request_id), selected_group=partition,
                               hit_tokens=hit, allocation_tokens=self._prefill_start(request, hit) + chunk,
                               feasibility_scope="prefill_step")

        def reserve_step(blocks):
            if hit:
                self._record_waiting_group_prefix(request, cache.claim_group_prefix_blocks(
                    request_id, blocks, hit, partition, load_tokens=request.num_prompt_tokens,
                    observation=observation,
                ))
            elif self.config.enable_prefix_cache:
                self._record_waiting_group_prefix(request, ({}, 0, partition))
            else:
                request.cache_partition = partition
            if not self._try_allocate_request_blocks(request, chunk, scheduled=first,
                                                     placement_observation=observation if not hit else None):
                raise KVCacheCapacityError("Prefill first step no longer fits")
            self._prepared[request_id] = first

        try:
            if needs_load:
                tiering.start_restore(request_id, request.group_block_hashes, request.num_prompt_tokens,
                                      match, reserve_step=reserve_step, on_ready=self._mark_ready,
                                      observation=observation)
            else:
                if tiering is not None:
                    tiering.touch_prefix(tables)
                reserve_step(tables)
                self._mark_ready(request_id)
        except KVCacheCapacityError:
            self._release_waiting_prefix_blocks(request)
            return False
        except BaseException:
            self._release_waiting_prefix_blocks(request)
            raise
        self._next_partition = (partition + 1) % cache.group_partition_count
        return True

    def _mark_ready(self, request_id):
        partition = self._prepared[request_id].request.cache_partition
        self._ready[partition].append(request_id)
        self._blocked = None

    def _free_request_blocks(self, request, *, reason=None):
        request_id = request.request_id
        step = self._prepared.pop(request_id, None)
        if step is not None:
            ready = self._ready.get(request.cache_partition)
            if ready and request_id in ready:
                ready.remove(request_id)
            self._release_scheduled_group_blocks(step)
        self._blocked = None
        super()._free_request_blocks(request, reason=reason)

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

    def _try_allocate_request_blocks(self, request, num_new_tokens, *, scheduled=None, placement_observation=None):
        partitions = None
        if self.kv_cache_manager.has_groups and request.cache_partition is None:
            partitions = [partition for partition, tokens in enumerate(self._remaining)
                          if tokens >= num_new_tokens and self._can_admit_waiting_partition(partition)]
        return super()._try_allocate_request_blocks(
            request, num_new_tokens, scheduled=scheduled, partitions=partitions,
            placement_observation=placement_observation,
        )

    def _on_scheduled(self, scheduled):
        self._blocked = None
        partition = scheduled.cache_partition if self.kv_cache_manager.has_groups else 0
        self._rows[partition] -= 1
        if scheduled.num_computed_tokens + scheduled.num_new_tokens < scheduled.request.num_prefill_tokens:
            self._continuing[partition] = scheduled.request.request_id
            self._remaining[partition] = 0
        else:
            self._continuing.pop(partition, None)
            self._remaining[partition] -= scheduled.num_new_tokens

    def _preempt_lowest_priority(self, *args):
        return None  # Backpressure must not evict a continuation to open another context.
