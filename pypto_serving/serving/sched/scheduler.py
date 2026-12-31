# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Literal

from pypto_serving.config.types import KVCacheGroupSpec
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.memory.kv_cache import GroupBlockSnapshot, KVCacheCapacityError, KvCacheManager
from pypto_serving.tools.profile import profile_span

logger = logging.getLogger(__name__)


class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED_EOS = auto()
    FINISHED_LENGTH = auto()
    FINISHED_STOP = auto()
    FINISHED_ABORTED = auto()
    FINISHED_PREFILL = auto()

    @property
    def is_finished(self) -> bool:
        return self in _FINISHED_STATUSES


_FINISHED_STATUSES = frozenset((
    RequestStatus.FINISHED_EOS,
    RequestStatus.FINISHED_LENGTH,
    RequestStatus.FINISHED_STOP,
    RequestStatus.FINISHED_ABORTED,
    RequestStatus.FINISHED_PREFILL,
))


@dataclass
class SchedulerConfig:
    max_num_running_reqs: int = 32
    max_num_scheduled_tokens: int = 4096
    max_num_scheduled_tokens_per_partition: int | None = None
    long_prefill_token_threshold: int = 2048
    max_prefill_tokens_per_request: int | None = None
    prefill_chunk_alignment: int = 1
    prefill_chunk_size_choices: tuple[int, ...] = ()
    preserve_prefill_chunks: bool = False
    max_seq_len: int = 4096
    # Feature flags
    enable_prefix_cache: bool = True
    enable_chunk_prefill: bool = True
    num_speculative_tokens: int = 0
    supports_stochastic_speculation: bool = False
    supports_chunked_prefill_with_speculation: bool = True
    speculative_prefix_cache_replay_tokens: int = 0
    prefix_cache_replay_before_hit: bool = False
    prefix_cache_retention_interval: int = 8192
    prefix_cache_affinity_max_wait_steps: int = 256
    requires_homogeneous_prefill_decode: bool = False
    grouped_decode_burst: int = 1
    grouped_prefill_burst: int = 1
    # Async (pipelined) scheduling: schedule step N+1 before step N's sampled
    # token returns, advancing request state optimistically via placeholders.
    async_scheduling: bool = False
    # Prefill-only execution retains cache until explicitly finished.
    stop_after_prefill: bool = False
    max_decode_requests_per_partition: int | None = None
    decode_scheduling_policy: Literal["round_robin", "fifo"] = "round_robin"

    def __post_init__(self) -> None:
        limit = self.max_decode_requests_per_partition
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_decode_requests_per_partition must be a positive integer")
        if self.decode_scheduling_policy not in ("round_robin", "fifo"):
            raise ValueError(
                "decode_scheduling_policy must be 'round_robin' or 'fifo', "
                f"got {self.decode_scheduling_policy!r}"
            )
        interval = self.prefix_cache_retention_interval
        if type(interval) is not int or interval < 0:
            raise ValueError("prefix_cache_retention_interval must be a nonnegative integer")
        if (
            not isinstance(self.speculative_prefix_cache_replay_tokens, int)
            or isinstance(self.speculative_prefix_cache_replay_tokens, bool)
        ):
            raise ValueError("speculative_prefix_cache_replay_tokens must be a non-boolean integer")
        if self.num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be non-negative")
        if self.speculative_prefix_cache_replay_tokens < 0:
            raise ValueError("speculative_prefix_cache_replay_tokens must be non-negative")
        if self.num_speculative_tokens + 1 > self.max_num_scheduled_tokens:
            raise ValueError(
                "max_num_scheduled_tokens must fit one decode token plus "
                "num_speculative_tokens"
            )
        if self.max_num_scheduled_tokens_per_partition is not None:
            per_part = self.max_num_scheduled_tokens_per_partition
            if not isinstance(per_part, int) or isinstance(per_part, bool) or per_part <= 0:
                raise ValueError(
                    "max_num_scheduled_tokens_per_partition must be a positive integer"
                )
            if self.num_speculative_tokens + 1 > per_part:
                raise ValueError(
                    "max_num_scheduled_tokens_per_partition must fit one decode token "
                    "plus num_speculative_tokens"
                )
        if (
            self.max_prefill_tokens_per_request is not None
            and self.max_prefill_tokens_per_request <= 0
        ):
            raise ValueError("max_prefill_tokens_per_request must be positive when specified")
        valid_prefill_chunk_size = (
            isinstance(self.long_prefill_token_threshold, int)
            and not isinstance(self.long_prefill_token_threshold, bool)
            and self.long_prefill_token_threshold in self.prefill_chunk_size_choices
        )
        if self.prefill_chunk_size_choices and not valid_prefill_chunk_size:
            choices = ", ".join(str(size) for size in self.prefill_chunk_size_choices)
            raise ValueError(
                f"long_prefill_token_threshold must be one of ({choices}), "
                f"got {self.long_prefill_token_threshold}"
            )
        alignment = self.prefill_chunk_alignment
        if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
            raise ValueError("prefill_chunk_alignment must be a positive non-boolean integer")
        wait_steps = self.prefix_cache_affinity_max_wait_steps
        if type(wait_steps) is not int or wait_steps < 0:
            raise ValueError("prefix_cache_affinity_max_wait_steps must be a non-negative integer")
        if type(self.grouped_decode_burst) is not int or self.grouped_decode_burst <= 0:
            raise ValueError("grouped_decode_burst must be a positive integer")
        if type(self.grouped_prefill_burst) is not int or self.grouped_prefill_burst <= 0:
            raise ValueError("grouped_prefill_burst must be a positive integer")

    def validate_cache_groups(self, groups: Sequence[KVCacheGroupSpec]) -> None:
        """Require enough replay to rebuild non-EAGLE rolling history."""
        if self.enable_prefix_cache and any(g.is_checkpoint_state for g in groups):
            alignment = math.lcm(*(g.spec.token_capacity for g in groups))
            if self.prefix_cache_retention_interval % alignment:
                raise ValueError(f"prefix_cache_retention_interval must be a multiple of {alignment}")
        if (
            not groups
            or not self.enable_prefix_cache
            or self.num_speculative_tokens <= 0
            or any(group.is_eagle_group for group in groups)
        ):
            return
        minimum_replay = max(1, *(group.sliding_window or 0 for group in groups))
        if self.speculative_prefix_cache_replay_tokens < minimum_replay:
            raise ValueError(
                "Grouped speculative/MTP prefix caching requires an EAGLE cache group "
                f"or speculative_prefix_cache_replay_tokens >= {minimum_replay} "
                "to rebuild the full rolling window"
            )


@dataclass
class Request:
    request_id: str
    prompt_token_ids: list[int]
    max_new_tokens: int
    min_tokens: int = 0
    arrival_time: float = field(default_factory=time.time)
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    stop_strings: tuple[str, ...] = ()
    eos_token_id: int | None = None
    eos_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int | None = None
    constraint_spec: ConstraintSpec | None = None
    cached_block_ids: list[int] = field(default_factory=list)
    allocated_block_ids: list[int] = field(default_factory=list)
    allocated_group_block_ids: dict[str, list[int]] = field(default_factory=dict)
    cache_partition: int | None = None
    block_hashes: list[bytes] = field(default_factory=list)
    group_block_hashes: dict[str, list[bytes]] = field(default_factory=dict)
    num_blocks_cached: int = 0  # Track how many blocks have been published to prefix cache
    num_group_blocks_cached: dict[str, int] = field(default_factory=dict)
    prompt_group_blocks_all_cached: bool = field(default=False, init=False, repr=False, compare=False)
    # Fixed from the complete prompt, not the latest confirmed/in-flight chunk.
    # Externally populated requests keep their allocator-owned checkpoint policy.
    group_checkpoint_boundary: int | None = None
    group_shared_prefix_boundary: int = 0
    prefix_cache_hit_tokens: int = 0
    # Earliest valid KV position after a model skips the beginning of a
    # prefill chunk. Keep this across decode so partial pages stay unpublished.
    group_cache_valid_from: dict[str, int] = field(default_factory=dict)
    prefix_cache_metrics_recorded: bool = False
    # Async scheduling: tokens scheduled optimistically but not yet sampled.
    # Stands in for output tokens still in flight so the next schedule() advances
    # correctly; decremented as real tokens are applied in update_from_output.
    num_output_placeholders: int = 0
    # Async scheduling must not turn a terminal prefill into a decode wave until
    # the worker has initialized request-local decode state and confirmed the
    # prefill result.  This is a per-request barrier, so unrelated ready requests
    # can continue to use the depth-2 pipeline.
    terminal_prefill_in_flight: bool = False
    prefill_complete: bool = False
    scheduling_held: bool = False
    cache_reservation_id: str = ""
    requires_initial_step: bool = False
    num_replay_tokens: int = 0
    single_prefill_prefix_retried: bool = field(default=False, init=False, repr=False, compare=False)
    prefix_cache_wait_steps: int = field(default=0, init=False, repr=False, compare=False)
    prefix_cache_wait_partition: int | None = field(default=None, init=False, repr=False, compare=False)
    prefix_cache_wait_hit_tokens: int = field(default=0, init=False, repr=False, compare=False)
    prefix_cache_wait_revision: int | None = field(default=None, init=False, repr=False, compare=False)
    prefix_cache_wait_blocks: dict | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_prefill_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_replay_tokens

    @property
    def prefill_token_ids(self) -> list[int]:
        if self.num_replay_tokens:
            return self.prompt_token_ids + self.output_token_ids[:self.num_replay_tokens]
        return self.prompt_token_ids

    def prefill_token_slice(self, start: int, stop: int) -> list[int]:
        """Return ``prefill_token_ids[start:stop]`` without concatenating the full prompt."""
        if not self.num_replay_tokens:
            return list(self.prompt_token_ids[start:stop])
        prompt_len = len(self.prompt_token_ids)
        if stop <= prompt_len:
            return list(self.prompt_token_ids[start:stop])
        replay_end = min(stop - prompt_len, self.num_replay_tokens)
        if start >= prompt_len:
            return list(self.output_token_ids[start - prompt_len : replay_end])
        return list(self.prompt_token_ids[start:]) + list(self.output_token_ids[:replay_end])

    @property
    def num_tokens(self) -> int:
        # Placeholders count as (not-yet-materialised) output tokens so that
        # num_new_tokens_needed and is_prefill stay consistent when the next step
        # is scheduled before the in-flight token has been appended.
        return self.num_prompt_tokens + len(self.output_token_ids) + self.num_output_placeholders

    @property
    def num_new_tokens_needed(self) -> int:
        return self.num_tokens - self.num_computed_tokens

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.num_prefill_tokens

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids


@dataclass
class ScheduledRequest:
    request: Request
    num_new_tokens: int
    is_prefill: bool
    num_computed_tokens: int = 0
    block_ids: list[int] = field(default_factory=list)
    block_ids_by_group: dict[str, list[int]] = field(default_factory=dict)
    cache_partition: int | None = None
    resumed_from_preemption: bool = False
    group_block_snapshot: GroupBlockSnapshot | None = field(default=None, repr=False, compare=False)
    read_block_ids_by_group: dict[str, dict[int, int]] = field(default_factory=dict)
    group_read_snapshot: GroupBlockSnapshot | None = field(default=None, repr=False, compare=False)
    checkpoint_plan: object | None = field(default=None, repr=False, compare=False)


@dataclass
class SchedulerOutput:
    scheduled_requests: list[ScheduledRequest] = field(default_factory=list)
    preempted_requests: list[Request] = field(default_factory=list)
    rejected_requests: dict[str, str] = field(default_factory=dict)
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    prefix_cache_queries: int = 0
    prefix_cache_hits: int = 0
    prefix_cache_query_tokens: int = 0

    @property
    def is_empty(self) -> bool:
        return len(self.scheduled_requests) == 0


@dataclass
class RequestOutput:
    request_id: str
    new_token_id: int | None = None
    finished: bool = False
    finish_reason: str = ""
    num_output_tokens: int | None = None
    prefill_finished: bool = False


class Scheduler:
    """Continuous batching scheduler with chunked prefill and preemption."""

    def __init__(self, config: SchedulerConfig, kv_cache_manager: KvCacheManager) -> None:
        self.config = config
        self.kv_cache_manager = kv_cache_manager
        self.config.validate_cache_groups(self.kv_cache_manager.group_specs)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.requests: dict[str, Request] = {}
        # Kernels with a homogeneous P/D contract keep each external dispatch
        # in one phase. Rotate the preferred phase so a long
        # chunked prefill cannot starve already-ready decode work (and vice
        # versa). Decode goes first when both kinds of work initially coexist.
        self._next_grouped_cache_phase = "decode"
        self._grouped_cache_phase_streak = 0
        self._grouped_decode_burst = self._resolve_positive_env_int(
            "PYPTO_SERVING_GROUPED_DECODE_BURST", self.config.grouped_decode_burst,
        )
        self._grouped_prefill_burst = self._resolve_positive_env_int(
            "PYPTO_SERVING_GROUPED_PREFILL_BURST", self.config.grouped_prefill_burst,
        )
        self._prefix_affinity_max_wait = self._resolve_nonneg_env_int(
            "PYPTO_SERVING_PREFIX_AFFINITY_MAX_WAIT",
            self.config.prefix_cache_affinity_max_wait_steps,
            config_default=SchedulerConfig.prefix_cache_affinity_max_wait_steps,
        )

    @staticmethod
    def _resolve_positive_env_int(env_name: str, default: int) -> int:
        if default != 1:
            return default
        raw = os.environ.get(env_name)
        if not raw:
            return default
        try:
            val = int(raw)
        except ValueError:
            return default
        return val if val > 0 else default

    @staticmethod
    def _resolve_nonneg_env_int(env_name: str, default: int, *, config_default: int | None = None) -> int:
        if config_default is not None and default != config_default:
            return default
        raw = os.environ.get(env_name)
        if raw is None or raw == "":
            return default
        try:
            val = int(raw)
        except ValueError:
            return default
        return val if val >= 0 else default

    def add_request(self, request: Request) -> None:
        prompt_len = len(request.prompt_token_ids)
        max_seq_len = self.config.max_seq_len
        if prompt_len > max_seq_len:
            # vLLM-style: reject rather than silently truncate. A prompt that
            # cannot fit max_seq_len can never be served, so failing loudly is
            # safer than silently dropping the tail of the prompt.
            raise ValueError(
                f"Request {request.request_id} prompt length {prompt_len} "
                f"exceeds max_seq_len {max_seq_len}; request rejected."
            )
        # Cap generation so prompt + generated tokens never exceed max_seq_len
        # (vLLM-style: effective max_tokens = max_seq_len - prompt_len). This
        # keeps every request within the KV-cache capacity budgeted per request
        # and avoids overflow-driven preemption.
        remaining = max_seq_len - prompt_len
        if remaining <= 0:
            raise ValueError(
                f"Request {request.request_id} prompt length {prompt_len} "
                f"leaves no room for generation within max_seq_len {max_seq_len}; "
                f"request rejected."
            )
        if request.max_new_tokens > remaining:
            logger.warning(
                "Request %s: capping max_new_tokens %d -> %d to fit max_seq_len %d "
                "(prompt_len=%d).",
                request.request_id, request.max_new_tokens, remaining,
                max_seq_len, prompt_len,
            )
            request.max_new_tokens = remaining
        if request.min_tokens > request.max_new_tokens:
            raise ValueError(
                f"Request {request.request_id} min_tokens {request.min_tokens} exceeds "
                f"available generation tokens {request.max_new_tokens}"
            )
        if not self.config.enable_prefix_cache:
            rejection = self._single_prefill_rejection(request)
            if rejection is not None:
                raise ValueError(rejection)
        if self.config.enable_prefix_cache:
            if self.kv_cache_manager.has_groups:
                request.group_checkpoint_boundary = self.kv_cache_manager.group_prefix_cache_boundary(
                    request.num_prompt_tokens,
                    replay_tokens=self.config.speculative_prefix_cache_replay_tokens,
                )
                if not request.group_block_hashes:
                    request.group_block_hashes = self.kv_cache_manager.compute_group_block_hashes(
                        request.prompt_token_ids
                    )
            elif not request.block_hashes:
                request.block_hashes = self.kv_cache_manager.compute_block_hashes(
                    request.prompt_token_ids
                )
        request.status = RequestStatus.WAITING
        self.waiting.append(request)
        self.requests[request.request_id] = request

    def admit_prefilled(
        self,
        *,
        reservation_id: str,
        request_id: str,
        prompt_token_ids: list[int],
        first_token: int,
        max_new_tokens: int,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        seed: int | None = None,
        stop_strings: tuple[str, ...] = (),
        eos_token_id: int | None = None,
        constraint_spec: ConstraintSpec | None = None,
    ) -> tuple[Request, RequestOutput]:
        """Admit an externally populated cache lease without replaying Prefill."""
        if request_id in self.requests:
            raise ValueError(f"request {request_id!r} already exists in the scheduler")
        reservation = self.kv_cache_manager.group_cache_reservation(reservation_id)
        if reservation is None or reservation.request_id != request_id:
            raise ValueError("Decode adoption does not match the cache reservation")
        if len(prompt_token_ids) + max_new_tokens > reservation.token_capacity:
            raise ValueError("Decode request exceeds its cache reservation capacity")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not 0 <= min_tokens <= max_new_tokens:
            raise ValueError("min_tokens must be within the generation limit")
        reservation = self.kv_cache_manager.adopt_group_cache(reservation_id)
        request = Request(
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            min_tokens=min_tokens,
            ignore_eos=ignore_eos,
            status=RequestStatus.RUNNING,
            num_computed_tokens=len(prompt_token_ids),
            output_token_ids=[int(first_token)],
            stop_strings=tuple(stop_strings),
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            constraint_spec=constraint_spec,
            allocated_group_block_ids={
                name: list(block_ids)
                for name, block_ids in reservation.block_ids_by_group.items()
            },
            cache_partition=reservation.partition,
            cache_reservation_id=reservation_id,
            requires_initial_step=True,
            group_block_hashes={
                name: list(reservation.prefix_block_hashes.get(name, ()))
                for name in self.kv_cache_manager.group_names
            },
            num_group_blocks_cached=dict(reservation.published_block_counts),
        )
        self.requests[request_id] = request
        self.running.append(request)
        output = RequestOutput(request_id=request_id, new_token_id=int(first_token), num_output_tokens=1)
        finish = self._check_finish(request)
        if finish is not None:
            request.status = finish
            output.finished = True
            output.finish_reason = finish.name
            self._free_request_blocks(request)
            self.running.remove(request)
            self.requests.pop(request_id, None)
        return request, output

    def finish_prefilled_request(self, request_id: str) -> None:
        """Finish a Prefill-only request and release its retained resources."""
        request = self.requests.get(request_id)
        if request is None or not request.prefill_complete:
            raise ValueError("request has not completed Prefill")
        request.prefill_complete = False
        request.scheduling_held = False
        request.status = RequestStatus.FINISHED_PREFILL
        self._free_request_blocks(request)
        self.running = [item for item in self.running if item.request_id != request_id]
        self.requests.pop(request_id, None)

    def hold_request(self, request_id: str) -> None:
        request = self.requests.get(request_id)
        if request is None or request.status.is_finished:
            raise ValueError("cannot hold an absent or finished request")
        if request.scheduling_held:
            raise RuntimeError("request is already held")
        request.scheduling_held = True

    def resume_request(self, request_id: str) -> None:
        request = self.requests.get(request_id)
        if request is None or not request.scheduling_held:
            raise ValueError("request is not held")
        if request.prefill_complete:
            raise RuntimeError("completed Prefill must be explicitly finished")
        request.scheduling_held = False

    def abort_request(self, request_id: str) -> None:
        request = self.requests.get(request_id)
        if request is None:
            return
        if self.kv_cache_manager.tiering is not None:
            self.kv_cache_manager.tiering.cancel(request_id)
        request.status = RequestStatus.FINISHED_ABORTED
        self._free_request_blocks(request)
        self.running = [r for r in self.running if r.request_id != request_id]
        self.waiting = deque(r for r in self.waiting if r.request_id != request_id)
        del self.requests[request_id]

    def finish_request(self, request_id: str, status: RequestStatus) -> None:
        """Mark a request finished, releasing resources only on the first finish."""
        request = self.requests.get(request_id)
        if request is None:
            return
        was_finished = request.status.is_finished
        request.status = status
        if was_finished:
            return
        if self.kv_cache_manager.tiering is not None:
            self.kv_cache_manager.tiering.cancel(request_id)
        self._free_request_blocks(request)
        self.running = [r for r in self.running if r.request_id != request_id]
        self.waiting = deque(r for r in self.waiting if r.request_id != request_id)
        self.requests.pop(request_id, None)
        # Release large per-request prompt token/hash buffers promptly on completion.
        request.group_block_hashes.clear()
        request.block_hashes.clear()

    @property
    def num_waiting_reqs(self) -> int:
        return len(self.waiting)

    def has_work(self) -> bool:
        return bool(self.running or self.num_waiting_reqs)

    def schedule(self, *, allow_reject_stalled: bool = True) -> SchedulerOutput:
        output = SchedulerOutput()
        try:
            return self._schedule(output, allow_reject_stalled=allow_reject_stalled)
        except BaseException:
            for scheduled in output.scheduled_requests:
                self._release_scheduled_group_blocks(scheduled)
            raise

    def _schedule(
        self,
        output: SchedulerOutput,
        *,
        allow_reject_stalled: bool,
        _allow_prefill_fallback: bool = True,
    ) -> SchedulerOutput:
        token_budget = self.config.max_num_scheduled_tokens
        partition_token_budgets: dict[int, int] | None = None
        if (
            self.config.max_num_scheduled_tokens_per_partition is not None
            and self.kv_cache_manager.has_groups
        ):
            partition_token_budgets = {
                partition: self.config.max_num_scheduled_tokens_per_partition
                for partition in range(self.kv_cache_manager.group_partition_count)
            }
        grouped_phase = self._grouped_cache_phase()
        width = self.config.max_decode_requests_per_partition
        remaining = [width] * self.kv_cache_manager.group_partition_count if width is not None else None
        rotate_decode = remaining is not None and self.config.decode_scheduling_policy == "round_robin"

        # Phase 1: schedule RUNNING requests (decode or resumed prefill)
        scheduled_req_ids: set[str] = set()
        num_scheduled_tokens: dict[str, int] = {}
        running_to_keep: list[Request] = []
        stalled_non_recomputable: list[tuple[Request, str]] = []
        for request in self.running:
            # A request later in this snapshot may have been preempted while
            # scheduling an earlier request. Do not schedule it again from the
            # stale iteration snapshot.
            if request.status is RequestStatus.PREEMPTED:
                continue
            if request.terminal_prefill_in_flight:
                running_to_keep.append(request)
                continue
            if request.prefill_complete:
                running_to_keep.append(request)
                continue
            if request.scheduling_held:
                running_to_keep.append(request)
                continue
            if self._is_tail_held(request):
                running_to_keep.append(request)
                continue
            if grouped_phase is not None and request.is_prefill != (grouped_phase == "prefill"):
                running_to_keep.append(request)
                continue
            num_new = request.num_new_tokens_needed
            if num_new <= 0:
                running_to_keep.append(request)
                continue

            if remaining is not None and not request.is_prefill:
                decode_part = request.cache_partition if request.cache_partition is not None else 0
                if not remaining[decode_part]:
                    running_to_keep.append(request)
                    continue
            effective_budget = token_budget
            if partition_token_budgets is not None and request.cache_partition is not None:
                effective_budget = min(
                    effective_budget,
                    partition_token_budgets.get(request.cache_partition, 0),
                )
            num_new = self._limit_scheduled_tokens(request, effective_budget)

            if num_new <= 0:
                running_to_keep.append(request)
                continue

            is_prefill = request.is_prefill
            scheduled = ScheduledRequest(request, num_new, is_prefill,
                                         num_computed_tokens=request.num_computed_tokens)
            scheduled_tokens = num_new + self._speculative_tokens_for(request, scheduled)
            if scheduled_tokens > effective_budget:
                running_to_keep.append(request)
                continue
            if not self._try_allocate_request_blocks(request, scheduled_tokens, scheduled=scheduled):
                preempted = self._preempt_lowest_priority(
                    request, scheduled_req_ids, num_scheduled_tokens, output
                )
                if preempted is None:
                    reason = self._recompute_rejection(request)
                    if reason is not None:
                        stalled_non_recomputable.append((request, reason))
                    running_to_keep.append(request)
                    continue
                returned_tokens = preempted.get("returned_tokens", 0)
                token_budget += returned_tokens
                returned_partition = preempted.get("returned_partition")
                if partition_token_budgets is not None and returned_partition in partition_token_budgets:
                    partition_token_budgets[returned_partition] += returned_tokens
                if remaining is not None and preempted["returned_decode_slot"]:
                    returned_decode_part = returned_partition if returned_partition is not None else 0
                    remaining[returned_decode_part] += 1
                output.preempted_requests.append(preempted["request"])
                if not self._try_allocate_request_blocks(request, scheduled_tokens, scheduled=scheduled):
                    running_to_keep.append(request)
                    continue

            if is_prefill and not self._prepare_checkpoint(scheduled, num_new, output):
                continue
            if request.cached_block_ids or request.allocated_block_ids:
                scheduled.block_ids = request.cached_block_ids + request.allocated_block_ids
            else:
                scheduled.block_ids = []
            scheduled.block_ids_by_group = dict(request.allocated_group_block_ids)
            scheduled.cache_partition = request.cache_partition
            output.scheduled_requests.append(scheduled)
            self._on_scheduled(scheduled)
            scheduled_req_ids.add(request.request_id)
            num_scheduled_tokens[request.request_id] = scheduled_tokens
            if is_prefill:
                output.num_prefill_tokens += num_new
            else:
                output.num_decode_tokens += scheduled_tokens
            token_budget -= scheduled_tokens
            if partition_token_budgets is not None and request.cache_partition is not None:
                partition_token_budgets[request.cache_partition] -= scheduled_tokens
            if remaining is not None and not is_prefill:
                decode_part = request.cache_partition if request.cache_partition is not None else 0
                remaining[decode_part] -= 1
                if not rotate_decode:
                    running_to_keep.append(request)
            else:
                running_to_keep.append(request)

        # Rotate only dispatched requests in round_robin mode; fifo mode keeps
        # the oldest active requests pinned every step for low TPOT.
        if rotate_decode:
            running_to_keep.extend(s.request for s in output.scheduled_requests if not s.is_prefill)
        # Victims that appeared earlier in the iteration may already be in
        # running_to_keep. They now live in the waiting queue and must not be
        # retained in both queues.
        self.running = [
            request
            for request in running_to_keep
            if request.status is not RequestStatus.PREEMPTED
        ]
        if (
            allow_reject_stalled
            and stalled_non_recomputable
            and not output.scheduled_requests
            and not any(
                request.num_output_placeholders or request.terminal_prefill_in_flight
                for request in self.running
            )
        ):
            # No running request can free a block or produce an in-flight result.
            # Requests whose state or complete context cannot be reconstructed
            # by local recompute must be rejected rather than spin forever.
            victim, reason = stalled_non_recomputable[-1]
            self.abort_request(victim.request_id)
            output.rejected_requests[victim.request_id] = (
                f"Request {victim.request_id} cannot allocate KV blocks; {reason}"
            )

        # Keep grouped-cache commands single-phase. Prefill may run in the next
        # scheduler step, after the round-robin selector rotates away from decode.
        if grouped_phase == "decode":
            return output
        output = self._schedule_waiting(
            output, token_budget, partition_token_budgets=partition_token_budgets,
        )
        if (
            _allow_prefill_fallback
            and grouped_phase == "prefill"
            and not output.scheduled_requests
            and not output.rejected_requests
            and self._has_runnable_decode()
        ):
            self._grouped_cache_phase_streak = 0
            self._next_grouped_cache_phase = "decode"
            return self._schedule(
                output,
                allow_reject_stalled=allow_reject_stalled,
                _allow_prefill_fallback=False,
            )
        return output

    def _schedule_waiting(
        self,
        output: SchedulerOutput,
        token_budget: int,
        *,
        partition_token_budgets: dict[int, int] | None = None,
    ) -> SchedulerOutput:
        # Phase 2: schedule WAITING requests (new prefill)
        preempted_this_step = {
            request.request_id for request in output.preempted_requests
        }
        remaining_waiting: deque[Request] = deque()
        while self.waiting and token_budget > 0 and self._can_admit_waiting():
            if len(self.running) >= self.config.max_num_running_reqs:
                break
            if not self._can_scan_waiting(remaining_waiting):
                break
            request = self.waiting.popleft()
            # Keep a victim PREEMPTED until any older in-flight result has
            # drained. Re-admitting it in this same schedule() call would make
            # that stale result indistinguishable from output for the restarted
            # request under the depth-2 async pipeline.
            if request.request_id in preempted_this_step:
                remaining_waiting.append(request)
                continue

            best_prefix_computed = 0
            # Prefix cache lookup
            if self.kv_cache_manager.has_groups:
                if self._try_fast_defer_waiting_prefix(request, token_budget, partition_token_budgets):
                    remaining_waiting.append(request)
                    continue
                ready, best_prefix_computed = self._prepare_waiting_group(
                    request, token_budget, partition_token_budgets,
                )
                if not ready:
                    remaining_waiting.append(request)
                    continue
            elif self.config.enable_prefix_cache:
                cached_blocks = self.kv_cache_manager.get_computed_blocks(request.prompt_token_ids)
                if cached_blocks:
                    request.cached_block_ids = [b.block_id for b in cached_blocks]
                    request.num_computed_tokens = len(cached_blocks) * self.kv_cache_manager.block_size
                    request.num_blocks_cached = len(cached_blocks)

            grouped_prefix_hit = (
                self.kv_cache_manager.has_groups and request.prefix_cache_hit_tokens > 0
            )

            rejection = self._single_prefill_rejection(request)
            if rejection is not None:
                self._release_waiting_prefix_blocks(request)
                if (
                    not request.single_prefill_prefix_retried
                    and best_prefix_computed
                    and self._single_prefill_rejection(request, computed_tokens=best_prefix_computed) is None
                ):
                    request.single_prefill_prefix_retried = True
                    remaining_waiting.append(request)
                    continue
                request.status = RequestStatus.FINISHED_ABORTED
                self.requests.pop(request.request_id, None)
                output.rejected_requests[request.request_id] = rejection
                continue

            # A full hit still replays one token, subject to the same batch
            # limits as a cold request; it must not bypass a blocked partition.
            if request.num_computed_tokens >= request.num_prompt_tokens:
                request.num_computed_tokens = max(0, request.num_prompt_tokens - 1)

            def _select_cold_partition() -> tuple[int | None, int]:
                if partition_token_budgets is None:
                    return None, self._limit_scheduled_tokens(request, token_budget)
                candidates: dict[int, int] = {}
                for part, part_budget in partition_token_budgets.items():
                    if not self._can_admit_waiting_partition(part):
                        continue
                    candidate_new = self._limit_scheduled_tokens(
                        request, min(token_budget, part_budget), partition=part,
                    )
                    if candidate_new <= 0:
                        continue
                    if self.kv_cache_manager.can_ensure_group_blocks(
                        request.request_id,
                        request.num_computed_tokens + candidate_new,
                        partition=part,
                    ):
                        candidates[part] = candidate_new
                if not candidates:
                    return None, 0
                chosen = self.kv_cache_manager.select_group_partition(
                    request.request_id,
                    request.num_computed_tokens + 1,
                    partitions=tuple(candidates),
                    load_tokens=request.num_prompt_tokens,
                )
                if chosen is None:
                    return None, 0
                return chosen, candidates[chosen]

            if partition_token_budgets is not None and request.cache_partition is not None:
                waiting_budget = min(
                    token_budget, partition_token_budgets.get(request.cache_partition, 0),
                )
                num_new = self._limit_scheduled_tokens(request, waiting_budget)
            elif partition_token_budgets is not None:
                chosen_partition, num_new = _select_cold_partition()
                request.cache_partition = chosen_partition
            else:
                num_new = self._limit_scheduled_tokens(request, token_budget)
            if num_new <= 0 and not (
                grouped_prefix_hit
                and (
                    partition_token_budgets is not None
                    or not self._can_admit_waiting_partition(request.cache_partition)
                )
            ):
                self._release_waiting_prefix_blocks(request)
                remaining_waiting.append(request)
                continue

            scheduled = ScheduledRequest(request, num_new, True)
            allocated = num_new > 0 and self._try_allocate_request_blocks(request, num_new, scheduled=scheduled)
            if not allocated and grouped_prefix_hit:
                hit_partition = request.cache_partition
                if self._should_wait_for_prefix_partition(request, hit_partition, num_new):
                    if request.prefix_cache_wait_steps == 0 or self._has_fallback_prefix_partition(
                        request, hit_partition, token_budget, partition_token_budgets,
                    ):
                        request.prefix_cache_wait_steps += 1
                    request.prefix_cache_wait_partition = hit_partition
                    request.prefix_cache_wait_hit_tokens = request.prefix_cache_hit_tokens
                    self._release_waiting_prefix_blocks(request)
                    remaining_waiting.append(request)
                    continue
                # A grouped hit is rank-local. If its partition is busy or
                # cannot hold the suffix, release the hit and try an idle
                # partition from the beginning of the prompt.
                request.prefix_cache_wait_partition = None
                request.prefix_cache_wait_hit_tokens = 0
                request.prefix_cache_wait_revision = None
                request.prefix_cache_wait_blocks = None
                self._release_waiting_prefix_blocks(request)
                cold_partition, cold_num_new = _select_cold_partition()
                request.cache_partition = cold_partition
                if cold_num_new > 0:
                    allocated = self._try_allocate_request_blocks(
                        request,
                        cold_num_new,
                        scheduled=scheduled,
                    )
                    if allocated:
                        logger.info(
                            "prefix_cache_fallback request_id=%s "
                            "cached_partition=%s cold_partition=%s",
                            request.request_id,
                            hit_partition,
                            request.cache_partition,
                        )
                        num_new = cold_num_new

            if not allocated:
                request.prefix_cache_wait_partition = None
                request.prefix_cache_wait_hit_tokens = 0
                request.prefix_cache_wait_revision = None
                request.prefix_cache_wait_blocks = None
                self._release_waiting_prefix_blocks(request)
                remaining_waiting.append(request)
                if num_new <= 0 or partition_token_budgets is not None:
                    continue
                break

            scheduled.num_new_tokens = num_new
            if self._add_prefill_to_batch(scheduled, output):
                token_budget -= num_new
                if partition_token_budgets is not None and request.cache_partition is not None:
                    partition_token_budgets[request.cache_partition] -= num_new
                if self._stop_after_waiting_admission(bypassed=bool(remaining_waiting)):
                    break

        remaining_waiting.extend(self.waiting)
        self.waiting = remaining_waiting

        return output

    def _add_prefill_to_batch(self, scheduled: ScheduledRequest, output: SchedulerOutput) -> bool:
        request = scheduled.request
        num_new = scheduled.num_new_tokens
        if not self._prepare_checkpoint(scheduled, num_new, output):
            return False
        if self.config.enable_prefix_cache and not request.prefix_cache_metrics_recorded:
            cacheable_tokens = (
                request.num_prompt_tokens // self.kv_cache_manager.block_size
            ) * self.kv_cache_manager.block_size
            output.prefix_cache_queries += cacheable_tokens
            output.prefix_cache_query_tokens += request.num_prompt_tokens
            output.prefix_cache_hits += min(
                cacheable_tokens,
                request.prefix_cache_hit_tokens if self.config.prefix_cache_replay_before_hit
                else request.num_computed_tokens,
            )
            request.prefix_cache_metrics_recorded = True

        request.status = RequestStatus.RUNNING
        request.single_prefill_prefix_retried = False
        request.prefix_cache_wait_steps = 0
        request.prefix_cache_wait_partition = None
        request.prefix_cache_wait_hit_tokens = 0
        request.prefix_cache_wait_revision = None
        request.prefix_cache_wait_blocks = None
        self.running.append(request)
        scheduled.num_computed_tokens = request.num_computed_tokens
        scheduled.block_ids = request.cached_block_ids + request.allocated_block_ids
        scheduled.block_ids_by_group = dict(request.allocated_group_block_ids)
        scheduled.cache_partition = request.cache_partition
        output.scheduled_requests.append(scheduled)
        self._on_scheduled(scheduled)
        output.num_prefill_tokens += num_new
        return True

    def _prefix_affinity_max_wait_for(self, hit_tokens: int) -> int:
        max_cap = self._prefix_affinity_max_wait
        if max_cap <= 0:
            return 0
        chunk_unit = (
            self.config.max_num_scheduled_tokens_per_partition
            or self.config.max_prefill_tokens_per_request
            or self.config.max_num_scheduled_tokens
        )
        if chunk_unit <= 0 or hit_tokens < chunk_unit:
            return 0
        return min(max_cap, max(1, hit_tokens // chunk_unit))

    def _can_hold_prefix_partition(
        self,
        request: Request,
        hit_partition: int,
        hit_tokens: int,
        computed_tokens: int,
        num_new: int,
        *,
        blocks_claimed: bool,
        prefix_blocks=None,
    ) -> bool:
        max_wait = self._prefix_affinity_max_wait_for(hit_tokens)
        if max_wait <= 0 or request.prefix_cache_wait_steps >= max_wait:
            return False
        target_tokens = computed_tokens + max(1, num_new)
        matched = None if blocks_claimed else prefix_blocks
        if num_new <= 0:
            if blocks_claimed and self.kv_cache_manager.can_ensure_group_blocks(
                request.request_id,
                target_tokens,
                partition=hit_partition,
            ):
                return True
            if (
                not blocks_claimed
                and self.kv_cache_manager.can_ensure_non_prefix_blocks(
                    request.request_id,
                    target_tokens,
                    partition=hit_partition,
                )
                and self.kv_cache_manager.can_ensure_prefix_cacheable_blocks(
                    request.request_id,
                    target_tokens,
                    partition=hit_partition,
                    prefix_blocks=matched,
                )
            ):
                return True
        has_partition_activity = any(r.cache_partition == hit_partition for r in self.running)
        if not has_partition_activity and self.config.stop_after_prefill:
            # On 1P1D prefill nodes, FINISHED_PREFILL requests leave self.running yet still
            # retain non-prefix (sliding-window) blocks until KV-transfer retire completes.
            has_partition_activity = self.kv_cache_manager.partition_has_active_requests(hit_partition)
        if not has_partition_activity:
            return False
        return self.kv_cache_manager.can_ensure_prefix_cacheable_blocks(
            request.request_id,
            target_tokens,
            partition=hit_partition,
            prefix_blocks=matched,
        )

    def _has_fallback_prefix_partition(
        self,
        request: Request,
        hit_partition: int | None,
        token_budget: int,
        partition_token_budgets: dict[int, int] | None,
    ) -> bool:
        """Return whether another partition can admit `request` as a cold spill right now."""
        num_parts = self.kv_cache_manager.group_partition_count
        if num_parts <= 1:
            return False
        for part in range(num_parts):
            if part == hit_partition:
                continue
            if not self._can_admit_waiting_partition(part):
                continue
            part_budget = (
                token_budget
                if partition_token_budgets is None
                else min(token_budget, partition_token_budgets.get(part, 0))
            )
            num_new = self._limit_scheduled_tokens(request, part_budget, computed=0, partition=part)
            if num_new <= 0:
                continue
            if self.kv_cache_manager.can_ensure_non_prefix_blocks(
                request.request_id,
                num_new,
                partition=part,
            ):
                return True
        return False

    def _should_wait_for_prefix_partition(
        self,
        request: Request,
        hit_partition: int | None,
        num_new: int,
    ) -> bool:
        """Hold a substantial prefix-cache hit when its rank is only transiently busy.

        Handles both transient single-step token-budget exhaustion (``num_new <= 0``)
        and transient per-partition sliding-window slot saturation (e.g. 16/16 active
        decode slots while full-history prefix-cacheable KV pools still have headroom).
        """
        if hit_partition is None:
            return False
        return self._can_hold_prefix_partition(
            request,
            hit_partition,
            request.prefix_cache_hit_tokens,
            request.num_computed_tokens,
            num_new,
            blocks_claimed=True,
        )

    def _try_fast_defer_waiting_prefix(
        self,
        request: Request,
        token_budget: int,
        partition_token_budgets: dict[int, int] | None,
    ) -> bool:
        """O(1) fast path for already-waiting prefix hits whose rank is still busy."""
        part = request.prefix_cache_wait_partition
        hit = request.prefix_cache_wait_hit_tokens
        if (
            not self.config.enable_prefix_cache
            or request.prefix_cache_wait_steps <= 0
            or part is None
            or hit <= 0
            or self.kv_cache_manager.tiering is not None
            or self.kv_cache_manager.enable_dplb
            or self._requires_single_prefill_dispatch()
        ):
            return False
        revs = getattr(self.kv_cache_manager, "_group_revisions", None)
        if (
            revs is not None
            and 0 <= part < len(revs)
            and request.prefix_cache_wait_revision != revs[part]
        ):
            return False
        computed = self._prefill_start(request, hit)
        if computed >= request.num_prompt_tokens:
            computed = max(0, request.num_prompt_tokens - 1)
        waiting_budget = (
            token_budget
            if partition_token_budgets is None
            else min(token_budget, partition_token_budgets.get(part, 0))
        )
        num_new = self._limit_scheduled_tokens(request, waiting_budget, computed=computed, partition=part)
        still_blocked = num_new <= 0 or not self.kv_cache_manager.can_ensure_non_prefix_blocks(
            request.request_id,
            computed + num_new,
            partition=part,
        )
        if not still_blocked:
            return False
        if not self._can_hold_prefix_partition(
            request,
            part,
            hit,
            computed,
            num_new,
            blocks_claimed=False,
            prefix_blocks=request.prefix_cache_wait_blocks,
        ):
            return False
        if self._has_fallback_prefix_partition(request, part, token_budget, partition_token_budgets):
            request.prefix_cache_wait_steps += 1
        return True

    def _can_admit_waiting(self) -> bool:
        return True

    def _can_admit_waiting_partition(self, partition: int | None) -> bool:
        return True

    def _can_scan_waiting(self, deferred: deque[Request]) -> bool:
        return True

    def _stop_after_waiting_admission(self, *, bypassed: bool) -> bool:
        return False

    def _prepare_waiting_group(self, request, token_budget, partition_token_budgets):
        if not self.config.enable_prefix_cache:
            return True, 0
        cache = self.kv_cache_manager
        partition = None
        best_prefix = 0
        deferred_for_budget = False
        single_dispatch = self._requires_single_prefill_dispatch()
        dispatch_limit = self._single_prefill_dispatch_limit() if single_dispatch else 0
        needs_prefix = single_dispatch and request.num_prefill_tokens > dispatch_limit
        probe_blocked = single_dispatch and not request.single_prefill_prefix_retried

        def scheduled_tokens(owner, computed):
            budget = token_budget if partition_token_budgets is None else min(
                token_budget, partition_token_budgets.get(owner, 0),
            )
            return self._limit_scheduled_tokens(request, budget, computed=computed, partition=owner)

        def target(owner, hit):
            nonlocal best_prefix
            if not self._can_admit_waiting_partition(owner):
                return 0
            computed = self._prefill_start(request, hit)
            new_tokens = scheduled_tokens(owner, computed)
            if new_tokens:
                best_prefix = max(best_prefix, computed)
            elif needs_prefix:
                new_tokens = Scheduler._limit_scheduled_tokens(self, request, dispatch_limit, computed=computed)
            return computed + new_tokens if new_tokens else 0

        def fits_batch_budget(owner, _tables, hit, _history):
            nonlocal deferred_for_budget
            if scheduled_tokens(owner, self._prefill_start(request, hit)):
                return True
            deferred_for_budget = True
            return False

        prefill_target = target if cache.enable_dplb or single_dispatch else None
        candidate_filter = fits_batch_budget if needs_prefix else None
        if cache.tiering is not None:
            ready, partition = cache.tiering.prepare(
                request.request_id, request.group_block_hashes, request.num_prompt_tokens,
                maximum=request.group_checkpoint_boundary,
                prefill_target=prefill_target, probe_slot_blocked_prefixes=probe_blocked,
                candidate_filter=candidate_filter,
            )
            if not ready:
                return False, best_prefix
        if cache.tiering is None and not cache.enable_dplb and not single_dispatch:
            blocks, hit, selected_part = cache.select_group_prefix_blocks(
                request.group_block_hashes,
                max_cache_hit_tokens=request.group_checkpoint_boundary,
                partition=partition,
                probe_slot_blocked_prefixes=True,
            )
            if hit > 0 and selected_part is not None:
                computed = self._prefill_start(request, hit)
                if computed >= request.num_prompt_tokens:
                    computed = max(0, request.num_prompt_tokens - 1)
                waiting_budget = (
                    token_budget
                    if partition_token_budgets is None
                    else min(token_budget, partition_token_budgets.get(selected_part, 0))
                )
                num_new = self._limit_scheduled_tokens(
                    request, waiting_budget, computed=computed, partition=selected_part,
                )
                blocked = num_new <= 0 or not cache.can_ensure_non_prefix_blocks(
                    request.request_id,
                    computed + num_new,
                    partition=selected_part,
                )
                if blocked and self._can_hold_prefix_partition(
                    request, selected_part, hit, computed, num_new,
                    blocks_claimed=False, prefix_blocks=blocks,
                ):
                    if request.prefix_cache_wait_steps == 0:
                        logger.info(
                            "prefix_cache_hit request_id=%s prefix_cache_hit_tokens=%d",
                            request.request_id,
                            hit,
                        )
                    request.prefix_cache_wait_steps += 1
                    request.prefix_cache_wait_partition = selected_part
                    request.prefix_cache_wait_hit_tokens = hit
                    revs = getattr(cache, "_group_revisions", None)
                    request.prefix_cache_wait_revision = (
                        revs[selected_part] if revs is not None and 0 <= selected_part < len(revs) else None
                    )
                    request.prefix_cache_wait_blocks = blocks
                    return False, best_prefix
            match = (
                cache.claim_group_prefix_blocks(request.request_id, blocks, hit, selected_part)
                if hit > 0 and selected_part is not None
                else ({}, 0, None)
            )
        else:
            match = cache.acquire_group_prefix_blocks(
                request.request_id, request.group_block_hashes,
                max_cache_hit_tokens=request.group_checkpoint_boundary, preferred_partition=partition,
                load_tokens=request.num_prompt_tokens, prefill_target=prefill_target,
                probe_slot_blocked_prefixes=probe_blocked, candidate_filter=candidate_filter,
            )
        if deferred_for_budget and not match[1]:
            return False, best_prefix
        self._record_waiting_group_prefix(request, match)
        return True, best_prefix

    def _record_waiting_group_prefix(self, request, match) -> None:
        cache = self.kv_cache_manager
        request.allocated_group_block_ids, hit, request.cache_partition = match
        request.group_shared_prefix_boundary = (
            cache.group_history_prefix_hit(
                request.group_block_hashes, request.group_checkpoint_boundary,
            )
            if cache.has_checkpoint_state_groups
            else 0
        )
        request.num_group_blocks_cached = cache.published_group_block_counts(hit) if hit else {}
        request.prompt_group_blocks_all_cached = False
        request.num_computed_tokens = self._prefill_start(request, hit)
        if hit:
            request.prefix_cache_hit_tokens = hit
            if request.prefix_cache_wait_steps == 0:
                logger.info("prefix_cache_hit request_id=%s prefix_cache_hit_tokens=%d", request.request_id, hit)

    def _prefill_start(self, request, hit):
        if self.config.prefix_cache_replay_before_hit:
            return max(0, hit - self.config.speculative_prefix_cache_replay_tokens)
        return max(0, min(hit, request.num_prompt_tokens - 1))

    def _on_scheduled(self, scheduled: ScheduledRequest) -> None:
        pass

    def _release_waiting_prefix_blocks(self, request: Request) -> None:
        """Roll back prefix-cache references when a waiting request is deferred."""
        self._free_request_blocks(request)
        request.num_computed_tokens = 0
        request.num_blocks_cached = 0
        request.num_group_blocks_cached = {}
        request.prompt_group_blocks_all_cached = False
        request.prefix_cache_hit_tokens = 0

    def _prefill_chunk_limit(self) -> int | None:
        """Return the configured per-request prefill limit before step budget."""
        limits: list[int] = []
        if self.config.max_prefill_tokens_per_request is not None:
            limits.append(self.config.max_prefill_tokens_per_request)
        if self.config.enable_chunk_prefill and self.config.long_prefill_token_threshold > 0:
            limits.append(self.config.long_prefill_token_threshold)
        return min(limits) if limits else None

    def _single_prefill_dispatch_limit(self) -> int:
        """Return the largest prompt that can be guaranteed to run in one step."""
        limits = [self.config.max_num_scheduled_tokens]
        chunk_limit = self._prefill_chunk_limit()
        if chunk_limit is not None:
            limits.append(chunk_limit)
        if (
            self.config.max_num_scheduled_tokens_per_partition is not None
            and self.kv_cache_manager.has_groups
        ):
            limits.append(self.config.max_num_scheduled_tokens_per_partition)
        return min(limits)

    def _requires_single_prefill_dispatch(self) -> bool:
        """Return whether unfinished prefill must fit in one scheduler step."""
        return (
            not self.config.enable_chunk_prefill
            or (
                self.config.num_speculative_tokens > 0
                and not self.config.supports_chunked_prefill_with_speculation
            )
        )

    def _single_prefill_rejection(self, request: Request, *, computed_tokens: int | None = None) -> str | None:
        """Return an admission error when the uncached prompt cannot run in one step."""
        if not self._requires_single_prefill_dispatch():
            return None
        computed = request.num_computed_tokens if computed_tokens is None else computed_tokens
        uncached_tokens = max(1, request.num_prefill_tokens - computed)
        single_dispatch_limit = self._single_prefill_dispatch_limit()
        if uncached_tokens <= single_dispatch_limit:
            return None
        if not self.config.enable_chunk_prefill:
            return (
                f"Request {request.request_id} uncached prompt length {uncached_tokens} exceeds "
                f"the effective single-dispatch prefill limit {single_dispatch_limit} while "
                "chunked prefill is disabled."
            )
        return (
            f"Request {request.request_id} uncached prompt length {uncached_tokens} requires "
            "chunked prefill, which is not supported with speculative decoding for this model; "
            f"the single-dispatch limit is {single_dispatch_limit}. Disable speculative "
            "decoding or shorten the uncached prompt suffix."
        )

    def _recompute_rejection(self, request: Request) -> str | None:
        """Return why the committed context cannot be recovered by cold prefill."""
        if request.constraint_spec is not None:
            return "constrained recompute preemption is not supported"
        if request.cache_reservation_id:
            return "external Prefill cannot be recomputed locally"
        if self._requires_single_prefill_dispatch():
            # Prefix entries can be evicted before recovery. Include every
            # committed output token and do not rely on the current cache hit.
            replay_tokens = request.num_prompt_tokens + len(request.output_token_ids)
            limit = self._single_prefill_dispatch_limit()
            if replay_tokens > limit:
                return f"replay length {replay_tokens} exceeds the single-dispatch prefill limit {limit}"
        return None

    def _limit_scheduled_tokens(
        self,
        request: Request,
        token_budget: int,
        *,
        computed: int | None = None,
        partition: int | None = None,
    ) -> int:
        """Apply per-request prefill limits and the remaining step budget."""
        start = request.num_computed_tokens if computed is None else computed
        needed = request.num_tokens - start
        is_prefill = start < request.num_prefill_tokens
        limit = token_budget
        if is_prefill:
            chunk_limit = self._prefill_chunk_limit()
            if self.config.preserve_prefill_chunks:
                full_chunk = self._single_prefill_dispatch_limit()
                if needed >= full_chunk > token_budget:
                    # A short tail must not fragment another owner's fused chunk.
                    return 0
            if chunk_limit is not None:
                limit = min(limit, chunk_limit)
            if self._requires_single_prefill_dispatch() and needed > limit:
                return 0
        scheduled = max(0, min(needed, limit, self.config.max_seq_len - start))
        if is_prefill and start + scheduled < request.num_prompt_tokens:
            # A replay can start halfway through a shared page. Align the
            # publication boundary while preserving an arbitrary final tail.
            alignment = self.config.prefill_chunk_alignment
            if self.config.prefix_cache_replay_before_hit and start % alignment:
                scheduled = max(0, scheduled - (start + scheduled) % alignment)
                # Leave a replay-only fragment for the next budget if it can
                # also fit fresh tokens there. Tiny chunk limits still progress.
                if (scheduled and scheduled == self.config.speculative_prefix_cache_replay_tokens
                        and self._single_prefill_dispatch_limit() >= min(needed, scheduled + alignment)):
                    return 0
            else:
                scheduled -= scheduled % alignment
        return scheduled

    def _is_tail_held(self, request: Request) -> bool:
        """True when guaranteed in-flight outputs can reach the length limit."""
        if request.is_prefill or request.num_output_placeholders == 0:
            return False
        if not self.config.num_speculative_tokens:
            return len(request.output_token_ids) + request.num_output_placeholders >= request.max_new_tokens
        # Speculative placeholders include drafts that may be rejected.
        # Count only the guaranteed base token so lookahead can keep running.
        return (
            request.num_computed_tokens + 2 - request.num_output_placeholders
            >= request.num_prompt_tokens + request.max_new_tokens
        )

    def _has_runnable_decode(self) -> bool:
        return any(
            request.status is not RequestStatus.PREEMPTED
            and not request.terminal_prefill_in_flight
            and not request.prefill_complete
            and not request.scheduling_held
            and not request.is_prefill
            and request.num_new_tokens_needed > 0
            and not self._is_tail_held(request)
            for request in self.running
        )

    def _grouped_cache_phase(self) -> str | None:
        """Choose one homogeneous kernel phase and rotate fairly."""
        if not self.config.requires_homogeneous_prefill_decode:
            return None
        has_running_prefill = any(
            request.status is not RequestStatus.PREEMPTED
            and not request.terminal_prefill_in_flight
            and not request.prefill_complete
            and not request.scheduling_held
            and request.is_prefill
            and request.num_new_tokens_needed > 0
            for request in self.running
        )
        can_admit_waiting_prefill = bool(self.num_waiting_reqs) and (
            len(self.running) < self.config.max_num_running_reqs
        )
        has_prefill = has_running_prefill or can_admit_waiting_prefill
        has_decode = self._has_runnable_decode()
        if not has_prefill and not has_decode:
            return None

        if has_prefill and has_decode:
            phase = self._next_grouped_cache_phase
            burst = (
                self._grouped_decode_burst
                if phase == "decode"
                else self._grouped_prefill_burst
            )
            self._grouped_cache_phase_streak += 1
            if self._grouped_cache_phase_streak >= burst:
                self._next_grouped_cache_phase = "decode" if phase == "prefill" else "prefill"
                self._grouped_cache_phase_streak = 0
            return phase

        phase = "prefill" if has_prefill else "decode"
        # Rotate on selection rather than completion. If the selected phase
        # cannot allocate cache this pass, the other phase still gets a chance
        # on the next schedule() call.
        self._next_grouped_cache_phase = "decode" if phase == "prefill" else "prefill"
        self._grouped_cache_phase_streak = 0
        return phase

    def advance_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """Optimistically advance state for a just-scheduled step (async mode).

        Called right after ``schedule()`` and before the worker result returns,
        so the next ``schedule()`` sees consistent state and does not re-schedule
        the same slot. For each scheduled request:

        - ``num_computed_tokens += num_new_tokens`` (the tokens this step covers),
          mirroring what ``update_from_output`` does synchronously.
        - decode requests reserve one ``num_output_placeholders`` for the token
          this step will sample but that is not yet known. Prefill chunks that do
          not complete the prompt sample nothing, so they add no placeholder;
          the chunk that completes the prompt reserves one (its first generated
          token), matching the sync path where that token is appended.

        The reconciliation in ``update_from_output`` removes the placeholder and
        applies the real token when the result arrives.
        """
        if not self.config.async_scheduling:
            return
        has_grouped = any(s.block_ids_by_group for s in scheduler_output.scheduled_requests)
        if has_grouped:
            with profile_span("cache.snapshot.retain", cat="cache"):
                for scheduled in scheduler_output.scheduled_requests:
                    if not scheduled.block_ids_by_group:
                        continue
                    if scheduled.cache_partition is None:
                        raise RuntimeError("Grouped async step has no cache partition")
                    request = scheduled.request
                    scheduled.group_block_snapshot = (
                        self.kv_cache_manager.retain_request_group_block_snapshot(
                            request.request_id,
                            scheduled.block_ids_by_group,
                            scheduled.cache_partition,
                            token_count=(
                                scheduled.num_computed_tokens
                                + scheduled.num_new_tokens
                                + self._speculative_tokens_for(request, scheduled)
                            ),
                            record_span=False,
                        )
                    )
        for scheduled in scheduler_output.scheduled_requests:
            request = scheduled.request
            completes_prompt = (
                request.num_computed_tokens + scheduled.num_new_tokens
                >= request.num_prefill_tokens
            )
            request.num_computed_tokens += scheduled.num_new_tokens
            # Do NOT publish prefix-cache blocks here: this runs at dispatch,
            # before the worker confirms the KV was computed. A failed/timed-out
            # step would leave block hashes published for uncomputed KV, which a
            # later same-prompt request could hit via get_computed_blocks().
            # Publication is deferred to _reconcile_async_output (confirmed result).
            # A step samples a token iff it is a decode step or the prefill chunk
            # that completes the prompt.
            if not scheduled.is_prefill or completes_prompt:
                # Reserve the MAXIMUM tokens this step can emit. Speculative /MTP
                # decode returns a variable count (1 .. 1+num_speculative_tokens)
                # that is only known once the worker replies, so we optimistically
                # reserve the upper bound — matching the block allocation that
                # schedule() already made for num_new + speculative_tokens — and
                # subtract the shortfall in _reconcile_async_output.
                reserved = 1 + self._speculative_tokens_for(request, scheduled)
                request.num_output_placeholders += reserved
                request.num_computed_tokens += reserved - 1
            if (
                scheduled.is_prefill
                and completes_prompt
                and (self.config.num_speculative_tokens > 0 or self.config.stop_after_prefill)
            ):
                request.terminal_prefill_in_flight = True

    def _speculative_tokens_for(
        self, request: "Request", scheduled: "ScheduledRequest"
    ) -> int:
        """Extra tokens beyond the first that a sampling step may emit.

        The same bound is used for cache allocation and async reconciliation.
        """
        if scheduled.is_prefill or (
            request.temperature > 0.0 and not self.config.supports_stochastic_speculation
        ):
            return 0
        # Use the dispatch snapshot: async advancement may already have changed
        # the live request. Never reserve KV or placeholders beyond the ceiling.
        return max(0, min(
            self.config.num_speculative_tokens,
            self.config.max_seq_len - scheduled.num_computed_tokens - scheduled.num_new_tokens,
        ))

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        new_token_ids: dict[str, int | list[int]],
    ) -> list[RequestOutput]:
        """Update request states after model execution. Returns outputs for finished/streaming."""
        try:
            return self._apply_output(scheduler_output, new_token_ids)
        except BaseException:
            # The release helper clears each snapshot/plan after releasing it,
            # so entries already reconciled remain safe to visit again.
            for scheduled in scheduler_output.scheduled_requests:
                self.discard_scheduled_request(scheduled)
            raise

    def _apply_output(self, scheduler_output, new_token_ids) -> list[RequestOutput]:
        outputs: list[RequestOutput] = []
        deferred_releases: list[ScheduledRequest] = []

        try:
            for scheduled in scheduler_output.scheduled_requests:
                request = scheduled.request
                # Async pipelining: a request that finished (EOS/length/stop), was
                # aborted, or was preempted at step N may still have step N+1 in
                # flight. Discard that stale result — the request has left `running`
                # (blocks freed) or had its computed-token/placeholder state reset,
                # so applying tokens/advancing state would corrupt bookkeeping.
                #
                # NOTE: the PREEMPTED check is correct while max_in_flight == 2 —
                # after preempting a request with an in-flight step, the batch queue
                # is full, so that step is drained (and discarded here) before the
                # next schedule() can re-admit the request to RUNNING. If pipeline
                # depth grows past 2, switch to a per-request scheduling epoch to
                # also catch the preempt -> re-RUNNING case.
                if request.status.is_finished or request.status is RequestStatus.PREEMPTED:
                    deferred_releases.append(scheduled)
                    continue
                if (
                    scheduled.is_prefill
                    and self.config.enable_prefix_cache
                    and self.kv_cache_manager.has_groups
                ):
                    request.group_cache_valid_from = self.kv_cache_manager.group_cache_valid_from_after_prefill(
                        scheduled.num_computed_tokens + scheduled.num_new_tokens,
                        scheduled.num_new_tokens,
                        request.group_cache_valid_from,
                    )
                if (
                    scheduled.is_prefill
                    and scheduled.num_computed_tokens + scheduled.num_new_tokens
                    >= request.num_prefill_tokens
                ):
                    request.terminal_prefill_in_flight = False
                token_value = new_token_ids.get(request.request_id)
                token_ids = (
                    []
                    if token_value is None
                    else [int(token_value)]
                    if isinstance(token_value, int)
                    else [int(token_id) for token_id in token_value]
                )
                if self.config.async_scheduling:
                    # num_computed_tokens and block caching were already advanced in
                    # advance_after_schedule(); here we only apply the real sampled
                    # token(s) and release the matching placeholder(s).
                    self._reconcile_async_output(
                        request, scheduled, token_ids, outputs,
                        deferred_releases=deferred_releases,
                    )
                elif scheduled.is_prefill:
                    request.num_computed_tokens += scheduled.num_new_tokens
                    try:
                        self._cache_completed_blocks(request)
                        self.kv_cache_manager.checkpoint_writer.complete(
                            request.request_id, request.group_block_hashes, request.num_computed_tokens,
                            scheduled.checkpoint_plan,
                        )
                    finally:
                        deferred_releases.append(scheduled)
                    if request.num_computed_tokens < request.num_prefill_tokens:
                        continue
                    for token_id in token_ids:
                        request.output_token_ids.append(token_id)
                        output = RequestOutput(
                            request_id=request.request_id,
                            new_token_id=token_id,
                            num_output_tokens=len(request.output_token_ids),
                            prefill_finished=self.config.stop_after_prefill,
                        )
                        outputs.append(output)
                        if self.config.stop_after_prefill:
                            request.prefill_complete = True
                            break
                        if self._check_finish(request) is not None:
                            break
                else:
                    retained_tokens = 0
                    for token_id in token_ids:
                        request.output_token_ids.append(token_id)
                        retained_tokens += 1
                        outputs.append(RequestOutput(
                            request_id=request.request_id, new_token_id=token_id,
                            num_output_tokens=len(request.output_token_ids),
                        ))
                        if self._check_finish(request) is not None:
                            break
                    request.num_computed_tokens += retained_tokens
                    self._cache_completed_blocks(request)
        finally:
            if deferred_releases and any(
                item.checkpoint_plan is not None
                or item.group_block_snapshot is not None
                or item.group_read_snapshot is not None
                for item in deferred_releases
            ):
                with profile_span("cache.snapshot.release", cat="cache"):
                    for item in deferred_releases:
                        self._release_scheduled_group_blocks(item, record_span=False)

        finished_ids: list[str] = []
        for request in self.running:
            if request.status.is_finished:
                continue
            if request.prefill_complete:
                continue
            finish_reason = self._check_finish(request)
            if finish_reason is not None:
                request.status = finish_reason
                finished_ids.append(request.request_id)
                for out in reversed(outputs):
                    if out.request_id == request.request_id:
                        out.finished = True
                        out.finish_reason = finish_reason.name
                        break
                else:
                    outputs.append(RequestOutput(
                        request_id=request.request_id,
                        finished=True,
                        finish_reason=finish_reason.name,
                    ))

        for req_id in finished_ids:
            request = self.requests.pop(req_id, None)
            if request is not None:
                self._free_request_blocks(request)
            self.running = [r for r in self.running if r.request_id != req_id]

        return outputs

    def _reconcile_async_output(
        self,
        request: "Request",
        scheduled: "ScheduledRequest",
        token_ids: list[int],
        outputs: list["RequestOutput"],
        *,
        deferred_releases: list["ScheduledRequest"] | None = None,
    ) -> None:
        """Apply the real sampled token(s) for an optimistically-scheduled step.

        ``advance_after_schedule`` already advanced ``num_computed_tokens`` and
        reserved ``num_output_placeholders`` for the token(s) this step would
        sample. Here — now that the worker has CONFIRMED the step — we:

        - release the placeholder(s) reserved for this step,
        - publish the now-computed prefix-cache blocks (deferred from dispatch so
          a failed/timed-out step never leaves hashes for uncomputed KV), and
        - append the real token(s) that came back, emitting RequestOutputs.

        A prefill chunk that did not complete the prompt sampled nothing (no
        placeholder was reserved and ``token_ids`` is empty), so it emits nothing
        but still publishes its confirmed blocks.

        A single-token (Qwen) step reserves exactly one slot, so the release
        matches one-for-one. Speculative / MTP decode reserves a context-bounded
        estimate because the accepted count is unknown at dispatch. An earlier
        rejection can move this step's actual start back and allow more tokens
        than reserved. Reconcile both directions to match the synchronous path.
        """
        # This step reserved placeholders iff it sampled: a decode step, or a
        # prefill chunk that completed the input, including a replayed suffix.
        # Use this step's range because a later chunk may already be in flight.
        sampled_this_step = (
            not scheduled.is_prefill
            or scheduled.num_computed_tokens + scheduled.num_new_tokens >= request.num_prefill_tokens
        )
        reserved = (
            1 + self._speculative_tokens_for(request, scheduled)
            if sampled_this_step
            else 0
        )

        # Publish confirmed blocks through the exact physical table used by this
        # step. A newer in-flight chunk may already have advanced the request's
        # rolling table, so consulting current manager state here is incorrect.
        confirmed_tokens = scheduled.num_computed_tokens + scheduled.num_new_tokens
        try:
            if self.kv_cache_manager.has_groups:
                if scheduled.cache_partition is None:
                    raise RuntimeError("Grouped async step has no cache partition")
                if (
                    self.config.enable_prefix_cache
                    and request.group_block_hashes
                    and not (request.num_group_blocks_cached and request.prompt_group_blocks_all_cached)
                ):
                    request.num_group_blocks_cached = (
                        self.kv_cache_manager.cache_group_blocks_from_snapshot(
                            request.group_block_hashes,
                            confirmed_tokens,
                            request.num_group_blocks_cached,
                            scheduled.block_ids_by_group,
                            scheduled.cache_partition,
                            request_id=request.request_id,
                            valid_from=request.group_cache_valid_from,
                            checkpoint_boundary=request.group_checkpoint_boundary,
                            allocated_tokens=(
                                confirmed_tokens + self._speculative_tokens_for(request, scheduled)
                            ),
                        )
                    )
                    if not scheduled.is_prefill and all(
                        request.num_group_blocks_cached.get(name, 0) >= len(hashes)
                        for name, hashes in request.group_block_hashes.items()
                    ):
                        request.prompt_group_blocks_all_cached = True
                if scheduled.checkpoint_plan is not None:
                    self.kv_cache_manager.checkpoint_writer.complete(
                        request.request_id, request.group_block_hashes, confirmed_tokens, scheduled.checkpoint_plan,
                    )
            else:
                self._cache_completed_blocks(request, confirmed_tokens)
        finally:
            if deferred_releases is not None:
                deferred_releases.append(scheduled)
            else:
                self._release_scheduled_group_blocks(scheduled, record_span=True)

        retained_tokens = 0
        source_final = self.config.stop_after_prefill and scheduled.is_prefill and sampled_this_step
        for token_id in token_ids:
            request.output_token_ids.append(token_id)
            retained_tokens += 1
            outputs.append(RequestOutput(
                request_id=request.request_id, new_token_id=token_id,
                num_output_tokens=len(request.output_token_ids),
                prefill_finished=source_final,
            ))
            if source_final:
                request.prefill_complete = True
                break
            if self._check_finish(request) is not None:
                # Tokens after a finish are dropped (mirrors the sync path), so
                # they must not count as retained.
                break

        if reserved:
            # Release every placeholder this step reserved.
            request.num_output_placeholders = max(
                0, request.num_output_placeholders - reserved
            )
            # Adjust only this step's speculative positions, preserving its
            # base KV work and every other in-flight step's reservation.
            accepted_speculative = max(0, retained_tokens - 1)
            request.num_computed_tokens += accepted_speculative - (reserved - 1)

    def _release_scheduled_group_blocks(
        self, scheduled: ScheduledRequest, *, record_span: bool = True,
    ) -> None:
        if scheduled.checkpoint_plan is not None:
            self.kv_cache_manager.release_group_block_snapshot(
                scheduled.checkpoint_plan.snapshot, record_span=record_span,
            )
            scheduled.checkpoint_plan = None
        for name in ("group_block_snapshot", "group_read_snapshot"):
            snapshot = getattr(scheduled, name)
            if snapshot is not None:
                self.kv_cache_manager.release_group_block_snapshot(snapshot, record_span=record_span)
                setattr(scheduled, name, None)

    def discard_scheduled_request(self, scheduled: ScheduledRequest) -> None:
        """Drop one failed/stale async step without publishing its KV hashes."""
        self._release_scheduled_group_blocks(scheduled)

    def _prepare_checkpoint(self, scheduled, num_new, output) -> bool:
        request = scheduled.request
        if not self.kv_cache_manager.has_groups or request.group_checkpoint_boundary is None:
            return True
        try:
            scheduled.checkpoint_plan = self.kv_cache_manager.checkpoint_writer.prepare(
                request.request_id, request.num_computed_tokens, request.num_computed_tokens + num_new,
                request.num_prompt_tokens, request.group_checkpoint_boundary,
                request.group_shared_prefix_boundary, self.config.prefix_cache_retention_interval,
                request.allocated_group_block_ids, scheduled.read_block_ids_by_group,
            )
        except Exception as error:
            self._release_scheduled_group_blocks(scheduled)
            request.status = RequestStatus.FINISHED_ABORTED
            self._release_waiting_prefix_blocks(request)
            self.requests.pop(request.request_id, None)
            output.rejected_requests[request.request_id] = f"Checkpoint preparation failed: {error}"
            return False
        return True

    def _check_finish(self, request: Request) -> RequestStatus | None:
        output_ids = request.output_token_ids
        if not output_ids:
            return None
        if not request.ignore_eos:
            last_token = output_ids[-1]
            eos = request.eos_token_id
            if (eos is not None and last_token == eos) or (
                request.eos_token_ids and last_token in request.eos_token_ids
            ):
                return RequestStatus.FINISHED_EOS
        if len(output_ids) >= request.max_new_tokens:
            return RequestStatus.FINISHED_LENGTH
        return None

    def _blocks_needed(self, request: Request, num_new_tokens: int) -> int:
        current_total_tokens = request.num_computed_tokens + num_new_tokens
        current_blocks = len(request.cached_block_ids) + len(request.allocated_block_ids)
        block_size = self.kv_cache_manager.block_size
        needed_blocks = (current_total_tokens + block_size - 1) // block_size
        return max(0, needed_blocks - current_blocks)

    def _try_allocate_blocks(self, request: Request, num_blocks: int) -> bool:
        if num_blocks <= 0:
            return True
        if self.kv_cache_manager.num_free_blocks < num_blocks:
            return False
        block_ids = self.kv_cache_manager.allocate_block_ids(num_blocks)
        if block_ids is None:
            return False
        request.allocated_block_ids.extend(block_ids)
        return True

    def _try_allocate_request_blocks(
        self, request: Request, num_new_tokens: int, *, scheduled: ScheduledRequest | None = None,
        partitions: Sequence[int] | None = None,
    ) -> bool:
        """Grow either grouped or generic cache blocks for one scheduling step."""
        if self.kv_cache_manager.has_groups:
            total_tokens = request.num_computed_tokens + num_new_tokens
            read_blocks, read_snapshot = ({}, None)
            if scheduled is not None and scheduled.is_prefill:
                read_blocks, read_snapshot = self.kv_cache_manager.retain_group_prefill_history(
                    request.request_id, request.num_computed_tokens,
                )
            try:
                request.allocated_group_block_ids = self.kv_cache_manager.ensure_group_blocks(
                    request.request_id,
                    total_tokens,
                    partition=request.cache_partition,
                    load_tokens=request.num_prompt_tokens,
                    partitions=partitions,
                    copy_result=False,
                )
                request.cache_partition = self.kv_cache_manager.group_request_partition(
                    request.request_id
                )
            except Exception as error:
                if read_snapshot is not None:
                    self.kv_cache_manager.release_group_block_snapshot(read_snapshot)
                if isinstance(error, KVCacheCapacityError):
                    return False
                raise
            if scheduled is not None:
                scheduled.read_block_ids_by_group = read_blocks
                scheduled.group_read_snapshot = read_snapshot
            return True
        return self._try_allocate_blocks(request, self._blocks_needed(request, num_new_tokens))

    def _preempt_lowest_priority(
        self,
        exclude: Request,
        scheduled_req_ids: set[str],
        num_scheduled_tokens: dict[str, int],
        output: SchedulerOutput,
    ) -> dict | None:
        """Preempt the lowest-priority running request to free blocks.

        If the victim was already scheduled in this iteration, it is removed
        from the scheduled output and its token and Decode budgets are returned.
        """
        if not self.running:
            return None
        # Preserve requests whose state or complete replay cannot be recovered
        # before releasing any KV pages.
        candidates = [
            r
            for r in self.running
            if r.request_id != exclude.request_id and self._recompute_rejection(r) is None
            and not r.prefill_complete and not r.scheduling_held
            and not self._is_tail_held(r)
        ]
        if self.kv_cache_manager.has_groups:
            # Grouped pools cannot borrow another partition's physical pages.
            # Preserve FCFS progress: a younger blocked request must not evict
            # the older request whose completion can free its required capacity.
            candidates = [
                request
                for request in candidates
                if request.arrival_time >= exclude.arrival_time
                and (exclude.cache_partition is None or request.cache_partition == exclude.cache_partition)
            ]
        if not candidates:
            return None
        victim = max(candidates, key=lambda r: r.arrival_time)

        returned_tokens = 0
        returned_decode_slot = False
        if victim.request_id in scheduled_req_ids:
            scheduled_req_ids.discard(victim.request_id)
            returned_tokens = num_scheduled_tokens.pop(victim.request_id, 0)
            for scheduled in output.scheduled_requests:
                if scheduled.request.request_id == victim.request_id:
                    returned_decode_slot = not scheduled.is_prefill
                    self._release_scheduled_group_blocks(scheduled)
            output.scheduled_requests = [
                s for s in output.scheduled_requests if s.request.request_id != victim.request_id
            ]
            if returned_decode_slot:
                output.num_decode_tokens -= returned_tokens
            else:
                output.num_prefill_tokens -= returned_tokens

        victim_partition = victim.cache_partition
        self._free_request_blocks(victim)
        victim.status = RequestStatus.PREEMPTED
        # The committed output is part of the model context on restart.
        victim.num_replay_tokens = len(victim.output_token_ids)
        victim.num_computed_tokens = 0
        victim.cached_block_ids = []
        victim.allocated_block_ids = []
        victim.allocated_group_block_ids = {}
        victim.cache_partition = None
        victim.num_blocks_cached = 0
        victim.num_group_blocks_cached = {}
        victim.prompt_group_blocks_all_cached = False
        victim.prefix_cache_hit_tokens = 0
        # Async: drop any optimistic placeholder so the re-queued request restarts
        # from a clean prefill state (its in-flight step's result, if any, is
        # discarded engine-side since the request left `running`).
        victim.num_output_placeholders = 0
        victim.terminal_prefill_in_flight = False
        self.running = [r for r in self.running if r.request_id != victim.request_id]
        self.waiting.appendleft(victim)
        return {
            "request": victim,
            "returned_tokens": returned_tokens,
            "returned_partition": victim_partition,
            "returned_decode_slot": returned_decode_slot,
        }

    def _free_request_blocks(self, request: Request) -> None:
        self.kv_cache_manager.release_blocks_by_ids(
            request.cached_block_ids,
            request.allocated_block_ids,
        )
        request.cached_block_ids = []
        request.allocated_block_ids = []
        if request.allocated_group_block_ids:
            if request.cache_reservation_id:
                self.kv_cache_manager.release_group_cache(request.cache_reservation_id)
                request.cache_reservation_id = ""
            else:
                self.kv_cache_manager.release_all_group_requests(request.request_id)
            request.allocated_group_block_ids = {}
        request.cache_partition = None
        request.num_group_blocks_cached = {}
        request.prompt_group_blocks_all_cached = False
        request.group_cache_valid_from = {}
        request.prefix_cache_hit_tokens = 0

    def _cache_completed_blocks(
        self,
        request: Request,
        num_computed_tokens: int | None = None,
    ) -> None:
        """Register completed blocks in the prefix cache."""
        if not self.config.enable_prefix_cache:
            return
        confirmed_tokens = (
            request.num_computed_tokens
            if num_computed_tokens is None
            else num_computed_tokens
        )
        if self.kv_cache_manager.has_groups:
            request.num_group_blocks_cached = self.kv_cache_manager.cache_group_blocks(
                request.request_id,
                request.group_block_hashes,
                confirmed_tokens,
                request.num_group_blocks_cached,
                valid_from=request.group_cache_valid_from,
                checkpoint_boundary=request.group_checkpoint_boundary,
            )
            return
        total_blocks_computed = min(
            confirmed_tokens // self.kv_cache_manager.block_size,
            len(request.block_hashes),
        )
        already_cached = request.num_blocks_cached
        if total_blocks_computed <= already_cached:
            return  # Nothing new to cache
        all_block_ids = request.cached_block_ids + request.allocated_block_ids
        self.kv_cache_manager.cache_block_ids(
            all_block_ids,
            request.block_hashes,
            already_cached,
            total_blocks_computed,
        )
        request.num_blocks_cached = total_blocks_computed
