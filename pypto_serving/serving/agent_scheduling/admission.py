# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit, replica-local Agent Session Scheduling admission ahead of the native scheduler."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, replace

from pypto_serving.serving.agent_scheduling.agent_capacity import ReplicaKVLoad
from pypto_serving.serving.agent_scheduling.agent_identity import AgentIdentity
from pypto_serving.serving.agent_scheduling.agent_policy import ProgressTTLStrategy
from pypto_serving.serving.agent_scheduling.agent_policy_config import ProgressTTLConfig
from pypto_serving.serving.agent_scheduling.agent_policy_state import ProgramLifecycle
from pypto_serving.serving.agent_scheduling.agent_progress import ProgressTTLFactors
from pypto_serving.serving.agent_scheduling.agent_scheduler import AgentReplicaScheduler
from pypto_serving.serving.memory.kv_cache import KVCacheCapacityObservation, KvCacheManager, PrefixCacheObservation
from pypto_serving.serving.sched.scheduler import Request, ScheduledRequest, Scheduler

logger = logging.getLogger(__name__)

MAX_RETAINED_REQUESTS = 1024
MAX_ADMISSION_WAIT_SECONDS = 300.0
FAST_ADMISSION_SCHEDULE_INTERVAL_SECONDS = 0.02
PRESSURE_ADMISSION_SCHEDULE_INTERVAL_SECONDS = 1.0


@dataclass(frozen=True)
class AgentSchedulingOptions:
    """Admission bounds; None keeps the capacity-derived resume ratio."""

    resume_capacity_ratio: float | None = None
    resume_wait_relax_seconds: float | None = None
    resume_wait_growth_reserve_fraction: float = 0.0
    resume_wait_extra_headroom_tokens: int = 0
    resume_wait_preserve_cached_blocks: bool = False
    force_resume_timeout_min_seconds: float = 30.0
    force_resume_timeout_max_seconds: float = MAX_ADMISSION_WAIT_SECONDS

    def __post_init__(self) -> None:
        for name in (
            "resume_capacity_ratio", "force_resume_timeout_min_seconds", "force_resume_timeout_max_seconds",
        ):
            value = getattr(self, name)
            if value is None and name == "resume_capacity_ratio":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"agent_scheduling_config.{name} must be a finite number")
        if self.resume_capacity_ratio is not None and not 0 < self.resume_capacity_ratio <= 1:
            raise ValueError("agent_scheduling_config.resume_capacity_ratio must be in (0, 1]")
        if self.resume_wait_relax_seconds is not None and (
            isinstance(self.resume_wait_relax_seconds, bool)
            or not isinstance(self.resume_wait_relax_seconds, (int, float))
            or not math.isfinite(self.resume_wait_relax_seconds)
            or self.resume_wait_relax_seconds < 0
        ):
            raise ValueError(
                "agent_scheduling_config.resume_wait_relax_seconds must be finite and non-negative"
            )
        fraction = self.resume_wait_growth_reserve_fraction
        if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                or not math.isfinite(fraction) or not 0 <= fraction <= 1):
            raise ValueError(
                "agent_scheduling_config.resume_wait_growth_reserve_fraction must be between 0 and 1"
            )
        if fraction and self.resume_wait_relax_seconds is None:
            raise ValueError(
                "agent_scheduling_config.resume_wait_growth_reserve_fraction requires resume_wait_relax_seconds"
            )
        if (isinstance(self.resume_wait_extra_headroom_tokens, bool)
                or not isinstance(self.resume_wait_extra_headroom_tokens, int)
                or self.resume_wait_extra_headroom_tokens < 0):
            raise ValueError(
                "agent_scheduling_config.resume_wait_extra_headroom_tokens must be a non-negative integer"
            )
        if self.resume_wait_extra_headroom_tokens and self.resume_wait_relax_seconds is None:
            raise ValueError(
                "agent_scheduling_config.resume_wait_extra_headroom_tokens requires resume_wait_relax_seconds"
            )
        if not isinstance(self.resume_wait_preserve_cached_blocks, bool):
            raise ValueError("agent_scheduling_config.resume_wait_preserve_cached_blocks must be a boolean")
        if self.resume_wait_preserve_cached_blocks and self.resume_wait_relax_seconds is None:
            raise ValueError(
                "agent_scheduling_config.resume_wait_preserve_cached_blocks requires resume_wait_relax_seconds"
            )
        minimum = self.force_resume_timeout_min_seconds
        maximum = self.force_resume_timeout_max_seconds
        if not 0 <= minimum <= maximum <= MAX_ADMISSION_WAIT_SECONDS:
            raise ValueError(
                "agent_scheduling_config force-resume bounds must satisfy "
                f"0 <= min <= max <= {MAX_ADMISSION_WAIT_SECONDS:g}"
            )

    @classmethod
    def from_mapping(cls, values: dict) -> AgentSchedulingOptions:
        if not isinstance(values, dict):
            raise ValueError("--agent-scheduling-config must be a JSON object")
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown agent_scheduling_config fields: {', '.join(sorted(unknown))}")
        return cls(**values)


@dataclass
class _Retained:
    request: Request
    arrived_at: float


class AgentSchedulingAdmission:
    """Own Agent Session Scheduling bindings while the native scheduler owns admitted work."""

    def __init__(
        self, dp_rank: int, scheduler: Scheduler, kv_cache_manager: KvCacheManager,
        options: AgentSchedulingOptions | None = None, *, executor_cls: str | None = None,
    ) -> None:
        self.dp_rank = dp_rank
        self.native = scheduler
        self.kv_cache_manager = kv_cache_manager
        self.grouped = kv_cache_manager.has_groups
        self._max_seq_len = scheduler.config.max_seq_len
        group_specs = kv_cache_manager.group_specs
        standard_deepseek = (
            scheduler.config.num_speculative_tokens == 1
            and any(group.is_eagle_group for group in group_specs)
        )
        dspark = (
            executor_cls == "PyptoDeepSeekV4DSparkExecutor"
            and scheduler.config.num_speculative_tokens in (0, 7)
        )
        v41 = (
            (
                executor_cls == "PyptoDeepSeekV41Executor"
                and scheduler.config.num_speculative_tokens in (0, 3)
            )
            or (
                executor_cls == "PyptoDeepSeekV41A3Executor"
                and scheduler.config.num_speculative_tokens in (0, 5)
            )
        )
        if self.grouped and (
            not scheduler.config.enable_prefix_cache or not (standard_deepseek or dspark or v41)
        ):
            raise ValueError(
                "Grouped Agent Session Scheduling admission requires standard DeepSeek V4 MTP K=1 "
                "or DSpark K=0/K=7, or DeepSeek V4.1 K=0/K=3 (standard) "
                "or K=0/K=5 (A3) with prefix caching"
            )
        self.options = options or AgentSchedulingOptions()
        self._sessions: dict[str, str] = {}
        self._retained: dict[str, _Retained] = {}
        self._prefix_observed: set[str] = set()
        self._prefix_refresh_pending = False
        self._next_prefix_refresh_at: float | None = None
        # Keep the Qwen NPU calibration separate from the grouped-cache path.
        # The grouped cache path uses the general calibration.
        qwen_cost = dict(
            ttl_prefill_model_intercept_seconds=0.0135,
            ttl_prefill_model_linear_seconds_per_1k_tokens=0.351,
            ttl_prefill_model_quadratic_seconds_per_1k_tokens_squared=0.173,
            decode_step_fixed_seconds=0.0279,
            decode_step_seconds_per_request=0.0,
            decode_step_seconds_per_context_token=8.6e-7,
        ) if not self.grouped else {}
        config = ProgressTTLConfig(
            **qwen_cost,
            resume_wait_relax_seconds=self.options.resume_wait_relax_seconds,
            resume_wait_growth_reserve_fraction=self.options.resume_wait_growth_reserve_fraction,
            resume_wait_extra_headroom_tokens=self.options.resume_wait_extra_headroom_tokens,
            resume_wait_preserve_cached_blocks=self.options.resume_wait_preserve_cached_blocks,
            force_resume_timeout_min_seconds=self.options.force_resume_timeout_min_seconds,
            force_resume_timeout_max_seconds=self.options.force_resume_timeout_max_seconds,
        )
        full_batch_tokens = scheduler.config.max_num_running_reqs * scheduler.config.max_seq_len
        capacity_tokens = self._observe_capacity().total_tokens
        # Leave room for one returning session's context while admitting background work.
        # A pool smaller than two contexts cannot provide this guarantee.
        reserve_tokens = (
            scheduler.config.max_seq_len
            if 2 * scheduler.config.max_seq_len <= capacity_tokens < 2 * full_batch_tokens
            else 0
        )
        if reserve_tokens:
            config = replace(
                config,
                resume_capacity_ratio=(capacity_tokens - reserve_tokens) / capacity_tokens,
                shared_prefix_freshness_warmup_seconds=0.0,
            )
        if self.options.resume_capacity_ratio is not None:
            config = replace(config, resume_capacity_ratio=self.options.resume_capacity_ratio)
        schedule_interval = (
            FAST_ADMISSION_SCHEDULE_INTERVAL_SECONDS
            if reserve_tokens or capacity_tokens >= 2 * full_batch_tokens
            else PRESSURE_ADMISSION_SCHEDULE_INTERVAL_SECONDS
        )
        self.policy = AgentReplicaScheduler(
            ProgressTTLStrategy(config, capacity_cost=self._capacity_cost), ProgressTTLFactors(), self._replica_load(),
            schedule_interval_seconds=schedule_interval,
            observe_prefix=self._observe_request_prefix,
            shared_prefix_supported=not self.grouped and scheduler.config.enable_prefix_cache,
        )
        logger.info(
            "Agent Session Scheduling admission configured: capacity_tokens=%d reserve_tokens=%d "
            "schedule_interval=%.3fs resume_capacity_ratio=%.4f force_resume_min=%.3fs force_resume_max=%.3fs",
            capacity_tokens, capacity_tokens - math.floor(capacity_tokens * config.resume_capacity_ratio),
            schedule_interval, config.resume_capacity_ratio,
            config.force_resume_timeout_min_seconds, config.force_resume_timeout_max_seconds,
        )

    @property
    def retained_request_ids(self) -> tuple[str, ...]:
        return tuple(self._retained)

    @property
    def retained_request_count(self) -> int:
        return len(self._retained)

    def _capacity_cost(self, tokens: int) -> int:
        # Native validation caps prompt plus generation at the model limit, so
        # the policy's decode buffer must not reserve beyond that limit either.
        tokens = min(tokens, self._max_seq_len)
        if not self.grouped:
            return tokens
        return self.kv_cache_manager.group_capacity_cost_tokens(
            tokens, self._max_seq_len,
        )

    def _observe_capacity(self) -> KVCacheCapacityObservation:
        if self.grouped:
            return self.kv_cache_manager.observe_group_capacity(self._max_seq_len)
        return self.kv_cache_manager.observe_capacity()

    def _observe_uncached_free_head(self) -> int | None:
        if not self.options.resume_wait_preserve_cached_blocks:
            return None
        if self.grouped:
            return self.kv_cache_manager.observe_group_uncached_free_head_tokens(self._max_seq_len)
        return self.kv_cache_manager.observe_uncached_free_head_tokens()

    def _replica_load(self) -> ReplicaKVLoad:
        # Waiting demand counts the current context of every native request.
        waiting_tokens = sum(self._capacity_cost(request.num_tokens) for request in self.native.waiting)
        return ReplicaKVLoad(
            rank=self.dp_rank,
            capacity=self._observe_capacity(),
            waiting_tokens=waiting_tokens,
            waiting_requests=len(self.native.waiting),
            uncached_free_head_tokens=self._observe_uncached_free_head(),
        )

    def arrive(self, request: Request, identity: str | AgentIdentity) -> bool:
        """Return whether the caller should immediately enqueue the request."""
        if request.request_id in self._sessions:
            raise ValueError(f"duplicate Agent Session Scheduling request: {request.request_id}")
        native_fallback = len(self._retained) >= MAX_RETAINED_REQUESTS
        metadata = (
            identity if isinstance(identity, AgentIdentity)
            else AgentIdentity(program_id=identity)
        )
        self._sessions[request.request_id] = metadata.program_id
        # Grouped prefill reports the actual acquired prefix through native_scheduled.
        request.observe_prefix_cache = not self.grouped
        try:
            admitted = self.policy.on_request_arrival(
                request.request_id,
                metadata,
                request.num_prompt_tokens,
                self._replica_load(),
                request,
                native_fallback=native_fallback,
            )
        except BaseException:
            self._sessions.pop(request.request_id, None)
            self.policy.cancel_request(request.request_id)
            raise
        if not admitted:
            self._retained[request.request_id] = _Retained(request, time.monotonic())
        elif native_fallback:
            logger.warning(
                "Agent Session Scheduling admission queue full. Using native queue for %s", request.request_id
            )
        return admitted

    def poll(self) -> list[Request]:
        """Advance TTL checks even when the native scheduler is idle."""
        now = time.monotonic()
        self.policy.run_due_lightweight_checks(now)
        if self._prefix_refresh_pending and (
            self._next_prefix_refresh_at is None or now >= self._next_prefix_refresh_at
        ):
            # Capture cooling requests before observing due requests, whose new
            # freshness deadlines must not create another completion notification.
            self._next_prefix_refresh_at = self.policy.next_prefix_cache_refresh_at()
            self._refresh_retained_prefix_cache()
            self._prefix_refresh_pending = self._next_prefix_refresh_at is not None
        if self.policy.needs_schedule_cycle(now):
            self.policy.schedule_cycle(self._replica_load())
        for request_id, retained in self._retained.items():
            if (
                now - retained.arrived_at >= MAX_ADMISSION_WAIT_SECONDS
                and self.policy.admit_native_fallback(request_id, reason="native_admission_timeout")
            ):
                logger.warning(
                    "Agent Session Scheduling admission timeout for %s. Using native queue.", request_id
                )
        admitted = []
        for entry, _ in self.policy.consume_admitted_requests():
            retained = self._retained.pop(entry.request_id, None)
            if retained is not None:
                admitted.append(retained.request)
                logger.info(
                    "Agent Session Scheduling admitted request %s after %.3fs",
                    entry.request_id, now - retained.arrived_at,
                )
        return admitted

    def _refresh_retained_prefix_cache(self) -> None:
        """Refresh prefix estimates after completion without acquiring KV references."""
        for request_id, request in self.policy.prefix_cache_candidates():
            prefix = self._observe_request_prefix(request)
            if prefix is not None:
                self.policy.on_prefix_cache_observation(request_id, prefix.cached_tokens)

    def _observe_request_prefix(self, request: Request) -> PrefixCacheObservation | None:
        if not self.native.config.enable_prefix_cache:
            return None
        try:
            if self.grouped:
                hashes = self.kv_cache_manager.compute_group_block_hashes(request.prompt_token_ids)
                boundary = self.kv_cache_manager.group_prefix_cache_boundary(
                    request.num_prompt_tokens,
                    replay_tokens=self.native.config.speculative_prefix_cache_replay_tokens,
                )
                return self.kv_cache_manager.observe_group_prefix(
                    hashes, max_cache_hit_tokens=boundary,
                )
            # The block hashes are stable for this prompt. Ownership can change on every poll.
            if not request.block_hashes:
                request.block_hashes = self.kv_cache_manager.compute_block_hashes(request.prompt_token_ids)
            return self.kv_cache_manager.observe_prefix(request.prompt_token_ids, block_hashes=request.block_hashes)
        except Exception:
            logger.exception("Agent Session Scheduling prefix observation failed for %s", request.request_id)
            return None

    def native_scheduled(self, scheduled: ScheduledRequest) -> None:
        request_id = scheduled.request.request_id
        if request_id not in self._sessions or not scheduled.is_prefill:
            return
        self.policy.on_prefill_scheduled(
            request_id, scheduled.num_computed_tokens + scheduled.num_new_tokens,
            restarted=scheduled.resumed_from_preemption,
        )
        if request_id in self._prefix_observed and not scheduled.resumed_from_preemption:
            return
        self._prefix_observed.add(request_id)
        hit = min(scheduled.request.num_prompt_tokens, scheduled.num_computed_tokens)
        prefix = scheduled.request.prefix_cache_observation
        ownership = prefix if not self.grouped and prefix is not None and prefix.cached_tokens == hit else None
        self.policy.on_prefix_cache_observation(request_id, hit, from_prefill=True, ownership=ownership)

    def observe_lifecycle(self, session_id: str, request_id: str, lifecycle: str) -> bool:
        """Forward a parsed response or client-confirmed fact to the original policy."""
        released = self.policy.on_response_completion(session_id, request_id, ProgramLifecycle(lifecycle))
        logger.info(
            "Agent Session Scheduling lifecycle session=%s request=%s lifecycle=%s released=%s",
            session_id, request_id, lifecycle, released,
        )
        return released

    def progress(self, request: Request) -> None:
        if request.request_id in self._sessions:
            self.policy.on_stream_output(request.request_id, len(request.output_token_ids))

    def complete(self, request: Request, *, completion_tokens: int | None = None) -> None:
        # Plain native requests also publish prefixes that retained agents can
        # reuse, even though those requests have no Agent Session Scheduling binding.
        self._prefix_refresh_pending = True
        self._next_prefix_refresh_at = None
        if self._sessions.pop(request.request_id, None) is None:
            return
        self._retained.pop(request.request_id, None)
        self._prefix_observed.discard(request.request_id)
        output_tokens = len(request.output_token_ids) if completion_tokens is None else completion_tokens
        self.policy.on_stream_output(request.request_id, output_tokens)
        self.policy.on_request_completion(
            request.request_id, request.num_prompt_tokens + output_tokens,
        )

    def cancel(self, request_id: str) -> bool:
        """Return True when the request was retained and never reached native scheduling."""
        retained = self._retained.pop(request_id, None) is not None
        self._prefix_observed.discard(request_id)
        if self._sessions.pop(request_id, None) is not None:
            self.policy.cancel_request(request_id)
            if self._retained:
                # Cancelling a request can expose a different head for its session.
                self._prefix_refresh_pending = True
                self._next_prefix_refresh_at = None
        return retained

    def close(self) -> None:
        for request_id in tuple(self._sessions):
            self.cancel(request_id)
