# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Connect replica-local agent waiting to the native model scheduler."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Generic, Iterator

from pypto_serving.serving.agent_scheduling.agent_capacity import ReplicaKVLoad
from pypto_serving.serving.agent_scheduling.agent_identity import AgentIdentity
from pypto_serving.serving.agent_scheduling.agent_policy import ProgressTTLStrategy
from pypto_serving.serving.agent_scheduling.agent_policy_state import (
    DiagnosticValue,
    ProgramLifecycle,
    ProgramRef,
    ProgramState,
    ProgramStatus,
    ProgramTokenObservation,
    ResumeWaitEstimate,
    SchedulingEvent,
    SchedulingEventKind,
    SchedulingSnapshot,
    TokenObservationSource,
    TransitionController,
    TransitionKind,
    TransitionRequest,
    TransitionResult,
)
from pypto_serving.serving.agent_scheduling.agent_progress import ProgressTTLFactors
from pypto_serving.serving.agent_scheduling.agent_request_queue import (
    AgentRequestQueue,
    QueuedRequest,
    RetainedRequestT,
)
from pypto_serving.serving.agent_scheduling.agent_sessions import AgentSession, AgentSessionRegistry

if TYPE_CHECKING:
    from pypto_serving.serving.memory.kv_cache import PrefixCacheObservation

logger = logging.getLogger(__name__)


@dataclass
class _Activity:
    prefix_anchor: float
    last_finished: float | None = None
    inflight: dict[str, int] = field(default_factory=dict)
    next_arrival: int = 0
    latest_completed_id: str | None = None
    latest_completed_arrival: int = -1
    latest_prefix_arrival: int = -1
    terminal: bool = False

    def register(self, request_id: str, now: float) -> float:
        self.inflight[request_id] = self.next_arrival
        self.next_arrival += 1
        self.terminal = False
        return 0.0 if self.last_finished is None else max(0.0, now - self.last_finished)

    def finish(self, request_id: str, now: float) -> bool:
        arrival = self.inflight.pop(request_id)
        self.last_finished = now
        if arrival <= self.latest_completed_arrival:
            return False
        self.latest_completed_arrival = arrival
        self.latest_completed_id = request_id
        return True

    def accepts_terminal(self, request_id: str) -> bool:
        if request_id != self.latest_completed_id:
            return False
        # A newer pending round supersedes this signal until it is cancelled.
        return not self.inflight or next(reversed(self.inflight.values())) < self.latest_completed_arrival

    def pause_at(self, now: float, tokens: ProgramTokenObservation) -> ProgramTokenObservation:
        start, self.prefix_anchor = self.prefix_anchor, now
        if tokens.prefix_fresh_until_monotonic_s is None:
            return tokens
        window = max(0.0, tokens.prefix_fresh_until_monotonic_s - start)
        return replace(tokens, prefix_fresh_until_monotonic_s=now + window)


@dataclass
class _Attempt:
    session: AgentSession
    prompt: int
    arrived: float
    previous_context: int
    return_gap: float
    tracks_prefix: bool
    queue_wait: float = 0.0
    generated: int = 0
    first_output: float | None = None
    cached_prefix_tokens: int | None = None
    shared_prefix_tokens: int | None = None
    hbm_cached_prefix_tokens: int | None = None
    hbm_hit_ref_zero_tokens: int | None = None
    prefill_end: int = 0
    abandoned_prefill_tokens: int = 0

    def record_scheduled_prefill(self, end: int, *, restarted: bool) -> None:
        if restarted and self.hbm_cached_prefix_tokens is not None:
            self.abandoned_prefill_tokens += max(0, self.prefill_end - self.hbm_cached_prefix_tokens)
            self.prefill_end = 0
        self.prefill_end = max(self.prefill_end, min(end, self.prompt))

    def record_prefix_hit(
        self,
        hit: int,
        *,
        from_prefill: bool,
        ownership: PrefixCacheObservation | None,
    ) -> int:
        bounded = max(0, min(hit, self.prompt))
        if from_prefill:
            self.hbm_cached_prefix_tokens = bounded
            self.cached_prefix_tokens = bounded
            self.shared_prefix_tokens = None if ownership is None else max(0, min(ownership.shared_tokens, bounded))
            self.hbm_hit_ref_zero_tokens = (
                None if ownership is None else max(0, min(ownership.reclaimable_tokens, bounded))
            )
        return bounded

    def usage(self, now: float, total: int) -> dict[str, DiagnosticValue]:
        cached = self.session.tokens.cached_prefix_tokens if self.cached_prefix_tokens is None else self.cached_prefix_tokens
        return {
            "total_tokens": max(0, total),
            "previous_context_tokens": self.previous_context,
            "prompt_tokens": self.prompt,
            "completion_tokens": max(self.generated, total - self.prompt, 0),
            "request_latency_seconds": max(0.0, now - self.arrived),
            "decode_seconds": None if self.first_output is None else max(0.0, now - self.first_output),
            "inter_request_gap_seconds": self.return_gap,
            "scheduler_queue_seconds": self.queue_wait,
            "cached_prefix_tokens": cached,
            "shared_prefix_tokens": self.shared_prefix_tokens or 0,
            "hbm_cached_prefix_tokens": cached
            if self.hbm_cached_prefix_tokens is None
            else self.hbm_cached_prefix_tokens,
            "hbm_hit_ref_zero_tokens": self.hbm_hit_ref_zero_tokens or 0,
            "abandoned_prefill_tokens": self.abandoned_prefill_tokens,
        }


class AgentReplicaScheduler(Generic[RetainedRequestT]):
    """Own the wait queue, request usage, and live sessions of one PyPTO replica."""

    def __init__(
        self,
        strategy: ProgressTTLStrategy,
        strategy_factors: ProgressTTLFactors,
        replica_load: ReplicaKVLoad,
        schedule_interval_seconds: float = 1.0,
        *,
        observe_prefix: Callable[[RetainedRequestT], PrefixCacheObservation | None],
        shared_prefix_supported: bool,
    ) -> None:
        if not math.isfinite(schedule_interval_seconds) or schedule_interval_seconds <= 0:
            raise ValueError("schedule interval must be positive and finite")
        self.strategy = strategy
        self.strategy_factors = strategy_factors
        self.replica_load = replica_load
        self._replica_id = replica_load.replica_id
        self.registry = AgentSessionRegistry()
        self.request_pool: AgentRequestQueue[RetainedRequestT] = AgentRequestQueue()
        self._request_bindings: dict[str, _Attempt] = {}
        self._activity: dict[ProgramRef, _Activity] = {}
        self._schedule_interval_seconds = schedule_interval_seconds
        self._observe_prefix = observe_prefix
        self._shared_prefix_supported = shared_prefix_supported
        self._periodic_at = 0.0
        self._dirty = False
        self._refresh_timers()

    @property
    def retained_request_count(self) -> int:
        return len(self.request_pool)

    @property
    def retained_request_ids(self) -> tuple[str, ...]:
        return tuple(item.request_id for item in self.request_pool.entries)

    def _first_waiting_id(self, ref: ProgramRef) -> str | None:
        return next((rid for rid in self._activity[ref].inflight if self.request_pool.waiting(rid) is not None), None)

    def _has_dispatched_request(self, activity: _Activity) -> bool:
        return any(self.request_pool.waiting(rid) is None for rid in activity.inflight)

    def _prefix_waiters(self) -> Iterator[tuple[QueuedRequest[RetainedRequestT], float | None]]:
        seen: set[ProgramRef] = set()
        for item in self.request_pool.entries:
            if item.program in seen or self.request_pool.waiting(item.request_id) is None:
                continue
            seen.add(item.program)
            session = self._request_bindings[item.request_id].session
            if session.state is ProgramState.PAUSED:
                yield item, session.tokens.prefix_fresh_until_monotonic_s

    def prefix_cache_candidates(self) -> tuple[tuple[str, RetainedRequestT], ...]:
        now = time.monotonic()
        return tuple(
            (item.request_id, item.retained_request)
            for item, refresh_at in self._prefix_waiters()
            if refresh_at is None or refresh_at <= now
        )

    def next_prefix_cache_refresh_at(self) -> float | None:
        now = time.monotonic()
        return min(
            (deadline for _, deadline in self._prefix_waiters() if deadline is not None and deadline > now),
            default=None,
        )

    def _refresh_timers(self) -> None:
        self._deadline, self._lightweight_at = self.strategy.next_deadlines(
            self.strategy_factors, self.registry.is_blocked_on_child,
        )

    def needs_schedule_cycle(self, now_monotonic_s: float) -> bool:
        if self._deadline is not None and self._deadline <= now_monotonic_s:
            return True
        return now_monotonic_s >= self._periodic_at and (
            self._dirty or self.registry.has_programs or bool(self.request_pool)
        )

    def run_due_lightweight_checks(self, now_monotonic_s: float) -> None:
        at = self._lightweight_at
        if at is not None and at <= now_monotonic_s:
            self._lightweight_at = self.strategy.expire_privileges(self.strategy_factors, now_monotonic_s)

    def _set_load(self, load: ReplicaKVLoad) -> None:
        if load.rank != self.replica_load.rank:
            raise ValueError("a replica cannot adopt another rank's KV load")
        self.replica_load = load

    def _snapshot(
        self, *, except_waiter: ProgramRef | None = None, now: float | None = None,
        shared_prefixes: dict[str, int] | None = None,
    ) -> SchedulingSnapshot:
        shared_prefixes = shared_prefixes or {}
        views = []
        waiting = []
        for view in self.registry.views():
            if view.state is ProgramState.PAUSED and (head := self._first_waiting_id(view.ref)) is not None:
                attempt = self._request_bindings[head]
                # A resume grants only this request, so its prompt determines the KV charge.
                tokens = replace(
                    view.tokens, estimated_context_tokens=attempt.prompt,
                    shared_prefix_tokens=min(attempt.prompt, shared_prefixes.get(head, 0)),
                )
                view = replace(view, tokens=tokens)
                if view.ref != except_waiter and not view.blocked_on_child:
                    waiting.append(view.ref)
            views.append(view)
        return SchedulingSnapshot(
            self.replica_load, tuple(views), time.monotonic() if now is None else now, tuple(waiting),
        )

    def _after_placement(
        self,
        snapshot: SchedulingSnapshot,
        controller: TransitionController,
    ) -> SchedulingSnapshot:
        if controller.take_changed_sessions():
            return self._snapshot(now=snapshot.observed_at_monotonic_s)
        return snapshot

    def _publish(
        self,
        session: AgentSession,
        kind: SchedulingEventKind,
        reason: str,
        *,
        before: ProgramState | None = None,
        prior_status: ProgramStatus | None = None,
        resume_wait: ResumeWaitEstimate | None = None,
        **facts: DiagnosticValue,
    ) -> None:
        event = SchedulingEvent(
            occurred_at_monotonic_s=time.monotonic(),
            program=session.ref,
            kind=kind,
            reason=reason,
            fields=facts,
            resume_wait=resume_wait,
            previous_state=before if before is not None else session.state,
            current_state=session.state,
            previous_status=prior_status if prior_status is not None else session.status,
            current_status=session.status,
        )
        self.strategy.handle_scheduling_event(self.strategy_factors, event)
        self._refresh_timers()

    def _notify_status(self, session: AgentSession, prior: ProgramStatus, reason: str) -> None:
        if prior is not session.status:
            self._publish(session, SchedulingEventKind.PROGRAM_STATUS_CHANGED, reason, prior_status=prior)

    def _transition(self, action: TransitionRequest, *, request_id: str | None = None) -> TransitionResult:
        kind = action.kind
        ref = action.program
        session = self.registry.get(ref)
        if session is None:
            return TransitionResult(kind, ref, False, "stale_program")
        original_state = session.state
        failure = self._apply_session_change(session, action, request_id)
        if failure is not None:
            return TransitionResult(kind, ref, False, failure)
        self._publish(
            session,
            kind.event,
            action.reason,
            before=original_state,
            backend_id=action.backend_id,
            marked_for_pause=session.marked_for_pause,
            resume_wait=action.resume_wait,
        )
        return TransitionResult(kind, ref, True, action.reason)

    def _apply_session_change(
        self, session: AgentSession, action: TransitionRequest, request_id: str | None
    ) -> str | None:
        """Apply a placement change or return its rejection reason before publishing any event."""
        placement = session.state, session.status
        match action.kind:
            case TransitionKind.QUEUE | TransitionKind.ADMIT | TransitionKind.RESUME:
                if session.state is not ProgramState.PAUSED:
                    return f"{action.kind.value}_requires_paused"
                if action.kind is not TransitionKind.QUEUE:
                    if session.blocked_on_child:
                        return "blocked_on_child"
                    session.set_placement(ProgramState.ACTIVE, action.backend_id)
                    head = request_id if request_id is not None else self._first_waiting_id(session.ref)
                    if head is not None:
                        self.request_pool.grant(head, self._replica_id)
            case TransitionKind.PAUSE:
                if placement != (ProgramState.ACTIVE, ProgramStatus.ACTING):
                    return "pause_requires_active_acting"
                session.set_placement(ProgramState.PAUSED)
                activity = self._activity[session.ref]
                session.tokens = activity.pause_at(time.monotonic(), session.tokens)
            case TransitionKind.MARK_FOR_PAUSE:
                if placement != (ProgramState.ACTIVE, ProgramStatus.REASONING):
                    return "mark_requires_active_reasoning"
                if session.marked_for_pause:
                    return "already_marked"
                session.marked_for_pause = True
            case TransitionKind.RELEASE:
                ref = session.ref
                if self._activity[ref].inflight:
                    return "release_requires_idle"
                self.registry.release(ref)
                del self._activity[ref]
            case _:
                return "unsupported_transition"
        return None

    def on_request_arrival(
        self,
        request_id: str,
        metadata: AgentIdentity,
        prompt_tokens: int,
        replica_load: ReplicaKVLoad,
        retained_request: RetainedRequestT,
        *,
        native_fallback: bool = False,
    ) -> bool:
        if request_id in self._request_bindings:
            raise ValueError(f"duplicate Agent Session Scheduling request: {request_id}")
        self._dirty = True
        self._set_load(replica_load)
        if native_fallback and self.registry.is_blocked_on_child(metadata.program_id):
            raise ValueError("Agent Session Scheduling queue is full for a Program blocked on a child")
        session, created = self.registry.materialize(metadata)
        already_waiting = not created and self._first_waiting_id(session.ref) is not None
        self._record_arrival(session, created, request_id, prompt_tokens, retained_request)
        if native_fallback:
            if already_waiting:
                return False
            self.admit_native_fallback(request_id, reason="native_queue_full")
        elif already_waiting:
            return False
        else:
            shared_prefixes = {}
            if session.state is ProgramState.PAUSED:
                self._reset_waiting_prefix(session, request_id)
                prefix = self._observe_prefix(retained_request)
                if prefix is not None:
                    self.on_prefix_cache_observation(request_id, prefix.cached_tokens)
                    shared_prefixes[request_id] = prefix.shared_tokens
            snapshot = self._snapshot(
                except_waiter=session.ref if created else None, shared_prefixes=shared_prefixes,
            )
            actions = TransitionController(self._transition)
            admitted = self.strategy.handle_admission(snapshot, self.strategy_factors, actions, session.ref)
            # The policy may grant privilege after the transition refreshes the timers.
            self._lightweight_at = self.strategy.next_lightweight_check_at(self.strategy_factors)
            if not admitted:
                return False
        self.request_pool.grant(request_id, self._replica_id)
        taken = self.request_pool.take(request_id)
        if taken is None:
            raise RuntimeError("admitted request has no queue entry")
        self._note_dispatched(taken[0])
        return True

    def _record_arrival(
        self,
        session: AgentSession,
        created: bool,
        request_id: str,
        prompt_tokens: int,
        retained_request: RetainedRequestT,
    ) -> None:
        if (
            session.blocked_on_child
            and session.state is ProgramState.ACTIVE
            and session.status is ProgramStatus.ACTING
        ):
            self._transition(
                TransitionRequest(TransitionKind.PAUSE, session.ref, "blocked_on_child")
            ).ensure_applied()
        prior_status = session.set_status(ProgramStatus.REASONING)
        now = time.monotonic()
        if created:
            self._activity[session.ref] = _Activity(prefix_anchor=now)
        context = session.tokens.estimated_context_tokens
        prompt = max(0, prompt_tokens)
        self._request_bindings[request_id] = _Attempt(
            session=session,
            prompt=prompt,
            arrived=now,
            previous_context=context,
            return_gap=self._activity[session.ref].register(request_id, now),
            tracks_prefix=session.state is ProgramState.PAUSED,
        )
        session.tokens = replace(session.tokens, estimated_context_tokens=max(context, prompt))
        self.request_pool.append(QueuedRequest(request_id, session.ref, now, retained_request))
        self._notify_status(session, prior_status, "request_started")

    def admit_native_fallback(self, request_id: str, *, reason: str) -> bool:
        item = self.request_pool.waiting(request_id)
        if item is None:
            return False
        session = self.registry.require(item.program)
        if session.blocked_on_child:
            return False
        if session.state is ProgramState.PAUSED:
            result = self._transition(
                TransitionRequest(TransitionKind.RESUME, session.ref, reason, self._replica_id),
                request_id=request_id,
            )
            if not result.applied:
                raise RuntimeError(f"cannot release {request_id} to native queue: {result.reason}")
        else:
            self.request_pool.grant(request_id, self._replica_id)
        self._dirty = True
        return True

    def schedule_cycle(self, replica_load: ReplicaKVLoad) -> None:
        self._set_load(replica_load)
        now = time.monotonic()
        if not self.needs_schedule_cycle(now):
            return
        shared_prefixes = {}
        if self._shared_prefix_supported:
            # A hit on a free block reduces prefill work but still occupies KV capacity.
            # Recheck ownership even while the compute estimate is in its cooldown.
            for item, refresh_at in self._prefix_waiters():
                prefix = self._observe_prefix(item.retained_request)
                if prefix is not None:
                    shared_prefixes[item.request_id] = prefix.shared_tokens
                    if refresh_at is None or refresh_at <= now:
                        self.on_prefix_cache_observation(item.request_id, prefix.cached_tokens)
        snapshot = self._snapshot(now=now, shared_prefixes=shared_prefixes)
        changes = TransitionController(self._transition)
        factors = self.strategy_factors
        # Refresh placement between steps using the same KV observation.
        for step in (self.strategy.schedule_resume, self.strategy.repair_capacity):
            snapshot = self._after_placement(snapshot, changes)
            step(snapshot, factors, changes)

        deadline = self._deadline
        if deadline is not None and now >= deadline:
            snapshot = self._after_placement(snapshot, changes)
            self.strategy.handle_scheduled_check(snapshot, factors, changes)
        self._periodic_at = now + self._schedule_interval_seconds
        self._dirty = False
        self._refresh_timers()

    def _note_dispatched(self, entry: QueuedRequest[RetainedRequestT]) -> None:
        attempt = self._request_bindings.get(entry.request_id)
        if attempt is not None:
            attempt.queue_wait = max(0.0, time.monotonic() - attempt.arrived)

    def consume_admitted_requests(self) -> tuple[tuple[QueuedRequest[RetainedRequestT], str], ...]:
        batch = self.request_pool.drain()
        for entry, _ in batch:
            self._note_dispatched(entry)
        return batch

    def on_stream_output(self, request_id: str, total_output_tokens: int) -> None:
        attempt = self._request_bindings.get(request_id)
        if attempt is not None and total_output_tokens > attempt.generated:
            attempt.generated = total_output_tokens
            if attempt.first_output is None:
                attempt.first_output = time.monotonic()

    def on_prefill_scheduled(self, request_id: str, end: int, *, restarted: bool) -> None:
        attempt = self._request_bindings.get(request_id)
        if attempt is not None:
            attempt.record_scheduled_prefill(end, restarted=restarted)

    def on_prefix_cache_observation(
        self,
        request_id: str,
        hit: int,
        *,
        from_prefill: bool = False,
        ownership: PrefixCacheObservation | None = None,
    ) -> None:
        attempt = self._request_bindings.get(request_id)
        if attempt is None:
            return
        cached = attempt.record_prefix_hit(hit, from_prefill=from_prefill, ownership=ownership)
        session = attempt.session
        if attempt.tracks_prefix and (from_prefill or (
            session.state is ProgramState.PAUSED and self._first_waiting_id(session.ref) == request_id
        )):
            self._refresh_session_prefix(session, request_id, cached, from_prefill=from_prefill)

    def _refresh_session_prefix(
        self, session: AgentSession, request_id: str, cached: int, *, from_prefill: bool,
    ) -> None:
        expires_at = session.tokens.prefix_fresh_until_monotonic_s
        if not from_prefill and expires_at is not None and expires_at > time.monotonic():
            return
        activity = self._activity[session.ref]
        arrival = activity.inflight[request_id]
        if arrival < activity.latest_prefix_arrival:
            return
        activity.latest_prefix_arrival = arrival
        session.tokens = replace(
            session.tokens,
            cached_prefix_tokens=cached,
            prefix_fresh_until_monotonic_s=(
                activity.prefix_anchor + max(0.0, self._prefix_freshness_seconds())
            ),
            source=TokenObservationSource.MIXED,
        )

    def _prefix_freshness_seconds(self) -> float:
        """Estimate how long the replica's shared prefix observation stays useful."""
        config = self.strategy.config
        stats = self.strategy_factors.global_factors
        churn_per_round = stats.avg_cache_churn_tokens_per_round
        if not stats.request_window_complete or churn_per_round <= 0:
            return config.shared_prefix_freshness_warmup_seconds
        running = self.registry.count_active_reasoning(self._replica_id)
        if running == 0:
            return config.shared_prefix_freshness_warmup_seconds
        turnover_tokens = config.shared_prefix_freshness_kv_turnovers * self.replica_load.capacity.total_tokens
        return turnover_tokens * stats.avg_request_latency_seconds / running / churn_per_round

    def _take_attempt(self, request_id: str) -> _Attempt | None:
        attempt = self._request_bindings.pop(request_id, None)
        self._dirty |= attempt is not None
        return attempt

    def on_request_completion(self, request_id: str, total_tokens: int) -> None:
        attempt = self._take_attempt(request_id)
        if attempt is None:
            return
        session = attempt.session
        activity = self._activity[session.ref]
        now = time.monotonic()
        context_tokens = None
        latest_round = activity.finish(request_id, now)
        if latest_round:
            # A newer pending round already contributed its prompt at arrival.
            pending_prompt_tokens = max((
                self._request_bindings[pending_id].prompt
                for pending_id, arrival in activity.inflight.items()
                if arrival > activity.latest_completed_arrival
            ), default=0)
            context_tokens = max(total_tokens, pending_prompt_tokens)
        still_running = self._has_dispatched_request(activity)
        prior_status = session.finish_round(context_tokens, now, still_running=still_running)
        active = sum(view.state is ProgramState.ACTIVE for view in self.registry.views())
        facts = attempt.usage(now, total_tokens)
        facts.update(active_programs=active, waiting_programs=len(self._activity) - active, latest_round=latest_round)
        self._publish(
            session,
            SchedulingEventKind.REQUEST_FINISHED,
            "request_completed",
            prior_status=prior_status,
            **facts,
        )
        if self._release_terminal(session, activity):
            return
        if activity.inflight and not still_running:
            self._requeue_retained(session)
            return
        if session.marked_for_pause and session.status is ProgramStatus.ACTING:
            self._transition(TransitionRequest(TransitionKind.PAUSE, session.ref, "marked_pause_completion"))
            return
        self.strategy.handle_request_completion(
            self._snapshot(), self.strategy_factors, TransitionController(self._transition), session.ref
        )

    def _reset_waiting_prefix(self, session: AgentSession, request_id: str) -> None:
        self._request_bindings[request_id].tracks_prefix = True
        self._activity[session.ref].prefix_anchor = time.monotonic()
        session.tokens = replace(
            session.tokens,
            cached_prefix_tokens=0,
            prefix_fresh_until_monotonic_s=None,
        )

    def _requeue_retained(self, session: AgentSession) -> None:
        head = self._first_waiting_id(session.ref)
        assert head is not None
        reason = "retained_request_pending"
        self._reset_waiting_prefix(session, head)
        self._transition(TransitionRequest(TransitionKind.PAUSE, session.ref, reason)).ensure_applied()
        prior_status = session.set_status(ProgramStatus.REASONING)
        self._notify_status(session, prior_status, reason)
        self.strategy.queue_pending_request(
            self._snapshot(), self.strategy_factors, TransitionController(self._transition), session.ref, reason
        )
        self._periodic_at = 0.0

    def _release_terminal(self, session: AgentSession, activity: _Activity) -> bool:
        if activity.inflight or not activity.terminal or session.status is not ProgramStatus.ACTING:
            return False
        result = self._transition(
            TransitionRequest(TransitionKind.RELEASE, session.ref, "api_terminal_response")
        )
        self._dirty |= result.applied
        return result.applied

    def on_response_completion(self, program_id: str, request_id: str, lifecycle: ProgramLifecycle) -> bool:
        if lifecycle is not ProgramLifecycle.TERMINAL:
            return False
        session = self.registry.find(program_id)
        if session is None:
            return False
        activity = self._activity[session.ref]
        if not activity.accepts_terminal(request_id):
            return False
        activity.terminal = True
        return self._release_terminal(session, activity)

    def cancel_request(self, request_id: str) -> QueuedRequest[RetainedRequestT] | None:
        attempt = self._request_bindings.get(request_id)
        head_cancelled = attempt is not None and (
            attempt.session.state is ProgramState.PAUSED
            and self._first_waiting_id(attempt.session.ref) == request_id
        )
        queued = self.request_pool.remove(request_id)
        attempt = self._take_attempt(request_id)
        self._dirty |= queued is not None
        if attempt is None:
            return queued
        session = attempt.session
        activity = self._activity[session.ref]
        activity.inflight.pop(request_id, None)
        if activity.inflight:
            if session.state is ProgramState.ACTIVE and not self._has_dispatched_request(activity):
                prior = session.set_status(ProgramStatus.ACTING)
                self._notify_status(session, prior, "request_cancelled")
                self._requeue_retained(session)
            elif head_cancelled and (head := self._first_waiting_id(session.ref)) is not None:
                self._reset_waiting_prefix(session, head)
            return queued
        prior = session.set_status(ProgramStatus.ACTING)
        self._notify_status(session, prior, "request_cancelled")
        self._transition(TransitionRequest(TransitionKind.RELEASE, session.ref, "request_cancelled"))
        return queued
