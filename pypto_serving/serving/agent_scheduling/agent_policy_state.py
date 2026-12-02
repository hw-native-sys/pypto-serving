# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""State exchanged between replica admission and the adaptive policy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pypto_serving.serving.agent_scheduling.agent_capacity import ReplicaKVLoad


class ProgramState(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    TERMINATED = "terminated"


class ProgramStatus(str, Enum):
    ACTING = "acting"
    REASONING = "reasoning"


class ProgramLifecycle(str, Enum):
    UNKNOWN = "unknown"
    CONTINUE = "continue"
    TERMINAL = "terminal"


class TokenObservationSource(str, Enum):
    ROUTER_ESTIMATE = "router_estimate"
    MIXED = "mixed"


@dataclass(frozen=True, order=True)
class ProgramRef:
    program_id: str
    generation: int


@dataclass(frozen=True)
class ProgramTokenObservation:
    estimated_context_tokens: int
    cached_prefix_tokens: int = 0
    # Only populated in a decision snapshot when live ownership is known.
    shared_prefix_tokens: int = 0
    prefix_fresh_until_monotonic_s: float | None = None
    source: TokenObservationSource = TokenObservationSource.ROUTER_ESTIMATE
    observed_at_monotonic_s: float | None = None


@dataclass(frozen=True)
class ProgramView:
    ref: ProgramRef
    tokens: ProgramTokenObservation
    state: ProgramState
    status: ProgramStatus
    backend_id: str | None = None
    task_id: str | None = None
    parent_program_id: str | None = None
    blocked_on_child: bool = False
    step_count: int = 0
    wait_started_at_monotonic_s: float | None = None
    marked_for_pause: bool = False


@dataclass(frozen=True)
class SchedulingSnapshot:
    replica: ReplicaKVLoad
    programs: tuple[ProgramView, ...]
    observed_at_monotonic_s: float
    waiting_programs: tuple[ProgramRef, ...]
    _sessions: dict[ProgramRef, ProgramView] = field(init=False, repr=False, compare=False)

    @property
    def backend_id(self) -> str:
        return self.replica.replica_id

    def __post_init__(self) -> None:
        sessions = {session.ref: session for session in self.programs}
        if len(sessions) != len(self.programs) or not sessions.keys() >= set(self.waiting_programs):
            raise ValueError("inconsistent live and waiting session references")
        object.__setattr__(self, "_sessions", sessions)

    def program(self, ref: ProgramRef) -> ProgramView | None:
        return self._sessions.get(ref)


@dataclass(frozen=True)
class ResumeWaitEstimate:
    started_at: float
    timeout_seconds: float
    active_remaining_rounds: float = 0.0
    pool_remaining_rounds: float = 0.0
    request_throughput_per_second: float = 0.0


class SchedulingEventKind(str, Enum):
    REQUEST_PENDING = "request_pending"
    REQUEST_ADMITTED = "request_admitted"
    REQUEST_FINISHED = "request_finished"
    PROGRAM_STATUS_CHANGED = "program_status_changed"
    PROGRAM_PAUSED = "program_paused"
    PROGRAM_MARKED_FOR_PAUSE = "program_marked_for_pause"
    PROGRAM_RESUMED = "program_resumed"
    PROGRAM_RELEASED = "program_released"


DiagnosticValue = str | int | float | bool | None


@dataclass(frozen=True)
class SchedulingEvent:
    kind: SchedulingEventKind
    occurred_at_monotonic_s: float
    reason: str
    program: ProgramRef
    previous_state: ProgramState | None = None
    current_state: ProgramState | None = None
    previous_status: ProgramStatus | None = None
    current_status: ProgramStatus | None = None
    fields: dict[str, DiagnosticValue] = field(default_factory=dict)
    resume_wait: ResumeWaitEstimate | None = None

    def field(self, name: str) -> DiagnosticValue:
        return self.fields.get(name)


class TransitionKind(str, Enum):
    ADMIT = "admit"
    RESUME = "resume"
    QUEUE = "queue"
    PAUSE = "pause"
    MARK_FOR_PAUSE = "mark_for_pause"
    RELEASE = "release"

    @property
    def event(self) -> SchedulingEventKind:
        return {
            TransitionKind.ADMIT: SchedulingEventKind.REQUEST_ADMITTED,
            TransitionKind.RESUME: SchedulingEventKind.PROGRAM_RESUMED,
            TransitionKind.QUEUE: SchedulingEventKind.REQUEST_PENDING,
            TransitionKind.PAUSE: SchedulingEventKind.PROGRAM_PAUSED,
            TransitionKind.MARK_FOR_PAUSE: SchedulingEventKind.PROGRAM_MARKED_FOR_PAUSE,
            TransitionKind.RELEASE: SchedulingEventKind.PROGRAM_RELEASED,
        }[self]


@dataclass(frozen=True)
class TransitionRequest:
    kind: TransitionKind
    program: ProgramRef
    reason: str
    backend_id: str | None = None
    resume_wait: ResumeWaitEstimate | None = None


@dataclass(frozen=True)
class TransitionResult:
    kind: TransitionKind
    program: ProgramRef
    applied: bool
    reason: str

    def ensure_applied(self) -> None:
        if self.applied:
            return
        raise RuntimeError(f"Progress-TTL could not {self.kind.value} {self.program}: {self.reason}")


class TransitionController:
    """Report which live placements changed during a single policy pass."""

    def __init__(self, apply_transition: Callable[[TransitionRequest], TransitionResult]) -> None:
        self._apply = apply_transition
        self._changed: set[ProgramRef] = set()

    def take_changed_sessions(self) -> set[ProgramRef]:
        changed, self._changed = self._changed, set()
        return changed

    def apply(
        self,
        kind: TransitionKind,
        ref: ProgramRef,
        *,
        reason: str,
        backend_id: str | None = None,
    ) -> TransitionResult:
        return self.execute(TransitionRequest(kind, ref, reason, backend_id))

    def execute(self, request: TransitionRequest) -> TransitionResult:
        result = self._apply(request)
        if result.applied and request.kind is not TransitionKind.QUEUE:
            self._changed.add(request.program)
        return result
