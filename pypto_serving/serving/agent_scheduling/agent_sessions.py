# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Track live agent sessions within a serving replica."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import count

from pypto_serving.serving.agent_scheduling.agent_identity import AgentIdentity
from pypto_serving.serving.agent_scheduling.agent_policy_state import (
    ProgramRef,
    ProgramState,
    ProgramStatus,
    ProgramTokenObservation,
    ProgramView,
)


@dataclass
class AgentSession:
    ref: ProgramRef
    tokens: ProgramTokenObservation
    state: ProgramState = ProgramState.PAUSED
    status: ProgramStatus = ProgramStatus.REASONING
    backend_id: str | None = None
    task_id: str | None = None
    parent_program_id: str | None = None
    blocks_parent: bool = False
    blocked_on_child: bool = False
    step_count: int = 0
    marked_for_pause: bool = False

    def to_view(self) -> ProgramView:
        return ProgramView(**{name: getattr(self, name) for name in _VIEW_FIELDS})

    def set_placement(self, state: ProgramState, backend_id: str | None = None) -> None:
        self.state = state
        self.backend_id = backend_id
        self.marked_for_pause = False

    def set_status(self, phase: ProgramStatus) -> ProgramStatus:
        previous, self.status = self.status, phase
        return previous

    def finish_round(self, context_tokens: int | None, observed_at: float, *, still_running: bool) -> ProgramStatus:
        self.step_count += 1
        if context_tokens is not None:
            self.tokens = replace(
                self.tokens, estimated_context_tokens=context_tokens, observed_at_monotonic_s=observed_at
            )
        return self.set_status(ProgramStatus.REASONING if still_running else ProgramStatus.ACTING)

    def terminate(self) -> None:
        self.state = ProgramState.TERMINATED
        self.backend_id = None
        self.blocked_on_child = False


_VIEW_FIELDS = tuple(
    name for name in ProgramView.__dataclass_fields__ if name != "wait_started_at_monotonic_s"
)


class AgentSessionRegistry:
    """Own live sessions and update parent wait state when child links change."""

    def __init__(self) -> None:
        self._by_id: dict[str, AgentSession] = {}
        self._generation = count()
        self._blockers: dict[str, set[ProgramRef]] = {}

    @property
    def has_programs(self) -> bool:
        return bool(self._by_id)

    def find(self, program_id: str) -> AgentSession | None:
        return self._by_id.get(program_id)

    def is_blocked_on_child(self, program_id: str) -> bool:
        return program_id in self._blockers

    def get(self, ref: ProgramRef) -> AgentSession | None:
        session = self.find(ref.program_id)
        if session is None or session.ref != ref:
            return None
        return session

    def require(self, ref: ProgramRef) -> AgentSession:
        session = self.get(ref)
        if session is None:
            raise LookupError(f"Agent session {ref.program_id}@{ref.generation} is no longer live")
        return session

    def views(self) -> tuple[ProgramView, ...]:
        return tuple(session.to_view() for _, session in sorted(self._by_id.items()))

    def count_active_reasoning(self, backend_id: str) -> int:
        return sum(
            session.backend_id == backend_id
            and session.state is ProgramState.ACTIVE
            and session.status is ProgramStatus.REASONING
            for session in self._by_id.values()
        )

    def materialize(self, identity: AgentIdentity) -> tuple[AgentSession, bool]:
        session = self.find(identity.program_id)
        created = session is None
        if (
            session is not None
            and identity.task_id is not None
            and not identity.task_id_is_inferred
            and session.task_id not in (None, identity.task_id)
        ):
            raise ValueError("task_id cannot change within one Program generation")
        parent = identity.parent_program_id
        # Header defaults fill in missing lineage without replacing a live link.
        update_parent = parent is not None and (
            not identity.parent_is_inferred or session is None or session.parent_program_id in (None, parent)
        )
        blocks_parent = identity.blocks_parent
        if blocks_parent is None:
            blocks_parent = session is not None and session.parent_program_id == parent and session.blocks_parent
        if update_parent and blocks_parent:
            self._check_blocking_cycle(identity.program_id, parent)
        if session is None:
            session = AgentSession(
                ref=ProgramRef(identity.program_id, next(self._generation)),
                tokens=ProgramTokenObservation(estimated_context_tokens=0),
            )
            self._by_id[identity.program_id] = session
            self._sync_blockers(identity.program_id)
        if session.task_id is None:
            session.task_id = identity.task_id
        if update_parent:
            self._set_parent(session, parent, blocks_parent)
        return session, created

    def _check_blocking_cycle(self, program_id: str, parent: str | None) -> None:
        while parent is not None:
            if parent == program_id:
                raise ValueError("blocking parent relationships cannot form a cycle")
            ancestor = self.find(parent)
            parent = ancestor.parent_program_id if ancestor is not None and ancestor.blocks_parent else None

    def release(self, ref: ProgramRef) -> AgentSession | None:
        session = self.get(ref)
        if session is None:
            return None

        del self._by_id[ref.program_id]
        parent = session.parent_program_id
        if parent is not None and session.blocks_parent:
            self._remove_blocker(parent, ref)
        # Unlinking a child also removes its entry from this session's blocker set.
        for child in tuple(self._blockers.get(ref.program_id, ())):
            self._set_parent(self.require(child), None, False)
        session.terminate()
        return session

    def _set_parent(self, session: AgentSession, parent: str | None, blocks: bool) -> None:
        previous = session.parent_program_id if session.blocks_parent else None
        session.parent_program_id = parent
        session.blocks_parent = blocks
        current = parent if blocks else None
        if previous == current:
            return
        if previous is not None:
            self._remove_blocker(previous, session.ref)
        if current is not None:
            self._blockers.setdefault(current, set()).add(session.ref)
            self._sync_blockers(current)

    def _remove_blocker(self, parent: str, child: ProgramRef) -> None:
        blockers = self._blockers[parent]
        blockers.remove(child)
        if not blockers:
            del self._blockers[parent]
        self._sync_blockers(parent)

    def _sync_blockers(self, parent: str) -> None:
        session = self._by_id.get(parent)
        if session is not None:
            session.blocked_on_child = self.is_blocked_on_child(parent)
