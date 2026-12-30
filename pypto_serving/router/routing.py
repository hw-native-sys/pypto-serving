# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Where a conversation goes, and whether its replica is still alive.

The serving prefix cache is per replica, and its block hashes cover the prompt
at admission, so turn N's answer enters the cache as part of turn N+1's prompt.
Sending consecutive turns to the same replica is what makes turn N+1 re-prefill
only the new text.

Session expiry drops the *pin*, never KV: blocks are keyed by content and shared
between conversations, so there is nothing per-session to evict.

Load is counted as outstanding requests the router itself dispatched -- it never
tokenizes, so it has no token estimate, and it sees every request.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

from pypto_serving.router.config import ReplicaSpec, RouterConfig
from .http import is_router_side_failure

logger = logging.getLogger(__name__)

# Consecutive failed probes before a replica leaves rotation. One blip should not
# depin every session; recovery is immediate on the first success.
UNHEALTHY_THRESHOLD = 2

# Hard ceiling on one health cycle. A probe that never completes would otherwise
# stop the single poller and leave every replica's readiness frozen until the
# process exits. The per-probe HTTP timeouts are not a substitute: a stalled
# client call can block the whole cycle before its own timeout fires.
HEALTH_CYCLE_DEADLINE_SECONDS = 10.0

# Session ids are client-supplied, so the directory is an unbounded map keyed by
# untrusted input until its entries expire. Cap it and evict least-recently-used
# pins: losing a pin costs one prefill, unbounded growth costs the process.
DEFAULT_MAX_SESSIONS = 100_000


class NoReplicaAvailable(RuntimeError):
    """Raised when every replica in the table is unroutable."""


class RoundRobin:
    """Rotate over fixed candidate positions, skipping unavailable (None) entries."""

    def __init__(self):
        self.cursor = 0

    def select(self, candidates):
        for offset in range(len(candidates)):
            index = (self.cursor + offset) % len(candidates)
            if candidates[index] is not None:
                self.cursor = (index + 1) % len(candidates)
                return candidates[index], "round_robin"
        raise NoReplicaAvailable("no compatible healthy routing candidate")


class LeastLoaded:
    """Choose from eligible replicas without changing pins or request counters."""

    def select(self, candidates, *, pinned, slack, cursor, count):
        least = min(candidates, key=lambda s: (s.outstanding, (s.index - cursor) % count, s.index))
        if pinned is not None and pinned.outstanding <= least.outstanding + slack:
            return pinned, "session_affinity"
        return least, "affinity_slack" if pinned is not None else "least_outstanding"


def new_session_id() -> str:
    return uuid.uuid4().hex


class SessionDirectory:
    """Maps a conversation id to the replica holding its KV.

    The clock is injectable so expiry is testable without sleeping.
    """

    def __init__(self, ttl_seconds: float, *, clock: Callable[[], float] = time.monotonic,
                 max_sessions: int = DEFAULT_MAX_SESSIONS) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self._ttl = ttl_seconds
        self._clock = clock
        self._max = max_sessions
        # Ordered by recency of pin, so eviction is a popitem from the front.
        self._pins: OrderedDict[str, tuple[str, float]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._pins)

    def lookup(self, session_id: str) -> str | None:
        """Return the pinned replica name, dropping the pin if it has expired."""
        pin = self._pins.get(session_id)
        if pin is None:
            return None
        name, last_seen = pin
        if self._clock() - last_seen > self._ttl:
            del self._pins[session_id]
            return None
        return name

    def pin(self, session_id: str, replica_name: str) -> None:
        self._pins[session_id] = (replica_name, self._clock())
        self._pins.move_to_end(session_id)
        if len(self._pins) > self._max:
            self.sweep()
        while len(self._pins) > self._max:
            evicted, _ = self._pins.popitem(last=False)
            logger.debug("session directory full; evicted the least-recent pin %s", evicted)

    def forget(self, session_id: str) -> None:
        self._pins.pop(session_id, None)

    def clear(self) -> int:
        """Drop every pinned session and return how many were cleared."""
        count = len(self._pins)
        self._pins.clear()
        return count

    def forget_replica(self, replica_name: str) -> int:
        """Drop every pin to one replica, returning how many were dropped.

        Used when a replica starts draining: its sessions should re-route on
        their next turn instead of waiting out the TTL pointing at something
        that is going away.
        """
        stale = [sid for sid, (name, _) in self._pins.items() if name == replica_name]
        for session_id in stale:
            del self._pins[session_id]
        return len(stale)

    def sweep(self) -> int:
        """Drop every expired pin. Lookup only expires pins it touches, so this
        bounds the memory held by sessions that are never seen again."""
        now = self._clock()
        expired = [sid for sid, (_, seen) in self._pins.items() if now - seen > self._ttl]
        for session_id in expired:
            del self._pins[session_id]
        return len(expired)


@dataclass
class ReplicaState:
    """Mutable routing state for one replica."""

    spec: ReplicaSpec
    # Carried explicitly: the rotating tiebreak needs it, and looking it up by
    # value would rely on dataclass equality.
    index: int = 0
    outstanding: int = 0
    routed: int = 0
    # Statically configured replicas start routable: one that is still loading
    # refuses the connection anyway, and the first probe corrects an optimistic
    # guess quickly. A replica the router launches is added with ready=False,
    # because it provably cannot serve for the minutes its model takes to load.
    ready: bool = True
    failures: int = 0
    # Excluded from routing while it finishes what it already has.
    draining: bool = False
    # True only for replicas this router started, and so may stop.
    owned: bool = False
    # Whether this replica has ever reported ready. It is the only thing that
    # separates one that died from one that has not finished loading: both are
    # unroutable entries with everything else identical.
    ever_ready: bool = False

    def __post_init__(self) -> None:
        # A statically configured replica starts routable, so it counts as
        # having been ready: one that never answers has to read as failed
        # rather than as forever starting.
        self.ever_ready = self.ready

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def routable(self) -> bool:
        return self.ready and not self.draining

    @property
    def phase(self) -> str:
        """``starting``, ``ready``, ``draining`` or ``failed``."""
        if self.draining:
            return "draining"
        if self.ready:
            return "ready"
        return "failed" if self.ever_ready else "starting"


@dataclass
class RoutingDecision:
    replica: ReplicaSpec
    affinity_hit: bool
    reason: str


class ReplicaRegistry:
    """Owns replica state, picks a replica per request, and counts what happened."""

    def __init__(self, config: RouterConfig, sessions: SessionDirectory) -> None:
        self._config = config
        self._sessions = sessions
        self._states = [ReplicaState(spec=spec, index=i, ready=spec.role == "replica")
                        for i, spec in enumerate(config.replicas)]
        self._by_name = {state.name: state for state in self._states}
        # Rotating tiebreak, matching AsyncLLMEngine._select_replica: equal-load
        # replicas are taken in turn instead of always the lowest index.
        self._route_counter = 0
        self._routed = 0
        self.affinity_hits = 0
        self.rejected = 0
        self.policy = LeastLoaded()

    @property
    def states(self) -> tuple[ReplicaState, ...]:
        return tuple(self._states)

    def state(self, name: str) -> ReplicaState | None:
        return self._by_name.get(name)

    def ready_count(self) -> int:
        return sum(1 for state in self._states if state.routable)

    def failed_count(self) -> int:
        """Replicas that were serving and are not any more."""
        return sum(1 for state in self._states if state.phase == "failed")

    def candidates(self, role: str) -> tuple[ReplicaState, ...]:
        return tuple(state for state in self._states if state.routable and state.spec.role == role)

    def total_routed(self) -> int:
        return self._routed

    def record_route(self, *names: str, new_request: bool = True) -> None:
        """Count a client request once, with a dispatch on each selected node."""
        self._routed += int(new_request)
        for name in names:
            self._by_name[name].routed += 1

    def add(self, spec: ReplicaSpec, *, ready: bool = False, owned: bool = False) -> ReplicaState:
        """Register a replica at runtime.

        Appending keeps the rotating tiebreak honest for free: both sites that
        use ``index`` recompute the modulus from the live list, so an index of
        ``len(states)`` stays inside it.

        Defaults to ``ready=False`` — a launched replica cannot serve until its
        model is loaded, and the health poller is what promotes it.
        """
        if spec.name in self._by_name:
            raise ValueError(f"replica {spec.name!r} is already registered")
        state = ReplicaState(
            spec=spec, index=len(self._states), ready=ready, owned=owned,
        )
        self._states.append(state)
        self._by_name[state.name] = state
        logger.info(
            "registered replica %s at %s (%s, %s)",
            state.name, spec.base_url,
            "ready" if ready else "starting",
            "owned" if owned else "external",
        )
        return state

    def remove(self, name: str) -> ReplicaState | None:
        """Drop a replica and reindex the rest.

        Reindexing is the point: leaving gaps makes ``(index - counter) % count``
        alias two replicas onto the same tiebreak slot, which is unfair rather
        than wrong, but silently so.
        """
        state = self._by_name.pop(name, None)
        if state is None:
            return None
        self._states = [existing for existing in self._states if existing.name != name]
        for position, existing in enumerate(self._states):
            existing.index = position
        if self._states:
            self._route_counter %= len(self._states)
        else:
            self._route_counter = 0
        self._sessions.forget_replica(name)
        logger.info("removed replica %s", name)
        return state

    def set_draining(self, name: str, draining: bool) -> None:
        """Take a replica out of routing without dropping its in-flight work.

        Pins are released at the same moment: a session whose replica is going
        away should re-route on its next turn rather than wait out the TTL.
        """
        state = self._by_name.get(name)
        if state is None or state.draining == draining:
            return
        state.draining = draining
        if draining:
            self._sessions.forget_replica(name)
        logger.info("replica %s is %s", name, "draining" if draining else "routable again")

    def set_ready(self, name: str, ready: bool) -> None:
        state = self._by_name.get(name)
        if state is None:
            return
        if ready:
            # Recorded before the unchanged-value return below, which a replica
            # that is already ready takes every single poll.
            state.ever_ready = True
        if state.ready == ready:
            return
        state.ready = ready
        logger.info("replica %s is now %s", name, "routable" if ready else "unroutable")

    def acquire(self, *names: str):
        """Count dispatches once; return an idempotent release bound to these node instances."""
        pending = {name: self._by_name[name] for name in names}
        for state in pending.values():
            state.outstanding += 1
        def release(name=None):
            for key in tuple(pending) if name is None else (name,):
                state = pending.pop(key, None)
                if state is not None:
                    state.outstanding -= 1
        return release

    def select(self, session_id: str) -> RoutingDecision:
        """Pick a replica for this session and record the pin.

        Affinity is a preference, not an invariant: prefix blocks are evictable,
        so a hit is never guaranteed, and the one prefill it saves is worth less
        than an unbounded wait behind a saturated replica.
        """
        candidates = tuple(state for state in self._states if state.routable and state.spec.role == "replica")
        if not candidates:
            self.rejected += 1
            raise NoReplicaAvailable("no routable replica")

        pinned = self._by_name.get(self._sessions.lookup(session_id) or "")
        if not any(pinned is state for state in candidates):
            pinned = None
        chosen, reason = self.policy.select(candidates, pinned=pinned, slack=self._config.affinity_slack,
                                            cursor=self._route_counter, count=len(self._states))
        if not any(chosen is state for state in candidates):
            raise NoReplicaAvailable("policy selected an ineligible replica")
        affinity_hit = chosen is pinned

        if not affinity_hit:
            # Only advance the rotation when load decided the route, so a stream
            # of affine requests does not skew the tiebreak.
            self._route_counter = (chosen.index + 1) % len(self._states)

        self._sessions.pin(session_id, chosen.name)
        self.record_route(chosen.name)
        self.affinity_hits += affinity_hit
        return RoutingDecision(replica=chosen.spec, affinity_hit=affinity_hit, reason=reason)


class HealthMonitor:
    """Polls readiness and keeps the registry in step.

    A replica still loading refuses the connection outright (uvicorn binds only
    after the engine starts), while a 503 means the process is up but its worker
    or engine loop is gone. Both are unroutable.
    """

    def __init__(self, config: RouterConfig, registry: ReplicaRegistry,
                 sessions: SessionDirectory, client, *, probe=None) -> None:
        self._config = config
        self._registry = registry
        self._sessions = sessions
        self._client = client
        self._probe_callback = probe
        self._task: asyncio.Task | None = None
        self._probes: dict[int, asyncio.Task] = {}

    async def start(self, *, probe_first: bool = False) -> None:
        if self._task is None:
            if probe_first:
                await self.probe_once()
            self._task = asyncio.create_task(self._loop(delay_first=probe_first))

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        probes = tuple(self._probes.values())
        for probe in probes:
            probe.cancel()
        await asyncio.gather(*probes, return_exceptions=True)

    async def _loop(self, *, delay_first: bool = False) -> None:
        if delay_first:
            await asyncio.sleep(self._config.health_interval_seconds)
        while True:
            try:
                await self.probe_once()
                self._sessions.sweep()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - the poller must outlive one bad cycle
                logger.exception("health poll cycle failed")
            # wait_for can swallow cancellation when a probe finishes concurrently.
            if self._task is not asyncio.current_task():
                return
            await asyncio.sleep(self._config.health_interval_seconds)

    async def probe_once(self) -> None:
        deadline = max(HEALTH_CYCLE_DEADLINE_SECONDS, 2 * self._config.health_interval_seconds)
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *(asyncio.shield(self.probe_node(state)) for state in self._registry.states),
                    return_exceptions=True,
                ),
                timeout=deadline,
            )
        except asyncio.TimeoutError:
            # Keep the last known state: one stuck probe says nothing about the
            # other replicas, and the next cycle is the recovery path.
            logger.warning("health poll cycle exceeded %.1fs; leaving replica states unchanged", deadline)

    def probe_node(self, state: ReplicaState) -> asyncio.Task:
        """Share an in-flight probe round with the poller and request waiters."""
        # A replacement can reuse the same replica name.
        key = id(state)
        task = self._probes.get(key)
        if task is None:
            task = asyncio.create_task(self._probe(state))
            self._probes[key] = task
            task.add_done_callback(lambda _: self._probes.pop(id(state)))
        return task

    async def _probe(self, state: ReplicaState) -> None:
        healthy = False
        try:
            if self._probe_callback is not None:
                healthy = await self._probe_callback(state.spec)
            else:
                response = await self._client.get(
                    f"{state.spec.base_url}/health", timeout=self._config.connect_timeout_seconds
                )
                healthy = response.status_code == 200
        except Exception as exc:  # noqa: BLE001 - refused and timeout both mean unroutable
            if is_router_side_failure(exc):
                # The probe never left the router, so this cycle saw nothing.
                # Leaving failures and readiness untouched keeps a busy router
                # from demoting -- and, with replacement on, reloading -- a
                # fleet of replicas that are all perfectly healthy.
                logger.warning(
                    "health probe of %s could not be sent: %s; leaving its state alone",
                    state.name, exc,
                )
                return
            logger.debug("health probe of %s failed: %s", state.name, exc)

        if self._registry.state(state.name) is not state:
            return
        if healthy:
            state.failures = 0
            self._registry.set_ready(state.name, True)
            return
        state.failures += 1
        if state.failures >= UNHEALTHY_THRESHOLD:
            self._registry.set_ready(state.name, False)
