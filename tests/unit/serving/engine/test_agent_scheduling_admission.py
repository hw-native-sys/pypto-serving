# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import asyncio
from types import SimpleNamespace
import time

import pytest

from pypto_serving.config.types import GenerateConfig, KVCacheGroupSpec, KVCacheSpec, RuntimeConfig
from pypto_serving.observability import InMemoryStatLogger
from pypto_serving.serving.agent_scheduling.admission import (
    MAX_ADMISSION_WAIT_SECONDS, AgentSchedulingAdmission, AgentSchedulingOptions,
)
from pypto_serving.serving.agent_scheduling.agent_policy_state import ProgramState, ProgramStatus
from pypto_serving.serving.agent_scheduling.agent_identity import AgentIdentity, parse_agent_identity
from pypto_serving.serving.agent_scheduling.agent_ttl import AgentTTLStatistics
from pypto_serving.serving.engine.async_engine import EngineConfig, ReplicaEngineCore
from pypto_serving.serving.memory.kv_cache import KVCacheCapacityObservation, KvCacheManager
from pypto_serving.serving.sched.scheduler import (
    Request, ScheduledRequest, Scheduler, SchedulerConfig, SchedulerOutput,
)


def _admission(
    num_blocks: int = 64, block_size: int = 16, *,
    config: SchedulerConfig | None = None, options: AgentSchedulingOptions | None = None,
) -> AgentSchedulingAdmission:
    manager = KvCacheManager(num_blocks=num_blocks, block_size=block_size)
    return AgentSchedulingAdmission(0, Scheduler(config or SchedulerConfig(), manager), manager, options)


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    return clock


def test_enforce_tracks_immediate_native_request_and_completion() -> None:
    admission = _admission()
    request = Request("first", [1, 2, 3], max_new_tokens=1)
    assert admission.arrive(request, "session-a")
    admission.native.add_request(request)
    assert admission.retained_request_ids == ()
    step = admission.native.schedule()
    admission.native_scheduled(step.scheduled_requests[0])
    admission.native.update_from_output(step, {"first": 4})
    admission.progress(request)
    admission.complete(request)
    assert admission.policy.retained_request_count == 0
    assert admission._sessions == {}


@pytest.mark.parametrize("newer_finishes_first", [False, True])
def test_overlapping_completions_preserve_the_newer_round_context(clock, newer_finishes_first):
    admission = _admission(num_blocks=256)
    older = Request("older", list(range(99)), max_new_tokens=1, output_token_ids=[1])
    newer = Request("newer", list(range(999)), max_new_tokens=1, output_token_ids=[1])
    assert admission.arrive(older, "session-a")
    assert admission.arrive(newer, "session-a")
    session = admission.policy.registry.find("session-a")
    assert session is not None
    first, last = (newer, older) if newer_finishes_first else (older, newer)
    admission.complete(first)
    assert session.tokens.estimated_context_tokens == (1000 if newer_finishes_first else 999)
    assert session.status is ProgramStatus.REASONING
    clock.now += 1
    admission.complete(last)
    assert session.tokens.estimated_context_tokens == 1000
    assert session.tokens.observed_at_monotonic_s == (100.0 if newer_finishes_first else 101.0)
    assert session.step_count == 2
    assert session.status is ProgramStatus.ACTING
    assert admission.observe_lifecycle("session-a", newer.request_id, "terminal")


def test_late_older_completion_starts_idle_ttl_using_the_newer_prompt(clock):
    admission = _admission(num_blocks=1024)
    state = admission.policy.strategy_factors
    stats = state.global_factors
    for index in range(stats.request_window_size):
        warmup = Request(f"warmup-{index}", list(range(1800)), max_new_tokens=1, output_token_ids=[1])
        assert admission.arrive(warmup, "warmup")
        clock.now += 0.1
        admission.complete(warmup)
        assert admission.observe_lifecycle("warmup", warmup.request_id, "terminal")
        stats.observe_continuity(interval_seconds=1.0, cache_miss_impact_seconds=1.0, assigned_ttl_seconds=1.0)
    assert stats.request_window_complete and stats.continuity_window_complete

    older = Request("older", list(range(32)), max_new_tokens=1, output_token_ids=[1])
    newer = Request("newer", list(range(1800)), max_new_tokens=1, output_token_ids=[1])
    assert admission.arrive(older, "session")
    assert admission.arrive(newer, "session")
    session = admission.policy.registry.find("session")
    assert session is not None
    clock.now += 0.1
    admission.complete(newer)
    newer_ttl = state.for_program(session.ref).previous_ttl_seconds
    assert newer_ttl is not None and newer_ttl > 0.1

    clock.now += 0.1
    admission.complete(older)
    timing = state.for_program(session.ref)
    assert timing.last_request_prompt_tokens == 1800
    assert timing.last_request_context_tokens == session.tokens.estimated_context_tokens == 1801
    assert timing.previous_ttl_seconds == newer_ttl
    assert timing.ttl_deadline_monotonic_s == pytest.approx(clock.now + newer_ttl)
    clock.now += 0.1
    assert admission.poll() == []
    assert session.state is ProgramState.ACTIVE



def test_admission_receives_full_agent_lineage() -> None:
    admission = _admission()
    observed = []
    def record_arrival(request_id, identity, *args, **kwargs):
        observed.append(identity)
        return True

    admission.policy.on_request_arrival = record_arrival
    identity = AgentIdentity(
        program_id="run-a:worker", task_id="run-a", parent_program_id="run-a:lead", blocks_parent=True,
    )
    assert admission.arrive(Request("child", [1, 2], max_new_tokens=1), identity)
    assert observed == [identity]
    assert admission._sessions == {"child": "run-a:worker"}


@pytest.mark.parametrize("parent_inflight", [False, True], ids=["idle-parent", "running-parent"])
def test_parent_waits_for_all_blocking_children_even_after_timeouts(clock, monkeypatch, parent_inflight):
    admission = _admission(options=AgentSchedulingOptions(
        force_resume_timeout_min_seconds=1, force_resume_timeout_max_seconds=1,
    ))
    original = Request("original", [1, 2], max_new_tokens=1)
    assert admission.arrive(original, "parent")
    if not parent_inflight:
        admission.complete(original)

    child_requests = [Request(name, [1, 2], max_new_tokens=1) for name in ("child-a", "child-b")]
    for child in child_requests:
        identity = AgentIdentity(child.request_id, parent_program_id="parent", blocks_parent=True)
        assert admission.arrive(child, identity)

    parent = admission.policy.registry.find("parent")
    waiting = Request("parent-next", [3, 4], max_new_tokens=1)
    assert parent.blocked_on_child
    assert not admission.arrive(waiting, "parent")
    if parent_inflight:
        assert parent.state is ProgramState.ACTIVE
        admission.complete(original)
    assert parent.state is ProgramState.PAUSED

    unrelated = Request("unrelated", [5, 6], max_new_tokens=1)
    assert admission.arrive(unrelated, "unrelated")
    for delay in (2, MAX_ADMISSION_WAIT_SECONDS):
        clock.now += delay
        assert admission.poll() == []
        assert parent.state is ProgramState.PAUSED

    monkeypatch.setattr("pypto_serving.serving.agent_scheduling.admission.MAX_RETAINED_REQUESTS", 1)
    overflow = Request("overflow", [7, 8], max_new_tokens=1)
    with pytest.raises(ValueError, match="queue is full for a Program blocked on a child"):
        admission.arrive(overflow, "parent")
    assert admission.retained_request_ids == (waiting.request_id,)

    first, last = child_requests
    admission.complete(first)
    assert not admission.observe_lifecycle("child-a", first.request_id, "continue")
    assert parent.blocked_on_child
    assert admission.observe_lifecycle("child-a", first.request_id, "terminal")
    assert parent.blocked_on_child
    assert admission.poll() == []
    admission.cancel(last.request_id)
    assert not parent.blocked_on_child
    clock.now += 1
    assert admission.poll() == [waiting]
    assert parent.state is ProgramState.ACTIVE


def test_followup_without_explicit_parent_preserves_blocking_relationship():
    admission = _admission()
    assert admission.arrive(Request("parent", [1], max_new_tokens=1), "run-a:alternate")
    child = AgentIdentity("run-a:worker", task_id="run-a", parent_program_id="run-a:alternate", blocks_parent=True)
    assert admission.arrive(Request("child", [2], max_new_tokens=1), child)
    parent = admission.policy.registry.find("run-a:alternate")
    assert parent.blocked_on_child

    assert admission.arrive(Request("no-parent", [3], max_new_tokens=1), AgentIdentity("run-a:worker"))
    inferred = parse_agent_identity(headers={"Session-ID": "run-a", "Thread-ID": "worker"})
    assert inferred.parent_program_id == "run-a:lead"
    assert admission.arrive(Request("inferred-parent", [4], max_new_tokens=1), inferred)
    assert parent.blocked_on_child
    assert admission.policy.registry.find("run-a:worker").parent_program_id == "run-a:alternate"

    repeated = parse_agent_identity(headers={
        "Session-ID": "run-a", "Thread-ID": "worker", "X-Codex-Parent-Thread-ID": "alternate",
    })
    assert admission.arrive(Request("same-parent", [5], max_new_tokens=1), repeated)
    assert parent.blocked_on_child

    nonblocking = AgentIdentity("run-a:worker", parent_program_id="run-a:alternate", blocks_parent=False)
    assert admission.arrive(Request("nonblocking", [6], max_new_tokens=1), nonblocking)
    assert not parent.blocked_on_child


@pytest.mark.parametrize("child_headers", [
    {"X-Claude-Code-Session-Id": "run-a", "X-Claude-Code-Agent-Id": "child"},
    {"Session-ID": "run-a", "Thread-ID": "child", "X-Codex-Parent-Thread-ID": "lead"},
])
def test_header_only_child_does_not_require_terminal_before_parent_can_continue(child_headers):
    admission = _admission()
    parent_id = "run-a:lead"
    child = parse_agent_identity(headers=child_headers)
    assert child.parent_program_id == parent_id
    request = Request("child", [1, 2], max_new_tokens=1)
    assert admission.arrive(request, child)
    admission.complete(request)
    assert admission.policy.registry.find(child.program_id) is not None

    assert admission.arrive(Request("parent", [3, 4], max_new_tokens=1), parent_id)
    assert admission.retained_request_ids == ()


def test_omitting_task_id_preserves_the_registered_task():
    admission = _admission()
    headers = {"X-Session-Id": "header-task"}

    def arrive(request_id, context):
        identity = parse_agent_identity(headers=headers, vllm_xargs={"agentic_context": context})
        return admission.arrive(Request(request_id, [1, 2], max_new_tokens=1), identity)

    program = {"program_id": "header-task:lead"}
    assert arrive("first", {**program, "task_id": "explicit-task"})
    assert arrive("omitted", program)
    assert arrive("null", {**program, "task_id": None})
    assert arrive("headers-only", None)
    session = admission.policy.registry.find(program["program_id"])
    assert session.task_id == "explicit-task"
    with pytest.raises(ValueError, match="task_id cannot change"):
        arrive("conflicting", {**program, "task_id": "different-task"})
    assert session.task_id == "explicit-task"


def test_blocking_parent_cycle_is_rejected_without_changing_live_relationships():
    admission = _admission()
    child = AgentIdentity("child", parent_program_id="parent", blocks_parent=True)
    assert admission.arrive(Request("child-a", [1], max_new_tokens=1), child)
    cycle = AgentIdentity("parent", parent_program_id="child", blocks_parent=True)
    with pytest.raises(ValueError, match="blocking parent relationships cannot form a cycle"):
        admission.arrive(Request("cycle", [2], max_new_tokens=1), cycle)
    assert admission.policy.registry.find("parent") is None
    assert not admission.policy.registry.find("child").blocked_on_child
    assert admission.policy.registry.is_blocked_on_child("parent")


def test_retained_request_is_released_once_by_policy_cycle() -> None:
    admission = _admission()
    request = Request("held", [1, 2, 3], max_new_tokens=1)
    policy = SimpleNamespace(
        on_request_arrival=lambda *args, **kwargs: False,
        run_due_lightweight_checks=lambda *args: None,
        needs_schedule_cycle=lambda *args: True,
        schedule_cycle=lambda *args: None,
        prefix_cache_candidates=lambda: (),
        on_prefix_cache_observation=lambda *args: None,
        consume_admitted_requests=lambda: ((SimpleNamespace(request_id="held"), None),),
        cancel_request=lambda *args: None,
    )
    admission.policy = policy
    assert not admission.arrive(request, "session-a")
    assert "held" not in admission.native.requests
    assert admission.retained_request_ids == ("held",)
    assert admission.poll() == [request]
    assert admission.poll() == []
    assert admission.retained_request_ids == ()
    admission.native.add_request(request)
    assert tuple(admission.native.requests) == ("held",)


def test_capacity_recovery_releases_retained_request_without_one_second_poll_delay(monkeypatch, clock) -> None:
    admission = _admission(1337, 128, config=SchedulerConfig(max_num_running_reqs=16))
    assert admission.policy.strategy.config.resume_capacity_ratio == 1.0
    assert admission.policy._schedule_interval_seconds == 0.02
    capacity = KVCacheCapacityObservation(total_tokens=1024, used_tokens=0, free_tokens=1024)
    monkeypatch.setattr(admission.kv_cache_manager, "observe_capacity", lambda: capacity)
    request = Request("held", list(range(1200)), max_new_tokens=16)
    assert not admission.arrive(request, "session-a")
    assert admission.poll() == []
    capacity = KVCacheCapacityObservation(total_tokens=100_000, used_tokens=0, free_tokens=100_000)
    clock.now += 0.1
    assert admission.poll() == [request]
    assert admission.retained_request_ids == ()


@pytest.mark.parametrize("cancel_first", [False, True])
def test_retained_requests_share_a_session_but_need_separate_kv_budgets(monkeypatch, clock, cancel_first):
    admission = _admission(options=AgentSchedulingOptions(resume_capacity_ratio=1.0))
    native, manager = admission.native, admission.kv_cache_manager
    first = Request("first", list(range(700)), max_new_tokens=2)
    second = Request("second", list(range(1000, 1700)), max_new_tokens=1)
    small = Request("small", list(range(2000, 2032)), max_new_tokens=1)
    with monkeypatch.context() as limited:
        capacity = KVCacheCapacityObservation(total_tokens=1024, used_tokens=800, free_tokens=224)
        limited.setattr(manager, "observe_capacity", lambda: capacity)
        assert not admission.arrive(first, "same-session")
        assert not admission.arrive(second, "same-session")

    assert admission.poll() == [first]
    assert admission.retained_request_ids == ("second",)
    native.add_request(first)
    step = native.schedule()
    admission.native_scheduled(step.scheduled_requests[0])
    native.update_from_output(step, {"first": 3000})
    assert manager.observe_capacity().free_tokens == 320

    clock.now += 1.1
    assert admission.poll() == []
    assert admission.arrive(small, "other-session")
    native.add_request(small)
    step = native.schedule()
    assert "small" in {scheduled.request.request_id for scheduled in step.scheduled_requests}
    if cancel_first:
        native.abort_request("first")
        assert not admission.cancel("first")
    native.update_from_output(step, {"first": 3001, "small": 3002})
    if not cancel_first:
        admission.complete(first)
    admission.complete(small)
    assert admission.poll() == [second]
    assert admission.retained_request_ids == ()


def test_paused_session_without_requests_does_not_queue_a_new_session(clock):
    admission = _admission()
    first = Request("first", list(range(32)), max_new_tokens=1)
    assert admission.arrive(first, "idle-session")
    admission.complete(first)
    clock.now += admission.policy.strategy._ttl_bounds.maximum_seconds + 1
    assert admission.poll() == []
    session = admission.policy.registry.find("idle-session")
    assert session is not None
    assert (session.state, session.status) == (ProgramState.PAUSED, ProgramStatus.ACTING)

    new = Request("new", list(range(100, 132)), max_new_tokens=1)
    assert admission.arrive(new, "new-session")
    assert admission.retained_request_ids == ()


def test_returning_session_checks_the_current_prompt_before_admission(clock):
    admission = _admission(options=AgentSchedulingOptions(resume_capacity_ratio=1.0))
    native, manager = admission.native, admission.kv_cache_manager
    prefix = list(range(640))
    donor = Request("donor", prefix + [640], max_new_tokens=8)
    native.add_request(donor)
    native.update_from_output(native.schedule(), {"donor": 8000})

    previous = Request("previous", prefix + list(range(700, 760)), max_new_tokens=1)
    assert manager.observe_prefix(previous.prompt_token_ids).shared_tokens == 640
    assert admission.arrive(previous, "returning")
    native.add_request(previous)
    step = native.schedule()
    for scheduled in step.scheduled_requests:
        admission.native_scheduled(scheduled)
    native.update_from_output(step, {"donor": 8001, "previous": 8002})
    admission.complete(previous)
    native.abort_request("donor")
    clock.now += admission.policy.strategy._ttl_bounds.maximum_seconds + 1
    assert admission.poll() == []
    session = admission.policy.registry.find("returning")
    assert session is not None and session.state is ProgramState.PAUSED
    assert session.tokens.cached_prefix_tokens == 640

    occupied = manager.allocate_block_ids(32)
    assert occupied and manager.observe_capacity().free_tokens == 512
    new = Request("new", list(range(2000, 2700)), max_new_tokens=1)
    assert manager.observe_prefix(new.prompt_token_ids).cached_tokens == 0
    assert not admission.arrive(new, "returning")
    assert admission.retained_request_ids == ("new",)
    assert session.tokens.cached_prefix_tokens == 0


def test_reclaimable_prefix_hits_still_consume_free_capacity(monkeypatch, clock):
    admission = _admission(options=AgentSchedulingOptions(resume_capacity_ratio=1.0))
    native, manager = admission.native, admission.kv_cache_manager
    requests = []
    for i in range(2):
        tokens = list(range(i * 1000, i * 1000 + 700))
        donor = Request(f"donor-{i}", tokens[:449], max_new_tokens=1)
        native.add_request(donor)
        native.update_from_output(native.schedule(), {donor.request_id: 8000})
        requests.append(Request(f"request-{i}", tokens, max_new_tokens=1))
    for request in requests:
        prefix = manager.observe_prefix(request.prompt_token_ids)
        assert (prefix.cached_tokens, prefix.shared_tokens, prefix.reclaimable_tokens) == (448, 0, 448)
    assert manager.observe_capacity().free_tokens == 1024

    with monkeypatch.context() as pressure:
        pressure.setattr(manager, "observe_capacity", lambda: KVCacheCapacityObservation(1024, 800, 224))
        for request in requests:
            assert not admission.arrive(request, request.request_id)
    assert admission.poll() == requests[:1]
    assert admission.retained_request_ids == (requests[1].request_id,)
    native.add_request(requests[0])
    step = native.schedule()
    scheduled, = step.scheduled_requests
    assert scheduled.num_computed_tokens == 448
    admission.native_scheduled(scheduled)
    native.update_from_output(step, {requests[0].request_id: 8001})
    admission.complete(requests[0])
    assert admission.observe_lifecycle(requests[0].request_id, requests[0].request_id, "terminal")
    clock.now += 1.1
    assert admission.poll() == requests[1:]


def test_waiting_metric_counts_retained_and_native_requests_once(clock):
    admission = _admission()
    engine = ReplicaEngineCore.__new__(ReplicaEngineCore)
    engine.scheduler = admission.native
    engine.kv_cache_manager = admission.kv_cache_manager
    engine._agent_scheduling_admission = admission
    metrics = InMemoryStatLogger("test-model", [0])
    engine.set_stat_logger(metrics, 0)

    request = Request("held", list(range(1200)), max_new_tokens=1)
    assert not admission.arrive(request, "session-a")
    assert not engine.scheduler.waiting
    engine._record_scheduler_stats()
    assert metrics.snapshot()["replicas"][0]["gauges"]["waiting"] == 1

    admission._retained[request.request_id].arrived_at -= MAX_ADMISSION_WAIT_SECONDS + 1
    for admitted in admission.poll():
        engine.scheduler.add_request(admitted)
    assert not admission.retained_request_ids
    engine._record_scheduler_stats()
    assert metrics.snapshot()["replicas"][0]["gauges"]["waiting"] == 1
    engine.scheduler.abort_request(request.request_id)
    assert not admission.cancel(request.request_id)
    engine._record_scheduler_stats()
    assert metrics.snapshot()["replicas"][0]["gauges"]["waiting"] == 0


def test_disconnect_refreshes_the_waiting_metric_for_a_retained_request():
    async def run():
        admission = _admission()
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core.config = EngineConfig(agent_scheduling_mode="enforce")
        core.tokenizer = SimpleNamespace(eos_token_id=0)
        core.scheduler = admission.native
        core.kv_cache_manager = admission.kv_cache_manager
        core._agent_scheduling_admission = admission
        core._request_contexts = {}
        core._pending_free_ids = []
        metrics = InMemoryStatLogger("test-model", [0])
        core.set_stat_logger(metrics, 0)
        queued = asyncio.Event()
        outputs = core.add_request(
            "held", "prompt", GenerateConfig(max_new_tokens=1), prompt_token_ids=list(range(1200)),
            agent_session_id="session", on_queued=queued.set,
        )
        consumer = asyncio.create_task(anext(outputs))
        await asyncio.wait_for(queued.wait(), timeout=1)
        assert metrics.snapshot()["replicas"][0]["gauges"]["waiting"] == 1
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        await outputs.aclose()
        assert not admission.retained_request_ids
        assert not core._pending_free_ids
        assert metrics.snapshot()["replicas"][0]["gauges"]["waiting"] == 0

    asyncio.run(run())




@pytest.mark.parametrize("max_new_tokens", [1, 128])
def test_decode_buffer_respects_context_limit_in_idle_two_context_pool(max_new_tokens) -> None:
    admission = _admission(64, 128, config=SchedulerConfig(max_num_running_reqs=16, max_seq_len=4096))
    native, manager = admission.native, admission.kv_cache_manager
    request = Request("long", list(range(4095)), max_new_tokens=max_new_tokens)
    native.validate_request(request)

    assert request.max_new_tokens == 1
    assert admission.arrive(request, "session-a")
    assert admission.retained_request_ids == ()
    native.add_request(request)
    for _ in range(2):
        step = native.schedule()
        assert len(step.scheduled_requests) == 1
        admission.native_scheduled(step.scheduled_requests[0])
        outputs = native.update_from_output(step, {request.request_id: 42})

    assert len(outputs) == 1 and outputs[0].finished
    assert len(request.output_token_ids) == 1
    admission.complete(request)
    assert not native.has_work()
    assert not admission._sessions
    assert manager.num_free_blocks == manager.num_blocks


def test_optional_wait_capacity_relax_reaches_policy() -> None:
    options = AgentSchedulingOptions.from_mapping({
        "resume_wait_relax_seconds": 8,
        "resume_wait_growth_reserve_fraction": 0.06,
        "resume_wait_extra_headroom_tokens": 512,
        "resume_wait_preserve_cached_blocks": True,
    })
    admission = _admission(
        128, 128, config=SchedulerConfig(max_num_running_reqs=16, max_seq_len=4096), options=options,
    )
    config = admission.policy.strategy.config
    assert config.resume_wait_relax_seconds == 8
    assert config.resume_wait_growth_reserve_fraction == 0.06
    assert config.resume_wait_extra_headroom_tokens == 512
    assert config.resume_wait_preserve_cached_blocks




def test_retained_cancel_removes_request_without_native_admission() -> None:
    admission = _admission()
    request = Request("cancelled", list(range(1200)), max_new_tokens=1)
    assert not admission.arrive(request, "session-a")
    assert admission.cancel("cancelled")
    assert not admission.cancel("cancelled")
    assert not admission.native.requests
    assert admission.retained_request_ids == ()
    assert admission._sessions == {}


def test_admission_timeout_hands_off_only_the_expired_request_for_a_session() -> None:
    admission = _admission(
        16, 128, config=SchedulerConfig(max_seq_len=4096),
        options=AgentSchedulingOptions(resume_capacity_ratio=0.85),
    )
    native = admission.native
    first = Request("first", list(range(1800)), max_new_tokens=1)
    latest = Request("latest", list(range(1800)), max_new_tokens=1)
    assert not admission.arrive(first, "session-a")
    assert not admission.arrive(latest, "session-a")
    session = admission.policy.registry.find("session-a")
    assert session is not None

    admission._retained[first.request_id].arrived_at -= MAX_ADMISSION_WAIT_SECONDS + 1
    assert admission.poll() == [first]
    assert admission.poll() == []
    assert admission.retained_request_ids == (latest.request_id,)
    native.add_request(first)
    assert admission.policy.registry.find("session-a") is session

    native.abort_request(first.request_id)
    assert not admission.cancel(first.request_id)
    assert admission.policy.registry.find("session-a") is session
    admission._retained[latest.request_id].arrived_at -= MAX_ADMISSION_WAIT_SECONDS + 1
    assert admission.poll() == [latest]
    assert admission.retained_request_ids == ()
    native.add_request(latest)
    step = native.schedule()
    scheduled, = step.scheduled_requests
    admission.native_scheduled(scheduled)
    output, = native.update_from_output(step, {latest.request_id: 42})
    assert output.finished
    admission.complete(latest)
    assert admission.observe_lifecycle("session-a", latest.request_id, "terminal")
    assert admission.policy.registry.find("session-a") is None
    assert not admission._sessions


@pytest.mark.parametrize("state", ["admitted", "retained", "resumed"])
def test_cancel_last_request_releases_program_and_capacity(clock, state) -> None:
    admission = _admission()
    if state == "resumed":
        previous = Request("previous", [1, 2], max_new_tokens=1)
        assert admission.arrive(previous, "session-a")
        admission.complete(previous)
    request = Request("cancelled", list(range(1200 if state == "retained" else 500)), max_new_tokens=1)
    assert admission.arrive(request, "session-a") is (state != "retained")
    session = admission.policy.registry.find("session-a")
    assert session is not None

    assert admission.cancel(request.request_id) is (state == "retained")

    assert admission.policy.registry.get(session.ref) is None
    assert admission.policy.strategy_factors.for_program(session.ref) is None
    assert admission.retained_request_ids == ()
    clock.now += 4000
    assert admission.poll() == []
    capacity = admission.kv_cache_manager.observe_capacity()
    assert capacity.free_tokens == capacity.total_tokens == 1024
    assert admission.arrive(Request("next", list(range(800)), max_new_tokens=1), "session-b")


def test_cancelling_one_request_preserves_overlapping_program() -> None:
    admission = _admission()
    first = Request("first", [1, 2], max_new_tokens=1)
    second = Request("second", [1, 2], max_new_tokens=1)
    assert admission.arrive(first, "session-a")
    assert admission.arrive(second, "session-a")
    session = admission.policy.registry.find("session-a")

    admission.cancel(first.request_id)

    assert admission.policy.registry.find("session-a") is session
    assert session is not None and session.status is ProgramStatus.REASONING
    assert admission._sessions == {"second": "session-a"}
    admission.complete(second)
    assert admission.observe_lifecycle("session-a", second.request_id, "terminal")
    assert not admission.policy.registry.has_programs


def test_prefix_observation_is_not_overwritten_by_decode_or_later_prefill() -> None:
    admission = _admission()
    request = Request("prefix", [1, 2, 3, 4], max_new_tokens=2)
    assert admission.arrive(request, "session-a")
    observations: list[tuple[tuple, dict]] = []
    admission.policy.on_prefix_cache_observation = lambda *args, **kwargs: observations.append((args, kwargs))
    admission.native_scheduled(ScheduledRequest(request, 2, True, num_computed_tokens=2))
    admission.native_scheduled(ScheduledRequest(request, 1, True, num_computed_tokens=4))
    admission.native_scheduled(ScheduledRequest(request, 1, False, num_computed_tokens=4))
    assert observations == [(('prefix', 2), {"from_prefill": True, "ownership": None})]
    admission.cancel("prefix")
    assert admission._prefix_observed == set()


def test_resumed_prefill_uses_its_actual_cache_hit_for_churn():
    admission = _admission(num_blocks=128)
    stats = AgentTTLStatistics(request_window_size=1)
    admission.policy.strategy_factors.global_factors = stats
    native, manager = admission.native, admission.kv_cache_manager
    prefix = list(range(256))
    donor = Request("donor", prefix + [256], max_new_tokens=4)
    native.add_request(donor)
    native.update_from_output(native.schedule(), {"donor": 1000})

    request = Request("agent", prefix + list(range(300, 364)), max_new_tokens=1)
    assert admission.arrive(request, "session")
    native.add_request(request)
    step = native.schedule()
    first = next(item for item in step.scheduled_requests if item.request is request)
    assert first.is_prefill and first.num_computed_tokens == 256
    assert first.num_new_tokens == 64
    admission.native_scheduled(first)
    assert native._preempt_lowest_priority(donor, set(), {}, SchedulerOutput()) is not None
    native.abort_request(donor.request_id)
    reclaimed = manager.allocate_block_ids(manager.num_free_blocks)
    assert reclaimed
    manager.release_blocks_by_ids(reclaimed)

    step = native.schedule()
    resumed, = step.scheduled_requests
    assert resumed.is_prefill and resumed.num_computed_tokens == 0
    admission.native_scheduled(resumed)
    native.update_from_output(step, {request.request_id: 1001})
    admission.complete(request)
    assert stats.avg_cache_churn_tokens_per_round == 64 + 320 + 1

def test_configured_force_resume_uses_original_policy_before_fallback(clock, caplog) -> None:
    admission = _admission(options=AgentSchedulingOptions(
        force_resume_timeout_min_seconds=1, force_resume_timeout_max_seconds=3,
        resume_capacity_ratio=0.75,
    ))
    request = Request("held", list(range(1200)), max_new_tokens=16)
    assert not admission.arrive(request, "session-a")
    assert admission.poll() == []
    clock.now = 102.0
    assert admission.poll() == []
    clock.now = 103.1
    assert admission.poll() == [request]
    assert "waited_seconds=3.1" in caplog.text
    assert "remaining_tokens=768 physical_remaining_tokens=1024" in caplog.text
    assert admission.poll() == []
    assert admission._sessions == {"held": "session-a"}
    assert admission.retained_request_ids == ()
    admission.cancel("held")


@pytest.mark.parametrize("completion_pending", [True, False])
def test_retained_prefix_refresh_releases_request_without_acquiring_blocks(
    monkeypatch, clock, completion_pending,
) -> None:
    admission = _admission(82, 128, config=SchedulerConfig(max_num_running_reqs=16, max_seq_len=4096))
    native, manager = admission.native, admission.kv_cache_manager
    tokens = list(range(1192))
    monkeypatch.setattr(manager, "observe_capacity", lambda: KVCacheCapacityObservation(10496, 5250, 5246))
    request = Request("held", tokens, max_new_tokens=1)
    assert not admission.arrive(request, "session-a")
    if not completion_pending:
        assert admission.poll() == []
        assert not admission._prefix_refresh_pending

    donor = Request("donor", tokens, max_new_tokens=2)
    native.add_request(donor)
    native.update_from_output(native.schedule(), {"donor": 42})
    assert manager.observe_prefix(tokens).shared_tokens == 1152
    if completion_pending:
        admission.complete(Request("untracked", [1], max_new_tokens=1))
    refs = [block.ref_cnt for block in manager.blocks]
    free = manager.num_free_blocks
    # Admission must refresh the estimate without acquiring KV references.
    admitted = admission.poll()
    if not completion_pending:
        assert admitted == []
        clock.now += 0.05
        admitted = admission.poll()
    assert admitted == [request]
    assert manager.num_free_blocks == free
    assert [block.ref_cnt for block in manager.blocks] == refs
    held = next(view for view in admission.policy.registry.views() if view.ref.program_id == "session-a")
    assert held.tokens.cached_prefix_tokens == 1152
    assert admission.poll() == []
    admission.cancel("held")
    assert admission.policy.prefix_cache_candidates() == ()


def test_native_prefill_replaces_retained_prefix_estimate_during_cooldown(monkeypatch, clock):
    admission = _admission(
        32, 128, config=SchedulerConfig(max_num_running_reqs=16, max_seq_len=4096),
        options=AgentSchedulingOptions(resume_capacity_ratio=0.75),
    )
    native, manager = admission.native, admission.kv_cache_manager
    tokens = list(range(1192))
    donor = Request("donor", tokens, max_new_tokens=1)
    native.add_request(donor)
    native.update_from_output(native.schedule(), {donor.request_id: 42})
    assert manager.observe_prefix(tokens).cached_tokens == 1152

    held = Request("held", tokens, max_new_tokens=1)
    with monkeypatch.context() as pressure:
        pressure.setattr(manager, "observe_capacity", lambda: KVCacheCapacityObservation(4096, 3204, 892))
        assert not admission.arrive(held, "session-a")
    session = admission.policy.registry.find("session-a")
    assert session is not None and session.tokens.cached_prefix_tokens == 1152
    assert session.tokens.prefix_fresh_until_monotonic_s > clock.now
    admission.policy.on_prefix_cache_observation(held.request_id, 0)
    assert session.tokens.cached_prefix_tokens == 1152

    # Evict the observed prefix before the native scheduler acquires KV blocks.
    evicted = manager.allocate_block_ids(manager.num_free_blocks)
    assert evicted
    manager.release_blocks_by_ids(evicted)
    clock.now += 0.05
    assert admission.poll() == [held]
    native.add_request(held)
    step = native.schedule()
    scheduled, = step.scheduled_requests
    assert scheduled.is_prefill and scheduled.num_computed_tokens == 0
    assert session.tokens.prefix_fresh_until_monotonic_s > clock.now
    admission.native_scheduled(scheduled)
    assert session.tokens.cached_prefix_tokens == 0


def test_plain_completion_refreshes_retained_agent_prefix_without_binding_or_acquiring_blocks(clock):
    admission = _admission(
        64, 128, config=SchedulerConfig(max_num_running_reqs=16, max_seq_len=4096),
        options=AgentSchedulingOptions(resume_capacity_ratio=0.5),
    )
    native, manager = admission.native, admission.kv_cache_manager
    tokens = list(range(3500))
    donor = Request("plain", tokens, max_new_tokens=1)
    native.add_request(donor)
    held = Request("held", tokens, max_new_tokens=1)
    assert not admission.arrive(held, "session-a")
    assert admission.poll() == []

    for _ in range(2):
        step = native.schedule()
        assert len(step.scheduled_requests) == 1
        admission.native_scheduled(step.scheduled_requests[0])
        outputs = native.update_from_output(step, {donor.request_id: 42})
    assert len(outputs) == 1 and outputs[0].finished
    admission.complete(donor)
    assert manager.observe_prefix(tokens).cached_tokens == 3456

    refs = [block.ref_cnt for block in manager.blocks]
    free = manager.num_free_blocks
    clock.now += 0.05
    assert admission.poll() == [held]
    assert admission.poll() == []
    assert [block.ref_cnt for block in manager.blocks] == refs
    assert manager.num_free_blocks == free
    programs = admission.policy.registry.views()
    assert len(programs) == 1 and programs[0].ref.program_id == "session-a"
    assert programs[0].tokens.cached_prefix_tokens == 3456

    native.add_request(held)
    step = native.schedule()
    assert len(step.scheduled_requests) == 1
    assert step.scheduled_requests[0].num_computed_tokens == 3456
    admission.native_scheduled(step.scheduled_requests[0])
    outputs = native.update_from_output(step, {held.request_id: 43})
    assert len(outputs) == 1 and outputs[0].finished
    admission.complete(held)
    assert not native.has_work()
    assert not admission._sessions
    assert manager.num_free_blocks == manager.num_blocks


@pytest.mark.parametrize("arrival_offsets", [(0.0,), (0.0, 50.0)])
def test_completion_refresh_waits_for_each_retained_prefix_freshness_deadline(clock, arrival_offsets):
    admission = _admission(
        16, 128, config=SchedulerConfig(max_num_running_reqs=16, max_seq_len=4096),
        options=AgentSchedulingOptions(resume_capacity_ratio=0.85),
    )
    native, manager = admission.native, admission.kv_cache_manager
    tokens = list(range(1800))
    donor = Request("plain", tokens, max_new_tokens=1)
    native.add_request(donor)
    held = []
    for index, offset in enumerate(arrival_offsets):
        clock.now = 100.0 + offset
        request = Request(f"held-{index}", tokens, max_new_tokens=1)
        assert not admission.arrive(request, f"session-{index}")
        held.append(request)
        assert admission.poll() == []

    step = native.schedule()
    outputs = native.update_from_output(step, {donor.request_id: 42})
    assert len(outputs) == 1 and outputs[0].finished
    admission.complete(donor)
    assert manager.observe_prefix(tokens).cached_tokens == 1792
    refs = [block.ref_cnt for block in manager.blocks]
    free = manager.num_free_blocks
    clock.now += 0.1
    assert admission.poll() == []
    assert admission._prefix_refresh_pending
    for index, offset in enumerate(arrival_offsets):
        clock.now = 199.9 + offset
        assert admission.poll() == []
        view = next(view for view in admission.policy.registry.views()
                    if view.ref.program_id == f"session-{index}")
        assert view.tokens.cached_prefix_tokens == 0
        clock.now = 201.0 + offset
        assert admission.poll() == []
        view = admission.policy.registry.views()[index]
        assert view.tokens.cached_prefix_tokens == 1792
        assert admission._prefix_refresh_pending is (index + 1 < len(held))
        assert admission.poll() == []
    assert manager.num_free_blocks == free
    assert [block.ref_cnt for block in manager.blocks] == refs
    for request in held:
        admission.cancel(request.request_id)


@pytest.mark.parametrize("values", [
    {"resume_capacity_ratio": 0}, {"resume_capacity_ratio": float("nan")},
    {"resume_capacity_ratio": True}, {"force_resume_timeout_min_seconds": 4,
                                     "force_resume_timeout_max_seconds": 3},
    {"force_resume_timeout_max_seconds": MAX_ADMISSION_WAIT_SECONDS + 1},
    {"resume_wait_relax_seconds": -1}, {"resume_wait_relax_seconds": True},
    {"resume_wait_growth_reserve_fraction": 1.1},
    {"resume_wait_growth_reserve_fraction": 0.06},
    {"resume_wait_extra_headroom_tokens": -1}, {"resume_wait_extra_headroom_tokens": True},
    {"resume_wait_extra_headroom_tokens": 1.5}, {"resume_wait_extra_headroom_tokens": 512},
    {"resume_wait_preserve_cached_blocks": 1}, {"resume_wait_preserve_cached_blocks": True},
    {"unknown": 1},
])
def test_invalid_admission_settings_are_rejected(values) -> None:
    with pytest.raises(ValueError):
        AgentSchedulingOptions.from_mapping(values)


def test_full_admission_pool_keeps_overlapping_native_request_bound(monkeypatch) -> None:
    admission = _admission(
        16, 128, config=SchedulerConfig(max_seq_len=4096),
        options=AgentSchedulingOptions(resume_capacity_ratio=0.85),
    )
    native = admission.native
    monkeypatch.setattr("pypto_serving.serving.agent_scheduling.admission.MAX_RETAINED_REQUESTS", 1)
    earlier = Request("earlier", [1, 2], max_new_tokens=2)
    latest = Request("latest", [1, 2], max_new_tokens=1)
    for request in (earlier, latest):
        assert admission.arrive(request, "session-a")
        native.add_request(request)
    session = admission.policy.registry.find("session-a")
    assert session is not None

    held = Request("held", list(range(1800)), max_new_tokens=1)
    assert not admission.arrive(held, "other-session")
    overflow = Request("overflow", [1, 2], max_new_tokens=2)
    assert admission.arrive(overflow, "session-a")
    native.add_request(overflow)
    assert admission.retained_request_ids == (held.request_id,)
    assert admission.policy.retained_request_ids == (held.request_id,)

    step = native.schedule()
    outputs = native.update_from_output(step, {request.request_id: 42 for request in (earlier, latest, overflow)})
    assert [out.request_id for out in outputs if out.finished] == [latest.request_id]
    admission.complete(latest)
    assert not admission.observe_lifecycle("session-a", latest.request_id, "terminal")

    native.abort_request(earlier.request_id)
    assert not admission.cancel(earlier.request_id)
    assert overflow.request_id in native.requests
    assert admission.policy.registry.find("session-a") is session

    step = native.schedule()
    output, = native.update_from_output(step, {overflow.request_id: 42})
    assert output.finished
    admission.complete(overflow)
    assert admission.observe_lifecycle("session-a", overflow.request_id, "terminal")
    assert admission.policy.registry.find("session-a") is None


def test_full_admission_pool_keeps_same_program_waiters_in_order(monkeypatch) -> None:
    admission = _admission(num_blocks=8, block_size=128, config=SchedulerConfig(max_seq_len=4096))
    monkeypatch.setattr("pypto_serving.serving.agent_scheduling.admission.MAX_RETAINED_REQUESTS", 1)
    first = Request("first", list(range(1800)), max_new_tokens=1)
    second = Request("second", [1, 2], max_new_tokens=1)

    assert not admission.arrive(first, "session-a")
    assert not admission.arrive(second, "session-a")
    assert admission.retained_request_ids == ("first", "second")
    assert not admission.native.waiting


def test_prefix_ownership_is_captured_before_each_request_acquires_references():
    admission = _admission()
    manager, native = admission.kv_cache_manager, admission.native
    tokens = list(range(33))
    donor = Request("donor", tokens, max_new_tokens=1)
    assert admission.arrive(donor, "donor-session")
    native.add_request(donor)
    first = native.schedule()
    admission.native_scheduled(first.scheduled_requests[0])
    native.update_from_output(first, {"donor": 100})
    admission.complete(donor)
    for name in ("one", "two"):
        request = Request(name, tokens, max_new_tokens=1)
        assert admission.arrive(request, f"session-{name}")
        native.add_request(request)
    step = native.schedule()
    refs = [block.ref_cnt for block in manager.blocks]
    free = manager.num_free_blocks
    for scheduled in step.scheduled_requests:
        admission.native_scheduled(scheduled)
    one = admission.policy._request_bindings["one"]
    two = admission.policy._request_bindings["two"]
    assert (one.cached_prefix_tokens, one.shared_prefix_tokens, one.hbm_hit_ref_zero_tokens) == (32, 0, 32)
    assert (two.cached_prefix_tokens, two.shared_prefix_tokens, two.hbm_hit_ref_zero_tokens) == (32, 32, 0)
    assert [block.ref_cnt for block in manager.blocks] == refs
    assert manager.num_free_blocks == free


def test_terminal_lifecycle_releases_only_idle_program_and_preserves_live_request():
    admission = _admission()
    first = Request("first", [1, 2], max_new_tokens=1)
    assert admission.arrive(first, "session-a")
    assert not admission.observe_lifecycle("session-a", "first", "terminal")
    assert admission._sessions == {"first": "session-a"}
    admission.complete(first)
    assert not admission.observe_lifecycle("session-a", "first", "continue")
    assert admission.policy.registry.find("session-a") is not None
    assert admission.observe_lifecycle("session-a", "first", "terminal")
    assert not admission.observe_lifecycle("session-a", "first", "terminal")
    assert admission.policy.registry.find("session-a") is None
    next_request = Request("next", [1, 2], max_new_tokens=1)
    assert admission.arrive(next_request, "session-a")
    assert not admission.observe_lifecycle("session-a", "first", "terminal")
    assert admission._sessions == {"next": "session-a"}
    assert admission.policy.registry.find("session-a") is not None


@pytest.mark.parametrize("finish_earlier", ["complete", "cancel"])
def test_latest_terminal_is_deferred_until_overlapping_request_finishes(finish_earlier):
    admission = _admission()
    earlier = Request("earlier", [1, 2], max_new_tokens=1)
    latest = Request("latest", [1, 2], max_new_tokens=1)
    assert admission.arrive(earlier, "session-a")
    assert admission.arrive(latest, "session-a")
    admission.complete(latest)
    assert not admission.observe_lifecycle("session-a", latest.request_id, "terminal")
    assert admission.policy.registry.has_programs

    if finish_earlier == "complete":
        admission.complete(earlier)
    else:
        admission.cancel(earlier.request_id)
    assert not admission.policy.registry.has_programs
    assert not admission._sessions
    assert not admission.observe_lifecycle("session-a", latest.request_id, "terminal")


def test_new_arrival_invalidates_terminal_deferred_by_overlapping_request():
    admission = _admission()
    earlier = Request("earlier", [1, 2], max_new_tokens=1)
    latest = Request("latest", [1, 2], max_new_tokens=1)
    new = Request("new", [1, 2], max_new_tokens=1)
    assert admission.arrive(earlier, "session-a")
    assert admission.arrive(latest, "session-a")
    session = admission.policy.registry.find("session-a")
    admission.complete(latest)
    assert not admission.observe_lifecycle("session-a", latest.request_id, "terminal")
    assert admission.arrive(new, "session-a")
    admission.complete(earlier)
    assert admission.policy.registry.find("session-a") is session
    admission.complete(new)
    assert admission.policy.registry.find("session-a") is session
    assert not admission.observe_lifecycle("session-a", latest.request_id, "terminal")
    assert admission.observe_lifecycle("session-a", new.request_id, "terminal")


@pytest.mark.parametrize("finish_before_cancel", [False, True])
def test_terminal_of_previous_round_can_release_after_newer_round_is_cancelled(finish_before_cancel):
    admission = _admission()
    older = Request("older", [1, 2], max_new_tokens=1)
    completed = Request("completed", [1, 2], max_new_tokens=1)
    cancelled = Request("cancelled", [1, 2], max_new_tokens=1)
    for request in (older, completed, cancelled):
        assert admission.arrive(request, "session-a")

    if finish_before_cancel:
        admission.complete(completed)
        assert not admission.observe_lifecycle("session-a", completed.request_id, "terminal")
    admission.cancel(cancelled.request_id)
    if not finish_before_cancel:
        admission.complete(completed)
        admission.complete(older)
        assert admission.observe_lifecycle("session-a", completed.request_id, "terminal")
    else:
        assert not admission.observe_lifecycle("session-a", completed.request_id, "terminal")
        admission.complete(older)
    assert not admission.policy.registry.has_programs


def test_late_terminal_from_previous_round_cannot_release_completed_new_round():
    admission = _admission()
    first = Request("first", [1, 2], max_new_tokens=1)
    second = Request("second", [1, 2], max_new_tokens=1)
    assert admission.arrive(first, "session-a")
    admission.complete(first)
    session = admission.policy.registry.find("session-a")
    assert admission.arrive(second, "session-a")
    admission.complete(second)
    assert admission.policy.registry.find("session-a") is session
    assert not admission.observe_lifecycle("session-a", "first", "terminal")
    assert not admission.observe_lifecycle("session-a", "unknown", "terminal")
    assert admission.policy.registry.find("session-a") is session
    assert admission.observe_lifecycle("session-a", "second", "terminal")
    assert admission.policy.registry.find("session-a") is None






def test_native_waiting_demand_uses_current_context_without_future_decode_budget():
    admission = _admission()
    tracked = Request("agent", [1, 2, 3], max_new_tokens=100)
    plain = Request("plain", [4, 5], max_new_tokens=200, output_token_ids=[6])
    assert admission.arrive(tracked, "session-a")
    admission.native.add_request(tracked)
    admission.native.add_request(plain)
    load = admission._replica_load()
    assert load.waiting_requests == 2
    assert load.waiting_tokens == 6


def test_enforce_requires_supported_model_and_prefix_cache() -> None:
    with pytest.raises(ValueError, match="prefix caching enabled"):
        ReplicaEngineCore(
            EngineConfig(agent_scheduling_mode="enforce", enable_prefix_cache=False),
            SimpleNamespace(eos_token_id=0),
        )


def test_deepseek_k1_grouped_cache_reaches_agent_scheduling_policy(monkeypatch) -> None:
    groups = (KVCacheGroupSpec(
        name="eagle", layer_indices=(0,),
        spec=KVCacheSpec(block_size=2, page_size_bytes=1),
        max_blocks_per_seq=4, num_blocks=8, num_partitions=2, is_eagle_group=True,
    ),)
    runtime = RuntimeConfig(page_size=2, max_seq_len=8, num_speculative_tokens=1,
                            kv_cache_groups=groups)
    core = ReplicaEngineCore(
        EngineConfig(executor_cls="PyptoDeepSeekV4Executor", runtime_config=runtime,
                     agent_scheduling_mode="enforce"),
        SimpleNamespace(eos_token_id=0),
    )
    core.kv_cache_manager.init_groups(groups, max_batch_size=2)
    admission = AgentSchedulingAdmission(0, core.scheduler, core.kv_cache_manager)
    assert admission.grouped
    load = admission._replica_load()
    assert (load.capacity.total_tokens, load.capacity.used_tokens) == (32, 0)
    request = Request("deepseek", [1, 2, 3], max_new_tokens=1)
    assert admission.arrive(request, "session-deepseek")
    assert admission.policy.strategy._capacity_cost(1) == 2
    core.scheduler.add_request(request)
    selected = 0
    select_group_prefix = core.kv_cache_manager.select_group_prefix_blocks

    def count_prefix_selection(*args, **kwargs):
        nonlocal selected
        selected += 1
        return select_group_prefix(*args, **kwargs)

    monkeypatch.setattr(core.kv_cache_manager, "select_group_prefix_blocks", count_prefix_selection)
    scheduled = core.scheduler.schedule().scheduled_requests[0]
    admission.native_scheduled(scheduled)
    assert request.cache_partition is not None
    assert selected == 1

    with pytest.raises(ValueError, match="MTP K=1"):
        ReplicaEngineCore(
            EngineConfig(executor_cls="PyptoDeepSeekV4Executor", runtime_config=RuntimeConfig(
                page_size=2, max_seq_len=8, num_speculative_tokens=2, kv_cache_groups=groups,
            ), agent_scheduling_mode="enforce"),
            SimpleNamespace(eos_token_id=0),
        )


@pytest.mark.parametrize("num_speculative_tokens", [0, 7])
def test_dspark_grouped_cache_reaches_agent_scheduling_policy(num_speculative_tokens: int) -> None:
    groups = tuple(
        KVCacheGroupSpec(
            name=name,
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=block_size, page_size_bytes=1),
            max_blocks_per_seq=16,
            num_partitions=1,
            sliding_window=sliding_window,
        )
        for name, block_size, sliding_window in (
            ("ori", 32, 128),
            ("cmp_c128", 128, None),
            ("cmp_c4", 128, None),
            ("idx", 128, None),
            ("hca_state", 8, 128),
            ("csa_state", 2, 8),
            ("csa_inner_state", 2, 8),
        )
    )
    runtime = RuntimeConfig(
        page_size=32,
        max_seq_len=128,
        num_speculative_tokens=num_speculative_tokens,
        speculative_prefix_cache_replay_tokens=128 if num_speculative_tokens else 0,
        kv_cache_groups=groups,
    )
    core = ReplicaEngineCore(
        EngineConfig(
            executor_cls="PyptoDeepSeekV4DSparkExecutor",
            runtime_config=runtime,
            agent_scheduling_mode="enforce",
        ),
        SimpleNamespace(eos_token_id=0),
    )
    core.kv_cache_manager.init_groups(groups, max_batch_size=4)

    admission = AgentSchedulingAdmission(
        0, core.scheduler, core.kv_cache_manager, executor_cls="PyptoDeepSeekV4DSparkExecutor",
    )

    assert admission.grouped
    assert admission.policy.strategy._capacity_cost(1) > 0


@pytest.mark.parametrize(
    ("executor_cls", "num_speculative_tokens"),
    [
        ("PyptoDeepSeekV41Executor", 0),
        ("PyptoDeepSeekV41Executor", 3),
        ("PyptoDeepSeekV41A3Executor", 0),
        ("PyptoDeepSeekV41A3Executor", 5),
    ],
)
def test_v41_grouped_cache_reaches_agent_scheduling_policy(
    executor_cls: str, num_speculative_tokens: int,
) -> None:
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=2, page_size_bytes=1),
            max_blocks_per_seq=16,
            num_blocks=32,
            num_partitions=1,
        ),
    )
    runtime = RuntimeConfig(
        page_size=2,
        max_seq_len=32,
        num_speculative_tokens=num_speculative_tokens,
        speculative_prefix_cache_replay_tokens=1 if num_speculative_tokens else 0,
        kv_cache_groups=groups,
    )
    core = ReplicaEngineCore(
        EngineConfig(
            executor_cls=executor_cls,
            runtime_config=runtime,
            agent_scheduling_mode="enforce",
        ),
        SimpleNamespace(eos_token_id=0),
    )
    core.kv_cache_manager.init_groups(groups, max_batch_size=2)

    admission = AgentSchedulingAdmission(
        0, core.scheduler, core.kv_cache_manager, executor_cls=executor_cls,
    )

    assert admission.grouped
    assert admission.policy.strategy._capacity_cost(1) > 0




@pytest.mark.parametrize("prompt_tokens,max_new_tokens,min_tokens,error", [
    (5, 1, 0, "exceeds max_seq_len"),
    (4, 1, 0, "leaves no room for generation"),
    (3, 2, 2, "min_tokens"),
])
def test_invalid_agent_request_is_rejected_before_admission(
    prompt_tokens, max_new_tokens, min_tokens, error,
) -> None:
    async def run() -> None:
        manager = KvCacheManager(num_blocks=8, block_size=2)
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core.config = EngineConfig(agent_scheduling_mode="enforce")
        core.tokenizer = SimpleNamespace(eos_token_id=0)
        core.scheduler = Scheduler(SchedulerConfig(max_seq_len=4), manager)
        arrivals: list[str] = []
        core._agent_scheduling_admission = SimpleNamespace(
            arrive=lambda request, session_id: arrivals.append(request.request_id) or False,
            cancel=lambda request_id: False,
        )
        core._stat_logger = None
        core._request_contexts = {}
        core._pending_free_ids = []

        with pytest.raises(ValueError, match=error):
            async for _ in core.add_request(
                "invalid", "prompt", GenerateConfig(max_new_tokens=max_new_tokens, min_tokens=min_tokens),
                prompt_token_ids=list(range(prompt_tokens)), agent_session_id="session-a",
            ):
                pass
        assert arrivals == []
        assert core._request_contexts == core.scheduler.requests == {}
        assert core._pending_free_ids == []

    asyncio.run(run())


def test_agent_rejects_uncached_single_dispatch_prefill_before_admission() -> None:
    async def run() -> None:
        runtime = RuntimeConfig(page_size=64, max_seq_len=512)
        core = ReplicaEngineCore(
            EngineConfig(runtime_config=runtime, max_num_scheduled_tokens=128,
                         enable_chunk_prefill=False, agent_scheduling_mode="enforce"),
            SimpleNamespace(eos_token_id=0),
        )
        core.kv_cache_manager.initialize(runtime, num_blocks=8)
        assert core.kv_cache_manager.allocate_blocks(6) is not None
        admission = AgentSchedulingAdmission(0, core.scheduler, core.kv_cache_manager)
        core._agent_scheduling_admission = admission

        with pytest.raises(ValueError, match="single-dispatch prefill limit 128"):
            await anext(core.add_request(
                "invalid", "prompt", GenerateConfig(max_new_tokens=1),
                prompt_token_ids=list(range(256)), agent_session_id="session-a",
                on_queued=lambda: pytest.fail("invalid request was queued"),
            ))

        assert not admission.retained_request_ids
        assert not core.scheduler.waiting
        assert core._request_contexts == core.scheduler.requests == {}

    asyncio.run(run())


def test_released_request_validation_failure_does_not_stop_engine_loop() -> None:
    async def run() -> None:
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core.config = EngineConfig(engine_loop_interval=0)
        core._async_scheduling = False
        core._running = True
        core._batch_queue = []
        core._max_in_flight = 1
        bad = Request("bad", [1, 2], max_new_tokens=1)
        good = Request("good", [3], max_new_tokens=1)
        bad_queue = asyncio.Queue()
        core._request_contexts = {
            "bad": SimpleNamespace(queue=bad_queue),
            "good": SimpleNamespace(queue=asyncio.Queue()),
        }
        added: list[str] = []
        cancelled: list[str] = []

        def add_request(request: Request) -> None:
            if request.request_id == "bad":
                raise ValueError("invalid released request")
            added.append(request.request_id)

        core.scheduler = SimpleNamespace(add_request=add_request, has_work=lambda: False)
        core._agent_scheduling_admission = SimpleNamespace(
            poll=lambda: [bad, good], cancel=cancelled.append,
        )

        async def finish_loop() -> None:
            core._running = False

        core._flush_pending_frees = finish_loop
        await core._engine_loop()

        assert isinstance(bad_queue.get_nowait(), ValueError)
        assert added == ["good"]
        assert cancelled == ["bad"]
        assert tuple(core._request_contexts) == ("good",)

    asyncio.run(run())


def test_core_abort_of_retained_request_never_releases_worker() -> None:
    async def run() -> None:
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core.config = EngineConfig(agent_scheduling_mode="enforce")
        core._step_timeout = 1
        core.tokenizer = SimpleNamespace(eos_token_id=0)
        native_adds: list[str] = []
        native_aborts: list[str] = []
        core.scheduler = SimpleNamespace(
            add_request=lambda request: native_adds.append(request.request_id),
            validate_request=lambda request, *, check_cached_prefill: None,
            abort_request=native_aborts.append,
        )
        cancelled: list[str] = []
        core._agent_scheduling_admission = SimpleNamespace(
            arrive=lambda request, session_id: False,
            cancel=lambda request_id: cancelled.append(request_id) or True,
        )
        core._stat_logger = None
        core._request_contexts = {}
        core._pending_free_ids = []
        queued = asyncio.Event()

        async def collect():
            return [output async for output in core.add_request(
                "held", "prompt", GenerateConfig(max_new_tokens=1),
                prompt_token_ids=[1, 2], agent_session_id="session-a",
                on_queued=queued.set,
            )]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(queued.wait(), timeout=1)
        await core.abort_request("held")
        outputs = await task
        assert len(outputs) == 1
        assert outputs[0].finish_reason == "FINISHED_ABORTED"
        assert native_adds == native_aborts == core._pending_free_ids == []
        assert cancelled == ["held"]
        assert core._request_contexts == {}

    asyncio.run(run())
