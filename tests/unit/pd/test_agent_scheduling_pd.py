# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import asyncio
from types import SimpleNamespace

import msgspec
import pytest

from pypto_serving.pd.protocol import AgentContext, AgentEvent, Binding, Continuation, VERSION
from pypto_serving.pd.service import Service
from pypto_serving.serving.agent_scheduling.agent_identity import AgentIdentity
from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, TokenOutput
from pypto_serving.serving.sched.scheduler import Request


def test_agent_context_is_part_of_the_versioned_continuation():
    continuation = Continuation(
        (1, 2),
        {"max_new_tokens": 4},
        None,
        None,
        AgentContext("program", "task", "parent", True, True, True),
    )

    decoded = msgspec.convert(msgspec.to_builtins(continuation), Continuation)

    assert VERSION == 6
    assert decoded == continuation


def test_pd_lifecycle_mode_matches_agent_contract():
    output = TokenOutput(finished=True, finish_reason="FINISHED_EOS")
    explicit = SimpleNamespace(continuation=Continuation(
        (1,), {}, None, None, AgentContext("program", lifecycle_mode="explicit")))
    chat = SimpleNamespace(continuation=Continuation(
        (1,), {}, None, None, AgentContext("program", lifecycle_mode="chat")))

    assert Service._agent_lifecycle(explicit, output) == "unknown"
    assert Service._agent_lifecycle(chat, output) == "terminal"
    assert Service._agent_lifecycle(chat, TokenOutput(
        finished=True, finish_reason="FINISHED_LENGTH")) == "unknown"
    assert Service._agent_lifecycle(chat, TokenOutput(
        finished=True, finish_reason="tool_calls")) == "continue"


def test_failed_agent_event_is_retried_before_retirement():
    async def run():
        service = Service.__new__(Service)
        service._agent_event_tasks = {}
        service.closing = False
        entry = SimpleNamespace(binding=SimpleNamespace(request="request"), agent_lifecycle="unknown")
        attempts = 0

        async def notify(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("temporary peer failure")

        retired = []

        async def retire(*args):
            retired.append(args)

        service.notify_agent_event = notify
        service._retire_after_agent_event = retire
        import pypto_serving.pd.service as service_module
        original_delay = service_module.AGENT_EVENT_RETRY_DELAY_SECONDS
        service_module.AGENT_EVENT_RETRY_DELAY_SECONDS = 0
        try:
            service._retry_agent_event(entry, action="complete", lifecycle="unknown", terminal=True)
            await service._agent_event_tasks["request"]
        finally:
            service_module.AGENT_EVENT_RETRY_DELAY_SECONDS = original_delay

        assert attempts == 2
        assert retired == [(entry, True)]
        assert not service._agent_event_tasks

    asyncio.run(run())


def test_deferred_agent_completion_updates_prefill_admission():
    request = Request("request", [1, 2, 3], 4)
    identity = AgentIdentity(program_id="program", task_id="task")
    calls = []
    admission = SimpleNamespace(
        complete=lambda value, **kwargs: calls.append(("complete", value.request_id, kwargs)),
        observe_lifecycle=lambda *args: calls.append(("lifecycle", args)) or True,
    )
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._deferred_agent_requests = {request.request_id: (request, identity)}
    core._agent_scheduling_admission = admission

    assert core.complete_deferred_agent_request(
        request.request_id,
        program_id="program",
        completion_tokens=7,
        lifecycle="terminal",
    )
    assert calls == [
        ("complete", "request", {"completion_tokens": 7}),
        ("lifecycle", ("program", "request", "terminal")),
    ]
    assert not core._deferred_agent_requests


def test_deferred_agent_completion_keeps_state_when_admission_fails():
    request = Request("request", [1, 2, 3], 4)
    identity = AgentIdentity(program_id="program")

    def fail(*args, **kwargs):
        raise RuntimeError("temporary admission failure")

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._deferred_agent_requests = {request.request_id: (request, identity)}
    core._agent_scheduling_admission = SimpleNamespace(complete=fail)

    try:
        core.complete_deferred_agent_request(request.request_id, program_id="program")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected admission failure")
    assert request.request_id in core._deferred_agent_requests


def test_deferred_agent_cancellation_keeps_state_when_admission_fails():
    request = Request("request", [1, 2, 3], 4)
    identity = AgentIdentity(program_id="program")

    def fail(*args, **kwargs):
        raise RuntimeError("temporary admission failure")

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._deferred_agent_requests = {request.request_id: (request, identity)}
    core._agent_scheduling_admission = SimpleNamespace(cancel=fail)

    try:
        core.cancel_deferred_agent_request(request.request_id, program_id="program")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected admission failure")
    assert request.request_id in core._deferred_agent_requests


def test_deferred_agent_completion_rejects_wrong_program():
    request = Request("request", [1, 2, 3], 4)
    identity = AgentIdentity(program_id="program")
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._deferred_agent_requests = {request.request_id: (request, identity)}
    core._agent_scheduling_admission = SimpleNamespace()

    assert not core.complete_deferred_agent_request(request.request_id, program_id="other")
    assert request.request_id in core._deferred_agent_requests


def test_agent_event_wire_round_trip():
    event = AgentEvent(
        binding=Binding("request", ("p", "b", "r"), ("d", "b", "r"), "digest"),
        program_id="program",
        action="complete",
        lifecycle="terminal",
        completion_tokens=8,
    )

    wire = msgspec.to_builtins(event)
    assert wire["action"] == "complete"
    assert msgspec.to_builtins(msgspec.convert(wire, AgentEvent))["completion_tokens"] == 8


def test_pd_agent_scheduling_rejects_wait_longer_than_handoff(monkeypatch):
    from pypto_serving.pd import integration

    config = SimpleNamespace(prefill=(object(),), decode=(object(),), handoff_timeout=10.0)
    monkeypatch.setattr(integration.Config, "load", lambda _: config)
    args = SimpleNamespace(prompt="", pd_config="pd.json")
    engine_config = SimpleNamespace(
        agent_scheduling_mode="enforce",
        agent_scheduling_config=SimpleNamespace(force_resume_timeout_max_seconds=10.1),
    )

    with pytest.raises(ValueError, match="must not exceed PD handoff_timeout"):
        integration.run(args, engine_config, None)
