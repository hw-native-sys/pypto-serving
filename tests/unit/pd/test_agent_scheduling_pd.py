# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose,
# and non-infringement. See the License for the specific language governing permissions and limitations under the
# License.

from types import SimpleNamespace

import msgspec
import pytest

from pypto_serving.pd.protocol import AgentContext, AgentEvent, Binding, Continuation, VERSION
from pypto_serving.serving.agent_scheduling.agent_identity import AgentIdentity
from pypto_serving.serving.engine.async_engine import ReplicaEngineCore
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

    assert VERSION == 5
    assert decoded == continuation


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
