# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit and multi-process tests for frontend process isolation and gc=False wire structs."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import os
from types import SimpleNamespace

import httpx
import msgspec
import pytest

from pypto_serving.config.types import GenerateConfig
from pypto_serving.pd.planner import Geometry
from pypto_serving.pd.protocol import (
    Binding, Completion, Component, Continuation, Contract, Copy, Node, Placement, Plan, Prefix,
    Topology, decode,
)
from pypto_serving.pd.transfer import Region
from pypto_serving.serving.engine.async_engine import TokenOutput
from pypto_serving.serving.reasoning import ParsedToolCall, ToolCallDelta
from pypto_serving.serving.server import frontend_ipc as fipc, ipc
from pypto_serving.serving.server.frontend_engine import (
    FrontendEngineClient,
    _token_output_to_wire,
    _wire_to_token_output,
)
from pypto_serving.serving.server.server import create_serving_app


class _FakeMetrics:
    def __init__(self, pid: int) -> None:
        self._pid = pid

    def snapshot(self) -> dict:
        return {
            "core_pid": self._pid,
            "root_log_level": logging.getLogger().getEffectiveLevel(),
            "requests_running": 0,
        }

    def render_prometheus(self) -> str:
        return f"pypto_core_pid {self._pid}\n"


class _FakeEngine:
    def __init__(self, config) -> None:
        self.config, self.pid = config, os.getpid()
        self.metrics = _FakeMetrics(self.pid)
        self.started, self.healthy, self.profile_active = False, True, False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> bool:
        self.started = False
        return True

    def is_ready(self) -> bool:
        return self.started and self.healthy

    def reset_prefix_cache(self) -> int:
        return 42

    async def start_profile(self) -> None:
        self.profile_active = True

    async def stop_profile(self) -> None:
        self.profile_active = False

    async def abort_request(self, request_id: str) -> None:
        return None

    async def add_request(self, request_id: str, prompt: str, config: GenerateConfig, **_kwargs):
        if prompt == "raise-value-error":
            raise ValueError("prompt exceeds max_seq_len")
        if prompt == "mark-unhealthy":
            self.healthy = False
            yield TokenOutput(
                token_id=1, text="ok", text_delta="ok", finished=True, finish_reason="stop",
                prompt_tokens=1, completion_tokens=1,
            )
            return
        if prompt == "slow-abort":
            for i in range(100):
                await asyncio.sleep(0.05)
                yield TokenOutput(
                    token_id=i, text=f"tok{i}", text_delta=f"tok{i}", finished=False,
                    prompt_tokens=2, completion_tokens=i + 1,
                )
            return
        yield TokenOutput(
            token_id=10, text=f"hello from {self.pid}", text_delta=f"hello from {self.pid}",
            finished=False, prompt_tokens=4, completion_tokens=1,
        )
        yield TokenOutput(
            token_id=11, text=f"hello from {self.pid} world", text_delta=" world",
            finished=True, finish_reason="stop", prompt_tokens=4, completion_tokens=2, token_ids=(10, 11),
        )


def _fake_engine_factory(config):
    return _FakeEngine(config)


class _DummyTokenizer:
    def apply_chat_template(self, messages, **_kwargs) -> str:
        return " ".join(m.get("content", "") or "" for m in messages)


def test_wire_structs_bypass_gc_and_roundtrip():
    for obj in (
        fipc.SubmitRequestCmd("r1", "hi", {"max_new_tokens": 4}), fipc.AbortRequestCmd("r1"),
        fipc.HealthCheckCmd(1), fipc.MetricsCmd(2, prometheus=True),
        fipc.ResetPrefixCacheCmd(3), fipc.ProfileCmd(4, active=True), fipc.ShutdownCoreCmd(),
    ):
        dec = fipc.decode_frontend_command(fipc.encode_frontend_command(obj))
        assert dec == obj and not gc.is_tracked(obj) and not gc.is_tracked(dec)
    for obj in (
        fipc.CoreReadyMsg(ok=True),
        fipc.TokenDeltaMsg(request_id="r1", text="hi", text_delta="hi", finished=True, finish_reason="stop"),
        fipc.RequestErrorMsg(request_id="r1", error="boom", error_type="ValueError"),
        fipc.RpcReplyMsg(rpc_id=1, ok=True, payload=b"ok"),
    ):
        dec = fipc.decode_core_message(fipc.encode_core_message(obj))
        assert dec == obj and not gc.is_tracked(obj) and not gc.is_tracked(dec)

    step_cmd = ipc.StepCommand(
        [ipc.NewRequestData("r1", [1, 2, 3], 0.7, 0.9, 50)],
        [ipc.PrefillRequest("r1", [1, 2], 0, [0, 1])],
        [ipc.DecodeRequest("r1", 4, 3, [0, 1])], ["r0"], step_id=7,
    )
    for obj, enc, dec_fn in (
        (step_cmd, ipc.encode_command, ipc.decode_command),
        (ipc.ShutdownCommand(), ipc.encode_command, ipc.decode_command),
        (ipc.ProfileCommand(active=True, command_id=2), ipc.encode_command, ipc.decode_command),
        (ipc.ControlCommand(3, "ping", b"ok"), ipc.encode_command, ipc.decode_command),
        (ipc.StepResult({"r1": [9]}, step_id=7), ipc.encode_result, ipc.decode_result),
        (ipc.ReleaseResult(["r0"], step_id=7), ipc.encode_result, ipc.decode_result),
        (ipc.ProfileResult(active=True, command_id=2), ipc.encode_profile_result, ipc.decode_profile_result),
        (ipc.ControlResult(command_id=3, payload=b"pong"), ipc.encode_control_result, ipc.decode_control_result),
    ):
        dec = dec_fn(enc(obj))
        assert dec == obj and not gc.is_tracked(obj) and not gc.is_tracked(dec)
    assert not gc.is_tracked(ipc.decode_command(ipc.encode_command(step_cmd)).decode_requests[0])

    comp = Component("kv", "c2a", "page")
    contract = Contract("v41", "dsv41", "v1", (comp,))
    topo = Topology.for_tp(4, 1)
    binding = Binding("req1", ("p0", "b0", "r0"), ("d0", "boot1", "reg"), "abc")
    copy = Copy("kv", 0, 0, 0, 128, 128)
    plan = Plan(binding, "digest", 0, 0, 128, True, ((0, 0),), (copy,), ((0, "kv"),), first_token=5)
    for obj in (
        comp, contract, topo, Node("d0", "decode", "boot1", contract, "reg", topo), binding,
        Prefix(128, 128, {"c2a": ("h0",)}), Continuation((1, 2), {"max_new_tokens": 16}, None, None),
        Placement("req1", 0, 0, {"c2a": (0, 1)}), copy, plan, Completion("pdig", ((0, "kv"),)),
        Geometry("kv", (0, 1), 16, 128, 64, "bf16"), Region("boot1", 0, "kv", 4096, {"fd": 1}),
    ):
        assert not gc.is_tracked(obj)
    dec_plan = decode(msgspec.msgpack.decode(msgspec.msgpack.encode(plan)), Plan)
    assert dec_plan == plan and not gc.is_tracked(dec_plan) and not gc.is_tracked(dec_plan.copies[0])

    out = TokenOutput(
        token_id=7, text="", text_delta="", finished=False,
        tool_call_deltas=(ToolCallDelta(0, "call_1", "search", '{"q":"hi"}'),),
        tool_calls=(
            ParsedToolCall("call_1", "search", '{"q":"hi"}', complete=True),
            ParsedToolCall("call_2", "partial", '{"q":', complete=False),
        ),
    )
    wire = _token_output_to_wire("req-tc", out)
    assert wire.tool_call_deltas[0].arguments_delta == '{"q":"hi"}'
    restored = _wire_to_token_output(wire)
    assert restored.tool_call_deltas == out.tool_call_deltas and restored.tool_calls == out.tool_calls
    assert [tc.complete for tc in restored.tool_calls] == [True, False]


def test_isolated_frontend_process_http_sse_rpcs_and_timeout():
    async def run():
        cfg = SimpleNamespace(model_id="dummy-model", model_dir="", profile_config=None)
        blocked = FrontendEngineClient(cfg, _DummyTokenizer())
        blocked._writer = SimpleNamespace(write=lambda _b: None, drain=lambda: asyncio.sleep(10.0))
        await blocked._write_lock.acquire()
        try:
            with pytest.raises(asyncio.TimeoutError):
                await blocked._rpc(fipc.HealthCheckCmd(0), timeout=0.05)
            assert not blocked._pending_rpcs
        finally:
            blocked._write_lock.release()

        client = FrontendEngineClient(
            cfg, _DummyTokenizer(), engine_factory=_fake_engine_factory, startup_timeout=15.0,
        )
        await client.start()
        try:
            assert client.is_ready() and await client.check_health()
            app = create_serving_app(client, "dummy-model", GenerateConfig(max_new_tokens=16))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test",
            ) as http:
                assert (await http.get("/health")).status_code == 200
                snap = (await http.get("/metrics/json")).json()
                core_pid = snap["core_pid"]
                assert core_pid != os.getpid() and snap["root_log_level"] == logging.INFO
                assert f"pypto_core_pid {core_pid}" in (await http.get("/metrics")).text
                assert (await http.post("/reset_prefix_cache")).json()["cleared_blocks"] == 42

                r_chat = await http.post("/v1/chat/completions", json={
                    "model": "dummy-model",
                    "messages": [{"role": "user", "content": "ping"}],
                    "stream": False,
                })
                expected = f"hello from {core_pid} world"
                assert r_chat.json()["choices"][0]["message"]["content"] == expected
                assert r_chat.json()["usage"] == {
                    "prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6,
                }

                chunks = []
                async with http.stream(
                    "POST", "/v1/completions",
                    json={"model": "dummy-model", "prompt": "ping", "stream": True},
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            chunks.append(json.loads(line[6:]))
                text = "".join(c["choices"][0].get("text", "") for c in chunks if c.get("choices"))
                assert text == expected

                with pytest.raises(ValueError, match="prompt exceeds max_seq_len"):
                    gen = client.add_request(
                        "req-val-err", "raise-value-error", GenerateConfig(max_new_tokens=4),
                    )
                    async for _ in gen:
                        pass

                gen_u = client.add_request(
                    "req-unhealthy", "mark-unhealthy", GenerateConfig(max_new_tokens=4),
                )
                async for _ in gen_u:
                    pass
                assert not await client.check_health() and (await http.get("/health")).status_code == 503

            stream = client.add_request("abort-me", "slow-abort", GenerateConfig(max_new_tokens=32))
            async with contextlib.aclosing(stream):
                assert (await stream.__anext__()).text_delta == "tok0"
            assert "abort-me" not in client._request_queues
            await client.start_profile()
            await client.stop_profile()
        finally:
            assert await client.stop() is True and not client.is_ready()

    asyncio.run(run())
