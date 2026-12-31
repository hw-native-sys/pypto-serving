# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import asyncio
import contextlib
import gc
import json
import logging
import os
from types import SimpleNamespace

import httpx
import pytest

from pypto_serving.config.types import GenerateConfig
from pypto_serving.serving.engine.async_engine import TokenOutput
from pypto_serving.serving.reasoning import ParsedToolCall, ToolCallDelta
from pypto_serving.serving.server.frontend_engine import (
    FrontendEngineClient,
    _token_output_to_wire,
    _wire_to_token_output,
)
from pypto_serving.serving.server.frontend_ipc import (
    AbortRequestCmd,
    CoreReadyMsg,
    HealthCheckCmd,
    MetricsCmd,
    ProfileCmd,
    RequestErrorMsg,
    ResetPrefixCacheCmd,
    RpcReplyMsg,
    ShutdownCoreCmd,
    SubmitRequestCmd,
    TokenDeltaMsg,
    decode_core_message,
    decode_frontend_command,
    encode_core_message,
    encode_frontend_command,
)
from pypto_serving.serving.server.server import create_serving_app


class _FakeMetrics:
    def __init__(self, core_pid: int) -> None:
        self._core_pid = core_pid

    def snapshot(self) -> dict:
        return {
            "core_pid": self._core_pid,
            "root_log_level": logging.getLogger().getEffectiveLevel(),
            "requests_running": 0,
        }

    def render_prometheus(self) -> str:
        return f"pypto_core_pid {self._core_pid}\n"


class _FakeEngine:
    """Minimal AsyncLLMEngine fake executed inside the spawned EngineCore process."""

    def __init__(self, config) -> None:
        self.config = config
        self.pid = os.getpid()
        self.metrics = _FakeMetrics(self.pid)
        self.started = False
        self.healthy = True
        self.profile_active = False
        self.reset_calls = 0
        self.aborted: list[str] = []

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> bool:
        self.started = False
        return True

    def is_ready(self) -> bool:
        return self.started and self.healthy

    def reset_prefix_cache(self) -> int:
        self.reset_calls += 1
        return 42

    async def start_profile(self) -> None:
        self.profile_active = True

    async def stop_profile(self) -> None:
        self.profile_active = False

    async def abort_request(self, request_id: str) -> None:
        self.aborted.append(request_id)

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
                    token_id=i,
                    text=f"tok{i}",
                    text_delta=f"tok{i}",
                    finished=False,
                    prompt_tokens=2,
                    completion_tokens=i + 1,
                )
            return
        chunks = [f"hello from {self.pid}", " world"]
        acc = ""
        for idx, piece in enumerate(chunks):
            acc += piece
            done = idx == len(chunks) - 1
            yield TokenOutput(
                token_id=10 + idx,
                text=acc,
                text_delta=piece,
                finished=done,
                finish_reason="stop" if done else "",
                prompt_tokens=4,
                completion_tokens=idx + 1,
                token_ids=(10, 11) if done else (),
            )


def _fake_engine_factory(config):
    return _FakeEngine(config)


class _DummyTokenizer:
    def apply_chat_template(self, messages, **_kwargs) -> str:
        return " ".join(m.get("content", "") or "" for m in messages)


def test_frontend_ipc_structs_bypass_gc_and_roundtrip():
    cmds = (
        SubmitRequestCmd("r1", "hi", {"max_new_tokens": 4}),
        AbortRequestCmd("r1"),
        HealthCheckCmd(1),
        MetricsCmd(2, prometheus=True),
        ResetPrefixCacheCmd(3),
        ProfileCmd(4, active=True),
        ShutdownCoreCmd(),
    )
    msgs = (
        CoreReadyMsg(ok=True),
        TokenDeltaMsg(request_id="r1", text="hi", text_delta="hi", finished=True, finish_reason="stop"),
        RequestErrorMsg(request_id="r1", error="boom", error_type="ValueError"),
        RpcReplyMsg(rpc_id=1, ok=True, payload=b"ok"),
    )
    for obj in cmds:
        assert gc.is_tracked(obj) is False
        decoded = decode_frontend_command(encode_frontend_command(obj))
        assert decoded == obj
        assert gc.is_tracked(decoded) is False
    for obj in msgs:
        assert gc.is_tracked(obj) is False
        decoded = decode_core_message(encode_core_message(obj))
        assert decoded == obj
        assert gc.is_tracked(decoded) is False


def test_tool_call_delta_wire_roundtrip_uses_arguments_field():
    out = TokenOutput(
        token_id=7,
        text="",
        text_delta="",
        finished=False,
        tool_call_deltas=(ToolCallDelta(index=0, id="call_1", name="search", arguments='{"q":"hi"}'),),
        tool_calls=(
            ParsedToolCall(id="call_1", name="search", arguments='{"q":"hi"}', complete=True),
            ParsedToolCall(id="call_2", name="partial", arguments='{"q":', complete=False),
        ),
    )
    wire = _token_output_to_wire("req-tc", out)
    assert wire.tool_call_deltas[0].arguments_delta == '{"q":"hi"}'
    assert wire.tool_calls[0].complete is True
    assert wire.tool_calls[1].complete is False
    restored = _wire_to_token_output(wire)
    assert restored.tool_call_deltas == out.tool_call_deltas
    assert restored.tool_calls == out.tool_calls
    assert restored.tool_calls[0].complete is True
    assert restored.tool_calls[1].complete is False


def test_frontend_rpc_bounds_blocked_write_within_timeout():
    async def run():
        cfg = SimpleNamespace(model_id="dummy-model", model_dir="", profile_config=None)
        client = FrontendEngineClient(cfg, _DummyTokenizer())
        client._writer = SimpleNamespace(write=lambda _b: None, drain=lambda: asyncio.sleep(10.0))
        await client._write_lock.acquire()
        try:
            with pytest.raises(asyncio.TimeoutError):
                await client._rpc(HealthCheckCmd(rpc_id=0), timeout=0.05)
            assert not client._pending_rpcs
        finally:
            client._write_lock.release()

    asyncio.run(run())


def test_isolated_frontend_process_serves_http_sse_and_rpcs():
    async def run():
        cfg = SimpleNamespace(model_id="dummy-model", model_dir="", profile_config=None)
        client = FrontendEngineClient(
            cfg,
            _DummyTokenizer(),
            engine_factory=_fake_engine_factory,
            startup_timeout=15.0,
        )
        await client.start()
        try:
            assert client.is_ready() is True
            assert await client.check_health() is True
            app = create_serving_app(client, "dummy-model", GenerateConfig(max_new_tokens=16))
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                # Health & isolated core PID check via /metrics/json and /metrics.
                r_health = await http.get("/health")
                assert r_health.status_code == 200
                r_snap = await http.get("/metrics/json")
                assert r_snap.status_code == 200
                snap = r_snap.json()
                core_pid = snap["core_pid"]
                assert core_pid != os.getpid()
                assert snap["root_log_level"] == logging.INFO

                r_prom = await http.get("/metrics")
                assert r_prom.status_code == 200
                assert f"pypto_core_pid {core_pid}" in r_prom.text

                # Prefix-cache reset RPC.
                r_reset = await http.post("/reset_prefix_cache")
                assert r_reset.status_code == 200
                assert r_reset.json()["cleared_blocks"] == 42

                # Non-streaming chat completion.
                r_chat = await http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "dummy-model",
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": False,
                    },
                )
                assert r_chat.status_code == 200
                body = r_chat.json()
                assert body["choices"][0]["message"]["content"] == f"hello from {core_pid} world"
                assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}

                # Streaming SSE completion.
                chunks = []
                async with http.stream(
                    "POST",
                    "/v1/completions",
                    json={"model": "dummy-model", "prompt": "ping", "stream": True},
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            chunks.append(json.loads(line[6:]))
                text = "".join(
                    c["choices"][0].get("text", "")
                    for c in chunks
                    if c.get("choices")
                )
                assert text == f"hello from {core_pid} world"

                # ValueError from core must propagate as ValueError (not RuntimeError).
                with pytest.raises(ValueError, match="prompt exceeds max_seq_len"):
                    async for _ in client.add_request(
                        "req-val-err", "raise-value-error", GenerateConfig(max_new_tokens=4)
                    ):
                        pass

                # Live health check must detect when EngineCore becomes unready even while alive.
                async for _ in client.add_request(
                    "req-unhealthy", "mark-unhealthy", GenerateConfig(max_new_tokens=4)
                ):
                    pass
                assert await client.check_health() is False
                assert (await http.get("/health")).status_code == 503

            # Verify early client abort propagates cleanly without breaking subsequent requests.
            stream = client.add_request("abort-me", "slow-abort", GenerateConfig(max_new_tokens=32))
            async with contextlib.aclosing(stream):
                first = await stream.__anext__()
                assert first.text_delta == "tok0"
            assert "abort-me" not in client._request_queues

            # Profile RPC roundtrip.
            await client.start_profile()
            await client.stop_profile()
        finally:
            stopped_cleanly = await client.stop()
            assert stopped_cleanly is True
            assert client.is_ready() is False

    asyncio.run(run())
