# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit and multi-process tests for PD Decode frontend process isolation."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import gc
import json
import os
from types import SimpleNamespace

from fastapi.testclient import TestClient
import msgspec

from pypto_serving.config.types import GenerateConfig
from pypto_serving.pd.config import Config, Endpoint
from pypto_serving.pd.frontend_isolation import (
    IsolatedDecodeApplication,
    PdAbortDecodeCmd,
    PdCancelBindingCmd,
    PdClosingCmd,
    PdDescriptorCmd,
    PdHealthCmd,
    PdMetricsCmd,
    PdPrepareDecodeCmd,
    PdProfileCmd,
    PdResetPrefixCacheCmd,
    PdStatusCmd,
    PdStreamDecodeCmd,
    PdStreamErrorMsg,
    PdVerifyLinkCmd,
    decode_pd_core_message,
    decode_pd_frontend_command,
    encode_pd_core_message,
    encode_pd_frontend_command,
)
from pypto_serving.pd.protocol import (
    MAX_RUNNING_HEADER,
    PREFILL_REPLAY,
    PREFILL_REPLAY_UNCERTAIN,
    Binding,
    CapacityExhausted,
    Component,
    Continuation,
    Contract,
    Node,
    RequestCancelled,
    Topology,
    digest,
)
from pypto_serving.pd.service import ExecutionError, PrefillReplay
from pypto_serving.serving.engine.async_engine import EngineConfig, TokenOutput


class _MockMetrics:
    def snapshot(self):
        return {"pd_core_pid": os.getpid(), "requests_finished": 2}

    def render_prometheus(self):
        return f"pypto_pd_core_pid {os.getpid()}\n"


class _MockLinks:
    def __init__(self):
        self.verified = set()

    async def verify(self, prefill, decode_node):
        self.verified.add((prefill, decode_node.key))


class _MockEntry:
    def __init__(self, binding: Binding, continuation: Continuation, *, error=None, cancelled=False):
        self.binding = binding
        self.continuation = continuation
        self.prepared = asyncio.Event()
        self.prepared.set()
        self.error = error
        self.cancelled = cancelled
        self.response_closed = False
        self.aborted = False


class _MockPDDecodeService:
    def __init__(self, config: Config, endpoint: Endpoint):
        self.config = config
        self.role = "decode"
        self.endpoint = endpoint
        self.closing = False
        self.ready = True
        self.requests: dict[str, _MockEntry] = {}
        self.pins = SimpleNamespace(active={})
        self.chunks = {}
        self.cache = SimpleNamespace(tiering=None)
        self.core = SimpleNamespace(config=SimpleNamespace(max_num_running_reqs=16))
        self.links = _MockLinks()
        self.cancelled_bindings: list[str] = []
        self.aborted_requests: list[str] = []
        self.node = Node(
            node_id=endpoint.node_id,
            role="decode",
            boot="decode-boot-1",
            contract=Contract(
                adapter="mock",
                model="mock-v41",
                layout="v1",
                components=(Component(name="kv", group="kv", atomic="page"),),
            ),
            registry="decode-reg-1",
            topology=Topology(ranks=1, groups=((0,),)),
            provider="fabric_v2",
            healthy=True,
        )

    def is_ready(self) -> bool:
        return self.ready

    def status(self, request_id: str) -> dict:
        return {
            "request": request_id,
            "known": request_id in self.requests,
            "aborted": request_id in self.aborted_requests,
            "cancelled_binding": request_id in self.cancelled_bindings,
            "core_pid": os.getpid(),
        }

    def register_http(self, binding: Binding, payload, *, input_digest=None):
        actual = digest(payload) if input_digest is None else input_digest
        if actual != binding.input_digest:
            raise ValueError("HTTP input differs from routed request")
        if binding.request == "req-cap-exhausted":
            entry = _MockEntry(
                binding,
                Continuation((1, 2), asdict(GenerateConfig(max_new_tokens=8)), None, None),
                error=CapacityExhausted("decode full", stage="decode"),
            )
            self.requests[binding.request] = entry
            return entry
        if binding.request == "req-cancelled":
            entry = _MockEntry(
                binding,
                Continuation((1, 2), asdict(GenerateConfig(max_new_tokens=8)), None, None),
                cancelled=True,
            )
            self.requests[binding.request] = entry
            return entry
        if binding.request == "req-replay-uncertain":
            entry = _MockEntry(
                binding,
                Continuation((1, 2), asdict(GenerateConfig(max_new_tokens=8)), None, None),
                error=PrefillReplay(binding.request, uncertain=True),
            )
            self.requests[binding.request] = entry
            return entry
        if binding.request == "req-exec-error":
            entry = _MockEntry(
                binding,
                Continuation((1, 2), asdict(GenerateConfig(max_new_tokens=8)), None, None),
                error=ExecutionError(binding.request),
            )
            self.requests[binding.request] = entry
            return entry
        cont = Continuation(
            tokens=(1, 2, 3),
            config=asdict(GenerateConfig(max_new_tokens=8, stream=True)),
            parser=None,
            constraint=None,
        )
        entry = _MockEntry(binding, cont)
        self.requests[binding.request] = entry
        return entry

    async def cancel_binding(self, binding: Binding):
        self.cancelled_bindings.append(binding.request)

    async def abort(self, entry):
        entry.aborted = True
        self.aborted_requests.append(entry.binding.request)
        self.requests.pop(entry.binding.request, None)

    async def outputs(self, request_id: str, *args, **kwargs):
        _ = self.requests[request_id]
        try:
            if request_id == "req-stream-val-err":
                raise ValueError("malformed tool call output")
            if request_id == "req-stream-exec-err":
                raise RuntimeError("decode boom")
            if request_id == "req-slow-abort":
                yield TokenOutput(
                    token_id=10,
                    text="start",
                    text_delta="start",
                    finished=False,
                    prompt_tokens=3,
                    completion_tokens=1,
                )
                await asyncio.sleep(30.0)
                return
            yield TokenOutput(
                token_id=10,
                text="Hello",
                text_delta="Hello",
                reasoning="think",
                reasoning_delta="think",
                finished=False,
                prompt_tokens=3,
                completion_tokens=1,
            )
            yield TokenOutput(
                token_id=11,
                text="Hello world",
                text_delta=" world",
                reasoning="think",
                reasoning_delta="",
                finished=True,
                finish_reason="stop",
                prompt_tokens=3,
                completion_tokens=2,
            )
        finally:
            self.requests.pop(request_id, None)


class _MockPDDecodeApp:
    def __init__(self, engine_config, config, endpoint, generate, chat_default_max_new_tokens):
        self.config = config
        self.service = _MockPDDecodeService(config, endpoint)
        self.engine = SimpleNamespace(
            config=engine_config,
            metrics=_MockMetrics(),
            reset_prefix_cache=lambda: 7,
            start_profile=self._noop_async,
            stop_profile=self._noop_async,
        )
        self.started = False

    async def _noop_async(self):
        return None

    async def start(self):
        self.started = True

    async def stop(self):
        self.started = False


def _mock_pd_decode_app_factory(engine_config, config, endpoint, generate, chat_default_max_new_tokens):
    return _MockPDDecodeApp(engine_config, config, endpoint, generate, chat_default_max_new_tokens)


class _DummyTokenizer:
    eos_token_id = 2
    output_parser_id = None


def _make_pd_config() -> tuple[Config, Endpoint]:
    prefill = Endpoint(node_id="prefill-0", host="127.0.0.1", port=8001)
    decode_ep = Endpoint(node_id="decode-0", host="127.0.0.1", port=8002)
    cfg = Config(
        provider="fabric_v2",
        prefill=(prefill,),
        decode=(decode_ep,),
        capacity=4,
        handoff_timeout=5.0,
        request_timeout=10.0,
    )
    return cfg, decode_ep


def _make_pd_headers(request_id: str, body: dict) -> dict[str, str]:
    peer = Node(
        node_id="prefill-0",
        role="prefill",
        boot="prefill-boot-1",
        contract=Contract(
            adapter="mock",
            model="mock-v41",
            layout="v1",
            components=(Component(name="kv", group="kv", atomic="page"),),
        ),
        registry="prefill-reg-1",
        topology=Topology(ranks=1, groups=((0,),)),
        provider="fabric_v2",
        healthy=True,
    )
    binding = Binding(
        request=request_id,
        prefill=peer.key,
        decode=("decode-0", "decode-boot-1", "decode-reg-1"),
        input_digest=digest(body),
    )
    return {
        "x-pd-context": json.dumps(
            {
                "binding": msgspec.to_builtins(binding),
                "peer": msgspec.to_builtins(peer),
            }
        )
    }


def test_pd_frontend_ipc_structs_gc_untracked_and_roundtrip():
    cmds = [
        PdHealthCmd(rpc_id=1),
        PdDescriptorCmd(rpc_id=2),
        PdStatusCmd(rpc_id=3, request_id="r1"),
        PdCancelBindingCmd(rpc_id=4, binding_json=b"{}"),
        PdVerifyLinkCmd(rpc_id=5, prefill=("p0", "b0"), decode_json=b"{}"),
        PdResetPrefixCacheCmd(rpc_id=6),
        PdMetricsCmd(rpc_id=7, prometheus=True),
        PdProfileCmd(rpc_id=8, active=True),
        PdPrepareDecodeCmd(rpc_id=9, binding_json=b"{}", peer_json=b"{}", input_digest="abc"),
        PdStreamDecodeCmd(request_id="r1"),
        PdAbortDecodeCmd(request_id="r1"),
        PdClosingCmd(),
    ]
    for cmd in cmds:
        assert not gc.is_tracked(cmd), f"{type(cmd).__name__} should have gc=False"
        assert decode_pd_frontend_command(encode_pd_frontend_command(cmd)) == cmd

    for err in (
        PdStreamErrorMsg(request_id="r1", kind=RequestCancelled.code, message="bye"),
        PdStreamErrorMsg(request_id="r2", kind=PREFILL_REPLAY, message="replay", uncertain=False),
    ):
        assert not gc.is_tracked(err)
        assert decode_pd_core_message(encode_pd_core_message(err)) == err


def test_isolated_pd_decode_application_end_to_end():
    pd_cfg, decode_ep = _make_pd_config()
    engine_cfg = EngineConfig(model_id="mock-v41", model_dir="/tmp/unused")
    app = IsolatedDecodeApplication(
        engine_cfg,
        pd_cfg,
        decode_ep,
        _DummyTokenizer(),
        GenerateConfig(max_new_tokens=8),
        app_factory=_mock_pd_decode_app_factory,
        startup_timeout=30.0,
    )

    with TestClient(app.app) as client:
        assert app.engine_started is True
        assert app.client._process is not None
        core_pid = app.client._process.pid
        assert core_pid != os.getpid()

        # Health, descriptor, metrics, prefix cache reset
        assert client.get("/health").status_code == 200
        desc = client.get("/internal/pd/descriptor")
        assert desc.status_code == 200
        assert desc.json()["node_id"] == "decode-0"
        assert desc.headers.get(MAX_RUNNING_HEADER) == "16"

        metrics_json = client.get("/metrics/json")
        assert metrics_json.status_code == 200
        assert metrics_json.json()["pd_core_pid"] == core_pid

        metrics_prom = client.get("/metrics")
        assert metrics_prom.status_code == 200
        assert f"pypto_pd_core_pid {core_pid}" in metrics_prom.text

        reset = client.post("/reset_prefix_cache")
        assert reset.status_code == 200
        assert reset.json()["cleared_blocks"] == 7

        # Streaming chat completion
        chat_body = {
            "model": "mock-v41",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        headers = _make_pd_headers("req-chat-stream", chat_body)
        with client.stream("POST", "/v1/chat/completions", json=chat_body, headers=headers) as resp:
            assert resp.status_code == 200
            lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[len("data: "):]) for line in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
        assert text == "Hello world"

        # Non-streaming chat completion
        chat_non_stream = {
            "model": "mock-v41",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        }
        resp = client.post(
            "/v1/chat/completions",
            json=chat_non_stream,
            headers=_make_pd_headers("req-chat-sync", chat_non_stream),
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "Hello world"

        # Streaming text completion
        comp_body = {"model": "mock-v41", "prompt": "hi", "stream": True}
        with client.stream(
            "POST",
            "/v1/completions",
            json=comp_body,
            headers=_make_pd_headers("req-comp-stream", comp_body),
        ) as resp:
            assert resp.status_code == 200
            lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"

        # Typed PD error propagation: CapacityExhausted -> 503, RequestCancelled -> 499,
        # PrefillReplay -> 503 with replay code, ExecutionError -> 500
        cap_resp = client.post(
            "/v1/chat/completions",
            json=chat_non_stream,
            headers=_make_pd_headers("req-cap-exhausted", chat_non_stream),
        )
        assert cap_resp.status_code == 503
        assert cap_resp.json()["code"] == "capacity_exhausted"
        assert cap_resp.json()["stage"] == "decode"

        cancel_resp = client.post(
            "/v1/chat/completions",
            json=chat_non_stream,
            headers=_make_pd_headers("req-cancelled", chat_non_stream),
        )
        assert cancel_resp.status_code == 499
        assert cancel_resp.json()["code"] == RequestCancelled.code

        replay_resp = client.post(
            "/v1/chat/completions",
            json=chat_non_stream,
            headers=_make_pd_headers("req-replay-uncertain", chat_non_stream),
        )
        assert replay_resp.status_code == 503
        assert replay_resp.json()["code"] == PREFILL_REPLAY_UNCERTAIN
        assert replay_resp.json()["request_id"] == "req-replay-uncertain"

        exec_resp = client.post(
            "/v1/chat/completions",
            json=chat_non_stream,
            headers=_make_pd_headers("req-exec-error", chat_non_stream),
        )
        assert exec_resp.status_code == 500
        assert exec_resp.json()["code"] == "pd_execution_error"
        assert exec_resp.json()["request_id"] == "req-exec-error"

        # Stream ValueError preserves HTTP 400 (non-streaming) and SSE 400 (streaming).
        val_err_sync = client.post(
            "/v1/chat/completions",
            json=chat_non_stream,
            headers=_make_pd_headers("req-stream-val-err", chat_non_stream),
        )
        assert val_err_sync.status_code == 400

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json=chat_body,
            headers=_make_pd_headers("req-stream-val-err", chat_body),
        ) as val_err_stream:
            assert val_err_stream.status_code == 200
            err_lines = [line for line in val_err_stream.iter_lines() if line.startswith("data: ")]
        assert err_lines[-1] == "data: [DONE]"
        err_payload = json.loads(err_lines[0][len("data: "):])
        assert err_payload["error"]["type"] == "invalid_model_output"
        assert err_payload["error"]["code"] == 400

        # Stream execution error reconstructs ExecutionError(request_id) without TypeError.
        stream_err_resp = client.post(
            "/v1/chat/completions",
            json=chat_non_stream,
            headers=_make_pd_headers("req-stream-exec-err", chat_non_stream),
        )
        assert stream_err_resp.status_code == 500
        assert stream_err_resp.json()["code"] == "pd_execution_error"
        assert stream_err_resp.json()["request_id"] == "req-stream-exec-err"

        # Status & internal abort RPC (verify remote effect in child process via status)
        st = client.get("/internal/pd/requests/req-chat-stream")
        assert st.status_code == 200
        assert st.json()["core_pid"] == core_pid

        abort_binding = Binding(
            request="req-abort-1",
            prefill=("prefill-0", "prefill-boot-1", "prefill-reg-1"),
            decode=("decode-0", "decode-boot-1", "decode-reg-1"),
            input_digest="deadbeef",
        )
        ab = client.post("/internal/pd/abort", json=msgspec.to_builtins(abort_binding))
        assert ab.status_code == 200
        assert ab.json() == {"accepted": True}
        st_aborted = client.get("/internal/pd/requests/req-abort-1")
        assert st_aborted.status_code == 200
        assert st_aborted.json()["cancelled_binding"] is True

    assert app.engine_started is False
    assert app.client._process is None


def test_pd_client_stop_uses_pd_retirement_budget_and_rpc_bounds_blocked_write(monkeypatch):
    import pytest
    from pypto_serving.pd import frontend_isolation as fi
    from pypto_serving.pd.service import QUARANTINE_RECLAIM_SECONDS
    from pypto_serving.serving.server.frontend_engine import _CORE_SHUTDOWN_TIMEOUT_SECONDS

    pd_cfg, decode_ep = _make_pd_config()
    engine_cfg = EngineConfig(model_id="mock-v41", model_dir="/tmp/unused")
    client = fi.PDDecodeFrontendClient(
        engine_cfg, pd_cfg, decode_ep, GenerateConfig(max_new_tokens=8),
    )
    recorded = {}

    async def fake_stop_core_process(proc, **kwargs):
        recorded.update(kwargs)
        return True

    monkeypatch.setattr(fi, "stop_core_process", fake_stop_core_process)

    async def run():
        assert await client.stop() is True
        expected_min = QUARANTINE_RECLAIM_SECONDS + pd_cfg.handoff_timeout + _CORE_SHUTDOWN_TIMEOUT_SECONDS
        assert recorded["timeout"] >= expected_min

        # Blocked write lock must respect rpc timeout.
        client._writer = SimpleNamespace(write=lambda _b: None, drain=lambda: asyncio.sleep(10.0))
        await client._write_lock.acquire()
        try:
            with pytest.raises(asyncio.TimeoutError):
                await client.rpc(PdHealthCmd(rpc_id=0), timeout=0.05)
            assert not client._pending_rpcs
        finally:
            client._write_lock.release()

    asyncio.run(run())


def test_pd_application_without_http_server_still_wires_service_preflight(monkeypatch):
    from pypto_serving.config.types import RuntimeConfig
    from pypto_serving.pd import integration
    from pypto_serving.serving.server.server import ConstraintPreflight

    pd_cfg, decode_ep = _make_pd_config()
    engine_cfg = EngineConfig(
        model_id="mock-v41", model_dir="/tmp/unused", runtime_config=RuntimeConfig(),
    )

    class _StubAdapter:
        def deployment(self, *_a, **_kw):
            return 0, {}

        def worker_factory(self, **_kw):
            return None

    class _StubEngine:
        def __init__(self, cfg, tokenizer, **_kw):
            self.config = cfg
            self.tokenizer = tokenizer
            self.metrics = _MockMetrics()

        def single_core(self):
            return SimpleNamespace(kv_cache_manager=SimpleNamespace(dplb_partition_load=None))

    monkeypatch.setattr(integration, "select_adapter", lambda _cls: _StubAdapter())
    monkeypatch.setattr(integration, "AsyncLLMEngine", _StubEngine)
    monkeypatch.setattr(integration, "Progress", lambda *_a, **_kw: SimpleNamespace(close=lambda: None))

    app = integration.Application(
        engine_cfg,
        pd_cfg,
        "decode",
        decode_ep,
        _DummyTokenizer(),
        GenerateConfig(max_new_tokens=8),
        create_http_server=False,
    )
    assert app.server is None
    assert isinstance(app.service.preflight, ConstraintPreflight)
