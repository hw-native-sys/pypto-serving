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
import pytest

from pypto_serving.config.types import GenerateConfig, RuntimeConfig
from pypto_serving.pd import frontend_isolation as fi, integration
from pypto_serving.pd.config import Config, Endpoint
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
from pypto_serving.pd.service import QUARANTINE_RECLAIM_SECONDS, ExecutionError, PrefillReplay
from pypto_serving.serving.engine.async_engine import EngineConfig, TokenOutput
from pypto_serving.serving.server.frontend_engine import _CORE_SHUTDOWN_TIMEOUT_SECONDS
from pypto_serving.serving.server.server import ConstraintPreflight

_CONTRACT = Contract("mock", "mock-v41", "v1", (Component("kv", "kv", "page"),))
_TOPO = Topology(ranks=1, groups=((0,),))


def _make_node(node_id: str, role: str) -> Node:
    return Node(node_id, role, f"{role}-boot-1", _CONTRACT, f"{role}-reg-1", _TOPO, "fabric_v2", True)


def _make_pd_config() -> tuple[Config, Endpoint]:
    p_ep = Endpoint(node_id="prefill-0", host="127.0.0.1", port=8001)
    d_ep = Endpoint(node_id="decode-0", host="127.0.0.1", port=8002)
    cfg = Config(
        provider="fabric_v2", prefill=(p_ep,), decode=(d_ep,),
        capacity=4, handoff_timeout=5.0, request_timeout=10.0,
    )
    return cfg, d_ep


def _make_pd_headers(request_id: str, body: dict) -> dict[str, str]:
    peer = _make_node("prefill-0", "prefill")
    binding = Binding(request_id, peer.key, ("decode-0", "decode-boot-1", "decode-reg-1"), digest(body))
    ctx = {"binding": msgspec.to_builtins(binding), "peer": msgspec.to_builtins(peer)}
    return {"x-pd-context": json.dumps(ctx)}


class _DummyTokenizer:
    eos_token_id = 2
    output_parser_id = None


class _MockMetrics:
    def snapshot(self):
        return {"pd_core_pid": os.getpid(), "requests_finished": 2}

    def render_prometheus(self):
        return f"pypto_pd_core_pid {os.getpid()}\n"


class _MockPDDecodeService:
    def __init__(self, config: Config, endpoint: Endpoint):
        self.config, self.role, self.endpoint = config, "decode", endpoint
        self.closing, self.ready = False, True
        self.requests, self.chunks = {}, {}
        self.pins, self.cache = SimpleNamespace(active={}), SimpleNamespace(tiering=None)
        self.core = SimpleNamespace(config=SimpleNamespace(max_num_running_reqs=16))
        self.links = SimpleNamespace(verify=self._verify_link)
        self.cancelled_bindings, self.aborted_requests = [], []
        self.node = _make_node(endpoint.node_id, "decode")

    async def _verify_link(self, prefill, decode_node):
        return None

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
        if (digest(payload) if input_digest is None else input_digest) != binding.input_digest:
            raise ValueError("HTTP input differs from routed request")
        errors = {
            "req-cap-exhausted": (CapacityExhausted("decode full", stage="decode"), False),
            "req-cancelled": (None, True),
            "req-replay-uncertain": (PrefillReplay(binding.request, uncertain=True), False),
            "req-exec-error": (ExecutionError(binding.request), False),
        }
        err, cancelled = errors.get(binding.request, (None, False))
        prepared = asyncio.Event()
        prepared.set()
        cont = Continuation((1, 2, 3), asdict(GenerateConfig(max_new_tokens=8, stream=True)), None, None)
        entry = SimpleNamespace(
            binding=binding, continuation=cont, prepared=prepared,
            error=err, cancelled=cancelled, response_closed=False, aborted=False,
        )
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
            yield TokenOutput(
                token_id=10, text="Hello", text_delta="Hello", reasoning="think",
                reasoning_delta="think", finished=False, prompt_tokens=3, completion_tokens=1,
            )
            yield TokenOutput(
                token_id=11, text="Hello world", text_delta=" world", reasoning="think",
                reasoning_delta="", finished=True, finish_reason="stop",
                prompt_tokens=3, completion_tokens=2,
            )
        finally:
            self.requests.pop(request_id, None)


class _MockPDDecodeApp:
    def __init__(self, engine_config, config, endpoint, generate, chat_default_max_new_tokens):
        self.config, self.started = config, False
        self.service = _MockPDDecodeService(config, endpoint)
        self.engine = SimpleNamespace(
            config=engine_config, metrics=_MockMetrics(), reset_prefix_cache=lambda: 7,
            start_profile=self._noop, stop_profile=self._noop,
        )

    async def _noop(self):
        return None

    async def start(self):
        self.started = True

    async def stop(self):
        self.started = False


def _mock_app_factory(engine_config, config, endpoint, generate, chat_default_max_new_tokens):
    return _MockPDDecodeApp(engine_config, config, endpoint, generate, chat_default_max_new_tokens)


def test_pd_frontend_ipc_structs_gc_untracked_and_roundtrip():
    cmds = (
        fi.PdHealthCmd(1), fi.PdDescriptorCmd(2), fi.PdStatusCmd(3, "r1"),
        fi.PdCancelBindingCmd(4, b"{}"), fi.PdVerifyLinkCmd(5, ("p0", "b0"), b"{}"),
        fi.PdResetPrefixCacheCmd(6), fi.PdMetricsCmd(7, prometheus=True),
        fi.PdProfileCmd(8, active=True), fi.PdPrepareDecodeCmd(9, b"{}", b"{}", "abc"),
        fi.PdStreamDecodeCmd("r1"), fi.PdAbortDecodeCmd("r1"), fi.PdClosingCmd(),
    )
    for cmd in cmds:
        assert not gc.is_tracked(cmd)
        assert fi.decode_pd_frontend_command(fi.encode_pd_frontend_command(cmd)) == cmd
    for err in (
        fi.PdStreamErrorMsg("r1", RequestCancelled.code, "bye"),
        fi.PdStreamErrorMsg("r2", PREFILL_REPLAY, "replay", uncertain=False),
    ):
        assert not gc.is_tracked(err)
        assert fi.decode_pd_core_message(fi.encode_pd_core_message(err)) == err


def test_isolated_pd_decode_application_end_to_end():
    pd_cfg, decode_ep = _make_pd_config()
    app = fi.IsolatedDecodeApplication(
        EngineConfig(model_id="mock-v41", model_dir="/tmp/unused"),
        pd_cfg, decode_ep, _DummyTokenizer(), GenerateConfig(max_new_tokens=8),
        app_factory=_mock_app_factory, startup_timeout=30.0,
    )
    with TestClient(app.app) as client:
        assert app.engine_started and app.client._process is not None
        core_pid = app.client._process.pid
        assert core_pid != os.getpid()

        assert client.get("/health").status_code == 200
        desc = client.get("/internal/pd/descriptor")
        assert desc.status_code == 200 and desc.json()["node_id"] == "decode-0"
        assert desc.headers.get(MAX_RUNNING_HEADER) == "16"
        from pypto_serving.pd.integration import decode_admission_limit
        assert decode_admission_limit(SimpleNamespace(
            core=SimpleNamespace(config=SimpleNamespace(max_num_running_reqs=512)),
            cache=SimpleNamespace(
                group_partition_count=8, enable_prefix_cache=True,
                group_specs=(SimpleNamespace(max_requests_per_partition=64),),
            ),
        )) == 384
        assert client.get("/metrics/json").json()["pd_core_pid"] == core_pid
        assert f"pypto_pd_core_pid {core_pid}" in client.get("/metrics").text
        assert client.post("/reset_prefix_cache").json()["cleared_blocks"] == 7

        chat_stream = {"model": "mock-v41", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        chat_sync = {**chat_stream, "stream": False}
        with client.stream(
            "POST", "/v1/chat/completions", json=chat_stream,
            headers=_make_pd_headers("req-chat-stream", chat_stream),
        ) as resp:
            assert resp.status_code == 200
            lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[6:]) for line in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
        assert text == "Hello world"

        sync_resp = client.post(
            "/v1/chat/completions", json=chat_sync, headers=_make_pd_headers("req-chat-sync", chat_sync),
        )
        assert sync_resp.status_code == 200
        assert sync_resp.json()["choices"][0]["message"]["content"] == "Hello world"

        comp = {"model": "mock-v41", "prompt": "hi", "stream": True}
        with client.stream(
            "POST", "/v1/completions", json=comp, headers=_make_pd_headers("req-comp", comp),
        ) as resp:
            assert resp.status_code == 200
            assert [line for line in resp.iter_lines() if line.startswith("data: ")][-1] == "data: [DONE]"

        for rid, status, code in (
            ("req-cap-exhausted", 503, "capacity_exhausted"),
            ("req-cancelled", 499, RequestCancelled.code),
            ("req-replay-uncertain", 503, PREFILL_REPLAY_UNCERTAIN),
            ("req-exec-error", 500, "pd_execution_error"),
            ("req-stream-exec-err", 500, "pd_execution_error"),
        ):
            r = client.post(
                "/v1/chat/completions", json=chat_sync, headers=_make_pd_headers(rid, chat_sync),
            )
            assert r.status_code == status and r.json()["code"] == code
        val_resp = client.post(
            "/v1/chat/completions", json=chat_sync,
            headers=_make_pd_headers("req-stream-val-err", chat_sync),
        )
        assert val_resp.status_code == 400
        with client.stream(
            "POST", "/v1/chat/completions", json=chat_stream,
            headers=_make_pd_headers("req-stream-val-err", chat_stream),
        ) as resp:
            err_lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
        assert err_lines[-1] == "data: [DONE]"
        assert json.loads(err_lines[0][6:])["error"] == {
            "message": "malformed tool call output", "type": "invalid_model_output", "code": 400,
        }

        assert client.get("/internal/pd/requests/req-chat-stream").json()["core_pid"] == core_pid
        abort_b = Binding(
            "req-abort-1", ("prefill-0", "prefill-boot-1", "prefill-reg-1"),
            ("decode-0", "decode-boot-1", "decode-reg-1"), "deadbeef",
        )
        assert client.post("/internal/pd/abort", json=msgspec.to_builtins(abort_b)).json() == {
            "accepted": True,
        }
        assert client.get("/internal/pd/requests/req-abort-1").json()["cancelled_binding"] is True

    assert not app.engine_started and app.client._process is None


def test_pd_client_stop_budget_rpc_timeout_and_headless_preflight(monkeypatch):
    pd_cfg, decode_ep = _make_pd_config()
    engine_cfg = EngineConfig(model_id="mock-v41", model_dir="/tmp/unused", runtime_config=RuntimeConfig())
    client = fi.PDDecodeFrontendClient(engine_cfg, pd_cfg, decode_ep, GenerateConfig(max_new_tokens=8))
    recorded = {}

    async def fake_stop(proc, **kwargs):
        recorded.update(kwargs)
        return True

    monkeypatch.setattr(fi, "stop_core_process", fake_stop)

    async def run():
        assert await client.stop() is True
        expected = QUARANTINE_RECLAIM_SECONDS + pd_cfg.handoff_timeout + _CORE_SHUTDOWN_TIMEOUT_SECONDS
        assert recorded["timeout"] >= expected
        client._writer = SimpleNamespace(write=lambda _b: None, drain=lambda: asyncio.sleep(10.0))
        await client._write_lock.acquire()
        try:
            with pytest.raises(asyncio.TimeoutError):
                await client.rpc(fi.PdHealthCmd(0), timeout=0.05)
            assert not client._pending_rpcs
        finally:
            client._write_lock.release()

    asyncio.run(run())

    stub_adapter = SimpleNamespace(deployment=lambda *_a, **_kw: (0, {}), worker_factory=lambda **_kw: None)

    def stub_engine(cfg, tok, **_kw):
        core = SimpleNamespace(kv_cache_manager=SimpleNamespace(dplb_partition_load=None))
        return SimpleNamespace(config=cfg, tokenizer=tok, metrics=_MockMetrics(), single_core=lambda: core)

    monkeypatch.setattr(integration, "select_adapter", lambda _cls: stub_adapter)
    monkeypatch.setattr(integration, "AsyncLLMEngine", stub_engine)
    monkeypatch.setattr(integration, "Progress", lambda *_a, **_kw: SimpleNamespace(close=lambda: None))
    app = integration.Application(
        engine_cfg, pd_cfg, "decode", decode_ep, _DummyTokenizer(),
        GenerateConfig(max_new_tokens=8), create_http_server=False,
    )
    assert app.server is None and isinstance(app.service.preflight, ConstraintPreflight)
