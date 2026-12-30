# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from pypto_serving.config.types import GenerateConfig
from pypto_serving.observability import InMemoryStatLogger, pd_diag
from pypto_serving.observability import pd_diag_transport as transport
from pypto_serving.observability.servingbench_trace import trace_session
from pypto_serving.pd.integration import Server
from pypto_serving.serving.engine.async_engine import TokenOutput
from pypto_serving.serving.server.server import ServingServer
from ..pd.test_coordination import Peers, config, request

LINES = "/pd_diag/v1/lines"


async def query(app, **params):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get(LINES, params=params)


def test_switch_and_cursor(monkeypatch):
    monkeypatch.delenv("PYPTO_SERVING_PD_DIAG", raising=False)
    pd_diag.refresh()
    server = ServingServer(None, "model", GenerateConfig())
    assert asyncio.run(query(server.app)).status_code == 404
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    server = ServingServer(None, "model", GenerateConfig())
    ring = transport.DiagnosticRing(capacity=6)
    monkeypatch.setattr(transport, "_ring", ring)
    for i in range(6):
        ring.append(str(i).encode() * 2)
    page = asyncio.run(query(server.app, max_bytes=1))
    assert page.content == b"4\tpypto\t33\n"
    assert page.headers["x-pd-overwritten"] == "3"
    assert page.headers["x-pd-first-seq"] == page.headers["x-pd-last-seq"] == "4"
    assert page.headers["x-pd-head-seq"] == "6"
    assert asyncio.run(query(server.app, run=ring.run, after=4)).content == b"5\tpypto\t44\n6\tpypto\t55\n"
    assert not asyncio.run(query(server.app, run=ring.run, after=6)).content
    assert asyncio.run(query(server.app, run="stale")).status_code == 409
    assert asyncio.run(query(server.app, after=-1)).status_code == 400


def test_router_diag_route_uses_admin_token_when_configured(monkeypatch):
    from pypto_serving.router.app import ServingRouter
    from pypto_serving.router.config import ReplicaSpec, RouterConfig

    class _Client:
        async def aclose(self):
            pass

    async def call(app, headers=None):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            return await client.get(LINES, headers=headers)

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()

    def make_router(admin_token):
        ring = transport.DiagnosticRing()
        ring.append(b"hello")
        monkeypatch.setattr(transport, "_ring", ring)
        return ServingRouter(
            RouterConfig(replicas=(ReplicaSpec("r", "127.0.0.1", 8000),)),
            client_factory=lambda _c: _Client(),
            admin_token=admin_token,
        )

    open_router = make_router(None)
    response = asyncio.run(call(open_router.app))
    assert response.status_code == 200
    assert response.text == "1\tpypto\thello\n"

    secured = make_router("s3cret")
    for headers in (None, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret"}):
        response = asyncio.run(call(secured.app, headers))
        assert response.status_code == 401
        assert response.json() == {"object": "error", "message": "admin token required"}
    response = asyncio.run(call(secured.app, {"Authorization": "Bearer s3cret"}))
    assert response.status_code == 200
    assert response.text == "1\tpypto\thello\n"


@pytest.mark.parametrize("traced", [True, False])
def test_three_sources(monkeypatch, tmp_path, traced):
    """Real Router, P/D HTTP handlers and rings. Substitute model execution and handoff."""
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    monkeypatch.chdir(tmp_path)
    pd_diag.refresh()

    manifests = []

    async def read_and_export(role, app):
        with trace_session(role, 0):
            page = await query(app)
        path, = tmp_path.glob(f"profile_out/servingbench/{role}-*/trace.json")
        trace = json.loads(path.read_text())
        manifests.append(trace["metadata"]["selected_requests"])
        assert trace["metadata"]["run"] == page.headers["x-pd-run"]
        assert [event["args"] for event in trace["traceEvents"]] == [
            dict(seq=int(seq), source=source, record=json.loads(payload))
            for seq, source, payload in (line.split("\t") for line in page.text.splitlines())
        ]
        return page

    async def run():
        cfg = config()
        peers = Peers(cfg)
        peers.stream_body = ('data: {"choices":[{"text":"answer","finish_reason":"stop"}],'
                             '"usage":{"prompt_tokens":2,"completion_tokens":1}}\n\ndata: [DONE]\n\n')
        router = peers.router(cfg)
        monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
        if traced:
            monkeypatch.setenv(pd_diag._TRACE_ROLE, "router")
            pd_diag.refresh()
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request({"prompt": "hi", "stream": True}), "/v1/completions")
            assert "answer" in "".join([part async for part in response.body_iterator])
        pages = {"router": await read_and_export("router", router.app)}
        for outgoing in peers.requests:
            node = peers.nodes[outgoing.url.host]
            if traced:
                monkeypatch.setenv(pd_diag._TRACE_ROLE, node.role)
                pd_diag.refresh()
            monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
            engine = SimpleNamespace(config=SimpleNamespace(model_id="model"), tokenizer=None,
                                     metrics=InMemoryStatLogger("model", [0]),
                                     start_profile=None, stop_profile=None, _tokenize_prompt=lambda _: [1, 2])
            entry = SimpleNamespace(prepared=asyncio.Event(), transferred=asyncio.Event(), error=None,
                                    cancelled=False, continuation=SimpleNamespace(config={}, tokens=(1, 2)))
            entry.prepared.set()

            def register(binding, *args, **kwargs):
                entry.binding = binding
                return entry

            async def outputs(*args):
                yield TokenOutput(text="a")
                yield TokenOutput(text="ab", finished=True, finish_reason="FINISHED_LENGTH",
                                  prompt_tokens=2, completion_tokens=2)

            service = SimpleNamespace(role=node.role, node=node, is_ready=lambda: True, outputs=outputs,
                                      register_http=register, config=SimpleNamespace(handoff_timeout=2),
                                      adapter=Mock(), prefill=AsyncMock())
            server = Server(service, engine, GenerateConfig())
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),
                                         base_url="http://test") as client:
                result = await client.post("/v1/completions", headers=outgoing.headers, content=outgoing.content)
                assert result.status_code == 200, result.text
            await server.close_inputs()
            pages[node.role] = await read_and_export(node.role, server.app)
        return pages

    pages = asyncio.run(run())
    assert len({page.headers["x-pd-run"] for page in pages.values()}) == 3
    rows = {side: [json.loads(line.split("\t")[2]) for line in page.text.splitlines()]
            for side, page in pages.items()}
    assert len({row["request_id"] for batch in rows.values() for row in batch}) == 1
    assert manifests[0] == manifests[1] == manifests[2]
    expected = {"end_to_end_ttft", "request_summary", "pd_proxy_request"}
    if traced:
        expected.update(("router.entry", "router.attempt"))
        assert manifests[0][0].startswith("sb-")
    assert {row["span"] for row in rows["router"]} == expected
    assert {row["span"] for row in rows["prefill"]} == {"router", "req_resolve", "tokenizer", "http_complete"}
    assert {row["span"] for row in rows["decode"]} == {"router", "req_resolve", "output_interval", "http_complete"}


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("role", ["prefill", "mixed"])
def test_prefill_worker_events_and_ipc(monkeypatch, enabled, split, role):
    from pypto_serving.serving.memory.kv_cache import KvCacheManager
    from pypto_serving.serving.server.ipc import (
        NewRequestData, PrefillRequest, StepCommand, decode_result, encode_result,
    )
    from pypto_serving.serving.server.serving_worker import WorkerProcess
    from .device_sampling_fakes import _DeviceTopkExecutor, _RoutingSampler, _model

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", str(int(enabled)))
    pd_diag.refresh()
    ring = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", ring)
    model = _model(max_batch_size=1)
    worker = WorkerProcess.__new__(WorkerProcess)
    if enabled and role == "mixed":
        monkeypatch.setenv(pd_diag._TRACE_ROLE, role)
        pd_diag.refresh()
    worker.config = SimpleNamespace(executor_kwargs={"execution_role": role})
    worker._services = None
    worker._last_tokens = {}
    worker.executor = _DeviceTopkExecutor(KvCacheManager(), token_id=7)
    worker.sampler = _RoutingSampler(host_token_id=9, candidate_token_id=7)
    worker.model_record = SimpleNamespace(config=model.config, runtime_model=model)
    worker._req_cache = {"r": NewRequestData("r", [1], temperature=0.8, top_p=1.0, top_k=4)}
    prefill = PrefillRequest(request_id="r", chunk_tokens=[1], num_computed_tokens=0, block_ids=[0])
    cmd = StepCommand([], [prefill], [], [], step_id=3)
    if split:
        batch = SimpleNamespace(has_terminal_chunk=True, allow_device_greedy_sampling=False,
                                allow_device_topk_sampling=True)
        logits, candidates = worker.executor._result_tensors(1, 10, True)
        pending = SimpleNamespace(logits=logits, sampling_candidates=candidates, sampled_token_ids=None)
        worker.executor.reclaim_prepared_prefill = lambda ticket: ticket
        work = SimpleNamespace(cmd=cmd, scheduled=[prefill], batch=batch, pending=pending,
                               diag_started_ns=pd_diag.now_ns())
        step = worker._reclaim_pending_prefill(work=work)
    else:
        step = worker._execute_step(cmd)
    result = decode_result(encode_result(step))
    assert result.new_tokens == {"r": [7]}
    if enabled:
        assert all(json.loads(payload)["role"] == role for _, payload in ring.records)
        start, end = result.worker_interval_ns
        assert start <= result.sample_ready_ns["r"] <= end
        assert [json.loads(payload)["span"] for _, payload in ring.records] == [
            "forward", "sampling", "worker.forward",
        ]
    else:
        assert not ring.records and result.worker_interval_ns is None and not result.sample_ready_ns


def _spy_metrics():
    calls = []

    class Metrics:
        def __getattr__(self, name):
            def call(*args, **kwargs):
                calls.append((name, args, kwargs))
            return call

    return Metrics(), calls


def test_pd_stream_error_event_records_error_finish_reason(monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
    metrics, calls = _spy_metrics()

    async def run():
        async def iterator():
            yield b'data: {"choices":[{"text":"x"}]}\n\n'
            yield b'data: {"error":{"message":"decode failed"}}\n\n'
            yield b"data: [DONE]\n\n"

        return [chunk async for chunk in Server.stream(iterator(), "rid", 1, metrics, enabled=True)]

    chunks = asyncio.run(run())
    assert chunks[-1] == b"data: [DONE]\n\n" and b"decode failed" in chunks[1]
    finishes = [args for name, args, _ in calls if name == "finish_request"]
    assert finishes and finishes[-1][2] == "error"


def test_pd_stream_cancel_records_finished_aborted(monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
    metrics, calls = _spy_metrics()

    async def run():
        async def iterator():
            yield b'data: {"choices":[{"text":"x"}]}\n\n'
            await asyncio.Event().wait()

        stream = Server.stream(iterator(), "rid", 1, metrics, enabled=True)
        first = await anext(stream)
        await stream.aclose()
        return first

    assert asyncio.run(run()).startswith(b"data: ")
    finishes = [args for name, args, _ in calls if name == "finish_request"]
    assert finishes and finishes[-1][2] == "finished_aborted"


def test_router_stream_prefill_error_records_upstream_status(monkeypatch):
    from starlette.requests import Request as StarletteRequest

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    ring = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", ring)

    async def run():
        cfg = config()
        peers = Peers(cfg)
        peers.p_hold = asyncio.Event()
        peers.errors["p0"] = httpx.Response(422, json={"detail": "prefill failed"})
        router = peers.router(cfg)
        body = json.dumps({"prompt": "hi", "stream": True}).encode()

        async def receive():
            nonlocal body
            if body is not None:
                message, body = {"type": "http.request", "body": body}, None
                return message
            await asyncio.Event().wait()

        req = StarletteRequest({"type": "http", "method": "POST", "path": "/v1/completions",
                                "headers": [(b"x-session-id", b"c")]}, receive)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(req, "/v1/completions")
            assert response.status_code == 200
            first = await anext(response.body_iterator)
            peers.p_hold.set()
            body_out = first + "".join([part async for part in response.body_iterator])
            assert body_out.endswith("data: [DONE]\n\n")

    asyncio.run(run())
    rows = [json.loads(payload) for _, payload in ring.records]
    proxy = [row for row in rows if row.get("span") == "pd_proxy_request"]
    assert len(proxy) == 1
    assert proxy[0]["status"] == "error"
    assert proxy[0]["http_status"] == 422


def test_prefill_reclaim_failure_marks_worker_forward_error(monkeypatch):
    from pypto_serving.serving.server.serving_worker import WorkerProcess

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    ring = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", ring)
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.config = SimpleNamespace(executor_kwargs={"execution_role": "prefill"})

    def fail(_pending):
        raise RuntimeError("reclaim failed")

    worker.executor = SimpleNamespace(reclaim_prepared_prefill=fail)
    work = SimpleNamespace(
        cmd=SimpleNamespace(step_id=9, prefill_requests=[SimpleNamespace(request_id="r")]),
        scheduled=[], batch=None, pending=object(), diag_started_ns=pd_diag.now_ns(),
    )
    result = worker._reclaim_pending_prefill(work)
    assert result.error == "reclaim failed"
    rows = [json.loads(payload) for _, payload in ring.records]
    forward = [row for row in rows if row["span"] == "worker.forward"]
    assert forward and forward[-1]["status"] == "error"


def test_pd_stream_disabled_does_not_parse_or_record(monkeypatch):
    from pypto_serving.pd import integration

    monkeypatch.setattr(pd_diag, "ENABLED", False)
    calls = []

    class Metrics:
        def __getattr__(self, name):
            def call(*args, **kwargs):
                calls.append(name)
            return call

    def fail(*args, **kwargs):
        raise AssertionError("json.loads must not run for a disabled stream")

    monkeypatch.setattr(integration.json, "loads", fail)

    async def run():
        async def iterator():
            yield b'data: {"choices":[{"text":"x"}],"usage":{"completion_tokens":1}}\n\n'
            yield b"data: [DONE]\n\n"

        chunks = []
        async for chunk in Server.stream(iterator(), "rid", 1, Metrics(), enabled=False):
            chunks.append(chunk)
        return chunks

    assert len(asyncio.run(run())) == 2
    assert calls == []


def test_pd_disabled_server_does_not_write_metrics(monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "0")
    pd_diag.refresh()
    calls = []

    class Metrics:
        def __getattr__(self, name):
            def call(*args, **kwargs):
                calls.append(name)
            return call

    async def run():
        cfg = config()
        peers = Peers(cfg)
        peers.stream_body = ('data: {"choices":[{"text":"answer"}]}\n\n'
                             'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
                             'data: [DONE]\n\n')
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request({"prompt": "hi", "stream": True}), "/v1/completions")
            assert "answer" in "".join([part async for part in response.body_iterator])
        outgoing = next(r for r in peers.requests if peers.nodes[r.url.host].role == "decode")
        node = peers.nodes[outgoing.url.host]
        engine = SimpleNamespace(config=SimpleNamespace(model_id="model"), tokenizer=None,
                                 metrics=Metrics(), start_profile=None, stop_profile=None,
                                 _tokenize_prompt=lambda _: [1, 2])
        entry = SimpleNamespace(prepared=asyncio.Event(), transferred=asyncio.Event(), error=None,
                                cancelled=False, continuation=SimpleNamespace(config={}, tokens=(1, 2)))
        entry.prepared.set()

        def register(binding, *args, **kwargs):
            entry.binding = binding
            return entry

        async def outputs(*args):
            yield TokenOutput(text="a")
            yield TokenOutput(text="ab", finished=True, finish_reason="FINISHED_LENGTH",
                              prompt_tokens=2, completion_tokens=2)

        service = SimpleNamespace(role=node.role, node=node, is_ready=lambda: True, outputs=outputs,
                                  register_http=register, config=SimpleNamespace(handoff_timeout=2),
                                  adapter=Mock(), prefill=AsyncMock())
        server = Server(service, engine, GenerateConfig())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),
                                     base_url="http://test") as client:
            result = await client.post("/v1/completions", headers=outgoing.headers, content=outgoing.content)
            assert result.status_code == 200, result.text
        await server.close_inputs()

    asyncio.run(run())
    assert calls == []


def test_router_stream_error_records_once_and_api_path(monkeypatch):
    from starlette.requests import Request as StarletteRequest

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    ring = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", ring)

    async def run(path, payload, stream_body):
        cfg = config()
        peers = Peers(cfg)
        peers.stream_body = stream_body
        router = peers.router(cfg)
        body = json.dumps(payload).encode()

        async def receive():
            nonlocal body
            if body is not None:
                message, body = {"type": "http.request", "body": body}, None
                return message
            await asyncio.Event().wait()

        req = StarletteRequest({"type": "http", "method": "POST", "path": path,
                                "headers": [(b"x-session-id", b"c")]}, receive)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(req, path)
            if hasattr(response, "body_iterator"):
                await anext(response.body_iterator)
                await response.body_iterator.aclose()

    asyncio.run(run("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True},
                    'data: {"choices":[{"text":"partial"}]}\n\n'))
    rows = [json.loads(payload) for _, payload in ring.records]
    summary = [row for row in rows if row.get("span") == "request_summary"]
    proxy = [row for row in rows if row.get("span") == "pd_proxy_request"]
    assert len(summary) == 1 and summary[0]["status"] == "error"
    assert len(proxy) == 1 and proxy[0]["api"] == "chat/completions"
    assert proxy[0]["status"] == "error"

    ring.records.clear()
    asyncio.run(run("/v1/completions", {"prompt": "hi", "stream": False},
                    'data: {"choices":[{"text":"answer","finish_reason":"stop"}],'
                    '"usage":{"prompt_tokens":2,"completion_tokens":1}}\n\ndata: [DONE]\n\n'))
    rows = [json.loads(payload) for _, payload in ring.records]
    proxy = [row for row in rows if row.get("span") == "pd_proxy_request"]
    assert len(proxy) == 1
    assert proxy[0]["api"] == "completions"
    assert "ttft_ms" not in proxy[0]


def test_router_prefill_error_records_upstream_status(monkeypatch):
    from starlette.requests import Request as StarletteRequest

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    ring = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", ring)

    async def run():
        cfg = config()
        peers = Peers(cfg)
        prefill = next(r.name for r in cfg.replicas if r.role == "prefill")
        peers.errors = {prefill: httpx.Response(500, text="prefill failure")}
        router = peers.router(cfg)
        body = json.dumps({"prompt": "hi", "stream": False}).encode()

        async def receive():
            nonlocal body
            if body is not None:
                message, body = {"type": "http.request", "body": body}, None
                return message
            await asyncio.Event().wait()

        req = StarletteRequest({"type": "http", "method": "POST", "path": "/v1/completions",
                                "headers": [(b"x-session-id", b"c")]}, receive)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(req, "/v1/completions")
            assert response.status_code == 500

    asyncio.run(run())
    rows = [json.loads(payload) for _, payload in ring.records]
    proxy = [row for row in rows if row.get("span") == "pd_proxy_request"]
    assert len(proxy) == 1
    assert proxy[0]["status"] == "error"
    assert proxy[0]["http_status"] == 500


def test_router_disabled_preserves_headers_and_enabled_sets_diagnostic_headers(monkeypatch):
    from starlette.requests import Request as StarletteRequest

    async def run(enabled):
        monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", str(int(enabled)))
        pd_diag.refresh()
        monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
        cfg = config()
        peers = Peers(cfg)
        router = peers.router(cfg)
        body = json.dumps({"prompt": "hi"}).encode()

        async def receive():
            nonlocal body
            if body is not None:
                message, body = {"type": "http.request", "body": body}, None
                return message
            await asyncio.Event().wait()

        req = StarletteRequest({
            "type": "http", "method": "POST", "path": "/v1/completions",
            "headers": [(b"x-session-id", b"c"),
                        (b"x-pypto-pd-router-duration-ns", b"not-a-number"),
                        (b"x-pypto-pd-router-entry-mono-ns", b"999")],
        }, receive)
        async with router.app.router.lifespan_context(router.app):
            await router.proxy.forward(req, "/v1/completions")
        forwarded = peers.requests[0].headers
        return {key.lower(): forwarded.get(key) for key in (
            "x-pypto-pd-router-duration-ns", "x-pypto-pd-router-entry-mono-ns",
            "x-pypto-pd-router-entry-host")}

    disabled = asyncio.run(run(False))
    assert disabled["x-pypto-pd-router-duration-ns"] == "not-a-number"
    assert disabled["x-pypto-pd-router-entry-mono-ns"] == "999"
    assert disabled["x-pypto-pd-router-entry-host"] is None
    enabled = asyncio.run(run(True))
    assert enabled["x-pypto-pd-router-duration-ns"].isdigit()
    assert enabled["x-pypto-pd-router-entry-mono-ns"] != "999"
    assert enabled["x-pypto-pd-router-entry-host"] is not None


def test_pd_metrics_single_source_and_monotonic_clock(monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
    monkeypatch.setattr(pd_diag.time, "perf_counter_ns", lambda: 10**18)

    class SpyMetrics:
        def __init__(self):
            self.calls = []

        def start_request(self, *args, **kwargs):
            self.calls.append(("start_request", args, kwargs))

        def record_output(self, *args, **kwargs):
            self.calls.append(("record_output", args, kwargs))

        def finish_request(self, *args, **kwargs):
            self.calls.append(("finish_request", args, kwargs))

    async def run():
        cfg = config()
        peers = Peers(cfg)
        peers.stream_body = 'data: {"choices":[{"text":"answer"}]}\n\ndata: [DONE]\n\n'
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(
                request({"prompt": "hi", "stream": False}), "/v1/completions",
            )
            await response.body_iterator if hasattr(response, "body_iterator") else None
        outgoing = {peers.nodes[r.url.host].role: r for r in peers.requests}
        results = {}
        for role in ("prefill", "decode"):
            node = peers.nodes[outgoing[role].url.host]
            metrics = SpyMetrics()
            engine = SimpleNamespace(config=SimpleNamespace(model_id="model"), tokenizer=None,
                                     metrics=metrics, start_profile=None, stop_profile=None,
                                     _tokenize_prompt=lambda _: [1, 2])
            entry = SimpleNamespace(prepared=asyncio.Event(), transferred=asyncio.Event(), error=None,
                                    cancelled=False,
                                    continuation=SimpleNamespace(config={}, tokens=(1, 2)))
            entry.prepared.set()

            def register(binding, *args, **kwargs):
                entry.binding = binding
                return entry

            async def outputs(*args):
                yield TokenOutput(text="a")
                yield TokenOutput(text="ab", finished=True, finish_reason="FINISHED_LENGTH",
                                  prompt_tokens=2, completion_tokens=2)

            service = SimpleNamespace(role=role, node=node, is_ready=lambda: True, outputs=outputs,
                                      register_http=register, config=SimpleNamespace(handoff_timeout=2),
                                      adapter=Mock(), prefill=AsyncMock())
            server = Server(service, engine, GenerateConfig())
            before = time.monotonic()
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),
                                         base_url="http://test") as client:
                result = await client.post("/v1/completions", headers=outgoing[role].headers,
                                           content=outgoing[role].content)
                assert result.status_code == 200, result.text
            after = time.monotonic()
            await server.close_inputs()
            results[role] = (metrics.calls, before, after)
        return results

    results = asyncio.run(run())
    for role, (calls, before, after) in results.items():
        names = [name for name, _, _ in calls]
        assert names.count("start_request") == 1
        assert names.count("finish_request") == 1
        assert names.count("record_output") >= 1
        for name, _, kwargs in calls:
            timestamp = kwargs.get("timestamp")
            if name == "start_request":
                timestamp = kwargs["arrival_monotonic"]
            assert before - 1 <= timestamp <= after + 1, (role, name, timestamp)
        finish_call = next((args, kwargs) for name, args, kwargs in calls if name == "finish_request")
        assert finish_call[0][2] == ("length" if role == "decode" else "stop")
        assert "timestamp" in finish_call[1]
        assert finish_call[1]["timestamp"] is not None


def test_decode_timing_survives_delayed_detokenization(monkeypatch):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, _RequestContext
    from pypto_serving.serving.engine.detokenizer import DetokenizerEngine
    from pypto_serving.serving.sched.scheduler import Request, RequestOutput
    from .engine.test_detokenizer import _WordTokenizer

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    ring = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", ring)
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    req = Request("r", [9], max_new_tokens=5)
    req.output_token_ids.append(1)
    timing = pd_diag.DecodeTiming("r", pd_diag.now_ns())
    core._request_contexts = {"r": _RequestContext(request=req, stream=True, decode_timing=timing)}
    registered = set()
    batch, _ = core._build_detok_batch([RequestOutput("r", new_token_id=1, num_output_tokens=1)],
                                       registered=registered)
    timing.step = 1
    result = DetokenizerEngine(_WordTokenizer()).process_batch(batch)
    core._apply_detok_batch_result(result, registered=registered)
    detok, ttft = [json.loads(payload) for _, payload in ring.records]
    assert detok["span"] == "detokenizer" and detok["decode_step"] == 0
    assert ttft["span"] == "decode_ttft" and ttft["end_ns"] == detok["end_ns"]
