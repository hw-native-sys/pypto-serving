# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import asyncio
from collections import Counter
import json
from pathlib import Path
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
from tools import pd_diag_fetcher, pd_ingest
from ..pd.test_coordination import Peers, config, request

PROFILE = Path(__file__).resolve().parents[3] / "examples/pd/servingbench"
LINES = "/pd_diag/v1/lines"


async def query(app, **params):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get(LINES, params=params)


def test_switch_and_cursor(monkeypatch):
    monkeypatch.delenv("PYPTO_SERVING_PD_DIAG", raising=False)
    server = ServingServer(None, "model", GenerateConfig())
    assert asyncio.run(query(server.app)).status_code == 404
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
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


@pytest.mark.parametrize("traced", [True, False])
def test_three_sources(monkeypatch, tmp_path, traced):
    """Real Router, P/D HTTP handlers and rings. Substitute model execution and handoff."""
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    monkeypatch.chdir(tmp_path)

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
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request({"prompt": "hi", "stream": True}), "/v1/completions")
            assert "answer" in "".join([part async for part in response.body_iterator])
        pages = {"router": await read_and_export("router", router.app)}
        for outgoing in peers.requests:
            node = peers.nodes[outgoing.url.host]
            if traced:
                monkeypatch.setenv(pd_diag._TRACE_ROLE, node.role)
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
    check_downstream(rows)


def check_downstream(rows):
    """Use the actual adapter and ingest with a collector double and captured SQL writes."""
    proxy = []
    lines = []

    def feed(source, side, role, seq, line, now):
        assert role == "proxy"
        proxy.append(json.loads(line.split("[PD_DIAG] ")[1]))

    def add(rid, source, seq, kind, row, now, **kwargs):
        lines.append(row)

    rid = rows["router"][0]["request_id"]
    collector = SimpleNamespace(feed=feed, emit_doc=Mock(), _add=add, c=Counter(), sides_of={},
                                rules=SimpleNamespace(config_id="test"),
                                reqs={rid: SimpleNamespace(data={"line": lines, "proxy": proxy})})
    pd_diag_fetcher.adapt(collector)
    for side, events in rows.items():
        for seq, row in enumerate(events, 1):
            collector.feed(side, "prefill" if side == "router" else side, "pypto", seq, json.dumps(row), 1)
    doc = dict(request_id=rid, schema="vllm_pd.request.v2", seq=1, latency_ms={}, tokens={}, result={},
               ttft={"p": {}, "d": {}}, tpot={"d": {}})
    collector.emit_doc(doc, 1, True)
    assert doc["latency_ms"]["ttft"] == proxy[0]["ttft_ms"] <= doc["latency_ms"]["e2e"]
    assert doc["tokens"] == {"prompt": 2, "output": 1}
    assert doc["result"]["finish_reason"] == "stop"
    assert len(doc["pypto_spans"]) == len(lines)
    ingest = pd_ingest.Ingest(PROFILE)
    ingest.ch = Mock()
    ingest.ch.scalar.return_value = "0"
    ingest.get = Mock(return_value=(200, {}, json.dumps(doc).encode() + b'\n{"schema":"pd_diag.status.v1","seq":2}'))
    ingest.round()
    writes = ingest.ch.query.call_args_list
    assert len(writes) == 2
    assert "pypto_pd.request_doc" in writes[0].args[0] and json.loads(writes[0].kwargs["data"]) == doc
    assert "pypto_pd.status_doc" in writes[1].args[0]
    assert "pypto_pd.request_doc" in "\n".join(pd_ingest.schema_statements(30, "pypto_pd"))
    boards = [json.loads(p.read_text(encoding="utf-8")) for p in PROFILE.glob("pypto-*.json")]
    assert len(boards) == 3 and all(board["panels"] for board in boards)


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
    ring = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", ring)
    model = _model(max_batch_size=1)
    worker = WorkerProcess.__new__(WorkerProcess)
    if enabled and role == "mixed":
        monkeypatch.setenv(pd_diag._TRACE_ROLE, role)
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


def test_decode_timing_survives_delayed_detokenization(monkeypatch):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, _RequestContext
    from pypto_serving.serving.engine.detokenizer import DetokenizerEngine
    from pypto_serving.serving.sched.scheduler import Request, RequestOutput
    from .engine.test_detokenizer import _WordTokenizer

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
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
