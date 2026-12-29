# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shutdown and cursor guarantees for the PD ring export."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

from fastapi import FastAPI
import httpx
import pytest
import uvicorn

from pypto_serving.cli import main as serving
from pypto_serving.observability import pd_diag, pd_diag_transport as transport
from pypto_serving.observability.servingbench_trace import align_peer, select_requests, trace_session
from pypto_serving.router import app as router


@pytest.fixture
def ring(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "0")
    result = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", result)
    return result


@pytest.mark.parametrize("cli, required", [(serving, "--model"), (router, "--replicas")])
def test_option(cli, required):
    parser = cli.build_parser()
    args = [required, "example"]
    assert parser.parse_args(args).servingbench_trace is None
    args.append("--servingbench-trace")
    assert parser.parse_args(args).servingbench_trace == 0
    assert parser.parse_args(args + ["50"]).servingbench_trace == 50
    for bad in ["0", "-1", "1.5", "many"]:
        with pytest.raises(SystemExit):
            parser.parse_args(args + [bad])


@pytest.mark.parametrize("mode", ["mixed", "offline", "stream"])
def test_cli_shutdown(ring, monkeypatch, mode):
    from pypto_serving.model import tokenizer
    from pypto_serving.serving.engine import async_engine
    from tests.unit.serving.engine.test_async_engine_replicas import _ResultCore, _Tokenizer

    stopped = []

    class Core(_ResultCore):
        async def stop(self):
            assert not Path("profile_out").exists()
            stopped.append(True)

        async def add_request(self, request_id, prompt, config, *, on_queued=None,
                              prompt_token_ids=None, **kwargs):
            if on_queued is not None:
                on_queued()
            yield async_engine.TokenOutput(text="H", prompt_tokens=1)
            yield async_engine.TokenOutput(
                text=prompt.upper(), finished=True, finish_reason="FINISHED_LENGTH",
                prompt_tokens=1, completion_tokens=2, token_ids=(10, 11),
            )

    engine = async_engine.AsyncLLMEngine
    config = async_engine.EngineConfig(model_id="test", model_dir="model")
    monkeypatch.setattr(serving, "build_serving_engine_config", lambda _: config)
    monkeypatch.setattr(tokenizer, "load_tokenizer", lambda _: _Tokenizer())
    monkeypatch.setattr(async_engine, "AsyncLLMEngine", lambda **kw: engine(core_factory=Core, **kw))
    args = ["--model", "model", "--servingbench-trace", "1"]
    if mode == "mixed":
        startup = uvicorn.Server.startup

        async def start(server, *a, **kw):
            await startup(server, *a, **kw)
            port = server.servers[0].sockets[0].getsockname()[1]
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                for stream in (True, False):
                    response = await client.post("/v1/completions", json={"prompt": "hello", "stream": stream})
                    if stream:
                        pieces = []
                        for line in response.text.splitlines():
                            if line.startswith("data: {"):
                                payload = json.loads(line[6:])
                                pieces.extend(choice.get("text", "") for choice in payload.get("choices", []))
                        assert "".join(pieces) == "HELLO"
                    else:
                        assert json.loads(response.text)["choices"][0]["text"] == "HELLO"
                assert (await client.get("/pd_diag/v1/lines")).text.count("http_complete") == 2
            server.should_exit = True

        monkeypatch.setattr(uvicorn.Server, "startup", start)
        args.extend(["--host", "127.0.0.1", "--port", "0"])
    elif mode == "stream":
        args.extend(["--prompt", "hello", "--generate-config", '{"stream":true}'])
    else:
        args.extend(["--prompt", "a", "--prompt", "b", "--generate-config", '{"stream":false}'])
    assert serving.main(args) == 0
    assert stopped
    path, = Path("profile_out").rglob("trace.json")
    data = json.loads(path.read_text())
    assert data["metadata"]["retained_requests"] == (1 if mode == "stream" else 2)
    assert len({e["args"]["record"]["request_id"] for e in data["traceEvents"]}) == 1
    assert [e["name"] for e in data["traceEvents"]] == [
        "request.entry", "tokenizer", "first_output", "output_interval",
        "http_complete" if mode == "mixed" else "generate_complete",
    ]
    assert data["metadata"]["incomplete_requests"] == {}
    assert os.environ["PYPTO_SERVING_PD_DIAG"] == "0"
    assert pd_diag._TRACE_ROLE not in os.environ


def test_empty_and_disabled(ring, caplog):
    with trace_session("decode", 0):
        assert pd_diag.enabled()
    assert "empty" in caplog.text
    with trace_session("decode", None):
        assert not pd_diag.enabled()
        transport.emit({"event": "span", "role": "decode", "pid": 1})
    assert not Path("profile_out").exists()


@pytest.mark.parametrize("limit, expected", [(0, 60), (1, 1), (50, 50), (60, 60), (61, 60)])
def test_oldest_retained_by_seq(ring, limit, expected):
    with trace_session("router", limit):
        for i in range(100):
            payload = json.dumps(dict(event="span", role="router", pid=7, request_id=str(i), span="http_complete",
                                      start_ns=1000+i, end_ns=2000, emit_mono_ns=3000)).encode().ljust(220)
            ring.capacity = 60 * len(payload)
            ring.append(payload)
        page = ring.read(ring.run, 45, 1024)
        assert not Path("profile_out").exists()
    assert os.environ["PYPTO_SERVING_PD_DIAG"] == "0"
    assert ring.read(ring.run, 45, 1024) == page
    path = Path("profile_out/servingbench") / f"router-{os.getpid()}-{ring.run}/trace.json"
    data = json.loads(path.read_text())
    events = data["traceEvents"]
    meta = data["metadata"]
    assert meta["overwritten"] == 40 and meta["possibly_truncated"]
    assert meta["retained"] == 60 and meta["exported"] == expected
    assert meta["first_seq"] == 41 and meta["last_seq"] == 40 + expected
    assert len(events) == expected
    assert len({e["tid"] for e in events}) == expected
    for event, (seq, raw) in zip(events, ring.records):
        assert event["args"] == {"source": "pypto", "seq": seq, "record": json.loads(raw)}
        assert event["ph"] == "X"


def test_after_lifespan_and_queue_drain(ring):
    queue = Queue()
    queue.close = lambda: None
    worker = SimpleNamespace(is_alive=lambda: True)

    @asynccontextmanager
    async def lifespan(app):
        yield {"state": 1}
        pd_diag.interval("http_complete", pd_diag.now_ns(), rid="last")
        queue.put(json.dumps(dict(pid=42, role="prefill", event="span", span="device.forward",
                                  duration_ns=10, emit_mono_ns=5000)).encode())
        worker.is_alive = lambda: False

    async def run():
        with trace_session("prefill", 0) as install:
            app = FastAPI(lifespan=lifespan)
            transport.install_routes(app)
            assert any(route.path == "/pd_diag/v1/lines" for route in app.routes)
            install(app)
            async with app.router.lifespan_context(app) as state:
                assert state == {"state": 1}
                transport.receive_worker_records(queue, worker)
            path, = Path("profile_out").rglob("trace.json")
            events = json.loads(path.read_text())["traceEvents"]
            assert [e["name"] for e in events] == ["http_complete", "device.forward"]
            assert events[-1]["ph"] == "i" and events[-1]["ts"] == 5
            # A second close when the CLI returns must not overwrite this file.
            path.unlink()
        assert not path.exists()

    asyncio.run(run())


def test_out_of_order_shared_partial_and_unknown():
    rows = [
        (1, dict(span="http_complete", request_id="late", start_ns=100)),
        (2, dict(span="schedule", request_ids=["late", "early"], request_steps={"late": 1, "early": 2})),
        (3, dict(span="schedule.queue_time", request_id="late", request_ids=["early", "late"])),
        (4, dict(span="forward", request_id="early")),
        (5, dict(span="http_complete", request_id="early", start_ns=10)),
        (6, dict(span="orphan", step_id=1)),
        (7, dict(span="partial", request_id="tail")),
    ]
    result, meta = select_requests(rows, 1)
    assert [seq for seq, _ in result] == [2, 4, 5]
    assert result[0][1] == dict(span="schedule", request_ids=["early"], request_steps={"early": 2},
                                shared_batch_size=2)
    assert meta["unassigned_records"] == meta["order_fallback_count"] == 1
    assert select_requests(rows, 0)[0] == rows
    result, meta = select_requests(rows, 50)
    assert len(result) == 6
    assert meta["order_unknown"] == meta["missing_completion"] == ["tail"]


def test_router_retry_and_peer_order(ring):
    with trace_session("router", 1):
        with pd_diag.router_entry(10):
            first = pd_diag.attempt_id("a" * 32)
            retry = pd_diag.attempt_id("b" * 32)
        with pd_diag.router_entry(20):
            second = pd_diag.attempt_id("c" * 32)
        for rid in (second, retry, first):
            pd_diag.interval("request_summary", 20, rid=rid, role="router")
    router_data = json.loads(next(Path("profile_out").rglob("trace.json")).read_text())
    manifest = router_data["metadata"]["selected_requests"]
    assert len(manifest) == 1 and router_data["metadata"]["exported"] == 3
    for ids in [(second, first, retry), (retry, second, first)]:
        rows = list(enumerate(dict(request_id=r) for r in ids))
        result, meta = select_requests(rows, 1)
        assert meta["selected_requests"] == manifest
        assert {row["request_id"] for _, row in result} == {first, retry}
    missing, meta = select_requests([(1, dict(request_id=second))], 0, manifest=manifest)
    assert missing == [] and meta["missing_requests"] == manifest

    for role in ("prefill", "decode"):
        ring.records.clear()
        with trace_session(role, 0):
            for rid in (second, first, retry):
                pd_diag.interval("http_complete", 10, rid=rid, role=role)
        root = Path("profile_out/servingbench")
        aligned = align_peer(next(root.glob("router-*/trace.json")), next(root.glob(f"{role}-*/trace.json")))
        data = json.loads(aligned.read_text())
        assert data["metadata"]["selected_requests"] == manifest
        assert [e["args"]["record"]["request_id"] for e in data["traceEvents"]] == [first, retry]

        ring.records.clear()
        with trace_session(role, 1):
            pd_diag.interval("http_complete", 10, rid=second, role=role)
        aligned.unlink()
        peer_limited = next(root.glob(f"{role}-*/trace.json"))
        aligned = align_peer(next(root.glob("router-*/trace.json")), peer_limited)
        data = json.loads(aligned.read_text())
        assert data["metadata"]["selected_requests"] == []
        assert data["metadata"]["missing_requests"] == manifest
        assert data["metadata"]["peer_limit"] == 1
        assert data["traceEvents"] == []


def test_mixed_pipeline(ring):
    from pypto_serving.config.types import GenerateConfig
    from .engine.test_async_pipeline import _async_pipeline_core

    async def run():
        core, _ = _async_pipeline_core()
        queued = asyncio.Event()
        outputs = core.add_request("req", "hello", GenerateConfig(max_new_tokens=1),
                                   prompt_token_ids=[1], on_queued=queued.set)
        task = asyncio.create_task(anext(outputs))
        await asyncio.wait_for(queued.wait(), 2)
        assert core._try_dispatch_step()
        assert await core._await_and_apply_oldest()
        ctx = core._request_contexts.get("req")
        assert ctx is not None
        ctx.worker_release_done.set()
        assert (await asyncio.wait_for(task, 2)).finished
        await outputs.aclose()

    with trace_session("mixed", 1):
        asyncio.run(run())
    data = json.loads(next(Path("profile_out").rglob("trace.json")).read_text())
    names = {e["name"] for e in data["traceEvents"]}
    assert {"add_request", "schedule.queue_time", "schedule", "schedule.alloc", "detokenizer"} <= names
    assert data["metadata"]["retained_requests"] == 1


def test_mixed_decode_forward_and_sampling(ring):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, _RequestContext
    from pypto_serving.serving.sched.scheduler import Request

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    request = Request("r", [1], max_new_tokens=2)
    timing = pd_diag.DecodeTiming("r", 1)
    core._request_contexts = {"r": _RequestContext(request=request, stream=True, decode_timing=timing)}
    output = SimpleNamespace(scheduled_requests=[SimpleNamespace(request=request, is_prefill=False)])
    result = SimpleNamespace(
        step_id=4, decode_forward_ns=(100, 200),
        decode_sampling_ns={"r": (110, 120)}, decode_sampling_fused=False,
    )
    with trace_session("mixed", 1):
        core._record_pd_decode_step(output, result)
    data = json.loads(next(Path("profile_out").rglob("trace.json")).read_text())
    rows = {event["args"]["record"]["span"]: event["args"]["record"] for event in data["traceEvents"]}
    assert set(rows) == {"forward", "sampling"}
    assert rows["forward"]["request_ids"] == ["r"] and rows["forward"]["scope"] == "executor_wall"
    assert rows["sampling"]["request_id"] == "r" and rows["sampling"]["decode_step"] == 1
    assert data["metadata"]["incomplete_requests"] == {
        "r": ["order_unknown", "missing_completion"],
    }


def test_concurrent_http_entry_order(ring):
    from fastapi import Request
    from fastapi.responses import JSONResponse

    async def run():
        slow_started = asyncio.Event()

        async def handler(request: Request):
            body = await request.json()
            if body["prompt"] == "slow":
                slow_started.set()
                await asyncio.sleep(0.1)
            return JSONResponse({"id": pd_diag.http_id.get()})

        app = FastAPI()
        app.add_api_route("/v1/completions", handler, methods=["POST"])
        with trace_session("mixed", 1) as install:
            install(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                slow = asyncio.create_task(
                    client.post("/v1/completions", json={"prompt": "slow"})
                )
                await asyncio.wait_for(slow_started.wait(), 2)
                fast = asyncio.create_task(
                    client.post("/v1/completions", json={"prompt": "fast"})
                )
                fast_response, slow_response = await asyncio.gather(fast, slow)
        return slow_response.json()["id"], fast_response.json()["id"]

    slow_id, fast_id = asyncio.run(run())
    data = json.loads(next(Path("profile_out").rglob("trace.json")).read_text())
    assert data["metadata"]["retained_requests"] == 2
    assert data["metadata"]["selected_requests"] == [slow_id]
    assert [e["args"]["record"]["request_id"] for e in data["traceEvents"]] == [slow_id, slow_id]
    assert {e["name"] for e in data["traceEvents"]} == {"request.entry", "http_complete"}
    assert fast_id != slow_id and "incomplete_requests" in data["metadata"]
    assert data["metadata"]["incomplete_requests"] == {}


def test_wraparound_and_incomplete_marks(ring):
    rows = [
        (1, dict(span="request.entry", request_id="a", start_ns=10)),
        (2, dict(span="tokenizer", request_id="a", start_ns=10, end_ns=20)),
        (3, dict(span="request.entry", request_id="b", start_ns=20)),
        (4, dict(span="http_complete", request_id="a", start_ns=10, end_ns=30)),
        (5, dict(span="http_complete", request_id="b", start_ns=20, end_ns=40)),
    ]
    selected, meta = select_requests(rows[2:], 1, oldest_seq=3, overwritten=2)
    assert meta["selected_requests"] == ["a"]
    assert [seq for seq, _ in selected] == [4]
    assert meta["incomplete_requests"]["a"] == ["possibly_truncated"]
    assert meta["possibly_truncated"]
    assert meta["retained_requests"] == 2
    assert meta["order_unknown"] == []


def test_truncated_ring_metadata(ring):
    payloads = []
    for i in range(5):
        payloads.append(json.dumps(dict(
            event="span", role="mixed", pid=1, request_id=str(i // 2), span="http_complete",
            start_ns=100 + i, end_ns=200 + i, emit_mono_ns=300, pad="x" * 120,
        )).encode())
    ring.capacity = 3 * len(payloads[0])
    with trace_session("mixed", 1):
        for payload in payloads:
            ring.append(payload)
    data = json.loads(next(Path("profile_out").rglob("trace.json")).read_text())
    meta = data["metadata"]
    assert meta["overwritten"] == 2 and meta["possibly_truncated"]
    assert meta["selected_requests"] == ["1"]
    assert meta["incomplete_requests"] == {"1": ["possibly_truncated"]}
    assert [e["args"]["record"]["request_id"] for e in data["traceEvents"]] == ["1", "1"]


def test_attempt_suffix_and_peer_missing(ring):
    rows = [
        (1, dict(span="http_complete", request_id="sb-0123456789ab-100-1.attempt-1")),
        (2, dict(span="http_complete", request_id="sb-0123456789ab-100-1.attempt-2")),
        (3, dict(span="http_complete", request_id="sb-0123456789ab-200-2.first")),
    ]
    selected, meta = select_requests(rows, 1)
    assert meta["selected_requests"] == ["sb-0123456789ab-100-1"]
    assert [seq for seq, _ in selected] == [1, 2]
    assert meta["retained_requests"] == 2
    assert select_requests(rows[2:], 1, manifest=["sb-0123456789ab-100-1"]) == (
        [], {
            "selection": "router_manifest", "limit": 1, "retained_requests": 1,
            "selected_requests": [], "missing_requests": ["sb-0123456789ab-100-1"],
            "order_unknown": [], "order_fallback_count": 0, "missing_completion": [],
            "unassigned_records": 0, "incomplete_requests": {},
            "possibly_truncated": False, "exported": 0, "first_seq": None, "last_seq": None,
        },
    )


def test_incomplete_requests_are_marked():
    rows = [
        (1, dict(span="request.entry", request_id="a", start_ns=10)),
        (2, dict(span="tokenizer", request_id="a", start_ns=10, end_ns=20)),
        (3, dict(span="http_complete", request_id="b", start_ns=20)),
        (4, dict(span="tokenizer", request_id="c", start_ns=30, end_ns=40)),
    ]
    _, meta = select_requests(rows, 0)
    assert meta["incomplete_requests"] == {
        "a": ["missing_completion"],
        "c": ["order_unknown", "missing_completion"],
    }
    assert meta["missing_completion"] == ["a", "c"]
    assert meta["order_unknown"] == ["c"]


def _trace_processor_binary():
    import shutil

    explicit = os.environ.get("TRACE_PROCESSOR_SHELL")
    candidates = [Path(explicit)] if explicit else []
    which = shutil.which("trace_processor_shell")
    if which:
        candidates.append(Path(which))
    candidates.extend(sorted(
        (Path.home() / ".local" / "share" / "perfetto" / "prebuilts").glob("trace_processor_shell*")
    ))
    return next((path for path in candidates if path.is_file()), None)


def test_perfetto_can_load_export(ring):
    import subprocess

    with trace_session("mixed", 1):
        with pd_diag.lifecycle("req-perfetto", "http_complete"):
            pass
    path, = Path("profile_out").rglob("trace.json")
    binary = _trace_processor_binary()
    if binary is None:
        pytest.skip("Set TRACE_PROCESSOR_SHELL to a Perfetto trace_processor_shell binary")
    result = subprocess.run(
        [str(binary), "query", str(path),
         "select name, extract_arg(arg_set_id,'args.seq') as seq from slice order by ts"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "request.entry" in result.stdout and "http_complete" in result.stdout
