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
import sys
import time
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
    pd_diag.refresh()
    result = transport.DiagnosticRing()
    monkeypatch.setattr(transport, "_ring", result)
    return result


def test_router_imports_without_prometheus_client(tmp_path):
    import subprocess

    repo = Path(__file__).resolve().parents[3]
    script = (
        "import sys\n"
        "sys.modules['prometheus_client'] = None\n"
        "sys.modules['prometheus_client.core'] = None\n"
        "import pypto_serving.router.app as router\n"
        "parser = router.build_parser()\n"
        "args = parser.parse_args(['--replicas', 'example'])\n"
        "assert args.servingbench_trace is None\n"
        "args = parser.parse_args(['--replicas', 'example', '--servingbench-trace', '3'])\n"
        "assert args.servingbench_trace == 3\n"
        "from pypto_serving.router.config import ReplicaSpec, RouterConfig\n"
        "cfg = RouterConfig(replicas=(\n"
        "    ReplicaSpec('p', '192.0.2.10', 8000, role='prefill'),\n"
        "    ReplicaSpec('d', '192.0.2.20', 8001, role='decode'),\n"
        "))\n"
        "router_app = router.ServingRouter(cfg, client_factory=lambda _: object())\n"
        "assert router_app.config.is_pd\n"
        "from pypto_serving.observability.servingbench_trace import trace_session\n"
        "with trace_session('router', None):\n"
        "    pass\n"
        "print('ok')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_existing_shared_batch_size_is_preserved():
    rows = [
        (1, dict(span="schedule", request_ids=["a", "b"], shared_batch_size=7)),
        (2, dict(span="http_complete", request_id="a", start_ns=1, end_ns=2)),
    ]
    selected, _ = select_requests(rows, 1)
    assert selected[0][1]["request_ids"] == ["a"]
    assert selected[0][1]["shared_batch_size"] == 7


def test_dropped_records_mark_selected_requests_possibly_truncated():
    rows = [
        (1, dict(span="request.entry", request_id="a", start_ns=10)),
        (2, dict(span="http_complete", request_id="a", start_ns=10, end_ns=20)),
    ]
    _, metadata = select_requests(rows, 0, dropped=True)
    assert metadata["possibly_truncated"] is True
    assert metadata["incomplete_requests"] == {"a": ["possibly_truncated"]}


def test_align_peer_preserves_peer_loss_markers(tmp_path):
    router_path = tmp_path / "router.json"
    peer_path = tmp_path / "peer.json"
    router_path.write_text(json.dumps({
        "metadata": {"role": "router", "run": "0" * 32, "selected_requests": ["a"], "limit": 0},
        "traceEvents": [],
    }))
    record = {"event": "span", "span": "http_complete", "role": "decode", "pid": 1,
              "request_id": "a", "start_ns": 1, "end_ns": 2, "emit_mono_ns": 3, "wall_ns": 4}
    peer_path.write_text(json.dumps({
        "metadata": {
            "role": "decode", "selection": "retained", "overwritten": 0, "first_seq": 1,
            "dropped_records": {"queue_full": 1}, "possibly_truncated": True,
            "incomplete_requests": {"a": ["possibly_truncated"]},
        },
        "traceEvents": [{"args": {"seq": 1, "record": record}}],
    }))
    aligned = align_peer(router_path, peer_path)
    metadata = json.loads(aligned.read_text())["metadata"]
    assert metadata["selected_requests"] == ["a"]
    assert metadata["possibly_truncated"] is True
    assert metadata["incomplete_requests"]["a"] == ["possibly_truncated"]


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
        queue.put(json.dumps(dict(pid=42, role="prefill", event="span", span="sampling",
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
            assert [e["name"] for e in events] == ["http_complete", "sampling"]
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


@pytest.mark.parametrize("mode", ["standalone", "disabled", "decode"])
def test_long_prompt_tokenizer_and_hash_spans_are_separate(ring, monkeypatch, mode):
    from pypto_serving.config.parallel import ParallelConfig
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.serving.engine import async_engine
    from tests.unit.serving.engine.test_async_engine_replicas import _ResultCore, _Tokenizer

    expected_hashes = {"group": [b"hash"]}
    admitted = {}

    class Core(_ResultCore):
        async def add_request(self, request_id, prompt, config, *, on_queued=None,
                              prompt_token_ids=None, **kwargs):
            admitted["token_ids"] = list(prompt_token_ids)
            admitted["hashes"] = kwargs.get("group_block_hashes")
            if on_queued is not None:
                on_queued()
            yield async_engine.TokenOutput(
                finished=True, finish_reason="FINISHED_LENGTH",
                prompt_tokens=len(prompt_token_ids), completion_tokens=1, token_ids=(1,),
            )

    engine = async_engine.AsyncLLMEngine(
        async_engine.EngineConfig(
            model_id="test", model_dir="model", parallel_config=ParallelConfig(devices=(0,)),
        ),
        tokenizer=_Tokenizer(),
        core_factory=Core,
    )
    core = engine._cores[0]
    core.scheduler = SimpleNamespace(config=SimpleNamespace(enable_prefix_cache=True))

    def tokenize(_prompt):
        time.sleep(0.05)
        return [1, 2, 3]

    def compute_hashes(token_ids):
        assert token_ids == [1, 2, 3]
        time.sleep(0.25)
        return expected_hashes

    engine._tokenize_prompt = tokenize
    core.kv_cache_manager = SimpleNamespace(has_groups=True, compute_group_block_hashes=compute_hashes)

    async def run():
        outputs = [
            output async for output in engine.add_request(
                "req-long", "x" * 4096, GenerateConfig(max_new_tokens=1),
            )
        ]
        assert outputs and outputs[-1].finished

    if mode == "standalone":
        with trace_session("offline", 1):
            asyncio.run(run())
    elif mode == "decode":
        with trace_session("decode", 0):
            asyncio.run(run())
    else:
        asyncio.run(run())

    assert admitted == {"token_ids": [1, 2, 3], "hashes": expected_hashes}
    records = [json.loads(payload) for _, payload in ring.records]
    spans = [record for record in records if record.get("span") in ("tokenizer", "hash")]
    if mode != "standalone":
        assert spans == []
        return
    assert [record["span"] for record in spans] == ["tokenizer", "hash"]
    tokenizer_span, hash_span = spans
    assert tokenizer_span["request_id"] == hash_span["request_id"] == "req-long"
    assert tokenizer_span["end_ns"] <= hash_span["start_ns"]
    assert hash_span["duration_ns"] >= 0.18e9
    assert tokenizer_span["duration_ns"] * 2 < hash_span["duration_ns"]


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


def test_stale_trace_role_does_not_write_ring(ring, monkeypatch):
    monkeypatch.setenv(pd_diag._TRACE_ROLE, "mixed")
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "0")
    pd_diag.refresh()
    pd_diag.interval("http_complete", 1, end_ns=2, rid="r")
    pd_diag._emit({"span": "x", "request_id": "r"})
    assert not ring.records
    with trace_session("mixed", None):
        pd_diag.interval("http_complete", 1, end_ns=2, rid="r")
        assert not pd_diag.standalone()
    assert not ring.records
    assert pd_diag._TRACE_ROLE not in os.environ


def test_diag_switch_alone_opens_route_without_trace(ring, monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    app = FastAPI()
    transport.install_routes(app)
    assert any(route.path == "/pd_diag/v1/lines" for route in app.routes)

    async def call():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            return await client.get("/pd_diag/v1/lines")

    assert asyncio.run(call()).status_code == 200
    with trace_session("decode", None):
        assert pd_diag.enabled()
    assert not Path("profile_out").exists()
    assert os.environ["PYPTO_SERVING_PD_DIAG"] == "1"


def test_trace_exports_on_keyboard_interrupt(ring, monkeypatch):
    from pypto_serving.serving.engine import async_engine

    config = async_engine.EngineConfig(model_id="test", model_dir="model")
    monkeypatch.setattr(serving, "build_serving_engine_config", lambda _: config)

    def interrupted(config, prompts, generate_config):
        with pd_diag.lifecycle("req-int", "generate_complete"):
            raise KeyboardInterrupt

    monkeypatch.setattr(serving, "run_generate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        serving.main(["--model", "model", "--prompt", "a", "--servingbench-trace"])
    path, = Path("profile_out").rglob("trace.json")
    data = json.loads(path.read_text())
    names = {event["name"] for event in data["traceEvents"]}
    assert {"request.entry", "generate_complete"} <= names


def test_multiple_trace_sessions_share_global_ring(ring):
    with trace_session("router", 0):
        pd_diag.interval("http_complete", 10, end_ns=20, rid="a", role="router")
    with trace_session("router", 0):
        pd_diag.interval("http_complete", 10, end_ns=20, rid="b", role="router")
    path, = Path("profile_out").rglob("trace.json")
    data = json.loads(path.read_text())
    assert data["metadata"]["retained_requests"] == 2
    assert {event["args"]["record"]["request_id"] for event in data["traceEvents"]} == {"a", "b"}


def test_receiver_start_failure_closes_queue_without_registration(ring, monkeypatch):
    closed = []

    class FailThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread start failed")

    monkeypatch.setattr(transport.threading, "Thread", FailThread)
    queue = SimpleNamespace(close=lambda: closed.append(True))
    with pytest.raises(RuntimeError, match="thread start failed"):
        transport.receive_worker_records(queue, SimpleNamespace(is_alive=lambda: True))
    assert closed == [True]
    assert len(ring.receivers) == 0


def test_dropped_records_are_marked_in_metadata(ring, monkeypatch):
    monkeypatch.setattr(transport, "_worker_queue", None)
    with trace_session("router", 0):
        transport.emit({"event": "span", "role": "router", "pid": 1, "request_id": "big",
                        "span": "http_complete", "pad": "x" * transport.MAX_RECORD_BYTES})
        ring.append(json.dumps({"version": 2, "event": "span", "role": "router", "pid": 1,
                                "request_id": "ok", "span": "http_complete", "start_ns": 1,
                                "end_ns": 2, "emit_mono_ns": 3, "wall_ns": 4}).encode())
    path, = Path("profile_out").rglob("trace.json")
    metadata = json.loads(path.read_text())["metadata"]
    assert metadata["dropped_records"]["oversized"] == 1
    assert metadata["drop_reasons"] == ["oversized"]
    assert metadata["possibly_truncated"] is True
    assert metadata["incomplete_requests"] == {"ok": ["possibly_truncated"]}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])
def test_signal_shutdown_exports_trace(tmp_path, sig):
    repo = Path(__file__).resolve().parents[3]
    marker = tmp_path / "ready"
    script = (
        "import os, signal, sys, threading, time, uvicorn\n"
        "from fastapi import FastAPI\n"
        "from pypto_serving.observability import pd_diag_transport\n"
        "from pypto_serving.observability.servingbench_trace import trace_session\n"
        "marker, signame = sys.argv[1], sys.argv[2]\n"
        "app = FastAPI()\n"
        "@app.on_event('startup')\n"
        "def ready(): open(marker, 'w').close()\n"
        "def watch():\n"
        "    while not os.path.exists(marker): time.sleep(0.02)\n"
        "    time.sleep(0.05)\n"
        "    os.kill(os.getpid(), getattr(signal, signame))\n"
        "threading.Thread(target=watch, daemon=True).start()\n"
        "with trace_session('decode', 0) as install:\n"
        "    install(app)\n"
        "    pd_diag_transport._ring.append(b'{\"version\":2,\"event\":\"span\",\"span\":\"http_complete\",\"role\":\"decode\",\"pid\":1,\"request_id\":\"r\",\"start_ns\":1,\"end_ns\":2,\"emit_mono_ns\":3,\"wall_ns\":4}')\n"
        "    uvicorn.run(app, host='127.0.0.1', port=0, log_level='warning')\n"
    )
    env = os.environ.copy()
    env.pop("PYPTO_SERVING_PD_DIAG", None)
    env.pop(pd_diag._TRACE_ROLE, None)
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    import subprocess
    import sys as _sys
    result = subprocess.run([_sys.executable, "-c", script, str(marker), sig], cwd=tmp_path, env=env,
                            check=False, timeout=30)
    # Uvicorn replays a captured signal after graceful shutdown, so SIGTERM may exit 143.
    assert result.returncode in (0, 143, -15, 130, -2), result.returncode
    path, = (tmp_path / "profile_out").rglob("trace.json")
    data = json.loads(path.read_text())
    assert data["metadata"]["retained_requests"] == 1
    assert data["traceEvents"][0]["name"] == "http_complete"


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
