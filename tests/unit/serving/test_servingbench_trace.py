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
import pytest

from pypto_serving.cli import main as serving
from pypto_serving.observability import pd_diag, pd_diag_transport as transport
from pypto_serving.observability.servingbench_trace import trace_session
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


@pytest.mark.parametrize("extra", [[], ["--prompt", "hello"]])
def test_no_mixed_or_offline_trace(extra):
    with pytest.raises(SystemExit) as exc:
        serving.main(["--model", "model", "--servingbench-trace", *extra])
    assert exc.value.code == 2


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
            payload = json.dumps(dict(event="span", role="router", pid=7, request_id="same",
                                      start_ns=1000-i, end_ns=2000, emit_mono_ns=3000)).encode().ljust(160)
            ring.capacity = 60 * len(payload)
            ring.append(payload)
        page = ring.read(ring.run, 45, 1024)
        assert not Path("profile_out").exists()
    assert os.environ["PYPTO_SERVING_PD_DIAG"] == "0"
    assert ring.read(ring.run, 45, 1024) == page
    path = Path("profile_out/servingbench") / f"router-{os.getpid()}-{ring.run}/trace.json"
    data = json.loads(path.read_text())
    events = data["traceEvents"]
    assert data["metadata"] == dict(role="router", pid=os.getpid(), run=ring.run, overwritten=40,
                                    retained=60, exported=expected, head_seq=100,
                                    first_seq=41, last_seq=40+expected)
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
