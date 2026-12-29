# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import asyncio
from types import SimpleNamespace

import pytest

from pypto_serving.config.types import DecodeResult, GenerateConfig
from pypto_serving.observability import InMemoryStatLogger
from pypto_serving.serving.server.ipc import DecodeRequest, StepCommand, decode_result, encode_result
from pypto_serving.serving.server.server import ServingServer
from pypto_serving.serving.server.serving_worker import WorkerProcess


class _Engine:
    def __init__(self) -> None:
        self.metrics = InMemoryStatLogger("test-model", [0])


def test_metrics_routes_expose_prometheus_and_json():
    server = ServingServer(_Engine(), model_id="test-model", generate_config=GenerateConfig())
    paths = {route.path for route in server.app.routes}

    assert "/metrics" in paths
    assert "/metrics/json" in paths

    prometheus = asyncio.run(server._metrics())
    structured = asyncio.run(server._metrics_json())
    assert prometheus.status_code == 200
    assert b"pypto:num_requests_running" in prometheus.body
    assert b"vllm:num_requests_running" in prometheus.body
    assert b"vllm:spec_decode_num_draft_tokens_total" in prometheus.body
    assert prometheus.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert b'"schema_version":1' in structured.body
    assert b"pypto:accepted_tokens_total" in prometheus.body
    assert b'"draft_tokens":0' in structured.body


@pytest.mark.parametrize("reclaim", [False, True])
@pytest.mark.parametrize("counts", [[7, 0], None])
@pytest.mark.parametrize("role", ["mixed", "decode"])
def test_worker_preserves_speculation_metadata_in_serial_and_reclaim_results(monkeypatch, reclaim, counts, role):
    from pypto_serving.observability import pd_diag

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.config = SimpleNamespace(executor_kwargs={"execution_role": role})
    worker._batch_builder = lambda *a, **kw: worker._make_decode_batch(*a, **kw)
    result = DecodeResult(None, None, accepted_token_ids=[[11, 12, 13], [21]], num_draft_tokens=counts)
    worker.executor = SimpleNamespace(
        run_decode=lambda model, batch: result,
        reclaim_prepared_decode=lambda pending: result,
    )
    worker.model_record = SimpleNamespace(runtime_model=object())
    worker._make_decode_batch = lambda *args, **kwargs: SimpleNamespace(dspark_stages=None)
    worker._allow_device_sampled_ids = lambda scheduled, *, phase: True
    worker._allow_device_topk_sampling = lambda scheduled, *, phase: False
    worker._last_tokens = {}
    scheduled = [DecodeRequest("spec", 10, 20, []), DecodeRequest("fallback", 20, 30, [])]
    command = StepCommand([], [], scheduled, [], step_id=42)
    if reclaim:
        step = worker._reclaim_pending_decode(SimpleNamespace(
            cmd=command, pending=object(), scheduled=scheduled, batch=None,
            diag_started_ns=worker._decode_diag_start(),
        ))
    else:
        step = worker._execute_step(command)
    wire = decode_result(encode_result(step))
    assert wire.error is None
    assert wire.step_id == 42
    assert wire.new_tokens == {"spec": [11, 12, 13], "fallback": [21]}
    assert wire.num_draft_tokens == ({"spec": 7, "fallback": 0} if counts else {})
    assert (wire.decode_forward_ns is not None) == (role == "decode")
    assert wire.decode_sampling_fused == (role == "decode")
    assert wire.decode_sampling_ns == {}


def test_step_result_defaults_to_no_speculation():
    import msgspec

    result = decode_result(msgspec.msgpack.encode({"type": "step", "new_tokens": {"r": [1]}, "step_id": 9}))
    assert result.num_draft_tokens == {}


_BASELINE_LATENCY_BUCKETS = (
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0,
    2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
)
_BASELINE_REQUEST_BUCKETS = (
    0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0,
    40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0,
)


def test_default_prometheus_buckets_match_baseline_when_diagnostics_off(monkeypatch):
    from pypto_serving.observability import pd_diag

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "0")
    pd_diag.refresh()
    logger = InMemoryStatLogger("m", [0], max_model_len=4096)
    replica = logger.snapshot()["replicas"][0]
    assert tuple(bucket["le"] for bucket in replica["histograms"]["ttft"]["buckets"]) == (
        _BASELINE_LATENCY_BUCKETS
    )
    for key in ("queue", "prefill"):
        assert tuple(bucket["le"] for bucket in replica["vllm_histograms"][key]["buckets"]) == (
            _BASELINE_REQUEST_BUCKETS
        )


def test_default_prometheus_buckets_are_refined_when_diagnostics_on(monkeypatch):
    from pypto_serving.observability import pd_diag

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    logger = InMemoryStatLogger("m", [0], max_model_len=4096)
    replica = logger.snapshot()["replicas"][0]
    assert len(replica["histograms"]["ttft"]["buckets"]) > len(_BASELINE_LATENCY_BUCKETS)
    for key in ("queue", "prefill"):
        assert len(replica["vllm_histograms"][key]["buckets"]) > len(_BASELINE_REQUEST_BUCKETS)


def test_core_can_suppress_request_metrics_for_pd_single_source():
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._stat_logger = InMemoryStatLogger("m", [0])
    assert core._request_stat_logger() is core._stat_logger
    core._request_metrics_enabled = False
    assert core._request_stat_logger() is None


def test_core_suppression_keeps_queue_and_schedule_metrics(monkeypatch):
    import time

    from pypto_serving.observability import pd_diag
    from ..engine.test_async_pipeline import _async_pipeline_core

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()

    async def run():
        core, _ = _async_pipeline_core()
        metrics = InMemoryStatLogger("m", [0])
        core.set_stat_logger(metrics, 0)
        core._request_metrics_enabled = False
        metrics.start_request(0, "req", arrival_monotonic=time.monotonic(),
                              num_prompt_tokens=1, max_tokens=1)
        queued = asyncio.Event()
        outputs = core.add_request(
            "req", "hello", GenerateConfig(max_new_tokens=1),
            prompt_token_ids=[1], on_queued=queued.set,
        )
        task = asyncio.create_task(anext(outputs))
        await asyncio.wait_for(queued.wait(), 2)
        state = metrics._requests[(0, "req")]
        assert state.queued_monotonic is not None
        assert core._try_dispatch_step()
        assert state.scheduled_monotonic is not None
        assert await core._await_and_apply_oldest()
        ctx = core._request_contexts.get("req")
        assert ctx is not None
        ctx.worker_release_done.set()
        assert (await asyncio.wait_for(task, 2)).finished
        await outputs.aclose()
        assert state.first_token_monotonic is None
        assert metrics.snapshot()["replicas"][0]["counters"]["requests_finished"] == 0
        now = time.monotonic()
        metrics.record_output(0, "req", completion_tokens=1, timestamp=now)
        metrics.finish_request(0, "req", "stop", timestamp=now + 0.001)
        replica = metrics.snapshot()["replicas"][0]
        for key in ("queue", "prefill", "inference"):
            assert replica["vllm_histograms"][key]["count"] == 1
        assert (0, "req") not in metrics._requests

    asyncio.run(run())


def test_metric_serialization_preserves_labels_and_distinct_latency_semantics():
    from prometheus_client.parser import text_string_to_metric_families

    model = 'model"with\\slashes\nand-newline'
    logger = InMemoryStatLogger(model, [0])
    logger.start_request(0, "r", arrival_monotonic=0, num_prompt_tokens=4)
    logger.record_output(0, "r", completion_tokens=1, timestamp=1)
    logger.record_output(0, "r", completion_tokens=4, timestamp=4)
    logger.finish_request(0, "r", "finished_length", timestamp=4)
    logger.start_request(0, "single", arrival_monotonic=5, num_prompt_tokens=1)
    logger.record_output(0, "single", completion_tokens=1, timestamp=6)
    logger.finish_request(0, "single", "finished_length", timestamp=6)
    samples = {
        item.name: item for family in text_string_to_metric_families(logger.render_prometheus())
        for item in family.samples if "le" not in item.labels
    }
    assert samples["pypto:generation_tokens_total"].value == 5
    assert samples["pypto:generation_tokens_total"].labels["model_name"] == model
    assert samples["vllm:generation_tokens_total"].value == 5
    assert samples["pypto:inter_token_latency_seconds_count"].value == 3
    assert samples["vllm:inter_token_latency_seconds_count"].value == 1
    assert samples["pypto:request_time_per_output_token_seconds_count"].value == 1
    assert samples["vllm:request_time_per_output_token_seconds_count"].value == 2
