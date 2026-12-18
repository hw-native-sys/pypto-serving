# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from examples.dfx import report_dplb_device
from examples.dfx.report_dplb_device import summarize_window
from pypto_serving.observability.dplb_dfx import DplbDfxConfig, DplbDfxRecorder


@pytest.mark.parametrize("business_first", [False, True], ids=["timer-first", "business-first"])
def test_duration_report_counts_live_request_tokens_and_excludes_drain(tmp_path, monkeypatch, business_first):
    start = 1_000_000_000
    clock = [start]
    monkeypatch.setattr("pypto_serving.observability.dplb_dfx.time.monotonic_ns", lambda: clock[0])
    tokens = 100

    def snapshot():
        return {"replicas": [{
            "engine": 0,
            "gauges": {"running": 1, "waiting": 0},
            "counters": {"requests_finished": 5, "generation_tokens": tokens},
            "histograms": {
                "ttft": {"sum": tokens / 4, "count": tokens},
                "itl": {"sum": tokens / 8, "count": tokens},
            },
        }]}

    recorder = DplbDfxRecorder(DplbDfxConfig(level="load", max_seconds=2), tmp_path)
    # Control the order of the two expiry paths without waiting for wall time.
    monkeypatch.setattr("pypto_serving.observability.dplb_dfx.threading.Timer.start", lambda _: None)
    end_snapshot = Mock(side_effect=snapshot)
    assert recorder.start("window", counters_start=snapshot(), counter_snapshot=end_snapshot)
    timer = recorder._timer
    recorder.request_fields("streaming")
    clock[0] += 2_000_000_000
    tokens += 8
    if business_first:
        assert not recorder.accepting_new_events
        timer.function(*timer.args, **timer.kwargs)
    else:
        timer.function(*timer.args, **timer.kwargs)
        assert not recorder.accepting_new_events
    end_snapshot.assert_called_once()
    clock[0] += 1_000_000_000
    tokens += 3
    recorder.terminal("streaming", "finished")
    assert recorder.close()
    manifest = json.loads(recorder.sink.path.with_suffix(".manifest.json").read_text())
    assert manifest["complete"] and manifest["stop_reason"] == "duration"
    report = summarize_window(manifest)
    assert report["elapsed_seconds"] == 2
    assert report["output_tokens"] == 8
    assert report["output_tokens_per_second"] == 4
    assert report["requests_finished"] == 0
    assert report["queue_end"] == {"running": 1, "waiting": 0}
    assert report["server_metrics"]["ttft_mean_ms"] == 250
    assert report["server_metrics"]["itl_mean_ms"] == 125
    assert report["server_metrics"]["itl_intervals"] == 8
    assert report["server_metrics"]["itl_seconds_sum"] == 1


@pytest.mark.parametrize(
    "worker_span", ["dspark_decode_one_l2.worker_submit", "v41.worker.submit", "v41.worker.run"]
)
def test_device_report_joins_worker_span_and_compares_slowest_groups(tmp_path, monkeypatch, worker_span):
    identity = {"invocation_id": "step:1", "step_id": 1, "execution_slot": 0, "pipeline_generation": 1}
    plan = {
        **identity,
        "capture_id": "window",
        "event": "step_plan",
        "stage": "decode",
        "groups": [
            {"group_id": 0, "tp_ranks": [0], "participating_request_ids": ["r"], "participating_logical_tokens": 1},
        ],
        "requests": [{"request_id": "r", "cache_partition": 0, "stage": "decode"}],
    }
    outcome = {
        **identity,
        "capture_id": "window",
        "event": "step_outcome",
        "requests": [{"request_id": "r", "returned_tokens": 1}],
    }

    def timing_for_step(directory):
        mode = directory.parent.parent.name
        return {0: {"rank": 0, "attention_busy_us": {"off": 20, "on": 15}[mode]}}

    monkeypatch.setattr(report_dplb_device, "timing_for_step", timing_for_step)
    cases = []
    for mode in ("off", "on"):
        case = tmp_path / mode
        profile = case / "profile/dplb/window"
        profile.mkdir(parents=True)
        (profile / "engine.manifest.json").write_text(json.dumps({"capture_id": "window", "complete": True}))
        (profile / "engine.jsonl").write_text("\n".join(map(json.dumps, (plan, outcome))))
        trace = {"traceEvents": [{"name": worker_span, "args": {"invocation_id": identity["invocation_id"]}}]}
        (case / "profile/trace.json").write_text(json.dumps(trace))
        device = case / "device/step-1"
        device.mkdir(parents=True)
        (device / "invocation.json").write_text(json.dumps(identity))
        (case / "service.json").write_text(json.dumps({
            "wall_seconds": 1,
            "requests": [{
                "request_id": "r",
                "usage": {"prompt_tokens": 32, "completion_tokens": 1},
                "first_nonempty_chunk_seconds": 0.5,
            }],
        }))
        cases.append(report_dplb_device.analyze_case(case))

    for case in cases:
        step, = case["steps"]
        assert step["host_profile_joined"]
        assert step["slowest_group"] == 0
    comparison = report_dplb_device.compare_cases(cases)
    assert comparison["status"] == "observed"
    assert comparison["change_percent"] == -25


def test_incomplete_capture_does_not_report_window_throughput():
    snapshot = {
        "replicas": [{
            "engine": 0,
            "gauges": {"running": 0, "waiting": 0},
            "counters": {
                "requests_finished": 0,
                "generation_tokens": 0,
                "preemptions": 0,
                "prefix_cache_hits": 0,
                "prefix_cache_query_tokens": 0,
            },
            "histograms": {
                "ttft": {"sum": 0, "count": 0},
                "itl": {"sum": 0, "count": 0},
            },
        }],
    }
    after = deepcopy(snapshot)
    after["replicas"][0]["counters"].update(requests_finished=1, generation_tokens=8)

    manifest = {
        "complete": False,
        "stop_reason": "duration",
        "drain_timeout": True,
        "window_started_ns": 1,
        "window_ended_ns": 1_000_000_001,
        "counters_start": snapshot,
        "counters_end": after,
    }

    assert summarize_window(manifest) == {}
    assert summarize_window({**manifest, "complete": True, "drain_timeout": False})[
        "output_tokens_per_second"
    ] == 8
