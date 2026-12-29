# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test timing attribution using scopes from the timed run."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pypto_serving.config.types import DispatchInvocation
from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin
from pypto_serving.model.deepseek_dspark.dplb_timing import (
    retain_capture,
    semantic_scope_sites,
    summarize_dispatch,
)


def _scope_layout():
    markers = (
        "Spmd swa_merge_pack_publish_spmd: swa_merge_pack_publish",
        "Spmd swa_merge_pack_publish_spmd_0: swa_merge_pack_publish_0",
        "Spmd csa_merge_pack_publish_spmd: csa_merge_pack_publish",
        "Group hca_raw_attn: MixedKernels",
        "Spmd csa_merge_pack_publish_spmd_0: csa_merge_pack_publish_0",
    )
    return "\n".join(
        "    SIMPLER_SCOPE() {\n"
        "        if ((0 < static_cast<int64_t>(group_tokens))) {\n"
        f"            // {marker}\n"
        "            SIMPLER_SCOPE() {\n"
        "                rt_submit_aiv_task(1, params);\n"
        "            }\n"
        "        }\n"
        "    }"
        for marker in markers
    )


def _scope_metadata(source):
    kinds = iter(("swa", "swa", "swa", "swa", "csa", "csa", "hca", "hca", "csa", "csa"))
    sites = {
        f"{source.name}:{index}": kind
        for index, line in enumerate(source.read_text().splitlines(), 1)
        if line.strip().startswith("SIMPLER_SCOPE()")
        for kind in (next(kinds),)
    }
    return {"sites": sites}


@pytest.fixture
def capture(tmp_path):
    source = tmp_path / "decode.cpp"
    source.write_text(_scope_layout())
    metadata = _scope_metadata(source)
    (tmp_path / "semantic_scopes.json").write_text(json.dumps(metadata))
    sites = semantic_scope_sites(source, metadata)
    records = []
    tag_ranges = ((0, 3), (3, 3), (3, 4), (4, 5), (5, 5))
    all_sites = list(sites)

    def add(site, phase, depth, head):
        records.append(dict(site=site, phase=phase, ring=3, depth=depth, task_window_end=head, run_epoch=7))

    for index, (start, end) in enumerate(tag_ranges):
        parent, child = all_sites[index * 2 : index * 2 + 2]
        add(parent, "begin", 3, start)
        if end > start:
            add(child, "begin", 4, start)
            add(child, "end", 4, end)
        add(parent, "end", 3, end)
    scope = tmp_path / "scope_stats/scope_stats.jsonl"
    scope.parent.mkdir()
    scope.write_text("\n".join(map(json.dumps, [dict(fatal=False, dropped=0, total=len(records)), *records])))
    rows = [
        [0, (3 << 32) + index, index, start, end, 2, 7]
        for index, (start, end) in enumerate(((10, 30), (20, 40), (35, 45), (40, 55), (60, 70), (80, 100)))
    ]
    raw = dict(
        metadata=dict(runtime="tensormap_and_ringbuffer", clock_freq_hz=1_000_000),
        aicore_tasks=rows,
        scheduler_tasks=dict(
            records=[[core, seq, start - 3, end + 1, epoch] for core, _, seq, start, end, _, epoch in rows]
        ),
    )
    (tmp_path / "chip_swimlane_records.json").write_text(json.dumps(raw))
    (tmp_path / "dispatch_identity.json").write_text(json.dumps(dict(run_id=6)))
    (tmp_path / "dispatch_identity.timing.json").write_text(
        json.dumps(dict(run_id=7, chip_rank=0, owner_instance_id="owner"))
    )
    return tmp_path, sites, scope


def test_timing_joins_same_run_scopes_and_partitions_overlapping_spans(capture):
    path, sites, _ = capture
    timing = summarize_dispatch(path, sites)
    assert timing["attention_kind_us"] == {"swa": 35.0, "hca": 10.0, "csa": 15.0}
    assert timing["attention_busy_us"] == 55.0
    assert timing["device_busy_us"] == 75.0
    assert timing["in_window_idle_us"] == 15.0
    assert timing["dispatch_to_start_us"] == 18.0
    assert timing["dispatch_to_start_status"] == "observed"


def test_execution_scoped_capture_joins_sidecars_and_rejects_unrelated_scopes(capture):
    path, sites, scope = capture
    dispatch = path / "runtime/rank0/d8"
    execution = dispatch / "recording_0/execution_9"
    (execution / "scope_stats").mkdir(parents=True)
    identity = dict(
        owner_instance_id="a1" * 8, chip_rank=0, run_id=12, endpoint_dispatch_id=12,
        task_slot=0, group_index=0, group_size=1, pipeline_slot=0, pipeline_generation=12,
    )
    (dispatch / "dispatch_identity.json").write_text(json.dumps(dict(identity, local_capture_index=8)))
    (dispatch / "dispatch_program.json").write_text(json.dumps({"program": "decode"}))
    source = path / "next_levels/decode/orchestration/decode.cpp"
    source.parent.mkdir(parents=True)
    source.write_text(_scope_layout())
    (source.parent / "semantic_scopes.json").write_text(json.dumps(_scope_metadata(source)))
    raw = json.loads((path / "chip_swimlane_records.json").read_text())
    raw["metadata"]["collection"] = dict(
        dispatch=dict(identity, status="identified", capture_index=8),
        execution_end=dict(sequence=9, status=0, dropped_records=0),
    )
    for row in raw["aicore_tasks"] + raw["scheduler_tasks"]["records"]:
        row.pop()
    (execution / "chip_swimlane_records.json").write_text(json.dumps(raw))
    header, *records = map(json.loads, scope.read_text().splitlines())
    header.update(execution_sequence=9, execution_status=0, execution_dropped_records=0,
                  collection_verdict="published", counts_unknown=False)
    for record in records:
        del record["run_epoch"]
    (execution / "scope_stats/scope_stats.jsonl").write_text("\n".join(map(json.dumps, [header, *records])))

    retain_capture(path / "device", SimpleNamespace(output_dir=path), DispatchInvocation("case:22", 22),
                   capture_directory=path / "runtime")
    retained, = (path / "device").glob("step-22-0-*")
    assert (retained / "source/decode.cpp").read_text() == source.read_text()
    timing = summarize_dispatch(retained / "rank0/d8", sites)
    assert timing["attention_kind_us"] == {"swa": 35.0, "hca": 10.0, "csa": 15.0}
    assert timing["dispatch_to_start_us"] == 18.0
    assert timing["run_epoch"] == 12

    header["execution_sequence"] = 10
    (retained / "rank0/d8/scope_stats/scope_stats.jsonl").write_text(
        "\n".join(map(json.dumps, [header, *records]))
    )
    timing = summarize_dispatch(retained / "rank0/d8", sites)
    assert timing["attention_busy_us"] is None
    assert "execution sequences" in timing["scope_error"]


def test_multiple_executions_cannot_be_attributed_to_one_decode(tmp_path):
    for sequence in (1, 2):
        folder = tmp_path / f"runtime/rank0/d1/recording_0/execution_{sequence}"
        folder.mkdir(parents=True)
        (folder / "chip_swimlane_records.json").write_text("{}")
    with pytest.raises(ValueError, match="ambiguous device executions"):
        retain_capture(tmp_path / "device", SimpleNamespace(output_dir=tmp_path), DispatchInvocation("case:3", 3),
                       capture_directory=tmp_path / "runtime")
    assert not list((tmp_path / "device").glob("step-3-0-*"))


def test_retains_same_step_from_different_invocations_in_separate_directories(tmp_path):
    for index, invocation_id in enumerate(("replica-a:5", "replica-b:5")):
        runtime = tmp_path / f"runtime-{index}"
        dispatch = runtime / "rank0/d0"
        dispatch.mkdir(parents=True)
        (dispatch / "chip_swimlane_records.json").write_text("{}")
        (dispatch / "dispatch_program.json").write_text(json.dumps({"program": "decode"}))
        retain_capture(
            tmp_path / "device",
            SimpleNamespace(output_dir=tmp_path),
            DispatchInvocation(invocation_id, 5, pipeline_generation=1),
            capture_directory=runtime,
        )
    retained = sorted((tmp_path / "device").glob("step-5-1-*"))
    assert len(retained) == 2
    assert {json.loads((path / "invocation.json").read_text())["invocation_id"] for path in retained} == {
        "replica-a:5",
        "replica-b:5",
    }


@pytest.mark.parametrize("marker", ["[]", "null", "{not json"])
def test_invalid_dispatch_marker_drops_only_the_diagnostic_capture(tmp_path, marker):
    runtime = tmp_path / "runtime"
    dispatch = runtime / "rank0/d0"
    dispatch.mkdir(parents=True)
    (dispatch / "chip_swimlane_records.json").write_text("{}")
    (dispatch / "dispatch_program.json").write_text(marker)
    with pytest.raises(ValueError):
        retain_capture(
            tmp_path / "device",
            SimpleNamespace(output_dir=tmp_path),
            DispatchInvocation("case:4", 4),
            capture_directory=runtime,
        )
    assert not list((tmp_path / "device").glob("step-4-*"))


def test_unexpected_retention_error_does_not_break_decode_reclaim(tmp_path, monkeypatch):
    from pypto_serving.model.deepseek_dspark.npu_runner import DSparkModelRunner
    from pypto_serving.model.deepseek_dspark import dplb_timing

    def broken(*args, **kwargs):
        raise TypeError("unexpected diagnostic failure")

    monkeypatch.setattr(dplb_timing, "retain_capture", broken)
    runner = object.__new__(DSparkModelRunner)
    runner._dplb_device_capture_dir = tmp_path
    runner._compiled = SimpleNamespace(decode=SimpleNamespace(compiled=object()))
    dispatch = SimpleNamespace(
        invocation=DispatchInvocation("case:6", 6),
        handle=SimpleNamespace(capture_directory=tmp_path / "capture"),
    )
    runner._retain_decode_capture(dispatch, {})


@pytest.mark.parametrize("nested", [False, True])
def test_lost_aicore_record_is_unavailable_rather_than_zero(capture, nested):
    path, sites, _ = capture
    raw_path = path / "chip_swimlane_records.json"
    raw = json.loads(raw_path.read_text())
    raw["aicore_tasks"].pop(4)  # Remove the only HCA record.
    metadata = raw["metadata"].setdefault("collection", {}) if nested else raw["metadata"]
    metadata["not_received_buffers"] = 1
    raw_path.write_text(json.dumps(raw))
    timing = summarize_dispatch(path, sites)
    assert timing["record_coverage"] == "partial"
    assert timing["coverage_issues"] == ["not_received_buffers"]
    assert timing["attention_kind_us"]["hca"] is None
    assert timing["device_window_us"] is None


def test_other_run_or_dropped_scope_is_unavailable(capture):
    path, sites, scope = capture
    original = scope.read_text()
    for broken in (
        original.replace('"run_epoch": 7', '"run_epoch": 6', 1),
        original.replace('"dropped": 0', '"dropped": 1', 1),
    ):
        scope.write_text(broken)
        timing = summarize_dispatch(path, sites)
        assert timing["scope_error"]
        assert timing["attention_kind_us"] == {"swa": None, "hca": None, "csa": None}
        assert timing["device_busy_us"] == 75.0


def test_l3_submit_retains_its_invocation_if_next_step_is_prepared_during_submit():
    launch = DispatchInvocation("case:9", 9, 1, 5)
    next_launch = DispatchInvocation("case:10", 10, 0, 4)

    class Runner(L3DispatchMixin):
        _l3_run_config = None

        def _shared_l3_worker(self):
            return self

        def submit(self, compiled, *, config):
            self.set_invocation_context(next_launch)
            return object()

    runner = Runner()
    runner.set_invocation_context(launch)
    spec = SimpleNamespace(
        name="decode", compiled=object(), dispatch_args=(), block_dim=None, aicpu_thread_num=4
    )
    pending = runner._submit_l3(spec)
    assert pending.invocation == launch
    assert pending.profile_args == {}


def test_dspark_submit_preserves_explicit_invocation(monkeypatch):
    from pypto_serving.model.deepseek_dspark.npu_runner import DSparkModelRunner

    runner = object.__new__(DSparkModelRunner)
    runner.runtime_extension = None
    runner._eplb = None
    runner._l3_run_config = None
    monkeypatch.setattr(runner, "_shared_l3_worker", lambda: SimpleNamespace(submit=lambda *args, **kw: object()))
    spec = SimpleNamespace(name="decode", compiled=object(), dispatch_args=(), block_dim=None, aicpu_thread_num=4)
    invocation = DispatchInvocation("case:9", 9, 1, 5)
    pending = runner._submit_l3(spec, invocation=invocation)
    assert pending.invocation is invocation
    assert pending.profile_args == {}


def test_semantic_scope_sites_requires_each_attention_kind(tmp_path):
    source = tmp_path / "missing_csa.cpp"
    source.write_text(_scope_layout().replace("Spmd csa_merge_pack_publish_spmd", "Spmd other_scope"))
    with pytest.raises(ValueError, match="missing"):
        semantic_scope_sites(source, {"sites": {"decode.cpp:1": "swa", "decode.cpp:2": "hca"}})


def test_semantic_scope_sites_does_not_parse_generated_comments(tmp_path):
    source = tmp_path / "decode.cpp"
    source.write_text(_scope_layout())
    with pytest.raises(ValueError, match="unavailable"):
        semantic_scope_sites(source)


def test_malformed_scope_records_mark_attention_unavailable(capture):
    path, sites, scope = capture
    original = scope.read_text().splitlines()
    for malformed in (
        "{not json",
        "[]",
        json.dumps({"site": "x", "phase": "begin", "ring": "bad", "depth": 3, "task_window_end": 10}),
    ):
        scope.write_text("\n".join([original[0], malformed, *original[2:]]))
        timing = summarize_dispatch(path, sites)
        assert timing["scope_error"]
        assert timing["attention_kind_us"] == {"swa": None, "hca": None, "csa": None}
        assert timing["device_busy_us"] == 75.0


def test_retain_capture_requires_runtime_capture_directory(tmp_path):
    with pytest.raises(ValueError, match="capture directory"):
        retain_capture(
            tmp_path / "device",
            SimpleNamespace(output_dir=tmp_path),
            DispatchInvocation("case:8", 8),
        )


def test_retain_capture_without_semantic_sidecar_leaves_timing_unavailable(tmp_path):
    runtime = tmp_path / "runtime/rank0/d0"
    runtime.mkdir(parents=True)
    (runtime / "chip_swimlane_records.json").write_text("{}")
    (runtime / "dispatch_program.json").write_text(json.dumps({"program": "decode"}))
    source = tmp_path / "next_levels/decode/orchestration/decode.cpp"
    source.parent.mkdir(parents=True)
    source.write_text(_scope_layout())

    retain_capture(
        tmp_path / "device",
        SimpleNamespace(output_dir=tmp_path),
        DispatchInvocation("case:sidecar", 3),
        capture_directory=tmp_path / "runtime",
    )
    retained, = (tmp_path / "device").glob("step-3-0-*")
    assert not (retained / "source/semantic_scopes.json").exists()
    with pytest.raises(ValueError, match="unavailable"):
        semantic_scope_sites(retained / "source/decode.cpp")


def test_launch_fused_decode_does_not_block_without_capture_directory(tmp_path, monkeypatch):
    from pypto_serving.model.deepseek_dspark import npu_runner as mod

    runner = object.__new__(mod.DSparkModelRunner)
    runner._decode_run_config = None
    runner._decode_task_args = [SimpleNamespace(names=("a",), tensors={"sampled_ids": object()})]
    runner._compiled = SimpleNamespace(decode=object())
    runner._dplb_device_capture_dir = tmp_path
    runner._has_token_masks = lambda batch: False
    runner._grammar_dispatch_args = lambda args, names, *, constrained: tuple(args)
    monkeypatch.setattr(mod, "align_positional_args", lambda compiled, names, args: tuple(args))
    dispatch = SimpleNamespace(
        invocation=DispatchInvocation("case:3", 3),
        handle=SimpleNamespace(),
        wait=Mock(side_effect=AssertionError("decode dispatch must remain asynchronous")),
    )
    runner._submit_l3 = lambda *args, **kwargs: dispatch
    runner._track_pending_decode_dispatch = lambda slot, value: None
    inputs = SimpleNamespace(dispatch_args=(1,), buffer_slot=0)
    pending = mod.DSparkModelRunner._launch_fused_decode(
        runner, SimpleNamespace(request_ids=["r"], invocation=None), inputs, (),
    )
    assert pending.dispatch is dispatch
    assert pending.capture_work is None
