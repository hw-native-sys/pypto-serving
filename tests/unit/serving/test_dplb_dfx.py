# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host decisions and loss semantics; all allocator fixtures are metadata-only."""

import asyncio
import json
import queue
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.observability import dplb_dfx
from pypto_serving.observability.dplb_dfx import DplbDfxConfig, DplbDfxRecorder
from pypto_serving.serving.memory.kv_cache import KVCacheCapacityError, KvCacheManager
from pypto_serving.serving.sched.scheduler import Request, RequestStatus, Scheduler, SchedulerConfig
from pypto_serving.serving.server.ipc import DecodeRequest, StepCommand


def cache(enabled=True, *, request_limit=None):
    manager = KvCacheManager(enable_dplb=enabled)
    manager.init_groups(
        (
            KVCacheGroupSpec(
                "kv",
                (0,),
                KVCacheSpec(16, 16, 1),
                256,
                num_partitions=2,
                max_requests_per_partition=request_limit,
            ),
        ),
        max_batch_size=8,
        primary_num_blocks=256,
    )
    return manager


@pytest.fixture
def capture(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("first")
    yield recorder
    assert recorder.close()


def records(recorder):
    assert recorder.close()
    return [json.loads(line) for line in recorder.sink.path.read_text().splitlines()]


def manifest(recorder):
    assert recorder.close()
    return json.loads(recorder.sink.path.with_suffix(".manifest.json").read_text())


def test_default_off_does_not_construct_collector_or_observations(monkeypatch):
    from pypto_serving.serving.engine import async_engine

    def forbidden(*_args, **_kwargs):
        raise AssertionError("disabled capture must not construct diagnostic state")

    monkeypatch.setattr(async_engine, "DplbDfxRecorder", forbidden)
    core = async_engine.ReplicaEngineCore(async_engine.EngineConfig(), SimpleNamespace(eos_token_id=None))
    assert core._dplb_dfx is None
    manager = cache()
    monkeypatch.setattr(manager, "_dfx_groups", forbidden)
    manager.ensure_group_blocks("plain", 32)
    manager.release_all_group_requests("plain")


def test_successful_growth_emits_owner_delta_without_snapshot(capture, monkeypatch):
    manager = cache()
    manager.dplb_dfx = capture
    manager.ensure_group_blocks("incoming", 16, partition=1)
    snapshot = Mock(wraps=manager._dfx_groups)
    monkeypatch.setattr(manager, "_dfx_groups", snapshot)
    manager.ensure_group_blocks("incoming", 32, partition=1)
    snapshot.assert_not_called()
    with pytest.raises(KVCacheCapacityError):
        manager.ensure_group_blocks("incoming", 4097, partition=1)
    snapshot.assert_called_once()

    events = records(capture)
    growth, = [event for event in events if event.get("action") == "updated"]
    assert growth["group_id"] == 1
    assert growth["previous_logical_tokens"] == 16
    assert growth["logical_tokens"] == 32
    assert "groups" not in growth
    failed, = [event for event in events if event["event"] == "placement_failed"]
    assert failed["owner_present_on_failure"]
    assert failed["groups"][1]["sum_logical_tokens"] == 32
    assert growth["request_uid"] == failed["request_uid"]


@pytest.mark.parametrize("enabled", [False, True])
def test_capture_preserves_choices_tables_and_rotation(capture, enabled):
    observed, plain = cache(enabled), cache(enabled)
    observed.dplb_dfx = capture
    for name, length, partition in (
        ("long", 2048, 0),
        ("short", 32, 1),
        ("incoming", 1536, None),
        ("tiny", 16, None),
    ):
        assert observed.ensure_group_blocks(name, length, partition=partition) == plain.ensure_group_blocks(
            name,
            length,
            partition=partition,
        )
        assert observed._group_request_partitions == plain._group_request_partitions
        assert observed._next_group_partition == plain._next_group_partition
    observed.ensure_group_blocks("tiny", 256)
    for request_id in ("long", "short", "incoming", "tiny"):
        observed.release_all_group_requests(request_id)


@pytest.mark.parametrize("enabled", [False, True])
def test_pd_prefill_records_baseline_admission_and_scheduler_exclusions(capture, enabled):
    from pypto_serving.pd.scheduler import PrefillScheduler

    config = SchedulerConfig(
        max_num_scheduled_tokens=32, max_prefill_tokens_per_request=16,
        max_seq_len=4096, enable_prefix_cache=False,
    )

    def schedule(manager, recorder):
        manager.ensure_group_blocks("long", 2048, partition=0)
        manager.ensure_group_blocks("short", 32, partition=1)
        manager.dplb_dfx = recorder
        scheduler = PrefillScheduler(config=config, kv_cache_manager=manager)
        scheduler.add_request(Request("incoming", list(range(1536)), max_new_tokens=1))
        scheduler.add_request(Request("second", list(range(32)), max_new_tokens=1))
        return {item.request.request_id: (item.cache_partition, item.block_ids_by_group)
                for item in scheduler.schedule().scheduled_requests}

    plain, observed = cache(enabled), cache(enabled)
    placements = schedule(observed, capture)
    assert placements == schedule(plain, None)
    assert placements["incoming"][0] == int(enabled)
    assert placements["second"][0] == int(not enabled)
    assert observed._next_group_partition == plain._next_group_partition
    for request_id in placements:
        observed.release_all_group_requests(request_id)

    commits = {event["request_id"]: event for event in records(capture) if event["event"] == "placement_commit"}
    incoming = commits["incoming"]
    assert incoming["requested_partition"] is None
    assert incoming["reason"] == "pd_prefill_estimated_rounds"
    assert incoming["ranked"] == [int(enabled), int(not enabled)]
    assert incoming["scores"] == {str(int(enabled)): [96, 0, 0, 0], str(int(not enabled)): [96, 0, 0, 1]}
    assert incoming["selected_group"] == int(enabled)
    assert incoming["incoming_logical_tokens"] == 1536
    assert incoming["rotation_start"] == 0
    assert incoming["candidates"] == [0, 1]
    assert incoming["admission_epoch"] == 1
    assert incoming["groups"][0]["max_logical_tokens"] == 2048
    assert incoming["groups"][1]["sum_logical_tokens"] == 32
    second = commits["second"]
    second_partition = 0 if enabled else 1
    assert second["candidates"] == second["ranked"] == [second_partition]
    assert set(second["scores"]) == {str(second_partition)}
    excluded = second["groups"][1 if enabled else 0]
    assert not excluded["feasible"]
    assert excluded["exclusion_reasons"] == ["scheduler_partition_limit"]
    assert manifest(capture)["complete"]


@pytest.mark.parametrize("enabled", [False, True])
def test_grouped_prefill_records_the_ranked_cold_admission(capture, enabled):
    config = SchedulerConfig(
        max_num_scheduled_tokens=32, max_num_scheduled_tokens_per_partition=16,
        max_seq_len=4096, enable_prefix_cache=False,
    )

    def schedule(manager, recorder):
        manager.ensure_group_blocks("long", 2048, partition=0)
        manager.ensure_group_blocks("short", 32, partition=1)
        manager.dplb_dfx = recorder
        scheduler = Scheduler(config=config, kv_cache_manager=manager)
        scheduler.add_request(Request("incoming", list(range(1536)), max_new_tokens=1))
        scheduler.add_request(Request("second", list(range(32)), max_new_tokens=1))
        return [(item.cache_partition, item.block_ids_by_group) for item in scheduler.schedule().scheduled_requests]

    assert schedule(cache(enabled), capture) == schedule(cache(enabled), None)
    commits = {event["request_id"]: event for event in records(capture) if event["event"] == "placement_commit"}
    incoming = commits["incoming"]
    chosen = int(enabled)
    assert incoming["requested_partition"] is None
    assert incoming["selected_group"] == chosen
    assert incoming["reason"] == ("long_logical_load" if enabled else "request_count")
    assert incoming["ranked"] == [chosen, 1 - chosen]
    assert set(incoming["scores"]) == {"0", "1"}
    assert incoming["allocation_tokens"] == 16
    assert [group["capacity"]["kv"]["required_blocks"] for group in incoming["groups"]] == [1, 1]
    second = commits["second"]
    assert second["candidates"] == [1 - chosen]
    assert second["groups"][chosen]["exclusion_reasons"] == ["scheduler_partition_limit"]
    assert second["groups"][chosen]["capacity"]["kv"]["required_status"] == "not_evaluated"


def test_full_prompt_max_reduction_and_empty_group(capture):
    manager = cache()
    manager.dplb_dfx = capture
    manager.ensure_group_blocks("long", 16, partition=0, load_tokens=2048)
    manager.ensure_group_blocks("short", 16, partition=0, load_tokens=128)
    manager.release_all_group_requests("long", reason="finished_length")
    manager.dfx_terminal("long", "finished_length")
    events = records(capture)
    acquired = next(e for e in events if e["event"] == "owner_change" and e["request_id"] == "long")
    assert acquired["logical_tokens"] == 2048
    assert acquired["allocation_tokens"] == 16
    released = next(e for e in events if e.get("action") == "released")
    assert released["groups"][0]["max_logical_tokens"] == 128
    assert released["groups"][0]["request_count"] == 1
    assert released["groups"][1]["request_count"] == 0


def test_step_snapshot_records_scheduled_load_and_worker_outcome(capture):
    """M2 records the submitted command without claiming runner row extents."""
    from pypto_serving.serving.engine.async_engine import EngineConfig, ReplicaEngineCore
    from pypto_serving.serving.sched.scheduler import ScheduledRequest, SchedulerOutput

    manager = cache()
    manager.dplb_dfx = capture
    block_ids = manager.ensure_group_blocks("decode", 32, partition=1, load_tokens=32)
    request = Request(
        request_id="decode",
        prompt_token_ids=[1, 2],
        max_new_tokens=8,
        num_computed_tokens=32,
        output_token_ids=[9],
        status=RequestStatus.RUNNING,
    )
    scheduled = ScheduledRequest(
        request=request,
        num_new_tokens=1,
        is_prefill=False,
        num_computed_tokens=32,
        num_speculative_tokens=2,
        block_ids_by_group=block_ids,
        cache_partition=1,
    )
    scheduler_output = SchedulerOutput(
        scheduled_requests=[scheduled],
        num_decode_tokens=3,
    )

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.config = EngineConfig(device_ids=(0, 1, 2, 3))
    core.kv_cache_manager = manager
    core.scheduler = SimpleNamespace(running=[request])
    core._dplb_dfx = capture
    command = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest(
            request_id="decode",
            last_token=9,
            seq_len=33,
            block_ids=[0],
            block_ids_by_group=block_ids,
            cache_partition=1,
        )],
        finished_request_ids=[],
        step_id=7,
        invocation_id="engine-a:7",
        execution_slot=1,
        pipeline_generation=4,
    )

    core._emit_dfx_step_plan(scheduler_output, command, dispatch_ordinal=3)
    capture.stop(in_flight_step_ids=[7])
    core._emit_dfx_step_plan(scheduler_output, msgspec.structs.replace(command, step_id=8), dispatch_ordinal=4)
    core._emit_dfx_step_outcome(8, scheduler_output, {"decode": [12]})
    assert set(core._dfx_step_contexts) == {7}
    core._emit_dfx_step_outcome(
        7,
        scheduler_output,
        {"decode": [10, 11]},
        {"decode": 2},
    )

    capture.terminal("decode", "finished_length")
    events = records(capture)
    assert [event["step_id"] for event in events if event["event"] == "step_outcome"] == [7]
    plan = next(event for event in events if event["event"] == "step_plan")
    row = plan["requests"][0]
    assert plan["step_id"] == 7
    assert plan["invocation_id"] == "engine-a:7"
    assert plan["execution_slot"] == 1
    assert plan["pipeline_generation"] == 4
    assert plan["dispatch_ordinal"] == 3
    assert plan["active_count"] == 1
    assert plan["decode_tokens"] == 3
    assert plan["length_distribution"]["decode"]["values"] == [33]
    assert row["stage"] == "decode"
    assert row["logical_length_after"] == 33
    assert row["logical_length_status"] == "committed_snapshot"
    assert row["speculative_budget_tokens"] == 2
    assert row["row_extent"]["valid_rows"] is None
    assert row["row_extent"]["unavailable_reason"] == "runner_prepare_not_observed"
    group = next(group for group in plan["groups"] if group["group_id"] == 1)
    assert group["tp_ranks"] == [2, 3]
    assert group["participating_request_ids"] == ["decode"]

    outcome = next(event for event in events if event["event"] == "step_outcome")
    assert outcome["status"] == "completed"
    assert outcome["invocation_id"] == "engine-a:7"
    assert outcome["execution_slot"] == 1
    assert outcome["pipeline_generation"] == 4
    assert outcome["requests"][0]["returned_tokens"] == 2
    assert outcome["requests"][0]["speculative_accepted_tokens"] == 1


def test_capture_start_joins_step_already_waiting_for_worker(capture):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore

    command = StepCommand(
        new_requests=[], prefill_requests=[], decode_requests=[],
        finished_request_ids=[], step_id=7,
    )
    scheduler_output = SimpleNamespace(_dplb_step_command=command)
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._batch_queue = []
    core._dfx_waiting_step = (7, scheduler_output)
    core._dplb_dfx = capture
    core._emit_dfx_step_plan = Mock()

    core._emit_dfx_pending_step_plans(capture)

    core._emit_dfx_step_plan.assert_called_once_with(
        scheduler_output, command, dispatch_ordinal=1,
    )


def test_filtered_candidates_explain_capacity_and_request_limit(capture):
    manager = cache(request_limit=1)
    manager.ensure_group_blocks("full", 4096, partition=0)
    manager.dplb_dfx = capture
    manager.dfx_baseline()
    manager.ensure_group_blocks("incoming", 64)
    with pytest.raises(KVCacheCapacityError):
        manager.ensure_group_blocks("blocked", 32)
    events = records(capture)
    decision = next(e for e in events if e["event"] == "placement_commit")
    excluded = decision["groups"][0]
    assert excluded["exclusion_reasons"] == ["request_limit", "kv_capacity:kv"]
    assert excluded["capacity"]["kv"]["required_blocks"] == 4
    assert excluded["capacity"]["kv"]["free_blocks"] == 0
    assert decision["ranked"] == [1]
    assert set(decision["scores"]) == {"1"}
    failure = next(e for e in events if e["event"] == "placement_failed")
    assert not failure["placement_committed"]
    assert not failure["owner_present_on_failure"]
    assert "blocked" not in manager._group_request_tokens


def test_preemption_epoch_and_reused_request_identity(capture):
    manager = cache()
    manager.dplb_dfx = capture
    manager.ensure_group_blocks("request", 32)
    manager.release_all_group_requests("request", reason="preempted")
    manager.ensure_group_blocks("request", 64)
    manager.release_all_group_requests("request")
    manager.ensure_group_blocks("request", 16)
    admitted = [e for e in records(capture) if e["event"] == "placement_commit"]
    assert [e["admission_epoch"] for e in admitted] == [1, 2, 1]
    assert admitted[0]["request_uid"] == admitted[1]["request_uid"]
    assert admitted[2]["request_uid"] != admitted[1]["request_uid"]


def test_prefix_probe_is_read_only_and_fallback_preserves_identity(capture, monkeypatch):
    manager = cache()
    hashes = manager.compute_group_block_hashes(list(range(128)))
    manager.ensure_group_blocks("seed", 128, partition=0)
    manager.cache_group_blocks("seed", hashes, 128, {})
    manager.release_all_group_requests("seed")
    manager.dplb_dfx = capture
    rotation = manager._next_group_partition
    free = [manager.group_num_free_blocks("kv", group) for group in (0, 1)]

    # DDR offload also uses this selector with a custom lookup. Probing cannot
    # acquire ownership or publish a placement for a nonexistent request.
    _, hit, group = manager.select_group_prefix_blocks(
        hashes, max_cache_hit_tokens=128,
        lookup=lambda pool, owner, value: pool.hash_to_block.get((owner, value)),
    )
    assert (hit, group) == (128, 0)
    assert not manager._group_request_partitions
    assert not manager._group_request_tokens
    assert manager._next_group_partition == rotation
    assert [manager.group_num_free_blocks("kv", group) for group in (0, 1)] == free

    manager.ensure_group_blocks("busy", 2048, partition=0)
    select = Mock(wraps=manager.select_group_prefix_blocks)
    monkeypatch.setattr(manager, "select_group_prefix_blocks", select)
    _, hit, group = manager.acquire_group_prefix_blocks(
        "incoming", hashes, max_cache_hit_tokens=128, load_tokens=4096,
    )
    assert (hit, group) == (128, 0)
    assert select.call_count == 1
    with pytest.raises(KVCacheCapacityError):
        manager.ensure_group_blocks("incoming", 4096)
    manager.release_all_group_requests("incoming", reason="prefix_fallback")
    manager.ensure_group_blocks("incoming", 4096)

    events = records(capture)
    assert len([event for event in events if event["event"] == "prefix_lookup"]) == 1
    assert [event["request_id"] for event in events if event["event"] == "placement_commit"] == [
        "busy", "incoming", "incoming",
    ]
    first, retry = [event for event in events
                    if event["event"] == "placement_commit" and event["request_id"] == "incoming"]
    assert (first["selected_group"], first["admission_epoch"], first["reason"]) == (0, 1, "longest_prefix")
    assert (retry["selected_group"], retry["admission_epoch"]) == (1, 2)
    assert first["request_uid"] == retry["request_uid"]
    assert next(e for e in events if e.get("action") == "released")["reason"] == "prefix_fallback"


def test_reservation_adoption_is_not_another_admission(capture):
    manager = cache()
    manager.dplb_dfx = capture
    manager.reserve_group_cache("lease", "request", 256, prompt_token_count=32)
    manager.authorize_group_cache_write("lease")
    manager.commit_group_cache("lease")
    manager.adopt_group_cache("lease")
    manager.release_group_cache("lease")
    events = records(capture)
    assert len([e for e in events if e["event"] == "placement_commit"]) == 1
    changes = [e for e in events if e["event"] == "reservation_change"]
    assert [e["action"] for e in changes] == ["reserved", "adopted", "released"]
    assert all(e["admission_epoch"] == 1 for e in changes)
    assert not manager._group_request_tokens
    assert not capture._requests


def test_unexpected_reservation_failure_rolls_back_without_committed_load(capture, monkeypatch):
    manager = cache()
    manager.dplb_dfx = capture
    take = manager._take_group_block
    calls = 0

    def fail_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected allocation failure")
        return take(*args)

    monkeypatch.setattr(manager, "_take_group_block", fail_second)
    with pytest.raises(RuntimeError, match="injected"):
        manager.reserve_group_cache("lease", "request", 128)
    events = records(capture)
    assert not any(e["event"] == "placement_commit" for e in events)
    assert next(e for e in events if e["event"] == "request_terminal")["reason"] == "reservation_rollback"
    assert not manager._group_request_tokens
    assert not manager._group_request_partitions
    assert manager.group_num_free_blocks("kv", 0) == 256


def test_repeated_capture_baseline_and_stale_timer(capture):
    manager = cache()
    manager.ensure_group_blocks("live", 32)
    manager.dplb_dfx = capture
    manager.dfx_baseline()
    old = records(capture)
    assert next(e for e in old if e["event"] == "owner_change")["identity_status"] == "preexisting"
    assert capture.start("second")
    capture.stop(reason="duration", expected_capture_id="first")
    assert capture.capturing
    manager.dfx_baseline()
    assert all(e["capture_id"] == "second" for e in records(capture))


def test_bounded_queue_reports_loss_without_blocking_capture(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    write = dplb_dfx._Sink._write

    def gated(sink):
        entered.set()
        assert release.wait(5)
        write(sink)

    monkeypatch.setattr(dplb_dfx._Sink, "_write", gated)
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load", queue_size=1), tmp_path)
    try:
        assert recorder.start("pressure")
        assert entered.wait(2)
        assert not recorder.emit("extra")
        recorder.stop()
        assert not recorder.sink.done.is_set()
    finally:
        release.set()
        assert recorder.close()
    status = manifest(recorder)
    assert status["dropped"]["queue_full"] >= 1
    assert not status["complete"]
    assert status["queued_bytes"] == 0


def test_writer_queue_snapshots_nested_observations(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    write = dplb_dfx._Sink._write

    def gated(sink):
        entered.set()
        assert release.wait(5)
        write(sink)

    monkeypatch.setattr(dplb_dfx._Sink, "_write", gated)
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    try:
        assert recorder.start("snapshot")
        assert entered.wait(2)
        groups = [{"group_id": 0, "prefix_status": "evaluated"}]
        assert recorder.emit("prefix_lookup", groups=groups)
        groups[0]["prefix_status"] = "hit"
        recorder.stop()
    finally:
        release.set()
        assert recorder.close()

    events = records(recorder)
    lookup = next(event for event in events if event["event"] == "prefix_lookup")
    assert lookup["groups"][0]["prefix_status"] == "evaluated"


def test_writer_drains_records_queued_after_get_timeout(tmp_path, monkeypatch):
    timed_out, release = threading.Event(), threading.Event()

    class GatedQueue(queue.Queue):
        def get(self, block=True, timeout=None):
            try:
                return super().get(block, timeout)
            except queue.Empty:
                timed_out.set()
                assert release.wait(5)
                raise

    monkeypatch.setattr(dplb_dfx, "queue", SimpleNamespace(Queue=GatedQueue, Empty=queue.Empty, Full=queue.Full))
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    try:
        assert recorder.start("drain")
        assert timed_out.wait(2)
        assert recorder.emit("tail_event")
        recorder.stop()
    finally:
        release.set()
        assert recorder.close()

    status = manifest(recorder)
    assert status["complete"]
    assert status["queued_bytes"] == 0
    assert status["attempted"] == status["written"]
    assert [event["event"] for event in records(recorder)] == ["capture_start", "tail_event", "capture_end"]


@pytest.mark.parametrize(
    "limits,reason",
    [
        ({"queue_bytes": 1}, "queue_bytes"),
        ({"max_event_bytes": 1}, "event_bytes"),
        ({"max_bytes": 1}, "output_bytes"),
    ],
)
def test_byte_limits_are_reported(tmp_path, limits, reason):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load", **limits), tmp_path)
    recorder.start("bounded")
    status = manifest(recorder)
    assert status["dropped"][reason] >= 1
    assert not status["complete"]
    assert status["bytes_written"] <= recorder.config.max_bytes


def test_disk_failure_does_not_change_allocator_or_leave_timer(tmp_path, monkeypatch):
    (tmp_path / "dplb").write_text("not a directory")
    sink_class = dplb_dfx._Sink

    def failed_sink(*args):
        sink = sink_class(*args)
        assert sink.done.wait(2)
        return sink

    monkeypatch.setattr(dplb_dfx, "_Sink", failed_sink)
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    recorder.start("disk")
    assert recorder.sink.error
    manager = cache()
    manager.dplb_dfx = recorder
    manager.ensure_group_blocks("still_served", 32)
    assert manager.group_request_partition("still_served") == 0
    assert not recorder.capturing
    assert recorder._timer is None
    assert recorder.close()


def test_request_identity_limit_is_bounded_and_visible(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load", max_requests=1), tmp_path)
    recorder.start("identities")
    recorder.request_fields("one")
    assert recorder.request_fields("two")["identity_status"] == "request_limit"
    assert len(recorder._requests) == 1
    status = manifest(recorder)
    assert status["untracked_requests"] == 1
    assert not status["complete"]


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(ns=0)
    monkeypatch.setattr(dplb_dfx, "time", SimpleNamespace(monotonic_ns=lambda: now.ns))
    return now


def profile_config(path, dfx_config=None, **engine_options):
    from pypto_serving.serving.engine.async_engine import EngineConfig
    from pypto_serving.tools.profile import create_profile_config

    return EngineConfig(
        profile_config=create_profile_config(enabled=True, output=path),
        dplb_dfx_config=dfx_config or DplbDfxConfig(level="load"),
        **engine_options,
    )


@pytest.mark.parametrize("worker_fails", [False, True])
def test_profile_start_finalizes_expired_capture_after_worker_ack(tmp_path, clock, worker_fails):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore

    core = ReplicaEngineCore(profile_config(tmp_path), SimpleNamespace(eos_token_id=None))
    recorder = core._dplb_dfx
    capture_id = "start-control"
    ended_at = int(recorder.config.max_seconds * 1e9)

    async def acknowledge(active):
        assert active and recorder.capturing
        clock.ns = ended_at
        assert not recorder.capturing
        assert not recorder.emit("late_event")
        assert not recorder.sink.closed
        clock.ns += 1
        if worker_fails:
            raise RuntimeError("worker profile start failed")

    core._set_worker_profile_active = acknowledge
    if worker_fails:
        with pytest.raises(RuntimeError, match="worker profile start failed"):
            asyncio.run(core.start_profile(capture_id))
    else:
        asyncio.run(core.start_profile(capture_id))

    status = manifest(recorder)
    assert status["stop_reason"] == ("profile_control_failed" if worker_fails else "duration")
    assert status["complete"] == (not worker_fails)
    assert status["ended_ns"] == ended_at
    assert not {"late_event", "profile_control_ack"} & status["written"].keys()
    assert recorder.start("retry")
    assert recorder.close()


@pytest.mark.parametrize("worker_fails", [False, True])
def test_profile_stop_freezes_capture_before_worker_ack(tmp_path, clock, worker_fails):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore

    config = profile_config(tmp_path, device_ids=tuple(range(8)))
    core = ReplicaEngineCore(config, SimpleNamespace(eos_token_id=None))
    core.kv_cache_manager = cache()
    recorder = core._dplb_dfx
    capture_id = "stop-control"
    core._dfx_counters = lambda: dict(snapshot_ns=clock.ns)

    async def acknowledge(active):
        if active:
            return
        clock.ns = int(recorder.config.max_seconds * 1e9) + 1
        recorder.stop(reason="duration", expected_capture_id=capture_id)
        assert not recorder.capturing
        assert not recorder.emit("late_event")
        assert not recorder.sink.closed
        if worker_fails:
            raise RuntimeError("worker profile stop failed")

    core._set_worker_profile_active = acknowledge

    async def run():
        await core.start_profile(capture_id)
        clock.ns = 10
        if worker_fails:
            with pytest.raises(RuntimeError, match="worker profile stop failed"):
                await core.stop_profile()
        else:
            await core.stop_profile()

    asyncio.run(run())
    status = manifest(recorder)
    assert status["stop_reason"] == ("profile_control_failed" if worker_fails else "requested")
    assert status["complete"] == (not worker_fails)
    assert status["ended_ns"] == 10
    assert status["counters_start"] == {"snapshot_ns": 0}
    assert status["counters_end"] == {"snapshot_ns": 10}
    events = records(recorder)
    assert events[0]["topology"][1]["tp_ranks"] == [4, 5, 6, 7]
    assert events[-1]["event"] == "capture_end"
    assert events[-1]["monotonic_ns"] == 10
    assert not any(event["event"] == "late_event" for event in events)


@pytest.fixture
def profile_replicas(tmp_path):
    from pypto_serving.config.parallel import ParallelConfig
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine

    config = profile_config(
        tmp_path, DplbDfxConfig(level="load", max_bytes=128_001),
        parallel_config=ParallelConfig(data_parallel_size=2, devices=(0, 1)),
    )
    return AsyncLLMEngine(config, tokenizer=SimpleNamespace(eos_token_id=None, bos_token_id=None))


@pytest.mark.parametrize("expire_before_failure", [False, True])
def test_failed_coordinated_profile_start_marks_all_replicas_incomplete(
    profile_replicas, monkeypatch, clock, expire_before_failure,
):
    engine = profile_replicas
    first, second = [core._dplb_dfx for core in engine._cores]
    ended_at = int(first.config.max_seconds * 1e9)
    fail_start = True
    calls = [[], []]

    async def run():
        first_started = asyncio.Event()

        async def start_first(active):
            calls[0].append(active)
            if active:
                first_started.set()

        async def start_second(active):
            calls[1].append(active)
            if active and fail_start:
                await first_started.wait()
                if expire_before_failure:
                    clock.ns = ended_at
                    first.stop(reason="duration", expected_capture_id=first.capture_id)
                raise RuntimeError("second worker failed to start profiling")

        monkeypatch.setattr(engine._cores[0], "_set_worker_profile_active", start_first)
        monkeypatch.setattr(engine._cores[1], "_set_worker_profile_active", start_second)
        with pytest.raises(RuntimeError, match="second worker failed to start profiling"):
            await engine.start_profile()

        assert calls == [[True, False], [True, False]]
        first_status, second_status = manifest(first), manifest(second)
        assert first_status["capture_id"] == second_status["capture_id"]
        for status in (first_status, second_status):
            assert status["stop_reason"] == "profile_control_failed"
            assert not status["complete"]
        if expire_before_failure:
            assert first_status["ended_ns"] == ended_at

        nonlocal fail_start
        fail_start = False
        await engine.start_profile()
        await engine.stop_profile()
        assert first.capture_id == second.capture_id != first_status["capture_id"]
        assert all(manifest(recorder)["complete"] for recorder in (first, second))

    asyncio.run(run())


def test_repeated_profile_start_preserves_capture_with_a_busy_writer(profile_replicas, monkeypatch):
    engine = profile_replicas
    first, second = [core._dplb_dfx for core in engine._cores]
    assert first.config.max_bytes == second.config.max_bytes == 64_000
    release_writer = threading.Event()
    write = dplb_dfx._Sink._write

    def gated_write(sink):
        if sink.metadata["replica"] == 0:
            assert release_writer.wait(5)
        write(sink)

    monkeypatch.setattr(dplb_dfx._Sink, "_write", gated_write)

    for core in engine._cores:
        monkeypatch.setattr(core, "_set_worker_profile_active", AsyncMock())

    async def run():
        try:
            await engine.start_profile()
            capture_id = first.capture_id
            assert capture_id and capture_id == second.capture_id
            first.stop(reason="duration", expected_capture_id=capture_id)

            await engine.start_profile()
            assert not first.capturing and second.capturing
            assert first.capture_id == second.capture_id == capture_id

            await engine._cores[1].stop_profile()
            with pytest.raises(RuntimeError, match="still being written"):
                await engine.start_profile()
            assert first.capture_id == second.capture_id == capture_id
            release_writer.set()
            assert await asyncio.to_thread(first.close)
            await engine.start_profile()
            assert first.capturing and second.capturing
            assert first.capture_id == second.capture_id != capture_id
        finally:
            release_writer.set()
            await engine.stop_profile()

    asyncio.run(run())


@pytest.mark.parametrize(
    "level,profile,error", [("load", False, "requires --profile"), ("timing", True, "timing is unavailable")]
)
def test_cli_rejects_unsupported_dfx_modes(level, profile, error):
    import pypto_serving.cli.main as cli
    from pypto_serving.cli.engine_config import _build_dplb_dfx_config

    args = cli.build_parser().parse_args(
        ["--model", "model", "--dplb-dfx-level", level] + (["--profile"] if profile else [])
    )
    with pytest.raises(ValueError, match=error):
        _build_dplb_dfx_config(args)


@pytest.mark.parametrize(
    "limits",
    [
        {"max_seconds": float("nan")},
        {"max_seconds": "60"},
        {"drain_timeout": object()},
        {"queue_size": True},
        {"max_bytes": 0},
        {"max_seconds": -1},
    ],
)
def test_invalid_limits_are_rejected(limits):
    with pytest.raises(ValueError):
        DplbDfxConfig(**limits)


def test_capture_with_open_request_is_incomplete_and_exposes_coverage(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("open")
    recorder.request_fields("live")
    recorder.stop(reason="requested")
    assert recorder.close()
    status = json.loads(recorder.sink.path.with_suffix(".manifest.json").read_text())
    assert status["open_request_count"] == 1
    assert status["complete"] is False
    assert status["runtime_coverage"]["verdict"] == "unavailable"


def test_runtime_coverage_counts_prepared_work(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("runtime")
    recorder.emit("step_plan", step_id=7)
    recorder.emit(
        "step_outcome",
        step_id=7,
        prepared_work={
            "status": "observed",
            "valid_rows": 3,
            "physical_rows": 8,
            "padded_rows": 5,
        },
    )
    recorder.stop(reason="requested")
    assert recorder.close()
    status = json.loads(recorder.sink.path.with_suffix(".manifest.json").read_text())
    coverage = status["runtime_coverage"]
    assert coverage["verdict"] == "complete"
    assert coverage["planned_steps"] == 1
    assert coverage["observed_steps"] == 1
    assert coverage["runtime_observed_steps"] == 1
    assert coverage["runtime_valid_rows"] == 3
    assert coverage["runtime_physical_rows"] == 8
    assert coverage["runtime_padded_rows"] == 5


def test_runtime_coverage_marks_capture_end_in_flight_steps_partial(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("in-flight")
    recorder.emit("step_plan", step_id=11)
    recorder.stop(reason="requested", in_flight_step_ids=[11])
    assert recorder.close()
    status = json.loads(recorder.sink.path.with_suffix(".manifest.json").read_text())
    coverage = status["runtime_coverage"]
    assert coverage["verdict"] == "partial"
    assert coverage["capture_end_in_flight_step_ids"] == [11]
    assert coverage["missing_step_ids"] == [11]
    assert not status["complete"]


def test_runtime_coverage_unavailable_marks_manifest_incomplete(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("runtime-unavailable")
    recorder.emit("step_plan", step_id=12)
    recorder.emit(
        "step_outcome",
        step_id=12,
        prepared_work={"status": "unavailable", "reason": "runtime_prepare_not_observed"},
    )
    recorder.stop(reason="requested")
    status = manifest(recorder)
    assert status["runtime_coverage"]["verdict"] == "partial"
    assert status["runtime_coverage"]["runtime_unavailable_steps"] == 1
    assert not status["complete"]


@pytest.mark.parametrize("open_request", [False, True])
@pytest.mark.parametrize("missing_step", [False, True])
def test_shutdown_preserves_unfinished_work(tmp_path, open_request, missing_step):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("shutdown")
    recorder.emit("request_arrived", **recorder.request_fields("live"))
    recorder.emit("step_plan", step_id=7)
    if not missing_step:
        recorder.emit("step_outcome", step_id=7, prepared_work={"status": "observed"})
    if not open_request:
        recorder.terminal("live", "finished")

    status = manifest(recorder)
    assert status["complete"] is (not open_request and not missing_step)
    assert status["open_request_count"] == int(open_request)
    assert status.get("drain_pending_step_ids", []) == ([7] if missing_step else [])
    assert status["runtime_coverage"]["missing_step_ids"] == ([7] if missing_step else [])


def test_profile_stop_drains_events_while_waiting_for_worker(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("profile-drain")
    recorder.request_fields("live")
    recorder.emit("step_plan", step_id=11)
    recorder.begin_profile_stop(in_flight_step_ids=[11])
    assert recorder.emit("step_outcome", step_id=11, prepared_work={"status": "observed"})
    recorder.terminal("live", "finished")
    assert not recorder.sink.closed
    recorder.finish_profile_stop()
    assert recorder.close()
    assert manifest(recorder)["complete"]
    assert [event["event"] for event in records(recorder)][-3:] == [
        "capture_end", "step_outcome", "request_terminal",
    ]


def test_start_failure_during_duration_drain_marks_manifest_incomplete(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    recorder.begin_profile_start()
    assert recorder.start("duration-start-failed")
    recorder.emit("step_plan", step_id=11)
    recorder.stop(reason="duration")
    recorder.finish_profile_start(failed=True)
    assert recorder.emit("step_outcome", step_id=11, prepared_work={"status": "observed"})
    assert recorder.close()
    status = manifest(recorder)
    assert status["stop_reason"] == "profile_control_failed"
    assert not status["complete"]


def test_close_seals_pending_profile_start_with_final_fields(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    recorder.begin_profile_start()
    assert recorder.start("pending-start")
    recorder.emit("step_plan", step_id=2)
    assert recorder.close()
    status = manifest(recorder)
    assert status["stop_reason"] == "shutdown"
    assert status["ended_ns"] is not None
    assert status["runtime_coverage"]["missing_step_ids"] == [2]
    assert not status["complete"]


def test_close_seals_pending_profile_stop_with_final_fields(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("pending-stop")
    recorder.emit("step_plan", step_id=3)
    recorder.begin_profile_stop(in_flight_step_ids=[3])
    recorder.close(timeout=0)
    status = manifest(recorder)
    assert status["stop_reason"] == "requested"
    assert status["ended_ns"] is not None
    assert status["drain_timeout"] is True
    assert status["runtime_coverage"]["missing_step_ids"] == [3]
    assert not status["complete"]


def test_dfx_hook_failures_do_not_interrupt_engine(capture, monkeypatch):
    from pypto_serving.serving.engine.async_engine import EngineConfig, ReplicaEngineCore
    from pypto_serving.serving.sched.scheduler import ScheduledRequest, SchedulerOutput

    manager = cache()
    manager.dplb_dfx = capture
    block_ids = manager.ensure_group_blocks("decode", 32, partition=1, load_tokens=32)
    request = Request(
        request_id="decode",
        prompt_token_ids=[1, 2],
        max_new_tokens=8,
        num_computed_tokens=32,
        output_token_ids=[9],
        status=RequestStatus.RUNNING,
    )
    scheduled = ScheduledRequest(
        request=request,
        num_new_tokens=1,
        is_prefill=False,
        num_computed_tokens=32,
        num_speculative_tokens=2,
        block_ids_by_group=block_ids,
        cache_partition=1,
    )
    scheduler_output = SchedulerOutput(scheduled_requests=[scheduled], num_decode_tokens=3)
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.config = EngineConfig(device_ids=(0, 1, 2, 3))
    core.kv_cache_manager = manager
    core.scheduler = SimpleNamespace(running=[request])
    core._dplb_dfx = capture
    command = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest(
            request_id="decode",
            last_token=9,
            seq_len=33,
            block_ids=[0],
            block_ids_by_group=block_ids,
            cache_partition=1,
        )],
        finished_request_ids=[],
        step_id=7,
        invocation_id="engine-a:7",
        execution_slot=1,
        pipeline_generation=4,
    )

    core._dfx_step_request_rows = Mock(side_effect=RuntimeError("plan hook failed"))
    core._emit_dfx_step_plan(scheduler_output, command, dispatch_ordinal=3)
    assert not hasattr(core, "_dfx_step_contexts")

    context = dict(
        capture_id=capture.capture_id,
        invocation_id=command.invocation_id,
        execution_slot=command.execution_slot,
        pipeline_generation=command.pipeline_generation,
        dispatch_ordinal=3,
        requests=[{
            "request_id": "decode",
            "request_uid": "u",
            "admission_epoch": 1,
            "identity_status": "captured",
            "cache_partition": 1,
        }],
    )
    core._dfx_step_contexts = {8: context}
    monkeypatch.setattr(capture, "emit", Mock(side_effect=RuntimeError("outcome hook failed")))
    core._emit_dfx_step_outcome(8, scheduler_output, {"decode": [10]})
    assert core._dfx_step_contexts == {}
    assert [failure["hook"] for failure in capture._diagnostic_failures] == [
        "_emit_dfx_step_plan", "_emit_dfx_step_outcome",
    ]


def test_diagnostic_hook_failure_marks_manifest_incomplete(capture):
    capture.mark_diagnostic_failure("step_plan", RuntimeError("hook failed"))
    status = manifest(capture)
    assert not status["complete"]
    failure, = status["diagnostic_failures"]
    assert failure["hook"] == "step_plan"
    assert failure["error"] == "RuntimeError: hook failed"
    assert type(failure["monotonic_ns"]) is int


def test_capture_drains_late_step_and_terminal_events(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load", drain_timeout=1), tmp_path)
    assert recorder.start("drain")
    manager = cache()
    manager.dplb_dfx = recorder
    manager.ensure_group_blocks("live", 16)
    recorder.emit("step_plan", step_id=11)
    recorder.stop(reason="duration")
    assert recorder.capturing and not recorder.accepting_new_events
    manager.ensure_group_blocks("live", 32)
    manager.ensure_group_blocks("post-stop", 16)
    manager.release_all_group_requests("post-stop")
    assert recorder.request_fields("post-stop")["request_uid"] is None
    assert not recorder.emit("step_outcome", step_id=12)
    assert recorder.emit(
        "step_outcome",
        step_id=11,
        prepared_work={"status": "observed", "valid_rows": 1},
    )
    assert not recorder.emit("step_outcome", step_id=11)
    recorder.terminal("live", "finished_length")
    assert not recorder.capturing
    assert recorder.close()
    status = json.loads(recorder.sink.path.with_suffix(".manifest.json").read_text())
    assert status["open_request_count"] == 0
    assert status["runtime_coverage"]["verdict"] == "complete"


@pytest.mark.parametrize(
    "limits",
    [
        {"max_seconds": threading.TIMEOUT_MAX + 1},
        {"drain_timeout": threading.TIMEOUT_MAX + 1},
        {"max_seconds": float("inf")},
        {"drain_timeout": float("nan")},
    ],
)
def test_timer_limits_are_validated_against_platform_max(limits):
    with pytest.raises(ValueError):
        DplbDfxConfig(**limits)


def test_coverage_compares_planned_and_observed_step_id_sets(tmp_path):
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("sets")
    recorder.emit("step_plan", step_id=11)
    recorder.emit("step_plan", step_id=12)
    recorder.emit("step_plan", step_id=12)
    recorder.emit("step_outcome", step_id=11, prepared_work={"status": "observed"})
    recorder.emit("step_outcome", step_id=11, prepared_work={"status": "observed"})
    recorder.stop(reason="requested")
    assert recorder.close()
    coverage = manifest(recorder)["runtime_coverage"]
    assert coverage["planned_step_ids"] == [11, 12]
    assert coverage["observed_step_ids"] == [11]
    assert coverage["missing_step_ids"] == [12]
    assert coverage["verdict"] == "partial"


def test_stale_drain_timer_cannot_seal_a_new_capture(tmp_path, monkeypatch):
    monkeypatch.setattr("pypto_serving.observability.dplb_dfx.threading.Timer.start", lambda _: None)
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("first")
    recorder.request_fields("live")
    recorder.stop(reason="requested")
    assert recorder._draining and recorder._drain_timer is not None
    stale = recorder._drain_timer
    recorder.terminal("live", "done")
    assert recorder.sink.done.wait(2)
    assert recorder.ready_for_capture
    assert recorder.start("second")
    stale.function(*stale.args, **stale.kwargs)
    assert recorder.capturing and recorder.capture_id == "second"
    assert recorder.close()


def test_writer_thread_serializes_events_and_reports_serialization_loss(tmp_path, monkeypatch):
    original = json.dumps
    threads = []

    def spy(*args, **kwargs):
        threads.append(threading.current_thread().name)
        return original(*args, **kwargs)

    monkeypatch.setattr(dplb_dfx.json, "dumps", spy)
    recorder = DplbDfxRecorder(DplbDfxConfig(level="load"), tmp_path)
    assert recorder.start("serialize")
    assert recorder.emit("bad_event", value=object())
    assert recorder.close()
    status = manifest(recorder)
    assert threads and set(threads) == {"dplb-dfx-writer"}
    assert status["dropped"]["serialization"] == 1
    assert status["attempted"]["bad_event"] == 1
    assert status["written"].get("bad_event", 0) == 0
    assert not status["complete"]


def test_writer_reserves_queue_bytes_before_background_serialization(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = json.dumps

    def blocked(value, *args, **kwargs):
        entered.set()
        assert release.wait(2)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(dplb_dfx.json, "dumps", blocked)
    sink = dplb_dfx._Sink(
        tmp_path / "events.jsonl",
        DplbDfxConfig(level="load", queue_bytes=1024, max_event_bytes=1024),
        {},
    )
    assert sink.put({"event": "first", "payload": "x"})
    assert entered.wait(2)
    assert not sink.put({"event": "second", "payload": "x"})
    release.set()
    assert sink.close()
    assert sink.dropped["queue_bytes"] == 1


def test_source_metadata_does_not_require_git(monkeypatch):
    monkeypatch.setattr(
        dplb_dfx, "package_version", Mock(side_effect=dplb_dfx.PackageNotFoundError("missing"))
    )
    dplb_dfx._source_info.cache_clear()
    try:
        info = dplb_dfx._source_info()
        assert info["package"] == "pypto-serving"
        assert info["package_version"] == "unknown"
        assert "revision" not in info and "dirty" not in info
    finally:
        dplb_dfx._source_info.cache_clear()
