# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime output ordering and maintenance publication failure boundaries."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from pypto_serving.config.types import EplbConfig
from pypto_serving.model.common.eplb.controller import EplbController
from pypto_serving.model.common.eplb import controller as controller_module
from pypto_serving.model.common.eplb.policy import balance_layer, plan_rebalance
from pypto_serving.model.common.eplb.runtime import EplbRuntime
from pypto_serving.model.common.eplb.state import Placement
from pypto_serving.model.common.eplb.transfer import ExpertBankLayout


def runtime_fixture():
    base = Placement.initial(layers=1, logical_experts=8, ranks=4, redundant_experts=4)
    config = EplbConfig(enabled=True, num_redundant_experts=4, window_size=2, step_interval=2,
                        max_migration_bytes=100_000)
    runtime = EplbRuntime(base, config)
    layout = ExpertBankLayout(4, 1, 3, (1,) * 6, (1, 4, 1, 4, 1, 4))
    runtime.controller = EplbController(base, config, expert_bytes=layout.expert_bytes)
    runtime.bank_layout = SimpleNamespace(layer_views=lambda *_: tuple(range(6)), controls=layout.controls,
                                          expert_bytes=layout.expert_bytes)
    return runtime, layout


def test_transfer_run_config_matches_ep16_receive_window():
    runtime, _ = runtime_fixture()
    config = runtime.run_config
    assert config.ring_heap == [1 << 29, 1 << 29, 1 << 29, 1 << 32]
    assert config.ring_task_window == 1 << 17
    assert config.ring_dep_pool == 1 << 17


def test_reclaim_order_follows_submission_and_copies_before_slot_reuse():
    runtime, _ = runtime_fixture()
    recorded = []
    original = runtime.controller.record

    def record(sample):
        recorded.append(sample)
        return original(sample)

    runtime.controller.record = record
    outputs = [torch.zeros((4, 1, 16), dtype=torch.int32) for _ in range(2)]
    outputs[0][:, :, :3] = 2
    outputs[1][:, :, :3] = 3
    controls = [torch.empty((4, 2), dtype=torch.int32) for _ in range(2)]
    first, second = [runtime.begin("decode", output, control)
                     for output, control in zip(outputs, controls)]
    with pytest.raises(RuntimeError, match="every submitted output"):
        runtime.assert_quiescent()
    runtime.complete(second)
    assert not recorded
    outputs[1].zero_()
    runtime.complete(first)
    outputs[0].fill_(-1)
    runtime.complete(first)
    assert [sample.dispatch_id for sample in recorded] == [1, 2]
    assert [int(sample.logical_counts().sum()) for sample in recorded] == [24, 36]
    runtime.assert_quiescent()
    assert controls[0][:, 0].tolist() == [1] * 4
    assert controls[1][:, 0].tolist() == [2] * 4


def test_failed_and_unrecorded_dispatches_do_not_stall_the_ordered_window():
    runtime, _ = runtime_fixture()
    output = torch.zeros((4, 1, 16), dtype=torch.int32)
    control = torch.empty((4, 2), dtype=torch.int32)
    first = runtime.begin("decode", output, control)
    second = runtime.begin("decode", output, control, record=False)
    third = runtime.begin("prefill", output, control)
    runtime.complete(third)
    runtime.complete(first, success=False)
    runtime.complete(second)
    runtime.assert_quiescent()
    assert runtime.take_ready_plan() is None


@pytest.mark.parametrize("trace", [False, True])
def test_window_capture_preserves_success_order_across_failure_and_slot_reuse(trace, caplog):
    runtime, layout = runtime_fixture()
    runtime.config = replace(runtime.config, step_interval=5, window_size=2)
    runtime.controller = EplbController(runtime.placement, runtime.config, expert_bytes=layout.expert_bytes)
    caplog.set_level("DEBUG" if trace else "WARNING", logger=controller_module.__name__)

    def begin():
        output = torch.full((4, 1, 16), -1, dtype=torch.int32)
        control = torch.empty((4, 2), dtype=torch.int32)
        context = runtime.begin("decode", output, control)
        assert context.sample_selected
        assert control[:, 1].tolist() == [int(context.record_enabled)] * 4
        if context.record_enabled:
            output.fill_(context.dispatch_id)
        return context

    batch = [begin() for _ in range(5)]
    assert [c.record_enabled for c in batch] == ([True] * 5 if trace else [False] * 3 + [True] * 2)
    for context in reversed(batch):
        runtime.complete(context, success=context.dispatch_id != 1)
        context.output.fill_(-1)
    assert not runtime.controller.has_ready_history()
    final = begin()
    assert final.record_enabled
    runtime.complete(final)
    runtime.complete(final)
    expected = np.stack([runtime.placement.replica_count * dispatch for dispatch in (5, 6)])
    np.testing.assert_array_equal(runtime.controller._ready_history, expected)

    for dispatch in range(7, 12):
        context = begin()
        assert context.record_enabled == (trace or dispatch >= 10)
        runtime.complete(context)
    expected = np.stack([runtime.placement.replica_count * dispatch for dispatch in (10, 11)])
    np.testing.assert_array_equal(runtime.controller._ready_history, expected)
    runtime.assert_quiescent()


def test_runner_binds_resident_output_only_for_skipped_dispatches(monkeypatch):
    from threading import Lock
    from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin
    from pypto_serving.model.deepseek_dspark.npu_runner import DSparkModelRunner

    runtime, _ = runtime_fixture()
    runtime.unrecorded_output = object()
    runner = DSparkModelRunner.__new__(DSparkModelRunner)
    runner._eplb = runtime
    runner.runtime_extension = None
    runner._compiled = SimpleNamespace(prefill=object(), decode=object())
    runner._l3_run_config = SimpleNamespace(enable_chip_swimlane=False)
    runner._eplb_pending = {}
    runner._eplb_pending_lock = Lock()
    host = torch.full((4, 1, 16), -1, dtype=torch.int32)
    control = torch.empty((4, 2), dtype=torch.int32)
    outputs = []

    def submit(_runner, spec, output, control, *, config, invocation=None):
        outputs.append(output)
        if output is host:
            host.fill_(int(control[0, 0]))
        return object()

    monkeypatch.setattr(L3DispatchMixin, "_submit_l3", submit)
    samples = []
    monkeypatch.setattr(runtime.controller, "record", samples.append)
    for spec in (runner._compiled.decode, runner._compiled.prefill, runner._compiled.decode):
        dispatch = runner._submit_l3(spec, host, control)
        runner._consume_eplb_dispatch(dispatch)
    assert outputs[0] is host and outputs[1] is runtime.unrecorded_output and outputs[2] is host
    assert [s.dispatch_id for s in samples] == [1, 3]
    assert [s.local_counts[0, 0, 0] for s in samples] == [1, 3]


def test_sample_stride_marks_only_selected_dispatches_for_collection():
    runtime, _ = runtime_fixture()
    runtime.config = replace(runtime.config, sample_stride=2)
    output = torch.zeros((4, 1, 16), dtype=torch.int32)
    first_control = torch.empty((4, 2), dtype=torch.int32)
    second_control = torch.empty((4, 2), dtype=torch.int32)
    first = runtime.begin("decode", output, first_control)
    second = runtime.begin("decode", output, second_control)
    assert not first.record_enabled
    assert second.record_enabled
    assert first_control[:, 1].tolist() == [0] * 4
    assert second_control[:, 1].tolist() == [1] * 4
    runtime.complete(first)
    runtime.complete(second)


def test_sample_stride_counts_only_selected_phase_dispatches():
    runtime, _ = runtime_fixture()
    runtime.config = replace(runtime.config, sample_stride=2)
    output = torch.zeros((4, 1, 16), dtype=torch.int32)
    selected = []
    for phase, record in (("decode", True), ("prefill", True), ("decode", False), ("decode", True)):
        control = torch.empty((4, 2), dtype=torch.int32)
        context = runtime.begin(phase, output, control, record=record)
        if context.record_enabled:
            selected.append(context.dispatch_id)
        runtime.complete(context)
    assert selected == [4]
    runtime.assert_quiescent()


def test_step_timing_keeps_frozen_dispatches_and_excludes_other_phases(monkeypatch, caplog):
    from pypto_serving.model.common.eplb import runtime as runtime_module

    monkeypatch.setenv("PYPTO_SERVING_EPLB_TRACE_STEPS", "1")
    runtime, _ = runtime_fixture()
    runtime.config = replace(runtime.config, max_rebalances=1)
    runtime._commits = 1
    now = 5.0
    monkeypatch.setattr(runtime_module, "monotonic", lambda: now)
    caplog.set_level("INFO", logger=runtime_module.__name__)
    output = torch.zeros((4, 1, 16), dtype=torch.int32)
    control = torch.empty((4, 2), dtype=torch.int32)
    for phase, record in (("decode", True), ("prefill", True), ("decode", False)):
        context = runtime.begin(phase, output, control, record=record)
        now += 0.125
        runtime.complete(context)
    messages = [r.getMessage() for r in caplog.records if "[eplb] reclaim" in r.getMessage()]
    assert len(messages) == 3
    assert all("record=0 success=1" in m and "submit_to_reclaim_ms=125.000 reclaim_ms=0.000" in m
               for m in messages)
    assert ["eligible=1" in m for m in messages] == [True, False, False]


def test_corrupt_statistics_stop_future_dispatch_and_maintenance():
    runtime, _ = runtime_fixture()
    output = torch.zeros((4, 1, 16), dtype=torch.int32)
    control = torch.empty((4, 2), dtype=torch.int32)
    context = runtime.begin("decode", output, control)
    output[0, 0, 0] = -1
    with pytest.raises(ValueError, match="physical load sample"):
        runtime.complete(context)
    for operation in (runtime.take_ready_plan, runtime.assert_quiescent,
                      lambda: runtime.begin("decode", output, control)):
        with pytest.raises(RuntimeError, match="stopped"):
            operation()
    with pytest.raises(RuntimeError, match="fatal"):
        runtime.controller.current()


def ready_window(runtime):
    output = torch.zeros((4, 1, 16), dtype=torch.int32)
    mapping = runtime.placement.physical_to_logical[0].reshape(4, 3)
    for rank in range(4):
        for slot in range(3):
            output[rank, 0, slot] = 100 if mapping[rank, slot] == 0 else 80 if mapping[rank, slot] == 1 else 1
    control = torch.empty((4, 2), dtype=torch.int32)
    for _ in range(2):
        runtime.complete(runtime.begin("decode", output, control))
    assert runtime.controller.has_ready_history()
    return output, control


def test_planning_time_excludes_transfer_and_table_preparation(monkeypatch, caplog):
    runtime, _ = runtime_fixture()
    ready_window(runtime)
    clock = iter((0.0, 0.25, 1.0))
    monkeypatch.setattr("pypto_serving.model.common.eplb.runtime.perf_counter", clock.__next__)
    with caplog.at_level("INFO"):
        plan, planning_ms = runtime._plan()
    assert plan is not None and planning_ms == 250
    assert "prepare_ms=750.000" in caplog.text


def test_cpu_planning_never_blocks_dispatch_or_reclaim_and_keeps_one_job(monkeypatch):
    runtime, _ = runtime_fixture()
    output, control = ready_window(runtime)
    entered, release = Event(), Event()
    calls = []
    original = controller_module.plan_rebalance

    def blocked(*args, **kwargs):
        calls.append(args[0])
        entered.set()
        assert release.wait(3)
        return original(*args, **kwargs)

    monkeypatch.setattr(controller_module, "plan_rebalance", blocked)
    try:
        assert runtime.take_ready_plan() is None
        assert entered.wait(3)
        for _ in range(2):
            runtime.complete(runtime.begin("decode", output, control))
            assert runtime.take_ready_plan() is None
        assert len(calls) == 1
        runtime.assert_quiescent()
        release.set()
        runtime._planning.result(timeout=3)
        plan = runtime.take_ready_plan()
        assert plan is not None and plan.base_generation == 0
        assert runtime.controller.has_ready_history()
    finally:
        release.set()
        runtime.close()


def test_async_planner_discards_a_candidate_after_an_intervening_commit():
    runtime, _ = runtime_fixture()
    ready_window(runtime)
    try:
        candidate = runtime.take_ready_plan()
        if candidate is None:
            candidate, _ = runtime._planning.result(timeout=3)
        assert candidate is not None
        runtime.controller.committed(candidate)
        runtime.placement = candidate.target
        assert runtime.take_ready_plan() is None
        assert runtime.placement.generation == 1
        runtime.check_healthy()
    finally:
        runtime.close()


def test_async_planner_failure_stops_future_submissions(monkeypatch):
    runtime, _ = runtime_fixture()
    output, control = ready_window(runtime)
    entered, release = Event(), Event()

    def fail(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        raise ValueError("invalid planning history")

    monkeypatch.setattr(controller_module, "plan_rebalance", fail)
    try:
        assert runtime.take_ready_plan() is None
        assert entered.wait(3)
        release.set()
        with pytest.raises(ValueError, match="invalid planning history"):
            runtime._planning.result(timeout=3)
        with pytest.raises(ValueError, match="invalid planning history"):
            runtime.take_ready_plan()
        with pytest.raises(RuntimeError, match="stopped"):
            runtime.begin("decode", output, control)
    finally:
        release.set()
        runtime.close()


@pytest.mark.parametrize("failure", [None, "transfer", "upload"])
def test_maintenance_publishes_only_after_all_rank_table_uploads(failure, kernel_signature):
    from dataclasses import replace
    runtime, layout = runtime_fixture()
    runtime.config = replace(runtime.config, max_rebalances=1)
    history = np.full((2, 1, 8), 10)
    history[:, :, 0] = 100
    history[:, :, 1] = 80
    plan = plan_rebalance(runtime.placement, history, runtime.config, expert_bytes=layout.expert_bytes)
    assert plan is not None
    runtime.tables = {
        name: SimpleNamespace(shards=[SimpleNamespace(data_ptr=100 + rank) for rank in range(4)])
        for name in ("eplb_mapping", "eplb_replicas")
    }
    banks = ("w1", "w1_scale", "w3", "w3_scale", "w2", "w2_scale")
    names = kernel_signature((*banks, "routes", "installs", "epoch"), inout=banks, scalars=("epoch",))
    transfer = SimpleNamespace(compiled=object(), param_names=names)
    events = []

    class Worker:
        def run(self, program, *args, **kwargs):
            assert program is transfer.compiled
            expected = dict(zip(banks, range(6)))
            expected.update(routes=runtime._routes, installs=runtime._installs, epoch=1)
            assert args == tuple(expected[name] for name in names)
            events.append("install")
            if failure == "transfer":
                raise RuntimeError("uncertain partial installation")

        def copy_to(self, *args, **kwargs):
            events.append("upload")
            assert runtime.placement.generation == 0
            if failure == "upload":
                raise RuntimeError("rank table upload failed")

    if failure is None:
        runtime.apply(Worker(), {}, transfer, plan)
        assert runtime.placement is plan.target
        assert events == ["install"] + ["upload"] * 8
        assert runtime.controller.current().generation == 1
        control = torch.ones((4, 2), dtype=torch.int32)
        context = runtime.begin("decode", torch.zeros((4, 1, 16), dtype=torch.int32), control)
        runtime.complete(context)
        assert not control[:, 1].any() and runtime.take_ready_plan() is None
    else:
        with pytest.raises(RuntimeError):
            runtime.apply(Worker(), {}, transfer, plan)
        assert runtime.placement.generation == 0
        with pytest.raises(RuntimeError, match="stopped"):
            runtime.take_ready_plan()
        with pytest.raises(RuntimeError, match="fatal"):
            runtime.controller.current()


def test_apply_preserves_epoch_when_transfer_signature_is_rejected():
    runtime, layout = runtime_fixture()
    history = np.full((2, 1, 8), 10)
    history[:, :, 0] = 100
    history[:, :, 1] = 80
    plan = plan_rebalance(runtime.placement, history, runtime.config, expert_bytes=layout.expert_bytes)
    assert plan is not None and plan.layers
    transfer = SimpleNamespace(compiled=object(), param_names=("invalid_param",))
    worker = Mock()
    runtime._epoch = 7

    with pytest.raises(ValueError, match="L3 signature mismatch"):
        runtime.apply(worker, {}, transfer, plan)

    assert runtime._epoch == 7
    worker.run.assert_not_called()


@pytest.mark.parametrize("role,phase", [("prefill", "prefill"), ("decode", "decode")])
def test_runtime_preflight_preserves_role_and_only_collects_the_selected_phase(monkeypatch, role, phase):
    base = Placement.initial(layers=1, logical_experts=8, ranks=4, redundant_experts=4)
    config = EplbConfig(enabled=True, num_redundant_experts=4, window_size=1, step_interval=1,
                        max_migration_bytes=100_000)
    runtime = EplbRuntime(base, config, execution_role=role)
    layout = SimpleNamespace(expert_bytes=100, receive_bytes_per_rank=100, layer_views=lambda *_: ())
    monkeypatch.setattr(ExpertBankLayout, "inspect", lambda *_: layout)
    worker = SimpleNamespace(alloc_stacked_tensor=lambda value: value, run=lambda *_args, **_kwargs: None)
    runtime.prepare(worker, {}, SimpleNamespace(compiled=object()))
    assert runtime.controller.phase == phase
    output = torch.zeros((4, 1, 16), dtype=torch.int32)
    control = torch.zeros((4, 2), dtype=torch.int32)
    other = "decode" if phase == "prefill" else "prefill"
    output.fill_(-1)  # Unselected phases need not write statistics.
    runtime.complete(runtime.begin(other, output, control))
    assert not runtime.controller.has_ready_history() and not control[:, 1].any()
    output.zero_()
    runtime.complete(runtime.begin(phase, output, control))
    assert runtime.controller.has_ready_history() and control[:, 1].all()
    runtime.close()


def test_runtime_does_not_run_zero_migration_transfer_during_startup(monkeypatch):
    base = Placement.initial(layers=1, logical_experts=8, ranks=4, redundant_experts=4)
    config = EplbConfig(enabled=True, num_redundant_experts=4, window_size=1, step_interval=1,
                        max_migration_bytes=100_000)
    runtime = EplbRuntime(base, config, execution_role="decode")
    layout = SimpleNamespace(expert_bytes=100, receive_bytes_per_rank=100, layer_views=lambda *_: ())
    monkeypatch.setattr(ExpertBankLayout, "inspect", lambda *_: layout)
    calls = []
    worker = SimpleNamespace(alloc_stacked_tensor=lambda value: value,
                             run=lambda *_args, **_kwargs: calls.append("transfer"))
    runtime.prepare(worker, {}, SimpleNamespace(compiled=object()))
    assert calls == []
    # The first real migration publishes one increment per peer on retained
    # windows, so the per-call epoch starts at zero.
    assert runtime._epoch == 0
    assert runtime.controller is not None
    runtime.close()


def test_plan_age_cooldown_and_measured_pause_gate_a_deferred_candidate(monkeypatch):
    from dataclasses import replace
    from pypto_serving.model.common.eplb import runtime as runtime_module

    runtime, _ = runtime_fixture()
    ready_window(runtime)
    plan = runtime.controller.take_ready_plan()
    assert plan is not None
    now = plan.sampled_at + 1
    monkeypatch.setattr(runtime_module, "monotonic", lambda: now)
    runtime.defer(plan)
    assert runtime.take_ready_plan() is None
    now += .2
    assert runtime.take_ready_plan() is plan
    runtime.defer(replace(plan, sampled_at=now - runtime.config.max_sample_age_seconds - 1))
    now += .2
    assert runtime.take_ready_plan() is None
    runtime._last_commit = now
    runtime.defer(plan)
    now += .2
    assert runtime.take_ready_plan() is None
    now += runtime.config.cooldown_seconds
    runtime._dispatch_seconds = .001
    runtime.record_pause(plan, 100)
    assert runtime.take_ready_plan() is None
    runtime._dispatch_seconds = 100
    runtime.defer(plan)
    now += .2
    assert runtime.take_ready_plan() is plan


@pytest.mark.parametrize("gap_limit", [None, 127, 128])
def test_incremental_uploads_reproduce_both_full_tables_on_every_rank(monkeypatch, gap_limit):
    import ctypes
    from pypto_serving.model.common.eplb import runtime as runtime_module
    from pypto_serving.model.common.eplb.plan import layer_move_plan, RebalancePlan

    if gap_limit is not None:
        monkeypatch.setattr(runtime_module, "_MAX_TABLE_UPLOAD_GAP_BYTES", gap_limit)
    base = Placement.initial(layers=6, logical_experts=8, ranks=4, redundant_experts=4)
    config = EplbConfig(enabled=True, first_rebalance_layers=4, max_migration_bytes=100_000)
    runtime = EplbRuntime(base, config)
    layout = ExpertBankLayout(4, 6, 3, (1,) * 6, (1, 4, 1, 4, 1, 4))
    runtime.controller = EplbController(base, config, expert_bytes=layout.expert_bytes)
    runtime.bank_layout = SimpleNamespace(controls=layout.controls, expert_bytes=layout.expert_bytes,
                                          layer_views=lambda *_: tuple(range(6)))
    mapping = base.physical_to_logical.copy()
    for layer in (1, 2, 4):
        mapping[layer] = np.roll(mapping[layer], 3)
    mapping[4] = balance_layer(np.array([[60, 35, 20, 10, 8, 1, 1, 1]]), mapping[4], ranks=4)
    target = Placement.from_map(mapping, logical_experts=8, ranks=4, generation=1)
    moves = tuple(layer_move_plan(base, target, i, expert_bytes=layout.expert_bytes) for i in (4, 2, 1))
    plan = RebalancePlan(0, target, moves, .1)
    host = runtime._host_tables(base)
    names = ("eplb_mapping", "eplb_replicas")
    runtime.tables = {name: SimpleNamespace(shards=[SimpleNamespace(data_ptr=t.data_ptr()) for t in table])
                      for name, table in zip(names, host)}
    writes = []

    def upload(dst, src, size, *, dst_offset, worker_id):
        assert runtime.placement is base
        writes.append((worker_id, dst_offset, size))
        ctypes.memmove(dst + dst_offset, src, size)

    worker = SimpleNamespace(run=lambda *_a, **_k: None, copy_to=upload)
    runtime.apply(worker, {}, SimpleNamespace(compiled=object()), plan)
    for actual, expected in zip(host, runtime._host_tables(target)):
        assert torch.equal(actual, expected)
    row = base.logical_experts * base.ranks * 4
    replica_row = base.logical_experts * 4
    mapping_regions = [(row, 4 * row)]
    if gap_limit is not None and gap_limit < row:
        mapping_regions = [(row, 2 * row), (4 * row, row)]
    for rank in range(4):
        assert [(offset, size) for worker_id, offset, size in writes if worker_id == rank] == [
            *mapping_regions, (4 * replica_row, replica_row)]


def test_table_upload_failure_joins_other_ranks_before_returning():
    from concurrent.futures import ThreadPoolExecutor

    base = Placement.initial(layers=1, logical_experts=16, ranks=8)
    runtime = EplbRuntime(base, EplbConfig(enabled=True, max_migration_bytes=100_000))
    shards = [SimpleNamespace(data_ptr=rank) for rank in range(8)]
    runtime.tables = {name: SimpleNamespace(shards=shards) for name in ("eplb_mapping", "eplb_replicas")}
    payload = torch.zeros(1, dtype=torch.int32)
    uploads = (("eplb_mapping", 0, payload), ("eplb_replicas", 4, payload))
    active, failed, release, finished = Event(), Event(), Event(), Event()

    def upload(dst, src, size, *, dst_offset, worker_id):
        assert dst_offset == 0
        if worker_id == 0:
            assert active.wait(5)
            failed.set()
            raise RuntimeError("rank zero upload failed")
        if worker_id == 1:
            active.set()
            assert release.wait(5)
            finished.set()

    with ThreadPoolExecutor(max_workers=1) as caller:
        operation = caller.submit(runtime._upload_tables, SimpleNamespace(copy_to=upload), uploads)
        try:
            assert failed.wait(5)
            assert not operation.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="rank zero upload failed"):
            operation.result(timeout=5)
    assert finished.is_set()


def test_workspace_reserve_counts_only_when_migrations_are_enabled():
    base = Placement.initial(layers=1, logical_experts=8, ranks=4, redundant_experts=4)
    config = EplbConfig(enabled=True, num_redundant_experts=4, window_size=2, step_interval=2,
                        max_migration_bytes=100_000, maintenance_workspace_bytes=3 << 30)
    assert EplbRuntime(base, config).workspace_reserve_bytes == 3 << 30
    # Disabling EPLB means no migration program, so no workspace is reserved.
    disabled = EplbConfig(enabled=False, maintenance_workspace_bytes=3 << 30)
    assert EplbRuntime(base, disabled).workspace_reserve_bytes == 0


def test_maintenance_rate_limit_is_a_hard_per_minute_ceiling(monkeypatch):
    from pypto_serving.model.common.eplb import runtime as runtime_module

    runtime, _ = runtime_fixture()
    runtime.config = replace(runtime.config, max_maintenances_per_minute=2, cooldown_seconds=0)
    now = 1000.0
    monkeypatch.setattr(runtime_module, "monotonic", lambda: now)
    runtime._commit_times.extend([now - 5.0, now - 1.0])
    assert runtime._maintenance_rate_allows(now) is False
    assert runtime.take_ready_plan() is None
    # Only commits inside the trailing minute count against the ceiling.
    runtime._commit_times.clear()
    runtime._commit_times.extend([now - 90.0, now - 80.0])
    assert runtime._maintenance_rate_allows(now) is True
    # Zero disables the ceiling.
    runtime.config = replace(runtime.config, max_maintenances_per_minute=0)
    runtime._commit_times.extend([now - 1.0] * 50)
    assert runtime._maintenance_rate_allows(now) is True


def test_layer_cooldown_blocks_repeating_the_same_layer(monkeypatch):
    runtime, _ = runtime_fixture()
    ready_window(runtime)
    plan = runtime.controller.take_ready_plan()
    assert plan is not None and [move.layer_id for move in plan.layers] == [0]
    runtime.controller.committed(plan)
    captured = {}
    original = controller_module.plan_rebalance

    def spy(base, history, config, **kwargs):
        captured.update(kwargs)
        return original(base, history, config, **kwargs)

    monkeypatch.setattr(controller_module, "plan_rebalance", spy)
    ready_window(runtime)
    runtime.controller.take_ready_plan()
    assert captured["blocked_layers"] == frozenset({0})
    # The only layer is blocked, so the planner cannot propose it again.
    captured.clear()
    runtime.controller.config = replace(runtime.controller.config, layer_cooldown_rebalances=0)
    ready_window(runtime)
    runtime.controller.take_ready_plan()
    assert captured["blocked_layers"] == frozenset()
