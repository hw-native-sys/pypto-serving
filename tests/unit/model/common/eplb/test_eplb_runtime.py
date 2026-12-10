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
from pypto_serving.model.common.eplb.policy import plan_rebalance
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


def test_static_placement_prepares_without_transfer_or_maintenance_storage(monkeypatch):
    from pypto_serving.model.common.eplb import runtime as runtime_module

    mapping = [[3, 2, 5, 4, 7, 6, 1, 0]]
    placement = Placement.from_map(mapping, logical_experts=8, ranks=4)
    config = EplbConfig(enabled=True, static_placement="placement.json", load_collection_phase="prefill")
    allocate = Mock(side_effect=AssertionError("Static placement allocated migration controls"))
    monkeypatch.setattr(runtime_module, "shared_empty", allocate)
    layout = SimpleNamespace(expert_bytes=24, receive_bytes_per_rank=0)
    monkeypatch.setattr(ExpertBankLayout, "inspect", lambda *_args: layout)
    worker = SimpleNamespace(alloc_stacked_tensor=lambda tensor: tensor.clone())
    runtime = EplbRuntime(placement, config)
    runtime.prepare(worker, {}, None)
    assert runtime.inherited_tensors() == []
    assert runtime.workspace_reserve_bytes == 0
    table = runtime.tables["eplb_mapping"]
    for logical in range(8):
        physical = mapping[0].index(logical)
        assert table[:, logical, 0].tolist() == [physical] * 4
    record = Mock(side_effect=AssertionError("Static placement collected runtime load"))
    monkeypatch.setattr(runtime.controller, "record", record)
    output = torch.full((4, 1, 16), -1, dtype=torch.int32)
    controls = [torch.empty((4, 2), dtype=torch.int32) for _ in range(2)]
    contexts = [runtime.begin("prefill", output, control) for control in controls]
    assert all(not context.record_enabled for context in contexts)
    assert all(control[:, 1].tolist() == [0] * 4 for control in controls)
    runtime.complete(contexts[1])
    runtime.complete(contexts[0])
    runtime.assert_quiescent()
    assert runtime.take_ready_plan() is None
    assert runtime._planner is None
    with pytest.raises(RuntimeError, match="Static EPLB"):
        runtime.validate(None)
    runtime.close()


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
    names = kernel_signature((*banks, "sources", "changed", "epoch0"), inout=banks, scalars=("epoch0",))
    transfer = SimpleNamespace(compiled=object(), param_names=names)
    events = []

    class Worker:
        def run(self, program, *args, **kwargs):
            assert program is transfer.compiled
            expected = dict(zip(banks, range(6)))
            expected.update(sources=runtime._sources, changed=runtime._changed, epoch0=1)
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
