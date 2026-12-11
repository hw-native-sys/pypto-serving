# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""EPLB layout, planning, weight placement and window ownership invariants."""

from __future__ import annotations

from dataclasses import replace
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pypto_serving.config.types import EplbConfig
from pypto_serving.model.common.eplb.controller import EplbController
from pypto_serving.model.common.eplb.plan import RebalancePlan, layer_move_plan, validate_plan
from pypto_serving.model.common.eplb.policy import _retain_rank_slots, balance_layer, objective, plan_rebalance
from pypto_serving.model.common.eplb.state import LoadSample, Placement
from pypto_serving.model.common.eplb.transfer import EXPERT_TENSORS, ExpertBankLayout
from pypto_serving.model.deepseek_dspark.weight_spec import dspark_expert_parallel


def enabled(**kwargs):
    options = dict(enabled=True, window_size=2, step_interval=2, max_migration_bytes=100_000)
    return EplbConfig(**{**options, **kwargs})


@pytest.mark.parametrize("kwargs", [
    {"window_size": True}, {"step_interval": 0}, {"sample_stride": 0}, {"window_size": 3},
    {"num_redundant_experts": -1}, {"max_migration_bytes": 0},
    {"max_migration_bytes": 1.5}, {"min_relative_gain": float("nan")},
    {"min_relative_gain": float("inf")}, {"min_relative_gain": True},
    {"min_relative_gain": 1}, {"load_collection_phase": "both"},
    {"balance_drafter": True}, {"transfer_backend": "host_staged"}, {"policy": "unknown"},
    {"maintenance_workspace_bytes": -1}, {"max_maintenances_per_minute": -1},
    {"first_rebalance_layers": -1},
    {"max_layers_per_rebalance": 0}, {"max_layers_per_rebalance": False},
    {"max_layers_per_rebalance": 1.5},
    {"maintenance_workspace_bytes": True}, {"max_maintenances_per_minute": 1.5},
    {"layer_cooldown_rebalances": -1}, {"layer_cooldown_rebalances": True},
    {"layer_cooldown_rebalances": 1.5},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        enabled(**kwargs)


def test_role_and_topology_contract():
    config = enabled(num_redundant_experts=16)
    assert config.phase_for_role("mixed") == "decode"
    assert config.phase_for_role("prefill") == "prefill"
    assert config.validate_topology(logical_experts=256, ranks=16, tp_size=4, execution_role="mixed") == 17
    assert config.validate_topology(logical_experts=256, ranks=16, tp_size=4, execution_role="decode") == 17
    with pytest.raises(ValueError, match="TP4"):
        config.validate_topology(logical_experts=256, ranks=16, tp_size=1, execution_role="mixed")
    with pytest.raises(ValueError, match="conflicts"):
        enabled(load_collection_phase="decode").phase_for_role("prefill")
    with pytest.raises(ValueError, match="capacity"):
        enabled(num_redundant_experts=1).validate_topology(
            logical_experts=256, ranks=16, tp_size=4, execution_role="mixed")


def test_default_rebalance_covers_all_layers():
    config = enabled()
    assert config.max_layers_per_rebalance is None
    base = Placement.initial(layers=3, logical_experts=8, ranks=4, redundant_experts=4)
    loads = np.full((2, 3, 8), 10.0)
    loads[:, :, 0] = 100.0
    plan = plan_rebalance(base, loads, config, expert_bytes=100)
    assert plan is not None and len(plan.layers) == 3


def test_layer_cooldown_expires_after_an_all_layer_commit(monkeypatch):
    from pypto_serving.model.common.eplb import controller as controller_module

    base = Placement.initial(layers=2, logical_experts=8, ranks=4, redundant_experts=4)
    config = enabled(num_redundant_experts=4, max_migration_bytes=10**12, min_relative_gain=0,
                     layer_cooldown_rebalances=2)
    controller = EplbController(base, config, expert_bytes=100)
    blocked = []
    original = controller_module.plan_rebalance

    def spy(plan_base, history, plan_config, **kwargs):
        blocked.append(kwargs["blocked_layers"])
        return original(plan_base, history, plan_config, **kwargs)

    monkeypatch.setattr(controller_module, "plan_rebalance", spy)

    def opportunity(hot_expert):
        # Stand in for a filled window; take_ready_plan only reads these two fields.
        loads = np.full((2, 2, 8), 10.0)
        loads[:, :, hot_expert] = 100.0
        controller._ready_history = loads
        controller._ready_at = monotonic()
        return controller.take_ready_plan()

    plan = opportunity(0)
    assert plan is not None and len(plan.layers) == 2
    controller.committed(plan)
    # Every layer moved, so no further commit can advance the cooldown by itself.
    assert opportunity(1) is None and blocked[-1] == frozenset({0, 1})
    assert opportunity(1) is None and blocked[-1] == frozenset({0, 1})
    # Two opportunities later the cooldown has aged out and planning resumes.
    assert opportunity(1) is not None and blocked[-1] == frozenset()


def test_balanced_layers_skip_search_when_the_gain_bound_cannot_pass(monkeypatch):
    from pypto_serving.model.common.eplb import policy

    base = Placement.initial(layers=43, logical_experts=256, ranks=8)
    history = np.full((2, 43, 256), 8, dtype=np.float64)

    def unexpected_search(*args, **kwargs):
        raise AssertionError("balanced layers cannot meet the configured gain threshold")

    monkeypatch.setattr(policy, "balance_layer", unexpected_search)
    assert policy.plan_rebalance(base, history, enabled(min_relative_gain=.05), expert_bytes=100) is None


@pytest.mark.parametrize("ranks,extra", [(8, 0), (8, 8), (16, 0), (16, 16), (16, 256)])
def test_production_layout_covers_every_expert_and_is_immutable(ranks, extra):
    layout = Placement.initial(layers=43, logical_experts=256, ranks=ranks, redundant_experts=extra)
    assert layout.local_slots == (256 + extra) // ranks
    assert np.all(layout.replica_count >= 1)
    assert np.all(layout.replica_count.sum(axis=1) == 256 + extra)
    with pytest.raises(ValueError):
        layout.physical_to_logical.setflags(write=True)
    with pytest.raises(ValueError):
        layout.logical_to_physical[0, 0, 0] = 100


@pytest.mark.parametrize("mapping", [
    [[0, 0, 1, 2]], [[0, 1, 2, 2]], [[0, 1, 2, 4]], [[0.0, 1.0, 2.0, 3.0]],
])
def test_invalid_or_incomplete_layout_rejected(mapping):
    with pytest.raises(ValueError):
        Placement.from_map(mapping, logical_experts=4, ranks=2)


@pytest.mark.parametrize("corruption", ["count", "wrong_expert", "reversed", "tail"])
def test_inverse_tables_reject_corruption_across_layers(corruption):
    base = Placement.initial(layers=3, logical_experts=8, ranks=4, redundant_experts=4)
    inverse = base.logical_to_physical.copy()
    counts = base.replica_count.copy()
    if corruption == "count":
        counts[2, 0] += 1
    elif corruption == "wrong_expert":
        inverse[2, 0, 0] = inverse[2, 1, 0]
    elif corruption == "reversed":
        inverse[2, 0, :2] = inverse[2, 0, :2][::-1]
    else:
        inverse[2, 0, -1] = 0
    with pytest.raises(ValueError):
        replace(base, logical_to_physical=inverse, replica_count=counts)


def test_inverse_locations_keep_physical_order_after_shuffled_multi_layer_placement():
    initial = Placement.initial(layers=3, logical_experts=8, ranks=4, redundant_experts=4)
    mapping = initial.physical_to_logical.reshape(3, 4, 3).copy()
    mapping[1] = mapping[1, ::-1, ::-1]
    mapping[2] = np.roll(mapping[2], 1, axis=0)
    placement = Placement.from_map(mapping.reshape(3, -1), logical_experts=8, ranks=4)
    for layer in range(3):
        for expert in range(8):
            expected = [index for index, logical in enumerate(mapping[layer].reshape(-1)) if logical == expert]
            count = len(expected)
            assert placement.logical_to_physical[layer, expert, :count].tolist() == expected
            assert np.all(placement.logical_to_physical[layer, expert, count:] == -1)


def test_load_sample_uses_rank_major_order_and_owns_its_counts():
    layout = Placement.initial(layers=2, logical_experts=4, ranks=2, redundant_experts=2)
    counts = np.arange(12).reshape(2, 2, 3)
    sample = LoadSample(1, "decode", layout, counts)
    counts[:] = 0
    np.testing.assert_array_equal(sample.logical_counts(), [[8, 1, 8, 7], [14, 4, 14, 10]])
    assert sample.logical_counts().sum() == 66
    with pytest.raises(ValueError):
        LoadSample(2, "decode", layout, -np.ones((2, 2, 3), dtype=int))
    with pytest.raises(ValueError, match="overflow"):
        LoadSample(2, "decode", layout, np.full((2, 2, 3), np.iinfo(np.int64).max))


def test_initial_placement_spreads_redundant_copies_across_ranks():
    layout = Placement.initial(layers=1, logical_experts=256, ranks=16, redundant_experts=16)
    mapping = layout.physical_to_logical[0].reshape(16, 17)
    extras = mapping[:, -1]
    assert len(set(extras.tolist())) == 16
    for expert in extras:
        assert np.count_nonzero(mapping == expert) == 2


@pytest.mark.parametrize("ranks", [2, 8, 16])
def test_single_replica_load_sample_uses_the_submitted_layout_after_rebalance(ranks):
    mapping = np.stack([np.roll(np.arange(32), shift) for shift in (0, 7, 19)])
    layout = Placement.from_map(mapping, logical_experts=32, ranks=ranks, generation=1)
    logical = np.arange(96).reshape(3, 32)
    physical = np.take_along_axis(logical, mapping, axis=1)
    counts = physical.reshape(3, ranks, 32 // ranks).transpose(1, 0, 2)
    sample = LoadSample(1, "decode", layout, counts)
    np.testing.assert_array_equal(sample.logical_counts(), logical)


def test_load_sample_preserves_exact_int64_overflow_boundary():
    layout = Placement.initial(layers=1, logical_experts=4, ranks=2)
    counts = np.zeros((2, 1, 2), dtype=np.int64)
    counts[0, 0, 0] = np.iinfo(np.int64).max
    sample = LoadSample(1, "decode", layout, counts)
    assert sample.logical_counts()[0, 0] == np.iinfo(np.int64).max
    counts[1, 0, 1] = 1
    with pytest.raises(ValueError, match="overflow"):
        LoadSample(2, "decode", layout, counts)


def test_cycle_and_replica_plan_preserves_all_six_weight_tensors():
    base = Placement.initial(layers=1, logical_experts=6, ranks=3, redundant_experts=3)
    # Change replica allocation and include a three-rank cycle.
    target = Placement.from_map([[3, 0, 4, 0, 1, 5, 0, 2, 1]], logical_experts=6, ranks=3, generation=1)
    move = layer_move_plan(base, target, 0, expert_bytes=96)
    plan = RebalancePlan(0, target, (move,), 0.1)
    validate_plan(base, plan, expert_bytes=96, max_layers=1, max_migration_bytes=10000)
    old_ids = base.physical_to_logical[0].reshape(3, 3)
    new_ids = target.physical_to_logical[0].reshape(3, 3)
    layout = ExpertBankLayout(3, 1, 3, (4,) * 6, (1, 4, 1, 4, 1, 4))
    routes, installs = layout.controls(move)
    reconstructed = old_ids.copy()
    for rank in range(base.ranks):
        for src, dest, slot in routes[rank, 1:1 + int(routes[rank, 0, 0])].tolist():
            reconstructed[dest, slot] = old_ids[rank, src]
        np.testing.assert_array_equal(installs[rank, 1:1 + int(installs[rank, 0])],
                                      np.flatnonzero(move.changed[rank]))
    np.testing.assert_array_equal(reconstructed, new_ids)
    for index, name in enumerate(EXPERT_TENSORS):
        dtype = np.float32 if "scale" in name else np.int8
        bank = (old_ids[:, :, None] * 7 + np.arange(4) + index).astype(dtype)
        reference = (new_ids[:, :, None] * 7 + np.arange(4) + index).astype(dtype)
        # All source reads precede any resident writes; cycles must survive.
        received = bank[move.sources[:, :, 0], move.sources[:, :, 1]].copy()
        bank[move.changed] = received[move.changed]
        np.testing.assert_array_equal(bank, reference)
    bad_sources = move.sources.copy()
    bad_sources[0, 0] = (0, 0)
    bad = replace(plan, layers=(replace(move, sources=bad_sources),))
    with pytest.raises(ValueError, match="source does not contain"):
        validate_plan(base, bad, expert_bytes=96, max_layers=1, max_migration_bytes=10000)
    with pytest.raises(ValueError, match="budget"):
        validate_plan(base, plan, expert_bytes=96, max_layers=1, max_migration_bytes=1)


@pytest.mark.parametrize("ranks,experts,extra", [(2, 4, 0), (3, 6, 3), (4, 8, 4), (4, 8, 16)])
def test_policy_keeps_capacity_coverage_and_rank_uniqueness(ranks, experts, extra):
    rng = np.random.default_rng(431)
    base = Placement.initial(layers=1, logical_experts=experts, ranks=ranks, redundant_experts=extra)
    for _ in range(20):
        loads = rng.integers(0, 100, (7, experts)).astype(float)
        new = balance_layer(loads, base.physical_to_logical[0], ranks=ranks)
        result = Placement.from_map(new[None, :], logical_experts=experts, ranks=ranks)
        assert result.local_slots == base.local_slots
        # Equal-cost deterministic inputs must produce the same placement.
        np.testing.assert_array_equal(new, balance_layer(loads, base.physical_to_logical[0], ranks=ranks))


def test_hot_expert_replication_improves_load_and_budget_accepts_whole_layers():
    base = Placement.initial(layers=2, logical_experts=8, ranks=4, redundant_experts=4)
    loads = np.full((3, 2, 8), 10)
    loads[:, :, 0] = 100
    loads[:, :, 1] = 80
    config = enabled(num_redundant_experts=4, max_layers_per_rebalance=2)
    plan = plan_rebalance(base, loads, config, expert_bytes=100)
    assert plan is not None and len(plan.layers) == 2
    assert plan.target.replica_count[0, 0] > base.replica_count[0, 0]
    for layer in range(2):
        assert objective(loads[:, layer], plan.target.physical_to_logical[layer], 4) < objective(
            loads[:, layer], base.physical_to_logical[layer], 4)
    one_layer_bytes = plan.layers[0].payload_bytes
    limited = plan_rebalance(base, loads, replace(config, max_migration_bytes=one_layer_bytes), expert_bytes=100)
    assert limited is not None and len(limited.layers) == 1
    assert limited.layers[0].layer_id == 0
    assert plan_rebalance(base, loads, replace(config, max_migration_bytes=one_layer_bytes - 1),
                          expert_bytes=100) is None
    assert plan_rebalance(base, np.zeros_like(loads), config, expert_bytes=100) is None


def test_first_rebalance_uses_a_larger_layer_budget():
    base = Placement.initial(layers=4, logical_experts=8, ranks=4, redundant_experts=4)
    loads = np.full((3, 4, 8), 10)
    loads[:, :, 0] = 100
    loads[:, :, 1] = 80
    config = enabled(num_redundant_experts=4, max_layers_per_rebalance=1,
                     first_rebalance_layers=3, max_migration_bytes=10**12)
    first = plan_rebalance(base, loads, config, expert_bytes=100)
    assert first is not None and len(first.layers) == 3
    # Every later plan falls back to the regular per-commit budget.
    later = plan_rebalance(first.target, loads, config, expert_bytes=100)
    assert later is not None and len(later.layers) == 1


def test_temporal_policy_separates_experts_with_correlated_bursts():
    base = Placement.from_map([[0, 2, 1, 3]], logical_experts=4, ranks=2)
    history = np.array([[[100, 0, 100, 0]], [[0, 100, 0, 100]]])
    temporal = plan_rebalance(base, history, enabled(), expert_bytes=100)
    cumulative = plan_rebalance(base, history, enabled(policy="cumulative_greedy"), expert_bytes=100)
    assert temporal is not None
    assert temporal.predicted_gain == 0.5
    # Identical cumulative demand conceals the bursts and gives no accepted change.
    assert cumulative is None


def test_layer_gain_bound_does_not_hide_a_smaller_plan_that_fits_the_budget():
    base = Placement.initial(layers=2, logical_experts=8, ranks=4)
    # The highest-gain layer needs five moves; the second needs only a swap.
    history = np.array([[[100, 100, 100, 100, 1, 1, 1, 1], [4, 7, 7, 2, 3, 5, 7, 2]]])
    plan = plan_rebalance(base, history, enabled(max_migration_bytes=300), expert_bytes=100)
    assert plan is not None
    assert [layer.layer_id for layer in plan.layers] == [1]
    assert plan.payload_bytes <= 300
    assert np.array_equal(plan.target.physical_to_logical[0], base.physical_to_logical[0])
    assert objective(history[:, 1], plan.target.physical_to_logical[1], 4) == 10


def test_actual_rank_balance_sums_layer_peaks_before_aggregating_steps(caplog):
    placement = Placement.initial(layers=2, logical_experts=4, ranks=2)
    controller = EplbController(placement, enabled(), expert_bytes=1, execution_role="decode")
    caplog.set_level("DEBUG", logger="pypto_serving.model.common.eplb.controller")
    for i, by_rank in enumerate(([[9, 1], [3, 5]], [[2, 8], [4, 4]]), start=1):
        counts = np.zeros((2, 2, 2), dtype=np.int64)
        counts[:, :, 0] = by_rank
        assert controller.record(LoadSample(i, "decode", placement, counts))
    assert "rank_tokens=10,8 layer_peak_sum=14" in caplog.text
    assert "rank_tokens=10,8 layer_peak_sum=12" in caplog.text
    assert "actual_balance=0.6923 rank_tokens=20,16" in caplog.text


def test_only_reduce_samples_that_reach_a_planning_window(monkeypatch):
    layout = Placement.initial(layers=1, logical_experts=4, ranks=2)
    controller = EplbController(layout, enabled(step_interval=5), expert_bytes=1, execution_role="decode")
    reduced = []
    original = LoadSample.logical_counts

    def reduce_sample(sample):
        reduced.append(sample.dispatch_id)
        return original(sample)

    histories = []

    def observe_plan(base, history, config, **kwargs):
        histories.append(history.copy())

    monkeypatch.setattr(LoadSample, "logical_counts", reduce_sample)
    monkeypatch.setattr("pypto_serving.model.common.eplb.controller.plan_rebalance", observe_plan)
    for dispatch_id in range(1, 12):
        phase = "prefill" if dispatch_id == 3 else "decode"
        counts = np.full((2, 1, 2), dispatch_id)
        sample = LoadSample(dispatch_id, phase, layout, counts)
        assert controller.record(sample) == (phase == "decode")
        assert not controller.record(sample)
        controller.take_ready_plan()
    assert reduced == [5, 6, 10, 11]
    np.testing.assert_array_equal(np.stack(histories)[:, :, 0, 0], [[5, 6], [10, 11]])


def test_controller_phase_once_only_and_generation_publication():
    base = Placement.initial(layers=1, logical_experts=8, ranks=4, redundant_experts=4)
    config = enabled(num_redundant_experts=4)
    controller = EplbController(base, config, expert_bytes=100)
    logical_load = np.array([100, 80, 10, 10, 10, 10, 10, 10])
    counts = logical_load[base.physical_to_logical[0]].reshape(4, 1, 3)
    assert not controller.record(LoadSample(0, "prefill", base, counts))
    assert controller.take_ready_plan() is None
    sample = LoadSample(1, "decode", base, counts)
    assert controller.record(sample)
    assert not controller.record(sample)
    assert controller.take_ready_plan() is None
    assert controller.record(LoadSample(2, "decode", base, counts))
    plan = controller.take_ready_plan()
    assert plan is not None
    assert controller.take_ready_plan() is None
    controller.validate_base(plan)
    controller.committed(plan)
    assert controller.current() is plan.target
    assert not controller.record(sample)
    with pytest.raises(ValueError, match="Stale"):
        controller.validate_base(plan)
    assert controller.take_ready_plan() is None
    controller.failed(RuntimeError("partial device write"))
    with pytest.raises(RuntimeError, match="fatal"):
        controller.current()


def test_weight_policy_packs_extra_slots_on_both_allocation_paths():
    mapping = (0, 1, 2, 3, 0, 1)
    policy = dspark_expert_parallel(2, 4, physical_to_logical=mapping)
    lookup = lambda expert: torch.full((2, 3), expert, dtype=torch.int8)
    direct = policy.apply("routed_w1", lookup, dtype=torch.int8, destination=None)
    destination = torch.empty_like(direct)
    assert policy.apply("routed_w1", lookup, dtype=torch.int8, destination=destination) is destination
    assert tuple(destination.shape) == (2, 3, 2, 3)
    assert torch.equal(direct, destination)
    for physical, logical in enumerate(mapping):
        assert torch.equal(destination[physical // 3, physical % 3], lookup(logical))
    with pytest.raises(ValueError, match="placement"):
        dspark_expert_parallel(2, 4, physical_to_logical=(0, 0, 1, 2, 3, 1))


def test_resident_weight_budget_includes_scales_and_rejects_bad_bank_geometry():
    placement = Placement.initial(layers=43, logical_experts=256, ranks=16, redundant_experts=16)
    tails = ((2048, 4096), (2048,), (2048, 4096), (2048,), (4096, 2048), (4096,))
    banks = {
        name: SimpleNamespace(full_shape=(16, 43 * 17, *tail), worker_ids=tuple(range(16)),
                              dtype=torch.float32 if name.endswith("_scale") else torch.int8)
        for name, tail in zip(EXPERT_TENSORS, tails)
    }
    layout = ExpertBankLayout.inspect(banks, placement)
    assert layout.expert_bytes == 25_198_592
    assert layout.receive_bytes_per_rank == 428_376_064
    routes, installs = layout.controls(None)
    assert routes.shape == (16, 273, 3) and routes.dtype == torch.int32
    assert installs.shape == (16, 18) and not installs.any() and not routes.any()
    banks["routed_w2_scale"].full_shape = (16, 43 * 17, 2048)
    with pytest.raises(ValueError, match="geometry"):
        ExpertBankLayout.inspect(banks, placement)


def test_policy_prefers_gain_per_migrated_byte():
    # Rank relabeling makes the layer 0 payload smaller while retaining its
    # larger gain, so the actual migration efficiency selects layer 0.
    base = Placement.initial(layers=2, logical_experts=8, ranks=4)
    history = np.array([[[53, 26, 96, 88, 18, 50, 93, 84],
                         [70, 63, 4, 74, 47, 9, 24, 54]]], dtype=float)
    plan = plan_rebalance(base, history, enabled(first_rebalance_layers=1), expert_bytes=100)
    assert plan is not None
    assert [move.layer_id for move in plan.layers] == [0]
    assert plan.layers[0].payload_bytes == 400


def test_rank_relabeling_preserves_target_objective_and_existing_slots():
    old = np.array([0, 1, 2, 3, 4, 5])
    target = np.array([3, 4, 5, 0, 1, 2])
    retained = _retain_rank_slots(old, target, ranks=2)
    assert np.array_equal(retained, old)
    history = np.array([[10, 20, 30, 40, 50, 60]], dtype=float)
    assert objective(history, retained, 2) == objective(history, target, 2)


def test_absolute_gain_bound_does_not_discard_a_more_efficient_swap():
    base = Placement.initial(layers=2, logical_experts=8, ranks=2)
    history = np.array([[[17, 16, 4, 4, 11, 8, 1, 4], [15, 5, 7, 11, 4, 13, 5, 4]]])
    config = enabled(first_rebalance_layers=1, max_migration_bytes=100, min_relative_gain=.05)
    plan = plan_rebalance(base, history, config, expert_bytes=1)
    assert [move.layer_id for move in plan.layers] == [1]
    assert plan.payload_bytes == 2


@pytest.mark.parametrize("policy", ["temporal_greedy", "cumulative_greedy"])
def test_budgeted_selection_matches_independent_per_layer_search(policy):
    rng = np.random.default_rng(402)
    for redundant in (0, 2):
        base = Placement.initial(layers=5, logical_experts=8, ranks=2, redundant_experts=redundant)
        for _ in range(20):
            history = rng.integers(0, 24, size=(3, 5, 8))
            loads = history if policy == "temporal_greedy" else history.sum(axis=0, keepdims=True)
            config = enabled(policy=policy, max_migration_bytes=int(rng.integers(2, 13)),
                             max_layers_per_rebalance=2, first_rebalance_layers=0)
            candidates = []
            for layer, old in enumerate(base.physical_to_logical):
                new = balance_layer(loads[:, layer], old, ranks=2)
                before = objective(loads[:, layer], old, 2)
                gain = before - objective(loads[:, layer], new, 2)
                if gain > 0 and gain >= before * config.min_relative_gain:
                    size = np.count_nonzero(old != new)
                    candidates.append((-gain / size, -gain, layer, size))
            expected = []
            remaining = config.max_migration_bytes
            for _, _, layer, size in sorted(candidates):
                if size <= remaining and len(expected) < config.max_layers_per_rebalance:
                    expected.append(layer)
                    remaining -= size
            plan = plan_rebalance(base, history, config, expert_bytes=1)
            assert ([] if plan is None else [move.layer_id for move in plan.layers]) == expected
            assert (0 if plan is None else plan.payload_bytes) == config.max_migration_bytes - remaining


def test_plan_reports_the_target_rank_balance():
    base = Placement.initial(layers=2, logical_experts=8, ranks=4)
    history = np.array([[[100, 100, 100, 100, 1, 1, 1, 1],
                         [50, 50, 1, 1, 1, 1, 1, 1]]], dtype=float)
    plan = plan_rebalance(base, history, enabled(), expert_bytes=100)
    assert plan is not None
    assert plan.target_balance is not None and 0 < plan.target_balance <= 1
    # A balanced target must be at least as good as the initial placement.
    from pypto_serving.model.common.eplb.policy import objective
    before = sum(objective(history[:, layer], base.physical_to_logical[layer], base.ranks)
                 for layer in range(base.layers))
    after = sum(objective(history[:, layer], plan.target.physical_to_logical[layer], base.ranks)
                for layer in range(base.layers))
    assert after <= before
