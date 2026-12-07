# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Temporal greedy replica allocation, rank placement and whole-layer budgeting."""

from __future__ import annotations

from collections import deque
import logging

import numpy as np

from pypto_serving.config.types import EplbConfig
from .plan import RebalancePlan, layer_move_plan, validate_plan
from .state import Placement

logger = logging.getLogger(__name__)


def _maximum_overlap_assignment(overlap: np.ndarray) -> np.ndarray:
    """Return the maximum-weight square assignment with deterministic ties."""
    size = overlap.shape[0]
    if overlap.shape != (size, size):
        raise ValueError("Rank overlap must be square")
    # The diagonal bonus only resolves ties. Scaling the primary weight by
    # size + 1 keeps one additional retained slot more valuable than every
    # possible diagonal tie.
    weights = overlap.astype(np.int64) * (size + 1)
    weights[np.arange(size), np.arange(size)] += 1
    potentials_left = np.zeros(size + 1, dtype=np.int64)
    potentials_right = np.zeros(size + 1, dtype=np.int64)
    matched = np.zeros(size + 1, dtype=np.int64)
    for row in range(1, size + 1):
        matched[0] = row
        column = 0
        predecessor = np.zeros(size + 1, dtype=np.int64)
        distances = np.full(size + 1, np.iinfo(np.int64).max, dtype=np.int64)
        used = np.zeros(size + 1, dtype=np.bool_)
        while True:
            used[column] = True
            source = matched[column]
            delta = np.iinfo(np.int64).max
            next_column = 0
            for candidate in range(1, size + 1):
                if used[candidate]:
                    continue
                distance = -weights[source - 1, candidate - 1] - potentials_left[source] - potentials_right[candidate]
                if distance < distances[candidate]:
                    distances[candidate] = distance
                    predecessor[candidate] = column
                if distances[candidate] < delta:
                    delta = distances[candidate]
                    next_column = candidate
            for candidate in range(size + 1):
                if used[candidate]:
                    potentials_left[matched[candidate]] += delta
                    potentials_right[candidate] -= delta
                else:
                    distances[candidate] -= delta
            column = next_column
            if matched[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matched[column] = matched[previous]
            column = previous
            if column == 0:
                break
    assignment = np.empty(size, dtype=np.int64)
    for column in range(1, size + 1):
        assignment[matched[column] - 1] = column - 1
    return assignment


def _retain_rank_slots(old: np.ndarray, target: np.ndarray, ranks: int) -> np.ndarray:
    """Reorder target rank groups and slots to minimize physical slot changes."""
    slots = len(old) // ranks
    old_rows = old.reshape(ranks, slots)
    target_rows = target.reshape(ranks, slots)
    overlap = np.zeros((ranks, ranks), dtype=np.int64)
    for old_rank in range(ranks):
        for target_rank in range(ranks):
            overlap[old_rank, target_rank] = len(
                set(old_rows[old_rank].tolist()) & set(target_rows[target_rank].tolist())
            )
    assignment = _maximum_overlap_assignment(overlap)
    retained = np.empty_like(target_rows)
    for old_rank, target_rank in enumerate(assignment):
        old_row = old_rows[old_rank]
        target_row = set(target_rows[target_rank].tolist())
        remaining = iter(value for value in target_rows[target_rank].tolist() if value not in old_row)
        for slot, value in enumerate(old_row):
            retained[old_rank, slot] = value if value in target_row else next(remaining)
    return retained.reshape(-1)


def objective(history: np.ndarray, mapping: np.ndarray, ranks: int) -> float:
    """Sum per-dispatch maximum rank load, assuming equal division among replicas."""
    counts = np.bincount(mapping, minlength=history.shape[1])
    per_copy = history / counts[None, :]
    rank_load = per_copy[:, mapping].reshape(len(history), ranks, -1).sum(axis=2)
    return float(rank_load.max(axis=1).sum())


def _replicas(history: np.ndarray, physical: int, ranks: int) -> np.ndarray:
    experts = history.shape[1]
    counts = np.ones(experts, dtype=np.int64)
    for _ in range(physical - experts):
        per_copy = history / counts[None, :]
        if experts == 1:
            other = np.zeros_like(per_copy)
        else:
            top = np.partition(per_copy, -2, axis=1)[:, -2:]
            other = np.where(per_copy == top[:, -1:], top[:, -2:-1], top[:, -1:])
        costs = np.maximum(other, history / (counts[None, :] + 1)).sum(axis=0)
        costs[counts == ranks] = np.inf
        counts[int(np.argmin(costs))] += 1
    return counts


def _repair(assigned: list[set[int]], expert: int, slots: int) -> None:
    """Find an augmenting path in the expert/rank b-matching, preserving uniqueness."""
    queue = deque([expert])
    seen_experts = {expert}
    # Each visited rank was reached from an expert it does not yet contain.
    rank_parent: dict[int, int] = {}
    expert_parent: dict[int, int] = {}
    while queue:
        current = queue.popleft()
        for rank, contents in enumerate(assigned):
            if rank in rank_parent or current in contents:
                continue
            rank_parent[rank] = current
            if len(contents) < slots:
                while True:
                    incoming = rank_parent[rank]
                    assigned[rank].add(incoming)
                    if incoming == expert:
                        return
                    previous = expert_parent[incoming]
                    assigned[previous].remove(incoming)
                    rank = previous
            for displaced in sorted(contents):
                if displaced not in seen_experts:
                    seen_experts.add(displaced)
                    expert_parent[displaced] = rank
                    queue.append(displaced)
    raise ValueError("No feasible expert placement within the fixed capacity")


def balance_layer(history: np.ndarray, old: np.ndarray, *, ranks: int) -> np.ndarray:
    """Allocate replicas, place copies and retain unchanged rank-local slots."""
    slots = len(old) // ranks
    counts = _replicas(history, len(old), ranks)
    per_copy = history / counts[None, :]
    copies = sorted((expert for expert, count in enumerate(counts) for _ in range(count)),
                    key=lambda expert: (-float(per_copy[:, expert].sum()), expert))
    assigned: list[set[int]] = [set() for _ in range(ranks)]
    occupied = np.zeros(ranks, dtype=np.int64)
    present = np.zeros((ranks, history.shape[1]), dtype=np.bool_)
    local = np.zeros_like(present)
    local[np.arange(ranks)[:, None], old.reshape(ranks, slots)] = True
    rank_load = np.zeros((len(history), ranks), dtype=np.float64)
    for expert in copies:
        eligible = (occupied < slots) & ~present[:, expert]
        if eligible.any():
            # Nonnegative additions leave every other rank unchanged. Evaluate
            # every destination together without copying the whole load matrix.
            maximum = rank_load.max(axis=1)
            trial = rank_load.T + per_copy[:, expert]
            costs = np.maximum(trial, maximum).sum(axis=1)
            costs[~eligible] = np.inf
            best = costs.min()
            tied = eligible & (costs == best)
            retained = tied & local[:, expert]
            rank = int(np.flatnonzero(retained if retained.any() else tied)[0])
            assigned[rank].add(expert)
            present[rank, expert] = True
            occupied[rank] += 1
            rank_load[:, rank] += per_copy[:, expert]
        else:
            _repair(assigned, expert, slots)
            present.fill(False)
            for rank in range(ranks):
                contents = sorted(assigned[rank])
                present[rank, contents] = True
                occupied[rank] = len(contents)
                rank_load[:, rank] = per_copy[:, contents].sum(axis=1)
    result = np.full(len(old), -1, dtype=np.int64)
    for rank, contents in enumerate(assigned):
        retained = set()
        for slot in range(slots):
            index = rank * slots + slot
            if int(old[index]) in contents:
                result[index] = old[index]
                retained.add(int(old[index]))
        remaining = iter(sorted(contents - retained))
        for slot in range(slots):
            index = rank * slots + slot
            if result[index] == -1:
                result[index] = next(remaining)
    return _retain_rank_slots(old, result, ranks)


def plan_rebalance(base: Placement, history: np.ndarray, config: EplbConfig,
                   *, expert_bytes: int,
                   blocked_layers: frozenset[int] = frozenset()) -> RebalancePlan | None:
    """Budget complete layer candidates; never truncate a cycle into individual moves."""
    history = np.asarray(history, dtype=np.float64)
    if (history.ndim != 3 or history.shape[1:] != base.replica_count.shape or not len(history)
            or not np.isfinite(history).all() or np.any(history < 0)):
        raise ValueError("Invalid logical load history")
    if not history.any():
        return None
    scoring = history if config.policy == "temporal_greedy" else history.sum(axis=0, keepdims=True)
    layer_limit = config.max_layers_per_rebalance or base.layers
    if base.generation == 0 and config.first_rebalance_layers:
        # A configured first-plan budget overrides the all-layer default or
        # expands an explicit regular budget.
        if config.max_layers_per_rebalance is None:
            layer_limit = min(config.first_rebalance_layers, base.layers)
        elif config.first_rebalance_layers > layer_limit:
            layer_limit = min(config.first_rebalance_layers, base.layers)
    candidates = []
    before_costs = [objective(scoring[:, layer], base.physical_to_logical[layer], base.ranks)
                    for layer in range(base.layers)]
    old_cost = sum(before_costs)
    # No placement can make the maximum rank load smaller than the mean.
    # Bound each layer's possible gain before running the placement search.
    total_loads = scoring.sum(axis=2).sum(axis=0)
    slack = np.finfo(np.float64).eps * total_loads * (base.logical_experts + base.ranks + 4)
    upper_gains = np.maximum(np.asarray(before_costs) - total_loads / base.ranks, 0) + slack
    searched = 0
    for layer in range(base.layers):
        if layer in blocked_layers:
            # Recently migrated; let the layout settle before touching it again.
            continue
        # Reject layers whose best possible rank balance cannot meet the gain
        # threshold. This avoids running the placement search on balanced
        # high-throughput workloads without changing candidate admission.
        if upper_gains[layer] < before_costs[layer] * config.min_relative_gain:
            continue
        old = base.physical_to_logical[layer]
        loads = scoring[:, layer]
        if not loads.any():
            continue
        searched += 1
        new = balance_layer(loads, old, ranks=base.ranks)
        before = before_costs[layer]
        gain = before - objective(loads, new, base.ranks)
        if gain > 0 and gain / before >= config.min_relative_gain:
            payload = int(np.count_nonzero(old != new)) * expert_bytes
            candidates.append((gain, payload, layer, new))
    logger.info("[eplb] search base_generation=%d searched_layers=%d candidates=%d",
                base.generation, searched, len(candidates))
    mapping = base.physical_to_logical.copy()
    selected = []
    accepted_gain = 0.0
    used_bytes = 0

    def efficiency(candidate):
        gain, payload, layer, _ = candidate
        # Maintenance pause grows with the migrated payload, so prefer the layer
        # that returns the most predicted gain per migrated byte. Raw gain breaks
        # ties (and stays first when expert_bytes is unknown).
        return (-(gain / max(1, payload)), -gain, layer)

    for gain, payload, layer, new in sorted(candidates, key=efficiency):
        if len(selected) >= layer_limit:
            break
        if used_bytes + payload > config.max_migration_bytes:
            continue
        mapping[layer] = new
        selected.append(layer)
        used_bytes += payload
        accepted_gain += gain
    if not selected:
        return None
    target = Placement.from_map(mapping, logical_experts=base.logical_experts,
                                ranks=base.ranks, generation=base.generation + 1)
    moves = tuple(layer_move_plan(base, target, layer, expert_bytes=expert_bytes) for layer in selected)
    target_cost = sum(objective(scoring[:, layer], target.physical_to_logical[layer], base.ranks)
                      for layer in range(base.layers))
    mean_peak = target_cost / (scoring.shape[0] * base.layers)
    mean_load = float(scoring.sum() / (scoring.shape[0] * base.layers * base.ranks))
    target_balance = mean_load / mean_peak if mean_peak > 0 else None
    plan = RebalancePlan(base.generation, target, moves, accepted_gain / old_cost,
                         target_balance=target_balance)
    validate_plan(base, plan, expert_bytes=expert_bytes, max_layers=layer_limit,
                  max_migration_bytes=config.max_migration_bytes)
    return plan
