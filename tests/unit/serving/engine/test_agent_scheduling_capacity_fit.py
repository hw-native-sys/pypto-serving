# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from itertools import combinations
from random import Random

import pytest

from pypto_serving.serving.agent_scheduling import agent_policy as strategy_module
from pypto_serving.serving.agent_scheduling.agent_policy import ProgressTTLStrategy
from pypto_serving.serving.agent_scheduling.agent_policy_config import ProgressTTLConfig
from pypto_serving.serving.agent_scheduling.agent_policy_state import (
    ProgramRef, ProgramState, ProgramStatus, ProgramTokenObservation, ProgramView,
)


def _program(name: str, tokens: int) -> ProgramView:
    return ProgramView(
        ref=ProgramRef(name, 0), state=ProgramState.ACTIVE, status=ProgramStatus.ACTING,
        tokens=ProgramTokenObservation(estimated_context_tokens=tokens), backend_id="backend",
    )


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("extra_relief", [0, 5])
def test_small_capacity_fits_preserve_exact_selection(seed, extra_relief):
    rng = Random(seed)
    programs = [_program(f"program-{i}", rng.randrange(30)) for i in range(8)]
    deficit = rng.randrange(1, 150)
    covers = [
        (sum(item.tokens.estimated_context_tokens + extra_relief for item in selected),
         len(selected), tuple(item.ref for item in selected), selected)
        for size in range(1, len(programs) + 1)
        for selected in combinations(programs, size)
        if sum(item.tokens.estimated_context_tokens + extra_relief for item in selected) >= deficit
    ]
    expected = min(covers, key=lambda item: item[:3])[3] if covers else None

    weighted = [(item, item.tokens.estimated_context_tokens + extra_relief) for item in reversed(programs)]
    assert ProgressTTLStrategy._select_capacity_fit(weighted, deficit) == expected


@pytest.mark.parametrize("extra_relief", [0, 17])
def test_large_capacity_fit_fallback_covers_deficit_deterministically(monkeypatch, extra_relief):
    monkeypatch.setattr(strategy_module, "_CAPACITY_FIT_SEARCH_STEPS", 0)
    rng = Random(0)
    programs = [_program(f"program-{i:03}", rng.randrange(1000, 5000)) for i in range(128)]
    programs.append(_program("zero-relief", 0))
    deficit = sum(item.tokens.estimated_context_tokens + extra_relief for item in programs) // 2

    weighted = [(item, item.tokens.estimated_context_tokens + extra_relief) for item in programs]
    selected = ProgressTTLStrategy._select_capacity_fit(weighted, deficit)

    assert selected
    assert len({item.ref for item in selected}) == len(selected)
    assert set(selected) <= set(programs)
    total = sum(item.tokens.estimated_context_tokens + extra_relief for item in selected)
    assert total >= deficit
    assert all(total - item.tokens.estimated_context_tokens - extra_relief < deficit for item in selected)
    assert selected == ProgressTTLStrategy._select_capacity_fit(list(reversed(weighted)), deficit)


def test_capacity_fit_keeps_better_exact_cover_when_budget_runs_out(monkeypatch):
    monkeypatch.setattr(strategy_module, "_CAPACITY_FIT_SEARCH_STEPS", 1)
    programs = [_program("a", 10), _program("b", 6), _program("c", 4)]

    weighted = [(item, item.tokens.estimated_context_tokens) for item in programs]
    assert ProgressTTLStrategy._select_capacity_fit(weighted, 10) == (programs[0],)


@pytest.mark.parametrize("budget", [0, 4096])
@pytest.mark.parametrize("deficit, expected", [(0, ()), (-1, ()), (10, None)])
def test_capacity_fit_empty_and_insufficient_relief(monkeypatch, budget, deficit, expected):
    monkeypatch.setattr(strategy_module, "_CAPACITY_FIT_SEARCH_STEPS", budget)

    assert ProgressTTLStrategy._select_capacity_fit([], deficit) == expected
    weighted = [(_program("zero", 0), 0), (_program("small", 3), 3)]
    assert ProgressTTLStrategy._select_capacity_fit(weighted, deficit) == expected


def test_capacity_fit_fallback_preserves_pause_priority_layers(monkeypatch):
    monkeypatch.setattr(strategy_module, "_CAPACITY_FIT_SEARCH_STEPS", 0)
    strategy = ProgressTTLStrategy(ProgressTTLConfig(decode_buffer_tokens=0))
    older = _program("older", 3)
    younger = [_program("large", 10), _program("exact", 7), _program("small", 3)]

    assert strategy._select_layered_capacity_fit(([older], younger), 10) == (older, younger[1])
