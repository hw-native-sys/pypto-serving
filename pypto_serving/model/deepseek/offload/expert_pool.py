# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-mapped routed experts and the shared rank-local HBM cache."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch

from . import config

if TYPE_CHECKING:
    from pypto.runtime import DistributedWorker, StackedDeviceTensor

    from .weight_stream import WindowSources


# pypto-lib expert_cache stores a sentinel, one row per slot, then the expert directory.
_STATE_COLS = 6
_SENTINEL_ROW = 0
_CAPACITY_COL = 0
_SLOT_ROW_START = 1
_COUNTER_COL_START = 4
_COUNTER_COL_END = 6


def _validate_state_shape(shape: tuple[int, ...], slots: int) -> tuple[int, int]:
    if len(shape) != 2 or shape[1] != _STATE_COLS or shape[0] < _SLOT_ROW_START + slots:
        raise ValueError(
            f"Expected an expert state table with {_STATE_COLS} columns and room for "
            f"{slots} slots, got shape {tuple(shape)}"
        )
    return (int(shape[0]), int(shape[1]))


@dataclass(frozen=True)
class ExpertCache:
    """State table contract shared by both compiled phases and the runtime pool."""

    state_shape: tuple[int, int]
    initialize: Callable[[], torch.Tensor]

    @classmethod
    def from_module(cls, module: ModuleType, plan: config.ExpertOffloadPlan) -> ExpertCache:
        args = (plan.slots, plan.layers, plan.local_experts)
        shape = _validate_state_shape(tuple(module.expert_cache_shape(*args)), plan.slots)
        return cls(shape, partial(module.initial_expert_cache, *args))

    def initial_state(self) -> torch.Tensor:
        state = self.initialize()
        if (
            state.shape != self.state_shape or state.dtype != torch.int32
            or state.device.type != "cpu" or not state.is_contiguous()
        ):
            raise ValueError(f"Expected a contiguous CPU int32 state table of shape {self.state_shape}")
        return state


class ExpertPool:
    """Own one Host domain and a shared HBM slot bank. The caller owns the sources."""

    def __init__(
        self, worker: DistributedWorker, plan: config.ExpertOffloadPlan,
        window_sources: WindowSources, state: torch.Tensor,
    ) -> None:
        from pypto import DataType
        from pypto.runtime import DomainBufferSpec

        from pypto_serving.model.common.runner.buffer_set import alloc_device_buffer

        _validate_state_shape(tuple(state.shape), plan.slots)
        capacity = int(state[_SENTINEL_ROW, _CAPACITY_COL].item())
        if capacity != plan.slots:
            raise ValueError(f"Expert state sentinel capacity {capacity} does not match {plan.slots} slots")

        self._worker = worker
        self._capacity = plan.slots
        self._slot_bytes = plan.slot_bytes
        fields = config.DEEPSEEK_V4_EXPERT_FIELDS
        experts = plan.layers * plan.local_experts
        buffers = [
            DomainBufferSpec(f.name, f.flat_shape_for(experts), getattr(DataType, f.ir_dtype)) for f in fields
        ]
        with ExitStack() as stack:
            domain = worker.create_comm_domain(
                members=tuple(range(plan.ranks)), buffers=buffers, memory_source="host",
                workspace_engines=(), window_sources=window_sources,
            )
            stack.callback(domain.release)
            self.routed_weights = {f.name: domain.tensor(f.name) for f in fields}
            self.slots: dict[str, StackedDeviceTensor] = {}
            for field in fields:
                slot = alloc_device_buffer(
                    worker, (plan.ranks, *field.shape_for(plan.slots)), field.torch_dtype, stacked=True,
                )
                stack.callback(worker.free_stacked_tensor, slot)
                self.slots[field.slot_name] = slot
            self.state = worker.alloc_stacked_tensor(state.repeat(plan.ranks, 1, 1))
            stack.callback(worker.free_stacked_tensor, self.state)
            self.slots["slot_state"] = self.state
            self._resources: ExitStack | None = stack.pop_all()

    def stats(self) -> dict[str, Any]:
        """Read per-rank hits, misses, and the resulting number of bytes copied into slots."""
        if self._resources is None:
            raise RuntimeError("Expert pool is closed")
        snapshot = torch.empty(self.state.full_shape, dtype=torch.int32)
        self._worker.copy_stacked_from(self.state, snapshot)
        # The stored int32 bit patterns are wrapping unsigned counters, one pair per slot row.
        slots = snapshot[:, _SLOT_ROW_START:_SLOT_ROW_START + self._capacity]
        counters = (slots[:, :, _COUNTER_COL_START:_COUNTER_COL_END].long() & 0xFFFFFFFF).sum(dim=1).tolist()
        return {
            "slot_pool_bytes_per_rank": self._capacity * self._slot_bytes,
            "state_bytes_per_rank": snapshot[0].nbytes,
            "ranks": tuple(
                {"hits": hits, "misses": misses, "slot_copy_bytes": misses * self._slot_bytes}
                for hits, misses in counters
            ),
        }

    def close(self) -> None:
        """Release device slots and Host mappings in reverse allocation order."""
        if self._resources is not None:
            resources, self._resources = self._resources, None
            resources.close()
