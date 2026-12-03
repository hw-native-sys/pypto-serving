# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker-owned Host mappings and HBM slots for packed W8A8 expert weights."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import Any

import torch

from pypto_serving.model.common.runner.buffer_set import alloc_device_buffer


ROUTED_FIELDS = (
    "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale", "routed_w2", "routed_w2_scale",
)
SLOT_FIELDS = (*("slot_" + name.removeprefix("routed_") for name in ROUTED_FIELDS), "slot_state")


def _packed_field_geometry(tensors: Mapping[str, torch.Tensor]) -> tuple[int, int, int]:
    w1 = tensors["routed_w1"]
    if w1.ndim != 4 or any(dim <= 0 for dim in w1.shape):
        raise ValueError("Packed routed_w1 must have shape [ranks, experts, intermediate, hidden]")
    ranks, expert_rows, intermediate, hidden = w1.shape
    sizes = (
        (intermediate, hidden), (intermediate,),
        (intermediate, hidden), (intermediate,),
        (hidden, intermediate), (hidden,),
    )
    bytes_per_slot = 0
    for name, tail in zip(ROUTED_FIELDS, sizes, strict=True):
        source = tensors[name]
        shape = (ranks, expert_rows, *tail)
        dtype = torch.float32 if name.endswith("_scale") else torch.int8
        if (
            source.shape != shape or source.dtype != dtype
            or source.device.type != "cpu" or not source.is_contiguous()
        ):
            raise ValueError(f"Packed {name} must be a contiguous CPU {dtype} tensor of shape {shape}")
        bytes_per_slot += source[0, 0].nbytes
    return ranks, expert_rows, bytes_per_slot


def packed_expert_slot_bytes(tensors: Mapping[str, torch.Tensor]) -> int:
    """Return packed bytes for the six HBM fields of one expert on one rank."""
    _, _, bytes_per_slot = _packed_field_geometry(tensors)
    return bytes_per_slot


class ExpertPool:
    """One set of full Host weights and HBM slots shared by a worker's MoE graphs."""

    def __init__(
        self,
        worker: Any,
        tensors: Mapping[str, torch.Tensor],
        *,
        ranks: int,
        layers: int,
        local_experts: int,
        capacity: int,
        initial_expert_cache: Callable[[int, int, int], torch.Tensor],
    ) -> None:
        packed_ranks, packed_rows, bytes_per_slot = _packed_field_geometry(tensors)
        if (packed_ranks, packed_rows) != (ranks, layers * local_experts):
            raise ValueError("Packed routed weights must have layers * local_experts rows on every rank")
        if not local_experts <= capacity <= layers * local_experts:
            raise ValueError(f"Expert slot count {capacity} cannot cover the rank-local model")
        state = initial_expert_cache(capacity, layers, local_experts)
        if (
            state.ndim != 2 or state.shape[0] <= capacity or state.shape[1] != 6
            or state.device.type != "cpu" or state.dtype != torch.int32 or not state.is_contiguous()
        ):
            raise ValueError("Initial expert cache state must be a contiguous CPU int32 table with six columns")

        self._worker = worker
        self._resources = ExitStack()
        self._capacity = capacity
        self._slot_bytes = bytes_per_slot
        self.routed_weights: dict[str, Any] = {}
        slots: list[Any] = []
        with self._resources:
            for name in ROUTED_FIELDS:
                source = tensors[name]
                shape = tuple(source.shape[1:])
                dtype = source.dtype

                def initialize(rank: int, window: memoryview, source: torch.Tensor = source) -> None:
                    shard = source[rank]
                    torch.frombuffer(window, dtype=shard.dtype).view(shard.shape).copy_(shard)

                self.routed_weights[name] = self._resources.enter_context(
                    worker.mapped_host_tensor(name, shape, dtype, initialize)
                )
                slot = alloc_device_buffer(worker, (ranks, capacity, *shape[1:]), dtype, stacked=True)
                self._resources.callback(worker.free_stacked_tensor, slot)
                slots.append(slot)
            self.state = worker.alloc_stacked_tensor(state.repeat(ranks, 1, 1))
            self._resources.callback(worker.free_stacked_tensor, self.state)
            self.arguments = (*slots, self.state)
            self._resources = self._resources.pop_all()

    def stats(self) -> dict[str, Any]:
        """Read rank-local counters and their logical copy payload."""
        snapshot = torch.empty(self.state.full_shape, dtype=torch.int32)
        self._worker.copy_stacked_from(self.state, snapshot)
        # The device stores wrapping unsigned counters in int32 tensor rows.
        counters = (snapshot[:, 1:self._capacity + 1, 4:6].long() & 0xFFFFFFFF).sum(dim=1).tolist()
        return {
            "slot_pool_bytes_per_rank": self._capacity * self._slot_bytes,
            "state_bytes_per_rank": snapshot[0].nbytes,
            "ranks": tuple(
                {"hits": hits, "misses": misses, "slot_copy_bytes": misses * self._slot_bytes}
                for hits, misses in counters
            ),
        }

    def close(self) -> None:
        self._resources.close()
