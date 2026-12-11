# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Borrow raw expert-bank layer views for the device maintenance program."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .plan import LayerMovePlan
from .state import Placement


def _validate_w8a8_geometry(rows: tuple[int, ...]) -> None:
    """W1/W3 share the intermediate rows and W2 packs the same byte count."""
    if (len(rows) != 6 or rows[0] != rows[2] or rows[0] != rows[4]
            or rows[1] != rows[3] or rows[0] != rows[1] * rows[5]):
        raise ValueError("Inconsistent W8A8 expert weight and scale geometry")


@dataclass(frozen=True)
class ExpertBankSpec:
    """Ordered resident expert tensors and the element dtype each one carries.

    The transfer program copies every listed tensor slot by slot; scales ride
    the same banks as the weights they scale. A family that renames or
    requantizes its expert weights supplies its own spec instead of a new
    runtime, and may attach a geometry check over the per-slot row sizes.
    """

    names: tuple[str, ...]
    dtypes: tuple[torch.dtype, ...]
    geometry: Callable[[tuple[int, ...]], None] | None = None

    def __post_init__(self) -> None:
        if not self.names or len(self.names) != len(self.dtypes):
            raise ValueError("Expert bank spec needs one dtype per tensor")
        if len(set(self.names)) != len(self.names):
            raise ValueError("Expert bank spec tensor names must be unique")


W8A8_EXPERT_BANK = ExpertBankSpec(
    names=("routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale", "routed_w2", "routed_w2_scale"),
    dtypes=(torch.int8, torch.float32, torch.int8, torch.float32, torch.int8, torch.float32),
    geometry=_validate_w8a8_geometry,
)
# Ordered resident tensor names of the default bank, also used by plan fixtures.
EXPERT_TENSORS = W8A8_EXPERT_BANK.names


@dataclass(frozen=True)
class ExpertBankLayout:
    ranks: int
    layers: int
    local_slots: int
    row_elements: tuple[int, ...]
    element_bytes: tuple[int, ...]
    bank: ExpertBankSpec = W8A8_EXPERT_BANK

    @property
    def expert_bytes(self) -> int:
        return sum(elements * size for elements, size in zip(self.row_elements, self.element_bytes))

    @property
    def receive_bytes_per_rank(self) -> int:
        return self.local_slots * self.expert_bytes

    @classmethod
    def inspect(cls, banks: Mapping[str, Any], placement: Placement,
                bank: ExpertBankSpec | None = None) -> ExpertBankLayout:
        spec = bank or W8A8_EXPERT_BANK
        rows = []
        sizes = []
        for name, dtype in zip(spec.names, spec.dtypes):
            resident = banks[name]
            shape = tuple(resident.full_shape)
            if (len(shape) < 3 or shape[:2] != (placement.ranks, placement.layers * placement.local_slots)
                    or tuple(resident.worker_ids) != tuple(range(placement.ranks))
                    or resident.dtype != dtype):
                raise ValueError(f"Invalid resident EPLB weight bank: {name}")
            rows.append(math.prod(shape[2:]))
            sizes.append(torch.empty((), dtype=dtype).element_size())
        if spec.geometry is not None:
            spec.geometry(tuple(rows))
        return cls(placement.ranks, placement.layers, placement.local_slots, tuple(rows), tuple(sizes), spec)

    def layer_views(self, worker: Any, banks: Mapping[str, Any], layer: int) -> tuple[Any, ...]:
        """Create borrowed contiguous ND views; retain NZ weight bytes without repacking."""
        from pypto.runtime import StackedDeviceTensor

        if not 0 <= layer < self.layers:
            raise ValueError("EPLB layer outside the resident bank")
        result = []
        for name, elements, size in zip(self.bank.names, self.row_elements, self.element_bytes):
            bank = banks[name]
            shape = (self.local_slots, elements)
            byte_offset = layer * self.local_slots * elements * size
            shards = tuple(worker.view_tensor(bank.shards[rank], shape=shape,
                                               byte_offset=byte_offset, worker_id=rank)
                           for rank in range(self.ranks))
            result.append(StackedDeviceTensor(shards, (self.ranks, *shape), tuple(range(self.ranks))))
        return tuple(result)

    def controls(self, move: LayerMovePlan | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack outgoing (source slot, peer, destination slot) and local install lists.

        Each rank's first row or element carries its valid length. The static
        capacity admits a single source supplying every changed destination.
        """
        routes = torch.zeros((self.ranks, 1 + self.ranks * self.local_slots, 3), dtype=torch.int32)
        installs = torch.zeros((self.ranks, 1 + self.local_slots), dtype=torch.int32)
        if move is None:
            return routes, installs
        if move.changed.shape != (self.ranks, self.local_slots):
            raise ValueError("EPLB migration control geometry mismatch")
        dest_ranks, dest_slots = move.changed.nonzero()
        sources = move.sources[dest_ranks, dest_slots]
        for rank in range(self.ranks):
            outgoing = sources[:, 0] == rank
            n = int(outgoing.sum())
            routes[rank, 0, 0] = n
            records = np.stack((sources[outgoing, 1], dest_ranks[outgoing], dest_slots[outgoing]), axis=1)
            routes[rank, 1:n + 1] = torch.from_numpy(records.astype(np.int32))
            incoming = dest_slots[dest_ranks == rank]
            installs[rank, 0] = len(incoming)
            installs[rank, 1:1 + len(incoming)] = torch.from_numpy(incoming.astype(np.int32))
        return routes, installs
