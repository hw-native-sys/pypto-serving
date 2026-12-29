# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed V4 Flash W8A8 kernel fields and per-rank expert cache geometry."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import torch

from pypto_serving.model.common.weights.spec import ExpertWeightRule

from ..weight_spec import DEEPSEEK_V4_EXPERT_LAYER_RULES, _HIDDEN, _MOE_INTER

if TYPE_CHECKING:
    from pypto import DataType, ir


@dataclass(frozen=True)
class ExpertFieldSpec:
    """One row per expert, with its packed dimensions preserved for HBM slots."""

    rule: ExpertWeightRule
    tail_shape: tuple[int, ...]

    @property
    def name(self) -> str:
        return self.rule.name

    @property
    def slot_name(self) -> str:
        return self.name.replace("routed_", "slot_", 1)

    @property
    def torch_dtype(self) -> torch.dtype:
        return self.rule.dtype

    @property
    def ir_dtype(self) -> str:
        return {torch.int8: "INT8", torch.float32: "FP32"}[self.rule.dtype]

    @property
    def ir_layout(self) -> str:
        return "NZ" if self.rule.pack_nz else "ND"

    @property
    def expert_bytes(self) -> int:
        return prod(self.tail_shape) * self.torch_dtype.itemsize

    def shape_for(self, count: int) -> tuple[int, ...]:
        return (count, *self.tail_shape)

    def flat_shape_for(self, count: int) -> tuple[int, int]:
        return (count, prod(self.tail_shape))

    def ir_type(self, count: int) -> tuple[tuple[int, ...], DataType, ir.TensorLayout]:
        from pypto import ir

        dtype = getattr(ir.DataType, self.ir_dtype)
        return self.shape_for(count), dtype, getattr(ir.TensorLayout, self.ir_layout)


def _expert_field(rule: ExpertWeightRule) -> ExpertFieldSpec:
    # W2 projects back to the hidden dimension. Scales have one value per output row.
    projection, kind = rule.source.split(".")
    shape = (_HIDDEN, _MOE_INTER) if projection == "w2" else (_MOE_INTER, _HIDDEN)
    return ExpertFieldSpec(rule, shape[:1] if kind == "scale" else shape)


DEEPSEEK_V4_EXPERT_FIELDS = tuple(_expert_field(rule) for rule in DEEPSEEK_V4_EXPERT_LAYER_RULES)
ROUTED_FIELDS = tuple(spec.name for spec in DEEPSEEK_V4_EXPERT_FIELDS)
EXPERT_SLOT_NAMES = (*(spec.slot_name for spec in DEEPSEEK_V4_EXPERT_FIELDS), "slot_state")


def _slot_bytes() -> int:
    return sum(field.expert_bytes for field in DEEPSEEK_V4_EXPERT_FIELDS)


@dataclass(frozen=True)
class ExpertOffloadPlan:
    """One rank-local slot bank shared by all hidden layers."""

    ranks: int
    layers: int
    local_experts: int
    slots: int

    @property
    def slot_bytes(self) -> int:
        return _slot_bytes()

    @classmethod
    def resolve(
        cls, *, ranks: int, num_hidden_layers: int, n_routed_experts: int,
        expert_slots: int = 0, expert_cache_bytes: int = 0,
    ) -> ExpertOffloadPlan:
        if any(type(n) is not int or n < 0 for n in (expert_slots, expert_cache_bytes)):
            raise ValueError("Expert slots and cache bytes must be nonnegative integers")
        if expert_slots and expert_cache_bytes:
            raise ValueError("Expert slots and cache bytes are mutually exclusive")
        if type(ranks) is not int or ranks not in (2, 4, 8):
            raise ValueError("DeepSeekV4 expert offload requires 2, 4, or 8 devices")
        if any(type(n) is not int or n < 1 for n in (num_hidden_layers, n_routed_experts)):
            raise ValueError("num_hidden_layers and n_routed_experts must be positive integers")
        if n_routed_experts % ranks:
            raise ValueError(f"n_routed_experts={n_routed_experts} must be divisible by EP size {ranks}")
        local_experts = n_routed_experts // ranks
        slots = expert_cache_bytes // _slot_bytes() if expert_cache_bytes else expert_slots
        limit = num_hidden_layers * local_experts
        if not local_experts <= slots <= limit:
            raise ValueError(f"Expert slot count must be in [{local_experts}, {limit}], got {slots}")
        return cls(ranks=ranks, layers=num_hidden_layers, local_experts=local_experts, slots=slots)
