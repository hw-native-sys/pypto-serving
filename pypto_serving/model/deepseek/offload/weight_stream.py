# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read rank-local routed expert fields into Host windows during worker startup."""

from __future__ import annotations

import io
import operator
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager

import torch

from pypto_serving.model.common.weights.nz import pack_nz

from ..weight_loader import DeepSeekV4WeightStore, deepseek_v4_local_expert_ids
from . import config


class ExpertShardStream(io.RawIOBase):
    """Pack one field in layer-major, local-expert order as the Host window is filled."""

    def __init__(
        self, store: DeepSeekV4WeightStore, layers: int, ids: tuple[int, ...],
        field: config.ExpertFieldSpec,
    ) -> None:
        super().__init__()
        self._raw: dict[str, torch.Tensor] = {}
        self._packed_index: int | None = None
        self._packed: torch.Tensor | None = None
        self._layer_bytes = len(ids) * field.expert_bytes
        self._nbytes = layers * self._layer_bytes
        self._position = 0
        self._store = store
        self._ids = ids
        self._field = field

    def readable(self) -> bool:
        return not self.closed

    def seekable(self) -> bool:
        return not self.closed

    def tell(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed expert shard")
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        current = self.tell()
        offset = operator.index(offset)
        if whence == io.SEEK_CUR:
            offset += current
        elif whence == io.SEEK_END:
            offset += self._nbytes
        elif whence != io.SEEK_SET:
            raise ValueError("Invalid expert shard seek origin")
        if offset < 0:
            raise ValueError("Negative expert shard offset")
        if offset // self._field.expert_bytes != self._packed_index:
            self._clear_packed()
        self._position = offset
        return offset

    def _clear_packed(self) -> None:
        self._packed = None
        self._packed_index = None

    def _pack(self, index: int) -> torch.Tensor:
        if self._packed_index == index and self._packed is not None:
            return self._packed
        layer, local = divmod(index, len(self._ids))
        prefix = f"layers.{layer}"
        name = f"{prefix}.ffn.experts.{self._ids[local]}.{self._field.rule.source}"
        if name not in self._raw:
            # Group safetensors opens by shard. Keep at most one rank/layer field mapped.
            self._raw.clear()
            self._raw = self._store.load_many([
                f"{prefix}.ffn.experts.{expert}.{self._field.rule.source}" for expert in self._ids
            ])
        tensor = self._raw[name]
        if tuple(tensor.shape) != self._field.tail_shape:
            raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {self._field.tail_shape}")
        tensor = tensor.to(device="cpu", dtype=self._field.rule.dtype)
        self._packed = pack_nz(tensor) if self._field.rule.pack_nz else tensor.contiguous()
        self._packed_index = index
        return self._packed

    def readinto(self, buffer) -> int:
        start = self.tell()
        with memoryview(buffer).cast("B") as target:
            end = min(start + len(target), self._nbytes)
            while self._position < end:
                index, offset = divmod(self._position, self._field.expert_bytes)
                with memoryview(self._pack(index).numpy()).cast("B") as packed:
                    count = min(end - self._position, len(packed) - offset)
                    dest = self._position - start
                    target[dest:dest + count] = packed[offset:offset + count]
                self._position += count
                if self._position % self._field.expert_bytes == 0:
                    self._clear_packed()
                if self._position % self._layer_bytes == 0:
                    self._raw.clear()
        return self._position - start

    def close(self) -> None:
        self._raw.clear()
        self._clear_packed()
        super().close()


WindowSources = dict[str, Sequence[torch.Tensor | ExpertShardStream]]


@contextmanager
def open_window_sources(
    store: DeepSeekV4WeightStore, plan: config.ExpertOffloadPlan, weights: Mapping[str, torch.Tensor],
) -> Iterator[WindowSources]:
    """Expose rank-local 2D sidecar views or keep lazy shards open through domain creation."""
    fields = config.DEEPSEEK_V4_EXPERT_FIELDS
    windows: WindowSources = {}
    if any(name in weights for name in config.ROUTED_FIELDS):
        experts = plan.layers * plan.local_experts
        for field in fields:
            source = weights.get(field.name)
            shape = (plan.ranks, *field.shape_for(experts))
            if (
                source is None or source.shape != shape or source.dtype != field.torch_dtype
                or source.device.type != "cpu" or not source.is_contiguous()
            ):
                raise ValueError(
                    f"{field.name} requires a contiguous CPU {field.torch_dtype} tensor of shape {shape}"
                )
            windows[field.name] = source.view(plan.ranks, *field.flat_shape_for(experts)).unbind()
        yield windows
        return

    local_ids = [
        deepseek_v4_local_expert_ids(
            rank=rank, ranks=plan.ranks, n_routed_experts=plan.ranks * plan.local_experts,
        )
        for rank in range(plan.ranks)
    ]
    with ExitStack() as streams:
        for field in fields:
            windows[field.name] = [
                streams.enter_context(ExpertShardStream(store, plan.layers, ids, field)) for ids in local_ids
            ]
        yield windows
