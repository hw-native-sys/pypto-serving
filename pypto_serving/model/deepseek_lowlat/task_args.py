# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind generated lowlat arguments and stage prefill and decode metadata."""

import importlib
from math import ceil, prod

import torch
from pypto.runtime import StackedDeviceTensor

from pypto_serving.model.common.runner.task_args import TaskArgs

from .cache_capacity import TABLE_GROUPS


DTYPES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
}
HOST_PARAMETERS = frozenset({"num_tokens_per_owner"})


def frame_shape(name, shape, token_capacity):
    """Resolve request, checkpoint, CP-local and full-token axes separately."""
    result = list(shape)
    for axis, size in enumerate(result):
        if size != -1:
            continue
        if name == "query_start_loc":
            result[axis] = 2
        elif name == "state_checkpoint_ends":
            result[axis] = 1 if axis == 1 else ceil(token_capacity / 512)
        elif name.endswith("block_table"):
            result[axis] = 1
        elif name in ("position_ids_local", "local_request_ids", "dspark_target_hidden"):
            result[axis] = token_capacity // 8
        elif name in ("x_hc", "attn_stage", "x_out", "position_ids_full", "input_ids") or name.endswith(
            ("_freqs_cos", "_freqs_sin", "_slot_mapping_full")
        ):
            result[axis] = token_capacity
        else:
            raise ValueError(f"unknown dynamic lowlat frame axis: {name}/{axis}")
    return tuple(result)


def parameter_rows(metadata):
    rows = metadata.get("params", [])
    if not rows:
        raise ValueError("generated lowlat parameter metadata is required")
    result = {}
    for row in rows:
        name = row["name"].split("__ssa", 1)[0]
        if name in result or not {"dtype", "direction", "shape"} <= row.keys():
            raise ValueError(f"invalid or duplicate ABI parameter: {name}")
        if row["shape"] is not None and row.get("layout", "ND") != "ND":
            raise ValueError(f"lowlat M0 requires ND parameters: {name}")
        result[name] = row
    return result


def ordered_arguments(metadata, bindings):
    arguments = TaskArgs()
    for name, row in parameter_rows(metadata).items():
        if name not in bindings:
            raise ValueError(f"missing lowlat binding: {name}")
        value = bindings[name]
        expected = row["shape"]
        if expected is None:
            if type(value) is not int or row["dtype"] != "int32" or not -(2**31) <= value < 2**31:
                raise ValueError(f"{name} must be a scalar INT32")
        else:
            if name in HOST_PARAMETERS:
                if (
                    not isinstance(value, torch.Tensor)
                    or value.device.type != "cpu"
                    or not value.is_shared()
                    or not value.is_contiguous()
                    or list(value.shape) != expected
                    or value.dtype != DTYPES[row["dtype"]]
                ):
                    raise ValueError(f"{name} requires the pre-fork shared host control slot")
                arguments.add_arg(name, value)
                continue
            if not isinstance(value, StackedDeviceTensor):
                raise TypeError(f"{name} must be a Worker-owned rank-stacked tensor")
            if (
                len(value.shape) != len(expected)
                or any(want >= 0 and got != want for got, want in zip(value.shape, expected))
                or value.dtype != DTYPES[row["dtype"]]
                or value.worker_ids != tuple(range(8))
            ):
                raise ValueError(
                    f"lowlat ABI mismatch for {name}: {value.shape}/{value.dtype}, expected {row}"
                )
        arguments.add_arg(name, value)
    return arguments.build()


def borrow_view(worker, owner, shape):
    if shape[0] != owner.shape[0] or prod(shape) * torch.empty((), dtype=owner.dtype).element_size() > sum(
        s.nbytes for s in owner.shards
    ):
        raise ValueError("borrowed shape exceeds its owner")
    shards = [
        worker.view_tensor(shard, tuple(shape[1:]), worker_id=rank) for rank, shard in enumerate(owner.shards)
    ]
    return StackedDeviceTensor(shards, tuple(shape), owner.worker_ids)


class TensorArena:
    """Explicit owners; borrowed views are never freed independently."""

    def __init__(self, worker):
        self.worker = worker
        self.owners = []

    def allocate(self, shape, dtype):
        if shape[0] not in (4, 8) or any(size <= 0 for size in shape):
            raise ValueError(f"invalid rank-stacked allocation: {shape}")
        shards = []
        try:
            for rank in range(shape[0]):
                shards.append(self.worker.alloc_tensor(tuple(shape[1:]), dtype, worker_id=rank))
        except Exception:
            for rank, shard in enumerate(shards):
                self.worker.free_tensor(shard, worker_id=rank)
            raise
        owner = StackedDeviceTensor(shards, tuple(shape), tuple(range(shape[0])))
        self.owners.append(owner)
        return owner

    def upload(self, host):
        owner = self.allocate(tuple(host.shape), host.dtype)
        self.copy(owner, host)
        return owner

    def copy(self, owner, host):
        if tuple(host.shape) != tuple(owner.shape) or host.dtype != owner.dtype:
            raise ValueError("upload shape/dtype differs from its destination")
        for rank, shard in enumerate(owner.shards):
            source = host[rank].contiguous()
            self.worker.copy_to(
                shard.data_ptr, source.data_ptr(), source.numel() * source.element_size(), worker_id=rank
            )

    def close(self):
        first = None
        for owner in reversed(self.owners):
            try:
                self.worker.free_stacked_tensor(owner)
            except Exception as exc:
                first = first or exc
        self.owners.clear()
        if first is not None:
            raise first


TABLE_FIELDS = (*TABLE_GROUPS, "block_counts")
DECODE_FIELDS = (*TABLE_FIELDS, "logit_row_indices")


class DecodeTransferSlots:
    """Keep registered storage and its device contents distinct from request state."""

    def __init__(self, metadata):
        rows = parameter_rows(metadata)
        self.hosts = {}
        for name in DECODE_FIELDS:
            row = rows[name]
            shape = row["shape"]
            if shape is None or shape[0] != 8 or any(d <= 0 for d in shape):
                raise ValueError(f"decode transfer slot needs a fixed TP8 shape: {name}")
            self.hosts[name] = torch.zeros(tuple(shape), dtype=DTYPES[row["dtype"]]).share_memory_()
        self.readback = torch.empty((1,), dtype=torch.int32).share_memory_()
        self.generation = None
        self.busy = False
        self.poisoned = False
        self.uploaded_tables = set()
        self.program = None
        self.arena = self.destination = None

    @property
    def inherited(self):
        return [*self.hosts.values(), self.readback]

    def bind(self, arena, destination, bindings, metadata, program):
        if self.program is not None:
            raise RuntimeError("decode slots are already bound")
        ordered_arguments(metadata, bindings)
        # This constant has independent storage from the prefill profile.
        arena.copy(destination["logit_row_indices"], self.hosts["logit_row_indices"])
        self.arena, self.destination, self.program = arena, destination, program

    def acquire(self, generation, program):
        if self.poisoned or self.busy or self.program is not program or self.program is None:
            raise RuntimeError("decode slots are poisoned, busy, unbound or belong to another program")
        if type(generation) is not int or generation <= 0:
            raise ValueError("a positive request generation is required")
        if self.generation != generation:
            self.uploaded_tables.clear()
            self.generation = generation
        self.busy = True

    def stage_tables(self, tables, counts):
        """Update shared table owners also consumed through native target aliases."""
        if not self.busy or self.poisoned:
            raise RuntimeError("decode metadata requires a live transfer lease")
        sources = {**tables, "block_counts": counts}
        if set(sources) != set(TABLE_FIELDS):
            raise ValueError("decode requires all grouped block tables and counts")
        try:
            for name in TABLE_FIELDS:
                source, host = sources[name], self.hosts[name]
                if source.dtype != host.dtype or source.shape != host.shape or source.device.type != "cpu":
                    raise ValueError(f"invalid decode metadata source: {name}")
                if name not in self.uploaded_tables or not torch.equal(host, source):
                    host.copy_(source)
                    self.arena.copy(self.destination[name], host)
                    self.uploaded_tables.add(name)
        except Exception:
            self.poisoned = True
            raise

    def complete(self):
        if not self.busy or self.poisoned:
            raise RuntimeError("cannot release an incomplete or poisoned transfer lease")
        self.busy = False

    def poison(self):
        self.poisoned = True

    def invalidate_request(self):
        if self.busy:
            raise RuntimeError("request metadata remains leased")
        self.generation = None
        self.uploaded_tables.clear()

    def recover_after_prefill_failure(self):
        """Clear a prefill-only poison after all transfers are known idle."""
        if self.busy:
            raise RuntimeError("cannot recover decode transfers while a lease is active")
        self.poisoned = False
        self.generation = None
        self.uploaded_tables.clear()


class PrefillTransferSlots:
    """Reuse lib layouts; upload stable tables only when their source revision changes."""

    def __init__(self, programs, chunk_capacity):
        with programs.context():
            arena = importlib.import_module(
                "models.deepseek_v4_flash_lowlat.prefill_input_plan"
            ).TypedMetadataArena
        fields = {"query_start_loc", "state_checkpoint_ends", "position_ids_full",
                  "position_ids_local", "input_ids", "logit_row_indices"}
        tables, dynamic = [], []
        for name, row in parameter_rows(programs.prefill_metadata).items():
            if name not in fields and not name.endswith(
                    ("_block_table", "_slot_mapping_full", "_freqs_cos", "_freqs_sin")):
                continue
            if row["direction"] != "In" or row["shape"] is None:
                raise ValueError("Prefill upload fields require explicit input metadata")
            shape = frame_shape(name, row["shape"], chunk_capacity)
            spec = dict(name=name, per_rank_shape=list(shape[1:]),
                        dtype=str(DTYPES[row["dtype"]]).removeprefix("torch."))
            (tables if name.endswith("_block_table") else dynamic).append(spec)
        self.layouts = (arena(tables), arena(dynamic))
        self.names = frozenset(name for layout in self.layouts for name in layout.fields)
        self.roots, self.fields = {}, {}
        self.arena = None
        self.table_revision = None
        self.poisoned = False
        self.busy = False

    @property
    def inherited(self):
        return [root for layout in self.layouts for root in layout.roots.values()]

    @property
    def bytes_per_rank(self):
        return sum(layout.bytes_per_rank for layout in self.layouts)

    def bind(self, arena):
        if self.arena is not None:
            raise RuntimeError("Prefill metadata is already bound")
        self.arena = arena
        for index, layout in enumerate(self.layouts):
            for dtype, n in layout.elements.items():
                self.roots[index, dtype] = arena.allocate((8, n), dtype)
            for name, field in layout.fields.items():
                root = self.roots[index, field.dtype]
                shards = [arena.worker.view_tensor(shard, field.shape,
                    byte_offset=field.byte_offset, worker_id=rank) for rank, shard in enumerate(root.shards)]
                self.fields[name] = StackedDeviceTensor(shards, (8, *field.shape), root.worker_ids)
        return self.fields

    def stage(self, inputs, *, revision):
        if self.arena is None or self.busy or self.poisoned or revision is None:
            raise RuntimeError("Prefill metadata is unbound, busy, poisoned or unversioned")
        shapes = {}
        for name, owner in self.fields.items():
            host = inputs[name]
            if (host.device.type != "cpu" or host.dtype != owner.dtype
                    or len(host.shape) != len(owner.shape) or host.shape[0] != 8
                    or any(actual <= 0 or actual > maximum
                           for actual, maximum in zip(host.shape, owner.shape, strict=True))):
                raise ValueError("Prefill metadata exceeds its registered field: " + name)
            shapes[name] = tuple(host.shape)
        self.busy = True
        try:
            for index, layout in enumerate(self.layouts):
                if index == 0 and revision == self.table_revision:
                    continue
                for name, target in layout.views.items():
                    target[tuple(slice(0, size) for size in shapes[name])].copy_(inputs[name])
                for dtype, host in layout.roots.items():
                    self.arena.copy(self.roots[index, dtype], host)
            self.table_revision = revision
            return {name: owner if shapes[name] == tuple(owner.shape)
                    else borrow_view(self.arena.worker, owner, shapes[name])
                    for name, owner in self.fields.items()}
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self.busy = False

    def recover_after_stage_failure(self):
        """Invalidate partial table contents after a pre-submit copy failure."""
        if self.busy:
            raise RuntimeError("cannot recover prefill metadata while a copy lease is active")
        self.poisoned = False
        self.table_revision = None

    def poison(self):
        """Keep partial metadata unusable when paired recovery cannot complete."""
        self.poisoned = True
