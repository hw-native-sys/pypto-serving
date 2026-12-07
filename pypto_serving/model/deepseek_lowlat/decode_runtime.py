# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Own native K5 input banks, prefill history and resident resources."""

from math import prod

import torch
from pypto.runtime import ReadOnlyHostTensor

from .decoding import validate_native_capacity
from .native_frames import HOST_SHAPES, NativeFrames, NativeState, allocate_native_hosts
from .task_args import DTYPES, borrow_view, parameter_rows


STATIC_FILLS = {
    "s_sampling_temperatures": 0, "s_sampling_top_ks": 1, "s_sampling_seeds": 0,
    "s_num_tokens_per_owner": 6, "s_bridge_markov_ids": 0,
    "s_logit_row_indices": 0, "m_logit_row_indices": -1,
    "m_num_sampled": 1, "m_next_prefill_tokens": 0,
}


class NativeRuntime:
    def __init__(self, programs, *, frame_count=1):
        self.programs = programs
        self.rows = parameter_rows(programs.native_metadata[1])
        self.inputs = NativeInputs(programs.native_metadata[1])
        self.history = NativeHistorySeed()
        self.hosts = allocate_native_hosts(frame_count)
        self.common, self.outputs = {}, [{} for _ in range(frame_count)]
        self.frames = None
        self._frame_anchor_count = None
        self.state = None
        self.next_epoch = 1
        self.static = {}
        for name, fill in STATIC_FILLS.items():
            row = self.rows[name]
            self.static[name] = torch.full(row["shape"], fill, dtype=DTYPES[row["dtype"]]).share_memory_()
        self.static["s_logit_row_indices"][:] = torch.arange(6, dtype=torch.int32)
        self.static["m_logit_row_indices"][:, :5] = torch.arange(5, dtype=torch.int32)

    @property
    def inherited(self):
        return (*self.inputs.inherited, self.history.host, *self.static.values(),
                *(value for frame in self.hosts for value in frame.values()),
                *self.programs.draft_weights.inherited)

    def _shape(self, name):
        shape = self.rows[name]["shape"]
        if name in self.inputs.banks:
            return (4, self.inputs.MAX_ANCHORS, *shape[2:])
        if shape is None or any(size <= 0 for size in shape):
            raise ValueError("native dynamic parameter has no explicit allocation plan: "+name)
        return tuple(shape)

    def planned_extra_bytes(self, target_bindings):
        result = [self.programs.draft_weights.bytes_for_rank(rank) for rank in range(8)]
        for name, row in self.rows.items():
            if name in HOST_SHAPES or name in self.programs.draft_weights.hosts:
                continue
            if (name.startswith("s_") and name not in STATIC_FILLS
                    and name[2:] in target_bindings and row["direction"] != "Out"):
                continue
            shape = self._shape(name)
            size = prod(shape[1:])*torch.empty((), dtype=DTYPES[row["dtype"]]).element_size()
            for rank in range(shape[0]):
                result[rank] += size*(len(self.outputs) if row["direction"] == "Out" else 1)
        return result

    def allocate(self, runner):
        if self.state is not None or (self.frames is not None and not self.frames.idle()):
            raise RuntimeError("cannot replace native bindings while a request or frame is active")
        self.frames = None
        self._frame_anchor_count = None
        self.arena, self.worker, self.config = runner.arena, runner.worker, runner.run_config
        self.common = self.programs.draft_weights.upload(self.arena)
        aliases = {**runner.weights.owners, **runner.cache.owners, **runner.decode_bindings}
        for name, row in self.rows.items():
            if name in self.common or name in HOST_SHAPES:
                continue
            if row["direction"] == "Out":
                for outputs in self.outputs:
                    outputs[name] = self.arena.allocate(self._shape(name), DTYPES[row["dtype"]])
            elif name.startswith("s_") and name not in STATIC_FILLS and name[2:] in aliases:
                owner = aliases[name[2:]]
                expected = row["shape"]
                if (len(owner.shape) != len(expected) or owner.dtype != DTYPES[row["dtype"]]
                        or any(want >= 0 and got != want for got, want in zip(owner.shape, expected))):
                    raise ValueError("native shared target alias differs from actual metadata: "+name)
                self.common[name] = owner
            else:
                self.common[name] = self.arena.allocate(self._shape(name), DTYPES[row["dtype"]])
        for name, host in self.static.items():
            self.arena.copy(self.common[name], host)
        self.arena.copy(self.common["d_block_tables"], self.inputs.tables)
        # Unknown inputs must never receive a guessed all-zero initializer.
        allowed = (set(self.inputs.banks) | set(STATIC_FILLS)
                   | {"d_block_tables", "d_kv_caches", "s_history_ring", "s_request_state"})
        for name, row in self.rows.items():
            if (row["direction"] != "Out" and name not in self.programs.draft_weights.hosts
                    and not (name.startswith("s_") and name[2:] in aliases) and name not in allowed):
                raise ValueError("native input has no actual source: "+name)

    def start(self, *, context, generation, token, rope_cos, rope_sin):
        if self.frames is not None and not self.frames.idle():
            raise RuntimeError("cannot initialize a request while native frames remain owned")
        if self.state is not None or not 0 < self.next_epoch < 2**31-2048:
            raise RuntimeError("native request still active or communication epoch exhausted")
        if context.max_output_tokens == 1:
            return
        count = self.inputs.prepare_banks(prompt_tokens=context.prompt_tokens,
                                          max_output_tokens=context.max_output_tokens,
                                          rope_cos=rope_cos, rope_sin=rope_sin)
        banks = self.inputs.upload_banks(self.arena, self.common, count)
        for rank, shard in enumerate(self.common["d_kv_caches"].shards):
            host = self.inputs.zero_draft_cache
            self.worker.copy_to(shard.data_ptr, host.data_ptr(), host.numel()*host.element_size(), worker_id=rank)
        # The complete seed includes the unused zero rows of the rank-zero ring.
        seed = self.history.ready(prompt_length=context.prompt_tokens, generation=generation)
        for rank, shard in enumerate(self.common["s_history_ring"].shards):
            host = seed if rank == 0 else self.inputs.zero_history
            self.worker.copy_to(shard.data_ptr, host.data_ptr(), host.numel()*host.element_size(), worker_id=rank)
        state = NativeState(self.next_epoch, context.prompt_tokens-1, context.max_output_tokens-1, token)
        for rank in range(8):
            self.inputs.state[rank] = torch.tensor(tuple(vars(state).values()), dtype=torch.int64)
        self.arena.copy(self.common["s_request_state"], self.inputs.state)
        # All owners and programs are fixed at allocation. Only the bank view
        # extent can change between requests, and the idle check above fences
        # all previous output and metadata leases.
        if self.frames is None or self._frame_anchor_count != count:
            self.frames = NativeFrames(
                self.worker, {c: p.compiled for c, p in self.programs.native.items()},
                self.programs.native_metadata, {**self.common, **banks}, self.outputs, self.hosts, self.config,
            )
            self._frame_anchor_count = count
        self.state = state

    def commit(self, packet):
        self.state = packet.state
        self.next_epoch = packet.state.epoch

    def release(self):
        if self.frames is not None and not self.frames.idle():
            raise RuntimeError("native frame has not retired before request release")
        self.state = None
        self.history.release()


class NativeInputs:
    MAX_ANCHORS = 2047

    def __init__(self, metadata):
        rows = parameter_rows(metadata)
        self.banks = {}
        for name, row in rows.items():
            if name.startswith("d_") and name.endswith("_bank"):
                shape = row["shape"]
                if shape[:2] != [4, -1] or any(n <= 0 for n in shape[2:]):
                    raise ValueError("unexpected native metadata bank geometry")
                self.banks[name] = torch.zeros((4, self.MAX_ANCHORS, *shape[2:]),
                                               dtype=DTYPES[row["dtype"]]).share_memory_()
        if len(self.banks) != 10:
            raise ValueError("all ten actual drafter metadata fields are required")
        self.tables = torch.empty((4, 3, 1, 32768), dtype=torch.int32).share_memory_()
        logical = torch.arange(32768, dtype=torch.int32)
        for owner in range(4):
            for layer in range(3):
                self.tables[owner, layer, 0] = owner*48+(logical+7*layer)%6
        self.state = torch.zeros((8, 4), dtype=torch.int64).share_memory_()
        self.zero_history = torch.zeros((136, 12288), dtype=torch.bfloat16).share_memory_()
        self.zero_draft_cache = torch.zeros((3, 512, 32, 1, 512), dtype=torch.bfloat16).share_memory_()

    @property
    def inherited(self):
        return (*self.banks.values(), self.state, ReadOnlyHostTensor(self.tables),
                ReadOnlyHostTensor(self.zero_history), ReadOnlyHostTensor(self.zero_draft_cache))

    def prepare_banks(self, *, prompt_tokens, max_output_tokens, rope_cos, rope_sin):
        capacity = len(rope_cos)
        validate_native_capacity(prompt_tokens=prompt_tokens, max_output_tokens=max_output_tokens,
                                 physical_capacity=capacity)
        count = max_output_tokens-1
        if not 1 <= count <= self.MAX_ANCHORS:
            raise ValueError("no native parent is needed for a prefill-only request")
        if (rope_cos.shape != rope_sin.shape or rope_cos.shape[1:] != (64,)
                or rope_cos.dtype != torch.bfloat16 or rope_sin.dtype != torch.bfloat16):
            raise ValueError("native banks require exact uncompressed BF16 RoPE rows")
        anchors = torch.arange(prompt_tokens-1, prompt_tokens-1+count, dtype=torch.int64)
        context_count = (anchors+1).clamp(max=128)
        first = anchors+1-context_count
        columns = torch.arange(128, dtype=torch.int64)
        local = torch.full((count, 4, 128), -1, dtype=torch.int32)
        local[:, 0] = torch.where(columns[None, :] < context_count[:, None],
                                  first[:, None]+columns[None, :], -1).to(torch.int32)
        local[:, 1:, 0] = 0
        context_slots = torch.full((count, 3, 4, 128), -1, dtype=torch.int64)
        query = torch.zeros((count, 4, 20), dtype=torch.int32)
        query_slots = torch.full((count, 3, 4, 20), -1, dtype=torch.int64)
        for owner in range(4):
            position = local[:, owner].to(torch.int64)
            safe = position.clamp(min=0)
            query[:, owner, :5] = ((anchors if owner == 0 else torch.zeros_like(anchors))[:, None]
                                       +torch.arange(1, 6)[None, :]).to(torch.int32)
            query_position = query[:, owner, :5].to(torch.int64)
            for layer in range(3):
                table = self.tables[owner, layer, 0].to(torch.int64)
                context_slots[:, layer, owner] = torch.where(position >= 0,
                                                             table[safe//32]*32+safe%32, -1)
                query_slots[:, layer, owner, :5] = table[query_position//32]*32+query_position%32
        group_context, group_query = local.reshape(count, 512), query.reshape(count, 80)
        values = {"d_context_group_position_ids_bank": group_context,
                  "d_context_group_slot_mapping_bank": context_slots.reshape(count, 3, 512),
                  "d_query_group_position_ids_bank": group_query,
                  "d_query_group_slot_mapping_bank": query_slots.reshape(count, 3, 80)}
        for suffix, table in (("cos", rope_cos), ("sin", rope_sin)):
            def rope(positions):
                flat = positions.clamp(min=0).to(torch.int64).reshape(-1)
                return table.index_select(0, flat).reshape(*positions.shape, 64)
            values["d_context_group_freqs_"+suffix+"_bank"] = rope(group_context)
            values["d_query_group_freqs_"+suffix+"_bank"] = rope(group_query)
            per_owner = rope(query).permute(1, 0, 2, 3)
            host = self.banks["d_query_freqs_"+suffix+"_bank"]
            host[:, :count].copy_(per_owner)
        for name, value in values.items():
            self.banks[name][:, :count].copy_(value.unsqueeze(0).expand(4, *value.shape))
        return count

    def upload_banks(self, arena, destinations, count):
        if type(count) is not int or not 1 <= count <= self.MAX_ANCHORS:
            raise ValueError("invalid native bank extent")
        result = {}
        for name, host in self.banks.items():
            shape = (4, count, *host.shape[2:])
            view = borrow_view(arena.worker, destinations[name], shape)
            for rank, shard in enumerate(view.shards):
                source = host[rank, :count]
                arena.worker.copy_to(shard.data_ptr, source.data_ptr(), source.numel()*source.element_size(),
                                     worker_id=rank)
            result[name] = view
        return result


class NativeHistorySeed:
    def __init__(self):
        self.host = torch.zeros((136, 12288), dtype=torch.bfloat16).share_memory_()
        self.generation = None
        self.positions = {}

    def begin(self, generation):
        if self.generation is not None or type(generation) is not int or generation <= 0:
            raise RuntimeError("history seed requires an idle positive generation")
        self.host.zero_()
        self.positions.clear()
        self.generation = generation

    def capture(self, worker, owner, positions, *, prompt_length, generation):
        if generation != self.generation:
            raise RuntimeError("history capture belongs to a different generation")
        if (not isinstance(positions, torch.Tensor) or positions.dtype != torch.int64
                or positions.device.type != "cpu" or positions.ndim != 2 or positions.shape[0] != 8
                or tuple(owner.shape) != (8, positions.shape[1], 12288)
                or owner.dtype != torch.bfloat16 or owner.worker_ids != tuple(range(8))):
            raise ValueError("history seed requires the actual CP8 position/tap layout")
        if type(prompt_length) is not int or prompt_length <= 0:
            raise ValueError("a positive real prompt length is required")
        first = max(0, prompt_length-128)
        selected = []
        seen = set()
        # Validate the complete capture plan before touching the shared seed.
        for rank, rank_positions in enumerate(positions.tolist()):
            for row, position in enumerate(rank_positions):
                if position == -1:
                    continue
                if not 0 <= position < prompt_length or position in seen:
                    raise ValueError("invalid/duplicate CP tap position")
                seen.add(position)
                if position >= first:
                    selected.append((rank, row, position))
        offset = 0
        row_bytes = 12288*2
        while offset < len(selected):
            rank, row, position = selected[offset]
            count = 1
            while offset+count < len(selected):
                nr, r, p = selected[offset+count]
                if nr != rank or r != row+count or p != position+count or position%128+count >= 128:
                    break
                count += 1
            shard = owner.shards[rank]
            worker.copy_from(self.host.data_ptr()+position%128*row_bytes,
                             shard.data_ptr-shard.byte_offset, count*row_bytes,
                             src_offset=shard.byte_offset+row*row_bytes, worker_id=rank)
            for index in range(count):
                self.positions[(position+index)%128] = position+index
            offset += count

    def ready(self, *, prompt_length, generation):
        expected = {position%128: position for position in range(max(0, prompt_length-128), prompt_length)}
        if generation != self.generation or self.positions != expected:
            raise RuntimeError("history seed does not cover the final real prompt positions")
        if not torch.isfinite(self.host.float()).all():
            raise ValueError("prefill history taps contain nonfinite values")
        return self.host

    def release(self):
        self.generation = None
        self.positions.clear()
