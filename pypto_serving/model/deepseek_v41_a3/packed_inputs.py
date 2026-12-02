# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare immutable packed positions and cache indices before the device lane binds request slots."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class InputRow:
    request_id: str
    partition: int
    start: int
    length: int
    terminal: bool
    tokens: tuple[int, ...] = ()


class PackedInputs:
    """Own the host tensors for one DP group's invocation."""

    def __init__(self, packed, rows, decode):
        from models.deepseek_v4_1_flash_a3.utils import paged_slots, window_metadata

        self.rows = tuple(rows if decode else sorted(rows, key=lambda row: -row.length))
        self.capacity = packed.capacities[int(decode)]
        self.count = sum(row.length for row in rows)
        if self.count > self.capacity or len(rows) > packed.slots:
            raise ValueError("packed input exceeds A3 artifact capacity")
        template = packed.graphs.host_io["idle_inputs"][0]
        self.table = torch.full_like(template["c1a_index_block_table"], -1)
        self.half = torch.full_like(template["c2a_index_block_table"], -1)
        self.state = torch.full_like(template["state_block_table"], -1)
        self.logit_rows = torch.full((16,), -1, dtype=torch.int32)
        self.sampled = []
        positions, owners, offsets = [], [], [0]
        for i, row in enumerate(self.rows):
            end = row.start + row.length
            pages = (end + 127) // 128
            compressed_pages = (end // 2 + 127) // 128
            self.table[i, :pages] = torch.arange(pages, dtype=self.table.dtype)
            self.half[i, :compressed_pages] = self.table[i, :compressed_pages]
            positions.extend(range(row.start, end))
            owners.extend([i] * row.length)
            offsets.append(len(positions))
            if row.terminal:
                self.logit_rows[len(self.sampled)] = len(positions) - 1
                self.sampled.append((row.request_id, len(positions) - 1))
        self.positions = torch.tensor(positions, dtype=torch.int32)
        self.owners = torch.tensor(owners, dtype=torch.int32)
        self.starts = torch.tensor(offsets + [self.count] * (packed.slots - len(rows)), dtype=torch.int32)
        self.slots, self.window, _ = window_metadata(self.positions, self.owners, self.table)
        self.compressed = paged_slots(self.positions, self.owners, self.half, 128, 2, True)
        self.embedding = None
        if not decode:
            tokens = torch.tensor([token for row in self.rows for token in row.tokens], dtype=torch.int64)
            self.embedding = self.pad(packed.graphs.weights.lookup_rows(tokens), 0)

    def pad(self, value, fill=-1):
        result = value.new_full((self.capacity, *value.shape[1:]), fill)
        result[:self.count] = value
        return result

    def bind(self, packed, group, decode):
        from models.deepseek_v4_1_flash_a3.config import FLASH
        from models.deepseek_v4_1_flash_a3.utils import prepare_decode_inputs

        graphs = packed.graphs
        records = {record.handle.request_id: (record, tokens) for record, tokens in group}
        handles, lookups, ids, bases = {}, [], [], []
        for i, row in enumerate(self.rows):
            record, tokens = records[row.request_id]
            handle = record.handle
            end = row.start + row.length
            if (handle.dp != row.partition or record.committed != row.start or len(tokens) != row.length
                    or (not decode and tokens != row.tokens) or (end >= record.prompt_length) != row.terminal):
                raise ValueError("prepared A3 graph rows differ from the live request")
            base = handle.slot * packed._pages_per_slot
            bases.append(base)
            pages = (end + 127) // 128
            record.pages.extend(range(base + len(record.pages), base + pages))
            self.table[i, :pages] += base
            self.half[i, :(end // 2 + 127) // 128] += base
            self.state[i, 0] = handle.slot
            handles[row.request_id] = handle
            ids.extend(tokens)
            lookups.append(graphs.engram.lookup(tokens, row.length, row.start, request_id=handle))

        offsets = torch.tensor(bases, dtype=torch.int64)[self.owners.long()] * 128
        slots = self.pad(self.slots + offsets)
        compressed = self.pad(torch.where(self.compressed >= 0, self.compressed + offsets, self.compressed))
        window = self.pad(torch.where(self.window >= 0, self.window + offsets.int()[:, None], self.window))
        embedding = self.embedding
        if decode:
            embedding = self.pad(graphs.weights.lookup_rows(torch.tensor(ids, dtype=torch.int64)), 0)
        initial = torch.zeros((self.capacity, FLASH.hc_mult), dtype=torch.float32)
        initial[:, 0] = 1
        lookup = torch.cat(lookups, dim=1)
        engram = lookup.new_zeros((lookup.shape[0], self.capacity, lookup.shape[2]))
        engram[:, :self.count] = lookup
        values = dict(graphs.host_io["idle_inputs"][int(decode)])
        values.update(embedding=embedding, initial_pre=initial, engram_lookup=engram,
                      logit_rows=self.logit_rows, c2a_index_block_table=self.half,
                      c1a_index_block_table=self.table, state_block_table=self.state,
                      c1a_compressed_slots=slots, c2a_compressed_slots=compressed)
        for name, field in (("window_slots", slots), ("window_indices", window),
                            ("position_ids", self.pad(self.positions)), ("token_to_req_indices", self.pad(self.owners)),
                            ("query_start_loc", self.starts)):
            values[name] = torch.stack((field, field))
        if decode:
            values.update(freqs_cos=graphs.rope_tables[0], freqs_sin=graphs.rope_tables[1])
            values = prepare_decode_inputs(values)
        else:
            order = self.pad(torch.arange(self.count, dtype=torch.int32))
            values.update(counts=torch.tensor([self.count, self.count], dtype=torch.int32),
                          identity_rows=order, replay_rows=order)
        return values, [(handles[rid], source) for rid, source in self.sampled], self.count


def prepare_inputs(packed, rows, decode):
    groups = {}
    for row in rows:
        groups.setdefault(row.partition, []).append(row)
    return {dp: PackedInputs(packed, group, decode) for dp, group in groups.items()}
