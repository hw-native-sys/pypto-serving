# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""FIFO-local definitions for immutable decode block vectors."""
from dataclasses import dataclass
from typing import NamedTuple


class _Definition(NamedTuple):
    epoch: int
    partition: int
    handle: int
    acknowledged: bool


class DecodeGroupProducer:
    """Track definitions expected at the tail, not just the last ACKed state."""

    def __init__(self):
        self.current: dict[tuple[str, str], _Definition] = {}
        self.inflight: dict[int, list[tuple[tuple[str, str], _Definition]]] = {}

    def clear(self):
        self.current.clear()
        self.inflight.clear()

    def encode_row(self, request_id, partition, row, epochs, step_id):
        payload, handles = {}, {}
        for name, vector in row.items():
            key = request_id, name
            epoch = epochs.get(name)
            if epoch is None or not vector:
                self.current.pop(key, None)
                payload[name] = vector
                continue
            definition = self.current.get(key)
            if definition is None or definition.epoch != epoch or definition.partition != partition:
                definition = _Definition(epoch, partition, step_id, False)
                self.current[key] = definition
            handles[name] = definition.handle
            if not definition.acknowledged:
                payload[name] = vector
                self.inflight.setdefault(step_id, []).append((key, definition))
        return payload, handles

    def settle(self, step_id, installed):
        definitions = self.inflight.pop(step_id, ())
        if installed:
            for key, definition in definitions:
                if self.current.get(key) is definition:
                    self.current[key] = definition._replace(acknowledged=True)


@dataclass(frozen=True, slots=True)
class CheckedDecodeBlocks:
    """Immutable normalized vector from one runner validation namespace."""

    ids: tuple[int, ...]
    owner: object
    upper_bound: int

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def __getitem__(self, index):
        return self.ids[index]


class DecodeGroupConsumer:
    """One bank per FIFO input owner; in-flight batches hold immutable values."""

    def __init__(self):
        self.current: dict[tuple[str, str], tuple[int, int, CheckedDecodeBlocks]] = {}

    def capture(self, command):
        """Capture the FIFO-position definition; the runner consumes it later."""
        handles = getattr(command, "decode_group_versions", None)
        if not handles:
            self.current.clear()
            return {}
        definitions = {}
        for request in command.decode_requests:
            request_id = request.request_id
            row = request.block_ids_by_group
            versions = handles.get(request_id, {})
            for name in row.keys() - versions.keys():
                self.current.pop((request_id, name), None)
            for name, version in versions.items():
                key = request_id, name
                scope = version, request.cache_partition
                current = self.current.get(key)
                if name in row:
                    if current is not None and current[:2] != scope:
                        self.current.pop(key)
                    definitions[key] = scope
                elif current is not None and current[:2] == scope:
                    row[name] = current[2]
                # A missing definition remains missing; the runner reports it
                # in its ordinary row validation order.
        return definitions

    def install(self, expected, validated):
        if not expected or expected.keys() != validated.keys():
            return False
        for key, scope in expected.items():
            current = self.current.get(key)
            if current is not None and (current[:2] != scope or current[2] != validated[key]):
                return False
        for key, scope in expected.items():
            self.current.setdefault(key, (*scope, validated[key]))
        return True
