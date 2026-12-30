# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One versioned, bounded control representation; no native addresses reach Router."""

import hashlib
import json
import struct
import uuid

import msgspec

VERSION = 6
MAX_FRAME = 16 * 1024 * 1024
CLOSING_HEADER = "x-pypto-pd-closing"
MAX_RUNNING_HEADER = "x-pypto-pd-max-running-requests"
LINK_PENDING_HEADER = "x-pypto-pd-link-pending"
LINK_PEERS_HEADER = "x-pypto-pd-link-peers"
DECODE_RESERVATION = "decode_reservation"
PREFILL_REPLAY = "pd_prefill_replay"
PREFILL_REPLAY_UNCERTAIN = "pd_prefill_replay_uncertain"


class RequestCancelled(RuntimeError):
    """An explicit request abort, not cancellation of the control task."""

    code = "request_cancelled"


class NodeUnavailable(RuntimeError):
    """This node cannot admit new work; existing retirement remains allowed."""

    code = "pd_node_unavailable"


class CapacityExhausted(RuntimeError):
    """The receiver cannot reserve another active handoff or Decode request."""

    def __init__(self, message, *, stage=None):
        super().__init__(message)
        self.stage = stage


def digest(value):
    # Plans have only strings, integers, booleans and null. Encode them in
    # native code without building a Python dict for every copy. Preserve the
    # established ensure_ascii encoding for non-ASCII and DEL characters.
    if isinstance(value, Plan):
        data = msgspec.json.encode(value, order="sorted")
        if data.isascii() and b"\x7f" not in data:
            return hashlib.sha256(data).hexdigest()
    if isinstance(value, Continuation):
        # Tokens are pure ASCII integers (~100K-700K per request); encode them via
        # msgspec while keeping json.dumps on the tiny metadata fields so output is
        # byte-for-byte identical to the canonical sorted JSON representation.
        meta = json.dumps(
            msgspec.to_builtins({
                **({"cache_salt": value.cache_salt, "image_end": value.image_end} if value.cache_salt else {}),
                "config": value.config,
                "constraint": value.constraint,
                "parser": value.parser,
            }),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        hasher = hashlib.sha256()
        hasher.update(meta[:-1].encode())
        hasher.update(b',"tokens":')
        hasher.update(msgspec.json.encode(value.tokens))
        hasher.update(b"}")
        return hasher.hexdigest()
    return hashlib.sha256(json.dumps(msgspec.to_builtins(value), sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Component(msgspec.Struct, frozen=True):
    name: str
    group: str
    atomic: str
    final: bool = False
    replicated: bool = True


class Contract(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    adapter: str
    model: str
    layout: str
    components: tuple[Component, ...]

    def __post_init__(self):
        if (not self.components or len({c.name for c in self.components}) != len(self.components)
                or any(not c.replicated for c in self.components)):
            raise ValueError("PD requires unique replicated-page components")


class Topology(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Local allocation owners, grouped by replicated cache partition."""

    ranks: int
    groups: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        members = tuple(rank for group in self.groups for rank in group)
        if (type(self.ranks) is not int or self.ranks <= 0 or not self.groups
                or any(not group for group in self.groups)
                or any(type(rank) is not int for rank in members)
                or len(members) != self.ranks or set(members) != set(range(self.ranks))):
            raise ValueError("invalid replica partition/rank topology")

    @classmethod
    def for_tp(cls, ranks, tp):
        if (type(ranks) is not int or type(tp) is not int or ranks <= 0 or tp <= 0 or ranks % tp):
            raise ValueError("invalid ranks/TP configuration")
        return cls(ranks, tuple(tuple(range(start, start + tp)) for start in range(0, ranks, tp)))

    def partition(self, rank):
        if type(rank) is not int:
            raise ValueError("rank must be an integer")
        for partition, members in enumerate(self.groups):
            if rank in members:
                return partition
        raise ValueError("rank outside local topology")


class Node(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    node_id: str
    role: str
    boot: str
    contract: Contract
    registry: str
    topology: Topology
    provider: str = "mooncake"
    prefix: bool = True
    healthy: bool = True
    version: int = VERSION

    @property
    def key(self):
        return self.node_id, self.boot, self.registry

    def compatible(self, other):
        return (self.healthy and other.healthy and self.version == other.version == VERSION
                and {self.role, other.role} == {"prefill", "decode"}
                and self.provider == other.provider and self.contract == other.contract)


class Binding(msgspec.Struct, frozen=True, omit_defaults=True):
    request: str
    prefill: tuple[str, str, str]
    decode: tuple[str, str, str]
    input_digest: str
    retry_prefill: bool = False
    decode_input_digest: str = ""

    @classmethod
    def create(cls, p, d, payload):
        if not p.compatible(d):
            raise ValueError("incompatible PD nodes")
        return cls(uuid.uuid4().hex, p.key, d.key, digest(payload))

    def check(self, node, role):
        if getattr(self, role) != node.key or node.role != role:
            raise ValueError("request refers to a stale or different node")


class Prefix(msgspec.Struct, frozen=True):
    tokens: int
    alignment: int
    hashes: dict[str, list[bytes]]


class Continuation(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    tokens: tuple[int, ...]
    config: dict
    parser: dict | None
    constraint: dict | None
    cache_salt: bytes = b""
    image_end: int = 0

    def __post_init__(self):
        if self.cache_salt or self.image_end:
            if len(self.cache_salt) != 32 or not 0 < self.image_end <= len(self.tokens):
                raise ValueError("invalid image identity or prompt boundary")


class Placement(msgspec.Struct, frozen=True):
    request: str
    hit: int
    partition: int
    blocks: dict[str, tuple[int, ...]]
    state_slots: dict[str, int] = msgspec.field(default_factory=dict)


class Copy(msgspec.Struct, frozen=True):
    component: str
    source_rank: int
    destination_rank: int
    source_offset: int
    destination_offset: int
    length: int


class Plan(msgspec.Struct, frozen=True):
    binding: Binding
    continuation_digest: str
    chunk: int
    start: int
    end: int
    final: bool
    mapping: tuple[tuple[int, int], ...]
    copies: tuple[Copy, ...]
    units: tuple[tuple[int, str], ...]
    first_token: int | None = None
    valid_from: dict[str, int] = msgspec.field(default_factory=dict)


class Completion(msgspec.Struct, frozen=True):
    plan_digest: str
    completed: tuple[tuple[int, str], ...]

    def check(self, plan_digest, units):
        if (self.plan_digest != plan_digest or len(set(self.completed)) != len(self.completed)
                or set(self.completed) != set(units)):
            raise ValueError("incomplete or mismatched transfer completion")


async def send(writer, value):
    payload = msgspec.msgpack.encode(value)
    if len(payload) > MAX_FRAME:
        raise ValueError("PD control frame too large")
    writer.write(struct.pack("!I", len(payload)) + payload)
    await writer.drain()


async def receive(reader):
    size, = struct.unpack("!I", await reader.readexactly(4))
    if not 0 < size <= MAX_FRAME:
        raise ValueError("invalid PD control frame length")
    return msgspec.msgpack.decode(await reader.readexactly(size))


def decode(value, cls):
    return msgspec.convert(value, type=cls, strict=True)
