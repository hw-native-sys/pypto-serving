# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host protocols for decode reservations, retirement and prefix restore."""

from dataclasses import dataclass
import msgspec

from pypto_serving.serving.memory.protocol import CachePageIdentity, GroupPageRange


@dataclass(frozen=True)
class DecodeReservation:
    """Lowlat-only physical execution plan for one native parent."""

    reservation_id: int
    request_id: str
    generation: int
    cycles: int
    max_output_tokens: int
    physical_input_end: int
    remaining_lower_bound: int
    frame_id: int

    def __post_init__(self):
        values = (
            self.reservation_id, self.generation, self.cycles, self.max_output_tokens,
            self.physical_input_end, self.remaining_lower_bound, self.frame_id,
        )
        if (
            any(type(value) is not int for value in values)
            or not isinstance(self.request_id, str) or not self.request_id
            or self.reservation_id <= 0 or self.generation <= 0 or self.cycles <= 0
            or self.max_output_tokens <= 0 or self.physical_input_end <= 0
            or self.remaining_lower_bound <= 0 or self.frame_id < 0
            or self.max_output_tokens > self.remaining_lower_bound
        ):
            raise ValueError("invalid lowlat decode reservation")


class LowlatDecodeExtension(msgspec.Struct, frozen=True):
    """Native retirement data consumed by the lowlat execution policy."""

    retired_reservation_ids: tuple[int, ...]
    execution_receipts: tuple[bytes, ...]


def encode_decode_extension(extension: LowlatDecodeExtension) -> bytes:
    return msgspec.msgpack.encode(extension)


def decode_decode_extension(payload: bytes) -> LowlatDecodeExtension:
    return msgspec.msgpack.decode(payload, type=LowlatDecodeExtension)


def encode_reservation(reservation: DecodeReservation) -> bytes:
    return msgspec.msgpack.encode(reservation.__dict__)


def decode_reservation_payload(payload: bytes) -> DecodeReservation:
    return msgspec.msgpack.decode(payload, type=DecodeReservation)


@dataclass(frozen=True)
class NativeDecodeRetirement:
    reservation_id: int
    request_id: str
    generation: int
    physical_input_start: int
    physical_input_end: int
    advances: tuple[int, ...]
    accepted_drafts: tuple[int, ...]
    raw_output_tokens: int
    remaining_output_tokens: int
    next_epoch: int


@dataclass(frozen=True)
class RetirementEnvelope:
    retirement: NativeDecodeRetirement
    version: int = 1


def encode_retirement(receipt):
    return msgspec.msgpack.encode(RetirementEnvelope(receipt))


def decode_retirement(payload):
    envelope = msgspec.msgpack.decode(payload, type=RetirementEnvelope)
    if envelope.version != 1:
        raise ValueError("Unsupported lowlat retirement version")
    return envelope.retirement


def choose_native_parent(remaining, pending):
    """Return cycles and conservative remaining, or no legal admission.

    Pending reservations own their maximum output until physical retirement.
    A successor is admitted only behind a two-cycle parent with24real tokens
    still available. Algorithm K remains5; each parent is a separate step.
    """
    if type(remaining) is not int or remaining < 0 or len(pending) > 2:
        raise ValueError("invalid native remaining/pending accounting")
    if not remaining or len(pending) == 2:
        return None
    if pending:
        first = pending[0]
        if first.cycles != 2 or remaining < 24:
            return None
        available = remaining - first.max_output_tokens
        return (2, available) if available >= 12 else None
    return (2 if remaining >= 7 else 1, remaining)


def validate_native_retirement(
    receipt, reservation, *, previous_input_end, previous_raw_outputs, max_output_tokens, actual_token_count
):
    """Validate physical publication independently of optimistic scheduler cursors."""
    if (
        receipt.reservation_id != reservation.reservation_id
        or receipt.request_id != reservation.request_id
        or receipt.generation != reservation.generation
        or receipt.physical_input_start != previous_input_end
        or not receipt.physical_input_start < receipt.physical_input_end <= reservation.physical_input_end
        or len(receipt.advances) != reservation.cycles
        or len(receipt.accepted_drafts) != reservation.cycles
        or any(type(a) is not int or not 0 <= a <= 5 for a in receipt.accepted_drafts)
        or any(
            advance != accepted + 1 for advance, accepted in zip(receipt.advances, receipt.accepted_drafts)
        )
        or receipt.physical_input_end - receipt.physical_input_start != sum(receipt.advances)
        or receipt.raw_output_tokens != actual_token_count
        or not 1 <= actual_token_count <= reservation.max_output_tokens
        or receipt.remaining_output_tokens != max_output_tokens - previous_raw_outputs - actual_token_count
        or receipt.remaining_output_tokens < 0
        or receipt.next_epoch <= reservation.cycles
    ):
        raise ValueError("native physical retirement does not close its reservation")


def validate_reservation(reservation):
    reservation.__post_init__()
    if (
        reservation.cycles not in (1, 2)
        or reservation.frame_id not in (0, 1)
        or (reservation.cycles == 2 and reservation.remaining_lower_bound < 7)
        or reservation.max_output_tokens != min(6 * reservation.cycles, reservation.remaining_lower_bound)
    ):
        raise ValueError("invalid native decode reservation")


@dataclass(frozen=True)
class PrefixResumeDescriptor:
    namespace: str
    request_id: str
    execution_generation: int
    hit_tokens: int
    replay_tokens: int
    mapping_version: int
    pages: tuple[CachePageIdentity, ...]
    valid_ranges: tuple[GroupPageRange, ...]
    tables: dict[str, tuple[int, ...]]

    def __post_init__(self):
        if (
            not self.namespace
            or not self.request_id
            or any(
                type(v) is not int
                for v in (
                    self.execution_generation,
                    self.hit_tokens,
                    self.replay_tokens,
                    self.mapping_version,
                )
            )
            or min(self.execution_generation, self.hit_tokens, self.mapping_version) <= 0
            or self.replay_tokens < 128
            or self.hit_tokens % 128
            or len(set(self.pages)) != len(self.pages)
        ):
            raise ValueError("invalid prefix resume descriptor")


def validate_native_capacity(*, prompt_tokens, max_output_tokens, physical_capacity):
    """Require full final-cycle lookahead; never switch to K0 with unproven speculative state."""
    if (any(type(v) is not int or v <= 0 for v in
            (prompt_tokens, max_output_tokens, physical_capacity)) or max_output_tokens > 2048):
        raise ValueError("invalid native request capacity")
    lookahead = 0 if max_output_tokens == 1 else 6
    if prompt_tokens+max_output_tokens+lookahead > physical_capacity:
        raise ValueError("native K5 needs six physical lookahead positions beyond the logical budget")
