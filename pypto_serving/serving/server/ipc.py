# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lightweight IPC protocol for the engine↔worker boundary.

Replaces the old pickle-serialised full-graph path with
msgspec structs that ship only per-step deltas.  Prompt tokens and sampling
parameters are registered once per request (``NewRequestData``) and cached
inside the worker, so steady-state decode steps carry only:
  - per-request: last token, prev token, seq_len, block_ids
  - ~1 KB total instead of ~160 KB with the old full-graph pickle

Wire format: msgpack (msgspec), single encoded bytes object placed on the
existing ``multiprocessing.Queue``.  Switching the queue to a raw ``Pipe``
(Tier 2) is a drop-in swap at the ``encode_command`` / ``decode_command``
call sites.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Union

import msgspec

from pypto_serving.observability import pd_diag

# Sentinel for a decode input token the worker must resolve from its own cache.
# Under async (pipelined) scheduling the engine builds step N+1 before step N's
# sampled token is known, so it sends this placeholder and the worker substitutes
# the token it last sampled for that request.
PLACEHOLDER_TOKEN: int = -1
WORKER_INIT_FAILED: int = -1  # Primary cache capacity marker before the worker enters its loop.
MAX_CONTROL_PAYLOAD_BYTES: int = 16 << 20


# ---------------------------------------------------------------------------
# Request-scoped structs (engine → worker)
# ---------------------------------------------------------------------------

class NewRequestData(msgspec.Struct):
    """Full request data sent when a request is scheduled or restarted.

    The worker caches this and references it by ``request_id`` for the lifetime
    of the registration. ``prompt_token_ids`` includes committed tokens on a recompute restart.
    """

    request_id: str
    prompt_token_ids: list[int]
    temperature: float
    top_p: float
    top_k: int | None
    seed: int | None = None
    min_tokens: int = 0
    eos_token_id: int | None = None
    eos_token_ids: tuple[int, ...] | None = None
    initial_output_tokens: int = 0
    constraint_spec: dict[str, Any] | None = None
    # The target cache was adopted from a preinitialized cache lease.  This is
    # request metadata only; no device address or provider envelope crosses IPC.
    initialize_from_cache: bool = False
    # Tokens committed before this worker request was registered (PD adoption).
    initial_output_token_ids: tuple[int, ...] = ()
    # A successor may use the device result only when Host cannot replace it.
    allow_token_feedback: bool = False
    # Authoritative prefill length (prompt + replayed committed tokens). When set,
    # prompt_token_ids can stay empty (or carry only a prefix-cache slice) so
    # registration stays O(1) over IPC when prefix tokens are not needed.
    num_prompt_tokens: int | None = None

    @property
    def prompt_length(self) -> int:
        if self.num_prompt_tokens is not None:
            return self.num_prompt_tokens
        return len(self.prompt_token_ids)


class PrefillRequest(msgspec.Struct):
    """Per-request payload for a prefill (or chunked-prefill) step."""

    request_id: str
    # Token chunk to compute this step: prompt_token_ids[num_computed : num_computed+num_new]
    chunk_tokens: list[int]
    # Absolute position of the first token in this chunk (for RoPE).
    num_computed_tokens: int
    # KV-cache block table for this request (may grow step-over-step).
    block_ids: list[int]
    # Model-specific grouped cache tables (resolved worker-side to immutable tuples).
    block_ids_by_group: dict[str, Sequence[int]] = msgspec.field(default_factory=dict)
    # Append-only per-group page deltas relative to the worker's cached table.
    block_ids_delta_by_group: dict[str, list[int]] = msgspec.field(default_factory=dict)
    cache_partition: int | None = None
    # Absolute logical page -> retained physical page, only for entry history.
    read_block_ids_by_group: dict[str, dict[int, int]] = msgspec.field(default_factory=dict)
    checkpoint_ends: tuple[int, ...] = ()
    state_write_block_ids_by_group: dict[str, list[int]] = msgspec.field(default_factory=dict)
    checkpoint_block_ids_by_group: dict[str, dict[int, int]] = msgspec.field(default_factory=dict)
    prefix_cache_hit_tokens: int = 0


class DecodeRequest(msgspec.Struct):
    """Per-request payload for a decode step — delta only, no prompt tokens.

    Under async scheduling ``last_token`` may be ``PLACEHOLDER_TOKEN`` (-1): the
    engine scheduled this step before the prior step's token was sampled, so the
    worker substitutes the token it last committed for this request.
    """

    request_id: str
    # output_token_ids[-1] (the token to decode from), or PLACEHOLDER_TOKEN.
    last_token: int
    # Total tokens computed so far: num_prompt_tokens + len(output_token_ids).
    # Recomputed worker-side on the placeholder path (speculative decoders commit
    # a variable number of tokens per step, which the engine cannot know).
    seq_len: int
    # Full KV block table for this request.
    block_ids: list[int]
    # Model-specific grouped cache tables (resolved worker-side to immutable tuples).
    block_ids_by_group: dict[str, Sequence[int]] = msgspec.field(default_factory=dict)
    # Append-only per-group page deltas relative to the worker's cached table.
    block_ids_delta_by_group: dict[str, list[int]] = msgspec.field(default_factory=dict)
    cache_partition: int | None = None


# ---------------------------------------------------------------------------
# Step-level commands (engine → worker)
# ---------------------------------------------------------------------------

class StepCommand(msgspec.Struct, tag="step"):
    """One scheduling step: admits new requests and runs prefill + decode.

    ``new_requests`` is non-empty only when freshly admitted requests enter the
    running state.  During steady-state decode it is always empty, keeping the
    payload at ~1 KB regardless of prompt length or batch size.
    """

    new_requests: list[NewRequestData]
    prefill_requests: list[PrefillRequest]
    decode_requests: list[DecodeRequest]
    # Request IDs that finished last step; worker releases device resources.
    finished_request_ids: list[str]
    # Monotonic step counter, echoed back on StepResult. Cheap ordering guard for
    # the pipelined loop (the worker is FIFO, so results must return in order).
    step_id: int = 0


class ShutdownCommand(msgspec.Struct, tag="shutdown"):
    """Signals the worker to exit its busy-loop cleanly."""


class ProfileCommand(msgspec.Struct, tag="profile"):
    """Starts or stops the process-local SA profiler."""

    active: bool
    command_id: int = 0


class ControlCommand(msgspec.Struct, tag="control"):
    """Address-free control request to the worker that owns cache/device state."""

    command_id: int
    operation: str
    payload: bytes = b""


# Union used for the decoder — tag field ("type") discriminates.
Command = Union[StepCommand, ShutdownCommand, ProfileCommand, ControlCommand]


# ---------------------------------------------------------------------------
# Step result (worker → engine)
# ---------------------------------------------------------------------------

class StepResult(msgspec.Struct, tag="step"):
    """Sampled tokens returned after executing one step.

    Values are always ``list[int]``:
    - Standard decode: ``[token_id]`` (single element).
    - MTP / speculative: ``[t0, t1, ...]`` (multiple accepted tokens).

    The engine merges this back into the ``dict[str, int | list[int]]`` that
    ``scheduler.update_from_output`` expects.
    """

    new_tokens: dict[str, list[int]]
    error: str | None = None
    # Echoes the originating StepCommand.step_id (pipeline ordering guard).
    step_id: int = 0
    num_draft_tokens: dict[str, int] = msgspec.field(default_factory=dict)
    executor_fatal: bool = False

    def __getattr__(self, name):
        if name in ("worker_interval_ns", "decode_forward_ns"):
            return None
        if name in ("sample_ready_ns", "decode_sampling_ns"):
            return {}
        if name == "decode_sampling_fused":
            return False
        raise AttributeError(name)


class DiagnosticStepResult(StepResult):
    """StepResult carrying optional timing fields only when diagnostics are on."""

    worker_interval_ns: tuple[int, int] | None = None
    sample_ready_ns: dict[str, int] = msgspec.field(default_factory=dict)
    decode_forward_ns: tuple[int, int] | None = None
    decode_sampling_ns: dict[str, tuple[int, int]] = msgspec.field(default_factory=dict)
    decode_sampling_fused: bool = False


class ReleaseResult(msgspec.Struct, tag="release"):
    """Confirmed request releases, independent of this command's forward result."""

    request_ids: list[str]
    step_id: int


class ProfileResult(msgspec.Struct, tag="profile"):
    """Acknowledges a profile command after the worker has applied it."""

    active: bool
    error: str | None = None
    command_id: int = 0


class ControlResult(msgspec.Struct, tag="control"):
    """Ordered result for one :class:`ControlCommand`."""

    command_id: int
    payload: bytes = b""
    error: str | None = None


# ---------------------------------------------------------------------------
# Codec — thin wrappers so call sites are transport-agnostic
# ---------------------------------------------------------------------------

_cmd_encoder: msgspec.msgpack.Encoder = msgspec.msgpack.Encoder()
_cmd_decoder: msgspec.msgpack.Decoder = msgspec.msgpack.Decoder(Command)
_result_encoder: msgspec.msgpack.Encoder = msgspec.msgpack.Encoder()
_result_decoder: msgspec.msgpack.Decoder = msgspec.msgpack.Decoder(
    Union[DiagnosticStepResult, ReleaseResult]
)
_base_result_decoder: msgspec.msgpack.Decoder = msgspec.msgpack.Decoder(
    Union[StepResult, ReleaseResult]
)
_profile_result_encoder: msgspec.msgpack.Encoder = msgspec.msgpack.Encoder()
_profile_result_decoder: msgspec.msgpack.Decoder = msgspec.msgpack.Decoder(ProfileResult)
_control_result_encoder: msgspec.msgpack.Encoder = msgspec.msgpack.Encoder()
_control_result_decoder: msgspec.msgpack.Decoder = msgspec.msgpack.Decoder(ControlResult)


def encode_command(cmd: Command) -> bytes:
    """Encode a command to bytes for queue transport."""
    return _cmd_encoder.encode(cmd)


def decode_command(data: bytes) -> Command:
    """Decode bytes from the input queue into a typed command."""
    return _cmd_decoder.decode(data)


def encode_result(result: StepResult | ReleaseResult) -> bytes:
    """Encode a step result to bytes for queue transport."""
    return _result_encoder.encode(result)


def decode_result(data: bytes) -> StepResult | ReleaseResult:
    """Decode bytes from the output queue into a typed step result."""
    decoder = _result_decoder if pd_diag.ENABLED else _base_result_decoder
    return decoder.decode(data)


def encode_profile_result(result: ProfileResult) -> bytes:
    """Encode a profile-control acknowledgement."""
    return _profile_result_encoder.encode(result)


def decode_profile_result(data: bytes) -> ProfileResult:
    """Decode a profile-control acknowledgement."""
    return _profile_result_decoder.decode(data)


def encode_control_result(result: ControlResult) -> bytes:
    """Encode one worker-local extension control result."""
    return _control_result_encoder.encode(result)


def decode_control_result(data: bytes) -> ControlResult:
    """Decode one worker-local PD control result."""
    return _control_result_decoder.decode(data)
