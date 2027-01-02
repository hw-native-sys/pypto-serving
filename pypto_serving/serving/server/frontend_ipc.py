# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Versioned binary IPC contract for the API/SSE frontend <-> EngineCore boundary.

All wire structs are acyclic ``msgspec.Struct(..., gc=False)`` types so high-rate
streaming token deltas bypass CPython cyclic-GC tracking. Framing is a 4-byte
big-endian unsigned length prefix followed by one msgpack payload over an
``AF_UNIX`` stream socket, allowing a future stateless Rust frontend to speak the
exact same contract without modifying ``EngineCore`` or model layers.
"""

from __future__ import annotations

import asyncio
import struct
from typing import Any, Union

import msgspec

FRONTEND_IPC_VERSION: int = 1
MAX_FRONTEND_FRAME_BYTES: int = 64 << 20
_FRAME_HEADER = struct.Struct("!I")


# ---------------------------------------------------------------------------
# Frontend -> EngineCore commands
# ---------------------------------------------------------------------------

class SubmitRequestCmd(msgspec.Struct, tag="submit", gc=False):
    """Submit a generation request from the frontend to EngineCore."""

    request_id: str
    prompt: str
    generate_config: dict[str, Any]
    prompt_token_ids: list[int] | None = None
    output_parser_spec: dict[str, Any] | None = None
    constraint_spec: dict[str, Any] | None = None


class AbortRequestCmd(msgspec.Struct, tag="abort", gc=False):
    """Cancel an active request after client disconnect or timeout."""

    request_id: str


class HealthCheckCmd(msgspec.Struct, tag="health", gc=False):
    """Query EngineCore readiness."""

    rpc_id: int


class MetricsCmd(msgspec.Struct, tag="metrics", gc=False):
    """Fetch EngineCore metrics as Prometheus text or JSON snapshot."""

    rpc_id: int
    prometheus: bool = False


class ResetPrefixCacheCmd(msgspec.Struct, tag="reset_prefix_cache", gc=False):
    """Clear idle prefix-cache entries in EngineCore."""

    rpc_id: int


class ProfileCmd(msgspec.Struct, tag="profile", gc=False):
    """Toggle EngineCore and worker profiling."""

    rpc_id: int
    active: bool


class ShutdownCoreCmd(msgspec.Struct, tag="shutdown", gc=False):
    """Gracefully stop EngineCore and its worker process."""


FrontendCommand = Union[
    SubmitRequestCmd,
    AbortRequestCmd,
    HealthCheckCmd,
    MetricsCmd,
    ResetPrefixCacheCmd,
    ProfileCmd,
    ShutdownCoreCmd,
]


# ---------------------------------------------------------------------------
# EngineCore -> Frontend messages
# ---------------------------------------------------------------------------

class CoreReadyMsg(msgspec.Struct, tag="ready", gc=False):
    """Startup handshake emitted once EngineCore finishes initialization."""

    ok: bool
    error: str | None = None
    version: int = FRONTEND_IPC_VERSION


class ToolCallDeltaWire(msgspec.Struct, gc=False):
    """Wire representation of ``ToolCallDelta``."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments_delta: str = ""


class ParsedToolCallWire(msgspec.Struct, gc=False):
    """Wire representation of ``ParsedToolCall``."""

    id: str
    name: str
    arguments: str
    complete: bool = True


class TokenDeltaMsg(msgspec.Struct, tag="token", gc=False):
    """Per-step token output streamed from EngineCore back to the frontend."""

    request_id: str
    token_id: int | None = None
    text: str = ""
    reasoning: str = ""
    text_delta: str = ""
    reasoning_delta: str = ""
    finished: bool = False
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    token_ids: tuple[int, ...] = ()
    tool_call_deltas: tuple[ToolCallDeltaWire, ...] = ()
    tool_calls: tuple[ParsedToolCallWire, ...] = ()


class RequestErrorMsg(msgspec.Struct, tag="req_error", gc=False):
    """Terminal error for a single in-flight request."""

    request_id: str
    error: str
    error_type: str = "RuntimeError"


class RpcReplyMsg(msgspec.Struct, tag="rpc_reply", gc=False):
    """Reply to a control RPC (health, metrics, profile, prefix-cache reset)."""

    rpc_id: int
    ok: bool = True
    payload: bytes = b""
    error: str | None = None


CoreMessage = Union[CoreReadyMsg, TokenDeltaMsg, RequestErrorMsg, RpcReplyMsg]


# ---------------------------------------------------------------------------
# Codec & async length-prefixed framing
# ---------------------------------------------------------------------------

_cmd_encoder = msgspec.msgpack.Encoder()
_cmd_decoder = msgspec.msgpack.Decoder(FrontendCommand)
_msg_encoder = msgspec.msgpack.Encoder()
_msg_decoder = msgspec.msgpack.Decoder(CoreMessage)


def encode_frontend_command(cmd: FrontendCommand) -> bytes:
    return _cmd_encoder.encode(cmd)


def decode_frontend_command(data: bytes) -> FrontendCommand:
    return _cmd_decoder.decode(data)


def encode_core_message(msg: CoreMessage) -> bytes:
    return _msg_encoder.encode(msg)


def decode_core_message(data: bytes) -> CoreMessage:
    return _msg_decoder.decode(data)


async def write_frame(writer: asyncio.StreamWriter, payload: bytes) -> None:
    size = len(payload)
    if size > MAX_FRONTEND_FRAME_BYTES:
        raise ValueError(f"Frontend IPC frame too large: {size} > {MAX_FRONTEND_FRAME_BYTES}")
    writer.write(_FRAME_HEADER.pack(size) + payload)
    await writer.drain()


async def read_frame(reader: asyncio.StreamReader) -> bytes | None:
    try:
        header = await reader.readexactly(4)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise ConnectionError("Truncated frontend IPC frame header") from exc
    (size,) = _FRAME_HEADER.unpack(header)
    if size <= 0 or size > MAX_FRONTEND_FRAME_BYTES:
        raise ValueError(f"Invalid frontend IPC frame length: {size}")
    try:
        return await reader.readexactly(size)
    except asyncio.IncompleteReadError as exc:
        raise ConnectionError("Truncated frontend IPC frame payload") from exc
