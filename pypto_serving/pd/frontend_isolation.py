# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Process-isolated HTTP/SSE frontend and PD Decode core server.

Moves FastAPI/uvicorn/Pydantic/JSON/SSE handling for PD Decode nodes into a
dedicated frontend process while keeping ``AsyncLLMEngine``, ``ReplicaEngineCore``,
KV cache management, and PD transfer ``Service`` inside an isolated
``pypto-pd-decode-core`` child process over ``AF_UNIX`` length-prefixed msgpack.
"""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import asynccontextmanager
import json
import logging
import multiprocessing as mp
import os
import signal
import socket
import sys
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable

from fastapi import Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse
import msgspec

from pypto_serving.config.types import GenerateConfig
from pypto_serving.serving.engine.async_engine import TokenOutput
from pypto_serving.serving.reasoning import OutputParserSpec
from pypto_serving.serving.server.frontend_engine import (
    _CORE_SHUTDOWN_TIMEOUT_SECONDS,
    _token_output_to_wire,
    _wire_to_token_output,
    set_local_and_engine_profile,
    stop_core_process,
)
from pypto_serving.serving.server.frontend_ipc import (
    CoreReadyMsg,
    FRONTEND_IPC_VERSION,
    RequestErrorMsg,
    RpcReplyMsg,
    ShutdownCoreCmd,
    TokenDeltaMsg,
    read_frame,
    write_frame,
)
from pypto_serving.serving.server.server import (
    ChatCompletionRequest,
    CompletionRequest,
    ServingServer,
)
from pypto_serving.serving.utils.gc_utils import defer_full_gc
from pypto_serving.tools.profile import configure_profiler, merge_profile
from .config import log_context
from .protocol import (
    CLOSING_HEADER,
    LINK_PEERS_HEADER,
    LINK_PENDING_HEADER,
    MAX_RUNNING_HEADER,
    PREFILL_REPLAY,
    PREFILL_REPLAY_UNCERTAIN,
    Binding,
    CapacityExhausted,
    Node,
    NodeUnavailable,
    RequestCancelled,
    decode,
    digest,
)
from .service import ExecutionError, PrefillReplay, QUARANTINE_RECLAIM_SECONDS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PD Decode Frontend <-> Core binary IPC messages (all acyclic, gc=False)
# ---------------------------------------------------------------------------

class PdHealthCmd(msgspec.Struct, tag="pd_health", gc=False):
    rpc_id: int


class PdDescriptorCmd(msgspec.Struct, tag="pd_descriptor", gc=False):
    rpc_id: int


class PdStatusCmd(msgspec.Struct, tag="pd_status", gc=False):
    rpc_id: int
    request_id: str


class PdCancelBindingCmd(msgspec.Struct, tag="pd_cancel_binding", gc=False):
    rpc_id: int
    binding_json: bytes


class PdVerifyLinkCmd(msgspec.Struct, tag="pd_verify_link", gc=False):
    rpc_id: int
    prefill: tuple[str, ...]
    decode_json: bytes


class PdResetPrefixCacheCmd(msgspec.Struct, tag="pd_reset_prefix_cache", gc=False):
    rpc_id: int


class PdMetricsCmd(msgspec.Struct, tag="pd_metrics", gc=False):
    rpc_id: int
    prometheus: bool = False


class PdProfileCmd(msgspec.Struct, tag="pd_profile", gc=False):
    rpc_id: int
    active: bool


class PdPrepareDecodeCmd(msgspec.Struct, tag="pd_prepare_decode", gc=False):
    """Register HTTP arrival and wait until PD Decode preparation completes."""

    rpc_id: int
    binding_json: bytes
    peer_json: bytes
    input_digest: str


class PdStreamDecodeCmd(msgspec.Struct, tag="pd_stream_decode", gc=False):
    """Begin streaming token deltas for an already-prepared PD Decode request."""

    request_id: str


class PdAbortDecodeCmd(msgspec.Struct, tag="pd_abort_decode", gc=False):
    """Cancel streaming or abort a prepared PD Decode request."""

    request_id: str


class PdClosingCmd(msgspec.Struct, tag="pd_closing", gc=False):
    """Notify the core service that the node is draining for shutdown."""


PdFrontendCommand = (
    PdHealthCmd
    | PdDescriptorCmd
    | PdStatusCmd
    | PdCancelBindingCmd
    | PdVerifyLinkCmd
    | PdResetPrefixCacheCmd
    | PdMetricsCmd
    | PdProfileCmd
    | PdPrepareDecodeCmd
    | PdStreamDecodeCmd
    | PdAbortDecodeCmd
    | PdClosingCmd
    | ShutdownCoreCmd
)


class PdStreamErrorMsg(msgspec.Struct, tag="pd_stream_error", gc=False):
    """Typed stream error preserving PD error codes across process boundary."""

    request_id: str
    kind: str
    message: str
    uncertain: bool = False


PdCoreMessage = (
    CoreReadyMsg
    | TokenDeltaMsg
    | RequestErrorMsg
    | PdStreamErrorMsg
    | RpcReplyMsg
)

_pd_cmd_encoder = msgspec.msgpack.Encoder()
_pd_cmd_decoder = msgspec.msgpack.Decoder(PdFrontendCommand)
_pd_msg_encoder = msgspec.msgpack.Encoder()
_pd_msg_decoder = msgspec.msgpack.Decoder(PdCoreMessage)


def encode_pd_frontend_command(cmd: PdFrontendCommand) -> bytes:
    return _pd_cmd_encoder.encode(cmd)


def decode_pd_frontend_command(data: bytes) -> PdFrontendCommand:
    return _pd_cmd_decoder.decode(data)


def encode_pd_core_message(msg: PdCoreMessage) -> bytes:
    return _pd_msg_encoder.encode(msg)


def decode_pd_core_message(data: bytes) -> PdCoreMessage:
    return _pd_msg_decoder.decode(data)


def _serialize_pd_error(exc: Exception) -> bytes:
    if isinstance(exc, CapacityExhausted):
        payload: dict[str, Any] = {"kind": "capacity_exhausted", "message": str(exc), "stage": exc.stage}
    elif isinstance(exc, NodeUnavailable):
        payload = {"kind": "node_unavailable", "code": exc.code, "message": str(exc)}
    elif isinstance(exc, RequestCancelled):
        payload = {"kind": "request_cancelled", "code": exc.code, "message": str(exc)}
    elif isinstance(exc, PrefillReplay):
        payload = {
            "kind": "prefill_replay",
            "request_id": exc.request_id,
            "uncertain": exc.uncertain,
            "message": str(exc),
        }
    elif isinstance(exc, ExecutionError):
        payload = {
            "kind": "execution_error",
            "request_id": exc.request_id,
            "message": str(exc),
        }
    elif isinstance(exc, ValueError):
        payload = {"kind": "value_error", "message": str(exc)}
    elif isinstance(exc, TimeoutError):
        payload = {"kind": "timeout_error", "message": str(exc)}
    else:
        payload = {"kind": "runtime_error", "message": str(exc)}
    return json.dumps(payload).encode("utf-8")


def _deserialize_pd_error(payload: bytes, fallback: str = "PD core RPC failed") -> Exception:
    if not payload:
        return RuntimeError(fallback)
    try:
        info = json.loads(payload.decode("utf-8"))
    except Exception:
        return RuntimeError(fallback)
    kind = info.get("kind")
    message = info.get("message", fallback)
    if kind == "capacity_exhausted":
        return CapacityExhausted(message, stage=info.get("stage"))
    if kind == "node_unavailable":
        exc = NodeUnavailable(message)
        if "code" in info:
            exc.code = info["code"]
        return exc
    if kind == "request_cancelled":
        exc = RequestCancelled(message)
        if "code" in info:
            exc.code = info["code"]
        return exc
    if kind == "prefill_replay":
        return PrefillReplay(info.get("request_id", ""), uncertain=bool(info.get("uncertain", False)))
    if kind == "execution_error":
        return ExecutionError(info.get("request_id", ""))
    if kind == "value_error":
        return ValueError(message)
    if kind == "timeout_error":
        return TimeoutError(message)
    return RuntimeError(message)


# ---------------------------------------------------------------------------
# Isolated PD Decode Core server (runs inside child process)
# ---------------------------------------------------------------------------

class PDDecodeCoreServer:
    """Runs PD Decode ``Application`` (engine + core + transfer service) in a child process."""

    def __init__(self, application: Any, sock: socket.socket) -> None:
        self._app = application
        self._sock = sock
        self._write_lock = asyncio.Lock()
        self._stream_tasks: dict[str, asyncio.Task] = {}
        self._prepare_tasks: dict[str, asyncio.Task] = {}

    async def _send(self, writer: asyncio.StreamWriter, msg: PdCoreMessage) -> None:
        payload = encode_pd_core_message(msg)
        async with self._write_lock:
            await write_frame(writer, payload)

    def _build_descriptor(self) -> dict[str, Any]:
        service = self._app.service
        node = service.node
        headers: dict[str, str] = {}
        if service.closing:
            headers[CLOSING_HEADER] = "1"
        max_running = getattr(getattr(service.core, "config", None), "max_num_running_reqs", None)
        if type(max_running) is int and max_running > 0:
            headers[MAX_RUNNING_HEADER] = str(max_running)
        if node is None:
            return {"status": 503, "body": {"error": "node initializing"}, "headers": headers}
        ready = service.is_ready()
        from .link import supports_link_probe

        if ready and supports_link_probe(node.provider):
            if not service.links.verified:
                headers[LINK_PENDING_HEADER] = "1"
                ready = False
            elif node.provider == "hccs":
                headers[LINK_PEERS_HEADER] = json.dumps(list(service.links.verified))
        body = msgspec.to_builtins(msgspec.structs.replace(node, healthy=ready))
        return {"status": 200 if ready else 503, "body": body, "headers": headers}

    def _reset_prefix_cache(self) -> dict[str, Any]:
        service = self._app.service
        if not service.is_ready():
            return {"status": 503, "body": {"status": "unavailable"}}
        if service.requests or service.pins.active or service.chunks:
            return {
                "status": 409,
                "body": {
                    "status": "busy",
                    "error": "Cannot reset prefix cache while PD requests are active",
                },
            }
        try:
            cleared = self._app.engine.reset_prefix_cache()
        except RuntimeError as exc:
            return {"status": 400, "body": {"status": "error", "error": str(exc)}}
        if cleared is None:
            return {
                "status": 409,
                "body": {
                    "status": "busy",
                    "error": "Cannot reset prefix cache while engine requests are active",
                },
            }
        return {"status": 200, "body": {"status": "ok", "role": service.role, "cleared_blocks": cleared}}

    async def _prepare_decode(self, cmd: PdPrepareDecodeCmd) -> bytes:
        service = self._app.service
        if not service.is_ready():
            raise NodeUnavailable("PD node is unavailable")
        binding = decode(json.loads(cmd.binding_json.decode("utf-8")), Binding)
        peer = decode(json.loads(cmd.peer_json.decode("utf-8")), Node)
        if not peer.compatible(service.node) or getattr(binding, peer.role) != peer.key:
            raise ValueError("HTTP peer differs from route binding")
        entry = service.register_http(binding, None, input_digest=cmd.input_digest)
        current_task = asyncio.current_task()
        if current_task is not None:
            self._prepare_tasks[binding.request] = current_task
        accepted = False
        try:
            await asyncio.wait_for(entry.prepared.wait(), service.config.handoff_timeout)
            if entry.error is not None:
                raise entry.error
            if entry.cancelled:
                raise RequestCancelled("request cancelled")
            continuation = entry.continuation
            accepted = True
            return json.dumps(
                {
                    "config": continuation.config,
                    "parser": continuation.parser,
                }
            ).encode("utf-8")
        finally:
            if self._prepare_tasks.get(binding.request) is current_task:
                self._prepare_tasks.pop(binding.request, None)
            if not accepted:
                entry.response_closed = True
                await service.abort(entry)

    async def _stream_decode(self, request_id: str, writer: asyncio.StreamWriter) -> None:
        service = self._app.service
        outputs = service.outputs(request_id)
        try:
            async with contextlib.aclosing(outputs):
                async for output in outputs:
                    await self._send(writer, _token_output_to_wire(request_id, output))
        except asyncio.CancelledError:
            raise
        except RequestCancelled as exc:
            with contextlib.suppress(Exception):
                await self._send(
                    writer,
                    PdStreamErrorMsg(request_id=request_id, kind=exc.code, message=str(exc)),
                )
        except PrefillReplay as exc:
            with contextlib.suppress(Exception):
                await self._send(
                    writer,
                    PdStreamErrorMsg(
                        request_id=request_id,
                        kind=PREFILL_REPLAY_UNCERTAIN if exc.uncertain else PREFILL_REPLAY,
                        message=str(exc),
                        uncertain=exc.uncertain,
                    ),
                )
        except ValueError as exc:
            with contextlib.suppress(Exception):
                await self._send(
                    writer,
                    RequestErrorMsg(
                        request_id=request_id,
                        error=str(exc),
                        error_type="ValueError",
                    ),
                )
        except Exception as exc:
            logger.exception("PD Decode core stream %s failed", request_id)
            with contextlib.suppress(Exception):
                await self._send(
                    writer,
                    PdStreamErrorMsg(
                        request_id=request_id,
                        kind="pd_execution_error",
                        message=str(exc),
                    ),
                )
        finally:
            self._stream_tasks.pop(request_id, None)

    async def _abort_decode(self, request_id: str) -> None:
        prep_task = self._prepare_tasks.pop(request_id, None)
        if prep_task is not None and not prep_task.done():
            prep_task.cancel()
        task = self._stream_tasks.pop(request_id, None)
        if task is not None and not task.done():
            task.cancel()
            return
        entry = self._app.service.requests.get(request_id)
        if entry is not None:
            entry.response_closed = True
            with contextlib.suppress(Exception):
                await self._app.service.abort(entry)

    async def _handle_rpc(self, cmd: PdFrontendCommand, writer: asyncio.StreamWriter) -> None:
        rpc_id = cmd.rpc_id
        service = self._app.service
        try:
            if isinstance(cmd, PdHealthCmd):
                ready = bool(service.is_ready())
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=b"1" if ready else b"0"))
            elif isinstance(cmd, PdDescriptorCmd):
                payload = json.dumps(self._build_descriptor()).encode("utf-8")
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=payload))
            elif isinstance(cmd, PdStatusCmd):
                payload = json.dumps(service.status(cmd.request_id)).encode("utf-8")
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=payload))
            elif isinstance(cmd, PdCancelBindingCmd):
                binding = decode(json.loads(cmd.binding_json.decode("utf-8")), Binding)
                await service.cancel_binding(binding)
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True))
            elif isinstance(cmd, PdVerifyLinkCmd):
                decode_node = decode(json.loads(cmd.decode_json.decode("utf-8")), Node)
                await service.links.verify(tuple(cmd.prefill), decode_node)
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True))
            elif isinstance(cmd, PdResetPrefixCacheCmd):
                payload = json.dumps(self._reset_prefix_cache()).encode("utf-8")
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=payload))
            elif isinstance(cmd, PdMetricsCmd):
                if cmd.prometheus:
                    body = self._app.engine.metrics.render_prometheus().encode("utf-8")
                else:
                    body = json.dumps(self._app.engine.metrics.snapshot()).encode("utf-8")
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=body))
            elif isinstance(cmd, PdProfileCmd):
                await set_local_and_engine_profile(self._app.engine, cmd.active)
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True))
            elif isinstance(cmd, PdPrepareDecodeCmd):
                payload = await self._prepare_decode(cmd)
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=payload))
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                exc = RequestCancelled("request cancelled")
                await self._send(
                    writer,
                    RpcReplyMsg(
                        rpc_id=rpc_id,
                        ok=False,
                        payload=_serialize_pd_error(exc),
                        error=str(exc),
                    ),
                )
        except Exception as exc:
            await self._send(
                writer,
                RpcReplyMsg(
                    rpc_id=rpc_id,
                    ok=False,
                    payload=_serialize_pd_error(exc),
                    error=str(exc),
                ),
            )

    async def serve(self) -> bool:
        reader, writer = await asyncio.open_unix_connection(sock=self._sock)
        started = False
        stop_ok = True
        try:
            await self._app.start()
            started = True
            await self._send(writer, CoreReadyMsg(ok=True, version=FRONTEND_IPC_VERSION))
        except Exception as exc:
            logger.exception("PD Decode core startup failed")
            with contextlib.suppress(Exception):
                await self._send(writer, CoreReadyMsg(ok=False, error=str(exc)))
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            return False

        service = self._app.service
        tier = service.cache.tiering if getattr(service, "cache", None) is not None else None
        gc_ctx = defer_full_gc(
            enabled=tier is not None,
            idle=lambda: not service.requests and not tier.loads,
        )
        try:
            with gc_ctx:
                while True:
                    raw = await read_frame(reader)
                    if raw is None:
                        break
                    cmd = decode_pd_frontend_command(raw)
                    if isinstance(cmd, ShutdownCoreCmd):
                        break
                    if isinstance(cmd, PdClosingCmd):
                        service.closing = True
                    elif isinstance(cmd, PdStreamDecodeCmd):
                        task = asyncio.create_task(self._stream_decode(cmd.request_id, writer))
                        self._stream_tasks[cmd.request_id] = task
                    elif isinstance(cmd, PdAbortDecodeCmd):
                        asyncio.create_task(self._abort_decode(cmd.request_id))
                    else:
                        asyncio.create_task(self._handle_rpc(cmd, writer))
        finally:
            pending = [*self._prepare_tasks.values(), *self._stream_tasks.values()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            self._prepare_tasks.clear()
            self._stream_tasks.clear()
            if started:
                try:
                    await self._app.stop()
                except Exception:
                    logger.exception("PD Decode core shutdown failed")
                    stop_ok = False
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
        return stop_ok


def _default_pd_decode_app_factory(
    engine_config: Any,
    config: Any,
    endpoint: Any,
    generate: Any,
    chat_default_max_new_tokens: int | None,
) -> Any:
    from pypto_serving.model.tokenizer import load_tokenizer
    from .integration import Application

    tokenizer = load_tokenizer(engine_config.model_dir)
    return Application(
        engine_config,
        config,
        "decode",
        endpoint,
        tokenizer,
        generate,
        chat_default_max_new_tokens=chat_default_max_new_tokens,
        create_http_server=False,
    )


def _pd_decode_core_entry(
    engine_config: Any,
    config: Any,
    endpoint: Any,
    generate: Any,
    chat_default_max_new_tokens: int | None,
    core_sock: socket.socket,
    app_factory: Callable[..., Any] | None = None,
) -> None:
    from pypto_serving.serving.utils.env import configure_runtime_logging

    # Ignore process-group SIGINT/SIGTERM so cooperative shutdown runs through
    # ShutdownCoreCmd / socket EOF and cleanly tears down PD workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

    logging.basicConfig(level=logging.INFO)
    configure_runtime_logging()
    if getattr(engine_config, "profile_config", None) is not None:
        configure_profiler(
            engine_config.profile_config,
            process_name="pypto-pd-decode-core",
            initially_active=False,
        )
    factory = app_factory or _default_pd_decode_app_factory
    application = factory(engine_config, config, endpoint, generate, chat_default_max_new_tokens)
    server = PDDecodeCoreServer(application, core_sock)
    ok = False
    try:
        with log_context(config, "decode", endpoint.node_id):
            ok = asyncio.run(server.serve())
    finally:
        with contextlib.suppress(Exception):
            merge_profile()
    if not ok:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Frontend client & FastAPI server (runs inside pd-api process)
# ---------------------------------------------------------------------------

class _RemotePdMetricsProxy:
    def __init__(self, client: PDDecodeFrontendClient) -> None:
        self._client = client

    async def snapshot(self) -> dict[str, Any]:
        payload = await self._client.rpc(PdMetricsCmd(rpc_id=0, prometheus=False))
        return json.loads(payload.decode("utf-8"))

    async def render_prometheus(self) -> str:
        payload = await self._client.rpc(PdMetricsCmd(rpc_id=0, prometheus=True))
        return payload.decode("utf-8")


class _RemoteServiceStateProxy:
    """Exposes ``.closing`` so ``pd.shutdown._exit_node`` can mark draining."""

    def __init__(self, client: PDDecodeFrontendClient) -> None:
        self._client = client
        self._closing = False

    @property
    def closing(self) -> bool:
        return self._closing

    @closing.setter
    def closing(self, value: bool) -> None:
        self._closing = bool(value)
        if value:
            self._client.notify_closing_nowait()


class PDDecodeFrontendClient:
    """Async client speaking to an isolated ``pypto-pd-decode-core`` child process."""

    def __init__(
        self,
        engine_config: Any,
        config: Any,
        endpoint: Any,
        generate: Any,
        *,
        chat_default_max_new_tokens: int | None = None,
        app_factory: Callable[..., Any] | None = None,
        startup_timeout: float | None = None,
    ) -> None:
        self.engine_config = engine_config
        self.config = config
        self.endpoint = endpoint
        self.generate = generate
        self.chat_default_max_new_tokens = chat_default_max_new_tokens
        self._app_factory = app_factory
        self._startup_timeout = (
            float(startup_timeout)
            if startup_timeout is not None
            else float(os.environ.get("PYPTO_WORKER_INIT_TIMEOUT", "1800"))
        )
        self.metrics = _RemotePdMetricsProxy(self)
        self._process: mp.Process | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._write_lock = asyncio.Lock()
        self._reader_task: asyncio.Task | None = None
        self._ready = False
        self._rpc_seq = 0
        self._pending_rpcs: dict[int, asyncio.Future[bytes]] = {}
        self._request_queues: dict[str, asyncio.Queue[TokenOutput | Exception | None]] = {}

    async def _send_cmd(self, cmd: PdFrontendCommand, *, timeout: float | None = None) -> None:
        if self._writer is None:
            raise RuntimeError("PDDecodeFrontendClient is not connected")
        payload = encode_pd_frontend_command(cmd)

        async def _write() -> None:
            async with self._write_lock:
                await write_frame(self._writer, payload)

        if timeout is None:
            await _write()
        else:
            await asyncio.wait_for(_write(), timeout=max(0.0, timeout))

    def notify_closing_nowait(self) -> None:
        if self._writer is None:
            return
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._send_cmd(PdClosingCmd()))
        except RuntimeError:
            pass

    async def rpc(self, cmd_template: PdFrontendCommand, *, timeout: float = 30.0) -> bytes:
        self._rpc_seq += 1
        rpc_id = self._rpc_seq
        cmd = msgspec.structs.replace(cmd_template, rpc_id=rpc_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout)
        fut: asyncio.Future[bytes] = loop.create_future()
        self._pending_rpcs[rpc_id] = fut
        try:
            await self._send_cmd(cmd, timeout=max(0.0, deadline - loop.time()))
            return await asyncio.wait_for(fut, timeout=max(0.0, deadline - loop.time()))
        finally:
            self._pending_rpcs.pop(rpc_id, None)

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                raw = await read_frame(self._reader)
                if raw is None:
                    break
                msg = decode_pd_core_message(raw)
                if isinstance(msg, TokenDeltaMsg):
                    q = self._request_queues.get(msg.request_id)
                    if q is not None:
                        q.put_nowait(_wire_to_token_output(msg))
                        if msg.finished:
                            q.put_nowait(None)
                elif isinstance(msg, PdStreamErrorMsg):
                    q = self._request_queues.get(msg.request_id)
                    if q is not None:
                        if msg.kind == RequestCancelled.code:
                            q.put_nowait(RequestCancelled(msg.message))
                        elif msg.kind in (PREFILL_REPLAY, PREFILL_REPLAY_UNCERTAIN):
                            q.put_nowait(PrefillReplay(msg.request_id, uncertain=msg.uncertain))
                        else:
                            q.put_nowait(ExecutionError(msg.request_id))
                elif isinstance(msg, RequestErrorMsg):
                    q = self._request_queues.get(msg.request_id)
                    if q is not None:
                        exc_cls = ValueError if msg.error_type == "ValueError" else RuntimeError
                        q.put_nowait(exc_cls(msg.error))
                elif isinstance(msg, RpcReplyMsg):
                    fut = self._pending_rpcs.get(msg.rpc_id)
                    if fut is not None and not fut.done():
                        if msg.ok:
                            fut.set_result(msg.payload)
                        else:
                            fut.set_exception(
                                _deserialize_pd_error(msg.payload, msg.error or "PD core RPC failed")
                            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("PD Decode core IPC reader stopped: %s", exc)
        finally:
            self._ready = False
            disconnect = NodeUnavailable("PD Decode core process disconnected")
            for fut in list(self._pending_rpcs.values()):
                if not fut.done():
                    fut.set_exception(disconnect)
            for q in list(self._request_queues.values()):
                q.put_nowait(disconnect)

    async def start(self) -> None:
        ctx = mp.get_context("spawn")
        frontend_sock, core_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        proc = ctx.Process(
            target=_pd_decode_core_entry,
            args=(
                self.engine_config,
                self.config,
                self.endpoint,
                self.generate,
                self.chat_default_max_new_tokens,
                core_sock,
                self._app_factory,
            ),
            name="pypto-pd-decode-core",
            daemon=False,
        )
        proc.start()
        core_sock.close()
        self._process = proc
        self._reader, self._writer = await asyncio.open_unix_connection(sock=frontend_sock)
        try:
            raw = await asyncio.wait_for(read_frame(self._reader), timeout=self._startup_timeout)
            if raw is None:
                raise RuntimeError("PD Decode core exited before completing startup handshake")
            msg = decode_pd_core_message(raw)
            if not isinstance(msg, CoreReadyMsg) or not msg.ok:
                err = getattr(msg, "error", "unexpected startup handshake")
                raise RuntimeError(f"PD Decode core failed to start: {err}")
        except BaseException:
            await self.stop()
            raise
        self._ready = True
        self._reader_task = asyncio.create_task(self._read_loop())

    async def stop(self) -> bool:
        self._ready = False
        reader_task = self._reader_task
        self._reader_task = None
        writer = self._writer
        self._writer = None
        self._reader = None
        proc = self._process
        self._process = None

        async def _send_shutdown() -> None:
            payload = encode_pd_frontend_command(ShutdownCoreCmd())
            async with self._write_lock:
                await write_frame(writer, payload)

        pd_shutdown_timeout = (
            QUARANTINE_RECLAIM_SECONDS
            + float(getattr(self.config, "handoff_timeout", 0.0) or 0.0)
            + _CORE_SHUTDOWN_TIMEOUT_SECONDS
        )
        return await stop_core_process(
            proc,
            send_shutdown=_send_shutdown if writer is not None else None,
            reader_task=reader_task,
            writer=writer,
            timeout=pd_shutdown_timeout,
        )

    def is_connected(self) -> bool:
        return self._ready and self._process is not None and self._process.is_alive()

    async def start_profile(self) -> None:
        await self.rpc(PdProfileCmd(rpc_id=0, active=True))

    async def stop_profile(self) -> None:
        await self.rpc(PdProfileCmd(rpc_id=0, active=False))

    async def abort_decode(self, request_id: str) -> None:
        with contextlib.suppress(Exception):
            await self._send_cmd(PdAbortDecodeCmd(request_id=request_id))

    async def outputs(self, request_id: str, *args: Any, **kwargs: Any) -> AsyncIterator[TokenOutput]:
        if not self.is_connected():
            raise NodeUnavailable("PD Decode core is unavailable")
        queue: asyncio.Queue[TokenOutput | Exception | None] = asyncio.Queue()
        self._request_queues[request_id] = queue
        finished = False
        try:
            await self._send_cmd(PdStreamDecodeCmd(request_id=request_id))
            while True:
                item = await queue.get()
                if item is None:
                    finished = True
                    break
                if isinstance(item, Exception):
                    finished = True
                    raise item
                yield item
                if item.finished:
                    finished = True
                    break
        finally:
            self._request_queues.pop(request_id, None)
            if not finished:
                await self.abort_decode(request_id)


class IsolatedDecodeServer(ServingServer):
    """PD Decode HTTP/SSE frontend server backed by :class:`PDDecodeFrontendClient`."""

    def __init__(
        self,
        client: PDDecodeFrontendClient,
        engine_config: Any,
        tokenizer: Any,
        generate: Any,
        *,
        chat_default_max_new_tokens: int | None = None,
    ) -> None:
        self.client = client
        facade = SimpleNamespace(
            config=engine_config,
            tokenizer=tokenizer,
            metrics=client.metrics,
            add_request=client.outputs,
            start_profile=client.start_profile,
            stop_profile=client.stop_profile,
        )
        super().__init__(
            facade,
            engine_config.model_id,
            generate,
            chat_default_max_new_tokens=chat_default_max_new_tokens,
        )

    def _register_exception_handlers(self) -> None:
        super()._register_exception_handlers()
        self.app.add_exception_handler(NodeUnavailable, self.unavailable)
        self.app.add_exception_handler(RequestCancelled, self.cancelled)
        self.app.add_exception_handler(ExecutionError, self.execution_error)
        self.app.add_exception_handler(CapacityExhausted, self.capacity_exhausted)
        self.app.add_exception_handler(PrefillReplay, self.prefill_replay)

    @staticmethod
    async def capacity_exhausted(request, exc):
        body = dict(object="error", code="capacity_exhausted", message=str(exc))
        if exc.stage is not None:
            body["stage"] = exc.stage
        return JSONResponse(body, status_code=503)

    @staticmethod
    async def unavailable(request, exc):
        return JSONResponse(dict(object="error", code=exc.code, message=str(exc)), status_code=503)

    @staticmethod
    async def cancelled(request, exc):
        return JSONResponse(dict(object="error", code=exc.code, message=str(exc)), status_code=499)

    @staticmethod
    async def execution_error(request, exc):
        return JSONResponse(
            dict(
                object="error",
                code="pd_execution_error",
                message=str(exc),
                request_id=exc.request_id,
            ),
            status_code=500,
        )

    @staticmethod
    async def prefill_replay(request, exc):
        code = PREFILL_REPLAY_UNCERTAIN if exc.uncertain else PREFILL_REPLAY
        return JSONResponse(
            dict(object="error", code=code, message=str(exc), request_id=exc.request_id),
            status_code=503,
        )

    def _register_routes(self) -> None:
        super()._register_routes()
        self.app.add_api_route("/internal/pd/descriptor", self.descriptor, methods=["GET"])
        self.app.add_api_route("/internal/pd/abort", self.abort, methods=["POST"])
        self.app.add_api_route("/internal/pd/link", self.verify_link, methods=["POST"])
        self.app.add_api_route("/internal/pd/requests/{request_id}", self.status, methods=["GET"])

    async def status(self, request_id: str) -> JSONResponse:
        payload = await self.client.rpc(PdStatusCmd(rpc_id=0, request_id=request_id))
        return JSONResponse(json.loads(payload.decode("utf-8")))

    async def _health(self) -> JSONResponse:
        if not self.client.is_connected():
            return JSONResponse({"status": "unavailable"}, status_code=503)
        try:
            payload = await self.client.rpc(PdHealthCmd(rpc_id=0), timeout=5.0)
            healthy = payload == b"1"
        except Exception:
            healthy = False
        return JSONResponse(
            {"status": "ok" if healthy else "unavailable"},
            status_code=200 if healthy else 503,
        )

    async def _reset_prefix_cache(self) -> JSONResponse:
        if not self.client.is_connected():
            return JSONResponse({"status": "unavailable"}, status_code=503)
        payload = await self.client.rpc(PdResetPrefixCacheCmd(rpc_id=0))
        reply = json.loads(payload.decode("utf-8"))
        return JSONResponse(reply["body"], status_code=reply["status"])

    async def descriptor(self) -> JSONResponse:
        if not self.client.is_connected():
            return JSONResponse({"error": "node initializing"}, status_code=503)
        payload = await self.client.rpc(PdDescriptorCmd(rpc_id=0))
        reply = json.loads(payload.decode("utf-8"))
        return JSONResponse(reply["body"], status_code=reply["status"], headers=reply["headers"])

    async def abort(self, request: HTTPRequest) -> JSONResponse:
        raw = await request.body()
        # Validate binding shape in frontend before forwarding.
        decode(json.loads(raw), Binding)
        await self.client.rpc(PdCancelBindingCmd(rpc_id=0, binding_json=raw))
        return JSONResponse({"accepted": True})

    async def verify_link(self, request: HTTPRequest) -> JSONResponse:
        value = await request.json()
        prefill = tuple(value["prefill"])
        decode_json = json.dumps(value["decode"]).encode("utf-8")
        decode(value["decode"], Node)
        await self.client.rpc(PdVerifyLinkCmd(rpc_id=0, prefill=prefill, decode_json=decode_json))
        return JSONResponse({"ready": True})

    async def _completions(self, request: HTTPRequest):
        return await self.handle(request, "completion")

    async def _chat_completions(self, request: HTTPRequest):
        return await self.handle(request, "chat")

    async def handle(self, request: HTTPRequest, kind: str):
        if not self.client.is_connected():
            raise NodeUnavailable("PD node is unavailable")
        context = json.loads(request.headers.get("x-pd-context", "{}"))
        if set(context) != {"binding", "peer"}:
            raise ValueError("generation requires Router PD context")
        binding = decode(context["binding"], Binding)
        decode(context["peer"], Node)
        body = await request.body()
        model_cls = CompletionRequest if kind == "completion" else ChatCompletionRequest
        if len(body) >= 32768:
            def _parse_and_digest():
                parsed = json.loads(body)
                return model_cls.model_validate(parsed), digest(parsed)

            public, input_digest = await asyncio.to_thread(_parse_and_digest)
        else:
            parsed = json.loads(body)
            public = model_cls.model_validate(parsed)
            input_digest = digest(parsed)

        binding_json = json.dumps(context["binding"]).encode("utf-8")
        peer_json = json.dumps(context["peer"]).encode("utf-8")
        handoff_timeout = max(float(self.client.config.handoff_timeout) + 5.0, 30.0)

        accepted = False
        try:
            prep_bytes = await self.client.rpc(
                PdPrepareDecodeCmd(
                    rpc_id=0,
                    binding_json=binding_json,
                    peer_json=peer_json,
                    input_digest=input_digest,
                ),
                timeout=handoff_timeout,
            )
            prep = json.loads(prep_bytes.decode("utf-8"))
            config = GenerateConfig(**prep["config"])
            parser_dict = prep["parser"]

            if kind == "chat":
                response = await self.chat_response(
                    binding.request,
                    public,
                    "",
                    config,
                    OutputParserSpec(**parser_dict) if parser_dict else None,
                    None,
                )
            else:
                response = await self.completion_response(binding.request, public, config)
            if isinstance(response, StreamingResponse):
                response.body_iterator = self.stream(response.body_iterator)
            accepted = True
            return response
        finally:
            if not accepted:
                await asyncio.shield(self.client.abort_decode(binding.request))

    @staticmethod
    async def stream(iterator):
        from contextlib import aclosing

        try:
            async with aclosing(iterator):
                async for chunk in iterator:
                    yield chunk
        except Exception as exc:
            if isinstance(exc, RequestCancelled):
                kind = exc.code
            elif isinstance(exc, PrefillReplay):
                kind = PREFILL_REPLAY_UNCERTAIN if exc.uncertain else PREFILL_REPLAY
            else:
                kind = "pd_execution_error"
            yield b"data: " + msgspec.json.encode({"error": {"message": str(exc), "type": kind}}) + b"\n\n"
            yield b"data: [DONE]\n\n"


class IsolatedDecodeApplication:
    """Drop-in PD Decode ``Application`` isolating HTTP/SSE from the core process."""

    def __init__(
        self,
        engine_config: Any,
        config: Any,
        endpoint: Any,
        tokenizer: Any,
        generate: Any,
        *,
        chat_default_max_new_tokens: int | None = None,
        app_factory: Callable[..., Any] | None = None,
        startup_timeout: float | None = None,
    ) -> None:
        self.config = config
        self.endpoint = endpoint
        self.engine_started = False
        self.core = None
        self.client = PDDecodeFrontendClient(
            engine_config,
            config,
            endpoint,
            generate,
            chat_default_max_new_tokens=chat_default_max_new_tokens,
            app_factory=app_factory,
            startup_timeout=startup_timeout,
        )
        self.service = _RemoteServiceStateProxy(self.client)
        self.server = IsolatedDecodeServer(
            self.client,
            engine_config,
            tokenizer,
            generate,
            chat_default_max_new_tokens=chat_default_max_new_tokens,
        )
        self.app = self.server.app
        self.app.router.lifespan_context = self.lifespan

    @asynccontextmanager
    async def lifespan(self, app):
        with log_context(self.config, "decode", self.endpoint.node_id):
            await self.start()
            try:
                yield
            finally:
                await self.stop()

    async def start(self) -> None:
        await self.client.start()
        self.engine_started = True

    async def stop(self) -> None:
        if not self.engine_started:
            return
        if not await self.client.stop():
            raise RuntimeError("PD decode core did not retire safely")
        self.engine_started = False
