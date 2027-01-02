# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Process-isolated API/SSE frontend client and EngineCore server.

Separates HTTP/SSE handling (uvicorn/FastAPI/Pydantic/JSON framing) into the
frontend process while isolating scheduling, KV cache management, and worker
IPC inside a dedicated ``pypto-engine-core`` child process connected over an
``AF_UNIX`` stream socketpair using :mod:`frontend_ipc`.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
import contextlib
import dataclasses
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import sys
import time
from typing import Any, AsyncIterator, Awaitable, Callable

import msgspec

from pypto_serving.config.types import GenerateConfig
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.engine.async_engine import (
    LOOP_DRAIN_GRACE_SECONDS,
    WORKER_KILL_GRACE_SECONDS,
    WORKER_SHUTDOWN_TIMEOUT_SECONDS,
    WORKER_TERM_GRACE_SECONDS,
    AsyncLLMEngine,
    EngineConfig,
    TokenOutput,
)
from pypto_serving.serving.reasoning import OutputParserSpec, ParsedToolCall, ToolCallDelta
from pypto_serving.serving.server.frontend_ipc import (
    AbortRequestCmd,
    CoreReadyMsg,
    FrontendCommand,
    HealthCheckCmd,
    MetricsCmd,
    ParsedToolCallWire,
    ProfileCmd,
    RequestErrorMsg,
    ResetPrefixCacheCmd,
    RpcReplyMsg,
    ShutdownCoreCmd,
    SubmitRequestCmd,
    TokenDeltaMsg,
    ToolCallDeltaWire,
    decode_core_message,
    decode_frontend_command,
    encode_core_message,
    encode_frontend_command,
    read_frame,
    write_frame,
)
from pypto_serving.tools.profile import (
    configure_profiler,
    merge_profile,
    start_profile as start_sa_profile,
    stop_profile as stop_sa_profile,
)

logger = logging.getLogger(__name__)

# Outlast AsyncLLMEngine.stop()'s cooperative + escalation worker teardown
# budget so the frontend never kills EngineCore while serving-worker is still
# releasing NPU devices and /dev/shm segments.
_CORE_SHUTDOWN_TIMEOUT_SECONDS = (
    WORKER_SHUTDOWN_TIMEOUT_SECONDS
    + WORKER_TERM_GRACE_SECONDS
    + WORKER_KILL_GRACE_SECONDS
    + LOOP_DRAIN_GRACE_SECONDS
    + 5.0
)
_SHUTDOWN_SEND_TIMEOUT_SECONDS = 5.0


def _descendant_pids(root_pid: int) -> list[int]:
    """Return all live descendant PIDs of ``root_pid`` (deepest first) via /proc."""
    children: dict[int, list[int]] = defaultdict(list)
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    for entry in proc_root.iterdir():
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        with contextlib.suppress(
            FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError
        ):
            fields = (entry / "stat").read_text(errors="replace").rsplit(") ", 1)[1].split()
            ppid = int(fields[1])
            children[ppid].append(pid)
    ordered: list[int] = []
    queue = list(children.get(root_pid, ()))
    seen: set[int] = set()
    while queue:
        pid = queue.pop(0)
        if pid in seen:
            continue
        seen.add(pid)
        ordered.append(pid)
        queue.extend(children.get(pid, ()))
    ordered.reverse()
    return ordered


def _signal_descendants(root_pid: int, sig: int) -> None:
    """Best-effort signal of all descendants before terminating/killing ``root_pid``."""
    for pid in _descendant_pids(root_pid):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, sig)


async def set_local_and_engine_profile(engine: Any, active: bool) -> None:
    """Toggle both the local core-process SA profiler and the engine's workers."""
    if active:
        local_started = start_sa_profile()
        try:
            await engine.start_profile()
        except Exception:
            if local_started:
                stop_sa_profile()
            raise
    else:
        stop_error: Exception | None = None
        try:
            await engine.stop_profile()
        except Exception as exc:
            stop_error = exc
        stop_sa_profile()
        if stop_error is not None:
            raise stop_error


async def stop_core_process(
    proc: mp.Process | None,
    *,
    send_shutdown: Callable[[], Awaitable[None]] | None,
    reader_task: asyncio.Task | None,
    writer: asyncio.StreamWriter | None,
    timeout: float = _CORE_SHUTDOWN_TIMEOUT_SECONDS,
) -> bool:
    """Bound cooperative shutdown, close IPC, and escalate cleanly with descendant retirement."""
    deadline = time.monotonic() + max(timeout, 1.0)
    if writer is not None and send_shutdown is not None:
        send_budget = min(_SHUTDOWN_SEND_TIMEOUT_SECONDS, max(0.2, deadline - time.monotonic()))
        with contextlib.suppress(Exception):
            await asyncio.wait_for(send_shutdown(), timeout=send_budget)
    if reader_task is not None:
        reader_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await reader_task
    if writer is not None:
        writer.close()
        close_budget = min(2.0, max(0.1, deadline - time.monotonic()))
        with contextlib.suppress(Exception):
            await asyncio.wait_for(writer.wait_closed(), timeout=close_budget)
    if proc is None:
        return True
    remaining = max(0.5, deadline - time.monotonic())
    await asyncio.to_thread(proc.join, remaining)
    if proc.is_alive():
        if proc.pid is not None:
            _signal_descendants(proc.pid, signal.SIGTERM)
        with contextlib.suppress(Exception):
            proc.terminate()
        await asyncio.to_thread(proc.join, WORKER_TERM_GRACE_SECONDS)
    if proc.is_alive():
        if proc.pid is not None:
            _signal_descendants(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.kill()
        await asyncio.to_thread(proc.join, WORKER_KILL_GRACE_SECONDS)
    return not proc.is_alive() and proc.exitcode == 0


def _token_output_to_wire(request_id: str, output: TokenOutput) -> TokenDeltaMsg:
    return TokenDeltaMsg(
        request_id=request_id,
        token_id=output.token_id,
        text=output.text,
        reasoning=output.reasoning,
        text_delta=output.text_delta,
        reasoning_delta=output.reasoning_delta,
        finished=output.finished,
        finish_reason=output.finish_reason,
        prompt_tokens=output.prompt_tokens,
        completion_tokens=output.completion_tokens,
        token_ids=output.token_ids,
        tool_call_deltas=tuple(
            ToolCallDeltaWire(
                index=d.index, id=d.id, name=d.name, arguments_delta=d.arguments
            )
            for d in output.tool_call_deltas
        ),
        tool_calls=tuple(
            ParsedToolCallWire(
                id=c.id, name=c.name, arguments=c.arguments, complete=c.complete
            )
            for c in output.tool_calls
        ),
    )


def _wire_to_token_output(msg: TokenDeltaMsg) -> TokenOutput:
    return TokenOutput(
        token_id=msg.token_id,
        text=msg.text,
        reasoning=msg.reasoning,
        text_delta=msg.text_delta,
        reasoning_delta=msg.reasoning_delta,
        finished=msg.finished,
        finish_reason=msg.finish_reason,
        prompt_tokens=msg.prompt_tokens,
        completion_tokens=msg.completion_tokens,
        token_ids=msg.token_ids,
        tool_call_deltas=tuple(
            ToolCallDelta(
                index=d.index, id=d.id, name=d.name, arguments=d.arguments_delta
            )
            for d in msg.tool_call_deltas
        ),
        tool_calls=tuple(
            ParsedToolCall(
                id=c.id, name=c.name, arguments=c.arguments, complete=c.complete
            )
            for c in msg.tool_calls
        ),
    )


class EngineCoreServer:
    """Runs ``AsyncLLMEngine`` inside the isolated ``engine-core`` process."""

    def __init__(self, engine: Any, sock: socket.socket) -> None:
        self._engine = engine
        self._sock = sock
        self._write_lock = asyncio.Lock()
        self._request_tasks: dict[str, asyncio.Task] = {}

    async def _send(self, writer: asyncio.StreamWriter, msg) -> None:
        payload = encode_core_message(msg)
        async with self._write_lock:
            await write_frame(writer, payload)

    async def _run_request(
        self,
        cmd: SubmitRequestCmd,
        writer: asyncio.StreamWriter,
    ) -> None:
        gen_cfg = GenerateConfig(**cmd.generate_config)
        parser_spec = (
            OutputParserSpec(**cmd.output_parser_spec)
            if cmd.output_parser_spec is not None
            else None
        )
        constraint_spec = (
            ConstraintSpec.from_wire(cmd.constraint_spec)
            if cmd.constraint_spec is not None
            else None
        )
        kwargs: dict[str, Any] = {}
        if cmd.prompt_token_ids is not None:
            kwargs["prompt_token_ids"] = cmd.prompt_token_ids
        if parser_spec is not None:
            kwargs["output_parser_spec"] = parser_spec
        if constraint_spec is not None:
            kwargs["constraint_spec"] = constraint_spec

        stream = self._engine.add_request(cmd.request_id, cmd.prompt, gen_cfg, **kwargs)
        try:
            async with contextlib.aclosing(stream):
                async for output in stream:
                    await self._send(writer, _token_output_to_wire(cmd.request_id, output))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("EngineCore request %s failed", cmd.request_id)
            error_type = "ValueError" if isinstance(exc, ValueError) else "RuntimeError"
            with contextlib.suppress(Exception):
                await self._send(
                    writer,
                    RequestErrorMsg(request_id=cmd.request_id, error=str(exc), error_type=error_type),
                )
        finally:
            self._request_tasks.pop(cmd.request_id, None)

    async def _handle_rpc(self, cmd: FrontendCommand, writer: asyncio.StreamWriter) -> None:
        rpc_id = cmd.rpc_id
        try:
            if isinstance(cmd, HealthCheckCmd):
                ready = bool(self._engine.is_ready())
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=b"1" if ready else b"0"))
            elif isinstance(cmd, MetricsCmd):
                if cmd.prometheus:
                    body = self._engine.metrics.render_prometheus().encode("utf-8")
                else:
                    body = json.dumps(self._engine.metrics.snapshot()).encode("utf-8")
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=body))
            elif isinstance(cmd, ResetPrefixCacheCmd):
                cleared = self._engine.reset_prefix_cache()
                body = json.dumps({"cleared": cleared}).encode("utf-8")
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True, payload=body))
            elif isinstance(cmd, ProfileCmd):
                await set_local_and_engine_profile(self._engine, cmd.active)
                await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=True))
        except Exception as exc:
            await self._send(writer, RpcReplyMsg(rpc_id=rpc_id, ok=False, error=str(exc)))

    async def serve(self) -> bool:
        reader, writer = await asyncio.open_unix_connection(sock=self._sock)
        started = False
        stop_ok = True
        try:
            await self._engine.start()
            started = True
            await self._send(writer, CoreReadyMsg(ok=True))
        except Exception as exc:
            logger.exception("EngineCore startup failed")
            with contextlib.suppress(Exception):
                await self._send(writer, CoreReadyMsg(ok=False, error=str(exc)))
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            return False

        try:
            while True:
                raw = await read_frame(reader)
                if raw is None:
                    break
                cmd = decode_frontend_command(raw)
                if isinstance(cmd, ShutdownCoreCmd):
                    break
                if isinstance(cmd, SubmitRequestCmd):
                    task = asyncio.create_task(self._run_request(cmd, writer))
                    self._request_tasks[cmd.request_id] = task
                elif isinstance(cmd, AbortRequestCmd):
                    task = self._request_tasks.pop(cmd.request_id, None)
                    if task is not None and not task.done():
                        task.cancel()
                    else:
                        await self._engine.abort_request(cmd.request_id)
                else:
                    asyncio.create_task(self._handle_rpc(cmd, writer))
        finally:
            pending = list(self._request_tasks.values())
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            self._request_tasks.clear()
            if started:
                try:
                    stopped = await self._engine.stop()
                    if stopped is False:
                        stop_ok = False
                except Exception:
                    logger.exception("EngineCore shutdown failed")
                    stop_ok = False
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
        return stop_ok


def _default_engine_factory(config: EngineConfig) -> AsyncLLMEngine:
    from pypto_serving.model.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(config.model_dir)
    return AsyncLLMEngine(config=config, tokenizer=tokenizer)


def _engine_core_entry(
    config: EngineConfig,
    core_sock: socket.socket,
    engine_factory: Callable[[EngineConfig], Any] | None = None,
) -> None:
    from pypto_serving.serving.utils.env import configure_runtime_logging

    # Ignore process-group SIGINT/SIGTERM so cooperative shutdown is driven by
    # ShutdownCoreCmd (or parent socket EOF) and AsyncLLMEngine.stop() always
    # finishes reaping serving-worker and NPU shared-memory segments.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    configure_runtime_logging()
    if getattr(config, "profile_config", None) is not None:
        configure_profiler(
            config.profile_config,
            process_name="pypto-engine-core",
            initially_active=False,
        )
    factory = engine_factory or _default_engine_factory
    engine = factory(config)
    server = EngineCoreServer(engine, core_sock)
    ok = False
    try:
        ok = asyncio.run(server.serve())
    finally:
        with contextlib.suppress(Exception):
            merge_profile()
    if not ok:
        sys.exit(1)


class _RemoteMetricsProxy:
    """Async metrics facade backed by EngineCore RPCs."""

    def __init__(self, client: FrontendEngineClient) -> None:
        self._client = client

    async def snapshot(self) -> dict[str, Any]:
        payload = await self._client._rpc(MetricsCmd(rpc_id=0, prometheus=False))
        return json.loads(payload.decode("utf-8"))

    async def render_prometheus(self) -> str:
        payload = await self._client._rpc(MetricsCmd(rpc_id=0, prometheus=True))
        return payload.decode("utf-8")


class FrontendEngineClient:
    """AsyncLLMEngine-compatible frontend facade backed by an isolated EngineCore process."""

    def __init__(
        self,
        config: EngineConfig,
        tokenizer: Any,
        *,
        engine_factory: Callable[[EngineConfig], Any] | None = None,
        startup_timeout: float | None = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self._engine_factory = engine_factory
        self._startup_timeout = (
            float(startup_timeout)
            if startup_timeout is not None
            else float(os.environ.get("PYPTO_WORKER_INIT_TIMEOUT", "1800"))
        )
        self.metrics = _RemoteMetricsProxy(self)
        self._process: mp.Process | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._write_lock = asyncio.Lock()
        self._reader_task: asyncio.Task | None = None
        self._ready = False
        self._rpc_seq = 0
        self._pending_rpcs: dict[int, asyncio.Future[bytes]] = {}
        self._request_queues: dict[str, asyncio.Queue[TokenOutput | Exception | None]] = {}

    async def _send_cmd(self, cmd: FrontendCommand, *, timeout: float | None = None) -> None:
        if self._writer is None:
            raise RuntimeError("FrontendEngineClient is not connected")
        payload = encode_frontend_command(cmd)

        async def _write() -> None:
            async with self._write_lock:
                await write_frame(self._writer, payload)

        if timeout is None:
            await _write()
        else:
            await asyncio.wait_for(_write(), timeout=max(0.0, timeout))

    async def _rpc(self, cmd_template: FrontendCommand, *, timeout: float = 30.0) -> bytes:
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
                msg = decode_core_message(raw)
                if isinstance(msg, TokenDeltaMsg):
                    q = self._request_queues.get(msg.request_id)
                    if q is not None:
                        q.put_nowait(_wire_to_token_output(msg))
                        if msg.finished:
                            q.put_nowait(None)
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
                            fut.set_exception(RuntimeError(msg.error or "EngineCore RPC failed"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("EngineCore IPC reader stopped: %s", exc)
        finally:
            self._ready = False
            disconnect = RuntimeError("EngineCore process disconnected")
            for fut in list(self._pending_rpcs.values()):
                if not fut.done():
                    fut.set_exception(disconnect)
            for q in list(self._request_queues.values()):
                q.put_nowait(disconnect)

    async def start(self) -> None:
        ctx = mp.get_context("spawn")
        frontend_sock, core_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        proc = ctx.Process(
            target=_engine_core_entry,
            args=(self.config, core_sock, self._engine_factory),
            name="pypto-engine-core",
            daemon=False,
        )
        proc.start()
        core_sock.close()
        self._process = proc
        self._reader, self._writer = await asyncio.open_unix_connection(sock=frontend_sock)
        try:
            raw = await asyncio.wait_for(read_frame(self._reader), timeout=self._startup_timeout)
            if raw is None:
                raise RuntimeError("EngineCore exited before completing startup handshake")
            msg = decode_core_message(raw)
            if not isinstance(msg, CoreReadyMsg) or not msg.ok:
                err = getattr(msg, "error", "unexpected startup handshake")
                raise RuntimeError(f"EngineCore failed to start: {err}")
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
            payload = encode_frontend_command(ShutdownCoreCmd())
            async with self._write_lock:
                await write_frame(writer, payload)

        return await stop_core_process(
            proc,
            send_shutdown=_send_shutdown if writer is not None else None,
            reader_task=reader_task,
            writer=writer,
        )

    def is_ready(self) -> bool:
        return self._ready and self._process is not None and self._process.is_alive()

    async def check_health(self, *, timeout: float = 5.0) -> bool:
        """Query live readiness from EngineCore, reflecting worker or loop failures."""
        if not self.is_ready():
            return False
        try:
            payload = await self._rpc(HealthCheckCmd(rpc_id=0), timeout=timeout)
            return payload == b"1"
        except Exception:
            return False

    async def reset_prefix_cache(self) -> int | None:
        payload = await self._rpc(ResetPrefixCacheCmd(rpc_id=0))
        return json.loads(payload.decode("utf-8")).get("cleared")

    async def start_profile(self) -> None:
        await self._rpc(ProfileCmd(rpc_id=0, active=True))

    async def stop_profile(self) -> None:
        await self._rpc(ProfileCmd(rpc_id=0, active=False))

    async def add_request(
        self,
        request_id: str,
        prompt: str,
        config: GenerateConfig,
        *,
        prompt_token_ids: list[int] | None = None,
        output_parser_spec: OutputParserSpec | None = None,
        constraint_spec: ConstraintSpec | None = None,
    ) -> AsyncIterator[TokenOutput]:
        if not self.is_ready():
            raise RuntimeError("EngineCore is not ready")
        q: asyncio.Queue[TokenOutput | Exception | None] = asyncio.Queue()
        self._request_queues[request_id] = q
        cmd = SubmitRequestCmd(
            request_id=request_id,
            prompt=prompt,
            generate_config=dataclasses.asdict(config),
            prompt_token_ids=list(prompt_token_ids) if prompt_token_ids is not None else None,
            output_parser_spec=(
                dataclasses.asdict(output_parser_spec) if output_parser_spec is not None else None
            ),
            constraint_spec=constraint_spec.to_wire() if constraint_spec is not None else None,
        )
        completed = False
        try:
            await self._send_cmd(cmd)
            while True:
                item = await q.get()
                if item is None:
                    completed = True
                    return
                if isinstance(item, Exception):
                    completed = True
                    raise item
                yield item
                if item.finished:
                    completed = True
                    return
        finally:
            self._request_queues.pop(request_id, None)
            if not completed and self._writer is not None:
                with contextlib.suppress(Exception):
                    await self._send_cmd(AbortRequestCmd(request_id=request_id))
