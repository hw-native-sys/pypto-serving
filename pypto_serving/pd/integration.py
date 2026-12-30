# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Optional composition; Serving exposes capabilities, not PD business logic."""

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from contextvars import copy_context
from dataclasses import asdict, dataclass, field, replace
from functools import partial
import json
import logging
import os
import socket
import time
from types import SimpleNamespace
import uuid

from fastapi import Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse
import msgspec

from pypto_serving.serving.engine.async_engine import (
    _TOKENIZE_POOL_MAX_WORKERS,
    AsyncLLMEngine,
    ReplicaEngineCore,
)
from pypto_serving.serving.reasoning import OutputParserSpec
from pypto_serving.serving.sched.scheduler import Scheduler
from pypto_serving.serving.server.server import ChatCompletionRequest, CompletionRequest, ServingServer
from pypto_serving.serving.server.serving_worker import spawn_worker
from pypto_serving.serving.utils.gc_utils import defer_full_gc
from .adapter import select_adapter
from .config import Config, log_context
from .protocol import (CLOSING_HEADER, MAX_RUNNING_HEADER, Binding, CapacityExhausted, Continuation, Node,
                       NodeUnavailable, RequestCancelled, decode, digest)
from .scheduler import PrefillScheduler
from .service import ExecutionError, Service
from .worker import Progress, Services, WorkerSettings
from pypto_serving.observability import pd_diag
from pypto_serving.observability.servingbench_trace import trace_session

_LOGGER_FINISH_REASONS = {"aborted": "finished_aborted", "abort": "finished_aborted"}


def _normalize_finish_reason(value, default="stop"):
    if not isinstance(value, str) or not value.strip():
        return default
    reason = value.strip().lower()
    return _LOGGER_FINISH_REASONS.get(reason, reason)


@dataclass(frozen=True)
class Chunk:
    request: str
    chunk: int
    start: int
    end: int
    final: bool
    first_token: int | None
    blocks: dict[str, tuple[int, ...]]
    partition: int
    state_slots: dict[str, int] = field(default_factory=dict)
    prefix_hit: int | None = None
    diag_ready_ns: int | None = None
    diag_step_id: int | None = None
    diag_sample_ready_ns: int | None = None


class PrefillCore(ReplicaEngineCore):
    publish = None

    def _try_dispatch_step(self):
        # Dispatched batches each need a slot when their results are published.
        # The scheduler accounts for pinned pages in the request's cache partition.
        pending = Counter(s.request.request_id for _, output in self._batch_queue
                          for s in output.scheduled_requests)
        held_with_inflight_chunk = self.scheduler.held_with_inflight_chunk
        held_with_inflight_chunk.clear()
        for request in self.scheduler.running:
            request_id = request.request_id
            entry = self.service.requests.get(request_id)
            queue = self.service.chunks.get(request_id)
            active = entry is not None and not entry.cancelled and entry.error is None and queue is not None
            request.scheduling_held = not active or queue.qsize() + pending[request_id] >= queue.maxsize
            if active and request.scheduling_held and pending[request_id]:
                held_with_inflight_chunk.add(request_id)
        dispatched = super()._try_dispatch_step()
        if dispatched:
            self.scheduler.prepare_after_dispatch()
        return dispatched

    def _process_step_output(self, output, tokens, drafts=None, *, defer_publish=False):
        # Transfer the dispatch snapshot before generic reconciliation releases
        # it: a later chunk may already have rebound the live rolling pages.
        try:
            with self.publish(output, tokens):
                super()._process_step_output(
                    output, tokens, drafts, defer_publish=defer_publish
                )
        except BaseException:
            for scheduled in output.scheduled_requests:
                self.scheduler.discard_scheduled_request(scheduled)
            raise


class Server(ServingServer):
    def __init__(self, service, engine, generate, *, chat_default_max_new_tokens=None):
        self.service, self.real_engine = service, engine
        facade = SimpleNamespace(config=engine.config, tokenizer=engine.tokenizer, metrics=engine.metrics,
                                 add_request=service.outputs, start_profile=engine.start_profile,
                                 stop_profile=engine.stop_profile)
        super().__init__(
            facade,
            engine.config.model_id,
            generate,
            chat_default_max_new_tokens=chat_default_max_new_tokens,
        )
        service.preflight = self._preflight_constraint
        self._tokenizer_pool = (ThreadPoolExecutor(max_workers=_TOKENIZE_POOL_MAX_WORKERS,
                                                   thread_name_prefix="pd-input")
                                if service.role == "prefill" else None)

    async def close_inputs(self):
        if self._tokenizer_pool is not None:
            await asyncio.to_thread(self._tokenizer_pool.shutdown, cancel_futures=True)

    async def _prefill(self, entry, public, kind, peer):
        if kind == "chat":
            prompt, config, parser, constraint = await self.prepare_chat(public)
        else:
            prompt, config = self.prepare_completion(public)
            parser = constraint = None
        self.service.adapter.validate(config)
        rid = entry.binding.request if pd_diag.ENABLED else None
        if pd_diag.ENABLED:
            tokenizer_start = pd_diag.now_ns()
            tokens = tuple(await asyncio.get_running_loop().run_in_executor(
                self._tokenizer_pool, copy_context().run, self.real_engine._tokenize_prompt, prompt))
            tokenizer_end = pd_diag.now_ns() if tokenizer_start is not None else None
            pd_diag.interval("req_resolve", entry.diag_request_start_ns, end_ns=tokenizer_start, rid=rid)
            pd_diag.interval("tokenizer", tokenizer_start, end_ns=tokenizer_end, rid=rid)
            entry.diag_tokenizer_end_ns = tokenizer_end
            metrics = getattr(self.real_engine, "metrics", None)
            if metrics is not None:
                arrival = getattr(entry, "metrics_arrival_monotonic", None)
                metrics.start_request(0, rid,
                                      arrival_monotonic=(arrival if arrival is not None else time.monotonic()),
                                      num_prompt_tokens=len(tokens))
        else:
            tokens = tuple(await asyncio.get_running_loop().run_in_executor(
                self._tokenizer_pool, copy_context().run, self.real_engine._tokenize_prompt, prompt))
        explicit_limit = (
            (public.max_completion_tokens is not None or public.max_tokens is not None)
            if kind == "chat"
            else public.max_tokens is not None
        )
        runtime_cfg = getattr(self.real_engine.config, "runtime_config", None)
        max_seq_len = getattr(runtime_cfg, "max_seq_len", 0) or 0
        remaining = max_seq_len - len(tokens)
        if not explicit_limit and remaining > 0 and config.max_new_tokens > remaining:
            config = replace(config, max_new_tokens=remaining)
        continuation = Continuation(tokens, asdict(config), asdict(parser) if parser else None,
                                    constraint.to_wire() if constraint else None)
        await self.service.prefill(entry, continuation, peer)

    def _register_exception_handlers(self):
        super()._register_exception_handlers()
        self.app.add_exception_handler(NodeUnavailable, self.unavailable)
        self.app.add_exception_handler(RequestCancelled, self.cancelled)
        self.app.add_exception_handler(ExecutionError, self.execution_error)
        self.app.add_exception_handler(CapacityExhausted, self.capacity_exhausted)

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
        return JSONResponse(dict(object="error", code="pd_execution_error", message=str(exc),
                                 request_id=exc.request_id), status_code=500)

    def _register_routes(self):
        super()._register_routes()
        self.app.add_api_route("/internal/pd/descriptor", self.descriptor, methods=["GET"])
        self.app.add_api_route("/internal/pd/abort", self.abort, methods=["POST"])
        self.app.add_api_route("/internal/pd/requests/{request_id}", self.status, methods=["GET"])

    async def status(self, request_id: str):
        return JSONResponse(self.service.status(request_id))

    async def _health(self):
        healthy = self.service.is_ready()
        return JSONResponse(dict(status="ok" if healthy else "unavailable"), status_code=200 if healthy else 503)

    async def _reset_prefix_cache(self):
        if not self.service.is_ready():
            return JSONResponse(dict(status="unavailable"), status_code=503)
        if self.service.requests or self.service.pins.active or self.service.chunks:
            return JSONResponse(
                dict(status="busy", error="Cannot reset prefix cache while PD requests are active"),
                status_code=409,
            )
        try:
            cleared = self.real_engine.reset_prefix_cache()
        except RuntimeError as exc:
            return JSONResponse(dict(status="error", error=str(exc)), status_code=400)
        if cleared is None:
            return JSONResponse(
                dict(status="busy", error="Cannot reset prefix cache while engine requests are active"),
                status_code=409,
            )
        logging.getLogger(__name__).info(
            "PD %s prefix cache reset: cleared %d cached block entries", self.service.role, cleared
        )
        return JSONResponse(dict(status="ok", role=self.service.role, cleared_blocks=cleared), status_code=200)

    async def descriptor(self):
        node = self.service.node
        headers = {}
        if self.service.closing:
            headers[CLOSING_HEADER] = "1"
        if self.service.role == "decode":
            max_running = getattr(getattr(self.service.core, "config", None), "max_num_running_reqs", None)
            if type(max_running) is int and max_running > 0:
                headers[MAX_RUNNING_HEADER] = str(max_running)
        response_headers = headers or None
        if node is None:
            return JSONResponse(dict(error="node initializing"), status_code=503, headers=response_headers)
        return JSONResponse(msgspec.to_builtins(msgspec.structs.replace(
            node, healthy=self.service.is_ready())), headers=response_headers)

    async def abort(self, request: HTTPRequest):
        binding = decode(await request.json(), Binding)
        await self.service.cancel_binding(binding)
        return JSONResponse(dict(accepted=True))

    async def _completions(self, request: HTTPRequest):
        return await self.handle(request, "completion")

    async def _chat_completions(self, request: HTTPRequest):
        return await self.handle(request, "chat")

    async def handle(self, request, kind):
        diag = pd_diag.ENABLED
        resolve_started = pd_diag.now_ns() if diag else None
        arrival_monotonic = time.monotonic() if diag else None
        metrics = getattr(self.real_engine, "metrics", None) if diag else None
        if not self.service.is_ready():
            raise NodeUnavailable("PD node is unavailable")
        context = json.loads(request.headers.get("x-pd-context", "{}"))
        if set(context) != {"binding", "peer"}:
            raise ValueError("generation requires Router PD context")
        binding, peer = decode(context["binding"], Binding), decode(context["peer"], Node)
        if not peer.compatible(self.service.node) or getattr(binding, peer.role) != peer.key:
            raise ValueError("HTTP peer differs from route binding")
        body = await request.body()
        model_cls = CompletionRequest if kind == "completion" else ChatCompletionRequest
        if len(body) >= 32768:
            def _parse_and_digest():
                parsed = json.loads(body)
                return parsed, model_cls.model_validate(parsed), digest(parsed)
            raw, public, input_digest = await asyncio.to_thread(_parse_and_digest)
        else:
            raw = json.loads(body)
            public = model_cls.model_validate(raw)
            input_digest = digest(raw)
        entry = self.service.register_http(binding, raw, input_digest=input_digest)
        if diag:
            if arrival_monotonic is not None:
                entry.metrics_arrival_monotonic = arrival_monotonic
            pd_diag.record_router_duration(request.headers, binding.request, self.service.role)
        if self.service.role == "decode":
            if diag:
                entry.diag_request_start_ns = resolve_started
                entry.diag_resolve_end_ns = pd_diag.now_ns()
                pd_diag.interval("req_resolve", resolve_started, end_ns=entry.diag_resolve_end_ns,
                                 rid=binding.request, role="decode")
        if self.service.role == "prefill":
            try:
                if diag:
                    entry.diag_request_start_ns = resolve_started
                entry.task = asyncio.create_task(self._prefill(entry, public, kind, peer))
                def completed(task):
                    entry.transferred.set()
                    if not task.cancelled():
                        task.exception()
                entry.task.add_done_callback(completed)
                try:
                    await entry.transferred.wait()
                    if entry.error is not None:
                        if isinstance(entry.error, CapacityExhausted):
                            if metrics is not None:
                                metrics.finish_request(0, binding.request, "error", timestamp=time.monotonic())
                            return await self.capacity_exhausted(request, entry.error)
                        raise entry.error
                    if entry.task.done():
                        await entry.task
                except asyncio.CancelledError:
                    await self.service.abort(entry)
                    await asyncio.shield(entry.task)
                    raise
                ready_at = time.monotonic() if diag else None
                response = JSONResponse(dict(request=binding.request, status="ready"))
                if diag:
                    pd_diag.interval("http_complete", resolve_started, rid=binding.request, role="prefill")
                    if metrics is not None:
                        metrics.record_output(0, binding.request, completion_tokens=1,
                                              timestamp=ready_at)
                        metrics.finish_request(0, binding.request, "stop",
                                               timestamp=ready_at)
                return response
            except BaseException as exc:
                if metrics is not None:
                    metrics.finish_request(0, binding.request, "error", timestamp=time.monotonic())
                if isinstance(exc, asyncio.CancelledError):
                    await self.service.abort(entry)
                if entry.error is None:
                    self.service.fail(entry, exc)
                if (entry.task is None or entry.task.done()) and binding.request not in self.service.pins.active:
                    self.service.finish(entry)
                raise
        accepted = False
        try:
            await asyncio.wait_for(entry.prepared.wait(), self.service.config.handoff_timeout)
            if entry.error is not None:
                if isinstance(entry.error, CapacityExhausted):
                    return await self.capacity_exhausted(request, entry.error)
                raise entry.error
            if entry.cancelled:
                raise RequestCancelled("request cancelled")
            continuation = entry.continuation
            if metrics is not None:
                metrics.start_request(0, binding.request,
                                      arrival_monotonic=(arrival_monotonic
                                                         if arrival_monotonic is not None
                                                         else time.monotonic()),
                                      num_prompt_tokens=len(continuation.tokens))
            from pypto_serving.config.types import GenerateConfig
            config = GenerateConfig(**continuation.config)
            if kind == "chat":
                response = await self.chat_response(binding.request, public, "", config,
                    OutputParserSpec(**continuation.parser) if continuation.parser else None, None)
            else:
                response = await self.completion_response(binding.request, public, config)
            if isinstance(response, StreamingResponse):
                if diag:
                    response.body_iterator = self.stream(
                        response.body_iterator, binding.request, resolve_started, metrics, enabled=True)
                else:
                    response.body_iterator = self.stream(response.body_iterator)
            elif diag:
                pd_diag.interval("http_complete", resolve_started, rid=binding.request, role="decode")
                if metrics is not None:
                    ready_at = time.monotonic()
                    completion_tokens = 1
                    finish_reason = "stop"
                    try:
                        decoded = json.loads(response.body)
                        if isinstance(decoded, dict):
                            usage = decoded.get("usage")
                            if isinstance(usage, dict):
                                value = usage.get("completion_tokens")
                                if isinstance(value, int) and value > 0:
                                    completion_tokens = value
                            choices = decoded.get("choices")
                            if isinstance(choices, list) and choices:
                                choice = choices[0]
                                if isinstance(choice, dict):
                                    finish_reason = _normalize_finish_reason(choice.get("finish_reason"))
                    except (ValueError, AttributeError, TypeError):
                        pass
                    metrics.record_output(0, binding.request, completion_tokens=completion_tokens,
                                          timestamp=ready_at)
                    metrics.finish_request(0, binding.request, finish_reason, timestamp=ready_at)
            accepted = True
            return response
        finally:
            if not accepted:
                if metrics is not None:
                    metrics.finish_request(0, binding.request, "error", timestamp=time.monotonic())
                entry.response_closed = True
                await self.service.abort(entry)

    @staticmethod
    async def stream(iterator, request_id=None, resolve_started=None, metrics=None, *, enabled=None):
        from contextlib import aclosing
        if enabled is None:
            enabled = pd_diag.ENABLED and (request_id is not None or metrics is not None)
        if not enabled:
            try:
                async with aclosing(iterator):
                    async for chunk in iterator:
                        yield chunk
            except Exception as exc:
                kind = exc.code if isinstance(exc, RequestCancelled) else "pd_execution_error"
                yield b"data: " + msgspec.json.encode({"error": {"message": str(exc), "type": kind}}) + b"\n\n"
                yield b"data: [DONE]\n\n"
            return
        finish_reason = "finished_aborted"
        saw_error = False
        output_count = 0
        last_output = None
        timing_outputs = request_id is not None
        chunk_finish_reason = ""
        usage_tokens = 0
        try:
            async with aclosing(iterator):
                async for chunk in iterator:
                    prefix = b"data: " if isinstance(chunk, bytes) else "data: "
                    if chunk.startswith(prefix):
                        try:
                            payload = json.loads(chunk[6:])
                        except ValueError:
                            payload = None
                        if isinstance(payload, dict):
                            if payload.get("error") is not None:
                                saw_error = True
                            usage = payload.get("usage")
                            if isinstance(usage, dict):
                                value = usage.get("completion_tokens")
                                if isinstance(value, int) and value > usage_tokens:
                                    usage_tokens = value
                            for choice in payload.get("choices") or ():
                                reason = choice.get("finish_reason") if isinstance(choice, dict) else None
                                if reason:
                                    chunk_finish_reason = reason
                        if pd_diag.has_generated_content(payload):
                            now = pd_diag.now_ns()
                            if timing_outputs:
                                pd_diag.interval("output_interval", last_output, end_ns=now, rid=request_id,
                                                 role="decode", output_index=output_count)
                            last_output = now
                            output_count += 1
                            if metrics is not None:
                                metrics.record_output(0, request_id, completion_tokens=output_count,
                                                      timestamp=time.monotonic())
                            timing_outputs = timing_outputs and output_count < 4
                    yield chunk
            finish_reason = "error" if saw_error else _normalize_finish_reason(chunk_finish_reason)
            if metrics is not None and usage_tokens > output_count:
                metrics.record_output(0, request_id, completion_tokens=usage_tokens,
                                      timestamp=time.monotonic())
            pd_diag.interval("http_complete", resolve_started, rid=request_id, role="decode")
        except Exception as exc:
            finish_reason = "error"
            kind = exc.code if isinstance(exc, RequestCancelled) else "pd_execution_error"
            yield b"data: " + msgspec.json.encode({"error": {"message": str(exc), "type": kind}}) + b"\n\n"
            yield b"data: [DONE]\n\n"
        finally:
            if metrics is not None:
                metrics.finish_request(0, request_id, finish_reason, timestamp=time.monotonic())


class Application:
    def __init__(
        self, engine_config, config, role, endpoint, tokenizer, generate, *, chat_default_max_new_tokens=None
    ):
        self.boot = uuid.uuid4().hex
        self.adapter = select_adapter(engine_config.executor_cls)
        tokens, deployment_kwargs = self.adapter.deployment(engine_config, config, role)
        scheduling, worker = self.adapter.prefill_options(engine_config) if role == "prefill" else ({}, {})
        self.config = config
        parent, channel = socket.socketpair()
        progress = Progress(parent, config.handoff_timeout, config.capacity)
        self.channel, self.progress = channel, progress
        settings = WorkerSettings(self.boot, endpoint.transfer_hostname or endpoint.host,
                                  config.provider, config.capacity, len(config.prefill) + len(config.decode),
                                  config.handoff_timeout, role=role)
        engine_config = replace(engine_config,
            runtime_config=replace(engine_config.runtime_config, num_speculative_tokens=tokens),
            executor_kwargs={**engine_config.executor_kwargs, **deployment_kwargs,
                "runner_extension_factory": partial(self.adapter.worker_factory,
                                                      settings=settings, progress_channel=channel, **worker)})
        self.engine = AsyncLLMEngine(engine_config, tokenizer, core_factory=partial(
            PrefillCore if role == "prefill" else ReplicaEngineCore,
            scheduler_factory=(partial(PrefillScheduler, waiting_window=config.prefill_waiting_window,
                                       **scheduling)
                               if role == "prefill" else Scheduler),
            worker_factory=partial(spawn_worker, services_factory=Services)))
        if pd_diag.ENABLED:
            for core in getattr(self.engine, "_cores", ()):
                core._request_metrics_enabled = False
        self.core = self.engine.single_core()
        self.service = Service(config, endpoint, role, self.adapter, self.core, progress)
        if role == "prefill":
            self.core.service = self.service
            self.core.publish = self.wrap_results()
        self.server = Server(
            self.service,
            self.engine,
            generate,
            chat_default_max_new_tokens=chat_default_max_new_tokens,
        )
        self.app = self.server.app
        self.app.router.lifespan_context = self.lifespan

    @asynccontextmanager
    async def lifespan(self, app):
        await self.start()
        try:
            tier = self.service.cache.tiering
            with defer_full_gc(enabled=self.service.role == "decode" and tier is not None,
                               idle=lambda: not self.service.requests and not tier.loads):
                yield
        finally:
            await self.stop()

    def wrap_results(self):
        @contextmanager
        def complete(output, tokens, drafts=None):
            results = []
            try:
                for scheduled in output.scheduled_requests:
                    if not scheduled.is_prefill:
                        continue
                    request = scheduled.request
                    rid = request.request_id
                    entry = self.service.requests.get(rid)
                    if entry is None or entry.cancelled or request.status.is_finished:
                        continue
                    end = scheduled.num_computed_tokens + scheduled.num_new_tokens
                    final = end >= request.num_prompt_tokens
                    first = tokens.get(rid)
                    if isinstance(first, list):
                        first = first[0] if first else None
                    if final and first is None:
                        raise RuntimeError("final Prefill has no sampled first token")
                    if final and pd_diag.ENABLED:
                        sampled = (output.diag_sample_ready_ns or {}).get(rid)
                        if sampled is not None:
                            pd_diag.interval("prefill_ttft", entry.diag_request_start_ns,
                                             end_ns=sampled, rid=rid, step_id=output.diag_step_id)
                    if scheduled.cache_partition is None:
                        raise RuntimeError("Prefill has no cache partition")
                    diag_ready = output.diag_worker_end_ns if pd_diag.ENABLED else None
                    diag_sample_ready = (
                        (output.diag_sample_ready_ns or {}).get(rid)
                        if final and pd_diag.ENABLED else None
                    )
                    diag_step_id = output.diag_step_id if pd_diag.ENABLED else None
                    result = Chunk(rid, entry.produced_chunks, scheduled.num_computed_tokens,
                        end, final, first, {k: tuple(v) for k, v in scheduled.block_ids_by_group.items()},
                        scheduled.cache_partition, prefix_hit=request.prefix_cache_hit_tokens,
                        diag_ready_ns=diag_ready,
                        diag_sample_ready_ns=diag_sample_ready,
                        diag_step_id=diag_step_id)
                    self.service.pins.retain(result, snapshot=scheduled.group_block_snapshot)
                    scheduled.group_block_snapshot = None
                    results.append((entry, result))
                yield
            except BaseException:
                for _, result in results:
                    self.service.pins.release(result.request, result.chunk)
                raise
            for entry, result in results:
                entry.produced_chunks += 1
                self.service.chunks[result.request].put_nowait(result)
        return complete

    async def start(self):
        self.logs = log_context(self.config, self.service.role, self.service.endpoint.node_id)
        self.logs.__enter__()
        await self.engine.start()
        try:
            if self.channel is not None:
                self.channel.close()
            engine = self.core.config
            eplb = engine.executor_kwargs.get("eplb_config")
            runtime_fields = ("page_size", "max_batch_size", "max_seq_len", "max_num_batched_tokens",
                              "npu_memory_utilization", "kv_dtype", "kv_offload_bytes", "num_speculative_tokens")
            logging.getLogger(__name__).info("[eplb] deployment %s", json.dumps(dict(
                boot=self.boot, node_id=self.service.endpoint.node_id, role=self.service.role,
                model_id=engine.model_id, model_dir=os.path.realpath(engine.model_dir) if engine.model_dir else None,
                eplb=asdict(eplb) if eplb is not None else {"enabled": False},
                runtime={name: getattr(engine.runtime_config, name) for name in runtime_fields})))
            await self.service.start(self.boot, engine.model_id)
        except BaseException:
            try:
                await self.stop()
            except Exception:
                logging.getLogger(__name__).exception("failed to retire PD resources after startup failure")
            raise

    async def stop(self):
        # Unsafe retirement raises before registered allocations can be freed.
        await self.service.close()
        await self.server.close_inputs()
        await self.engine.stop()
        if self.progress is not None:
            await self.progress.close()
        self.logs.__exit__(None, None, None)


def run(args, engine_config, generate, *, chat_default_max_new_tokens=None):
    import uvicorn
    from pypto_serving.tools.profile import configure_profiler
    from pypto_serving.serving.utils.env import configure_runtime_logging, v41_mock_sim_enabled
    from .transfer import provider_class
    from pypto_serving.model.tokenizer import load_tokenizer
    if args.prompt or not args.pd_config:
        raise ValueError("PD requires --pd-config and online serving")
    config = Config.load(args.pd_config)
    if not v41_mock_sim_enabled():
        if config.provider in ("mooncake", "hccs"):
            from pypto_serving.serving.utils.native_buffers import check_buffer_exports
            if not hasattr(os, "pidfd_open"):
                raise ValueError("A3 transfer processes require Linux Python with os.pidfd_open")
            check_buffer_exports()
        provider_class(config.provider).check_available()
    logging.basicConfig(level=logging.INFO)
    configure_runtime_logging()
    configure_profiler(engine_config.profile_config, process_name="pd-api", initially_active=False)
    endpoint = config.endpoint(args.pd_role, args.pd_node_id)
    if args.port != endpoint.port:
        raise ValueError("HTTP --port must equal this node's configured port")
    with trace_session(args.pd_role, args.servingbench_trace) as install_trace:
        application = Application(
            engine_config,
            config,
            args.pd_role,
            endpoint,
            load_tokenizer(engine_config.model_dir),
            generate,
            chat_default_max_new_tokens=chat_default_max_new_tokens,
        )
        access_log = os.environ.get("PYPTO_SERVING_ACCESS_LOG", "0") == "1"
        install_trace(application.app)
        uvicorn.run(application.app, host=args.host, port=args.port, access_log=access_log)
