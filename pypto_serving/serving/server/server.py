# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib.util
import json
import logging
import time
import uuid
from typing import Literal

from pypto_serving.config.types import GenerateConfig
from pypto_serving.model.model_family import read_model_config
from pypto_serving.serving.agent_scheduling.agent_identity import (
    AGENT_SESSION_ID_PATTERN,
    AgentIdentity,
    MetadataError,
    parse_agent_identity,
)
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.constraints.provider import XGrammarProvider
from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, TokenOutput
from pypto_serving.serving.reasoning import OutputParserSpec, ToolCallDelta, supports_tool_calls
from pypto_serving.tools.profile import (
    get_profiler,
    merge_profile,
    profile_instant,
    profile_span,
    start_profile as start_sa_profile,
    stop_profile as stop_sa_profile,
)

logger = logging.getLogger(__name__)

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer, model_validator
except ImportError as e:
    raise ImportError(
        "Serving requires fastapi and pydantic. Install with: pip install fastapi uvicorn sse-starlette pydantic"
    ) from e


# --- Request/Response Models ---

class CompletionRequest(BaseModel):
    model: str = ""
    prompt: str = ""
    # Sampling fields are optional: omitted fields fall back to the server's
    # default GenerateConfig (from --generate-config, else GenerateConfig()).
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: list[str] | None = None
    stream: bool = False


class FunctionDefinition(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    description: str | None = None
    parameters: dict = Field(default_factory=lambda: {"type": "object", "properties": {}})
    strict: bool | None = None


class ChatTool(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDefinition


class FunctionCall(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    arguments: str


class ToolCall(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["function"] = "function"
    function: FunctionCall


class ChatMessage(BaseModel):
    role: str
    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        for key in ("tool_calls", "tool_call_id"):
            if not data.get(key):
                data.pop(key, None)
        return data


class DeltaFunctionCall(BaseModel):
    name: str | None = None
    arguments: str | None = None


class DeltaToolCall(BaseModel):
    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: DeltaFunctionCall

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = {key: value for key, value in handler(self).items() if value is not None}
        data["function"] = {key: value for key, value in data["function"].items() if value is not None}
        return data


class ChatDelta(ChatMessage):
    tool_calls: list[DeltaToolCall] | None = None


class AgentSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=AGENT_SESSION_ID_PATTERN,
        strict=True,
    )


class AgentHint(AgentSession):
    # Text-action agents must explicitly confirm task completion. Structured
    # Chat agents can opt into upstream stop/tool-call response semantics.
    lifecycle_mode: Literal["explicit", "chat"] = "explicit"
    parent_session_id: str | None = Field(
        default=None, min_length=1, max_length=128,
        pattern=AGENT_SESSION_ID_PATTERN, strict=True,
    )
    blocks_parent: bool | None = None
    expected_resume: bool | None = Field(default=None, deprecated=True, description="Ignored by scheduling.")


class AgentLifecycleRequest(AgentSession):
    request_id: str = Field(min_length=1, max_length=128, strict=True)
    lifecycle: Literal["unknown", "continue", "terminal"]


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    min_tokens: int | None = Field(default=None, ge=0)
    ignore_eos: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: list[str] | None = None
    stream: bool = False
    reasoning_effort: ReasoningEffort | None = None
    chat_template_kwargs: dict | None = None
    include_reasoning: bool = True
    tools: list[ChatTool] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool = True
    @model_validator(mode="after")
    def _validate_selected_token_limit(self) -> ChatCompletionRequest:
        field = "max_completion_tokens" if self.max_completion_tokens is not None else "max_tokens"
        limit = self.max_completion_tokens if self.max_completion_tokens is not None else self.max_tokens
        if limit is not None and limit <= 0:
            raise ValueError(f"{field} must be a positive integer")
        return self


class AgentChatCompletionRequest(ChatCompletionRequest):
    agent_hint: AgentHint | None = None
    vllm_xargs: dict | None = None


class CompletionChoice(BaseModel):
    index: int = 0
    text: str = ""
    finish_reason: str | None = None


class ResponseUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: ResponseUsage | None = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage | None = None
    delta: ChatDelta | None = None
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ResponseUsage | None = None


# --- Server ---

class ServingServer:
    def __init__(
        self,
        async_engine: AsyncLLMEngine,
        model_id: str,
        generate_config: GenerateConfig,
    ) -> None:
        self.engine = async_engine
        self.model_id = model_id
        # Server-wide generate defaults. Fields the HTTP request omits fall
        # back to this config; explicit per-request fields still win.
        self.generate_config = generate_config
        self.app = FastAPI(title="PyPTO Serving")
        self._profile_lock = asyncio.Lock()
        self._constraint_preflight_lock = asyncio.Lock()
        self._constraint_preflight_provider: XGrammarProvider | None = None
        self._register_exception_handlers()
        self._register_routes()

    def _register_exception_handlers(self) -> None:
        # Surface scheduler/engine rejections (e.g. a prompt longer than
        # max_seq_len) as a clean HTTP 400 instead of an unhandled 500.
        @self.app.exception_handler(ValueError)
        async def _value_error_handler(request, exc: ValueError) -> JSONResponse:  # noqa: ANN001
            return JSONResponse(
                status_code=400,
                content={"object": "error", "message": str(exc)},
            )

    def _register_routes(self) -> None:
        self.app.add_api_route("/health", self._health, methods=["GET"])
        self.app.add_api_route("/v1/models", self._list_models, methods=["GET"])
        self.app.add_api_route("/v1/completions", self._completions, methods=["POST"], response_model=None)
        chat = self._agent_chat_completions if self._agent_scheduling_enabled() else self._chat_completions
        self.app.add_api_route("/v1/chat/completions", chat, methods=["POST"], response_model=None)
        self.app.add_api_route("/v1/agent/lifecycle", self._agent_lifecycle, methods=["POST"])
        if getattr(self.engine, "metrics", None) is not None:
            self.app.add_api_route("/metrics", self._metrics, methods=["GET"])
            self.app.add_api_route("/metrics/json", self._metrics_json, methods=["GET"])
        if get_profiler(initially_active=False).enabled:
            self.app.add_api_route("/start_profile", self._start_profile, methods=["POST"])
            self.app.add_api_route("/stop_profile", self._stop_profile, methods=["POST"])

    async def _health(self) -> JSONResponse:
        """Report serving readiness, not just route liveness."""
        if not self.engine.is_ready():
            return JSONResponse({"status": "not_ready"}, status_code=503)
        return JSONResponse({"status": "ok"})

    async def _list_models(self) -> JSONResponse:
        return JSONResponse({
            "object": "list",
            "data": [{"id": self.model_id, "object": "model", "owned_by": "pypto"}],
        })

    async def _metrics(self) -> Response:
        return Response(
            content=self.engine.metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4",
        )

    async def _metrics_json(self) -> JSONResponse:
        return JSONResponse(self.engine.metrics.snapshot())

    async def _start_profile(self) -> Response:
        async with self._profile_lock:
            logger.info("Starting SA profiler...")
            main_started = start_sa_profile()
            try:
                await self.engine.start_profile()
            except Exception:
                if main_started:
                    stop_sa_profile()
                raise
            logger.info("SA profiler started")
        return Response(status_code=200)

    async def _stop_profile(self) -> Response:
        async with self._profile_lock:
            logger.info("Stopping SA profiler...")
            stop_error = None
            try:
                await self.engine.stop_profile()
            except Exception as exc:
                stop_error = exc
            stop_sa_profile()
            try:
                event_count = merge_profile()
            except Exception:
                if stop_error is None:
                    raise
                logger.exception(
                    "Failed to merge SA profile after worker profile stop failed"
                )
            else:
                logger.info("SA profiler stopped; merged %d events", event_count)
            if stop_error is not None:
                raise stop_error
        return Response(status_code=200)

    def _resolve_generate_config(self, request: CompletionRequest | ChatCompletionRequest) -> GenerateConfig:
        """Build the per-request config from the server-wide defaults.

        A field the request explicitly sets wins, including "empty" values
        that clear a server default (``stop: []`` clears the server stop
        strings, ``top_k: null`` disables the server top-k). Token limits
        instead use the first non-null value. Omitted fields fall back to
        ``self.generate_config``.
        """
        defaults = self.generate_config
        provided = request.model_fields_set

        if "stop" in provided:
            stop = tuple(request.stop) if request.stop else ()
        else:
            stop = defaults.stop

        if isinstance(request, ChatCompletionRequest) and request.max_completion_tokens is not None:
            max_new_tokens = request.max_completion_tokens
        elif isinstance(request, ChatCompletionRequest) and request.max_tokens is not None:
            max_new_tokens = request.max_tokens
        elif isinstance(request, CompletionRequest) and request.max_tokens is not None:
            max_new_tokens = request.max_tokens
        else:
            max_new_tokens = defaults.max_new_tokens

        min_tokens = (
            request.min_tokens
            if isinstance(request, ChatCompletionRequest) and request.min_tokens is not None
            else defaults.min_tokens
        )
        config = GenerateConfig(
            max_new_tokens=max_new_tokens,
            min_tokens=min_tokens,
            temperature=request.temperature
            if "temperature" in provided
            else defaults.temperature,
            top_p=request.top_p if "top_p" in provided else defaults.top_p,
            top_k=request.top_k if "top_k" in provided else defaults.top_k,
            seed=request.seed if "seed" in provided else defaults.seed,
            stop=stop,
            stream=request.stream if "stream" in provided else defaults.stream,
            ignore_eos=(
                request.ignore_eos
                if isinstance(request, ChatCompletionRequest) and request.ignore_eos is not None
                else defaults.ignore_eos
            ),
        )
        return config

    async def _disconnect_aware_outputs(self, outputs, http_request: Request | None):
        """Close the engine generator when a non-streaming client disconnects."""
        async def watch_disconnect():
            # FastAPI has already read the body. Observe the ASGI disconnect
            # directly so cancellation of the watcher cannot be swallowed.
            while True:
                if (await http_request.receive())["type"] == "http.disconnect":
                    return

        watcher = asyncio.create_task(watch_disconnect()) if http_request is not None else None
        try:
            async with contextlib.aclosing(outputs):
                while True:
                    if watcher is None:
                        try:
                            output = await anext(outputs)
                        except StopAsyncIteration:
                            break
                    else:
                        pending = asyncio.create_task(anext(outputs))
                        try:
                            done, _ = await asyncio.wait((pending, watcher), return_when=asyncio.FIRST_COMPLETED)
                            if watcher in done:
                                watcher.result()
                                raise HTTPException(status_code=499, detail="Client disconnected")
                            try:
                                output = pending.result()
                            except StopAsyncIteration:
                                break
                        finally:
                            if not pending.done():
                                pending.cancel()
                            await asyncio.gather(pending, return_exceptions=True)
                    yield output
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    def prepare_completion(self, request: CompletionRequest) -> tuple[str, GenerateConfig]:
        config = dataclasses.replace(self._resolve_generate_config(request), ignore_eos=True)
        return request.prompt, config

    async def _completions(
        self, request: CompletionRequest, http_request: Request = None,
    ) -> StreamingResponse | JSONResponse:
        request_id = f"cmpl-{uuid.uuid4().hex[:8]}"
        _, config = self.prepare_completion(request)
        return await self.completion_response(request_id, request, config, http_request=http_request)

    async def completion_response(
        self, request_id, request, config, *, http_request: Request | None = None,
    ) -> StreamingResponse | JSONResponse:
        agent_identity = self._agent_identity(request, http_request)
        agent_kwargs = (
            {"agent_session_id": agent_identity.program_id, "agent_identity": agent_identity}
            if agent_identity is not None else {}
        )

        with profile_span(
            "http.completions",
            cat="request",
            args={"request_id": request_id, "max_tokens": config.max_new_tokens, "stream": request.stream},
        ):
            if request.stream:
                return StreamingResponse(
                    self._stream_completion(
                        request_id, request.prompt, config, request.model or self.model_id,
                        agent_identity=agent_identity,
                    ),
                    media_type="text/event-stream",
                )

            full_text = ""
            finish_reason = ""
            usage = None
            outputs = self._disconnect_aware_outputs(
                self.engine.add_request(request_id, request.prompt, config, **agent_kwargs), http_request,
            )
            async for output in outputs:
                if output.text:
                    full_text = output.text
                if output.finished:
                    finish_reason = self._map_finish_reason(output.finish_reason)
                    usage = ResponseUsage(
                        prompt_tokens=output.prompt_tokens,
                        completion_tokens=output.completion_tokens,
                        total_tokens=output.prompt_tokens + output.completion_tokens,
                    )

            response = CompletionResponse(
                id=request_id,
                created=int(time.time()),
                model=request.model or self.model_id,
                choices=[CompletionChoice(text=full_text, finish_reason=finish_reason)],
                usage=usage,
            )
            return JSONResponse(response.model_dump())

    async def prepare_chat(self, request: ChatCompletionRequest):
        output_parser_spec = self._output_parser_spec(request)
        constraint_spec = self._constraint_spec(request, output_parser_spec)
        if constraint_spec is not None:
            await self._preflight_constraint(constraint_spec)
        prompt = self._apply_chat_template(
            request.messages,
            request.chat_template_kwargs,
            reasoning_effort=request.reasoning_effort,
            tools=request.tools,
        )
        config = self._resolve_generate_config(request)
        return prompt, config, output_parser_spec, constraint_spec

    async def _agent_chat_completions(
        self, request: AgentChatCompletionRequest, http_request: Request = None,
    ) -> StreamingResponse | JSONResponse:
        return await self._chat_completions(request, http_request)

    async def _chat_completions(
        self, request: ChatCompletionRequest, http_request: Request = None,
    ) -> StreamingResponse | JSONResponse:
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        prompt, config, output_parser_spec, constraint_spec = await self.prepare_chat(request)
        return await self.chat_response(
            request_id, request, prompt, config, output_parser_spec, constraint_spec, http_request=http_request,
        )

    async def chat_response(
        self, request_id, request, prompt, config, output_parser_spec, constraint_spec,
        *, http_request: Request | None = None,
    ) -> StreamingResponse | JSONResponse:
        agent_identity = self._agent_identity(request, http_request)
        agent_session_id = agent_identity.program_id if agent_identity is not None else None
        hint = request.agent_hint if isinstance(request, AgentChatCompletionRequest) else None
        lifecycle_mode = hint.lifecycle_mode if hint is not None else "explicit"

        with profile_span(
            "http.chat_completions",
            cat="request",
            args={"request_id": request_id, "max_tokens": config.max_new_tokens, "stream": request.stream},
        ):
            if request.stream:
                return StreamingResponse(
                    self._stream_chat_completion(
                        request_id,
                        prompt,
                        config,
                        request.model or self.model_id,
                        output_parser_spec=output_parser_spec,
                        constraint_spec=constraint_spec,
                        parallel_tool_calls=request.parallel_tool_calls,
                        agent_session_id=agent_session_id,
                        agent_identity=agent_identity,
                        agent_lifecycle_mode=lifecycle_mode,
                    ),
                    media_type="text/event-stream",
                )

            full_text = ""
            full_reasoning = ""
            tool_calls = ()
            finish_reason = ""
            usage = None
            kwargs = (
                {"agent_session_id": agent_session_id, "agent_identity": agent_identity}
                if agent_identity is not None else {}
            )
            outputs = self._disconnect_aware_outputs(
                self.engine.add_request(
                    request_id,
                    prompt,
                    config,
                    output_parser_spec=output_parser_spec,
                    **({"constraint_spec": constraint_spec} if constraint_spec else {}),
                    **kwargs,
                ),
                http_request,
            )
            async for output in outputs:
                if output.text:
                    full_text = output.text
                if output.reasoning:
                    full_reasoning = output.reasoning
                if output.finished:
                    finish_reason = self._chat_finish_reason(output)
                    self._observe_chat_lifecycle(agent_session_id, request_id, lifecycle_mode, output)
                    tool_calls = output.tool_calls if request.parallel_tool_calls else output.tool_calls[:1]
                    usage = ResponseUsage(
                        prompt_tokens=output.prompt_tokens,
                        completion_tokens=output.completion_tokens,
                        total_tokens=output.prompt_tokens + output.completion_tokens,
                    )

            response = ChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model or self.model_id,
                choices=[ChatCompletionChoice(
                    message=ChatMessage(
                        role="assistant",
                        content=full_text or (None if tool_calls else ""),
                        reasoning=full_reasoning or None,
                        tool_calls=[
                            ToolCall(id=call.id, function=FunctionCall(name=call.name, arguments=call.arguments))
                            for call in tool_calls
                        ] or None,
                    ),
                    finish_reason=finish_reason,
                )],
                usage=usage,
            )
            return JSONResponse(response.model_dump())

    def _agent_scheduling_enabled(self) -> bool:
        return getattr(getattr(self.engine, "config", None), "agent_scheduling_mode", None) == "enforce"

    def _agent_identity(
        self, request: CompletionRequest | ChatCompletionRequest, http_request: Request | None,
    ) -> AgentIdentity | None:
        if not self._agent_scheduling_enabled():
            return None
        headers = getattr(http_request, "headers", {})
        chat_request = request if isinstance(request, AgentChatCompletionRequest) else None
        agent_hint = chat_request.agent_hint if chat_request is not None else None
        has_canonical_context = (
            chat_request is not None and bool((chat_request.vllm_xargs or {}).get("agentic_context"))
        )
        if (
            not has_canonical_context
            and agent_hint is None
            and headers.get("x-deepseek-harness-session-id")
            and headers.get("x-deepseek-harness-compact") == "1"
        ):
            return None
        hint = None
        if agent_hint is not None:
            hint = agent_hint.model_dump(exclude_none=True, exclude={"lifecycle_mode", "expected_resume"})
        try:
            identity = parse_agent_identity(
                vllm_xargs=chat_request.vllm_xargs if chat_request is not None else None,
                agent_hint=hint, headers=headers,
            )
            if identity is not None:
                AgentSession(session_id=identity.program_id)
            return identity
        except (MetadataError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def _stream_completion(
        self, request_id: str, prompt: str, config: GenerateConfig, model: str,
        *, agent_identity: AgentIdentity | None = None,
    ):
        chunks = self._stream_completion_chunks(
            request_id, prompt, config, model, agent_identity=agent_identity,
        )
        async with contextlib.aclosing(chunks):
            async for chunk in self._stream_sse_with_error_handling(chunks):
                yield chunk

    async def _stream_completion_chunks(
        self, request_id: str, prompt: str, config: GenerateConfig, model: str,
        *, agent_identity: AgentIdentity | None = None,
    ):
        with profile_span("http.stream_completion", cat="request", args={"request_id": request_id}):
            prev_text = ""
            agent_kwargs = (
                {"agent_session_id": agent_identity.program_id, "agent_identity": agent_identity}
                if agent_identity is not None else {}
            )
            async for output in self.engine.add_request(request_id, prompt, config, **agent_kwargs):
                delta = output.text[len(prev_text):] if output.text else ""
                prev_text = output.text or prev_text
                finish_reason = self._map_finish_reason(output.finish_reason) if output.finished else None

                chunk = CompletionResponse(
                    id=request_id,
                    created=int(time.time()),
                    model=model,
                    choices=[CompletionChoice(text=delta, finish_reason=finish_reason)],
                )
                yield f"data: {json.dumps(chunk.model_dump())}\n\n"

                if output.finished:
                    # Terminal usage chunk (OpenAI stream_options.include_usage
                    # shape): empty choices, authoritative counts from the engine.
                    usage_chunk = CompletionResponse(
                        id=request_id,
                        created=int(time.time()),
                        model=model,
                        choices=[],
                        usage=ResponseUsage(
                            prompt_tokens=output.prompt_tokens,
                            completion_tokens=output.completion_tokens,
                            total_tokens=output.prompt_tokens + output.completion_tokens,
                        ),
                    )
                    yield f"data: {json.dumps(usage_chunk.model_dump())}\n\n"

                    profile_instant(
                        "http.stream_completion.finished",
                        cat="request",
                        args={"request_id": request_id, "finish_reason": finish_reason},
                    )
                    yield "data: [DONE]\n\n"
                    break

    async def _stream_sse_with_error_handling(self, chunks):
        try:
            async for chunk in chunks:
                yield chunk
        except ValueError as exc:
            error = {"error": {"message": str(exc), "type": "invalid_model_output", "code": 400}}
            yield f"data: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"

    async def _stream_chat_completion(
        self,
        request_id: str,
        prompt: str,
        config: GenerateConfig,
        model: str,
        *,
        output_parser_spec: OutputParserSpec | None = None,
        constraint_spec: ConstraintSpec | None = None,
        parallel_tool_calls: bool = True,
        agent_session_id: str | None = None,
        agent_identity: AgentIdentity | None = None,
        agent_lifecycle_mode: str = "explicit",
    ):
        chunks = self._stream_chat_chunks(
            request_id, prompt, config, model, output_parser_spec=output_parser_spec,
            constraint_spec=constraint_spec,
            parallel_tool_calls=parallel_tool_calls, agent_session_id=agent_session_id,
            agent_identity=agent_identity,
            agent_lifecycle_mode=agent_lifecycle_mode,
        )
        async with contextlib.aclosing(chunks):
            async for chunk in self._stream_sse_with_error_handling(chunks):
                yield chunk

    async def _stream_chat_chunks(
        self,
        request_id: str,
        prompt: str,
        config: GenerateConfig,
        model: str,
        *,
        output_parser_spec: OutputParserSpec | None,
        constraint_spec: ConstraintSpec | None,
        parallel_tool_calls: bool,
        agent_session_id: str | None = None,
        agent_identity: AgentIdentity | None = None,
        agent_lifecycle_mode: str = "explicit",
    ):
        with profile_span("http.stream_chat_completion", cat="request", args={"request_id": request_id}):
            prev_text = ""
            prev_reasoning = ""
            kwargs = (
                {"agent_session_id": agent_session_id, "agent_identity": agent_identity}
                if agent_identity is not None else {}
            )
            outputs = self.engine.add_request(
                request_id,
                prompt,
                config,
                output_parser_spec=output_parser_spec,
                **({"constraint_spec": constraint_spec} if constraint_spec else {}),
                **kwargs,
            )
            async with contextlib.aclosing(outputs):
                async for output in outputs:
                    if output_parser_spec is not None:
                        delta = output.text_delta
                        reasoning_delta = output.reasoning_delta
                    else:
                        delta = output.text[len(prev_text):] if output.text else ""
                        prev_text = output.text or prev_text
                        reasoning_delta = output.reasoning[len(prev_reasoning):] if output.reasoning else ""
                        prev_reasoning = output.reasoning or prev_reasoning
                    finish_reason = self._chat_finish_reason(output) if output.finished else None
                    if output.finished:
                        self._observe_chat_lifecycle(agent_session_id, request_id, agent_lifecycle_mode, output)
                    tool_deltas = [
                        self._tool_delta(item) for item in output.tool_call_deltas
                        if parallel_tool_calls or item.index == 0
                    ]

                    chunk = ChatCompletionResponse(
                        id=request_id,
                        object="chat.completion.chunk",
                        created=int(time.time()),
                        model=model,
                        choices=[ChatCompletionChoice(
                            delta=ChatDelta(
                                role="assistant",
                                content=delta or (None if tool_deltas else ""),
                                reasoning=reasoning_delta or None,
                                tool_calls=tool_deltas or None,
                            ),
                            finish_reason=finish_reason,
                        )],
                    )
                    yield f"data: {json.dumps(chunk.model_dump())}\n\n"

                    if output.finished:
                        usage_chunk = ChatCompletionResponse(
                            id=request_id,
                            object="chat.completion.chunk",
                            created=int(time.time()),
                            model=model,
                            choices=[],
                            usage=ResponseUsage(
                                prompt_tokens=output.prompt_tokens,
                                completion_tokens=output.completion_tokens,
                                total_tokens=output.prompt_tokens + output.completion_tokens,
                            ),
                        )
                        yield f"data: {json.dumps(usage_chunk.model_dump())}\n\n"
                        profile_instant(
                            "http.stream_chat.finished",
                            cat="request",
                            args={"request_id": request_id, "finish_reason": finish_reason},
                        )
                        yield "data: [DONE]\n\n"
                        break

    async def _agent_lifecycle(self, request: AgentLifecycleRequest) -> dict:
        return {"released": self._notify_agent_lifecycle(request.session_id, request.request_id, request.lifecycle)}

    def _notify_agent_lifecycle(self, session_id: str, request_id: str, lifecycle: str) -> bool:
        notify = getattr(self.engine, "observe_agent_lifecycle", None)
        return notify(session_id, request_id, lifecycle) if notify is not None else False

    def _observe_chat_lifecycle(
        self, session_id: str | None, request_id: str, mode: str, output: TokenOutput,
    ) -> None:
        if session_id is None or not output.finished:
            return
        reason = self._chat_finish_reason(output)
        if output.tool_calls or reason == "tool_calls":
            self._notify_agent_lifecycle(session_id, request_id, "continue")
        elif mode == "chat" and reason == "stop":
            self._notify_agent_lifecycle(session_id, request_id, "terminal")

    @staticmethod
    def _tool_delta(delta: ToolCallDelta) -> DeltaToolCall:
        return DeltaToolCall(
            index=delta.index, id=delta.id, type="function" if delta.id else None,
            function=DeltaFunctionCall(name=delta.name, arguments=delta.arguments or None),
        )

    @classmethod
    def _chat_finish_reason(cls, output: TokenOutput) -> str:
        if (
            output.finish_reason in ("FINISHED_EOS", "FINISHED_STOP")
            and output.tool_calls and all(call.complete for call in output.tool_calls)
        ):
            return "tool_calls"
        return cls._map_finish_reason(output.finish_reason)

    def _apply_chat_template(
        self,
        messages: list[ChatMessage],
        chat_template_kwargs: dict | None = None,
        *,
        reasoning_effort: str | None = None,
        tools: list[ChatTool] | None = None,
    ) -> str:
        """Apply the model's official chat template, forwarding chat_template_kwargs.

        ``chat_template_kwargs`` (e.g. ``{"enable_thinking": False}`` for Qwen3) is
        passed straight through to ``apply_chat_template``, mirroring vLLM so clients
        control thinking mode per request.
        """
        hf_messages = [m.model_dump(exclude_none=True) for m in messages]
        for original, message in zip(messages, hf_messages):
            message["content"] = original.content
        kwargs: dict = {"tokenize": False, "add_generation_prompt": True}
        kwargs.update(self._chat_kwargs(chat_template_kwargs, reasoning_effort))
        if tools:
            kwargs["tools"] = [tool.model_dump(exclude_none=True) for tool in tools]
        kwargs["tokenize"] = False
        kwargs["add_generation_prompt"] = True
        return self.engine.tokenizer.apply_chat_template(hf_messages, **kwargs)

    @staticmethod
    def _chat_kwargs(chat_template_kwargs: dict | None, reasoning_effort: str | None) -> dict:
        kwargs = dict(chat_template_kwargs or {})
        if reasoning_effort is not None:
            if reasoning_effort == "none":
                kwargs["enable_thinking"] = False
                kwargs["thinking"] = False
            else:
                kwargs.setdefault("enable_thinking", True)
            kwargs["reasoning_effort"] = reasoning_effort
        return kwargs

    @staticmethod
    def _validate_chat_request(request: ChatCompletionRequest) -> str | dict:
        if "tools" in (request.chat_template_kwargs or {}):
            raise ValueError("tools must be supplied as a top-level request field")
        choice = request.tool_choice
        if choice is None:
            choice = "auto" if request.tools else "none"
        names = [tool.function.name for tool in request.tools or ()]
        if isinstance(choice, dict):
            function = choice.get("function")
            if (
                set(choice) != {"type", "function"}
                or choice.get("type") != "function"
                or not isinstance(function, dict)
                or set(function) != {"name"}
                or function.get("name") not in names
            ):
                raise ValueError("named tool_choice must select a declared function")
        elif choice not in ("none", "auto", "required"):
            raise ValueError("tool_choice must be none, auto, required, or a declared function")
        if choice != "none" and not request.tools:
            raise ValueError("enabled tool_choice requires non-empty tools")
        if len(set(names)) != len(names):
            raise ValueError("tool function names must be unique")
        for message in request.messages:
            calls = message.tool_calls or ()
            if calls and message.role != "assistant":
                raise ValueError("only assistant messages can contain tool_calls")
            if message.content is None and not (message.role == "assistant" and calls):
                raise ValueError("message content must be text, or null for an assistant tool call")
            if message.role == "tool" and not message.tool_call_id:
                raise ValueError("tool messages require tool_call_id")
            if len({call.id for call in calls}) != len(calls):
                raise ValueError("assistant tool call IDs must be unique")
            for call in calls:
                if not isinstance(json.loads(call.function.arguments), dict):
                    raise ValueError("tool call arguments must encode an object")
        return choice

    def _constraint_spec(
        self, request: ChatCompletionRequest, parser_spec: OutputParserSpec | None,
    ) -> ConstraintSpec | None:
        """Enable structural generation only for vLLM-compatible tool-choice cases."""
        choice = self._validate_chat_request(request)
        if choice == "none" or (
            choice == "auto" and not any(tool.function.strict for tool in request.tools or ())
        ):
            return None
        if parser_spec is None or parser_spec.parser_id != "deepseek_v4":
            raise ValueError("the model has no DeepSeek V4 structural-tool format")
        engine_config = getattr(self.engine, "config", None)
        if getattr(engine_config, "executor_cls", None) != "PyptoDeepSeekV4DSparkExecutor":
            raise ValueError("constrained tool generation currently requires DeepSeek V4 DSpark")
        if importlib.util.find_spec("xgrammar") is None:
            raise ValueError("xgrammar is required for constrained tool generation")
        return ConstraintSpec(
            provider_id="xgrammar",
            format_id="deepseek_v4",
            tools=tuple(tool.model_dump(mode="json", exclude_none=True) for tool in request.tools or ()),
            tool_choice=choice,
            reasoning=parser_spec.initial_state == "reasoning",
            parallel_tool_calls=request.parallel_tool_calls,
        )

    async def _preflight_constraint(self, spec: ConstraintSpec, initial_tokens=()) -> None:
        """Reject unsupported schemas before an SSE response or worker batch starts."""
        async with self._constraint_preflight_lock:
            try:
                await asyncio.to_thread(self._compile_constraint_for_preflight, spec, initial_tokens)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"invalid tool constraint: {exc}") from exc

    def _compile_constraint_for_preflight(self, spec: ConstraintSpec, initial_tokens=()) -> None:
        if self._constraint_preflight_provider is None:
            model_vocab_size = int(read_model_config(self.engine.config.model_dir)["vocab_size"])
            self._constraint_preflight_provider = XGrammarProvider(
                self.engine.tokenizer, model_vocab_size
            )
        with profile_span("ServingServer.constraint_preflight", cat="constraints"):
            state = self._constraint_preflight_provider.compile(spec)
        try:
            state.accept(initial_tokens)
        finally:
            state.close()

    def _output_parser_spec(
        self,
        request: ChatCompletionRequest,
    ) -> OutputParserSpec | None:
        """Freeze model-output semantics before generation starts."""
        tool_choice = self._validate_chat_request(request)
        parser_id = getattr(self.engine.tokenizer, "output_parser_id", None)
        has_tool_history = any(m.tool_calls or m.role == "tool" for m in request.messages)
        if (request.tools or has_tool_history) and not supports_tool_calls(parser_id):
            raise ValueError("the model has no tool-call parser")
        if (
            getattr(self.engine.tokenizer, "output_parser_requires_tool_context", False)
            and not (request.tools or has_tool_history)
        ):
            return None
        if not parser_id:
            return None
        kwargs = self._chat_kwargs(request.chat_template_kwargs, request.reasoning_effort)
        thinking = bool(
            kwargs.get("thinking", False) or kwargs.get("enable_thinking", False)
            or kwargs.get("thinking_mode") == "thinking"
        ) and kwargs.get("reasoning_effort") != "none"
        return OutputParserSpec(
            parser_id=str(parser_id),
            initial_state="reasoning" if thinking else "content",
            include_reasoning=request.include_reasoning,
            tool_choice="required" if tool_choice == "required" or isinstance(tool_choice, dict) else tool_choice,
            tool_names=tuple(tool.function.name for tool in request.tools or ()),
        )

    @staticmethod
    def _map_finish_reason(reason: str) -> str:
        mapping = {
            "FINISHED_EOS": "stop",
            "FINISHED_LENGTH": "length",
            "FINISHED_STOP": "stop",
            "FINISHED_ABORTED": "aborted",
            "error": "error",
        }
        return mapping.get(reason, "stop")


def create_serving_app(
    async_engine: AsyncLLMEngine,
    model_id: str,
    generate_config: GenerateConfig,
) -> FastAPI:
    server = ServingServer(async_engine, model_id, generate_config)
    return server.app
