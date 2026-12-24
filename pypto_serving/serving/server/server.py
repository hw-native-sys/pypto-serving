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
import math
import os
import re
import time
import uuid
from typing import Any, Literal

from pypto_serving.config.types import GenerateConfig
from pypto_serving.model.deepseek_v41.encoding import (
    parse_thinking_option,
    resolve_chat_kwargs as resolve_v41_chat_kwargs,
)
from pypto_serving.model.model_family import read_model_config
from pypto_serving.serving.agent_scheduling.agent_identity import (
    AGENT_SESSION_ID_PATTERN,
    AgentIdentity,
    MetadataError,
    parse_agent_identity,
)
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.constraints.provider import XGrammarProvider
from pypto_serving.serving.engine.async_engine import (
    AsyncLLMEngine,
    TokenOutput,
    run_in_tokenize_pool,
)
from pypto_serving.serving.reasoning import OutputParserSpec, ToolCallDelta, supports_tool_calls
from pypto_serving.serving.sampling.capabilities import sampling_capabilities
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
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer, model_validator
except ImportError as e:
    raise ImportError(
        "Serving requires fastapi and pydantic. Install with: pip install fastapi uvicorn sse-starlette pydantic"
    ) from e


_SCHEMA_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_JSON_SCHEMA_RF_KEYS = frozenset({"name", "schema", "description", "strict"})


def _validate_response_format(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate OpenAI response_format; return None for unconstrained text."""
    if response_format is None:
        return None
    if not isinstance(response_format, dict) or not isinstance(response_format.get("type"), str):
        raise ValueError("response_format must be an object with a string 'type' field")
    rf_type = response_format["type"]
    if rf_type == "text":
        if set(response_format) != {"type"}:
            raise ValueError("response_format type 'text' does not accept extra fields")
        return None
    if rf_type == "json_object":
        if set(response_format) != {"type"}:
            raise ValueError("response_format type 'json_object' does not accept extra fields")
        return {"type": "json_object"}
    if rf_type == "json_schema":
        if set(response_format) != {"type", "json_schema"}:
            raise ValueError("response_format type 'json_schema' requires only 'type' and 'json_schema'")
        js = response_format["json_schema"]
        if not isinstance(js, dict):
            raise ValueError("response_format.json_schema must be an object")
        unknown = set(js) - _JSON_SCHEMA_RF_KEYS
        if unknown:
            raise ValueError(f"unsupported response_format.json_schema fields: {sorted(unknown)}")
        name = js.get("name")
        if not isinstance(name, str) or _SCHEMA_NAME_RE.fullmatch(name) is None:
            raise ValueError("response_format.json_schema.name must match ^[A-Za-z0-9_-]{1,64}$")
        schema = js.get("schema")
        if not isinstance(schema, dict) or not schema:
            raise ValueError("response_format.json_schema.schema must be a non-empty JSON schema object")
        try:
            json.dumps(schema, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid response_format.json_schema.schema: {exc}") from exc
        if "description" in js and js["description"] is not None and not isinstance(js["description"], str):
            raise ValueError("response_format.json_schema.description must be a string")
        if "strict" in js and js["strict"] is not None and type(js["strict"]) is not bool:
            raise ValueError("response_format.json_schema.strict must be a boolean")
        return {"type": "json_schema", "json_schema": dict(js)}
    raise ValueError(
        f"unsupported response_format type {rf_type!r}; supported types are text, json_object, json_schema"
    )


_NON_BOOL_NUMERIC_FIELDS = (
    "max_tokens",
    "max_completion_tokens",
    "min_tokens",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "reasoning_effort",
    "n",
    "best_of",
    "presence_penalty",
    "frequency_penalty",
    "top_logprobs",
)


def _reject_bool_numeric_inputs(values: Any) -> Any:
    if isinstance(values, dict):
        for name in _NON_BOOL_NUMERIC_FIELDS:
            if name in values and type(values[name]) is bool:
                raise ValueError(f"{name} must not be a boolean")
    return values


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_stop_value(stop: str | list[str] | None) -> None:
    if stop is None:
        return
    if isinstance(stop, str):
        if not stop:
            raise ValueError("stop sequence must be a non-empty string")
        return
    if any(not isinstance(item, str) or not item for item in stop):
        raise ValueError("stop sequences must be non-empty strings")


def _validate_sampling_fields(request: Any) -> None:
    if request.temperature is not None:
        if not _is_finite_number(request.temperature) or request.temperature < 0.0:
            raise ValueError("temperature must be a finite number >= 0")
    if request.top_p is not None:
        if not _is_finite_number(request.top_p) or not (0.0 < request.top_p <= 1.0):
            raise ValueError("top_p must be a finite number in (0, 1]")
    if request.top_k is not None:
        if not _is_strict_int(request.top_k) or request.top_k <= 0:
            raise ValueError("top_k must be a positive integer or null")
    if request.seed is not None:
        if not _is_strict_int(request.seed) or request.seed < 0:
            raise ValueError("seed must be a non-negative integer or null")
    _validate_stop_value(request.stop)


def _validate_unsupported_common_fields(request: Any) -> None:
    if request.n is not None and (not _is_strict_int(request.n) or request.n != 1):
        raise ValueError("n must be 1; multiple completions are not supported")
    if request.presence_penalty is not None:
        if not _is_finite_number(request.presence_penalty):
            raise ValueError("presence_penalty must be a finite number")
        if request.presence_penalty != 0.0:
            raise ValueError("presence_penalty is not supported")
    if request.frequency_penalty is not None:
        if not _is_finite_number(request.frequency_penalty):
            raise ValueError("frequency_penalty must be a finite number")
        if request.frequency_penalty != 0.0:
            raise ValueError("frequency_penalty is not supported")
    if request.logit_bias is not None and len(request.logit_bias) > 0:
        raise ValueError("logit_bias is not supported")
    if request.stream_options is not None and not request.stream:
        raise ValueError("stream_options is only allowed when stream=True")


def _normalize_message_content(content: str | list[dict[str, Any]] | None, *, allow_none: bool) -> str | None:
    if content is None:
        if allow_none:
            return None
        raise ValueError("message content must be text, or null for an assistant tool call")
    if isinstance(content, str):
        return content
    if not content:
        if allow_none:
            return None
        raise ValueError("message content array must not be empty")
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            raise ValueError("message content blocks must be objects")
        block_type = block.get("type")
        if block_type != "text":
            raise ValueError(
                f"unsupported content block type {block_type!r}; only pure-text content blocks are supported"
            )
        text = block.get("text")
        if not isinstance(text, str):
            raise ValueError("text content blocks require a string 'text' field")
        parts.append(text)
    return "\n\n".join(parts)


# --- Request/Response Models ---


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_usage: bool = False


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = ""
    prompt: str = ""
    # Sampling fields are optional: omitted fields fall back to the server's
    # default GenerateConfig (from --generate-config, else GenerateConfig()).
    max_tokens: int | None = None
    min_tokens: int | None = None
    ignore_eos: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int | None = None
    best_of: int | None = None
    echo: bool | None = None
    logprobs: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_numbers(cls, values: Any) -> Any:
        return _reject_bool_numeric_inputs(values)

    @model_validator(mode="after")
    def _validate_completion_request(self) -> CompletionRequest:
        if self.max_tokens is not None and (not _is_strict_int(self.max_tokens) or self.max_tokens <= 0):
            raise ValueError("max_tokens must be a positive integer")
        if self.min_tokens is not None and (not _is_strict_int(self.min_tokens) or self.min_tokens < 0):
            raise ValueError("min_tokens must be a non-negative integer")
        if self.max_tokens is not None and self.min_tokens is not None and self.min_tokens > self.max_tokens:
            raise ValueError(f"min_tokens {self.min_tokens} exceeds max_tokens {self.max_tokens}")
        _validate_sampling_fields(self)
        _validate_unsupported_common_fields(self)
        if self.best_of is not None and (not _is_strict_int(self.best_of) or self.best_of != 1):
            raise ValueError("best_of must be 1; multiple candidates are not supported")
        if self.echo:
            raise ValueError("echo is not supported")
        if self.logprobs is not None:
            raise ValueError("logprobs is not supported")
        return self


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
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    # OpenAI SDK response round-trip compatibility fields (accepted when null/empty).
    refusal: str | None = None
    audio: dict[str, Any] | None = None
    function_call: dict[str, Any] | None = None
    annotations: list[Any] | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        for key in ("tool_calls", "tool_call_id", "name", "refusal", "audio", "function_call", "annotations"):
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
    model_config = ConfigDict(extra="forbid")

    model: str = ""
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    min_tokens: int | None = None
    ignore_eos: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    thinking: bool | dict[str, Any] | None = None
    reasoning_effort: ReasoningEffort | int | None = None
    chat_template_kwargs: dict | None = None
    include_reasoning: bool = True
    tools: list[ChatTool] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool = True
    response_format: dict[str, Any] | None = None
    n: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_numbers(cls, values: Any) -> Any:
        return _reject_bool_numeric_inputs(values)


    @model_validator(mode="after")
    def _validate_selected_token_limit(self) -> ChatCompletionRequest:
        field = "max_completion_tokens" if self.max_completion_tokens is not None else "max_tokens"
        limit = self.max_completion_tokens if self.max_completion_tokens is not None else self.max_tokens
        if limit is not None and (not _is_strict_int(limit) or limit <= 0):
            raise ValueError(f"{field} must be a positive integer")
        if self.min_tokens is not None and (not _is_strict_int(self.min_tokens) or self.min_tokens < 0):
            raise ValueError("min_tokens must be a non-negative integer")
        if limit is not None and self.min_tokens is not None and self.min_tokens > limit:
            raise ValueError(f"min_tokens {self.min_tokens} exceeds {field} {limit}")
        _validate_sampling_fields(self)
        _validate_unsupported_common_fields(self)
        if self.logprobs:
            raise ValueError("logprobs is not supported")
        if self.top_logprobs is not None:
            raise ValueError("top_logprobs is not supported")
        if self.thinking is not None:
            parse_thinking_option(self.thinking, field_name="thinking")
        if self.reasoning_effort is not None:
            if isinstance(self.reasoning_effort, bool):
                raise ValueError("reasoning_effort must not be a boolean")
            if isinstance(self.reasoning_effort, int) and not (1 <= self.reasoning_effort <= 100):
                raise ValueError("numeric reasoning_effort must be an integer in [1, 100]")
        if self.response_format is not None:
            _validate_response_format(self.response_format)
        return self


class AgentChatCompletionRequest(ChatCompletionRequest):
    # Keep extension fields opaque at the transport layer so disabled Agent
    # scheduling preserves the baseline Chat API validation behavior.
    agent_hint: Any | None = None
    vllm_xargs: Any | None = None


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
        *,
        chat_default_max_new_tokens: int | None = None,
    ) -> None:
        self.engine = async_engine
        self.model_id = model_id
        # Server-wide generate defaults. Fields the HTTP request omits fall
        # back to this config; explicit per-request fields still win.
        self.generate_config = generate_config
        self.chat_default_max_new_tokens = chat_default_max_new_tokens
        self.app = FastAPI(title="PyPTO Serving")
        self._profile_lock = asyncio.Lock()
        self._constraint_preflight_lock = asyncio.Lock()
        self._constraint_preflight_provider: XGrammarProvider | None = None
        self._register_exception_handlers()
        self._register_routes()

    def _register_exception_handlers(self) -> None:
        # Surface request validation and scheduler/engine rejections as a clean
        # OpenAI-compatible HTTP 400 JSON error before any SSE headers start.
        @self.app.exception_handler(ValueError)
        async def _value_error_handler(request, exc: ValueError) -> JSONResponse:  # noqa: ANN001
            return self._error_response(str(exc), status_code=400)

        @self.app.exception_handler(RequestValidationError)
        async def _validation_error_handler(
            request, exc: RequestValidationError,  # noqa: ANN001
        ) -> JSONResponse:
            errors = exc.errors()
            if errors:
                first = errors[0]
                loc_parts = tuple(first.get("loc", ()))
                loc = ".".join(str(part) for part in loc_parts if part != "body")
                msg = first.get("msg", "invalid request")
                message = f"{loc}: {msg}" if loc else msg
            else:
                message = str(exc)
            agent_error = request.url.path == "/v1/agent/lifecycle" or any(
                part in {"agent_hint", "vllm_xargs"} for error in errors for part in error.get("loc", ())
            )
            return self._error_response(message, status_code=422 if agent_error else 400)

    @staticmethod
    def _error_response(
        message: str, *, status_code: int = 400, error_type: str = "invalid_request_error",
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status_code,
            content={
                "object": "error",
                "message": message,
                "error": {"message": message, "type": error_type, "code": status_code},
            },
        )

    def _register_routes(self) -> None:
        self.app.add_api_route("/health", self._health, methods=["GET"])
        self.app.add_api_route("/v1/models", self._list_models, methods=["GET"])
        self.app.add_api_route("/v1/completions", self._completions, methods=["POST"], response_model=None)
        # Keep the extension-aware request model on the route in both modes.
        # Agent scheduling is evaluated per request, so disabled mode can still
        # accept and ignore opaque client extensions.
        self.app.add_api_route(
            "/v1/chat/completions", self._agent_chat_completions, methods=["POST"], response_model=None,
        )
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
            if request.stop is None:
                stop = ()
            elif isinstance(request.stop, str):
                stop = (request.stop,)
            else:
                stop = tuple(request.stop)
        else:
            stop = defaults.stop

        if isinstance(request, ChatCompletionRequest) and request.max_completion_tokens is not None:
            max_new_tokens = request.max_completion_tokens
        elif isinstance(request, ChatCompletionRequest) and request.max_tokens is not None:
            max_new_tokens = request.max_tokens
        elif isinstance(request, ChatCompletionRequest) and self.chat_default_max_new_tokens is not None:
            max_new_tokens = self.chat_default_max_new_tokens
        elif isinstance(request, CompletionRequest) and request.max_tokens is not None:
            max_new_tokens = request.max_tokens
        else:
            max_new_tokens = defaults.max_new_tokens

        min_tokens = (
            request.min_tokens
            if request.min_tokens is not None
            else defaults.min_tokens
        )
        top_k = request.top_k if "top_k" in provided else defaults.top_k
        config = GenerateConfig(
            max_new_tokens=max_new_tokens,
            min_tokens=min_tokens,
            temperature=request.temperature
            if "temperature" in provided and request.temperature is not None
            else defaults.temperature,
            top_p=request.top_p
            if "top_p" in provided and request.top_p is not None
            else defaults.top_p,
            top_k=top_k,
            seed=request.seed if "seed" in provided else defaults.seed,
            stop=stop,
            stream=request.stream if "stream" in provided else defaults.stream,
            ignore_eos=(
                request.ignore_eos
                if request.ignore_eos is not None
                else defaults.ignore_eos
            ),
        )
        engine_config = getattr(self.engine, "config", None)
        caps_fn = getattr(engine_config, "sampling_capabilities", None)
        if callable(caps_fn):
            caps_fn().validate(config)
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
        config = self._resolve_generate_config(request)
        if request.ignore_eos is None:
            config = dataclasses.replace(config, ignore_eos=True)
        return request.prompt, config

    @staticmethod
    def _stream_include_usage(request: CompletionRequest | ChatCompletionRequest) -> bool:
        # Preserve terminal usage emission when stream_options is omitted so
        # benchmark clients work by default, while honoring explicit include_usage.
        return True if request.stream_options is None else request.stream_options.include_usage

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
                        request_id,
                        request.prompt,
                        config,
                        request.model or self.model_id,
                        include_usage=self._stream_include_usage(request),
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

    @staticmethod
    def _estimate_payload_chars(obj: Any, limit: int) -> int:
        """Estimate serialized character volume up to ``limit`` without full JSON encoding."""
        total = 0
        stack: list[Any] = [obj]
        while stack and total < limit:
            item = stack.pop()
            if item is None:
                continue
            if isinstance(item, str):
                total += len(item)
            elif isinstance(item, dict):
                for key, val in item.items():
                    if isinstance(key, str):
                        total += len(key)
                    stack.append(val)
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
            else:
                fn = getattr(item, "function", None)
                if fn is not None:
                    stack.append(fn)
                else:
                    for attr in ("name", "description", "arguments", "parameters"):
                        val = getattr(item, attr, None)
                        if val is not None:
                            stack.append(val)
        return total

    @classmethod
    def _estimate_chat_template_chars(cls, request, *, limit: int = 4096) -> int:
        total = 0
        for m in request.messages:
            content = m.content
            if isinstance(content, str):
                total += len(content)
            elif content:
                total += cls._estimate_payload_chars(content, limit - total)
            if total >= limit:
                return total
            for field in (m.reasoning, m.reasoning_content):
                if isinstance(field, str):
                    total += len(field)
            if total >= limit:
                return total
            if m.tool_calls:
                total += cls._estimate_payload_chars(m.tool_calls, limit - total)
            if total >= limit:
                return total
            if m.function_call:
                total += cls._estimate_payload_chars(m.function_call, limit - total)
            if total >= limit:
                return total
        if request.tools:
            total += cls._estimate_payload_chars(request.tools, limit - total)
        if total < limit and request.response_format:
            total += cls._estimate_payload_chars(request.response_format, limit - total)
        return total

    async def prepare_chat(self, request: ChatCompletionRequest):
        output_parser_spec = self._output_parser_spec(request)
        constraint_spec = self._constraint_spec(request, output_parser_spec)
        if constraint_spec is not None:
            await self._preflight_constraint(constraint_spec)
        if self._estimate_chat_template_chars(request, limit=4096) >= 4096:
            prompt = await run_in_tokenize_pool(
                self._apply_chat_template,
                request.messages,
                request.chat_template_kwargs,
                reasoning_effort=request.reasoning_effort,
                thinking=request.thinking,
                tools=request.tools,
                response_format=request.response_format,
            )
        else:
            prompt = self._apply_chat_template(
                request.messages,
                request.chat_template_kwargs,
                reasoning_effort=request.reasoning_effort,
                thinking=request.thinking,
                tools=request.tools,
                response_format=request.response_format,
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
        hint = self._validated_agent_hint(request)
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
                        include_usage=self._stream_include_usage(request),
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

            reasoning_value = full_reasoning or None
            response = ChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model or self.model_id,
                choices=[ChatCompletionChoice(
                    message=ChatMessage(
                        role="assistant",
                        content=full_text or (None if tool_calls else ""),
                        reasoning=reasoning_value,
                        reasoning_content=reasoning_value,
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

    def _validated_agent_hint(self, request: CompletionRequest | ChatCompletionRequest) -> AgentHint | None:
        if not self._agent_scheduling_enabled() or not isinstance(request, AgentChatCompletionRequest):
            return None
        raw_hint = request.agent_hint
        if raw_hint is None:
            return None
        try:
            return AgentHint.model_validate(raw_hint)
        except (ValidationError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _agent_identity(
        self, request: CompletionRequest | ChatCompletionRequest, http_request: Request | None,
    ) -> AgentIdentity | None:
        if not self._agent_scheduling_enabled():
            return None
        headers = getattr(http_request, "headers", {})
        chat_request = request if isinstance(request, AgentChatCompletionRequest) else None
        agent_hint = self._validated_agent_hint(request)
        raw_xargs = chat_request.vllm_xargs if chat_request is not None else None
        has_canonical_context = (
            isinstance(raw_xargs, dict) and bool(raw_xargs.get("agentic_context"))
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
                vllm_xargs=raw_xargs,
                agent_hint=hint, headers=headers,
            )
            if identity is not None:
                AgentSession(session_id=identity.program_id)
            return identity
        except (MetadataError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def _stream_completion(
        self,
        request_id: str,
        prompt: str,
        config: GenerateConfig,
        model: str,
        *,
        include_usage: bool = True,
        agent_identity: AgentIdentity | None = None,
    ):
        chunks = self._stream_completion_chunks(
            request_id, prompt, config, model,
            include_usage=include_usage, agent_identity=agent_identity,
        )
        async with contextlib.aclosing(chunks):
            async for chunk in self._stream_sse_with_error_handling(chunks):
                yield chunk

    async def _stream_completion_chunks(
        self, request_id: str, prompt: str, config: GenerateConfig, model: str,
        *, include_usage: bool = True, agent_identity: AgentIdentity | None = None,
    ):
        with profile_span("http.stream_completion", cat="request", args={"request_id": request_id}):
            prev_text = ""
            chunk_times = [] if os.environ.get("PYPTO_SERVING_DECODE_METRICS_DIR") else None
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
                if chunk_times is not None and delta:
                    chunk_times.append(time.perf_counter_ns())
                yield f"data: {json.dumps(chunk.model_dump())}\n\n"

                if output.finished:
                    if chunk_times is not None:
                        logger.info("[decode-stream] request_id=%s chunk_times_ns=%s", request_id, chunk_times)
                    if include_usage:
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
        include_usage: bool = True,
        agent_session_id: str | None = None,
        agent_identity: AgentIdentity | None = None,
        agent_lifecycle_mode: str = "explicit",
    ):
        chunks = self._stream_chat_chunks(
            request_id, prompt, config, model, output_parser_spec=output_parser_spec,
            constraint_spec=constraint_spec,
            parallel_tool_calls=parallel_tool_calls,
            include_usage=include_usage,
            agent_session_id=agent_session_id,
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
        include_usage: bool = True,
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
                    reasoning_value = reasoning_delta or None

                    chunk = ChatCompletionResponse(
                        id=request_id,
                        object="chat.completion.chunk",
                        created=int(time.time()),
                        model=model,
                        choices=[ChatCompletionChoice(
                            delta=ChatDelta(
                                role="assistant",
                                content=delta or (None if tool_deltas else ""),
                                reasoning=reasoning_value,
                                reasoning_content=reasoning_value,
                                tool_calls=tool_deltas or None,
                            ),
                            finish_reason=finish_reason,
                        )],
                    )
                    yield f"data: {json.dumps(chunk.model_dump())}\n\n"

                    if output.finished:
                        if include_usage:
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
        reasoning_effort: str | int | None = None,
        thinking: bool | dict[str, Any] | None = None,
        tools: list[ChatTool] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Apply the model's official chat template, forwarding chat_template_kwargs.

        ``chat_template_kwargs`` (e.g. ``{"enable_thinking": False}`` for Qwen3) is
        passed straight through to ``apply_chat_template``, mirroring vLLM so clients
        control thinking mode per request.
        """
        hf_messages: list[dict[str, Any]] = []
        for original in messages:
            message = original.model_dump(exclude_none=True)
            for ignored in ("refusal", "audio", "function_call", "annotations"):
                message.pop(ignored, None)
            allow_none = original.role == "assistant" and bool(original.tool_calls)
            message["content"] = _normalize_message_content(original.content, allow_none=allow_none)
            reasoning_text = (
                original.reasoning_content
                if original.reasoning_content is not None
                else original.reasoning
            )
            message.pop("reasoning", None)
            message.pop("reasoning_content", None)
            if reasoning_text is not None:
                message["reasoning_content"] = reasoning_text
            hf_messages.append(message)
        kwargs: dict = {"tokenize": False, "add_generation_prompt": True}
        resolved_kwargs, _ = self._resolve_chat_kwargs(
            chat_template_kwargs, reasoning_effort, thinking,
        )
        kwargs.update(resolved_kwargs)
        if tools:
            kwargs["tools"] = [tool.model_dump(exclude_none=True) for tool in tools]
        parser_id = getattr(self.engine.tokenizer, "output_parser_id", None)
        normalized_rf = _validate_response_format(response_format)
        if normalized_rf is not None and parser_id == "deepseek_v41":
            kwargs["response_format"] = normalized_rf
        kwargs["tokenize"] = False
        kwargs["add_generation_prompt"] = True
        return self.engine.tokenizer.apply_chat_template(hf_messages, **kwargs)

    def _resolve_chat_kwargs(
        self,
        chat_template_kwargs: dict | None,
        reasoning_effort: str | int | None,
        thinking: bool | dict[str, Any] | None = None,
    ) -> tuple[dict, bool]:
        resolver = getattr(self.engine.tokenizer, "resolve_chat_kwargs", None)
        if callable(resolver):
            return resolver(
                chat_template_kwargs,
                reasoning_effort=reasoning_effort,
                thinking=thinking,
            )
        parser_id = getattr(self.engine.tokenizer, "output_parser_id", None)
        if parser_id == "deepseek_v41":
            return resolve_v41_chat_kwargs(
                chat_template_kwargs,
                reasoning_effort=reasoning_effort,
                thinking=thinking,
            )

        top_thinking = None if thinking is None else parse_thinking_option(thinking, field_name="thinking")
        if top_thinking is False and reasoning_effort is not None and reasoning_effort != "none":
            raise ValueError("thinking=False conflicts with non-none reasoning_effort")
        if top_thinking is True and reasoning_effort == "none":
            raise ValueError("thinking=True conflicts with reasoning_effort='none'")

        kwargs = dict(chat_template_kwargs or {})

        if isinstance(reasoning_effort, int):
            raise ValueError("numeric reasoning_effort is supported only for DeepSeek V4.1")

        deepseek_v4 = parser_id == "deepseek_v4"
        if deepseek_v4:
            # The V4 template only uses the boolean thinking flags.
            kwargs.pop("thinking_mode", None)
            if top_thinking is False or reasoning_effort == "none":
                kwargs["enable_thinking"] = False
                kwargs["thinking"] = False
                kwargs["reasoning_effort"] = "none"
                return kwargs, False
            if top_thinking is True:
                kwargs["enable_thinking"] = True
                kwargs["thinking"] = True
                eff = reasoning_effort if reasoning_effort is not None else kwargs.get("reasoning_effort")
                kwargs["reasoning_effort"] = eff if isinstance(eff, str) and eff != "none" else "high"
                return kwargs, True
            if reasoning_effort is None:
                template_effort = kwargs.get("reasoning_effort")
                reasoning_effort = template_effort if isinstance(template_effort, str) else "high"
            if reasoning_effort == "none":
                kwargs["enable_thinking"] = False
                kwargs["thinking"] = False
            elif "thinking" not in kwargs:
                kwargs.setdefault("enable_thinking", True)
            kwargs["reasoning_effort"] = reasoning_effort
            resolved = bool(
                kwargs.get("thinking", False) or kwargs.get("enable_thinking", False)
            ) and kwargs.get("reasoning_effort") != "none"
            return kwargs, resolved

        if top_thinking is False or reasoning_effort == "none":
            kwargs["enable_thinking"] = False
            kwargs["thinking"] = False
            if reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            return kwargs, False
        if top_thinking is True or reasoning_effort is not None:
            kwargs["enable_thinking"] = True
            if top_thinking is True:
                kwargs["thinking"] = True
            if reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            return kwargs, True
        resolved = bool(
            kwargs.get("thinking", False)
            or kwargs.get("enable_thinking", False)
            or kwargs.get("thinking_mode") == "thinking"
        ) and kwargs.get("reasoning_effort") != "none"
        return kwargs, resolved

    def _chat_kwargs(
        self,
        chat_template_kwargs: dict | None,
        reasoning_effort: str | int | None,
        thinking: bool | dict[str, Any] | None = None,
    ) -> dict:
        kwargs, _ = self._resolve_chat_kwargs(chat_template_kwargs, reasoning_effort, thinking)
        return kwargs

    @staticmethod
    def _validate_chat_request(request: ChatCompletionRequest) -> str | dict:
        if not request.messages:
            raise ValueError("messages must not be empty")
        if "tools" in (request.chat_template_kwargs or {}):
            raise ValueError("tools must be supplied as a top-level request field")
        if "response_format" in (request.chat_template_kwargs or {}):
            raise ValueError("response_format must be supplied as a top-level request field")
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
        normalized_rf = _validate_response_format(request.response_format)
        if normalized_rf is not None and choice != "none":
            raise ValueError("response_format cannot be combined with enabled tools")
        for message in request.messages:
            if message.audio is not None:
                raise ValueError("message audio is not supported")
            if message.function_call is not None:
                raise ValueError("legacy function_call is not supported; use tool_calls")
            if (message.reasoning is not None or message.reasoning_content is not None) and (
                message.role != "assistant"
            ):
                raise ValueError("reasoning and reasoning_content are supported only on assistant messages")
            if (
                message.reasoning is not None
                and message.reasoning_content is not None
                and message.reasoning != message.reasoning_content
            ):
                raise ValueError("assistant message cannot specify conflicting reasoning and reasoning_content")
            calls = message.tool_calls or ()
            if calls and message.role != "assistant":
                raise ValueError("only assistant messages can contain tool_calls")
            _normalize_message_content(
                message.content,
                allow_none=(message.role == "assistant" and bool(calls)),
            )
            if message.role == "tool" and not message.tool_call_id:
                raise ValueError("tool messages require tool_call_id")
            if message.role != "tool" and message.tool_call_id is not None:
                raise ValueError("tool_call_id is supported only on tool messages")
            if len({call.id for call in calls}) != len(calls):
                raise ValueError("assistant tool call IDs must be unique")
            for call in calls:
                if not isinstance(json.loads(call.function.arguments), dict):
                    raise ValueError("tool call arguments must encode an object")
        return choice

    def _constraint_spec(
        self, request: ChatCompletionRequest, parser_spec: OutputParserSpec | None,
    ) -> ConstraintSpec | None:
        """Enable structural generation for constrained tools and response_format."""
        choice = self._validate_chat_request(request)
        response_format = _validate_response_format(request.response_format)
        parser_id = parser_spec.parser_id if parser_spec is not None else None
        needs_tool_constraint = choice != "none" and (
            choice != "auto"
            or any(tool.function.strict for tool in request.tools or ())
            or (parser_id == "deepseek_v41" and not request.parallel_tool_calls)
        )
        if response_format is None and not needs_tool_constraint:
            return None

        if parser_spec is None or parser_id not in ("deepseek_v4", "deepseek_v41"):
            raise ValueError("the model has no DeepSeek V4 structural-tool format")

        engine_config = getattr(self.engine, "config", None)
        executor_cls = getattr(engine_config, "executor_cls", None)
        runtime_cfg = getattr(engine_config, "runtime_config", None)
        num_spec = getattr(runtime_cfg, "num_speculative_tokens", 0) or 0

        if parser_id == "deepseek_v41":
            if executor_cls not in ("PyptoDeepSeekV41Executor", "PyptoDeepSeekV41A3Executor"):
                raise ValueError(
                    "constrained generation on DeepSeek V4.1 requires "
                    "PyptoDeepSeekV41Executor or PyptoDeepSeekV41A3Executor"
                )
            caps = sampling_capabilities(executor_cls, num_spec)
            if caps.constraint_mode == "none":
                raise ValueError(
                    "constrained generation on DeepSeek V4.1 currently requires K0 "
                    "(num_speculative_tokens=0); K5 device grammar_mask is not yet available"
                )
        elif executor_cls != "PyptoDeepSeekV4DSparkExecutor":
            raise ValueError("constrained tool generation currently requires DeepSeek V4 DSpark")

        if importlib.util.find_spec("xgrammar") is None:
            raise ValueError("xgrammar is required for constrained generation")

        if response_format is not None:
            return ConstraintSpec(
                provider_id="xgrammar",
                format_id=str(parser_id),
                reasoning=parser_spec.initial_state == "reasoning",
                response_format=response_format,
            )
        return ConstraintSpec(
            provider_id="xgrammar",
            format_id=str(parser_id),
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
            except (RuntimeError, ValueError, TypeError) as exc:
                label = "response_format" if spec.response_format is not None else "tool"
                raise ValueError(f"invalid {label} constraint: {exc}") from exc

    def _compile_constraint_for_preflight(self, spec: ConstraintSpec, initial_tokens=()) -> None:
        if self._constraint_preflight_provider is None:
            raw_config = read_model_config(self.engine.config.model_dir)
            vocab = raw_config.get("vocab_size")
            if vocab is None and isinstance(raw_config.get("text_config"), dict):
                vocab = raw_config["text_config"].get("vocab_size")
            if vocab is None:
                raise ValueError("model config does not define vocab_size")
            model_vocab_size = int(vocab)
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
        _, thinking = self._resolve_chat_kwargs(
            request.chat_template_kwargs,
            request.reasoning_effort,
            request.thinking,
        )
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
    *,
    chat_default_max_new_tokens: int | None = None,
) -> FastAPI:
    server = ServingServer(
        async_engine,
        model_id,
        generate_config,
        chat_default_max_new_tokens=chat_default_max_new_tokens,
    )
    return server.app
