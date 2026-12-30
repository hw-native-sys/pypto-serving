# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 encoding."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pypto_serving.model.tokenizer import TransformersTokenizerAdapter

from ..model_family import is_deepseek_v41_config


# config
@dataclass(frozen=True)
class V41TextConfig:
    """Backbone dimensions, not a claim that a checkpoint can execute yet.

    Vision and draft metadata may exist in the checkpoint. Engram tables are
    host offloaded by the V4.1 forward adapter; compression modes here cover
    only the target text backbone.
    """

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    max_position_embeddings: int
    hc_mult: int
    rms_norm_eps: float
    compress_ratios: tuple[int, ...]
    bos_token_id: int | None
    eos_token_id: int | None
    pad_token_id: int | None

    @classmethod
    def from_dict(cls, raw: dict) -> "V41TextConfig":
        if not isinstance(raw, dict) or not is_deepseek_v41_config(raw):
            raise ValueError("expected a DeepSeek V4.1 model config")
        text = raw.get("text_config")
        if not isinstance(text, dict) or text.get("model_type") != "deepseek_v41_text":
            raise ValueError("text_config.model_type must be deepseek_v41_text")
        names = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                 "head_dim", "max_position_embeddings", "hc_mult")
        values = {}
        for name in names:
            value = text.get(name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"text_config.{name} must be a positive integer")
            values[name] = value
        eps = text.get("rms_norm_eps")
        if type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("text_config.rms_norm_eps must be finite and positive")
        ratios = text.get("compress_ratios")
        layers = values["num_hidden_layers"]
        if not isinstance(ratios, list) or len(ratios) < layers:
            raise ValueError("compress_ratios must cover every backbone layer")
        if any(type(value) is not int or value not in (0, 1, 2) for value in ratios[:layers]):
            raise ValueError("backbone compress_ratios must use 0 (SWA), 1 (C1A), or 2 (C2A)")
        for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = raw.get(name, text.get(name))
            if value is not None and (type(value) is not int or not 0 <= value < values["vocab_size"]):
                raise ValueError(f"{name} must be a vocabulary index or null")
            values[name] = value
        return cls(**values, rms_norm_eps=float(eps), compress_ratios=tuple(ratios[:layers]))




# encoding
BOS_TOKEN = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
EOS_TOKEN = "<\uff5cend\u2581of\u2581sentence\uff5c>"
SYSTEM_TOKEN = "<\uff5cSystem\uff5c>"
USER_TOKEN = "<\uff5cUser\uff5c>"
ASSISTANT_TOKEN = "<\uff5cAssistant\uff5c>"
LATEST_REMINDER_TOKEN = "<\uff5clatest_reminder\uff5c>"
IMAGE_TOKEN = "<\uff5cdeepseek_image\uff5c>"
THINKING_START_TOKEN = "<think>"
THINKING_END_TOKEN = "</think>"
DSML = "\uff5cDSML\uff5c"
TOOL_CALLS_BLOCK_NAME = " calls"
TOOL_CALL_TAG_NAME = " invoke"
TOOL_PARAMETER_TAG_NAME = " parameter"
REFERENCE_REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
REFERENCE_SHA256 = "502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1"

_FUNCTION_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_FORBIDDEN_IMAGE_MARKERS = (IMAGE_TOKEN, "<image>", "</image>")
_ALLOWED_MESSAGE_FIELDS = frozenset({
    "role",
    "content",
    "reasoning_content",
    "reasoning",
    "tool_calls",
    "tool_call_id",
    "tools",
    "response_format",
    "wo_eos",
    "name",
})
_ALLOWED_ROLES = frozenset({"system", "developer", "user", "assistant", "tool", "latest_reminder"})

_RESPONSE_FORMAT_TEMPLATE = (
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
)

_TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml}{tc_block_name}>" block like the following:

<{dsml}{tc_block_name}>
<{dsml}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml}{tool_parameter_tag_name}>
...
</{dsml}{tool_call_tag_name}>
<{dsml}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml}{tool_call_tag_name}>
</{dsml}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""


# Matches DeepSeek-V4.1-Flash-1017 chat_template.jinja
# (commit 08c8657f02291e11b6f6b63e0e16014f8e748518), where "medium" maps to 75
# (unlike the initial DeepSeek-V4.1-Flash release which mapped "medium" to 62).
_REASONING_EFFORT_BUDGETS: dict[str, int] = {
    "minimal": 50,
    "low": 50,
    "medium": 75,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}


def _reasoning_budget(effort: str | int | None) -> int:
    if effort is None:
        return 75
    if type(effort) is int and 1 <= effort <= 100:
        return effort
    if isinstance(effort, str) and effort in _REASONING_EFFORT_BUDGETS:
        return _REASONING_EFFORT_BUDGETS[effort]
    raise ValueError(
        "V4.1 reasoning_effort must be minimal/low/medium/high/xhigh/max or an integer in [1, 100]"
    )


def _validate_effort(effort: object, *, allow_none_str: bool = True) -> None:
    if type(effort) is int and 1 <= effort <= 100:
        return
    if isinstance(effort, str) and (effort in _REASONING_EFFORT_BUDGETS or (allow_none_str and effort == "none")):
        return
    expected = (
        "none/minimal/low/medium/high/xhigh/max"
        if allow_none_str
        else "minimal/low/medium/high/xhigh/max"
    )
    raise ValueError(f"V4.1 reasoning_effort must be {expected} or an integer in [1, 100]")


def resolve_chat_kwargs(
    chat_template_kwargs: Mapping[str, object] | None,
    *,
    reasoning_effort: str | int | None = None,
    thinking: object = None,
) -> tuple[dict[str, object], bool]:
    """Resolve V4.1 thinking mode and reasoning_effort with top-level precedence."""
    top_thinking = None if thinking is None else parse_thinking_option(thinking, field_name="thinking")
    if top_thinking is False and reasoning_effort is not None and reasoning_effort != "none":
        raise ValueError("thinking=False conflicts with non-none reasoning_effort")
    if top_thinking is True and reasoning_effort == "none":
        raise ValueError("thinking=True conflicts with reasoning_effort='none'")

    kwargs: dict[str, object] = dict(chat_template_kwargs or {})
    if reasoning_effort is not None:
        _validate_effort(reasoning_effort, allow_none_str=True)
    if top_thinking is not None or reasoning_effort is not None:
        for key in ("thinking", "enable_thinking", "thinking_mode"):
            kwargs.pop(key, None)
        if top_thinking is False or reasoning_effort == "none":
            kwargs.pop("reasoning_effort", None)
            kwargs["thinking_mode"] = "chat"
            return kwargs, False
        kwargs["thinking_mode"] = "thinking"
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        elif kwargs.get("reasoning_effort") == "none":
            kwargs.pop("reasoning_effort", None)
        elif kwargs.get("reasoning_effort") is not None:
            _validate_effort(kwargs["reasoning_effort"], allow_none_str=False)
        return kwargs, True

    flags: list[bool] = []
    if "thinking" in kwargs and kwargs["thinking"] is not None:
        flags.append(parse_thinking_option(kwargs["thinking"], field_name="chat_template_kwargs.thinking"))
    if "enable_thinking" in kwargs:
        if type(kwargs["enable_thinking"]) is not bool:
            raise ValueError("V4.1 enable_thinking must be bool")
        flags.append(kwargs["enable_thinking"])
    if len(set(flags)) > 1:
        raise ValueError("thinking and enable_thinking must agree")
    if "thinking_mode" in kwargs and kwargs["thinking_mode"] is not None:
        mode = kwargs["thinking_mode"]
        if mode not in ("chat", "thinking"):
            raise ValueError("thinking_mode must be chat/thinking")
        if flags and (mode == "thinking") != flags[0]:
            raise ValueError("thinking_mode conflicts with the supplied thinking flag")
        flags.append(mode == "thinking")
    kw_effort = kwargs.get("reasoning_effort")
    if kw_effort == "none":
        if flags and flags[0]:
            raise ValueError("reasoning_effort='none' conflicts with enabled thinking")
        return kwargs, False
    if kw_effort is not None:
        _validate_effort(kw_effort, allow_none_str=False)
        if flags and not flags[0]:
            raise ValueError("non-none reasoning_effort conflicts with disabled thinking")
        return kwargs, True
    return kwargs, (not flags or flags[0])


def _check_no_image_markers(text: str) -> None:
    if any(marker in text for marker in _FORBIDDEN_IMAGE_MARKERS):
        raise ValueError("raw image special tokens require an implemented vision input path")


def _normalize_text_content(content: object, *, allow_none: bool) -> str:
    if content is None:
        if allow_none:
            return ""
        raise ValueError("V4.1 text message content must be a string or pure-text content array")
    if isinstance(content, str):
        _check_no_image_markers(content)
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        if not content:
            if allow_none:
                return ""
            raise ValueError("V4.1 text message content array must not be empty")
        text_parts: list[str] = []
        for block in content:
            if not isinstance(block, Mapping):
                raise ValueError("V4.1 content blocks must be objects")
            block_type = block.get("type")
            if block_type != "text":
                raise ValueError(
                    f"V4.1 text encoding does not support content block type {block_type!r}; "
                    "only pure-text content blocks are supported"
                )
            text = block.get("text")
            if not isinstance(text, str):
                raise ValueError("V4.1 text content blocks require a string 'text' field")
            _check_no_image_markers(text)
            text_parts.append(text)
        return "\n\n".join(text_parts)
    raise ValueError("V4.1 text message content must be a string or pure-text content array")


def _extract_reasoning(message: Mapping[str, object], role: str) -> str | None:
    reasoning = message.get("reasoning")
    reasoning_content = message.get("reasoning_content")
    for field_name, value in (("reasoning", reasoning), ("reasoning_content", reasoning_content)):
        if value is not None:
            if role != "assistant" or not isinstance(value, str):
                raise ValueError(f"{field_name} is supported only as an assistant string")
            if IMAGE_TOKEN in value:
                raise ValueError("raw image special tokens require an implemented vision input path")
    if reasoning is not None and reasoning_content is not None and reasoning != reasoning_content:
        raise ValueError("assistant message cannot specify conflicting reasoning and reasoning_content")
    return reasoning_content if reasoning_content is not None else reasoning


def _render_tools(tools: Sequence[Mapping[str, object]]) -> str:
    schemas: list[str] = []
    for tool in tools:
        if not isinstance(tool, Mapping) or not isinstance(tool.get("function"), Mapping):
            raise ValueError("V4.1 tools must be OpenAI function tool objects")
        function = dict(tool["function"])
        name = function.get("name")
        if not isinstance(name, str) or _FUNCTION_NAME_RE.fullmatch(name) is None:
            raise ValueError("tool function names must be 1-64 ASCII letters, digits, underscores, or hyphens")
        schemas.append(json.dumps(function, ensure_ascii=False, allow_nan=False))
    return _TOOLS_TEMPLATE.format(
        dsml=DSML,
        tc_block_name=TOOL_CALLS_BLOCK_NAME,
        tool_call_tag_name=TOOL_CALL_TAG_NAME,
        tool_parameter_tag_name=TOOL_PARAMETER_TAG_NAME,
        thinking_start_token=THINKING_START_TOKEN,
        thinking_end_token=THINKING_END_TOKEN,
        tool_schemas="\n".join(schemas),
    )


def _encode_tool_calls(tool_calls: Sequence[Mapping[str, object]]) -> str:
    param_end = f"</{DSML}{TOOL_PARAMETER_TAG_NAME}>"
    invokes: list[str] = []
    for call in tool_calls:
        if not isinstance(call, Mapping) or not isinstance(call.get("function"), Mapping):
            raise ValueError("assistant tool_calls entries must contain a function object")
        function = call["function"]
        name = function.get("name")
        if not isinstance(name, str) or _FUNCTION_NAME_RE.fullmatch(name) is None:
            raise ValueError("tool function names must be 1-64 ASCII letters, digits, underscores, or hyphens")
        raw_arguments = function.get("arguments")
        if isinstance(raw_arguments, Mapping):
            arguments = dict(raw_arguments)
        elif isinstance(raw_arguments, str):
            arguments = json.loads(raw_arguments)
        else:
            raise ValueError("tool call arguments must be a JSON object string")
        if not isinstance(arguments, dict):
            raise ValueError("tool call arguments must encode an object")
        parameters: list[str] = []
        for key, value in arguments.items():
            if not isinstance(key, str) or '"' in key or "<" in key or ">" in key:
                raise ValueError("tool parameter names cannot contain DSML attribute delimiters")
            is_string = isinstance(value, str)
            encoded = value if is_string else json.dumps(value, ensure_ascii=False, allow_nan=False)
            if param_end in encoded:
                raise ValueError("tool parameter values cannot contain the DSML parameter terminator")
            _check_no_image_markers(encoded)
            parameters.append(
                f'<{DSML}{TOOL_PARAMETER_TAG_NAME} name="{key}" string="{str(is_string).lower()}">'
                f"{encoded}{param_end}"
            )
        invokes.append(
            f'<{DSML}{TOOL_CALL_TAG_NAME} name="{name}">\n'
            + "\n".join(parameters)
            + f"\n</{DSML}{TOOL_CALL_TAG_NAME}>"
        )
    return (
        f"\n\n<{DSML}{TOOL_CALLS_BLOCK_NAME}>\n"
        + "\n".join(invokes)
        + f"\n</{DSML}{TOOL_CALLS_BLOCK_NAME}>"
    )


def _render_response_format(response_format: Mapping[str, object]) -> str:
    rf_type = response_format.get("type")
    if rf_type == "json_object":
        schema: object = {"type": "object"}
    elif rf_type == "json_schema":
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, Mapping) or not isinstance(json_schema.get("schema"), Mapping):
            raise ValueError("V4.1 response_format json_schema requires an object schema")
        schema = dict(json_schema["schema"])
    else:
        schema = dict(response_format)
    return _RESPONSE_FORMAT_TEMPLATE.format(
        schema=json.dumps(schema, ensure_ascii=False, allow_nan=False),
    )


def _normalize_and_merge_messages(
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]] | None,
    response_format: Mapping[str, object] | None = None,
) -> tuple[dict[str, object], ...]:
    merged: list[dict[str, object]] = []
    call_order: dict[str, int] = {}
    tool_results: dict[str, str] = {}

    def flush_tool_results() -> None:
        if not tool_results:
            return
        rendered = "\n\n".join(
            f"<tool_result>{tool_results[call_id]}</tool_result>"
            for call_id in sorted(tool_results, key=call_order.__getitem__)
        )
        merged.append({"role": "user", "content": rendered, "_tool_result": True})
        tool_results.clear()

    for message in messages:
        if not isinstance(message, Mapping):
            raise ValueError("V4.1 chat messages must be objects")
        unknown = set(message) - _ALLOWED_MESSAGE_FIELDS
        if unknown:
            raise ValueError(f"V4.1 text encoding does not support message fields: {sorted(unknown)}")
        raw_role = message.get("role")
        if raw_role not in _ALLOWED_ROLES:
            raise ValueError(f"V4.1 text encoding does not support role {raw_role!r}")
        if type(message.get("wo_eos", False)) is not bool:
            raise ValueError("wo_eos must be bool")
        msg_name = message.get("name")
        if msg_name is not None and not isinstance(msg_name, str):
            raise ValueError("message name must be a string")
        msg_tools = message.get("tools")
        if msg_tools is not None and raw_role not in ("system", "developer"):
            raise ValueError("tools may only be attached to a system or developer message")
        msg_response_format = message.get("response_format")
        if msg_response_format is not None and raw_role not in ("system", "developer"):
            raise ValueError("response_format may only be attached to a system or developer message")

        role = "system" if raw_role == "developer" else str(raw_role)
        reasoning = _extract_reasoning(message, role)
        raw_tool_calls = message.get("tool_calls")
        if raw_tool_calls is not None and role != "assistant":
            raise ValueError("only assistant messages can contain tool_calls")
        if raw_tool_calls is not None and (
            not isinstance(raw_tool_calls, Sequence) or isinstance(raw_tool_calls, (str, bytes))
        ):
            raise ValueError("assistant tool_calls must be a list")
        tool_calls = tuple(raw_tool_calls) if raw_tool_calls else ()

        if role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("tool messages require a non-empty tool_call_id")
            if call_id not in call_order:
                raise ValueError("tool message must reference a preceding assistant tool_call_id")
            if call_id in tool_results:
                raise ValueError("duplicate tool result for tool_call_id")
            content = _normalize_text_content(message.get("content"), allow_none=False)
            if "</tool_result>" in content:
                raise ValueError("tool result content cannot contain </tool_result>")
            tool_results[call_id] = content
            continue

        flush_tool_results()
        if message.get("tool_call_id") is not None:
            raise ValueError("tool_call_id is supported only on tool messages")

        content = _normalize_text_content(
            message.get("content"),
            allow_none=(role == "assistant" and bool(tool_calls)),
        )
        if role == "assistant":
            seen_ids: set[str] = set()
            next_call_order: dict[str, int] = {}
            for idx, call in enumerate(tool_calls):
                if not isinstance(call, Mapping):
                    raise ValueError("assistant tool_calls entries must be objects")
                call_id = call.get("id")
                if call_id is not None:
                    if not isinstance(call_id, str) or not call_id:
                        raise ValueError("assistant tool_calls id must be a non-empty string")
                    if call_id in seen_ids:
                        raise ValueError("assistant tool call IDs must be unique")
                    seen_ids.add(call_id)
                    next_call_order[call_id] = idx
            call_order = next_call_order
        else:
            call_order = {}

        if role == "user" and merged and merged[-1]["role"] == "user":
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{content}"
            merged[-1].pop("_tool_result", None)
            continue

        record: dict[str, object] = {
            "role": role,
            "content": content,
            "wo_eos": message.get("wo_eos", False),
        }
        if reasoning is not None:
            record["reasoning_content"] = reasoning
        if tool_calls:
            record["tool_calls"] = tool_calls
        if msg_tools:
            record["tools"] = tuple(msg_tools)
        if msg_response_format:
            record["response_format"] = dict(msg_response_format)
        merged.append(record)

    flush_tool_results()

    if tools:
        if merged and merged[0]["role"] == "system":
            merged[0] = dict(merged[0])
            merged[0]["tools"] = tuple(tools)
        else:
            merged.insert(0, {"role": "system", "content": "", "tools": tuple(tools), "wo_eos": False})

    if response_format is not None and response_format.get("type") != "text":
        if merged and merged[0]["role"] == "system":
            merged[0] = dict(merged[0])
            merged[0]["response_format"] = dict(response_format)
        else:
            merged.insert(
                0,
                {
                    "role": "system",
                    "content": "",
                    "response_format": dict(response_format),
                    "wo_eos": False,
                },
            )

    return tuple(merged)


def encode_messages(
    messages: Sequence[Mapping[str, object]],
    *,
    thinking_mode: str = "thinking",
    reasoning_effort: str | int | None = None,
    tools: Sequence[Mapping[str, object]] | None = None,
    response_format: Mapping[str, object] | None = None,
    drop_thinking: bool = True,
) -> str:
    """Render supported text and tool-calling chats byte-for-byte like the V4.1 reference."""
    if thinking_mode not in ("chat", "thinking") or type(drop_thinking) is not bool:
        raise ValueError("thinking_mode must be chat/thinking and drop_thinking must be bool")
    budget = _reasoning_budget(reasoning_effort)
    if not messages:
        raise ValueError("V4.1 chat requires at least one message")

    records = _normalize_and_merge_messages(messages, tools, response_format)
    # Match the official V4.1 reference: keep reasoning history while tools are active.
    effective_drop_thinking = False if any(message.get("tools") for message in records) else drop_thinking

    last_user = max(
        (
            i
            for i, message in enumerate(records)
            if (message["role"] == "user" and not message.get("_tool_result"))
            or (message["role"] == "system" and i > 0)
        ),
        default=-1,
    )
    parts = [BOS_TOKEN]
    for index, message in enumerate(records):
        role, content = message["role"], message["content"]
        if index == 0:
            if thinking_mode == "thinking" or role == "system":
                parts.append(SYSTEM_TOKEN)
            if thinking_mode == "thinking":
                parts.append(
                    f"Reasoning Effort: {budget} "
                    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                )
        if role == "system":
            if index > 0:
                parts.append(SYSTEM_TOKEN)
            parts.append(content)
            if message.get("tools"):
                parts.extend(("\n\n", _render_tools(message["tools"])))
            if message.get("response_format"):
                parts.extend(("\n\n", _render_response_format(message["response_format"])))
        elif role == "user":
            parts.extend((USER_TOKEN, content))
        elif role == "latest_reminder":
            parts.extend((LATEST_REMINDER_TOKEN, content))
        else:
            if thinking_mode == "thinking" and (not effective_drop_thinking or index > last_user):
                parts.extend((message.get("reasoning_content") or "", THINKING_END_TOKEN))
            parts.append(content)
            if message.get("tool_calls"):
                parts.append(_encode_tool_calls(message["tool_calls"]))
            if not message.get("wo_eos", False):
                parts.append(EOS_TOKEN)
        next_role = records[index + 1]["role"] if index + 1 < len(records) else None
        if next_role not in (None, "assistant", "latest_reminder"):
            continue
        if role == "user" or (role == "system" and index > 0):
            thinking = thinking_mode == "thinking" and (
                not effective_drop_thinking or index >= last_user
            )
            parts.extend((ASSISTANT_TOKEN, THINKING_START_TOKEN if thinking else THINKING_END_TOKEN))
    return "".join(parts)


def parse_thinking_option(value: object, *, field_name: str = "thinking") -> bool:
    """Normalize boolean or OpenAI/DeepSeek object ``{"type": "enabled"|"disabled"}``."""
    if type(value) is bool:
        return value
    if isinstance(value, Mapping):
        if set(value) != {"type"} or value.get("type") not in ("enabled", "disabled"):
            raise ValueError(
                f"{field_name} object must be {{'type': 'enabled'}} or {{'type': 'disabled'}}"
            )
        return value["type"] == "enabled"
    raise ValueError(f"{field_name} must be a boolean or {{'type': 'enabled'|'disabled'}}")


# tokenizer
class DeepSeekV41TokenizerAdapter(TransformersTokenizerAdapter):
    """Text and tool-calling adapter aligned with DeepSeek-V4.1-Flash-1017 encoding."""

    @property
    def output_parser_id(self) -> str:
        return "deepseek_v41"

    @staticmethod
    def resolve_chat_kwargs(
        chat_template_kwargs: Mapping[str, object] | None,
        *,
        reasoning_effort: str | int | None = None,
        thinking: object = None,
    ) -> tuple[dict[str, object], bool]:
        return resolve_chat_kwargs(
            chat_template_kwargs,
            reasoning_effort=reasoning_effort,
            thinking=thinking,
        )

    def apply_chat_template(self, messages: Sequence[Mapping[str, object]], **kwargs):
        allowed = {
            "thinking",
            "enable_thinking",
            "thinking_mode",
            "reasoning_effort",
            "drop_thinking",
            "tools",
            "response_format",
            "tokenize",
            "add_generation_prompt",
        }
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"V4.1 text generation does not support template options: {sorted(unknown)}")
        for name in ("enable_thinking", "tokenize", "add_generation_prompt", "drop_thinking"):
            if name in kwargs and type(kwargs[name]) is not bool:
                raise ValueError(f"V4.1 {name} must be bool")
        if not kwargs.get("add_generation_prompt", True):
            raise ValueError("V4.1 currently supports add_generation_prompt=True only")

        if any(
            isinstance(message.get("content"), list)
            and any(isinstance(block, Mapping) and block.get("type") == "image_url"
                    for block in message["content"])
            for message in messages
        ):
            from .vision_inputs import prepare_chat

            return prepare_chat(messages, self, kwargs)

        resolved_kwargs, is_thinking = resolve_chat_kwargs(kwargs)
        mode = "thinking" if is_thinking else "chat"
        effort = None if mode == "chat" else resolved_kwargs.get("reasoning_effort")

        prompt = encode_messages(
            messages,
            thinking_mode=mode,
            reasoning_effort=effort,
            tools=kwargs.get("tools"),
            response_format=kwargs.get("response_format"),
            drop_thinking=kwargs.get("drop_thinking", True),
        )
        return self.encode(prompt) if kwargs.get("tokenize", False) else prompt
