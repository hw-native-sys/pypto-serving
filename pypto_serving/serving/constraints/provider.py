# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side grammar providers; the device only receives packed allowed-token bits."""

from __future__ import annotations

import json
from typing import Any, Protocol, Sequence

import numpy as np

from .spec import ConstraintSpec

_DSML = "\uff5cDSML\uff5c"
_V41_CALLS_START = f"<{_DSML} calls>"
_V41_CALLS_END = f"</{_DSML} calls>"
_V41_INVOKE_PREFIX = f"<{_DSML} invoke name="
_V41_INVOKE_END = f"</{_DSML} invoke>"
_V41_PARAM_PREFIX = f"<{_DSML} parameter name="
_V41_PARAM_END = f"</{_DSML} parameter>"
_THINK_END = "</think>"


def _select_tools(spec: ConstraintSpec) -> list[dict[str, Any]]:
    if isinstance(spec.tool_choice, dict):
        target = spec.tool_choice["function"]["name"]
        return [tool for tool in spec.tools if tool["function"]["name"] == target]
    return list(spec.tools)


_UNSUPPORTED_FALLBACK_KEYWORDS = (
    "$ref",
    "anyOf",
    "oneOf",
    "allOf",
    "not",
    "patternProperties",
    "dependentRequired",
    "dependencies",
)
_UNSUPPORTED_FALLBACK_STRING_KEYWORDS = ("minLength", "maxLength", "format")


def _v41_parameter_format(name: str, prop_schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(prop_schema, dict):
        raise ValueError(f"unsupported parameter schema for {name!r}")
    if any(key in prop_schema for key in _UNSUPPORTED_FALLBACK_KEYWORDS):
        raise ValueError(
            f"parameter {name!r} uses schema combinators unsupported by fallback V4.1 DSML builder; "
            "upgrade xgrammar to a version with built-in deepseek_v4_1 support"
        )
    prop_type = prop_schema.get("type")
    if prop_type == "string":
        unsupported_str = [k for k in _UNSUPPORTED_FALLBACK_STRING_KEYWORDS if k in prop_schema]
        if unsupported_str:
            raise ValueError(
                f"parameter {name!r} uses string constraints {unsupported_str} unsupported by fallback "
                "V4.1 DSML builder; upgrade xgrammar to a version with built-in deepseek_v4_1 support"
            )
        if "const" in prop_schema:
            if not isinstance(prop_schema["const"], str):
                raise ValueError(f"parameter {name!r} string const must be a string")
            content: dict[str, Any] = {"type": "const_string", "value": prop_schema["const"]}
        elif prop_schema.get("enum") is not None:
            enum_values = prop_schema["enum"]
            if not isinstance(enum_values, list) or not enum_values or not all(
                isinstance(v, str) for v in enum_values
            ):
                raise ValueError(f"parameter {name!r} string enum must be a non-empty list of strings")
            content = {
                "type": "or",
                "elements": [{"type": "const_string", "value": value} for value in enum_values],
            }
        elif "pattern" in prop_schema:
            if not isinstance(prop_schema["pattern"], str):
                raise ValueError(f"parameter {name!r} string pattern must be a string")
            content = {"type": "regex", "pattern": prop_schema["pattern"]}
        else:
            content = {"type": "any_text", "excludes": [_V41_PARAM_END]}
        return {
            "type": "tag",
            "begin": f'{_V41_PARAM_PREFIX}"{name}" string="true">',
            "content": content,
            "end": f"{_V41_PARAM_END}\n",
        }
    return {
        "type": "tag",
        "begin": f'{_V41_PARAM_PREFIX}"{name}" string="false">',
        "content": {"type": "json_schema", "json_schema": prop_schema},
        "end": f"{_V41_PARAM_END}\n",
    }


def _v41_invoke_format(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool["function"]
    name = fn["name"]
    raw_params = fn.get("parameters")
    params = {"type": "object", "properties": {}} if raw_params is None else raw_params
    if not isinstance(params, dict) or params.get("type", "object") != "object":
        raise ValueError(f"tool {name!r} parameters schema must have type 'object'")
    if any(key in params for key in _UNSUPPORTED_FALLBACK_KEYWORDS):
        raise ValueError(
            f"tool {name!r} uses top-level schema keywords unsupported by fallback V4.1 DSML builder; "
            "upgrade xgrammar to a version with built-in deepseek_v4_1 support"
        )
    raw_properties = params.get("properties")
    properties = {} if raw_properties is None else raw_properties
    if not isinstance(properties, dict):
        raise ValueError(f"tool {name!r} parameters.properties must be an object")
    raw_required = params.get("required")
    if raw_required is None:
        raw_required = []
    if not isinstance(raw_required, list) or not all(isinstance(item, str) for item in raw_required):
        raise ValueError(f"tool {name!r} parameters.required must be a list of strings")
    required = set(raw_required)
    unknown_required = sorted(required - set(properties))
    if unknown_required:
        raise ValueError(
            f"tool {name!r} parameters.required references unknown properties: {unknown_required}"
        )
    elements: list[dict[str, Any]] = []
    for prop_name, prop_schema in properties.items():
        param_tag = _v41_parameter_format(prop_name, prop_schema)
        if prop_name in required:
            elements.append(param_tag)
        else:
            elements.append({"type": "optional", "content": param_tag})
    if not elements:
        body: dict[str, Any] = {"type": "optional", "content": {"type": "const_string", "value": "\n"}}
    elif len(elements) == 1:
        body = elements[0]
    else:
        body = {"type": "sequence", "elements": elements}
    return {
        "type": "tag",
        "begin": f'{_V41_INVOKE_PREFIX}"{name}">\n',
        "content": body,
        "end": f"{_V41_INVOKE_END}\n",
    }


def build_v41_tool_structural_tag_payload(spec: ConstraintSpec) -> dict[str, Any]:
    """Build an XGrammar structural-tag payload for V4.1 spaced DSML tool calls."""
    selected = _select_tools(spec)
    if not selected:
        raise ValueError("constrained tool generation requires at least one matching tool")
    invokes = [_v41_invoke_format(tool) for tool in selected]
    one_invoke: dict[str, Any] = invokes[0] if len(invokes) == 1 else {"type": "or", "elements": invokes}
    calls_body = one_invoke if not spec.parallel_tool_calls else {"type": "plus", "content": one_invoke}
    calls_block: dict[str, Any] = {
        "type": "tag",
        "begin": f"{_V41_CALLS_START}\n",
        "content": calls_body,
        "end": _V41_CALLS_END,
    }
    if spec.tool_choice == "auto":
        answer_part: dict[str, Any] = {
            "type": "sequence",
            "elements": [
                {"type": "any_text", "excludes": [_V41_CALLS_START]},
                {"type": "optional", "content": calls_block},
            ],
        }
    else:
        answer_part = {
            "type": "sequence",
            "elements": [
                {"type": "optional", "content": {"type": "const_string", "value": "\n\n"}},
                calls_block,
            ],
        }

    if spec.reasoning:
        root_format: dict[str, Any] = {
            "type": "sequence",
            "elements": [
                {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": _THINK_END},
                answer_part,
            ],
        }
    else:
        root_format = answer_part
    return {"type": "structural_tag", "format": root_format}


def build_response_format_structural_tag_payload(
    schema: dict[str, Any], *, reasoning: bool,
) -> dict[str, Any]:
    """Build an XGrammar structural-tag payload for thinking + JSON schema output."""
    json_part: dict[str, Any] = {"type": "json_schema", "json_schema": schema}
    if not reasoning:
        return {"type": "structural_tag", "format": json_part}
    return {
        "type": "structural_tag",
        "format": {
            "type": "sequence",
            "elements": [
                {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": _THINK_END},
                json_part,
            ],
        },
    }


def _response_format_schema(response_format: dict[str, Any]) -> dict[str, Any]:
    rf_type = response_format.get("type")
    if rf_type == "json_object":
        return {"type": "object"}
    if rf_type == "json_schema":
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict) or not isinstance(json_schema.get("schema"), dict):
            raise ValueError("response_format json_schema requires an object 'schema'")
        return json_schema["schema"]
    raise ValueError(f"unsupported constrained response_format type {rf_type!r}")


class ConstraintState(Protocol):
    """A request's committed grammar position and speculative row planner."""

    def plan_draft_rows(self, token_ids: Sequence[int]) -> tuple[int, np.ndarray]:
        """Return valid prefix length and its masks, including the bonus row.

        Masks are borrowed until the next plan or close on this state. The
        caller must consume them before then; a state has one sequential owner.
        """
        ...

    def accept(self, token_ids: Sequence[int]) -> None: ...

    def close(self) -> None: ...


class XGrammarProvider:
    """Compile model structural tags against the checkpoint's actual tokenizer."""

    def __init__(self, tokenizer, model_vocab_size: int) -> None:
        try:
            import xgrammar as xgr
        except ImportError as exc:
            raise ValueError("xgrammar is required for constrained tool generation") from exc

        backend_tokenizer = getattr(tokenizer, "tokenizer", None)
        if backend_tokenizer is None:
            raise ValueError("xgrammar requires a Hugging Face tokenizer backend")
        vocabulary = tokenizer.get_vocab()
        tokenizer_vocab_size = max(vocabulary.values()) + 1
        if tokenizer_vocab_size != len(vocabulary):
            raise ValueError("xgrammar requires a contiguous tokenizer vocabulary")
        if model_vocab_size < tokenizer_vocab_size:
            raise ValueError("model vocabulary is smaller than the tokenizer vocabulary")
        self.vocab_size = model_vocab_size
        self._xgr = xgr
        tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            backend_tokenizer, vocab_size=self.vocab_size
        )
        self._compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=8, cache_enabled=True)

    def compile(self, spec: ConstraintSpec) -> "XGrammarState":
        if spec.provider_id != "xgrammar":
            raise ValueError(f"unsupported constraint provider {spec.provider_id!r}")
        if spec.response_format is not None:
            schema = _response_format_schema(spec.response_format)
            if not spec.reasoning:
                grammar = self._compiler.compile_json_schema(
                    json.dumps(schema, ensure_ascii=False),
                )
            else:
                payload = build_response_format_structural_tag_payload(schema, reasoning=True)
                grammar = self._compiler.compile_structural_tag(
                    json.dumps(payload, ensure_ascii=False),
                )
            return XGrammarState(
                self._xgr.GrammarMatcher(grammar, max_rollback_tokens=7),
                self._xgr,
                self.vocab_size,
            )

        if spec.format_id == "deepseek_v41":
            grammar = self._compile_v41_tools(spec)
        else:
            structural_tag = self._xgr.get_model_structural_tag(
                spec.format_id,
                list(spec.tools),
                spec.tool_choice,
                reasoning=spec.reasoning,
                parallel_tool_calls=spec.parallel_tool_calls,
            )
            grammar = self._compiler.compile_structural_tag(
                json.dumps(structural_tag.model_dump(by_alias=True))
            )
        return XGrammarState(
            self._xgr.GrammarMatcher(grammar, max_rollback_tokens=7),
            self._xgr,
            self.vocab_size,
        )

    def _compile_v41_tools(self, spec: ConstraintSpec):
        get_tag = getattr(self._xgr, "get_model_structural_tag", None)
        if callable(get_tag):
            try:
                structural_tag = get_tag(
                    "deepseek_v4_1",
                    list(spec.tools),
                    spec.tool_choice,
                    reasoning=spec.reasoning,
                    parallel_tool_calls=spec.parallel_tool_calls,
                )
                return self._compiler.compile_structural_tag(
                    json.dumps(structural_tag.model_dump(by_alias=True))
                )
            except (KeyError, ValueError) as exc:
                if "deepseek_v4_1" not in str(exc):
                    raise
        payload = build_v41_tool_structural_tag_payload(spec)
        return self._compiler.compile_structural_tag(json.dumps(payload, ensure_ascii=False))


class XGrammarState:
    """Advance only on actual outputs; simulate and roll back proposed drafts."""

    def __init__(self, matcher, xgr, vocab_size: int) -> None:
        self._matcher = matcher
        self._xgr = xgr
        self.vocab_size = vocab_size
        self._max_draft_tokens = 7
        self._bitmask = xgr.allocate_token_bitmask(self._max_draft_tokens + 1, vocab_size)
        self._mask_array = self._bitmask.numpy()

    def plan_draft_rows(self, token_ids: Sequence[int]) -> tuple[int, np.ndarray]:
        """Fill masks and validate drafts in one rollback-safe matcher traversal."""
        if len(token_ids) > self._max_draft_tokens:
            raise ValueError("draft prefix exceeds the grammar rollback capacity")
        advanced = 0
        try:
            for row in range(len(token_ids) + 1):
                if self._matcher.is_terminated():
                    self._mask_array[row:len(token_ids) + 1].fill(-1)
                    return len(token_ids), self._mask_array[:len(token_ids) + 1]
                self._matcher.fill_next_token_bitmask(self._bitmask, row)
                if row == len(token_ids) or not self._matcher.accept_token(int(token_ids[row])):
                    return row, self._mask_array[:row + 1]
                advanced += 1
        finally:
            if advanced:
                self._matcher.rollback(advanced)

    def accept(self, token_ids: Sequence[int]) -> None:
        for token_id in token_ids:
            if self._matcher.is_terminated():
                return
            if not self._matcher.accept_token(int(token_id)):
                raise ValueError(f"generated token {token_id} violates its grammar")

    def close(self) -> None:
        self._matcher = None
        self._bitmask = None
        self._mask_array = None
