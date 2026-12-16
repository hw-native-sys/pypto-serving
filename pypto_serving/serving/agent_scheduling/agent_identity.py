# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Translate serving request metadata into an admission session."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass


class MetadataError(ValueError):
    """Invalid metadata for an agent session."""


@dataclass(frozen=True)
class AgentIdentity:
    program_id: str
    task_id: str | None = None
    parent_program_id: str | None = None
    blocks_parent: bool | None = None
    parent_is_inferred: bool = False
    task_id_is_inferred: bool = False

    def __post_init__(self) -> None:
        for name in ("program_id", "task_id", "parent_program_id"):
            value = getattr(self, name)
            if value is not None and not value.strip():
                raise MetadataError(f"{name} must not be empty")
        _require_blocking_parent(
            self.parent_program_id, self.blocks_parent, "blocks_parent requires parent_program_id"
        )
        if self.parent_program_id is not None and self.parent_program_id == self.program_id:
            raise MetadataError("parent_program_id must differ from program_id")


def _require_blocking_parent(parent: str | None, blocking: bool | None, error: str) -> None:
    if blocking and parent is None:
        raise MetadataError(error)


_CONTEXT_LIMIT = 16 * 1024
_IDENTIFIER_LIMIT = 128
# The generated form uses a reserved separator when either component contains a colon.
AGENT_SESSION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]*(?:~[A-Za-z0-9._:-]+)?$"
_CLIENT_HEADERS = {
    "x-claude-code-session-id": {
        "agent_id": "x-claude-code-agent-id",
        "parent_agent_id": "x-claude-code-parent-agent-id",
    },
    "x-opencode-session-id": {},
    "x-opencode-session": {},
    "x-deepseek-harness-session-id": {},
    "session-id": {"agent_id": "thread-id", "parent_agent_id": "x-codex-parent-thread-id"},
    "x-session-id": {},
}


def parse_agent_identity(
    *,
    headers: Mapping[str, str],
    vllm_xargs: dict | None = None,
    agent_hint: dict | None = None,
) -> AgentIdentity | None:
    """Apply metadata in request priority order."""
    context = _read_context(vllm_xargs)
    if context is None and agent_hint is not None:
        return _from_hint(agent_hint)
    return _from_context(context or {}, _client_fields(headers))


def _read_context(xargs: dict | None) -> dict | None:
    if xargs is None:
        return None
    raw = _metadata_object(xargs, "vllm_xargs").get("agentic_context")
    if raw is None:
        return None
    decoded = _decode_context_json(raw) if isinstance(raw, str) else raw
    return _metadata_object(decoded, "vllm_xargs.agentic_context")


def _metadata_object(value: object, name: str) -> dict:
    if isinstance(value, dict):
        return value
    raise MetadataError(f"{name} must be an object")


def _decode_context_json(text: str) -> object:
    try:
        if len(text.encode("utf-8")) <= _CONTEXT_LIMIT:
            return json.loads(text)
        raise ValueError("metadata exceeds size limit")
    except (ValueError, RecursionError) as exc:
        raise MetadataError("vllm_xargs.agentic_context must contain a bounded JSON object") from exc


def _client_fields(headers: Mapping[str, str]) -> dict[str, str]:
    values = {name.lower(): value.strip() for name, value in headers.items() if value.strip()}
    for session_header, related in _CLIENT_HEADERS.items():
        if session_header in values:
            fields = {field: values[name] for field, name in related.items() if name in values}
            fields["session_id"] = values[session_header]
            return fields
    return {}


def _from_hint(hint: dict) -> AgentIdentity:
    fields = _metadata_object(hint, "agent_hint")
    program = _identifier(fields.get("session_id"), "session_id", required_in="agent_hint")
    parent = _text(fields, "parent_session_id")
    blocking = _flag(fields, "blocks_parent")
    _require_blocking_parent(parent, blocking, "blocking agent_hint requires parent_session_id")
    return AgentIdentity(
        program_id=program,
        parent_program_id=parent,
        blocks_parent=blocking,
    )


def _from_context(body: dict, client: dict[str, str]) -> AgentIdentity | None:
    session = _text(body, "session_id") or client.get("session_id")
    explicit_program = _text(body, "program_id")
    task = _text(body, "task_id")
    task_id_is_inferred = False
    if task is None and (not explicit_program or "task_id" not in body):
        task = session
        task_id_is_inferred = task is not None

    member = _member_name(task, _text(body, "agent_id"), "agent_id") or client.get("agent_id")
    if member is None and task is not None:
        member = "lead"
    role = _text(body, "agent_role")
    if role is None and member is not None:
        role = "lead" if member == "lead" else "subagent"
    program = explicit_program
    if program is None:
        if task is None or member is None:
            return None
        program = _in_task(task, member)

    parent = _text(body, "parent_program_id", "parent_id")
    parent_member = _member_name(task, _text(body, "parent_agent_id"), "parent_agent_id")
    parent_member = parent_member or client.get("parent_agent_id")
    is_subagent = role == "subagent"
    parent_is_inferred = parent is None and parent_member is None and is_subagent
    if parent is None:
        parent_member = parent_member or ("lead" if is_subagent else None)
        if parent_member is not None:
            namespace = program.removesuffix(f":{member}") if member else program
            if explicit_program is not None and namespace != program:
                parent = f"{namespace}:{parent_member}"
            elif task is not None:
                parent = _in_task(task, parent_member)
    blocking = _flag(body, "blocks_parent", "blocking_parent")
    return AgentIdentity(
        program_id=program,
        task_id=task,
        parent_program_id=parent,
        blocks_parent=blocking,
        parent_is_inferred=parent_is_inferred,
        task_id_is_inferred=task_id_is_inferred,
    )


def _member_name(task: str | None, value: str | None, field: str) -> str | None:
    if task is None or value is None:
        return value
    member = value.removeprefix(f"{task}:")
    if not member:
        raise MetadataError(f"{field} must include an agent component")
    return member


def _in_task(task: str, member: str) -> str:
    if "~" in task or "~" in member:
        raise MetadataError("task and agent components must not contain '~'")
    separator = "~" if ":" in task or ":" in member else ":"
    return f"{task}{separator}{member}"


def _text(data: dict, *fields: str) -> str | None:
    for name in fields:
        value = data.get(name)
        if value is not None:
            return _identifier(value, name)
    return None


def _identifier(value: object, name: str, *, required_in: str | None = None) -> str:
    if type(value) is int:
        value = str(value)
    if type(value) is str:
        if not value:
            raise MetadataError(f"{name} must not be empty")
        if len(value) > _IDENTIFIER_LIMIT:
            raise MetadataError(f"{name} must not exceed {_IDENTIFIER_LIMIT} characters")
        if any(char.isspace() for char in value):
            raise MetadataError(f"{name} must not contain whitespace")
        return value
    if value is None and required_in is not None:
        raise MetadataError(f"{required_in}.{name} is required")
    raise MetadataError(f"{name} must be a string-compatible identifier")


def _flag(data: dict, *fields: str) -> bool | None:
    for name in fields:
        value = data.get(name)
        if value is not None:
            if not isinstance(value, bool):
                raise MetadataError(f"{name} must be a boolean")
            return value
    return None
