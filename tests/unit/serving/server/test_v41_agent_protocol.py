# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""End-to-end HTTP protocol tests for DeepSeek V4.1 agent integration (Phase 1)."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from pypto_serving.model.deepseek_v41.encoding import DeepSeekV41TokenizerAdapter, encode_messages
from pypto_serving.serving.reasoning.deepseek_v4_tools import V41_TOOL_END, V41_TOOL_START
from pypto_serving.serving.server.server import ChatCompletionRequest, CompletionRequest
from tests.unit.serving.reasoning.test_deepseek_v41_tools import v41_invoke
from tests.unit.serving.reasoning.test_deepseek_v4_tools import SplitRootTokenizer
from tests.unit.serving.server.test_tool_calls import (
    TOOLS,
    _assert_released,
    _collect_chat,
    _replay_server,
    _sse_events,
)


class _V41ChatTokenizer(SplitRootTokenizer):
    output_parser_id = "deepseek_v41"
    eos_token_id = SplitRootTokenizer.vocab["<eos>"]
    bos_token_id = None

    def __init__(self):
        self.prompts: list[str] = []

    def apply_chat_template(self, messages, **kwargs):
        prompt = DeepSeekV41TokenizerAdapter(self).apply_chat_template(messages, **kwargs)
        self.prompts.append(prompt)
        return prompt


def _v41_server(*scripts, chunk_size: int = 5):
    return _replay_server(*scripts, chunk_size=chunk_size, tokenizer=_V41ChatTokenizer())


@pytest.mark.parametrize(("stream", "chunk_size"), [
    (False, 7),
    (True, 1),
    (True, 100000),
])
@pytest.mark.parametrize("thinking_mode", [False, True])
def test_v41_multiturn_parallel_tools_and_reasoning_roundtrip(stream, chunk_size, thinking_mode):
    turn1 = (
        ("Plan step 1</think>" if thinking_mode else "")
        + "\n\n"
        + V41_TOOL_START + "\n"
        + v41_invoke("lookup", city="杭州")
        + v41_invoke("lookup", city="北京")
        + V41_TOOL_END + "<eos>"
    )
    turn2 = (
        ("Plan step 2</think>" if thinking_mode else "")
        + "\n\n"
        + V41_TOOL_START + "\n"
        + v41_invoke("lookup", city="上海")
        + V41_TOOL_END + "<eos>"
    )
    final_turn = ("Synthesize</think>" if thinking_mode else "") + "All three cities checked.<eos>"

    server = _v41_server(
        (turn1, "FINISHED_EOS"),
        (turn2, "FINISHED_EOS"),
        (final_turn, "FINISHED_EOS"),
        chunk_size=chunk_size,
    )
    thinking_payload = {"thinking": {"type": "enabled"}, "reasoning_effort": 80} if thinking_mode else {"thinking": False}
    messages = [
        {"role": "developer", "content": [{"type": "text", "text": "Use tools carefully."}]},
        {"role": "user", "content": [{"type": "text", "text": "Compare three cities."}]},
    ]

    with TestClient(server.app) as client:
        # Turn 1: parallel calls
        resp1 = client.post("/v1/chat/completions", json={
            "messages": messages, "tools": TOOLS, "stream": stream, **thinking_payload,
        })
        if not stream:
            raw_msg1 = resp1.json()["choices"][0]["message"]
            assert raw_msg1["reasoning"] == raw_msg1["reasoning_content"]
        msg1, reason1, _ = _collect_chat(resp1, stream)
        assert reason1 == "tool_calls"
        assert msg1["content"] is None
        assert msg1["reasoning"] == ("Plan step 1" if thinking_mode else None)
        assert len(msg1["tool_calls"]) == 2
        c1, c2 = msg1["tool_calls"]
        assert json.loads(c1["function"]["arguments"]) == {"city": "杭州"}
        assert json.loads(c2["function"]["arguments"]) == {"city": "北京"}

        # Turn 2: echo response message with OpenAI SDK null fields + out-of-order tool results
        echoed_msg1 = {**msg1, "refusal": None, "audio": None, "function_call": None}
        messages.extend([
            echoed_msg1,
            {"role": "tool", "tool_call_id": c2["id"], "name": "lookup", "content": [{"type": "text", "text": "BJ: 5C"}]},
            {"role": "tool", "tool_call_id": c1["id"], "name": "lookup", "content": "HZ: 12C"},
        ])
        resp2 = client.post("/v1/chat/completions", json={
            "messages": messages, "tools": TOOLS, "stream": stream, **thinking_payload,
        })
        msg2, reason2, _ = _collect_chat(resp2, stream)
        assert reason2 == "tool_calls"
        assert msg2["reasoning"] == ("Plan step 2" if thinking_mode else None)
        c3 = msg2["tool_calls"][0]
        assert json.loads(c3["function"]["arguments"]) == {"city": "上海"}

        # Turn 3: echo using reasoning_content only (as DeepSeek/OpenAI clients do) -> final answer
        echoed_msg2 = {
            "role": "assistant",
            "content": msg2["content"],
            "tool_calls": msg2["tool_calls"],
        }
        if msg2["reasoning"] is not None:
            echoed_msg2["reasoning_content"] = msg2["reasoning"]
        messages.extend([
            echoed_msg2,
            {"role": "tool", "tool_call_id": c3["id"], "content": "SH: 15C"},
        ])
        resp3 = client.post("/v1/chat/completions", json={
            "messages": messages, "stream": stream, **thinking_payload,
        })
        msg3, reason3, _ = _collect_chat(resp3, stream)
        assert reason3 == "stop"
        assert msg3["content"] == "All three cities checked."
        assert msg3["reasoning"] == ("Synthesize" if thinking_mode else None)
        assert "tool_calls" not in msg3

    prompts = server.engine.tokenizer.prompts
    assert "<｜System｜>" in prompts[0]
    assert "Use tools carefully." in prompts[0]
    assert "<tool_result>HZ: 12C</tool_result>\n\n<tool_result>BJ: 5C</tool_result>" in prompts[1]
    if thinking_mode:
        assert "Reasoning Effort: 80 " in prompts[0]
        assert "Plan step 1</think>" in prompts[1]
        assert "Plan step 2</think>" in prompts[2]
    else:
        assert "Reasoning Effort:" not in prompts[0]
    _assert_released(server, 3)


def test_v41_thinking_precedence_and_effort_mapping():
    messages = [{"role": "user", "content": "Hello"}]
    cases = [
        ({}, "thinking", None),
        ({"thinking": True}, "thinking", None),
        ({"thinking": {"type": "enabled"}}, "thinking", None),
        ({"thinking": False}, "chat", None),
        ({"thinking": {"type": "disabled"}}, "chat", None),
        ({"reasoning_effort": "minimal"}, "thinking", "minimal"),
        ({"reasoning_effort": "low"}, "thinking", "low"),
        ({"reasoning_effort": "medium"}, "thinking", "medium"),
        ({"reasoning_effort": "high"}, "thinking", "high"),
        ({"reasoning_effort": "xhigh"}, "thinking", "xhigh"),
        ({"reasoning_effort": "max"}, "thinking", "max"),
        ({"reasoning_effort": 42}, "thinking", 42),
        ({"reasoning_effort": "none"}, "chat", None),
        ({"thinking": False, "chat_template_kwargs": {"enable_thinking": True}}, "chat", None),
        ({"thinking": True, "chat_template_kwargs": {"thinking_mode": "chat"}}, "thinking", None),
        ({"reasoning_effort": 25, "chat_template_kwargs": {"thinking": False}}, "thinking", 25),
        ({"chat_template_kwargs": {"reasoning_effort": 60}}, "thinking", 60),
        ({"chat_template_kwargs": {"enable_thinking": False}}, "chat", None),
        ({"chat_template_kwargs": {"thinking_mode": "chat"}}, "chat", None),
        ({"chat_template_kwargs": {"reasoning_effort": "none"}}, "chat", None),
    ]
    scripts = [
        (("Thought</think>" if mode == "thinking" else "") + "Hi<eos>", "FINISHED_EOS")
        for _, mode, _ in cases
    ]
    # Reuse one ASGI TestClient across cases to avoid 20x server startup overhead.
    server = _v41_server(*scripts, chunk_size=3)
    with TestClient(server.app) as client:
        for idx, (options, expected_mode, expected_effort) in enumerate(cases):
            resp = client.post("/v1/chat/completions", json={"messages": messages, "stream": True, **options})
            message, reason, _ = _collect_chat(resp, True)
            expected_prompt = encode_messages(
                messages,
                thinking_mode=expected_mode,
                reasoning_effort=expected_effort,
            )
            assert server.engine.tokenizer.prompts[idx] == expected_prompt, options
            assert message["reasoning"] == ("Thought" if expected_mode == "thinking" else None), options
            assert message["content"] == "Hi" and reason == "stop", options


def test_v41_invalid_and_unsupported_requests_fail_with_http_400_before_sse():
    payloads = [
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "extreme"},
        {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"reasoning_effort": "extreme"}},
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 0},
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 101},
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": True},
        {"messages": [{"role": "user", "content": "hi"}], "thinking": False, "reasoning_effort": "high"},
        {"messages": [{"role": "user", "content": "hi"}], "thinking": True, "reasoning_effort": "none"},
        {"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "invalid"}},
        {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"thinking": True, "enable_thinking": False}},
        {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"thinking_mode": "chat", "reasoning_effort": 50}},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "a.png"}}]}]},
        {"messages": [{"role": "user", "content": []}]},
        {"messages": [{"role": "user", "content": "hi", "reasoning": "nope"}]},
        {"messages": [{"role": "assistant", "content": "a", "reasoning": "r1", "reasoning_content": "r2"}]},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": -0.1},
        {"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0},
        {"messages": [{"role": "user", "content": "hi"}], "top_p": 1.1},
        {"messages": [{"role": "user", "content": "hi"}], "top_k": 0},
        {"messages": [{"role": "user", "content": "hi"}], "seed": -1},
        {"messages": [{"role": "user", "content": "hi"}], "stop": ""},
        {"messages": [{"role": "user", "content": "hi"}], "stop": ["ok", ""]},
        {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}},
        {"messages": [{"role": "user", "content": "hi"}], "n": 2},
        {"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 0.5},
        {"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": -0.1},
        {"messages": [{"role": "user", "content": "hi"}], "logprobs": True},
        {"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 2},
        {"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"1": 1.0}},
        {"messages": [{"role": "user", "content": "hi"}], "unknown_agent_param": True},
    ]
    # Reuse one ASGI TestClient across all invalid payloads to avoid ~60x startup overhead.
    server = _v41_server(("unreachable<eos>", "FINISHED_EOS"))
    with TestClient(server.app) as client:
        for stream in (False, True):
            for payload in payloads:
                response = client.post("/v1/chat/completions", json={**payload, "stream": stream})
                assert response.status_code == 400, (stream, payload, response.text)
                assert response.headers["content-type"].startswith("application/json")
                body = response.json()
                assert body["object"] == "error"
                assert body["message"] == body["error"]["message"]
                assert body["error"]["type"] == "invalid_request_error"
                assert body["error"]["code"] == 400


def test_stream_options_include_usage_and_noop_openai_defaults():
    server = _v41_server(("One<eos>", "FINISHED_EOS"), ("Two<eos>", "FINISHED_EOS"))
    with TestClient(server.app) as client:
        # stream_options with stream=False is rejected with HTTP 400.
        bad = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "stream_options": {"include_usage": True},
        })
        assert bad.status_code == 400

        # include_usage=False suppresses the terminal usage chunk.
        no_usage = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": False,
            "stream": True,
            "stream_options": {"include_usage": False},
            "stop": "STOP",
            "n": 1,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "logprobs": False,
            "response_format": {"type": "text"},
            "user": "agent-session-1",
        })
        events = _sse_events(no_usage)
        assert not any(not event["choices"] for event in events)
        assert "".join(e["choices"][0]["delta"]["content"] or "" for e in events) == "One"

        # include_usage=True emits the terminal usage chunk.
        with_usage = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": False,
            "stream": True,
            "stream_options": {"include_usage": True},
            "stop": ["END", "STOP"],
        })
        msg, reason, usage = _collect_chat(with_usage, True)
        assert msg["content"] == "Two" and reason == "stop"
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    _assert_released(server, 2)


def test_v41_truncation_and_cancellation_release_cleanly():
    # Length truncation inside a V4.1 tool call never reports tool_calls.
    partial = "\n\n" + V41_TOOL_START + '\n<｜DSML｜ invoke name="lookup">\n<｜DSML｜ parameter name="city" string="true">Hang'
    server = _v41_server((partial, "FINISHED_LENGTH"), chunk_size=3)
    with TestClient(server.app) as client:
        msg, reason, _ = _collect_chat(client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "go"}],
            "thinking": False,
            "tools": TOOLS,
            "stream": True,
        }), True)
    assert reason == "length"
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"city":"Hang'
    _assert_released(server, 1)

    # Closing an active SSE stream releases request resources once.
    async def check_cancel():
        long_call = "\n\n" + V41_TOOL_START + "\n" + v41_invoke("lookup", city="x" * 2000) + V41_TOOL_END
        cancel_server = _v41_server((long_call, "FINISHED_EOS"), chunk_size=7)
        req = ChatCompletionRequest.model_validate({
            "messages": [{"role": "user", "content": "go"}],
            "thinking": False,
            "tools": TOOLS,
            "stream": True,
        })
        resp = await cancel_server._chat_completions(req)
        chunks = resp.body_iterator
        async for chunk in chunks:
            event = json.loads(chunk[6:])
            if event["choices"][0]["delta"].get("tool_calls"):
                break
        await chunks.aclose()
        _assert_released(cancel_server, 1)
        assert len(cancel_server.engine._cores[0].scheduler.aborted) == 1

    asyncio.run(check_cancel())


def test_v41_chat_vs_completion_default_limits_and_top_k_rejection():
    server = _v41_server(("unreachable<eos>", "FINISHED_EOS"))
    server.engine.config.executor_cls = "PyptoDeepSeekV41Executor"
    server.generate_config = server.generate_config.__class__(max_new_tokens=256, temperature=1.0)
    server.chat_default_max_new_tokens = 32768

    # /v1/completions keeps the 256-token fallback (since it defaults ignore_eos=True).
    _, comp_cfg = server.prepare_completion(CompletionRequest(prompt="hello"))
    assert comp_cfg.max_new_tokens == 256
    assert comp_cfg.ignore_eos is True
    assert comp_cfg.temperature == 1.0

    # /v1/chat/completions uses the extended chat default when omitted, while honoring explicit limits.
    chat_default = server._resolve_generate_config(
        ChatCompletionRequest(messages=[{"role": "user", "content": "hello"}])
    )
    assert chat_default.max_new_tokens == 32768
    assert chat_default.ignore_eos is False

    chat_explicit = server._resolve_generate_config(
        ChatCompletionRequest(messages=[{"role": "user", "content": "hello"}], max_tokens=128)
    )
    assert chat_explicit.max_new_tokens == 128

    # Both endpoints reject top_k on DeepSeek V4.1 with HTTP 400.
    with TestClient(server.app) as client:
        for path, body in (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "top_k": 32}),
            ("/v1/completions", {"prompt": "hi", "top_k": 32}),
        ):
            resp = client.post(path, json=body)
            assert resp.status_code == 400, (path, resp.text)
            assert "top_k" in resp.json()["message"]
