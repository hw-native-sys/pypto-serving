# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for Phase 2 V4.1 structured output, strict tool constraints, and host bitmask sampling."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from pypto_serving.config.types import (
    DecodeResult,
    PrefillResult,
    RuntimeConfig,
    SamplingParams,
)
from pypto_serving.model.common.executor.sampler import Sampler
from pypto_serving.model.deepseek_v41.encoding import encode_messages
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.constraints.provider import (
    XGrammarProvider,
    build_response_format_structural_tag_payload,
    build_v41_tool_structural_tag_payload,
)
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.reasoning.deepseek_v4_tools import V41_TOOL_END, V41_TOOL_START
from pypto_serving.serving.sampling.capabilities import sampling_capabilities
from pypto_serving.serving.server.ipc import DecodeRequest, NewRequestData, PrefillRequest
from pypto_serving.serving.server.serving_worker import WorkerProcess
from tests.unit.serving.device_sampling_fakes import _DeviceTopkExecutor, _model
from tests.unit.serving.reasoning.test_deepseek_v41_tools import v41_invoke
from tests.unit.serving.server.test_tool_calls import TOOLS, _assert_released, _collect_chat
from tests.unit.serving.server.test_v41_agent_protocol import _v41_server

_OFFICIAL_ENCODING_PATH = Path("/data/model/DeepSeek-V4.1-Flash-1017/encoding/encoding.py")

JSON_SCHEMA_RF = {
    "type": "json_schema",
    "json_schema": {
        "name": "city_weather",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temp_c": {"type": "integer"},
            },
            "required": ["city", "temp_c"],
            "additionalProperties": False,
        },
    },
}


def _enable_v41_k0_constraints(server, monkeypatch):
    server.engine.config.executor_cls = "PyptoDeepSeekV41Executor"
    server.engine.config.runtime_config = RuntimeConfig(num_speculative_tokens=0)
    monkeypatch.setattr(
        "pypto_serving.serving.server.server.importlib.util.find_spec",
        lambda name: object() if name == "xgrammar" else None,
    )

    async def preflight(spec):
        assert spec.provider_id == "xgrammar"
        assert spec.format_id == "deepseek_v41"

    monkeypatch.setattr(server, "_preflight_constraint", preflight)


def test_constraint_spec_supports_response_format_and_rejects_mixed_mode():
    rf_spec = ConstraintSpec(
        provider_id="xgrammar",
        format_id="deepseek_v41",
        reasoning=True,
        response_format=JSON_SCHEMA_RF,
    )
    assert ConstraintSpec.from_wire(rf_spec.to_wire()) == rf_spec

    with pytest.raises(ValueError, match="cannot combine tool constraints with response_format"):
        ConstraintSpec(
            provider_id="xgrammar",
            format_id="deepseek_v41",
            tools=tuple(TOOLS),
            tool_choice="required",
            response_format={"type": "json_object"},
        )

    with pytest.raises(ValueError, match="require tools or response_format"):
        ConstraintSpec(provider_id="xgrammar", format_id="deepseek_v41")


def test_v41_sampling_capabilities_enable_host_constraints_only_on_k0():
    assert sampling_capabilities("PyptoDeepSeekV41Executor", 0).constraint_mode == "host"
    assert sampling_capabilities("PyptoDeepSeekV41Executor", 5).constraint_mode == "none"
    assert sampling_capabilities("PyptoDeepSeekV4DSparkExecutor", 7).constraint_mode == "device"


def test_xgrammar_provider_compiles_response_format_and_v41_tools(monkeypatch):
    compiled = []

    class FakeCompiler:
        def __init__(self, info, **kwargs):
            self.info = info

        def compile_json_schema(self, schema_str):
            compiled.append(("json_schema", json.loads(schema_str)))
            return ("grammar", "json_schema")

        def compile_structural_tag(self, tag_str):
            compiled.append(("structural_tag", json.loads(tag_str)))
            return ("grammar", "structural_tag")

    def fake_get_tag(format_id, tools, tool_choice, *, reasoning, parallel_tool_calls):
        if format_id == "deepseek_v4_1":
            raise ValueError("unknown format deepseek_v4_1")
        raise AssertionError(f"unexpected format {format_id}")

    fake_xgr = SimpleNamespace(
        TokenizerInfo=SimpleNamespace(from_huggingface=lambda tok, vocab_size: ("info", vocab_size)),
        GrammarCompiler=FakeCompiler,
        get_model_structural_tag=fake_get_tag,
        GrammarMatcher=lambda grammar, max_rollback_tokens: SimpleNamespace(grammar=grammar),
        allocate_token_bitmask=lambda rows, vocab: torch.full((rows, (vocab + 31) // 32), -1, dtype=torch.int32),
    )
    monkeypatch.setitem(sys.modules, "xgrammar", fake_xgr)
    tokenizer = SimpleNamespace(tokenizer=object(), get_vocab=lambda: {"a": 0, "b": 1})
    provider = XGrammarProvider(tokenizer, 64)

    # 1. response_format=json_object without reasoning -> direct JSON object schema
    provider.compile(ConstraintSpec(
        provider_id="xgrammar", format_id="deepseek_v41", reasoning=False,
        response_format={"type": "json_object"},
    ))
    assert compiled[-1] == ("json_schema", {"type": "object"})

    # 2. response_format=json_schema with reasoning -> </think> sequence + json_schema
    provider.compile(ConstraintSpec(
        provider_id="xgrammar", format_id="deepseek_v41", reasoning=True,
        response_format=JSON_SCHEMA_RF,
    ))
    assert compiled[-1] == (
        "structural_tag",
        build_response_format_structural_tag_payload(JSON_SCHEMA_RF["json_schema"]["schema"], reasoning=True),
    )

    # 3. V4.1 tool fallback enforces spaced DSML and generation-time parallel_tool_calls=False
    single_spec = ConstraintSpec(
        provider_id="xgrammar", format_id="deepseek_v41", tools=tuple(TOOLS),
        tool_choice="required", reasoning=True, parallel_tool_calls=False,
    )
    provider.compile(single_spec)
    kind, payload = compiled[-1]
    assert kind == "structural_tag"
    assert payload == build_v41_tool_structural_tag_payload(single_spec)
    calls_tag = payload["format"]["elements"][1]["elements"][1]
    assert calls_tag["begin"] == f"{V41_TOOL_START}\n"
    assert calls_tag["end"] == V41_TOOL_END
    assert calls_tag["content"]["type"] == "tag"  # single invoke, not "plus"

    # parallel_tool_calls=True allows repeated invokes via "plus"
    parallel_payload = build_v41_tool_structural_tag_payload(ConstraintSpec(
        provider_id="xgrammar", format_id="deepseek_v41", tools=tuple(TOOLS),
        tool_choice="required", reasoning=False, parallel_tool_calls=True,
    ))
    assert parallel_payload["format"]["elements"][1]["content"]["type"] == "plus"

    # 4. Native deepseek_v4_1 structural tag is preferred when xgrammar supports it
    native_calls = []

    class NativeTag:
        def model_dump(self, *, by_alias=True):
            assert by_alias is True
            return {"type": "structural_tag", "format": {"type": "const_string", "value": "native"}}

    def native_get_tag(format_id, tools, tool_choice, *, reasoning, parallel_tool_calls):
        native_calls.append((format_id, tool_choice, reasoning, parallel_tool_calls))
        return NativeTag()

    fake_xgr.get_model_structural_tag = native_get_tag
    provider.compile(single_spec)
    assert native_calls == [("deepseek_v4_1", "required", True, False)]
    assert compiled[-1] == (
        "structural_tag",
        {"type": "structural_tag", "format": {"type": "const_string", "value": "native"}},
    )


def test_sampler_applies_host_grammar_bitmask_for_greedy_and_stochastic():
    sampler = Sampler()
    logits = torch.tensor([10.0, 20.0, 5.0, 30.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

    # Allow only tokens 2 and 5 (bits 2 and 5 set -> 0b00100100 = 36).
    bitmask = np.array([(1 << 2) | (1 << 5)], dtype=np.int32)
    assert sampler.sample(
        logits, SamplingParams(temperature=0.0, top_p=1.0), "req", allowed_token_bitmask=bitmask,
    ) == 2

    # Stochastic sampling must also stay strictly inside {2, 5}.
    for step in range(20):
        tok = sampler.sample(
            logits,
            SamplingParams(temperature=0.9, top_p=0.95, top_k=4, seed=step),
            f"stoch-{step}",
            allowed_token_bitmask=bitmask,
        )
        assert tok in (2, 5)

    # min_tokens forbidden_token_ids must not empty the grammar-allowed set.
    only_two = np.array([1 << 2], dtype=np.int32)
    assert sampler.sample(
        logits,
        SamplingParams(temperature=0.0, top_p=1.0, forbidden_token_ids=(2,)),
        "preserve",
        allowed_token_bitmask=only_two,
    ) == 2

    # All-zero bitmask is a hard error.
    with pytest.raises(ValueError, match="grammar bitmask allows no tokens"):
        sampler.sample(
            logits, SamplingParams(temperature=0.0, top_p=1.0), "empty",
            allowed_token_bitmask=np.array([0], dtype=np.int32),
        )


def test_worker_applies_host_constraint_bitmask_during_prefill_and_decode():
    class HostLogitsExecutor(_DeviceTopkExecutor):
        def run_prefill(self, model, batch):
            self.prefill_allow_topk = batch.allow_device_topk_sampling
            logits = torch.tensor([[100.0, 50.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=torch.float32)
            return PrefillResult(last_hidden=None, logits=logits)

        def run_decode(self, model, batch):
            self.decode_allow_topk = batch.allow_device_topk_sampling
            logits = torch.tensor([[100.0, 50.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=torch.float32)
            return DecodeResult(hidden_states=None, logits=logits)

    class FakeConstraintState:
        def __init__(self, allowed_sequence):
            self.allowed = list(allowed_sequence)
            self.accepted = []

        def plan_draft_rows(self, token_ids):
            assert tuple(token_ids) == ()
            allowed_tok = self.allowed[len(self.accepted)]
            return 0, np.array([[1 << allowed_tok]], dtype=np.int32)

        def accept(self, token_ids):
            self.accepted.extend(token_ids)

        def close(self):
            pass

    model = _model(max_batch_size=1)
    executor = HostLogitsExecutor(KvCacheManager(), token_id=0)
    state = FakeConstraintState([4, 2])
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = executor
    worker.sampler = Sampler()
    worker.model_record = SimpleNamespace(config=model.config)
    worker._constraint_states = {"req": state}
    worker._req_cache = {
        "req": NewRequestData(
            request_id="req", prompt_token_ids=[1], temperature=0.8, top_p=0.95, top_k=4, seed=7,
        ),
    }

    prefill_tokens: dict[str, list[int]] = {}
    worker._batch_prefill(
        [PrefillRequest(request_id="req", chunk_tokens=[1], num_computed_tokens=0, block_ids=[0])],
        model,
        prefill_tokens,
    )
    decode_tokens: dict[str, list[int]] = {}
    worker._batch_decode(
        [DecodeRequest(request_id="req", last_token=4, seq_len=2, block_ids=[0])],
        model,
        decode_tokens,
    )

    assert executor.prefill_allow_topk is False
    assert executor.decode_allow_topk is False
    assert prefill_tokens == {"req": [4]}
    assert decode_tokens == {"req": [2]}
    assert state.accepted == [4, 2]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("rf,thinking,output_text,expected_json", [
    (
        {"type": "json_object"},
        False,
        '{"ok":true}<eos>',
        {"ok": True},
    ),
    (
        JSON_SCHEMA_RF,
        True,
        'Check weather</think>{"city":"杭州","temp_c":12}<eos>',
        {"city": "杭州", "temp_c": 12},
    ),
])
def test_v41_http_response_format_end_to_end(monkeypatch, stream, rf, thinking, output_text, expected_json):
    server = _v41_server((output_text, "FINISHED_EOS"), chunk_size=3)
    _enable_v41_k0_constraints(server, monkeypatch)
    with TestClient(server.app) as client:
        msg, reason, _ = _collect_chat(client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "Return JSON"}],
            "response_format": rf,
            "thinking": thinking,
            "stream": stream,
        }), stream)
    assert reason == "stop"
    assert json.loads(msg["content"]) == expected_json
    assert msg["reasoning"] == ("Check weather" if thinking else None)
    spec = server.engine._cores[0].scheduler.constraint_specs[0]
    assert spec.format_id == "deepseek_v41"
    assert spec.response_format == rf
    assert spec.reasoning is thinking
    assert "## Response Format:" in server.engine.tokenizer.prompts[0]
    _assert_released(server, 1)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("extra", "expected_choice", "expected_parallel"), [
    ({"tools": TOOLS, "tool_choice": "required"}, "required", True),
    ({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "lookup"}}},
     {"type": "function", "function": {"name": "lookup"}}, True),
    ({"tools": [{"type": "function", "function": {**TOOLS[0]["function"], "strict": True}}]},
     "auto", True),
    ({"tools": TOOLS, "tool_choice": "auto", "parallel_tool_calls": False}, "auto", False),
])
def test_v41_http_strict_tools_and_generation_time_parallel_false(
    monkeypatch, stream, extra, expected_choice, expected_parallel,
):
    text = "Plan</think>\n\n" + V41_TOOL_START + "\n" + v41_invoke("lookup", city="杭州") + V41_TOOL_END + "<eos>"
    server = _v41_server((text, "FINISHED_EOS"), chunk_size=5)
    _enable_v41_k0_constraints(server, monkeypatch)
    with TestClient(server.app) as client:
        msg, reason, _ = _collect_chat(client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "Check Hangzhou"}],
            "thinking": True,
            "stream": stream,
            **extra,
        }), stream)
    assert reason == "tool_calls"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"city": "杭州"}
    spec = server.engine._cores[0].scheduler.constraint_specs[0]
    assert spec is not None
    assert spec.format_id == "deepseek_v41"
    assert spec.tool_choice == expected_choice
    assert spec.parallel_tool_calls is expected_parallel
    _assert_released(server, 1)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("payload", [
    {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS, "response_format": {"type": "json_object"}},
    {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS, "response_format": JSON_SCHEMA_RF},
    {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object", "extra": 1}},
    {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "bad name", "schema": {"type": "object"}}}},
    {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "empty", "schema": {}}}},
    {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "yaml"}},
    {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"response_format": {"type": "json_object"}}},
])
def test_v41_rejects_unsupported_response_format_and_combos_before_sse(monkeypatch, payload, stream):
    server = _v41_server(("unreachable<eos>", "FINISHED_EOS"))
    _enable_v41_k0_constraints(server, monkeypatch)
    with TestClient(server.app) as client:
        response = client.post("/v1/chat/completions", json={**payload, "stream": stream})
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["object"] == "error"


@pytest.mark.parametrize("stream", [False, True])
def test_v41_k5_explicitly_rejects_constrained_requests_before_sse(monkeypatch, stream):
    server = _v41_server(("unreachable<eos>", "FINISHED_EOS"))
    server.engine.config.executor_cls = "PyptoDeepSeekV41Executor"
    server.engine.config.runtime_config = RuntimeConfig(num_speculative_tokens=5)
    monkeypatch.setattr(
        "pypto_serving.serving.server.server.importlib.util.find_spec",
        lambda name: object() if name == "xgrammar" else None,
    )
    with TestClient(server.app) as client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": JSON_SCHEMA_RF,
            "stream": stream,
        })
    assert response.status_code == 400
    assert "K0" in response.json()["message"]
    assert "grammar_mask" in response.json()["message"]


def test_v41_preflight_reads_nested_text_config_vocab_size(monkeypatch):
    server = _v41_server()
    server.engine.config.executor_cls = "PyptoDeepSeekV41Executor"
    server.engine.config.runtime_config = RuntimeConfig(num_speculative_tokens=0)
    server.engine.config.model_dir = "/unused"
    seen = []

    class FakeProvider:
        def __init__(self, tokenizer, vocab_size):
            seen.append(vocab_size)

        def compile(self, spec):
            return SimpleNamespace(accept=lambda tokens: None, close=lambda: None)

    monkeypatch.setattr("pypto_serving.serving.server.server.XGrammarProvider", FakeProvider)
    monkeypatch.setattr(
        "pypto_serving.serving.server.server.read_model_config",
        lambda _: {"model_type": "deepseek_v41", "text_config": {"vocab_size": 129280}},
    )
    spec = ConstraintSpec(
        provider_id="xgrammar", format_id="deepseek_v41", response_format={"type": "json_object"},
    )
    asyncio.run(server._preflight_constraint(spec))
    assert seen == [129280]


@pytest.mark.skipif(not _OFFICIAL_ENCODING_PATH.is_file(), reason="official V4.1 encoding reference not present")
def test_v41_response_format_prompt_matches_official_reference():
    spec = importlib.util.spec_from_file_location("_official_v41_enc_rf", _OFFICIAL_ENCODING_PATH)
    official = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(official)

    schema = JSON_SCHEMA_RF["json_schema"]["schema"]
    actual = encode_messages(
        [{"role": "system", "content": "Be exact."}, {"role": "user", "content": "Reply"}],
        thinking_mode="thinking",
        reasoning_effort="high",
        response_format=JSON_SCHEMA_RF,
    )
    expected = official.encode_messages(
        [
            {"role": "system", "content": "Be exact.", "response_format": schema},
            {"role": "user", "content": "Reply"},
        ],
        thinking_mode="thinking",
        reasoning_effort="high",
    )
    assert actual == expected


def test_device_constraint_executor_keeps_device_sampling_while_host_constraint_uses_host_logits():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = SimpleNamespace(supports_device_sampling=True, supports_device_stochastic_sampling=False)
    worker._req_cache = {
        "req": NewRequestData(request_id="req", prompt_token_ids=[1], temperature=0.0, top_p=1.0, top_k=None),
    }
    worker._constraint_states = {"req": object()}
    worker._accepted_output_lengths = {"req": 0}
    scheduled = [DecodeRequest(request_id="req", last_token=1, seq_len=2, block_ids=[0])]

    # V4 DSpark applies grammar_mask on device -> must keep device sampling enabled.
    worker._sampling_capabilities = sampling_capabilities("PyptoDeepSeekV4DSparkExecutor", 7)
    assert worker._allow_device_sampled_ids(scheduled, phase="decode") is True

    # V4.1 K0 applies grammar bitmask on host -> must drop back to host logits.
    worker._sampling_capabilities = sampling_capabilities("PyptoDeepSeekV41Executor", 0)
    assert worker._allow_device_sampled_ids(scheduled, phase="decode") is False


@pytest.mark.parametrize("parameters", [
    {"type": "object", "properties": {"city": {"type": "string", "minLength": 2}}},
    {"type": "object", "properties": {"date": {"type": "string", "format": "date"}}},
    {"type": "object", "anyOf": [{"required": ["a"]}, {"required": ["b"]}], "properties": {"a": {"type": "string"}}},
    {"type": "object", "$ref": "#/$defs/foo", "properties": {}},
])
def test_v41_fallback_builder_rejects_unsupported_schema_keywords(parameters):
    spec = ConstraintSpec(
        provider_id="xgrammar",
        format_id="deepseek_v41",
        tools=({"type": "function", "function": {"name": "lookup", "parameters": parameters}},),
        tool_choice="required",
    )
    with pytest.raises(ValueError, match="unsupported by fallback V4.1 DSML builder"):
        build_v41_tool_structural_tag_payload(spec)


@pytest.mark.parametrize(
    ("parameters", "match"),
    [
        (
            {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["temperature"]},
            "unknown properties",
        ),
        (
            {"type": "object", "properties": {}, "required": [{}]},
            "parameters.required must be a list of strings",
        ),
        (
            {"type": "object", "properties": {"city": {"type": "string"}}, "required": "city"},
            "parameters.required must be a list of strings",
        ),
        (
            {"type": "object", "properties": {"city": {"type": "string"}}, "required": [123]},
            "parameters.required must be a list of strings",
        ),
        (
            {"type": "object", "properties": []},
            "parameters.properties must be an object",
        ),
    ],
)
def test_v41_fallback_builder_rejects_malformed_or_unknown_required(parameters, match):
    spec = ConstraintSpec(
        provider_id="xgrammar",
        format_id="deepseek_v41",
        tools=({"type": "function", "function": {"name": "lookup", "parameters": parameters}},),
        tool_choice="required",
    )
    with pytest.raises(ValueError, match=match):
        build_v41_tool_structural_tag_payload(spec)


def test_v41_preflight_normalizes_type_error_to_http_400(monkeypatch):
    server = _v41_server()
    server.engine.config.executor_cls = "PyptoDeepSeekV41Executor"
    server.engine.config.runtime_config = RuntimeConfig(num_speculative_tokens=0)
    monkeypatch.setattr(
        "pypto_serving.serving.server.server.importlib.util.find_spec",
        lambda name: object() if name == "xgrammar" else None,
    )

    def _raise_type_error(spec, initial_tokens=()):
        raise TypeError("unhashable type: 'dict'")

    monkeypatch.setattr(server, "_compile_constraint_for_preflight", _raise_type_error)
    with TestClient(server.app) as client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}, "required": [{}]},
                },
            }],
            "tool_choice": "required",
        })
    assert response.status_code == 400
    assert "invalid tool constraint" in response.text
