# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Token-aligned DeepSeek V4.1 spaced DSML tool parser tests."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from pypto_serving.serving.reasoning import OutputParserSpec, create_output_parser, supports_tool_calls
from pypto_serving.serving.reasoning.deepseek_v4_tools import (
    TOOL_END as V4_TOOL_END,
    TOOL_START as V4_TOOL_START,
    V41_TOOL_END,
    V41_TOOL_START,
)
from tests.unit.serving.reasoning.test_deepseek_v4_tools import SplitRootTokenizer, ToolTokenizer, calls_from_deltas

_REAL_V41_MODEL_DIR = Path("/data/model/DeepSeek-V4.1-Flash-1017")


class V41WholeTagTokenizer(ToolTokenizer):
    specials = (
        "<think>", "</think>", V41_TOOL_START, V41_TOOL_END,
        "<｜DSML｜ invoke", "</｜DSML｜ invoke>",
        "<｜DSML｜ parameter", "</｜DSML｜ parameter>", "<eos>",
    )
    vocab = {text: index + 1 for index, text in enumerate(specials)}
    all_special_ids = tuple(vocab.values())


def v41_invoke(name: str = "lookup", **parameters) -> str:
    parts = [f'<｜DSML｜ invoke name="{name}">\n']
    for key, value in parameters.items():
        is_str = isinstance(value, str)
        body = value if is_str else json.dumps(value, ensure_ascii=False)
        parts.append(
            f'<｜DSML｜ parameter name="{key}" string="{str(is_str).lower()}">'
            f"{body}</｜DSML｜ parameter>\n"
        )
    return "".join(parts) + "</｜DSML｜ invoke>\n"


def v41_parser(*, thinking: bool = False, include_reasoning: bool = True, choice: str = "auto", tokenizer=None):
    return create_output_parser(
        OutputParserSpec(
            "deepseek_v41",
            "reasoning" if thinking else "content",
            include_reasoning,
            tool_choice=choice,
            tool_names=("lookup", "other"),
        ),
        tokenizer or SplitRootTokenizer(),
    )


def test_v41_supports_tool_calls_capability():
    assert supports_tool_calls("deepseek_v41") is True
    plain = create_output_parser(OutputParserSpec("deepseek_v41", "content"), SplitRootTokenizer())
    assert plain.__class__.__name__ == "DeepSeekV4ReasoningParser"
    with_tools = v41_parser()
    assert with_tools.__class__.__name__ == "DeepSeekV41ToolParser"


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 29, 100000])
@pytest.mark.parametrize("tokenizer_cls", [SplitRootTokenizer, V41WholeTagTokenizer])
def test_v41_stream_and_complete_match_across_boundaries(chunk_size, tokenizer_cls):
    tokenizer = tokenizer_cls()
    expected = {
        "text": '杭州 "quoted" \\ slash\n tab\t <｜DSML｜ calls> </think>',
        "n": 2,
        "flag": True,
        "nothing": None,
        "items": [1, "x"],
        "options": {"v": False},
    }
    sep = "\n\n" if tokenizer_cls is SplitRootTokenizer else ""
    text = (
        "thinking</think>Summary"
        + sep
        + V41_TOOL_START
        + "\n"
        + v41_invoke(**expected)
        + v41_invoke("other")
        + V41_TOOL_END
        + "<eos>"
    )
    ids = tokenizer.encode(text)
    instance = v41_parser(thinking=True, tokenizer=tokenizer)
    outputs = [
        instance.feed(tokenizer.decode(ids[i:i + chunk_size], skip_special_tokens=False), ids[i:i + chunk_size])
        for i in range(0, len(ids), chunk_size)
    ]
    outputs.append(instance.finish())
    complete = v41_parser(thinking=True, tokenizer=tokenizer).parse_complete(text, ids)

    assert "".join(out.reasoning for out in outputs) == complete.reasoning == "thinking"
    assert "".join(out.content for out in outputs) == complete.content == "Summary"
    calls = calls_from_deltas(outputs)
    assert calls == [(call.name, call.arguments) for call in complete.tool_calls]
    assert json.loads(calls[0][1]) == expected
    assert json.loads(calls[1][1]) == {}
    assert all(call.complete for call in outputs[-1].tool_calls)
    assert len({call.id for call in outputs[-1].tool_calls}) == 2


@pytest.mark.parametrize("chunk_size", [1, 3, 17, 100000])
def test_v41_strips_official_double_newline_separator_before_tool_block(chunk_size):
    tokenizer = SplitRootTokenizer()
    text = "plan</think>\n\n" + V41_TOOL_START + "\n" + v41_invoke(city="杭州") + V41_TOOL_END + "<eos>"
    ids = tokenizer.encode(text)
    instance = v41_parser(thinking=True, tokenizer=tokenizer)
    outputs = [
        instance.feed(tokenizer.decode(ids[i:i + chunk_size], skip_special_tokens=False), ids[i:i + chunk_size])
        for i in range(0, len(ids), chunk_size)
    ]
    outputs.append(instance.finish())
    assert "".join(out.reasoning for out in outputs) == "plan"
    assert "".join(out.content for out in outputs) == ""
    calls = calls_from_deltas(outputs)
    assert len(calls) == 1 and calls[0][0] == "lookup"
    assert json.loads(calls[0][1]) == {"city": "杭州"}


def test_v41_does_not_accept_unspaced_v4_dsml_tags():
    tokenizer = SplitRootTokenizer()
    v4_text = (
        V4_TOOL_START
        + '<｜DSML｜invoke name="lookup"><｜DSML｜parameter name="x" string="true">1</｜DSML｜parameter></｜DSML｜invoke>'
        + V4_TOOL_END
    )
    result = v41_parser(tokenizer=tokenizer).parse_complete(v4_text, tokenizer.encode(v4_text))
    assert result.tool_calls == ()
    assert result.content == v4_text

    mixed = V41_TOOL_START + '<｜DSML｜invoke name="lookup"></｜DSML｜invoke>' + V41_TOOL_END
    with pytest.raises(ValueError, match="expected a DSML invoke header"):
        v41_parser(tokenizer=tokenizer).parse_complete(mixed, tokenizer.encode(mixed))


def test_v41_truncation_keeps_partial_arguments_without_marking_complete():
    tokenizer = SplitRootTokenizer()
    text = "\n\n" + V41_TOOL_START + '\n<｜DSML｜ invoke name="lookup">\n<｜DSML｜ parameter name="q" string="true">half'
    ids = tokenizer.encode(text)
    instance = v41_parser(tokenizer=tokenizer)
    delta = instance.feed(text, ids)
    tail = instance.finish(truncated=True)
    assert calls_from_deltas([delta, tail]) == [("lookup", '{"q":"half')]
    assert len(tail.tool_calls) == 1
    assert tail.tool_calls[0].complete is False

    with pytest.raises(ValueError, match="incomplete DSML"):
        v41_parser(tokenizer=tokenizer).parse_complete(text, ids)


def test_v41_random_partitions_preserve_content_and_parameters():
    tokenizer = SplitRootTokenizer()
    values = {"text": "a\n\nb</｜DSML｜ para c\n\n" + V41_TOOL_START, "nested": {"ok": [1, False, None]}}
    text = "reason\n\n</think>lead\n\n" + V41_TOOL_START + "\n" + v41_invoke(**values) + V41_TOOL_END
    ids = tokenizer.encode(text)
    for seed in range(20):
        rng = random.Random(seed)
        instance = v41_parser(thinking=True, tokenizer=tokenizer)
        outputs = []
        offset = 0
        while offset < len(ids):
            end = offset + rng.randint(1, 35)
            chunk = ids[offset:end]
            outputs.append(instance.feed(tokenizer.decode(chunk, skip_special_tokens=False), chunk))
            offset = end
        outputs.append(instance.finish())
        assert "".join(out.reasoning for out in outputs) == "reason\n\n"
        assert "".join(out.content for out in outputs) == "lead"
        calls = calls_from_deltas(outputs)
        assert json.loads(calls[0][1]) == values


@pytest.mark.skipif(not _REAL_V41_MODEL_DIR.is_dir(), reason="real V4.1 checkpoint not present")
def test_v41_real_tokenizer_single_token_streaming_roundtrip():
    from pypto_serving.model.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(_REAL_V41_MODEL_DIR)
    sample = (
        "Let me look up both cities.</think>Checking.\n\n"
        + V41_TOOL_START + "\n"
        + v41_invoke("lookup", city="杭州", limit=2)
        + v41_invoke("other", ok=True)
        + V41_TOOL_END
        + "<｜end▁of▁sentence｜>"
    )
    ids = tokenizer.encode(sample)
    instance = v41_parser(thinking=True, tokenizer=tokenizer)
    outputs = []
    for token_id in ids:
        delta_text = tokenizer.decode([token_id], skip_special_tokens=False)
        outputs.append(instance.feed(delta_text, [token_id]))
    outputs.append(instance.finish())

    assert "".join(out.reasoning for out in outputs) == "Let me look up both cities."
    assert "".join(out.content for out in outputs) == "Checking."
    calls = calls_from_deltas(outputs)
    assert len(calls) == 2
    assert calls[0][0] == "lookup" and json.loads(calls[0][1]) == {"city": "杭州", "limit": 2}
    assert calls[1][0] == "other" and json.loads(calls[1][1]) == {"ok": True}
    assert all(call.complete for call in outputs[-1].tool_calls)
