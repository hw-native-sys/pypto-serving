# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check packed prefill and greedy decode for Qwen3.5-0.8B on one A2/A3 NPU."""

import asyncio
import os
from pathlib import Path

import pytest


# Each aligned prompt fills half of one 2048-token prefill. The next country
# after the shared punctuation distinguishes the two requests during decode.
CASES = (
    ("France", "Paris", [11751, 13, 198, 760, 6511, 314, 9338, 369]),
    ("Italy", "Rome", [21047, 13, 198, 760, 6511, 314, 14898, 369]),
)


async def _check_generation(model_dir, device, platform="a2a3"):
    from pypto_serving.cli.main import build_parser, build_serving_engine_config
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.model.tokenizer import load_tokenizer
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine

    args = build_parser().parse_args([
        "--model", model_dir, "--device", device, "--platform", platform,
        "--block-size", "128", "--max-model-len", "4096", "--max-num-seqs", "2",
        "--max-num-batched-tokens", "2048", "--long-prefill-token-threshold", "2048",
        "--no-enable-prefix-caching",
    ])
    config = build_serving_engine_config(args)
    tokenizer = load_tokenizer(model_dir)
    prompts = []
    for country, capital, _ in CASES:
        prefix = f"The capital of {country} is"
        prompt = "List:\n" + f"{prefix} {capital}.\n" * 127 + prefix
        assert len(tokenizer.encode(prompt)) == 1024
        prompts.append(prompt)

    engine = AsyncLLMEngine(config=config, tokenizer=tokenizer)
    await engine.start()
    try:
        greedy = GenerateConfig(max_new_tokens=8, temperature=0.0, stream=False)
        results = await engine.generate_batch(prompts, greedy)
        for result, (_, _, expected) in zip(results, CASES, strict=True):
            assert result.token_ids == expected, result
            assert result.finish_reason == "length", result
    finally:
        await engine.stop()


def test_qwen35_packed_prefill_and_decode():
    model_dir = os.environ.get("PYPTO_QWEN35_MODEL_DIR")
    if not model_dir or not Path(model_dir).is_dir():
        pytest.fail("PYPTO_QWEN35_MODEL_DIR must point to the Qwen3.5-0.8B checkpoint directory")
    device = os.environ.get("DEVICE_ID") or os.environ.get("TASK_DEVICE")
    if not device or not device.isdecimal():
        pytest.fail("DEVICE_ID or TASK_DEVICE must identify one A2/A3 NPU")
    asyncio.run(_check_generation(model_dir, device))
