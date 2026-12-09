# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Daily V4.1 eight-card benchmark with exact token-ID inputs."""

from __future__ import annotations

import argparse
from array import array
import asyncio
from contextlib import aclosing
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

from daily_serving_perf import percentile, task_devices

# Prompt tokens, client concurrency, request count, measurement window (seconds).
CASES = ((8000, 24, 96, 900), (131072, 24, 96, 1500), (1048544, 1, 1, 1500))
OUTPUT = 32


def agent_inputs(path):
    batches = {length: [] for length, _, _, _ in CASES[:2]}
    with path.open(encoding="utf-8") as traces:
        for line in traces:
            session = json.loads(line)
            block = session["block_size"]
            for length, prompts in batches.items():
                if len(prompts) == 96:
                    continue
                blocks = (length + block - 1) // block
                turn = next(
                    (r for r in session["requests"] if r["in"] >= length and len(r["hash_ids"]) >= blocks),
                    None,
                )
                if turn is None:
                    continue
                ids = array("I")
                for key in turn["hash_ids"][:blocks]:
                    seed = json.dumps([0, session["id"], key]).encode()
                    raw = hashlib.shake_256(seed).digest(2 * block)
                    ids.extend(1000 + value for value in struct.unpack(f"<{block}H", raw))
                prompts.append(ids[:length])
            if all(len(prompts) == 96 for prompts in batches.values()):
                return batches
    raise ValueError("AgentX fixture needs 96 eligible traces for each input length")


def long_prompt(path, tokenizer):
    doc = json.loads(path.read_text(encoding="utf-8"))
    prefix = tokenizer.encode("Read the following document and answer the question.\n")
    choices = "\n".join(f"{c}. {v}" for c, v in zip("ABCD", doc["choices"], strict=True))
    suffix = tokenizer.encode(f"\n{doc['question']}\n{choices}")
    budget = CASES[-1][0] - len(prefix) - len(suffix)
    context = tokenizer.encode(doc["context"])
    if not 0 < budget <= len(context):
        raise ValueError("LongBench v2 document cannot fill the model context")
    return array("I", prefix + context[:budget] + suffix)


async def measure(core, prompts, concurrency, seconds, generate):
    queue = iter(enumerate(prompts))
    rows = []
    observed = 0
    started = time.perf_counter()
    deadline = started + seconds

    async def client():
        nonlocal observed
        for index, ids in queue:
            if time.perf_counter() >= deadline:
                return
            req = f"{len(ids)}-{index}"
            begin = time.perf_counter()
            first = last = None
            count = 0
            async with aclosing(core.add_request(req, "", generate, prompt_token_ids=ids.tolist())) as stream:
                async for out in stream:
                    now = time.perf_counter()
                    if now > deadline:
                        return
                    if out.completion_tokens > count:
                        first = now if first is None else first
                        last = now
                        observed += out.completion_tokens - count
                        count = out.completion_tokens
            if count != OUTPUT:
                raise RuntimeError(f"{req} produced {count}/{OUTPUT} tokens")
            rows.append(
                dict(
                    index=index, ttft_ms=(first - begin) * 1000, tpot_ms=(last - first) * 1000 / (OUTPUT - 1)
                )
            )

    tasks = [asyncio.create_task(client()) for _ in range(concurrency)]
    try:
        done, _ = await asyncio.wait(tasks, timeout=seconds, return_when=asyncio.FIRST_EXCEPTION)
        elapsed = min(time.perf_counter(), deadline) - started
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    metrics = dict(completed=len(rows), unfinished=len(prompts) - len(rows), output_tok_s=observed / elapsed)
    for metric in ("ttft_ms", "tpot_ms"):
        values = [r[metric] for r in rows]
        metrics[metric] = [percentile(values, q) for q in (0.5, 0.9)] if rows else [None, None]
    return metrics, rows


def clear_prefix(core):
    for pool in core.kv_cache_manager._group_pools.values():
        if pool.request_blocks:
            raise RuntimeError("prefix reset attempted with live requests")
        pool.hash_to_block.clear()
        for block in pool.blocks:
            block.block_hash = None


async def main(args):
    from pypto_serving.cli.main import build_parser, build_serving_engine_config
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.model.tokenizer import load_tokenizer
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine

    devices = task_devices((8,))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    os.environ["PYPTO_DSV41_DP_SIZE"] = "8"
    if sidecar := os.environ.get("PYPTO_V41_DAILY_DP8_PREPACKED_WEIGHTS"):
        os.environ["PYPTO_V41_PREPACKED_WEIGHTS"] = sidecar
    tokenizer = load_tokenizer(args.model)
    batches = agent_inputs(args.agentx)
    batches[CASES[-1][0]] = [long_prompt(args.longbench, tokenizer)]
    argv = [
        "--model",
        args.model,
        "--backend",
        "npu",
        "--platform",
        "a5",
        "--devices",
        ",".join(map(str, devices)),
        "--tp",
        "1",
        "--dp",
        "8",
        "--ep",
        "8",
        # V4.1 interprets this per DP partition: 8 x 12 = 96 total slots.
        "--max-num-seqs",
        "12",
        "--block-size",
        "128",
        "--max-model-len",
        "1048576",
        "--max-num-batched-tokens",
        "1024",
        "--long-prefill-token-threshold",
        "1024",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--speculative-config",
        '{"method":"dspark","num_speculative_tokens":5}',
    ]
    manifest = {
        "python": sys.version,
        "revisions": {
            name: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
            for name, path in [("serving", "."), ("lib", "pypto-lib"), ("pypto", os.environ["PYPTO_SRC"])]
        },
        "engine_args": argv,
        "cases": CASES,
        "input_sha256": {
            length: [hashlib.sha256(ids).hexdigest() for ids in prompts]
            for length, prompts in batches.items()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    config = build_serving_engine_config(build_parser().parse_args(argv))
    engine = AsyncLLMEngine(config=config, tokenizer=tokenizer)
    generate = GenerateConfig(max_new_tokens=OUTPUT, temperature=0, ignore_eos=True, stream=True)
    report = output / "report.md"
    report.write_text(
        "| Input | Clients | Done | Unfinished | Output tok/s | TTFT ms P50/P90 | TPOT ms P50/P90 |\n"
        "|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    successful = True
    try:
        await engine.start()
        core = engine.single_core()
        warmup, _ = await measure(core, batches[8000][:1], 1, 900, generate)
        if not warmup["completed"]:
            raise RuntimeError("warmup timed out")
        for length, concurrency, planned, seconds in CASES:
            clear_prefix(core)
            before = engine.metrics.snapshot()["replicas"][0]["counters"]
            metrics, rows = await measure(core, batches[length], concurrency, seconds, generate)
            after = engine.metrics.snapshot()["replicas"][0]["counters"]
            for key in ("draft_tokens", "accepted_tokens"):
                metrics[key] = after[key] - before[key]
            (output / f"{length}.json").write_text(
                json.dumps({"planned": planned, **metrics, "requests": rows})
            )
            pairs = [
                " / ".join("—" if v is None else f"{v:.2f}" for v in metrics[m])
                for m in ("ttft_ms", "tpot_ms")
            ]
            with report.open("a", encoding="utf-8") as f:
                print(
                    f"| {length} | {concurrency} | {len(rows)} | {planned - len(rows)} | {metrics['output_tok_s']:.2f} | "
                    f"{pairs[0]} | {pairs[1]} |",
                    file=f,
                )
            successful &= bool(rows)
    finally:
        await engine.stop()
    if not successful:
        raise RuntimeError("at least one case completed zero requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--agentx", required=True, type=Path)
    parser.add_argument("--longbench", required=True, type=Path)
    asyncio.run(main(parser.parse_args()))
