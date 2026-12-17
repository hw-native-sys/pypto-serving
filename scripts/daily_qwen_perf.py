# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Measure Qwen3-14B Program HTTP streams on one allocated A3 device."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import signal
from statistics import mean, median
import subprocess
import sys
import threading
import time
from urllib.request import Request

from _daily_perf_common import ROOT, collect_runtime_metadata, percentile, safe_revision, task_devices
from daily_serving_perf import HTTP, free_port, stop_server, wait_for_health

RUNTIMES = {"TMR": "tensormap_and_ringbuffer", "HBG": "host_build_graph"}
MODEL = "qwen3-14b"
BATCH, INPUT, OUTPUT = 16, 3338, 128
ROUNDS, SKIP = 7, 5
PREFIX = (
    "A geography classroom keeps a written index of rivers, mountains, towns, and historical routes. "
    "For each entry the students record the location, the source of the information, and how the place changed"
)
PARAGRAPH = (
    PREFIX + " over time. They compare contemporary maps with earlier maps, and they mark uncertain entries "
    "for review at the next meeting.\n"
)
PROMPT = PARAGRAPH * 54 + PREFIX + "\nThe capital of France is"
# UTF-8 text decoded from the frozen Program reference's first token and 127 decode outputs.
EXPECTED_SHA256 = "c34d7e7e7b9e670e6ce3fcf5aefeb0961300ed58415b78675f09e6587d8a4025"


def serve(model: Path, runtime: str, port: int) -> None:
    from pypto_serving.cli.main import run_serve
    from pypto_serving.config.types import GenerateConfig, RuntimeConfig
    from pypto_serving.serving.engine.async_engine import EngineConfig

    (device,) = task_devices((1,))
    # Use the same chunk budget on both runtimes; HBG prefill admits one row at a time.
    budget = 80
    config = EngineConfig(
        model_id=MODEL,
        model_dir=str(model),
        platform="a2a3",
        device_id=device,
        device_ids=(device,),
        executor_cls="PyptoQwen14BExecutor",
        max_num_running_reqs=BATCH,
        max_num_scheduled_tokens=budget,
        long_prefill_token_threshold=budget,
        enable_prefix_cache=False,
        enable_chunk_prefill=True,
        async_scheduling=True,
        runtime_config=RuntimeConfig(
            chip_runtime=RUNTIMES[runtime],
            page_size=128,
            max_batch_size=BATCH,
            max_seq_len=4096,
            max_new_tokens=OUTPUT,
            max_num_batched_tokens=budget,
            kv_dtype="bfloat16",
            weight_dtype="bfloat16",
            ring_dep_pool=262144,
            ring_task_window=262144,
            ring_heap=[8 << 30, 0, 0, 0] if runtime == "HBG" else 2 << 30,
        ),
    )
    run_serve(config, GenerateConfig(max_new_tokens=OUTPUT), host="127.0.0.1", port=port)


def read_stream(response) -> dict:
    stamps = []
    text = []
    finished = False
    usage = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        now = time.monotonic_ns()
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        chunk = json.loads(payload)
        if "error" in chunk:
            raise RuntimeError(chunk["error"])
        if finished and not chunk["choices"] and usage is None:
            usage = chunk["usage"]
            continue
        if finished or len(chunk["choices"]) != 1:
            raise ValueError("unexpected completion event")
        choice = chunk["choices"][0]
        stamps.append(now)
        text.append(choice["text"])
        if choice["finish_reason"] is not None:
            if choice["finish_reason"] != "length":
                raise ValueError(f"unexpected finish: {choice['finish_reason']}")
            finished = True
    else:
        raise ValueError("missing [DONE]")
    if not usage or usage.get("prompt_tokens") != INPUT or usage.get("completion_tokens") != OUTPUT:
        raise ValueError(f"unexpected usage: {usage}")
    if len(stamps) != OUTPUT or not any(text):
        raise ValueError(f"invalid output stream ({len(stamps)} events)")
    return {"timestamps_ns": stamps, "digest": hashlib.sha256("".join(text).encode()).hexdigest()}


def run_round(port: int, prompts: list[str]) -> dict:
    gate = threading.Barrier(BATCH)

    def request(prompt):
        body = json.dumps(
            dict(model=MODEL, prompt=prompt, temperature=0, ignore_eos=True, max_tokens=OUTPUT, stream=True)
        ).encode()
        req = Request(f"http://127.0.0.1:{port}/v1/completions", body, {"Content-Type": "application/json"})
        gate.wait(timeout=30)
        start = time.monotonic_ns()
        with HTTP.open(req, timeout=600) as response:
            return {"start_ns": start, **read_stream(response)}

    with ThreadPoolExecutor(BATCH) as pool:
        streams = list(pool.map(request, prompts))
    return summarize(streams)


def summarize(streams: list[dict]) -> dict:
    # One common clock: take the median arrival at each position before differencing.
    rows = [s["timestamps_ns"] for s in streams]
    if len(rows) != BATCH or any(len(row) != OUTPUT for row in rows):
        raise ValueError("incomplete cohort")
    arrivals = [median(column) for column in zip(*rows)]
    intervals = [(b - a) / 1e6 for a, b in zip(arrivals, arrivals[1:])][SKIP:]
    elapsed = max(row[-1] for row in rows) - min(s["start_ns"] for s in streams)
    return {
        "streams": streams,
        "tpot_ms": mean(intervals),
        "p99_ms": percentile(intervals, 0.99),
        "output_tok_s": BATCH * OUTPUT * 1e9 / elapsed,
    }


def measure(port, prompts, limit, rounds):
    def checked_round():
        result = run_round(port, prompts)
        for index, stream in enumerate(result["streams"]):
            if stream["digest"] != EXPECTED_SHA256:
                raise ValueError(f"greedy output mismatch at request {index}: {stream['digest']}")
        return result

    checked_round()
    for attempt in range(2):
        for _ in range(ROUNDS):
            rounds.append(checked_round())
        if limit is None:
            return "unrated"
        if mean(r["tpot_ms"] for r in rounds[-ROUNDS:]) <= limit:
            return "recovered" if attempt else "passed"
    return "regressed"


def run_runtime(args, runtime, prompts):
    port = free_port()
    result = {"status": "failed", "limit_ms": args.limits.get(runtime), "rounds": []}
    command = [sys.executable, __file__, "--model", str(args.model), "--serve", runtime, "--port", str(port)]
    try:
        with (args.output_dir / f"{runtime}.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_for_health(process, port, 1800)
                status = measure(port, prompts, result["limit_ms"], result["rounds"])
                # A worker may become unhealthy after its last successful response.
                wait_for_health(process, port, 5)
            finally:
                stop_server(process)
            if process.returncode not in (0, -signal.SIGINT):
                raise RuntimeError(f"shutdown failed: {process.returncode}")
            result["status"] = status
            return status
    finally:
        (args.output_dir / f"{runtime}.json").write_text(json.dumps(result))


def run(args):
    from pypto_serving.model.tokenizer import load_tokenizer

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = load_tokenizer(args.model)
    if len(tokenizer.encode(PROMPT)) != INPUT:
        raise ValueError("unexpected Qwen prompt token count")
    prompts = [PROMPT] * BATCH
    metadata = collect_runtime_metadata(args.model)
    metadata.update(
        serving=safe_revision(ROOT),
        lib=safe_revision(ROOT / "pypto-lib"),
        pypto=safe_revision(os.getenv("PYPTO_SRC")),
        devices=task_devices((1,)),
    )
    (output / "environment.json").write_text(json.dumps(metadata, indent=2))
    statuses = [run_runtime(args, runtime, prompts) for runtime in RUNTIMES]
    return int("regressed" in statuses)


def report(output: Path) -> int:
    lines = [
        f"## Qwen3-14B Program / {BATCH} concurrent requests / {INPUT} in / {OUTPUT} out",
        "Unrated means no TPOT limits are configured. Each row covers up to seven rounds.",
        "",
        "| Runtime | Attempt | Final status | Limit ms | Mean TPOT ms | Mean P99 ms | Output tok/s | Round TPOT ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    failed = False
    for runtime in RUNTIMES:
        path = output / f"{runtime}.json"
        if not path.exists():
            lines.append(f"| {runtime} | - | missing | - | - | - | - | - |")
            failed = True
            continue
        result = json.loads(path.read_text())
        rows = result["rounds"]
        status = result["status"]
        limit = result["limit_ms"] or "-"
        failed |= status not in ("passed", "unrated", "recovered") or len(rows) not in (ROUNDS, 2 * ROUNDS)
        for i in range(0, max(len(rows), 1), ROUNDS):
            attempt = rows[i : i + ROUNDS]
            values = ", ".join(f"{row['tpot_ms']:.3f}" for row in attempt)
            metrics = [
                f"{mean(r[key] for r in attempt):.3f}" if attempt else "-"
                for key in ("tpot_ms", "p99_ms", "output_tok_s")
            ]
            lines.append(
                f"| {runtime} | {1 + i // ROUNDS} | {status} | {limit} | {' | '.join(metrics)} | {values} |"
            )
    markdown = "\n".join(lines) + "\n"
    print(markdown)
    if output.is_dir():
        (output / "report.md").write_text(markdown)
    return int(failed)


def parse_limits(raw):
    limits = json.loads(raw or "{}")
    if not isinstance(limits, dict) or (limits and set(limits) != set(RUNTIMES)):
        raise ValueError("provide both TMR and HBG TPOT limits or neither")
    for value in limits.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("TPOT limits must be positive finite milliseconds")
    return limits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--serve", choices=RUNTIMES)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limits", type=parse_limits, default="")
    args = parser.parse_args()
    if args.report:
        sys.exit(report(args.report))
    if not args.model:
        parser.error("--model is required")
    if args.serve:
        serve(args.model, args.serve, args.port)
    elif args.output_dir:
        sys.exit(run(args))
    else:
        parser.error("--output-dir is required")
