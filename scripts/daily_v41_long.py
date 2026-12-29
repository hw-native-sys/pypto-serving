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
import sys
import time

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from _daily_perf_common import (  # noqa: E402
    ROOT,
    collect_runtime_metadata,
    percentile,
    safe_revision,
    task_devices,
)

# Prompt tokens, client concurrency, request count, measurement window (seconds).
# The 1M prompt reserves one 128-token block inside max_model_len=1,048,576 so
# 32 generated tokens plus DSpark K3 depth-2 lookahead never hit position_limit.
MAX_MODEL_LEN = 1048576
LONG_PROMPT_TOKENS = MAX_MODEL_LEN - 128  # 1,048,448
PREFILL_CHUNK = 4096
CASES = (
    (8000, 24, 96, 5 * 60),
    (131072, 24, 96, 45 * 60),
    (LONG_PROMPT_TOKENS, 1, 1, 15 * 60),
)
OUTPUT = 32
SPECULATIVE_TOKENS = 3
SUPPORTED_HASH_ID_SCOPES = frozenset({"local", "global"})
COUNTER_KEYS = (
    "draft_tokens",
    "accepted_tokens",
    "prefix_cache_queries",
    "prefix_cache_query_tokens",
    "prefix_cache_hits",
)


def load_agent_inputs(path: Path) -> tuple[dict[int, list[array]], dict[str, object]]:
    """Build deterministic AgentX token-ID batches respecting each trace's hash_id_scope."""
    targets = {length: planned for length, _, planned, _ in CASES[:2]}
    batches: dict[int, list[array]] = {length: [] for length in targets}
    scopes_seen: set[str] = set()
    first_blocks: dict[int, list[bytes]] = {length: [] for length in targets}

    with path.open(encoding="utf-8") as traces:
        for line in traces:
            if not line.strip():
                continue
            session = json.loads(line)
            block = session["block_size"]
            scope = session.get("hash_id_scope", "local")
            if scope not in SUPPORTED_HASH_ID_SCOPES:
                raise ValueError(f"unsupported AgentX hash_id_scope: {scope!r}")
            for length, prompts in batches.items():
                if len(prompts) == targets[length]:
                    continue
                blocks = (length + block - 1) // block
                turn = next(
                    (
                        r
                        for r in session["requests"]
                        if isinstance(r.get("in"), int)
                        and r["in"] >= length
                        and len(r.get("hash_ids") or ()) >= blocks
                    ),
                    None,
                )
                if turn is None:
                    continue
                scopes_seen.add(scope)
                ids = array("I")
                for key in turn["hash_ids"][:blocks]:
                    seed_parts = [0, "global", key] if scope == "global" else [0, session["id"], key]
                    seed = json.dumps(seed_parts).encode()
                    raw = hashlib.shake_256(seed).digest(2 * block)
                    ids.extend(1000 + value for value in struct.unpack(f"<{block}H", raw))
                prompt_ids = ids[:length]
                prompts.append(prompt_ids)
                first_blocks[length].append(prompt_ids[:block].tobytes())
            if all(len(prompts) == targets[length] for length, prompts in batches.items()):
                sorted_scopes = sorted(scopes_seen)
                if sorted_scopes == ["local"]:
                    assumption = (
                        "cold-prefix across sessions "
                        "(one turn per session, hash_id_scope=local isolates hashes per session)"
                    )
                elif sorted_scopes == ["global"]:
                    assumption = (
                        "shared-prefix replay within global hash scope "
                        "(one turn per session, identical leading hash_ids produce identical tokens)"
                    )
                else:
                    assumption = f"mixed trace scopes ({', '.join(sorted_scopes)}) with one turn per session"
                prefix_meta: dict[str, object] = {
                    "selection": "first_eligible_turn_per_session",
                    "hash_id_scopes": sorted_scopes,
                    "assumption": assumption,
                    "unique_first_block_counts": {
                        str(length): len(set(blocks_seen)) for length, blocks_seen in first_blocks.items()
                    },
                }
                return batches, prefix_meta
    raise ValueError("AgentX fixture needs 96 eligible traces for each input length")


def agent_inputs(path: Path) -> dict[int, list[array]]:
    batches, _ = load_agent_inputs(path)
    return batches


def long_prompt(path: Path, tokenizer) -> array:
    doc = json.loads(path.read_text(encoding="utf-8"))
    prefix = tokenizer.encode("Read the following document and answer the question.\n")
    choices = "\n".join(f"{c}. {v}" for c, v in zip("ABCD", doc["choices"], strict=True))
    suffix = tokenizer.encode(f"\n{doc['question']}\n{choices}")
    budget = CASES[-1][0] - len(prefix) - len(suffix)
    context = tokenizer.encode(doc["context"])
    if not 0 < budget <= len(context):
        raise ValueError("LongBench v2 document cannot fill the model context")
    return array("I", prefix + context[:budget] + suffix)


def install_flush_tracker(core) -> None:
    """Wrap core._flush_pending_frees so drain_core observes in-flight cleanup replies."""
    flush = getattr(core, "_flush_pending_frees", None)
    if flush is None or getattr(flush, "_daily_v41_tracked", False):
        return
    if not hasattr(core, "_pending_flush_in_flight"):
        core._pending_flush_in_flight = 0

    async def tracked_flush(*args, **kwargs):
        core._pending_flush_in_flight += 1
        try:
            return await flush(*args, **kwargs)
        finally:
            core._pending_flush_in_flight -= 1

    tracked_flush._daily_v41_tracked = True
    core._flush_pending_frees = tracked_flush


def _core_busy_reasons(core) -> list[str]:
    reasons: list[str] = []
    if getattr(core, "_pending_flush_in_flight", 0):
        reasons.append("worker_release_flush_in_flight")
    if getattr(core, "_batch_queue", ()):
        reasons.append("in_flight_steps")
    if getattr(core, "_pending_free_ids", ()):
        reasons.append("pending_free_ids")
    if getattr(core, "_worker_free_ids_by_step", None):
        reasons.append("unacknowledged_worker_frees")
    if getattr(core, "_worker_known_req_ids", None):
        reasons.append("worker_known_req_ids")
    if getattr(core, "_discard_result_step_ids", None):
        reasons.append("discard_result_step_ids")
    contexts = getattr(core, "_request_contexts", None)
    if contexts:
        reasons.append("active_request_contexts")
    scheduler = getattr(core, "scheduler", None)
    if scheduler is not None and callable(getattr(scheduler, "has_work", None)) and scheduler.has_work():
        reasons.append("scheduler_has_work")
    manager = getattr(core, "kv_cache_manager", None)
    if manager is not None:
        if any(pool.request_blocks for pool in getattr(manager, "_group_pools", {}).values()):
            reasons.append("live_group_pool_blocks")
        checkpoints = getattr(manager, "_group_checkpoints", None)
        if checkpoints is not None and getattr(checkpoints, "owners", None):
            reasons.append("live_checkpoint_owners")
    return reasons


async def drain_core(core, *, timeout: float = 300.0, poll_interval: float = 0.01) -> None:
    """Wait until all prior device steps and worker release acknowledgements complete."""
    deadline = time.perf_counter() + timeout
    while True:
        fatal = getattr(core, "_executor_fatal_error", None)
        if fatal is not None:
            raise RuntimeError(f"executor fatal error while draining: {fatal}")
        if getattr(core, "_worker_cleanup_fatal", False):
            raise RuntimeError("worker cleanup fatal error while draining")
        reasons = _core_busy_reasons(core)
        if not reasons:
            return
        if time.perf_counter() >= deadline:
            raise TimeoutError(f"timed out draining engine core after {timeout:g}s: {', '.join(reasons)}")
        await asyncio.sleep(poll_interval)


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
            tpot_ms = (last - first) * 1000 / (OUTPUT - 1) if OUTPUT > 1 else None
            rows.append(dict(index=index, ttft_ms=(first - begin) * 1000, tpot_ms=tpot_ms))

    tasks = [asyncio.create_task(client()) for _ in range(concurrency)]
    try:
        done, _ = await asyncio.wait(tasks, timeout=seconds, return_when=asyncio.FIRST_EXCEPTION)
        elapsed = max(min(time.perf_counter(), deadline) - started, 1e-9)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    metrics = dict(completed=len(rows), unfinished=len(prompts) - len(rows), output_tok_s=observed / elapsed)
    metrics.update(elapsed_s=elapsed, budget_s=seconds)
    for metric in ("ttft_ms", "tpot_ms"):
        values = [r[metric] for r in rows if r[metric] is not None]
        metrics[metric] = [percentile(values, q) for q in (0.5, 0.9)] if values else [None, None]
    return metrics, rows


def clear_prefix(core) -> None:
    manager = core.kv_cache_manager
    for pool in manager._group_pools.values():
        if pool.request_blocks:
            raise RuntimeError("prefix reset attempted with live requests")
        pool.hash_to_block.clear()
        for block in pool.blocks:
            block.block_hash = None
    checkpoints = getattr(manager, "_group_checkpoints", None)
    if checkpoints is not None:
        if getattr(checkpoints, "owners", None):
            raise RuntimeError("prefix reset attempted with live checkpoint owners")
        for attr in ("checkpoints", "pages", "owners", "histories", "orphans"):
            mapping = getattr(checkpoints, attr, None)
            if mapping is not None:
                mapping.clear()
        if hasattr(checkpoints, "history_changed"):
            checkpoints.history_changed = False


def _counter_deltas(before: dict[str, int], after: dict[str, int]) -> dict[str, int | float | None]:
    deltas: dict[str, int | float | None] = {
        key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in COUNTER_KEYS
    }
    draft = int(deltas["draft_tokens"] or 0)
    accepted = int(deltas["accepted_tokens"] or 0)
    deltas["acceptance_rate"] = accepted / draft if draft > 0 else None
    queries = int(deltas["prefix_cache_queries"] or 0)
    hits = int(deltas["prefix_cache_hits"] or 0)
    deltas["prefix_cache_hit_rate"] = hits / queries if queries > 0 else None
    return deltas


def render_report_header(manifest: dict[str, object]) -> str:
    revs = manifest["revisions"]
    pkgs = manifest["package_versions"]
    pkg_line = ", ".join(f"{name}={pkgs[name]}" for name in ("torch", "pypto", "simpler", "ptoas"))
    prepacked = manifest.get("prepacked_weights") or "none (streaming checkpoint)"
    prefix_info = manifest["prefix_sharing"]
    cann_info = manifest.get("cann_version_info")
    cann_summary = cann_info.splitlines()[0] if isinstance(cann_info, str) and cann_info else manifest["cann_root"]
    lines = [
        "## Daily V4.1 A5 Performance",
        "",
        f"- **Config**: TP1/DP8/EP8, `max-num-seqs=12` (96 slots), `max-model-len={MAX_MODEL_LEN}`, "
        f"chunk={PREFILL_CHUNK}, DSpark K{SPECULATIVE_TOKENS}, `output_tokens={OUTPUT}`, prefix caching enabled.",
        f"- **Revisions**: serving=`{revs['serving']}`, pypto-lib=`{revs['lib']}`, "
        f"pypto=`{revs['pypto']}`, simpler=`{revs['simpler']}`.",
        f"- **Environment**: {pkg_line}; CANN=`{cann_summary}`; prepacked=`{prepacked}`.",
        f"- **AgentX Prefix Assumption**: {prefix_info['assumption']}.",
        "",
        "| Input | Clients | Done | Unfinished | Elapsed / limit (s) | Output tok/s | "
        "TTFT ms P50/P90 | TPOT ms P50/P90 | Accept (%) | Prefix Hit (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    return "\n".join(lines) + "\n"


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{100.0 * value:.2f}"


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
    effective_prepacked = os.environ.get("PYPTO_V41_PREPACKED_WEIGHTS") or None

    tokenizer = load_tokenizer(args.model)
    batches, prefix_meta = load_agent_inputs(args.agentx)
    batches[CASES[-1][0]] = [long_prompt(args.longbench, tokenizer)]
    argv = [
        "--model",
        str(args.model),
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
        str(MAX_MODEL_LEN),
        "--max-num-batched-tokens",
        str(PREFILL_CHUNK),
        "--long-prefill-token-threshold",
        str(PREFILL_CHUNK),
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--speculative-config",
        json.dumps({"method": "dspark", "num_speculative_tokens": SPECULATIVE_TOKENS}, separators=(",", ":")),
    ]
    pypto_src = os.environ.get("PYPTO_SRC")
    simpler_dir = (Path(pypto_src) / "runtime") if pypto_src else None
    runtime_meta = collect_runtime_metadata(Path(args.model), prepacked_weights=effective_prepacked)
    manifest: dict[str, object] = {
        "python": runtime_meta["python_version"],
        **runtime_meta,
        "revisions": {
            "serving": safe_revision(ROOT),
            "lib": safe_revision(ROOT / "pypto-lib"),
            "pypto": safe_revision(pypto_src),
            "simpler": safe_revision(simpler_dir),
        },
        "engine_args": argv,
        "cases": CASES,
        "output_tokens": OUTPUT,
        "prefix_sharing": prefix_meta,
        "input_sha256": {
            length: [hashlib.sha256(ids).hexdigest() for ids in prompts]
            for length, prompts in batches.items()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    config = build_serving_engine_config(build_parser().parse_args(argv))
    engine = AsyncLLMEngine(config=config, tokenizer=tokenizer)
    generate = GenerateConfig(max_new_tokens=OUTPUT, temperature=0, ignore_eos=True, stream=True)
    report = output / "report.md"
    successful = True
    try:
        await engine.start()
        core = engine.single_core()
        install_flush_tracker(core)
        warmup, _ = await measure(core, batches[CASES[0][0]][:1], 1, 900, generate)
        await drain_core(core)
        if not warmup["completed"]:
            raise RuntimeError("warmup timed out")
        # Write the report header only after startup and warmup succeed so early
        # startup failures fall back cleanly in the workflow Step Summary.
        report.write_text(render_report_header(manifest), encoding="utf-8")
        for length, concurrency, planned, seconds in CASES:
            await drain_core(core)
            clear_prefix(core)
            before = engine.metrics.snapshot()["replicas"][0]["counters"]
            metrics, rows = await measure(core, batches[length], concurrency, seconds, generate)
            await drain_core(core)
            after = engine.metrics.snapshot()["replicas"][0]["counters"]
            metrics.update(_counter_deltas(before, after))
            (output / f"{length}.json").write_text(
                json.dumps({"planned": planned, **metrics, "requests": rows}, indent=2) + "\n",
                encoding="utf-8",
            )
            pairs = [
                " / ".join("-" if v is None else f"{v:.2f}" for v in metrics[m])
                for m in ("ttft_ms", "tpot_ms")
            ]
            with report.open("a", encoding="utf-8") as f:
                print(
                    f"| {length} | {concurrency} | {len(rows)} | {planned - len(rows)} | "
                    f"{metrics['elapsed_s']:.2f} / {seconds} | "
                    f"{metrics['output_tok_s']:.2f} | {pairs[0]} | {pairs[1]} | "
                    f"{_fmt_pct(metrics['acceptance_rate'])} | {_fmt_pct(metrics['prefix_cache_hit_rate'])} |",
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
