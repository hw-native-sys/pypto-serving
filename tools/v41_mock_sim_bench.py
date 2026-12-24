# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only zero-NPU A/B benchmark & swimlane harness for DeepSeek V4.1 TimedMock.

Runs the real pypto_serving.cli HTTP server + async scheduler + 3-thread worker
with PYPTO_V41_MOCK_SIM=1 (no NPU cards required) and reports end-to-end metrics
alongside simulated NPU utilization and exposed Host gaps.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import httpx


_LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _local_request(url: str, *, method: str = "GET", timeout: float = 5.0) -> int:
    req = urllib.request.Request(url, method=method)
    with _LOCAL_HTTP.open(req, timeout=timeout) as resp:
        return int(resp.status)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(len(s) * q)))
    return s[idx]


def _make_prompts(num_requests: int, prompt_tokens: int) -> list[str]:
    # ~1 token per space-separated short word; unique prefix per request avoids accidental prefix hit
    filler = " alpha beta gamma delta epsilon zeta eta theta"
    reps = max(4, prompt_tokens // 8)
    base = filler * reps
    return [f"req_{i:04d} unique_seed_{i * 9973} " + base for i in range(num_requests)]


async def _drive_http(
    url: str,
    model: str,
    prompts: list[str],
    concurrency: int,
    max_tokens: int,
    dp_size: int,
) -> dict[str, object]:
    sem = asyncio.Semaphore(concurrency)
    ttfts: list[float] = []
    chunk_gaps: list[float] = []
    tok_interactivities: list[float] = []
    e2es: list[float] = []
    total_out = 0
    total_in = 0
    errors: list[str] = []

    async def _one(client: httpx.AsyncClient, idx: int, prompt: str) -> None:
        nonlocal total_out, total_in
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        async with sem:
            t0 = time.perf_counter()
            t_first: float | None = None
            t_prev: float | None = None
            out_chunks = 0
            req_out = 0
            req_in = 0
            try:
                async with client.stream("POST", f"{url}/v1/completions", json=payload) as resp:
                    if resp.status_code != 200:
                        errors.append(f"req{idx}: HTTP {resp.status_code}")
                        return
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        body = line[5:].strip()
                        if body == "[DONE]":
                            break
                        data = json.loads(body)
                        if data.get("error"):
                            errors.append(f"req{idx}: stream error {data['error']}")
                            return
                        now = time.perf_counter()
                        choices = data.get("choices") or []
                        if choices and choices[0].get("text"):
                            if t_prev is None:
                                t_first = now
                                ttfts.append((now - t0) * 1000.0)
                            else:
                                chunk_gaps.append((now - t_prev) * 1000.0)
                            t_prev = now
                            out_chunks += 1
                        usage = data.get("usage")
                        if usage:
                            req_in = int(usage.get("prompt_tokens", 0))
                            req_out = int(usage.get("completion_tokens", 0))
                t_end = time.perf_counter()
                e2es.append((t_end - t0) * 1000.0)
                if req_out == 0 and out_chunks > 0:
                    req_out = out_chunks
                total_in += req_in
                total_out += req_out
                if t_first is not None and t_prev is not None and t_prev > t_first and req_out > 1:
                    tok_interactivities.append((req_out - 1) / (t_prev - t_first))
            except Exception as exc:
                errors.append(f"req{idx}: {exc}")

    t_wall0 = time.perf_counter()
    limits = httpx.Limits(max_connections=max(64, concurrency * 2), max_keepalive_connections=max(64, concurrency * 2))
    async with httpx.AsyncClient(timeout=600.0, limits=limits, trust_env=False) as client:
        await asyncio.gather(*(_one(client, i, p) for i, p in enumerate(prompts)))
    wall_s = time.perf_counter() - t_wall0
    return {
        "requests": len(prompts),
        "concurrency": concurrency,
        "errors": len(errors),
        "wall_s": round(wall_s, 3),
        "prompt_tokens": total_in,
        "completion_tokens": total_out,
        "output_tok_s": round(total_out / wall_s, 1) if wall_s > 0 else 0.0,
        "output_tok_s_per_chip": round((total_out / wall_s) / float(dp_size), 2) if wall_s > 0 else 0.0,
        "ttft_p50_ms": round(_pct(ttfts, 0.50), 2),
        "ttft_p90_ms": round(_pct(ttfts, 0.90), 2),
        "chunk_gap_p50_ms": round(_pct(chunk_gaps, 0.50), 2),
        "chunk_gap_p90_ms": round(_pct(chunk_gaps, 0.90), 2),
        "interactivity_p50": round(_pct(tok_interactivities, 0.50), 2),
        "interactivity_p90": round(_pct(tok_interactivities, 0.10), 2),
        "e2e_p50_ms": round(_pct(e2es, 0.50), 2),
        "e2e_p90_ms": round(_pct(e2es, 0.90), 2),
    }


def _run_case(
    *,
    label: str,
    model_dir: str,
    out_dir: Path,
    extra_env: dict[str, str],
    time_scale: float,
    dp_size: int,
    num_requests: int,
    concurrency: int,
    prompt_tokens: int,
    max_tokens: int,
    profile: bool,
) -> dict[str, object]:
    port = _free_port()
    case_dir = out_dir / label
    case_dir.mkdir(parents=True, exist_ok=True)
    stats_path = case_dir / "mock_stats.json"
    srv_log = case_dir / "server.log"

    env = dict(os.environ)
    env["PYPTO_V41_MOCK_SIM"] = "1"
    env["PYPTO_V41_MOCK_TIME_SCALE"] = str(time_scale)
    env["PYPTO_V41_MOCK_STATS_OUT"] = str(stats_path)
    env.update(extra_env)

    devices = ",".join(str(i) for i in range(dp_size))
    cmd = [
        sys.executable, "-m", "pypto_serving.cli",
        "--model", model_dir,
        "--served-model-name", "dsv41",
        "--platform", "a5",
        "--backend", "npu",
        "--devices", devices,
        "--tp", "1", "--dp", str(dp_size), "--ep", str(dp_size),
        "--block-size", "128",
        "--max-model-len", "131072",
        "--max-num-seqs", "16",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens", "4096",
        "--long-prefill-token-threshold", "4096",
        "--speculative-config", '{"method":"dspark","num_speculative_tokens":3}',
        "--enable-prefix-caching",
        "--async-scheduling",
        "--bounded-decoder-replay",
        "--generate-config", '{"temperature":0}',
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if profile:
        cmd.extend(["--profile", "--profile-level", "verbose", "--profile-output", str(case_dir)])

    t0 = time.perf_counter()
    with open(srv_log, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(120):
            if proc.poll() is not None:
                tail = srv_log.read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"Mock server exited early for {label}:\n{tail}")
            try:
                if _local_request(f"http://127.0.0.1:{port}/health", timeout=1.0) == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError(f"Mock server health timeout for {label}")
        boot_s = round(time.perf_counter() - t0, 2)

        # Short warmup so initial JIT/Python/HTTP pools are hot
        warm_prompts = _make_prompts(8, min(512, prompt_tokens))
        asyncio.run(_drive_http(f"http://127.0.0.1:{port}", "dsv41", warm_prompts, 8, 8, dp_size))

        if profile:
            _local_request(f"http://127.0.0.1:{port}/start_profile", method="POST", timeout=30.0)
        prompts = _make_prompts(num_requests, prompt_tokens)
        try:
            metrics = asyncio.run(
                _drive_http(f"http://127.0.0.1:{port}", "dsv41", prompts, concurrency, max_tokens, dp_size)
            )
        finally:
            if profile:
                try:
                    _local_request(f"http://127.0.0.1:{port}/stop_profile", method="POST", timeout=30.0)
                except Exception:
                    pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    mock_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    result = {
        "label": label,
        "boot_s": boot_s,
        "time_scale": time_scale,
        "metrics": metrics,
        "mock_stats": mock_stats,
        "trace_json": str(case_dir / "trace.json") if (case_dir / "trace.json").exists() else None,
    }
    (case_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-NPU V4.1 TimedMock A/B simulator")
    parser.add_argument("--model", required=True, help="Path to V4.1 model directory (reads config+tokenizer only)")
    parser.add_argument("--out-dir", default="", help="Output directory (defaults to a temp dir)")
    parser.add_argument("--time-scale", type=float, default=1.0, help="Device sleep scale (1.0 = real-time)")
    parser.add_argument("--dp", type=int, choices=(4, 8), default=8, help="Simulated DP/EP size (4 or 8)")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--profile", action="store_true", help="Emit Perfetto trace.json per case")
    parser.add_argument(
        "--suite",
        choices=("single", "ab_decode_bucket", "ab_lm_head_tp"),
        default="single",
    )
    args = parser.parse_args(argv)

    if args.time_scale != 1.0:
        print(
            f"[warn] time_scale={args.time_scale} != 1.0: real CPU host work does not scale with "
            "time_scale; use --time-scale 1.0 for host-vs-device overlap or gap analysis.",
            flush=True,
        )

    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="v41_mock_sim_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "single":
        cases = [("default", {})]
    elif args.suite == "ab_decode_bucket":
        cases = [
            ("decode_bkt_0", {"PYPTO_V41_DECODE_BUCKETING": "0"}),
            ("decode_bkt_all", {"PYPTO_V41_DECODE_BUCKETING": "all"}),
        ]
    else:
        cases = [
            ("lm_head_tp_dp", {"PYPTO_DSV41_LM_HEAD_TP": str(args.dp)}),
            ("lm_head_tp_1", {"PYPTO_DSV41_LM_HEAD_TP": "1"}),
        ]

    results = []
    for label, env in cases:
        res = _run_case(
            label=label,
            model_dir=args.model,
            out_dir=out_dir,
            extra_env=env,
            time_scale=args.time_scale,
            dp_size=args.dp,
            num_requests=args.requests,
            concurrency=args.concurrency,
            prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens,
            profile=args.profile,
        )
        results.append(res)
        m = res["metrics"]
        s = res["mock_stats"]
        print(
            f"[{label:20s}] boot={res['boot_s']:4.1f}s err={m['errors']} "
            f"wall={m['wall_s']:5.2f}s {m['output_tok_s_per_chip']:6.2f} tok/s/chip | "
            f"TTFT p50/p90={m['ttft_p50_ms']:6.1f}/{m['ttft_p90_ms']:6.1f}ms | "
            f"Int p50/p90={m['interactivity_p50']:5.1f}/{m['interactivity_p90']:5.1f} tok/s | "
            f"chunk_gap p50/p90={m['chunk_gap_p50_ms']:5.2f}/{m['chunk_gap_p90_ms']:5.2f}ms | "
            f"NPU_util={s.get('sim_npu_util_pct', 0):5.1f}% "
            f"pf_gap_p50={s.get('prefill_gap_p50_ms', 0):5.2f}ms "
            f"dc_gap_p50={s.get('decode_gap_p50_ms', 0):4.2f}ms"
        )
    print(f"Outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
