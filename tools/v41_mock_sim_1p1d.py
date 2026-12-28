# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Zero-NPU 1P1D (Prefill + Decode + Router) simulator & AgentX A/B runner.

Launches the real pypto_serving Prefill node, Decode node, and Router on
127.0.0.1 with PYPTO_V41_MOCK_SIM=1 (no NPU cards required), verifies end-to-end
1P1D streaming handoff, and optionally drives real `aiperf` AgentX benchmarks
across concurrencies (e.g. c64, c128, c256, c512) for legacy vs current A/B.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


_LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_ports(count: int) -> list[int]:
    sockets = []
    ports = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            ports.append(int(s.getsockname()[1]))
            sockets.append(s)
    finally:
        for s in sockets:
            s.close()
    return ports


def _http_get_status(url: str, timeout: float = 2.0) -> int:
    req = urllib.request.Request(url, method="GET")
    with _LOCAL_HTTP.open(req, timeout=timeout) as resp:
        return int(resp.status)


def _smoke_chat(router_url: str, model_name: str) -> tuple[float, int, str]:
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": "Write a short greeting about simulation testing."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{router_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    chunks = 0
    saw_done = False
    text_parts: list[str] = []
    with _LOCAL_HTTP.open(req, timeout=60.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"1P1D smoke HTTP {resp.status}")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            data = json.loads(body)
            if data.get("error"):
                raise RuntimeError(f"1P1D smoke stream error: {data['error']}")
            choices = data.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    text_parts.append(txt)
                    chunks += 1
    full_text = "".join(text_parts)
    if not saw_done or chunks == 0 or not full_text:
        raise RuntimeError(f"1P1D smoke incomplete stream (done={saw_done}, chunks={chunks})")
    return (time.perf_counter() - t0) * 1000.0, chunks, full_text


def _wait_ready(name: str, proc: subprocess.Popen, url: str, log_path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-3000:]
            raise RuntimeError(f"{name} exited early (rc={proc.returncode}):\n{tail}")
        try:
            if _http_get_status(url, timeout=1.5) == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
    raise TimeoutError(f"{name} health timeout ({url}):\n{tail}")


def _stop_proc(proc: subprocess.Popen | None, timeout_s: float = 15.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _parse_aiperf_json(
    path: Path,
    *,
    total_chips: int,
    target_duration_s: int = 0,
) -> dict[str, object]:
    d = json.loads(path.read_text(encoding="utf-8"))

    def g(key: str, stat: str = "p50") -> float:
        v = d.get(key)
        if isinstance(v, dict):
            return float(v.get(stat) or 0.0)
        return float(v or 0.0)

    itl_p50 = g("inter_token_latency", "p50")
    itl_p90 = g("inter_token_latency", "p90")
    out_tps = g("output_token_throughput", "avg")
    out_tok_sum = g("output_sequence_length", "sum")
    steady_tps = (
        (out_tok_sum / float(target_duration_s))
        if (target_duration_s > 0 and out_tok_sum > 0)
        else out_tps
    )
    return {
        "requests": int(g("request_count", "avg")),
        "errors": int(g("error_request_count", "avg")),
        "duration_s": round(g("benchmark_duration", "avg"), 1),
        "out_tok_s": round(out_tps, 1),
        "out_tok_s_per_chip": round(out_tps / float(total_chips), 2),
        "steady_out_tok_s_per_chip": round(steady_tps / float(total_chips), 2),
        "ttft_p50_ms": round(g("time_to_first_token", "p50"), 1),
        "ttft_p90_ms": round(g("time_to_first_token", "p90"), 1),
        "itl_p50_ms": round(itl_p50, 2),
        "itl_p90_ms": round(itl_p90, 2),
        "interactivity_p50": round(1000.0 / itl_p50, 1) if itl_p50 > 0 else 0.0,
        "interactivity_p90": round(1000.0 / itl_p90, 1) if itl_p90 > 0 else 0.0,
        "e2e_p50_s": round(g("request_latency", "p50") / 1000.0, 2),
        "e2e_p90_s": round(g("request_latency", "p90") / 1000.0, 2),
    }


def _run_cluster(
    *,
    label: str,
    model_dir: str,
    out_dir: Path,
    time_scale: float,
    dp_size: int,
    max_num_seqs_prefill: int,
    max_num_seqs_decode: int,
    concurrencies: list[int],
    duration_s: int,
    aiperf_bin: str,
    dataset_dir: str,
    smoke_only: bool,
    decode_concurrency: int | None,
    spec_k: int = 3,
    lm_head_tp: int = 1,
    chunk_size: int = 4096,
    decode_bucketing: str = "",
    mock_config: str = "",
    trust_remote_code: bool = False,
) -> dict[str, object]:
    mode_dir = out_dir / label
    mode_dir.mkdir(parents=True, exist_ok=True)
    router_port, pf_port, pf_ctrl, dc_port, dc_ctrl = _free_ports(5)
    total_chips = 2 * dp_size

    pd_opts: dict[str, object] = {
        "provider": "fabric_v2",
        "policy": "round_robin",
        "capacity": 1024,
        "handoff_timeout": 300.0,
        "request_timeout": 3600.0,
        "prefill_waiting_window": 16,
    }
    if decode_concurrency is not None:
        pd_opts["decode_concurrency"] = decode_concurrency

    pd_cfg = {
        "replicas": [
            {
                "name": "prefill-mock",
                "host": "127.0.0.1",
                "port": pf_port,
                "control_port": pf_ctrl,
                "role": "prefill",
            },
            {
                "name": "decode-mock",
                "host": "127.0.0.1",
                "port": dc_port,
                "control_port": dc_ctrl,
                "role": "decode",
            },
        ],
        "pd": pd_opts,
        "observability": {
            "enabled": True,
            "root": str(mode_dir / "pd_obs"),
        },
    }
    pd_cfg_path = mode_dir / "pd-mock.json"
    pd_cfg_path.write_text(json.dumps(pd_cfg, indent=2), encoding="utf-8")

    base_env = {
        k: v for k, v in os.environ.items()
        if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")
    }
    base_env["PYPTO_V41_MOCK_SIM"] = "1"
    base_env["PYPTO_V41_MOCK_TIME_SCALE"] = str(time_scale)
    if mock_config:
        base_env["PYPTO_V41_MOCK_CONFIG"] = mock_config
    if decode_bucketing:
        base_env["PYPTO_V41_DECODE_BUCKETING"] = decode_bucketing

    devices = ",".join(str(i) for i in range(dp_size))
    common_cli = [
        sys.executable, "-m", "pypto_serving.cli",
        "--model", model_dir,
        "--served-model-name", "dsv41",
        "--platform", "a5",
        "--backend", "npu",
        "--devices", devices,
        "--tp", "1", "--dp", str(dp_size), "--ep", str(dp_size),
        "--lm-head-tp", str(lm_head_tp),
        "--block-size", "128",
        "--max-model-len", "1048576",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens", str(chunk_size),
        "--long-prefill-token-threshold", str(chunk_size),
        "--enable-prefix-caching",
        "--bounded-decoder-replay",
        "--generate-config", '{"temperature":0}',
        "--pd-config", str(pd_cfg_path),
        "--host", "127.0.0.1",
    ]
    if spec_k > 0:
        common_cli.extend([
            "--speculative-config", json.dumps({"method": "dspark", "num_speculative_tokens": spec_k}),
            "--async-scheduling",
        ])

    dc_env = dict(base_env)
    dc_stats = mode_dir / "decode_mock_stats.json"
    dc_env["PYPTO_V41_MOCK_STATS_OUT"] = str(dc_stats)

    pf_env = dict(base_env)
    pf_stats = mode_dir / "prefill_mock_stats.json"
    pf_env["PYPTO_V41_MOCK_STATS_OUT"] = str(pf_stats)

    dc_log = mode_dir / "decode.log"
    pf_log = mode_dir / "prefill.log"
    rt_log = mode_dir / "router.log"

    dc_proc = pf_proc = rt_proc = None
    results: dict[str, object] = {"label": label, "time_scale": time_scale, "total_chips": total_chips, "runs": {}}
    try:
        t0 = time.perf_counter()
        with open(dc_log, "w", encoding="utf-8") as f:
            dc_proc = subprocess.Popen(
                [*common_cli, "--pd-role", "decode", "--max-num-seqs", str(max_num_seqs_decode),
                 "--port", str(dc_port)],
                env=dc_env, stdout=f, stderr=subprocess.STDOUT,
            )
        with open(pf_log, "w", encoding="utf-8") as f:
            pf_proc = subprocess.Popen(
                [*common_cli, "--pd-role", "prefill", "--max-num-seqs", str(max_num_seqs_prefill),
                 "--port", str(pf_port)],
                env=pf_env, stdout=f, stderr=subprocess.STDOUT,
            )
        _wait_ready("decode", dc_proc, f"http://127.0.0.1:{dc_port}/health", dc_log)
        _wait_ready("prefill", pf_proc, f"http://127.0.0.1:{pf_port}/health", pf_log)

        with open(rt_log, "w", encoding="utf-8") as f:
            rt_proc = subprocess.Popen(
                [sys.executable, "-m", "pypto_serving.router.app",
                 "--replicas", str(pd_cfg_path), "--host", "127.0.0.1", "--port", str(router_port)],
                env=base_env, stdout=f, stderr=subprocess.STDOUT,
            )
        _wait_ready("router", rt_proc, f"http://127.0.0.1:{router_port}/health", rt_log)
        boot_s = round(time.perf_counter() - t0, 2)
        results["boot_s"] = boot_s

        smoke_ms, smoke_chunks, _ = _smoke_chat(f"http://127.0.0.1:{router_port}", "dsv41")
        results["smoke"] = {"e2e_ms": round(smoke_ms, 1), "chunks": smoke_chunks}
        print(
            f"[{label:8s}] 1P1D cluster ready in {boot_s:.1f}s | smoke ok ({smoke_chunks} chunks, {smoke_ms:.1f}ms)",
            flush=True,
        )

        if not smoke_only:
            for conc in concurrencies:
                run_dir = mode_dir / f"agentx_c{conc}"
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    aiperf_bin, "profile",
                    "--scenario", "inferencex-agentx-mvp",
                    "--url", f"http://127.0.0.1:{router_port}",
                    "--model", "dsv41",
                    "--tokenizer", model_dir,
                    "--endpoint-type", "chat",
                    "--hf-weka-dataset", dataset_dir,
                    "--unsafe-override",
                    "--concurrency", str(conc),
                    "--use-server-token-count",
                    "--streaming",
                    "--extra-inputs", "ignore_eos:true",
                    "--cache-bust", "first_turn_prefix",
                    "--benchmark-duration", str(duration_s),
                    "--random-seed", "42",
                    "--artifact-dir", str(run_dir),
                    "--ui", "simple",
                ]
                if trust_remote_code:
                    cmd.append("--tokenizer-trust-remote-code")
                ai_env = {
                    k: v for k, v in os.environ.items()
                    if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "pythonpath")
                }
                ai_log = run_dir / "aiperf.log"
                print(f"[{label:8s}] Running AgentX c{conc} ({duration_s}s)...", flush=True)
                with open(ai_log, "w", encoding="utf-8") as f:
                    proc = subprocess.run(cmd, env=ai_env, stdout=f, stderr=subprocess.STDOUT, check=False)
                export_json = run_dir / "profile_export_aiperf.json"
                if proc.returncode != 0 or not export_json.exists():
                    tail = ai_log.read_text(encoding="utf-8", errors="ignore")[-2000:]
                    raise RuntimeError(f"aiperf c{conc} failed (rc={proc.returncode}):\n{tail}")
                m = _parse_aiperf_json(
                    export_json, total_chips=total_chips, target_duration_s=duration_s,
                )
                results["runs"][f"c{conc}"] = m
                print(
                    f"[{label:8s} c{conc:3d}] req={m['requests']:4d} err={m['errors']:2d} | "
                    f"tok/s={m['out_tok_s']:6.1f} ({m['out_tok_s_per_chip']:6.2f}/chip, "
                    f"steady={m['steady_out_tok_s_per_chip']:6.2f}/chip) | "
                    f"TTFT p50/p90={m['ttft_p50_ms']:7.1f}/{m['ttft_p90_ms']:7.1f}ms | "
                    f"Int p50/p90={m['interactivity_p50']:5.1f}/{m['interactivity_p90']:5.1f} tok/s | "
                    f"E2E p50/p90={m['e2e_p50_s']:5.2f}/{m['e2e_p90_s']:5.2f}s",
                    flush=True,
                )
    finally:
        # Stop order: Router -> Prefill -> Decode
        _stop_proc(rt_proc)
        _stop_proc(pf_proc)
        _stop_proc(dc_proc)

    if pf_stats.exists():
        results["prefill_mock_stats"] = json.loads(pf_stats.read_text(encoding="utf-8"))
    if dc_stats.exists():
        results["decode_mock_stats"] = json.loads(dc_stats.read_text(encoding="utf-8"))
    (mode_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-NPU 1P1D AgentX simulator & what-if runner")
    parser.add_argument("--model", required=True, help="V4.1 model directory (reads config+tokenizer only)")
    parser.add_argument("--out-dir", default="", help="Output directory")
    parser.add_argument("--label", default="default", help="Run label")
    parser.add_argument("--mock-config", default="", help="Optional PYPTO_V41_MOCK_CONFIG JSON path")
    parser.add_argument(
        "--compare-mock-config", default="",
        help="Optional second PYPTO_V41_MOCK_CONFIG JSON path for what-if A/B comparison",
    )
    parser.add_argument("--dp", type=int, choices=(4, 8), default=8, help="Simulated DP/EP size per node (4 or 8)")
    parser.add_argument("--time-scale", type=float, default=1.0, help="Device sleep scale (1.0 = real-time)")
    parser.add_argument("--concurrencies", default="64,128,256")
    parser.add_argument("--duration", type=int, default=180, help="Seconds per AgentX concurrency run")
    parser.add_argument("--max-num-seqs-prefill", type=int, default=16)
    parser.add_argument("--max-num-seqs-decode", type=int, default=16)
    parser.add_argument("--decode-concurrency", type=int, default=None)
    parser.add_argument("--spec-k", type=int, choices=(0, 3, 5, 7), default=3)
    parser.add_argument("--lm-head-tp", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument(
        "--decode-bucketing", default="",
        help="Optional PYPTO_V41_DECODE_BUCKETING override (e.g. '0' or 'all')",
    )
    parser.add_argument("--aiperf-bin", default="", help="Path to aiperf binary (required unless --smoke-only)")
    parser.add_argument("--dataset-dir", default="", help="Path to AgentX dataset (required unless --smoke-only)")
    parser.add_argument(
        "--trust-remote-code", action="store_true",
        help="Forward --tokenizer-trust-remote-code to aiperf",
    )
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)

    if not args.smoke_only:
        if not args.aiperf_bin or not Path(args.aiperf_bin).is_file():
            parser.error("--aiperf-bin must point to an existing aiperf executable when --smoke-only is not set")
        if not args.dataset_dir or not Path(args.dataset_dir).exists():
            parser.error("--dataset-dir must point to an existing dataset path when --smoke-only is not set")

    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="v41_mock_1p1d_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]

    runs = [(args.label, args.mock_config)]
    if args.compare_mock_config:
        runs.append((f"{args.label}_compare", args.compare_mock_config))

    summary = {}
    for run_label, cfg_path in runs:
        summary[run_label] = _run_cluster(
            label=run_label,
            model_dir=args.model,
            out_dir=out_dir,
            time_scale=args.time_scale,
            dp_size=args.dp,
            max_num_seqs_prefill=args.max_num_seqs_prefill,
            max_num_seqs_decode=args.max_num_seqs_decode,
            concurrencies=concs,
            duration_s=args.duration,
            aiperf_bin=args.aiperf_bin,
            dataset_dir=args.dataset_dir,
            smoke_only=args.smoke_only,
            decode_concurrency=args.decode_concurrency,
            spec_k=args.spec_k,
            lm_head_tp=args.lm_head_tp,
            chunk_size=args.chunk_size,
            decode_bucketing=args.decode_bucketing,
            mock_config=cfg_path,
            trust_remote_code=args.trust_remote_code,
        )
    (out_dir / "all_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"All outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
