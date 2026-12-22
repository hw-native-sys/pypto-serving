# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run a bounded DSpark PD handoff and EPLB check on local or existing nodes.

Run inside a task-submit allocation of twice the EP device count. Each mode starts P and
D once, reuses the nodes across requests, and saves responses and node logs. Existing-node
checks start only a Router and can run without a device allocation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
from urllib.parse import urlsplit
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COMMITTED_GENERATION = re.compile(r"\[eplb\] committed[^\n]*?\bgeneration=(\d+)\b")


def replay_prompts(sharegpt):
    if sharegpt is None:
        return ["Explain why the sky looks blue in a few sentences.",
                "What is the capital of France? Answer briefly.",
                "Continue this explanation: " + "A cache stores recently used information. " * 40]
    records = json.loads(sharegpt.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("ShareGPT input must be a nonempty list of conversations")
    prompts = []
    for i, record in enumerate(records):
        turns = record.get("conversations") if isinstance(record, dict) else None
        turn = turns[0] if isinstance(turns, list) and turns and isinstance(turns[0], dict) else {}
        prompt = turn.get("value")
        if turn.get("from") not in ("human", "user") or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"ShareGPT record {i} needs a nonempty first user turn")
        prompts.append(prompt)
    return prompts


def enabled_for_role(mode, role, placement_roles):
    return (placement_roles if mode in ("fixed", "frozen") else mode) in (role, "both")


def eplb_arguments(args, mode, role):
    if not enabled_for_role(mode, role, args.placement_roles):
        return []
    redundant = args.prefill_redundant_experts if role == "prefill" else args.decode_redundant_experts
    options = dict(num_redundant_experts=args.ep_size if redundant is None else redundant,
                   max_migration_bytes=1 << 34)
    tuning = dict(sample_stride=args.sample_stride)
    if args.sharegpt is None:
        # The lifecycle fixture exercises consecutive generations in 24 requests.
        options.update(window_size=2, step_interval=2, min_relative_gain=0)
        tuning.update(cooldown_seconds=0, max_sample_age_seconds=300, maintenance_timeout_seconds=1,
                      amortization_steps=1000000)
    if args.window_size is not None:
        options["window_size"] = args.window_size
    if args.step_interval is not None:
        options["step_interval"] = args.step_interval
    if mode == "fixed":
        options["step_interval"] = 2**31 - 1
    if mode == "frozen":
        tuning["max_rebalances"] = 1
    return ["--enable-eplb", "--eplb-config", json.dumps(options), "--eplb-tuning", json.dumps(tuning)]


def published_generations(log):
    return sorted({int(n) for n in COMMITTED_GENERATION.findall(log)})


def replay_log_start(path, *, launched, node=None):
    """Read the current boot's last publication and capture the replay boundary."""
    generation = 0 if launched else None
    identity = deployment = None
    with path.open("rb") as log:
        end = os.fstat(log.fileno()).st_size
        while log.tell() < end:
            line = log.readline(end - log.tell())
            if not line:
                raise RuntimeError(f"node log was truncated before the replay: {path}")
            if b"Started server process [" in line or b"[eplb] prepared role=" in line:
                generation = 0
                identity = deployment = None
            elif b"[eplb] deployment " in line:
                deployment = json.loads(line.split(b"[eplb] deployment ", 1)[1])
                identity = tuple(deployment[key] for key in ("node_id", "role", "boot"))
                generation = 0
            elif b"ready node=" in line:
                ready = re.search(rb"\bready node=(\S+) role=(prefill|decode) boot=(\S+)", line)
                if ready:
                    current = tuple(v.decode() for v in ready.groups())
                    if current != identity:
                        identity, deployment, generation = current, None, 0
            elif b"[eplb] committed" in line:
                match = COMMITTED_GENERATION.search(line.decode(errors="replace"))
                if match:
                    generation = int(match.group(1))
    if node is not None and identity is not None and identity != tuple(node[k] for k in ("node_id", "role", "boot")):
        raise ValueError(f"node log {path} belongs to {identity}, expected {node['role']} boot {node['boot']}")
    return end, generation, deployment


def verify_deployment(node, deployment, *, mode, enabled, model):
    if deployment is None:
        return
    role = node["role"]
    if deployment["model_id"] != node["contract"]["model"]:
        raise ValueError(f"{role} startup model differs from the live descriptor")
    if model is not None and deployment["model_dir"] != str(model.resolve()):
        raise ValueError(f"{role} loaded {deployment['model_dir']}, expected {model}")
    config = deployment["eplb"]
    if config["enabled"] != enabled:
        raise ValueError(f"{role} startup EPLB enabled={config['enabled']}, expected {enabled} for {mode}")
    if enabled and mode in ("fixed", "frozen") and config["max_migration_bytes"] <= 0:
        raise ValueError(f"{role} {mode} control requires a positive migration budget")
    if enabled and mode == "frozen" and config["max_rebalances"] != 1:
        raise ValueError(f"{role} frozen control requires max_rebalances=1")


def replay_generation(role, mode, enabled, initial, commits, minimum):
    """A warm frozen replay may already have learned its one allowed placement."""
    if initial is not None and any(gen != initial + i for i, gen in enumerate(commits, start=1)):
        raise AssertionError(f"{role} publication history is incomplete after generation {initial}: {commits}")
    final = max(commits, default=initial)
    if mode == "fixed" or not enabled:
        if commits or initial not in (None, 0):
            raise AssertionError(f"{role} used a learned layout in the {mode} baseline")
        if mode == "fixed" and enabled and initial is None:
            raise AssertionError(f"{role} fixed baseline needs a log covering startup or placement preparation")
    elif mode == "frozen":
        if (final is not None and final > 1) or (minimum and final != 1):
            raise AssertionError(f"{role} frozen replay started at generation {initial} and ended at {final}")
    elif len(commits) < minimum:
        raise AssertionError(f"{role} committed {len(commits)} generations, requires {minimum}")
    return final


def json_request(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def initial_descriptor(url):
    # The Router that initiates the link probe is started after discovery.
    try:
        return json_request(url + "/internal/pd/descriptor")
    except urllib.error.HTTPError as exc:
        if exc.code != 503 or exc.headers.get("x-pypto-pd-link-pending") != "1":
            raise
        with exc:
            return json.load(exc)


def stream_request(url, payload, *, cancel_after_first=False):
    started = time.monotonic_ns()
    chunk_times = []
    pieces, usage, request_id, finish_reason = [], None, None, None
    request = urllib.request.Request(url, data=json.dumps({**payload, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            value = json.loads(data)
            if "error" in value:
                raise RuntimeError(f"stream generation failed: {value['error']}")
            request_id = value.get("id", request_id)
            if value.get("usage") is not None:
                usage = value["usage"]
            choices = value.get("choices", [])
            if any(choice.get("text") for choice in choices):
                chunk_times.append(time.monotonic_ns())
            for choice in choices:
                if choice.get("text"):
                    pieces.append(choice["text"])
                    if cancel_after_first:
                        return dict(id=request_id, text="".join(pieces))
                finish_reason = choice.get("finish_reason") or finish_reason
    if not usage or finish_reason == "error" or not pieces:
        raise RuntimeError("stream lacks a successful completion and authoritative usage")
    tokens = usage["completion_tokens"]
    return dict(id=request_id, choices=[dict(text="".join(pieces), finish_reason=finish_reason)], usage=usage,
                chunk_times_ns=chunk_times, ttft_seconds=(chunk_times[0] - started) / 1e9,
                tpot_seconds=(chunk_times[-1] - chunk_times[0]) / (1e9 * (tokens - 1)) if tokens > 1 else None)


def check_cancellation(router, urls, prompt, model="pd-eplb"):
    partial = stream_request(router + "/v1/completions", dict(model=model, prompt=prompt,
        max_tokens=128, temperature=0, seed=0), cancel_after_first=True)
    return wait_for_retirement(urls, partial["id"])


def wait_for_retirement(urls, request_id):
    deadline = time.monotonic() + 60
    while True:
        statuses = [json_request(url + "/internal/pd/requests/" + request_id) for url in urls]
        if all(not status["entry_present"] for status in statuses):
            if statuses[0]["source_pin"] or statuses[1]["reservation"]["present"]:
                raise AssertionError("retired PD request retained a source pin or destination reservation")
            return dict(request=request_id, status=statuses)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"PD request did not retire: {statuses}")
        time.sleep(.1)


def wait_for_log(log, pattern, deadline):
    # Leave an incomplete final line for the next read when a logger is flushing.
    partial = b""
    while time.monotonic() < deadline:
        data = partial + log.read()
        complete, _, partial = data.rpartition(b"\n")
        match = pattern.search(complete)
        if match:
            return match.group(1).decode()
        time.sleep(.002)
    raise TimeoutError(f"no matching event in {log.name}: {pattern.pattern!r}")


def cancel_during_handoff(router, urls, router_log, prefill_log, max_model_len, model="pd-eplb"):
    """Disconnect after a submitted write and verify the same source plan is still pinned."""
    endpoint = urlsplit(router)
    attempts = []
    for _ in range(3):
        # Put the nonce at the front so a preceding attempt cannot satisfy this transfer from cache.
        prompt = f"{time.monotonic_ns()}." + " cache" * min(896, max_model_len // 2)
        payload = dict(model=model, prompt=prompt, max_tokens=8, temperature=0, seed=0, stream=True)
        connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=60)
        try:
            with router_log.open("rb") as routes, prefill_log.open("rb") as transfers:
                for log in (routes, transfers):
                    log.seek(0, os.SEEK_END)
                connection.request("POST", "/v1/completions", json.dumps(payload),
                                   {"Content-Type": "application/json"})
                deadline = time.monotonic() + 300
                # This check runs alone on the harness's private router, after all workload requests retired.
                request_id = wait_for_log(routes, re.compile(rb"\broute request=([a-f0-9]{32})\b"), deadline)
                pattern = rb"\btransfer\.submit request=" + request_id.encode() + rb" plan_digest=([a-f0-9]{64})\b"
                digest = wait_for_log(transfers, re.compile(pattern), deadline)
        finally:
            connection.close()
        source = json_request(urls[0] + "/internal/pd/requests/" + request_id)
        handoff = source.get("handoff") or {}
        pending = handoff.get("pending_plan") or {}
        retired = wait_for_retirement(urls, request_id)
        attempts.append(dict(request=request_id, submitted_digest=digest, source_after_disconnect=source,
                             retired=retired))
        if (source["source_pin"] and pending.get("plan_digest") == digest
                and handoff["confirmed_chunks"] == pending["chunk"]):
            return attempts
    raise AssertionError(f"no submitted KV write was still pinned after disconnect: {attempts}")


def free_port():
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        return channel.getsockname()[1]


def prefix_hit_tokens(node_log, role, request_id):
    field = {"prefill": "p_hit", "decode": "d_hit"}[role]
    match = re.search(rf"\bfinished request={re.escape(request_id)}\b[^\n]*?\b{field}=(\d+)\b", node_log)
    if match is None or int(match.group(1)) == 0:
        raise AssertionError(f"{role} reported no prefix hit for repeated request {request_id}")
    return int(match.group(1))


def latency_summary(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return dict(count=0)
    result = dict(count=len(values), mean=sum(values) / len(values), maximum=values[-1])
    for percentile in (50, 95, 99):
        result[f"p{percentile}"] = values[math.ceil(percentile * len(values) / 100) - 1]
    return result


def replay_batch(pool, generate, indices, concurrency):
    """Refill free clients and stop submitting as soon as a completed request fails."""
    indices = iter(indices)
    pending = {}
    replies = {}
    try:
        while True:
            while len(pending) < concurrency:
                index = next(indices, None)
                if index is None:
                    break
                pending[pool.submit(generate, index)] = index
            if not pending:
                return [replies[i] for i in sorted(replies)]
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                replies[pending.pop(future)] = future.result()
    finally:
        for future in pending:
            future.cancel()


def decode_chunk_intervals(responses, decode_log):
    """Match SSE frame ordinals by request ID, comparing clocks only within their host."""
    outputs = {request_id: json.loads(times) for request_id, times in re.findall(
        r"\[decode-stream\] request_id=(\S+) chunk_times_ns=(\[[\d, ]*\])", decode_log)}
    pauses = [(int(start), int(end)) for start, end in re.findall(
        r"\[eplb\] maintenance [^\n]*?start_ns=(\d+) end_ns=(\d+)", decode_log)]
    client = {key: [] for key in ("during_maintenance", "outside_maintenance", "unmatched")}
    server = {key: [] for key in ("during_maintenance", "outside_maintenance")}
    for response in responses:
        received = response["chunk_times_ns"]
        emitted = outputs.get(response["id"])
        if emitted is None or len(emitted) != len(received):
            client["unmatched"].extend((b - a) / 1e9 for a, b in zip(received, received[1:]))
            continue
        response["decode_chunk_times_ns"] = emitted
        for i in range(1, len(emitted)):
            left, right = emitted[i - 1], emitted[i]
            crossed = any(left < end and start < right for start, end in pauses)
            key = "during_maintenance" if crossed else "outside_maintenance"
            server[key].append((right - left) / 1e9)
            client[key].append((received[i] - received[i - 1]) / 1e9)
    return dict(client={key: latency_summary(values) for key, values in client.items()},
                decode={key: latency_summary(values) for key, values in server.items()},
                decode_maintenance_intervals=len(pauses))


def stop(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(10)


def wait_ready(processes, urls, deadline):
    pending = set(urls)
    next_report = 0.0
    while pending:
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"server exited during startup: {process.returncode}")
        for url in tuple(pending):
            try:
                if json_request(url + "/health", timeout=2).get("status") == "ok":
                    pending.remove(url)
            except (OSError, ValueError):
                pass
        if time.monotonic() >= deadline:
            raise TimeoutError("PD server readiness deadline")
        if pending:
            if time.monotonic() >= next_report:
                print("Waiting for PD servers: " + ", ".join(sorted(pending)), flush=True)
                next_report = time.monotonic() + 30
            time.sleep(1)


def run_mode(args, devices, mode, reference):
    directory = args.output / mode
    directory.mkdir(parents=True, exist_ok=False)
    ports = [free_port() for _ in range(5)]
    replicas = [dict(name=role, role=role, host="127.0.0.1", port=ports[index],
                     control_port=ports[index + 3], transfer_hostname=args.transfer_hostname)
                for index, role in enumerate(("prefill", "decode"))]
    config = directory / "pd.json"
    config.write_text(json.dumps(dict(replicas=replicas, pd=dict(handoff_timeout=300, request_timeout=900),
                                     observability=dict(enabled=True, root=str(directory / "pd-log")))))
    processes, files = [], []
    try:
        for index, role in enumerate(("prefill", "decode")):
            command = [sys.executable, "-m", "pypto_serving.cli", "--model", str(args.model),
                "--served-model-name", "pd-eplb", "--platform", "a2a3", "--backend", "npu",
                "--devices", ",".join(map(str, devices[index * args.ep_size:(index + 1) * args.ep_size])),
                "--tp", str((args.prefill_tp, args.decode_tp)[index]),
                "--dp", str(args.ep_size // (args.prefill_tp, args.decode_tp)[index]),
                "--ep", str(args.ep_size), "--lm-head-tp", "4", "--block-size", "32",
                "--max-model-len", str(args.max_model_len), "--max-num-seqs", str(args.max_num_seqs),
                "--npu-memory-utilization", str(args.npu_memory_utilization),
                "--max-num-batched-tokens", "1024",
                "--long-prefill-token-threshold", "128", "--enable-prefix-caching",
                "--speculative-config", '{"method":"dspark","num_speculative_tokens":7}',
                "--ring-heap", args.ring_heap or (args.prefill_ring_heap, args.decode_ring_heap)[index],
                "--pd-config", str(config), "--pd-role", role,
                "--port", str(ports[index]), "--show-startup-logs"]
            command.extend(eplb_arguments(args, mode, role))
            log = (directory / (role + ".log")).open("w")
            files.append(log)
            env = os.environ.copy()
            if args.trace_eplb_steps:
                env["PYPTO_SERVING_EPLB_TRACE_STEPS"] = "1"
            if args.collect_metrics and role == "decode":
                env.setdefault("PYPTO_SERVING_DECODE_METRICS_DIR", str(directory / "decode-steps"))
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                                               start_new_session=True))
        urls = [f"http://127.0.0.1:{port}" for port in ports[:2]]
        return check_nodes(args, directory, urls, config, mode, reference, processes, files)
    finally:
        # Stop Router, then senders, then receivers so peer registrations can retire.
        for process in processes[2:] + processes[:2]:
            stop(process)
        for stream in files:
            stream.close()


def attached_router_config(config, directory, urls, descriptors):
    """Use the advertised binding identity and the HTTP address reachable from this client."""
    raw = json.loads(config.read_text())
    selected = []
    for role, url, node in zip(("prefill", "decode"), urls, descriptors):
        endpoint = urlsplit(url)
        address = endpoint.hostname, endpoint.port or (443 if endpoint.scheme == "https" else 80)
        records = [record for record in raw["replicas"] if record.get("role") == role
                   and ((record["host"], record["port"]) == address
                        or record.get("name", f"{record['host']}:{record['port']}") == node["node_id"])]
        if node["role"] != role or len(records) != 1:
            raise ValueError(f"cannot identify {role} endpoint {url} in the supplied PD config")
        selected.append(dict(records[0], name=node["node_id"], host=address[0], port=address[1], scheme=endpoint.scheme))
    path = directory / "router-config.json"
    path.write_text(json.dumps(dict(raw, replicas=selected), indent=2))
    return path


def check_nodes(args, directory, urls, config, mode, reference, processes, files):
    wait_ready(processes, urls, time.monotonic() + args.startup_timeout)
    descriptors = [initial_descriptor(url) for url in urls]
    model = "pd-eplb"
    if args.prefill_url:
        config = attached_router_config(config, directory, urls, descriptors)
        model = descriptors[0]["contract"]["model"]
        if model != descriptors[1]["contract"]["model"]:
            raise ValueError("attached nodes advertise different model names")
    node_logs = {role: getattr(args, role + "_log") or directory / (role + ".log")
                 for role in ("prefill", "decode")}
    starts = {}
    for node in descriptors:
        role = node["role"]
        starts[role] = replay_log_start(node_logs[role], launched=not args.prefill_url, node=node)
        verify_deployment(node, starts[role][2], mode=mode,
                          enabled=enabled_for_role(mode, role, args.placement_roles), model=args.model)
    if args.collect_metrics:
        (directory / "metrics_before.json").write_text(json.dumps(
            [json_request(url + "/metrics/json") for url in urls], indent=2))
    router_port = free_port()
    router_log = (directory / "router.log").open("w")
    files.append(router_log)
    processes.append(subprocess.Popen([sys.executable, "-m", "pypto_serving.router.app",
        "--replicas", str(config), "--host", "127.0.0.1", "--port", str(router_port)], cwd=ROOT,
        stdout=router_log, stderr=subprocess.STDOUT, start_new_session=True))
    router = f"http://127.0.0.1:{router_port}"
    wait_ready(processes, [router], time.monotonic() + 60)
    prompts = args.prompts
    responses = []

    def generate(index):
        prompt = index % len(prompts)
        started = time.monotonic_ns()
        payload = dict(model=model, prompt=prompts[prompt],
                       max_tokens=args.max_tokens, temperature=0, seed=0)
        streamed = args.sharegpt is not None or (args.exercise_lifecycle and index >= len(prompts))
        result = (stream_request(router + "/v1/completions", payload) if streamed
                  else json_request(router + "/v1/completions", payload, timeout=900))
        ended = time.monotonic_ns()
        if "error" in result or not result.get("choices"):
            raise RuntimeError(f"generation failed: {result}")
        text = result["choices"][0]["text"]
        if not text or result["choices"][0].get("finish_reason") == "error":
            raise RuntimeError("empty or failed generation")
        return dict(prompt=prompt, prompt_sha256=args.prompt_hashes[prompt], id=result.get("id"),
                    text=text, finish_reason=result["choices"][0].get("finish_reason"), usage=result["usage"],
                    streamed=streamed, request_start_ns=started, request_end_ns=ended,
                    chunk_times_ns=result.get("chunk_times_ns", []),
                    ttft_seconds=result.get("ttft_seconds"), tpot_seconds=result.get("tpot_seconds"))

    # Short checks reuse prefixes in batches. A corpus replay refills each free
    # client immediately to sustain the chosen concurrency.
    batch_size = args.requests if args.sharegpt else args.concurrency
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for first in range(0, args.requests, batch_size):
            responses.extend(replay_batch(pool, generate, range(first, min(first + batch_size, args.requests)),
                                          args.concurrency))
            (directory / "responses.json").write_text(json.dumps(responses, indent=2))
            print(f"{mode}: completed {len(responses)}/{args.requests}", flush=True)
    samples = [(r["request_end_ns"] - r["request_start_ns"]) / 1e9 for r in responses]
    first_start = min(r["request_start_ns"] for r in responses)
    last_end = max(r["request_end_ns"] for r in responses)
    measured_seconds = (last_end - first_start) / 1e9
    workload_log_ranges = {role: [starts[role][0], path.stat().st_size] for role, path in node_logs.items()}
    signatures = {}
    for response in responses:
        prompt = response["prompt"]
        signature = response["text"], response["usage"]["completion_tokens"]
        if signatures.setdefault(prompt, signature) != signature:
            raise AssertionError(f"generation changed across layout/cache reuse for prompt {prompt}")
        if reference is not None and signature != reference[str(prompt)]:
            raise AssertionError(f"generation differs from disabled baseline for prompt {prompt}")
    lifecycle = None
    prefix_request = None
    if args.exercise_lifecycle:
        if args.collect_metrics:
            (directory / "metrics_after_workload.json").write_text(json.dumps(
                [json_request(url + "/metrics/json") for url in urls], indent=2))
        lifecycle = check_cancellation(router, urls, prompts[-1], model)
        if args.cancel_during_handoff:
            lifecycle["handoff_disconnects"] = cancel_during_handoff(
                router, urls, directory / "router.log", node_logs["prefill"], args.max_model_len, model)
            (directory / "handoff_disconnects.json").write_text(json.dumps(lifecycle["handoff_disconnects"], indent=2))
        long_prompt = len(prompts) - 1
        recover_prompt = long_prompt if args.sharegpt is None and long_prompt in signatures else 0
        restored = generate(recover_prompt)
        if (restored["text"], restored["usage"]["completion_tokens"]) != signatures[recover_prompt]:
            raise AssertionError("generation changed after cancelled request retirement")
        if args.sharegpt is None and recover_prompt == long_prompt:
            wait_for_retirement(urls, restored["id"])
            repeated = generate(long_prompt)
            if (repeated["text"], repeated["usage"]["completion_tokens"]) != signatures[long_prompt]:
                raise AssertionError("generation changed after reusing the prefix")
            prefix_request = repeated["id"]
            wait_for_retirement(urls, prefix_request)
            lifecycle["reused_prefix"] = dict(request=prefix_request, hit_tokens={})
    generations, committed_generations = {}, {}
    intervals = {}
    minimum = args.require_generations
    if minimum is None:
        minimum = 1 if mode == "frozen" else (0 if args.sharegpt else 2)
    for role in ("prefill", "decode"):
        enabled = enabled_for_role(mode, role, args.placement_roles)
        offset, initial, _ = starts[role]
        with node_logs[role].open("rb") as log:
            log.seek(offset)
            if prefix_request is not None:
                # The retirement API can respond before the other host sees the final log line.
                finished = rb"\bfinished request=(" + re.escape(prefix_request.encode()) + rb")\b"
                wait_for_log(log, re.compile(finished), time.monotonic() + 60)
                log.seek(offset)
            text = log.read().decode(errors="replace")
        if prefix_request is not None:
            lifecycle["reused_prefix"]["hit_tokens"][role] = prefix_hit_tokens(text, role, prefix_request)
        if role == "decode":
            intervals = decode_chunk_intervals(responses, text)
        found = published_generations(text)
        generations[role] = replay_generation(role, mode, enabled, initial, found, minimum)
        committed_generations[role] = found
    after = [json_request(url + "/internal/pd/descriptor") for url in urls]
    if args.collect_metrics:
        (directory / "metrics_after.json").write_text(json.dumps(
            [json_request(url + "/metrics/json") for url in urls], indent=2))
    for before, current in zip(descriptors, after):
        for key in ("node_id", "boot", "registry", "contract", "topology"):
            if before[key] != current[key]:
                raise AssertionError(f"PD node {key} changed during expert migration")
    result = dict(mode=mode, descriptors=descriptors, descriptors_after=after, lifecycle=lifecycle,
                  requested_model_dir=str(args.model.resolve()) if args.model is not None else None,
                  workload_log_ranges=workload_log_ranges,
                  deployments={role: deployment for role, (_, _, deployment) in starts.items()},
                  start_generations={role: generation for role, (_, generation, _) in starts.items()},
                  generations=generations, committed_generations=committed_generations, responses=responses,
                  workload=dict(corpus=str(args.sharegpt) if args.sharegpt else None, requests=args.requests,
                                concurrency=args.concurrency, max_tokens=args.max_tokens, seed=0),
                  request_seconds=samples, canonical={key: value[0] for key, value in signatures.items()},
                  measured_seconds=measured_seconds,
                  output_tokens_per_second=sum(r["usage"]["completion_tokens"] for r in responses)
                  / measured_seconds,
                  latency_seconds=dict(request=latency_summary(samples),
                      chunk_intervals_by_decode_maintenance=intervals,
                      client_ttft=latency_summary(r["ttft_seconds"] for r in responses),
                      client_chunk_interval=latency_summary((after - before) / 1e9 for r in responses
                          for before, after in zip(r["chunk_times_ns"], r["chunk_times_ns"][1:])),
                      request_mean_tpot=latency_summary(r["tpot_seconds"] for r in responses)))
    (directory / "result.json").write_text(json.dumps(result, indent=2))
    return {str(key): value for key, value in signatures.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--devices", default=os.environ.get("TASK_DEVICE", ""))
    parser.add_argument("--prefill-url", help="Check an already running Prefill node.")
    parser.add_argument("--decode-url", help="Check an already running Decode node.")
    parser.add_argument("--pd-config", type=Path, help="Shared node configuration in existing-node mode.")
    parser.add_argument("--prefill-log", type=Path)
    parser.add_argument("--decode-log", type=Path)
    parser.add_argument("--reference-responses", type=Path,
                        help="Compare every response with a previous disabled-mode responses.json.")
    parser.add_argument("--sharegpt", type=Path,
                        help="Stream the first user prompt of each ShareGPT conversation in file order.")
    parser.add_argument("--collect-metrics", action="store_true",
                        help="Save node /metrics/json snapshots before and after the check.")
    parser.add_argument("--trace-eplb-steps", action="store_true",
                        help="Log rank counts and host dispatch lifetimes on locally launched EPLB nodes.")
    parser.add_argument("--exercise-lifecycle", action="store_true", help="Check streaming, cancellation and recovery.")
    parser.add_argument("--cancel-during-handoff", action="store_true",
                        help="Also disconnect a lifecycle request while its submitted KV write is still pinned.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ep-size", type=int, choices=(8, 16), default=8)
    parser.add_argument("--prefill-tp", type=int, choices=(4,), default=4)
    parser.add_argument("--decode-tp", type=int, choices=(1, 4), default=1)
    parser.add_argument("--prefill-redundant-experts", type=int, help="Default to one extra expert per EP rank.")
    parser.add_argument("--decode-redundant-experts", type=int, default=0)
    parser.add_argument("--step-interval", type=int,
                        help="Selected samples between opportunities. Corpus runs use the serving default.")
    parser.add_argument("--window-size", type=int, help="Override the history length in selected samples.")
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--placement-roles", choices=("prefill", "decode", "both"), default="both",
                        help="Enable EPLB on these nodes in fixed and frozen modes.")
    parser.add_argument("--modes", default="disabled,prefill,decode,both")
    parser.add_argument("--transfer-hostname", default="127.0.0.1")
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--npu-memory-utilization", type=float, default=0.9,
                        help="Fraction of device HBM available to each locally launched role.")
    parser.add_argument("--require-generations", type=int,
                        help="Minimum new dynamic commits (short checks: 2, corpus: 0). Frozen checks require "
                             "generation 1, including a prior warmup, unless explicitly set to 0.")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--ring-heap", default=None, help="Override both role-specific ring heaps.")
    parser.add_argument("--prefill-ring-heap", default="1073741824,1073741824,1073741824,4294967296")
    parser.add_argument("--decode-ring-heap", default="1073741824")
    args = parser.parse_args()
    if args.cancel_during_handoff and not args.exercise_lifecycle:
        parser.error("--cancel-during-handoff requires --exercise-lifecycle")
    devices = [int(value) for value in args.devices.split(",") if value]
    attached = bool(args.prefill_url or args.decode_url)
    if not attached and (len(devices) != 2 * args.ep_size or len(set(devices)) != len(devices)
            or any(value < 0 for value in devices)):
        parser.error("requires twice the EP size in distinct allocated device IDs")
    modes = args.modes.split(",")
    if any(mode not in ("disabled", "prefill", "decode", "both", "fixed", "frozen") for mode in modes):
        parser.error("modes must be disabled,prefill,decode,both,fixed or frozen")
    if any(n is not None and n < 1 for n in (args.step_interval, args.window_size, args.sample_stride)):
        parser.error("--step-interval, --window-size and --sample-stride must be positive")
    if ((args.require_generations is not None and args.require_generations < 0)
            or min(args.max_model_len, args.max_num_seqs) < 1):
        parser.error("requires nonnegative generation counts and positive serving limits")
    if not 0 < args.npu_memory_utilization <= 1:
        parser.error("--npu-memory-utilization must be in (0, 1]")
    for redundant in (args.prefill_redundant_experts, args.decode_redundant_experts):
        if redundant is not None and (redundant < 0 or redundant % args.ep_size):
            parser.error("redundant experts must be a nonnegative multiple of the EP size")
    if args.requests < 3 or args.concurrency < 1 or args.max_tokens < 1:
        parser.error("requires at least three requests and positive concurrency/token limits")
    args.prompts = replay_prompts(args.sharegpt)
    args.prompt_hashes = [hashlib.sha256(prompt.encode()).hexdigest() for prompt in args.prompts]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = None
    if args.reference_responses:
        reference = {}
        for response in json.loads(args.reference_responses.read_text()):
            index = int(response["prompt"])
            key = str(index)
            if not 0 <= index < len(args.prompts):
                raise ValueError(f"reference prompt {key} is outside the current corpus")
            if args.sharegpt is not None or "prompt_sha256" in response:
                if response.get("prompt_sha256") != args.prompt_hashes[index]:
                    raise ValueError(f"reference input differs at prompt {key}")
            value = response["text"], response["usage"]["completion_tokens"]
            if key in reference and reference[key] != value:
                raise ValueError("reference responses disagree for the same prompt")
            reference[key] = value
        if any(str(i) not in reference for i in range(min(args.requests, len(args.prompts)))):
            raise ValueError("reference responses do not cover every requested prompt")
    if attached:
        if not (args.prefill_url and args.decode_url and args.pd_config
                and args.prefill_log and args.decode_log and len(modes) == 1):
            parser.error("existing-node checks need both URLs, --pd-config, both node logs and one --modes value")
        directory = args.output / modes[0]
        directory.mkdir(parents=True, exist_ok=False)
        processes, files = [], []
        try:
            check_nodes(args, directory, [args.prefill_url, args.decode_url], args.pd_config,
                        modes[0], reference, processes, files)
        finally:
            for process in processes:
                stop(process)
            for stream in files:
                stream.close()
        print("PASS: existing PD nodes completed the selected check", flush=True)
        return
    if args.model is None:
        parser.error("--model is required when starting nodes")
    for mode in modes:
        canonical = run_mode(args, devices, mode, reference)
        if mode == "disabled":
            reference = canonical
    print("PASS: selected PD EPLB modes completed", flush=True)


if __name__ == "__main__":
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    main()
