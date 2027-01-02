# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Four-device V4.1 HTTP answer smoke test."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import signal
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest


MODEL_NAME = "deepseek-v41-st"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Canonical Wei et al. (2022) 8-shot CoT demonstrations for GSM8K.
GSM8K_8SHOT_EXAMPLES = (
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6. The answer is 6. #### 6",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, "
        "how many cars are in the parking lot?",
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5. #### 5",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, "
        "how many pieces do they have left in total?",
        "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
        "After eating 35, they had 74 - 35 = 39. The answer is 39. #### 39",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
        "How many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
        "So he gave Denny 20 - 12 = 8. The answer is 8. #### 8",
    ),
    (
        "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. "
        "How many toys does he have now?",
        "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. "
        "5 + 4 = 9. The answer is 9. #### 9",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each day, "
        "from monday to thursday. How many computers are now in the server room?",
        "There were originally 9 computers. For each of 4 days, 5 more computers were added. "
        "So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29. #### 29",
    ),
    (
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. "
        "How many golf balls did he have at the end of wednesday?",
        "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. "
        "After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33. #### 33",
    ),
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. "
        "So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8. #### 8",
    ),
)

# Official GSM8K test questions spanning multi-step arithmetic, rates, percentages, and fractions.
GSM8K_EVAL_QUESTIONS = (
    (
        "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes "
        "muffins for her friends every day with four. She sells the remainder at the farmers' market "
        "daily for $2 per fresh duck egg. How much in dollars does she make every day at the "
        "farmers' market?",
        "18",
    ),
    (
        "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 "
        "in repairs. This increased the value of the house by 150%. How much profit did he make?",
        "70000",
    ),
    (
        "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every "
        "second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he "
        "need to pay for them?",
        "64",
    ),
    (
        "John drives for 3 hours at a speed of 60 mph and then turns around because he realizes he "
        "forgot something very important at home. He tries to get home in 4 hours but spends the "
        "first 2 hours in standstill traffic. He spends the next half-hour driving at a speed of "
        "30mph, before being able to drive the remaining time of the 4 hours going at 80 mph. How far "
        "is he from home at the end of those 4 hours?",
        "45",
    ),
    (
        "Eliza's rate per hour for the first 40 hours she works each week is $10. She also receives "
        "an overtime pay of 1.2 times her regular hourly rate. If Eliza worked for 45 hours this "
        "week, how much are her earnings for this week?",
        "460",
    ),
    (
        "Jill gets paid $20 per hour to teach and $30 to be a cheerleading coach. If she works "
        "50 weeks a year, 35 hours a week as a teacher and 15 hours a week as a coach, what's "
        "her annual salary?",
        "57500",
    ),
    (
        "Melanie is a door-to-door saleswoman. She sold a third of her vacuum cleaners at the green "
        "house, 2 more to the red house, and half of what was left at the orange house. If Melanie "
        "has 5 vacuum cleaners left, how many did she start with?",
        "18",
    ),
    (
        "I have 10 liters of orange drink that are two-thirds water and I wish to add it to 15 liters "
        "of pineapple drink that is three-fifths water. But as I pour it, I spill one liter of the "
        "orange drink. How much water is in the remaining 24 liters?",
        "15",
    ),
)


def _gsm8k_8shot_messages(question):
    messages = [
        {
            "role": "system",
            "content": (
                "Solve each math problem step by step and end your final response with "
                "'#### <number>'."
            ),
        }
    ]
    for example_question, example_answer in GSM8K_8SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f"Question: {example_question}"})
        messages.append({"role": "assistant", "content": example_answer})
    messages.append({"role": "user", "content": f"Question: {question}"})
    return messages


def _extract_gsm8k_answer(text):
    patterns = (
        r"####\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*\}",
        r"[Tt]he\s+(?:final\s+)?answer\s+is\s+\$?([-+]?\d[\d,]*(?:\.\d+)?)",
    )
    match = None
    for pattern in patterns:
        matches = list(re.finditer(pattern, text))
        if matches:
            match = matches[-1]
            break
    if not match:
        return None
    normalized = match.group(1).replace(",", "")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def _prompt(tokenizer, question, max_tokens=1024, *, tag=""):
    from pypto_serving.model.deepseek_v41.encoding import encode_messages

    prefix = (f"{tag}Read this context and then answer the final question.\n"
              "The two factors for the final calculation are 17 and 19. Remember both factors.\n")
    suffix = "\nQuestion: " + question
    # Separate the initial facts from the final question across prefill chunks.
    unit = " The context is background information."
    lo, hi = 0, 4000
    while lo < hi:
        middle = (lo + hi + 1) // 2
        content = prefix + unit * middle + suffix
        count = len(tokenizer.encode(encode_messages([{"role": "user", "content": content}], thinking_mode="chat")))
        if count <= max_tokens:
            lo = middle
        else:
            hi = middle - 1
    content = prefix + unit * lo + suffix
    count = len(tokenizer.encode(encode_messages([{"role": "user", "content": content}], thinking_mode="chat")))
    assert max_tokens - 96 <= count <= max_tokens, count
    return content


def _stop_server(process, log_path):
    """Wait for Simpler teardown and flag forced shutdown or leaked windows."""
    host_pattern = f"sp-*-h-{process.pid:x}-*"
    shm_dir = Path("/dev/shm")
    namespaces = {path.name.split("-", 2)[1] for path in shm_dir.glob(host_pattern)}
    forced = False
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=120)
    except subprocess.TimeoutExpired:
        forced = True

    pg_alive = False
    deadline = time.monotonic() + 5
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        if forced or time.monotonic() >= deadline:
            forced = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=10)
            kill_deadline = time.monotonic() + 10
            while True:
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                if time.monotonic() >= kill_deadline:
                    pg_alive = True
                    break
                time.sleep(0.2)
            break
        time.sleep(0.2)

    residuals = {path.name for path in shm_dir.glob(host_pattern)}
    residuals.update(path.name for token in namespaces for path in shm_dir.glob(f"sp-{token}-*"))
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    escalated = "Worker shutdown escalated to SIG" in log_text
    print(f"V4.1 shutdown exit={process.returncode} forced={forced} "
          f"escalated={escalated} pg_alive={pg_alive} shm_residuals={sorted(residuals)}",
          flush=True)
    if forced or escalated or pg_alive or residuals:
        raise RuntimeError(
            f"V4.1 shutdown incomplete: forced={forced}, escalated={escalated}, "
            f"pg_alive={pg_alive}, shm_residuals={sorted(residuals)}"
        )


@pytest.mark.parametrize("num_speculative_tokens", [0, 3], ids=["k0", "k3"])
def test_v41_dp4_http_answer(tmp_path, num_speculative_tokens):
    model_path = os.environ.get("PYPTO_DSV41_MODEL_DIR")
    if not model_path or not Path(model_path).is_dir():
        pytest.fail("PYPTO_DSV41_MODEL_DIR is not set to a model directory")
    model_dir = Path(model_path)
    prefill_tokens = int(os.environ.get("PYPTO_DSV41_PREFILL_TOKENS", "4096"))
    assert 128 <= prefill_tokens <= 4096
    max_batched_tokens = int(os.environ.get("PYPTO_DSV41_MAX_BATCHED_TOKENS", str(prefill_tokens)))
    assert prefill_tokens <= max_batched_tokens <= 4096
    prompt_tokens = int(os.environ.get("PYPTO_DSV41_PROMPT_TOKENS", str(min(8192, 3 * prefill_tokens))))
    assert prefill_tokens < prompt_tokens <= 8192
    devices = tuple(part.strip() for part in os.environ.get("TASK_DEVICE", "").split(","))
    assert len(devices) == 4 and len(set(devices)) == 4 and all(part.isdecimal() for part in devices)

    from pypto_serving.model.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(model_dir)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable, "-m", "pypto_serving.cli", "--model", str(model_dir),
        "--served-model-name", MODEL_NAME, "--backend", "npu", "--platform", "a5",
        "--devices", ",".join(devices), "--tp", "1", "--dp", "4", "--ep", "4",
        "--block-size", "128", "--max-model-len", "8320", "--max-num-seqs", "2",
        "--max-num-batched-tokens", str(max_batched_tokens), "--host", "127.0.0.1", "--port", str(port),
        "--enable-chunked-prefill", "--long-prefill-token-threshold", str(prefill_tokens),
        "--bounded-decoder-replay",
        "--show-startup-logs",
    ]
    ring_heap = os.environ.get("PYPTO_DSV41_RING_HEAP")
    if ring_heap:
        command.extend(["--ring-heap", ring_heap])
    ring_dep_pool = os.environ.get("PYPTO_DSV41_RING_DEP_POOL")
    if ring_dep_pool:
        command.extend(["--ring-dep-pool", ring_dep_pool])
    ring_task_window = os.environ.get("PYPTO_DSV41_RING_TASK_WINDOW")
    if ring_task_window:
        command.extend(["--ring-task-window", ring_task_window])
    env = os.environ.copy()
    orig_pythonpath = env.get("PYTHONPATH", "")
    probe_dir = tmp_path / "prefix-probe"
    probe_dir.mkdir()
    # Install the prefix/replay probe only in spawned serving workers, then
    # restore PYTHONPATH before PyPTO probes the isolated PTOAS interpreter
    # so sitecustomize never invalidates or bypasses the persistent JIT cache.
    # Serving spawns pypto-engine-core -> serving-worker (2 spawn hops).
    (probe_dir / "sitecustomize.py").write_text(
        "import os, sys\n"
        "if '--multiprocessing-fork' in sys.argv:\n"
        "    remaining = int(os.environ.get('_PYPTO_V41_PROBE_REMAINING', '0'))\n"
        "    if remaining > 1:\n"
        "        os.environ['_PYPTO_V41_PROBE_REMAINING'] = str(remaining - 1)\n"
        "    elif remaining == 1:\n"
        "        os.environ.pop('_PYPTO_V41_PROBE_REMAINING', None)\n"
        "        orig = os.environ.pop('_PYPTO_V41_ORIG_PYTHONPATH', None)\n"
        "        if orig:\n"
        "            os.environ['PYTHONPATH'] = orig\n"
        "        elif orig == '':\n"
        "            os.environ.pop('PYTHONPATH', None)\n"
        "        from tests.v41_prefix_probe import install\n"
        f"        install({str(probe_dir)!r})\n",
        encoding="utf-8",
    )
    env["_PYPTO_V41_ORIG_PYTHONPATH"] = orig_pythonpath
    env["_PYPTO_V41_PROBE_REMAINING"] = "2"
    repo_root = str(Path(__file__).resolve().parents[1])
    pp_parts = [str(probe_dir)]
    if repo_root not in orig_pythonpath.split(os.pathsep):
        pp_parts.append(repo_root)
    if orig_pythonpath:
        pp_parts.append(orig_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    metrics_dir = tmp_path / "decode-metrics"
    if num_speculative_tokens:
        command.extend([
            "--speculative-config",
            json.dumps({"method": "dspark", "num_speculative_tokens": num_speculative_tokens}),
        ])
        env["PYPTO_SERVING_DECODE_METRICS_DIR"] = str(metrics_dir)
    log_path = tmp_path / "server.log"
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            worker_timeout = float(env.get("PYPTO_WORKER_INIT_TIMEOUT", "0"))
            deadline = started + max(2400, worker_timeout + 120)
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"V4.1 server exited {process.returncode}; log: {log_path}")
                try:
                    with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                        if response.status == 200:
                            print(f"STARTUP_HEALTH_SECONDS {time.monotonic() - started:.3f}", flush=True)
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(2)
            else:
                pytest.fail(f"V4.1 server did not become healthy; log: {log_path}")

            question = ("What is the product of the two factors given at the beginning of the context? "
                        "Answer with the number and one sentence.")
            payload = {"model": MODEL_NAME, "messages": [{"role": "user", "content": _prompt(tokenizer, question, prompt_tokens)}],
                       "thinking": False, "max_tokens": 128, "temperature": 0.0, "top_p": 1.0, "stream": False}
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            # The first K5 request initializes the prefill and verifier Engram
            # Host windows from the checkpoint before returning any tokens.
            cold_timeout = float(os.environ.get("PYPTO_DSV41_COLD_REQUEST_TIMEOUT", "1800"))
            with OPENER.open(request, timeout=cold_timeout) as response:
                assert response.status == 200
                result = json.load(response)
            assert result["model"] == MODEL_NAME, result
            assert len(result["choices"]) == 1, result
            choice = result["choices"][0]
            answer = choice["message"]["content"]
            print("ANSWER", json.dumps({"question": question, "answer": answer,
                "usage": result["usage"], "finish_reason": choice["finish_reason"]}, ensure_ascii=False), flush=True)
            assert choice["finish_reason"] == "stop", result
            assert re.search(r"\b323\b", answer), result
            assert prompt_tokens - 96 <= result["usage"]["prompt_tokens"] <= prompt_tokens
            assert result["usage"]["prompt_tokens"] > prefill_tokens
            assert result["usage"]["completion_tokens"] > 0
            assert result["usage"]["total_tokens"] == (
                result["usage"]["prompt_tokens"] + result["usage"]["completion_tokens"]), result

            cold_answer = answer
            def repeated_answer(_):
                repeated = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
                with OPENER.open(repeated, timeout=400) as response:
                    warmed = json.load(response)
                warmed_choice = warmed["choices"][0]
                warmed_answer = warmed_choice["message"]["content"]
                print("PREFIX_AB", json.dumps({
                    "cold_answer": cold_answer, "warm_answer": warmed_answer,
                    "identical": cold_answer == warmed_answer,
                    "correct": bool(re.search(r"\b323\b", warmed_answer)),
                    "usage": warmed["usage"], "finish_reason": warmed_choice["finish_reason"],
                }, ensure_ascii=False), flush=True)
                assert warmed_choice["finish_reason"] == "stop", warmed
                assert re.search(r"\b323\b", warmed_answer), warmed
                return warmed

            repeated_answer(0)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(repeated_answer, range(2)))
            hits = re.findall(r"prefix_cache_hit_tokens=(\d+)", log_path.read_text(encoding="utf-8"))
            assert hits and max(map(int, hits)) >= 128, "repeated long prompts must reuse compressed prefix pages"

            cross_payload = {
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": _prompt(
                    tokenizer, question, prefill_tokens + 8, tag="Cross-chunk check. ")}],
                "thinking": False, "max_tokens": 128, "temperature": 0.0, "top_p": 1.0, "stream": False,
            }
            cross_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(cross_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with OPENER.open(cross_req, timeout=400) as response:
                cross = json.load(response)
            cross_choice = cross["choices"][0]
            assert cross_choice["finish_reason"] == "stop", cross
            assert re.search(r"\b323\b", cross_choice["message"]["content"]), cross
            assert prefill_tokens < cross["usage"]["prompt_tokens"] < prefill_tokens + 128, cross
            print("CROSS_CHUNK", cross["id"], cross["usage"], flush=True)

            if num_speculative_tokens:
                stochastic = dict(payload, temperature=0.7, top_p=0.9, seed=42)
                sampled_request = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(stochastic).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
                with OPENER.open(sampled_request, timeout=400) as response:
                    sampled = json.load(response)
                assert sampled["usage"]["completion_tokens"] > 1, sampled
                assert any(
                    item["request_id"] == sampled["id"] and item["proposed_drafts"] == num_speculative_tokens
                    for path in metrics_dir.glob("decode-steps.*.jsonl")
                    for line in path.read_text(encoding="utf-8").splitlines()
                    for item in json.loads(line)["requests"]
                ), f"Stochastic request {sampled['id']} did not verify a K={num_speculative_tokens} draft block"
                print(f"STOCHASTIC_K{num_speculative_tokens}", sampled["id"], sampled["usage"], flush=True)

            def concurrent_answer(index):
                number = 20 + index
                body = {"model": MODEL_NAME, "messages": [{"role": "user", "content":
                    f"What is {number} times 19? Answer with the number and one sentence."}],
                    "thinking": False, "max_tokens": 128, "temperature": 0.0, "stream": False}
                request = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
                with OPENER.open(request, timeout=400) as response:
                    result = json.load(response)
                answer = result["choices"][0]["message"]["content"]
                assert re.search(rf"\b{number * 19}\b", answer), result
                assert result["usage"]["completion_tokens"] > 0, result
                assert result["usage"]["total_tokens"] == (
                    result["usage"]["prompt_tokens"] + result["usage"]["completion_tokens"]), result
                return result

            for wave in range(2):
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(concurrent_answer, range(wave * 8, (wave + 1) * 8)))
                print("CONCURRENT_WAVE", wave, json.dumps(results, ensure_ascii=False), flush=True)

            def gsm8k_8shot_answer(item):
                index, (gsm_question, expected) = item
                body = {
                    "model": MODEL_NAME,
                    "messages": _gsm8k_8shot_messages(gsm_question),
                    "thinking": False,
                    "max_tokens": 512,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "stream": False,
                }
                request = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                req_started = time.monotonic()
                with OPENER.open(request, timeout=400) as response:
                    result = json.load(response)
                elapsed_s = round(time.monotonic() - req_started, 3)
                choice = result["choices"][0]
                content = choice["message"]["content"]
                predicted = _extract_gsm8k_answer(content)
                return {
                    "index": index,
                    "id": result["id"],
                    "expected": expected,
                    "predicted": predicted,
                    "correct": predicted == expected,
                    "finish_reason": choice["finish_reason"],
                    "usage": result["usage"],
                    "elapsed_s": elapsed_s,
                    "answer": content,
                }

            gsm8k_started = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(GSM8K_EVAL_QUESTIONS)) as pool:
                gsm8k_results = list(pool.map(gsm8k_8shot_answer, enumerate(GSM8K_EVAL_QUESTIONS)))
            gsm8k_elapsed = round(time.monotonic() - gsm8k_started, 3)
            print(
                "GSM8K_8SHOT",
                json.dumps(
                    {
                        "elapsed_s": gsm8k_elapsed,
                        "correct": sum(item["correct"] for item in gsm8k_results),
                        "total": len(gsm8k_results),
                        "results": [
                            {k: v for k, v in item.items() if k != "answer" or not item["correct"]}
                            for item in gsm8k_results
                        ],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            for item in gsm8k_results:
                assert item["finish_reason"] == "stop", item
                assert item["correct"], item
                assert item["usage"]["completion_tokens"] > 0, item
                assert item["usage"]["total_tokens"] == (
                    item["usage"]["prompt_tokens"] + item["usage"]["completion_tokens"]
                ), item
            records = [json.loads(line) for path in probe_dir.glob("pages.*.jsonl")
                       for line in path.read_text(encoding="utf-8").splitlines()]
            warm_prefills = [record for record in records if record["kind"] == "prefill"]
            assert len(warm_prefills) >= 2, records
            assert all(record["page_snapshots"] > 0 and record["unchanged"] for record in records), records
            assert all(set(record["fields"]) == {
                "compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool"}
                for record in records), records
            crossings = [request for record in warm_prefills for request in record["requests"]
                         if request["start"] < request["hit"] < request["end"]]
            if prefill_tokens > 128:
                assert crossings, records
            else:
                assert any(request["end"] == request["hit"] for record in warm_prefills
                           for request in record["requests"])
                assert any(request["start"] == request["hit"] for record in warm_prefills
                           for request in record["requests"]), records
            assert any(record["kind"] == "reset" for record in records), records
            print("PREFIX_PAGE_GUARD", json.dumps(records), flush=True)

            replay_records = [json.loads(line) for path in probe_dir.glob("replay.*.jsonl")
                              for line in path.read_text(encoding="utf-8").splitlines()]
            assert replay_records, "bounded decoder replay probe recorded no prefill dispatches"
            assert all(record["bounded_decoder_replay"] for record in replay_records), replay_records
            if prompt_tokens > prefill_tokens + 128:
                assert any(
                    sum(record["encoder_counts"]) > 0 and sum(record["decoder_counts"]) == 0
                    for record in replay_records
                ), "expected intermediate chunks to skip Decoder execution"
            assert any(
                sum(record["encoder_counts"]) > sum(record["decoder_counts"]) > 0
                and record["non_identity_ranks"]
                for record in replay_records
            ), "expected non-identity asymmetric Decoder replay rows"
            cross_chunks = [
                (record, req["partition"])
                for record in replay_records
                for req in record["requests"]
                if req["id"] == cross["id"]
            ]
            assert len(cross_chunks) >= 2, cross_chunks
            cross_decoders = [record["decoder_counts"][partition] for record, partition in cross_chunks]
            assert sum(count > 0 for count in cross_decoders) >= 2, cross_chunks
            assert sum(cross_decoders) == 128, cross_chunks
            if num_speculative_tokens:
                assert all(record["draft_counts"] is not None for record in replay_records), replay_records
                assert any(sum(record["draft_counts"]) > 0 for record in replay_records), replay_records
                if prompt_tokens > prefill_tokens + 128:
                    assert any(
                        sum(record["encoder_counts"]) > 0 and sum(record["draft_counts"]) == 0
                        for record in replay_records
                    ), "expected intermediate chunks with decoder_count=0 to write zero draft tokens"
            print("BOUNDED_REPLAY_GUARD", len(replay_records), "cross_decoders=", cross_decoders, flush=True)
        finally:
            try:
                _stop_server(process, log_path)
            finally:
                if diagnostics := os.environ.get("PYPTO_DSV41_DIAGNOSTICS_DIR"):
                    target = Path(diagnostics) / f"k{num_speculative_tokens}-{process.pid}"
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(log_path, target / "server.log")
                    for directory in (probe_dir, metrics_dir):
                        if directory.exists():
                            shutil.copytree(directory, target / directory.name, dirs_exist_ok=True)
                server_log = log_path.read_text(encoding="utf-8", errors="replace")
                startup_markers = (
                    "V4.1 kernel preparation",
                    "V4.1 distributed worker startup",
                    "V4.1 PyPTO JIT cache stats",
                    "V4.1 streamed backbone",
                    "V4.1 engram host domain",
                    "V4.1 cache and dspark setup",
                    "V4.1 resident upload",
                    "V4.1 weight sidecar",
                    "Mapped prepacked V4.1",
                    "Ignoring stale/legacy V4.1",
                    "Persistent JIT cache bypass",
                    "Worker model loaded and ready",
                )
                startup_lines = [
                    line for line in server_log.splitlines()
                    if any(marker in line for marker in startup_markers)
                ]
                if startup_lines:
                    print("\n--- V4.1 startup summary ---", flush=True)
                    print("\n".join(startup_lines), flush=True)
                print("\n--- V4.1 server log (tail) ---", flush=True)
                print(server_log[-20000:], flush=True)

    if num_speculative_tokens:
        assert any(
            request["proposed_drafts"] > 0
            for path in metrics_dir.glob("decode-steps.*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
            for request in json.loads(line)["requests"]
        ), "The HTTP request did not verify any DSpark drafts"
