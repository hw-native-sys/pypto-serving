# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the daily V4.1 long-input benchmark script."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/daily_v41_long.py"
SPEC = importlib.util.spec_from_file_location("daily_v41_long", SCRIPT)
assert SPEC and SPEC.loader
v41 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v41)


def _write_agentx_fixture(path: Path, *, scope: str, count: int = 96, block_size: int = 64) -> None:
    blocks_128k = (131072 + block_size - 1) // block_size
    shared_prefix = [10, 20, 30, 40]
    with path.open("w", encoding="utf-8") as f:
        for idx in range(count):
            # Identical leading hash_ids across all sessions, followed by session-distinct ids.
            hashes = shared_prefix + [1000 + idx * 10000 + j for j in range(blocks_128k - len(shared_prefix))]
            record = {
                "id": f"session-{idx}",
                "block_size": block_size,
                "hash_id_scope": scope,
                "requests": [
                    {"t": 1.0, "type": "subagent", "agent_id": "sub-1", "requests": []},
                    {"in": 131072, "hash_ids": hashes},
                ],
            }
            f.write(json.dumps(record) + "\n")


class _Block:
    def __init__(self, block_hash):
        self.block_hash = block_hash


class _Pool:
    def __init__(self):
        self.request_blocks = {}
        self.hash_to_block = {("p0", b"h1"): _Block(b"h1")}
        self.blocks = [_Block(b"h1"), _Block(b"h2")]


class _Checkpoints:
    def __init__(self, *, has_owner: bool = False):
        self.checkpoints = {("p0", 128, ()): (("c2a", 0),)}
        self.pages = {("c2a", 0): {("p0", 128, ())}}
        self.owners = {"req-live": {("p0", 128, ())}} if has_owner else {}
        self.histories = {("p0", 128, ()): {}}
        self.orphans = {("c2a", 0): True}
        self.history_changed = True


def test_agent_inputs_respects_hash_id_scope_local_vs_global(tmp_path):
    local_path = tmp_path / "local.jsonl"
    global_path = tmp_path / "global.jsonl"
    _write_agentx_fixture(local_path, scope="local")
    _write_agentx_fixture(global_path, scope="global")

    local_batches, local_meta = v41.load_agent_inputs(local_path)
    local_batches_again, _ = v41.load_agent_inputs(local_path)
    assert local_batches[8000][0] == local_batches_again[8000][0]
    assert len(local_batches[8000]) == 96 and len(local_batches[131072]) == 96
    assert len(local_batches[8000][0]) == 8000 and len(local_batches[131072][0]) == 131072
    # Local scope isolates identical hash_ids per session -> 96 distinct prefixes (cold-prefix).
    assert local_batches[8000][0][:64] != local_batches[8000][1][:64]
    assert local_meta["hash_id_scopes"] == ["local"]
    assert "cold-prefix" in local_meta["assumption"]
    assert local_meta["unique_first_block_counts"]["8000"] == 96

    # Global scope preserves common prefix tokens across sessions for identical leading hash_ids.
    global_batches, global_meta = v41.load_agent_inputs(global_path)
    shared_len = 4 * 64
    assert global_batches[8000][0][:shared_len] == global_batches[8000][1][:shared_len]
    assert global_batches[8000][0][shared_len : shared_len + 64] != global_batches[8000][1][shared_len : shared_len + 64]
    assert global_meta["hash_id_scopes"] == ["global"]
    assert "shared-prefix" in global_meta["assumption"]
    assert global_meta["unique_first_block_counts"]["8000"] == 1


def test_long_prompt_reserves_headroom_inside_1m_context(tmp_path):
    class RepeatingTokenizer:
        def encode(self, text):
            if text.startswith("CTX"):
                return [7] * (v41.MAX_MODEL_LEN + 1000)
            return [1] * max(1, len(text.split()))

    doc_path = tmp_path / "longbench.json"
    doc_path.write_text(
        json.dumps(
            {
                "context": "CTX",
                "question": "What is the answer?",
                "choices": ["A1", "B2", "C3", "D4"],
            }
        ),
        encoding="utf-8",
    )
    ids = v41.long_prompt(doc_path, RepeatingTokenizer())
    assert len(ids) == v41.LONG_PROMPT_TOKENS == 1048448
    assert len(ids) + v41.OUTPUT + v41.SPECULATIVE_TOKENS < v41.MAX_MODEL_LEN

    short_path = tmp_path / "short.json"
    short_path.write_text(
        json.dumps({"context": "too short", "question": "Q", "choices": ["a", "b", "c", "d"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot fill the model context"):
        v41.long_prompt(short_path, RepeatingTokenizer())


def test_clear_prefix_resets_pools_and_group_checkpoints():
    pool = _Pool()
    checkpoints = _Checkpoints()
    core = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(_group_pools={"c2a": pool}, _group_checkpoints=checkpoints)
    )
    v41.clear_prefix(core)
    assert pool.hash_to_block == {}
    assert all(b.block_hash is None for b in pool.blocks)
    assert checkpoints.checkpoints == {}
    assert checkpoints.pages == {}
    assert checkpoints.owners == {}
    assert checkpoints.histories == {}
    assert checkpoints.orphans == {}
    assert checkpoints.history_changed is False

    pool.request_blocks["req-1"] = [0]
    with pytest.raises(RuntimeError, match="live requests"):
        v41.clear_prefix(core)

    pool.request_blocks.clear()
    core.kv_cache_manager._group_checkpoints = _Checkpoints(has_owner=True)
    with pytest.raises(RuntimeError, match="live checkpoint owners"):
        v41.clear_prefix(core)


def test_daily_measurement_windows():
    assert v41.CASES == ((8000, 24, 96, 300), (131072, 24, 96, 2700), (1048448, 1, 1, 900))


def test_measure_caps_concurrency_and_handles_deadline_cancellation():
    async def run_test():
        active = 0
        peak_active = 0
        cancelled_count = 0

        class FakeCore:
            async def add_request(self, req_id, prompt, generate, *, prompt_token_ids):
                nonlocal active, peak_active, cancelled_count
                active += 1
                peak_active = max(peak_active, active)
                try:
                    for step in range(1, v41.OUTPUT + 1):
                        await asyncio.sleep(0.002)
                        yield SimpleNamespace(completion_tokens=step)
                except asyncio.CancelledError:
                    cancelled_count += 1
                    raise
                finally:
                    active -= 1

        prompts = [v41.array("I", [1, 2, 3, 4]) for _ in range(96)]
        # Full completion bounded to concurrency=24.
        metrics, rows = await v41.measure(FakeCore(), prompts, 24, 5.0, SimpleNamespace())
        assert peak_active == 24
        assert metrics["completed"] == 96
        assert metrics["unfinished"] == 0
        assert len(rows) == 96
        assert metrics["ttft_ms"][0] is not None and metrics["tpot_ms"][0] is not None

        # Short deadline cancels in-flight requests and reports partial progress.
        cancelled_count = 0
        partial, partial_rows = await v41.measure(FakeCore(), prompts, 24, 0.03, SimpleNamespace())
        assert partial["completed"] < 96
        assert partial["unfinished"] == 96 - len(partial_rows)
        assert cancelled_count > 0

    asyncio.run(run_test())


def test_drain_core_waits_for_delayed_worker_release_ack_before_next_case():
    async def run_test():
        pool = _Pool()
        checkpoints = _Checkpoints()
        ack_timestamp: list[float] = []
        next_case_start: list[float] = []
        flush_release_event = asyncio.Event()

        class FakeCore:
            def __init__(self):
                self.kv_cache_manager = SimpleNamespace(
                    _group_pools={"c2a": pool},
                    _group_checkpoints=checkpoints,
                )
                self.scheduler = SimpleNamespace(has_work=lambda: False)
                self._batch_queue = []
                self._pending_free_ids = []
                self._worker_free_ids_by_step = {}
                self._worker_known_req_ids = set()
                self._discard_result_step_ids = set()
                self._request_contexts = {}
                self._executor_fatal_error = None
                self._worker_cleanup_fatal = False

            async def _flush_pending_frees(self):
                # Simulates async_engine._flush_pending_frees: _pending_free_ids is cleared
                # before awaiting the worker's FIFO cleanup reply.
                self._pending_free_ids.clear()
                self._worker_known_req_ids.clear()
                await flush_release_event.wait()
                ack_timestamp.append(time.perf_counter())

            async def add_request(self, req_id, prompt, generate, *, prompt_token_ids):
                if req_id.startswith("next-"):
                    next_case_start.append(time.perf_counter())
                    for step in range(1, v41.OUTPUT + 1):
                        yield SimpleNamespace(completion_tokens=step)
                    return
                # Timed-out request: pool.request_blocks is empty on abort, while a device
                # step and delayed worker release acknowledgement remain in flight.
                try:
                    self._batch_queue.append((1, "in-flight-step"))
                    self._worker_free_ids_by_step[1] = (req_id,)
                    self._worker_known_req_ids.add(req_id)
                    await asyncio.sleep(10.0)
                    yield SimpleNamespace(completion_tokens=1)
                finally:
                    # Scheduler freed pool.request_blocks immediately, but worker still runs.
                    self._pending_free_ids.append(req_id)

        core = FakeCore()
        v41.install_flush_tracker(core)

        async def delayed_worker_ack():
            await asyncio.sleep(0.04)
            core._batch_queue.clear()
            core._worker_free_ids_by_step.clear()
            flush_task = asyncio.create_task(core._flush_pending_frees())
            await asyncio.sleep(0.04)
            flush_release_event.set()
            await flush_task

        prompts = [v41.array("I", [1, 2, 3, 4])]
        metrics, _ = await v41.measure(core, prompts, 1, 0.02, SimpleNamespace())
        assert metrics["completed"] == 0
        # Pool blocks are already empty, yet the worker release ACK has not arrived.
        assert not pool.request_blocks
        ack_task = asyncio.create_task(delayed_worker_ack())
        await v41.drain_core(core, timeout=2.0, poll_interval=0.005)
        v41.clear_prefix(core)
        next_prompt = [v41.array("I", [9, 8, 7, 6])]
        # Run next case with prefix "next-" check via add_request directly through measure.
        orig_add = core.add_request

        def tag_next(req_id, *args, **kwargs):
            return orig_add("next-" + req_id, *args, **kwargs)

        core.add_request = tag_next
        next_metrics, _ = await v41.measure(core, next_prompt, 1, 1.0, SimpleNamespace())
        await ack_task
        assert next_metrics["completed"] == 1
        assert len(ack_timestamp) == 1 and len(next_case_start) == 1
        assert next_case_start[0] >= ack_timestamp[0]
        assert checkpoints.checkpoints == {}

    asyncio.run(run_test())


def test_main_defers_report_on_startup_error_and_records_full_metadata(tmp_path, monkeypatch):
    from pypto_serving.cli import main as cli_main
    from pypto_serving.model import tokenizer as tok_mod
    from pypto_serving.serving.engine import async_engine as engine_mod

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"deepseek_v4"}', encoding="utf-8")
    cann_dir = tmp_path / "cann"
    cann_dir.mkdir()
    (cann_dir / "version.info").write_text("CANN-9.3.0-test\n", encoding="utf-8")

    monkeypatch.setenv("TASK_DEVICE", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("CANN_ROOT", str(cann_dir))
    monkeypatch.delenv("PYPTO_SRC", raising=False)
    monkeypatch.setenv("PYPTO_V41_DAILY_DP8_PREPACKED_WEIGHTS", "/dp8/sidecar.safetensors")
    monkeypatch.setattr(tok_mod, "load_tokenizer", lambda path: SimpleNamespace(encode=lambda s: [1, 2]))
    monkeypatch.setattr(
        v41,
        "load_agent_inputs",
        lambda path: (
            {8000: [v41.array("I", [1, 2])], 131072: [v41.array("I", [3, 4])]},
            {
                "selection": "first_eligible_turn_per_session",
                "hash_id_scopes": ["local"],
                "assumption": "cold-prefix across sessions (test)",
                "unique_first_block_counts": {"8000": 1, "131072": 1},
            },
        ),
    )
    monkeypatch.setattr(v41, "long_prompt", lambda path, tok: v41.array("I", [5, 6]))
    monkeypatch.setattr(v41, "CASES", ((8000, 1, 1, 1), (131072, 1, 1, 1), (v41.LONG_PROMPT_TOKENS, 1, 1, 1)))
    captured_argv: list[list[str]] = []

    def fake_build_config(parsed):
        return parsed

    orig_parser = cli_main.build_parser

    def fake_parser():
        parser = orig_parser()
        orig_parse = parser.parse_args

        def wrapped_parse(argv=None):
            captured_argv.append(list(argv))
            return orig_parse(argv)

        parser.parse_args = wrapped_parse
        return parser

    monkeypatch.setattr(cli_main, "build_parser", fake_parser)
    monkeypatch.setattr(cli_main, "build_serving_engine_config", fake_build_config)

    # 1. Startup failure must NOT write an empty report.md header.
    class FailingEngine:
        def __init__(self, config, tokenizer):
            pass

        async def start(self):
            raise RuntimeError("boom on start")

        async def stop(self):
            return True

    monkeypatch.setattr(engine_mod, "AsyncLLMEngine", FailingEngine)
    fail_out = tmp_path / "out_fail"
    args_fail = SimpleNamespace(
        model=model_dir,
        output_dir=fail_out,
        agentx=tmp_path / "a.jsonl",
        longbench=tmp_path / "l.json",
    )
    with pytest.raises(RuntimeError, match="boom on start"):
        asyncio.run(v41.main(args_fail))
    assert (fail_out / "manifest.json").is_file()
    assert not (fail_out / "report.md").exists()

    # 2. Successful run writes version header, prefix cache metrics, and K3 config.
    class FakeEngine:
        def __init__(self, config, tokenizer):
            self._counters = {
                "draft_tokens": 0,
                "accepted_tokens": 0,
                "prefix_cache_queries": 0,
                "prefix_cache_query_tokens": 0,
                "prefix_cache_hits": 0,
            }
            self.metrics = SimpleNamespace(
                snapshot=lambda: {"replicas": [{"counters": dict(self._counters)}]}
            )
            self._core = SimpleNamespace(
                kv_cache_manager=SimpleNamespace(_group_pools={"c2a": _Pool()}, _group_checkpoints=_Checkpoints()),
                scheduler=SimpleNamespace(has_work=lambda: False),
                _batch_queue=[],
                _pending_free_ids=[],
                _worker_free_ids_by_step={},
                _worker_known_req_ids=set(),
                _discard_result_step_ids=set(),
                _request_contexts={},
                _executor_fatal_error=None,
                _worker_cleanup_fatal=False,
                add_request=self._add_request,
            )

        async def _add_request(self, req_id, prompt, generate, *, prompt_token_ids):
            self._counters["draft_tokens"] += 60
            self._counters["accepted_tokens"] += 30
            self._counters["prefix_cache_queries"] += 128
            self._counters["prefix_cache_query_tokens"] += 128
            self._counters["prefix_cache_hits"] += 64
            for step in range(1, v41.OUTPUT + 1):
                yield SimpleNamespace(completion_tokens=step)

        async def start(self):
            return None

        async def stop(self):
            return True

        def single_core(self):
            return self._core

    monkeypatch.setattr(engine_mod, "AsyncLLMEngine", FakeEngine)
    ok_out = tmp_path / "out_ok"
    args_ok = SimpleNamespace(
        model=model_dir,
        output_dir=ok_out,
        agentx=tmp_path / "a.jsonl",
        longbench=tmp_path / "l.json",
    )
    asyncio.run(v41.main(args_ok))

    manifest = json.loads((ok_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["revisions"]["pypto"] == "unavailable"
    assert manifest["cann_version_info"] == "CANN-9.3.0-test"
    assert manifest["prepacked_weights"] == "/dp8/sidecar.safetensors"
    assert "config.json" in manifest["model_asset_sha256"]
    assert set(manifest["package_versions"]) == {"torch", "pypto", "simpler", "ptoas"}
    for flag in ("--max-num-batched-tokens", "--long-prefill-token-threshold"):
        assert captured_argv[-1][captured_argv[-1].index(flag) + 1] == "4096"
    spec_idx = captured_argv[-1].index("--speculative-config")
    assert json.loads(captured_argv[-1][spec_idx + 1]) == {
        "method": "dspark",
        "num_speculative_tokens": 3,
    }
    assert captured_argv[-1][captured_argv[-1].index("--max-model-len") + 1] == "1048576"

    case_json = json.loads((ok_out / "8000.json").read_text(encoding="utf-8"))
    assert case_json["prefix_cache_queries"] == 128
    assert case_json["prefix_cache_query_tokens"] == 128
    assert case_json["prefix_cache_hits"] == 64
    assert case_json["prefix_cache_hit_rate"] == pytest.approx(0.5)
    assert case_json["acceptance_rate"] == pytest.approx(0.5)

    report = (ok_out / "report.md").read_text(encoding="utf-8")
    assert "chunk=4096" in report
    assert case_json["budget_s"] == 1
    assert 0 < case_json["elapsed_s"] <= 1
    assert f"{case_json['elapsed_s']:.2f} / 1 |" in report
    assert "DSpark K3" in report
    assert "CANN-9.3.0-test" in report
    assert "/dp8/sidecar.safetensors" in report
    assert "cold-prefix across sessions" in report
    assert "| Accept (%) | Prefix Hit (%) |" in report
    assert "| 50.00 | 50.00 |" in report
