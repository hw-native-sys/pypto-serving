# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for Phase 1a serving engine, reasoning parser, and tokenization pool optimizations."""

from __future__ import annotations

from pypto_serving.serving.engine.async_engine import ReplicaEngineCore
from pypto_serving.serving.reasoning import OutputParserSpec, create_output_parser
from pypto_serving.serving.sched.scheduler import Request, SchedulerOutput


class _CountingReasoningTokenizer:
    vocab = {"<think>": 90, "</think>": 91, "<eos>": 92}
    pieces = {1: "hello", 2: " ", 3: "world", 4: "!"}
    all_special_ids = (90, 91, 92)
    unk_token_id = None

    def __init__(self):
        self.get_vocab_calls = 0
        self.convert_calls = 0
        self.decode_calls = 0
        self.plain_decode_calls = 0

    def get_vocab(self):
        self.get_vocab_calls += 1
        return dict(self.vocab)

    def convert_tokens_to_ids(self, token):
        self.convert_calls += 1
        return self.vocab.get(token)

    def decode(self, ids, *, skip_special_tokens=True):
        self.decode_calls += 1
        if skip_special_tokens:
            self.plain_decode_calls += 1
        parts = []
        for token_id in ids:
            if token_id in (90, 91, 92):
                if not skip_special_tokens:
                    parts.append({90: "<think>", 91: "</think>", 92: ""}[token_id])
                continue
            parts.append(self.pieces.get(token_id, ""))
        return "".join(parts)


def test_reasoning_parser_caches_terminals_without_calling_get_vocab():
    tok = _CountingReasoningTokenizer()
    spec = OutputParserSpec("deepseek_v41", "reasoning")
    for _ in range(10):
        parser = create_output_parser(spec, tok)
        assert parser is not None
    # Uses convert_tokens_to_ids on first call and caches across requests.
    assert tok.get_vocab_calls == 0
    assert tok.convert_calls == 2
    assert tok.decode_calls == 3  # once per special terminal, cached thereafter


def test_reasoning_parser_caches_terminals_on_unhashable_dataclass_adapter():
    from dataclasses import dataclass
    import gc
    from pypto_serving.serving.reasoning import base as reasoning_base

    @dataclass
    class _UnhashableAdapter:
        inner: _CountingReasoningTokenizer
        all_special_ids: tuple[int, ...] = (90, 91, 92)

        def get_vocab(self):
            return self.inner.get_vocab()

        def decode(self, ids, *, skip_special_tokens=True):
            return self.inner.decode(ids, skip_special_tokens=skip_special_tokens)

    inner = _CountingReasoningTokenizer()
    adapter = _UnhashableAdapter(inner)
    adapter_id = id(adapter)
    spec = OutputParserSpec("deepseek_v41", "reasoning")
    for _ in range(10):
        parser = create_output_parser(spec, adapter)
        assert parser is not None
    # Unhashable @dataclass adapter (like TransformersTokenizerAdapter) must still
    # hit the cache and invoke get_vocab() only once across all requests.
    assert inner.get_vocab_calls == 1
    assert inner.decode_calls == 3
    assert adapter_id in reasoning_base._TOKENIZER_CACHE
    del parser, adapter
    gc.collect()
    assert adapter_id not in reasoning_base._TOKENIZER_CACHE


def test_tokenize_pool_does_not_starve_default_executor():
    import asyncio
    import threading
    from pypto_serving.serving.engine.async_engine import (
        _TOKENIZE_POOL_MAX_WORKERS,
        run_in_tokenize_pool,
    )

    async def _run():
        entered = threading.Barrier(_TOKENIZE_POOL_MAX_WORKERS + 1)
        release = threading.Event()
        names: list[str] = []

        def _slow_tokenize():
            names.append(threading.current_thread().name)
            entered.wait(timeout=5)
            release.wait(timeout=5)
            return 1

        tasks = [
            asyncio.create_task(run_in_tokenize_pool(_slow_tokenize))
            for _ in range(_TOKENIZE_POOL_MAX_WORKERS)
        ]
        try:
            await asyncio.to_thread(entered.wait, 5)
            # Even with every tokenize-pool worker occupied, default asyncio.to_thread
            # (used by ReplicaEngineCore._output_queue.get) stays responsive.
            pong = await asyncio.wait_for(asyncio.to_thread(lambda: "ok"), timeout=2.0)
            assert pong == "ok"
        finally:
            release.set()
            results = await asyncio.gather(*tasks)
        assert results == [1] * _TOKENIZE_POOL_MAX_WORKERS
        assert all(name.startswith("pypto-tokenize") for name in names)

    asyncio.run(_run())


def test_transformers_tokenizer_adapter_convert_tokens_and_zero_copy_encode():
    from pypto_serving.model.tokenizer import TransformersTokenizerAdapter

    raw_ids = [10, 20, 30]

    class _FakeHF:
        unk_token_id = 0
        all_special_ids = (101, 102)

        def encode(self, _text, add_special_tokens=False):
            assert add_special_tokens is False
            return raw_ids

        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
            mapping = {101: "<think>", 102: "</think>"}
            return "".join(mapping.get(i, "x") for i in ids)

        def convert_tokens_to_ids(self, token):
            return {"<think>": 101, "</think>": 102}.get(token, 0)

        def get_vocab(self):
            raise AssertionError("cold parser creation must not call get_vocab()")

    adapter = TransformersTokenizerAdapter(tokenizer=_FakeHF())
    assert adapter.encode("abc") is raw_ids
    assert adapter.convert_tokens_to_ids("<think>") == 101
    assert adapter.unk_token_id == 0
    parser = create_output_parser(OutputParserSpec("deepseek_v41", "reasoning"), adapter)
    assert parser is not None


def test_abort_request_during_pending_tokenization_skips_admission():
    import asyncio
    import threading
    from types import SimpleNamespace
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine

    async def _run():
        started = threading.Event()
        release = threading.Event()
        admitted = []

        class _StubTok:
            eos_token_id = 2
            bos_token_id = 1

            def encode(self, _text):
                started.set()
                release.wait(timeout=5)
                return [10, 11, 12]

        class _StubCore:
            def pending_token_load(self):
                return 0

            async def add_request(self, req_id, *_args, **_kwargs):
                admitted.append(req_id)
                if False:
                    yield None

            async def abort_request(self, _req_id):
                pass

        engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
        engine.tokenizer = _StubTok()
        engine.eos_token_id = 2
        engine.bos_token_id = 1
        engine._request_to_replica = {}
        engine._pending_tokenization = set()
        engine._aborted_during_tokenization = set()
        engine._route_extra_load = [0]
        engine._route_counter = 0
        engine._cores = [_StubCore()]
        engine._core_records_metrics = [True]
        engine.metrics = SimpleNamespace(
            start_request=lambda *_a, **_kw: None,
            finish_request=lambda *_a, **_kw: None,
        )

        async def _consume():
            gen = engine.add_request("req-abort", "a" * 5000, SimpleNamespace(max_new_tokens=4))
            return [item async for item in gen]

        task = asyncio.create_task(_consume())
        await asyncio.to_thread(started.wait, 5)
        await engine.abort_request("req-abort")
        release.set()
        items = await task
        assert items == []
        assert admitted == []
        assert "req-abort" not in engine._pending_tokenization
        assert "req-abort" not in engine._aborted_during_tokenization

    asyncio.run(_run())


def test_new_request_data_sends_num_prompt_tokens_not_full_prompt():
    from pypto_serving.serving.sched.scheduler import ScheduledRequest
    from pypto_serving.serving.server.ipc import decode_command, encode_command

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core._worker_known_req_ids = set()
    req = Request(request_id="long", prompt_token_ids=list(range(65536)), max_new_tokens=16)
    sr = ScheduledRequest(request=req, num_new_tokens=1024, is_prefill=True, block_ids=[0])
    cmd = core._build_step_command(SchedulerOutput(scheduled_requests=[sr]), finished_ids=[], step_id=1)
    wire = encode_command(cmd)
    decoded = decode_command(wire)
    assert decoded.new_requests[0].prompt_token_ids == []
    assert decoded.new_requests[0].prompt_length == 65536
    # Wire payload contains only the 1024-token chunk, not the 65536-token prompt.
    assert len(wire) < 8192


def test_engine_to_worker_to_a3_prefix_cache_replay_sends_hit_prefix_only(monkeypatch):
    import queue
    from types import SimpleNamespace

    from pypto_serving.serving.sched.scheduler import ScheduledRequest
    from pypto_serving.serving.server.ipc import (
        ShutdownCommand,
        decode_command,
        encode_command,
    )
    from pypto_serving.serving.server import serving_worker
    from tests.unit.model.deepseek_v41_a3.test_a3_runner import (
        _make_lightweight_prefill_runner,
    )

    # 1. Verify worker startup advertises requires_prefill_prefix_tokens via cache_capacity.
    class _FakeWorker:
        def __init__(self, *_args, **_kwargs):
            self.executor = SimpleNamespace(
                cache_group_sizes=lambda _mid: {},
                supports_async_decode_prepare=False,
                requires_prefill_prefix_tokens=True,
            )

        def init_device_and_model(self):
            return 16

        def busy_loop(self):
            pass

        def close(self):
            pass

    with monkeypatch.context() as mp:
        mp.setattr(serving_worker, "WorkerProcess", _FakeWorker)
        mp.setattr(serving_worker, "freeze_gc_heap", lambda: None)
        ready = SimpleNamespace(set=lambda: None)
        cap = [0, 0, 0]
        cfg = SimpleNamespace(
            model_id="a3",
            resolve_runtime_config=lambda: SimpleNamespace(kv_cache_groups=()),
        )
        in_q = queue.Queue()
        in_q.put(encode_command(ShutdownCommand()))
        serving_worker._worker_entry(cfg, in_q, queue.Queue(), ready, cap, None, None)
    assert cap == [16, 0, 1]

    # 2. Verify Engine sends ONLY the cached prefix slice when executor opts in and hit > 0.
    prompt = [7] * 128 + list(range(100, 116))
    req_hit = Request(request_id="a3_hit", prompt_token_ids=prompt, max_new_tokens=4)
    req_hit.prefix_cache_hit_tokens = 128
    sr_hit = ScheduledRequest(
        request=req_hit,
        num_computed_tokens=128,
        num_new_tokens=16,
        is_prefill=True,
        block_ids=[0, 1],
        block_ids_by_group={
            "window": [0, 1, 2, 3],
            "c2a": [0, 1],
            "c1a": [0, 1, 2, 3],
        },
        cache_partition=0,
    )

    # Default executor (e.g. A5) keeps prompt_token_ids empty even on a prefix hit.
    core_a5 = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core_a5._request_contexts = {}
    core_a5._worker_known_req_ids = set()
    core_a5._worker_requires_prefill_prefix_tokens = False
    cmd_a5 = core_a5._build_step_command(SchedulerOutput(scheduled_requests=[sr_hit]), [], step_id=1)
    assert cmd_a5.new_requests[0].prompt_token_ids == []
    assert cmd_a5.new_requests[0].prompt_length == 144

    # A3 opt-in executor with hit == 0 still keeps prompt_token_ids empty.
    core_a3 = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core_a3._request_contexts = {}
    core_a3._worker_known_req_ids = set()
    core_a3._worker_requires_prefill_prefix_tokens = bool(cap[2])
    req_miss = Request(request_id="a3_miss", prompt_token_ids=prompt, max_new_tokens=4)
    sr_miss = ScheduledRequest(request=req_miss, num_new_tokens=16, is_prefill=True, block_ids=[0])
    cmd_miss = core_a3._build_step_command(SchedulerOutput(scheduled_requests=[sr_miss]), [], step_id=1)
    assert cmd_miss.new_requests[0].prompt_token_ids == []
    assert cmd_miss.new_requests[0].prompt_length == 144

    # A3 opt-in executor with hit == 128 sends only the 128 prefix tokens (not all 144).
    cmd_a3 = core_a3._build_step_command(SchedulerOutput(scheduled_requests=[sr_hit]), [], step_id=2)
    decoded = decode_command(encode_command(cmd_a3))
    assert decoded.new_requests[0].prompt_token_ids == [7] * 128
    assert decoded.new_requests[0].prompt_length == 144

    # 3. Feed IPC-decoded command through WorkerProcess._make_prefill_batch into A3ModelRunner.
    worker = serving_worker.WorkerProcess.__new__(serving_worker.WorkerProcess)
    worker._req_cache = {nr.request_id: nr for nr in decoded.new_requests}
    worker.executor = SimpleNamespace(
        supports_device_embedding=True,
        requires_prefill_prefix_tokens=True,
    )
    batch = worker._make_prefill_batch(
        decoded.prefill_requests,
        SimpleNamespace(runtime=SimpleNamespace(device="cpu")),
    )
    assert batch.prompt_lens == [144]
    assert batch.prefix_token_ids == {"a3_hit": tuple([7] * 128)}
    batch.allow_device_greedy_sampling = True

    runner = _make_lightweight_prefill_runner(has_draft_cache=False, prefill_capacity=256)
    submitted_slots: list[int] = []
    runner.worker = SimpleNamespace(
        submit=lambda _prog, slot_id, *, config: (
            submitted_slots.append(slot_id),
            SimpleNamespace(result=lambda: None),
        )[1]
    )
    runner.dspark = None
    runner.extension = None
    result = runner.run_prefill_in_slot(batch, buffer_slot=0)
    assert result.sampled_token_ids.tolist() == [0]
    assert runner._requests["a3_hit"].committed == 144
    assert len(submitted_slots) == 2


def test_pipelined_worker_skips_registration_barrier_for_brand_new_request_id():
    import queue
    import threading
    from types import SimpleNamespace
    import torch

    from pypto_serving.config.types import DecodeResult
    from pypto_serving.serving.server.ipc import (
        DecodeRequest,
        NewRequestData,
        ShutdownCommand,
        StepCommand,
        decode_result,
        encode_command,
    )
    from pypto_serving.serving.server.serving_worker import WorkerProcess

    reclaim_entered = threading.Event()
    release_reclaim = threading.Event()
    brand_new_published = threading.Event()

    class _TrackingCache(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if key == "brand_new":
                brand_new_published.set()

    class _Executor:
        supports_async_decode_prepare = True
        supports_async_decode_reclaim = True
        supports_device_decode_embedding = True
        supports_device_sampling = False
        device_topk_sampling_k = 0
        supports_async_prefill_reclaim = False

        def prepare_decode(self, _model, _batch, *, buffer_slot=0):
            return object()

        def prepared_decode_requires_token(self, _prepared):
            return False

        def dispatch_prepared_decode(self, *_args):
            return object()

        def reclaim_prepared_decode(self, _pending):
            reclaim_entered.set()
            assert release_reclaim.wait(5)
            return DecodeResult(hidden_states=None, logits=torch.ones(1, 2))

    model = SimpleNamespace(runtime=SimpleNamespace(device="cpu"))
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue, worker.output_queue = queue.Queue(), queue.Queue()
    worker.profile_output_queue = None
    worker.executor = _Executor()
    worker.model_record = SimpleNamespace(runtime_model=model)
    worker.sampler = SimpleNamespace(sample=lambda *_args: 11)
    worker._req_cache = _TrackingCache(old=NewRequestData("old", [1], 0.0, 1.0, None))
    worker._last_tokens = {"old": [10]}
    thread = threading.Thread(target=worker.busy_loop)
    thread.start()
    try:
        worker.input_queue.put(encode_command(StepCommand([], [], [DecodeRequest("old", 10, 2, [])], [], 1)))
        assert reclaim_entered.wait(5)
        fresh = NewRequestData("brand_new", [], 0.0, 1.0, None, num_prompt_tokens=4)
        worker.input_queue.put(encode_command(StepCommand([fresh], [], [], [], 2)))
        # Brand-new request ID should publish into _req_cache immediately without waiting on reclaim!
        assert brand_new_published.wait(2.0), "brand-new registration stalled on unrelated reclaim"
        release_reclaim.set()
        r1 = decode_result(worker.output_queue.get(timeout=5))
        r2 = decode_result(worker.output_queue.get(timeout=5))
        assert r1.error is None and r2.error is None
    finally:
        release_reclaim.set()
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(5)
        assert not thread.is_alive()


def test_prepare_chat_offloads_structured_content_and_large_tools(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from pypto_serving.serving.server import server as server_mod
    from pypto_serving.serving.server.server import (
        ChatCompletionRequest,
        ChatMessage,
        ChatTool,
        FunctionCall,
        FunctionDefinition,
        ServingServer,
        ToolCall,
    )

    pool_calls: list[int] = []

    async def fake_pool(fn, *args, **kwargs):
        pool_calls.append(1)
        return fn(*args, **kwargs)

    monkeypatch.setattr(server_mod, "run_in_tokenize_pool", fake_pool)

    srv = ServingServer.__new__(ServingServer)
    srv._output_parser_spec = lambda _req: None
    srv._constraint_spec = lambda _req, _parser: None
    srv._apply_chat_template = lambda *args, **kwargs: "rendered"
    srv._resolve_generate_config = lambda _req: SimpleNamespace()

    # 1. Short plain string stays inline (no pool offload).
    short_req = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hello")])
    asyncio.run(srv.prepare_chat(short_req))
    assert len(pool_calls) == 0

    # 2. Structured list[dict] content with long text must offload to tokenize pool.
    structured_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content=[{"type": "text", "text": "x" * 5000}])]
    )
    asyncio.run(srv.prepare_chat(structured_req))
    assert len(pool_calls) == 1

    # 3. Large tools schema in Agent requests must offload even when message content is short.
    tools_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="call tool")],
        tools=[
            ChatTool(
                function=FunctionDefinition(
                    name="big_tool",
                    description="d" * 5000,
                    parameters={"type": "object", "properties": {}},
                )
            )
        ],
    )
    asyncio.run(srv.prepare_chat(tools_req))
    assert len(pool_calls) == 2

    # 4. Large tool_calls arguments on assistant turns must also offload.
    tool_call_req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="call_1", type="function", function=FunctionCall(name="fn", arguments="a" * 5000))],
            )
        ]
    )
    asyncio.run(srv.prepare_chat(tool_call_req))
    assert len(pool_calls) == 3
