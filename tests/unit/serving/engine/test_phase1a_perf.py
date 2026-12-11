# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for Phase 1a serving engine, reasoning parser, and detokenization optimizations."""

from __future__ import annotations

from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, _RequestContext
from pypto_serving.serving.reasoning import OutputParserSpec, create_output_parser
from pypto_serving.serving.sched.scheduler import Request, RequestOutput, SchedulerOutput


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


def test_publish_outputs_coalesces_speculative_tokens_and_skips_dead_plain_detok():
    tok = _CountingReasoningTokenizer()
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.tokenizer = tok
    core._pending_free_ids = []

    req = Request(request_id="r", prompt_token_ids=[1], max_new_tokens=10)
    req.output_token_ids.extend([1, 2, 91, 3, 4])
    ctx = _RequestContext(
        request=req,
        stream=True,
        output_parser=create_output_parser(OutputParserSpec("deepseek_v41", "reasoning"), tok),
    )
    core._request_contexts = {"r": ctx}
    tok.decode_calls = 0
    tok.plain_decode_calls = 0

    # Simulate one DSpark K=5 decode step emitting 5 accepted tokens.
    outputs = [
        RequestOutput(request_id="r", new_token_id=1, num_output_tokens=1),
        RequestOutput(request_id="r", new_token_id=2, num_output_tokens=2),
        RequestOutput(request_id="r", new_token_id=91, num_output_tokens=3),
        RequestOutput(request_id="r", new_token_id=3, num_output_tokens=4),
        RequestOutput(request_id="r", new_token_id=4, num_output_tokens=5, finished=True, finish_reason="FINISHED_LENGTH"),
    ]
    core._publish_outputs(outputs)

    # All 5 tokens from one step coalesce into 1 TokenOutput, and zero plain detok runs.
    assert ctx.queue.qsize() == 1
    assert tok.plain_decode_calls == 0
    out = ctx.queue.get_nowait()
    assert out.finished is True
    assert out.reasoning == "hello "
    assert out.text == "world!"
    assert out.reasoning_delta == "hello "
    assert out.text_delta == "world!"
    assert out.completion_tokens == 5
    assert out.token_ids == (1, 2, 91, 3, 4)
    assert out.delta_token_ids == (1, 2, 91, 3, 4)


def test_publish_outputs_does_not_coalesce_when_stop_strings_active():
    tok = _CountingReasoningTokenizer()
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.tokenizer = tok
    core._pending_free_ids = []

    finished_calls = []

    class _StubSched:
        def finish_request(self, req_id, status):
            finished_calls.append((req_id, status))

    core.scheduler = _StubSched()
    req = Request(request_id="r", prompt_token_ids=[1], max_new_tokens=10, stop_strings=("hello ",))
    req.output_token_ids.extend([1, 2, 3, 4])
    ctx = _RequestContext(request=req, stream=False)
    core._request_contexts = {"r": ctx}

    outputs = [
        RequestOutput(request_id="r", new_token_id=1, num_output_tokens=1),
        RequestOutput(request_id="r", new_token_id=2, num_output_tokens=2),
        RequestOutput(request_id="r", new_token_id=3, num_output_tokens=3),
        RequestOutput(request_id="r", new_token_id=4, num_output_tokens=4),
    ]
    core._publish_outputs(outputs)

    assert len(finished_calls) == 1
    assert req.output_token_ids == [1, 2]
    assert ctx.queue.qsize() == 1
    out = ctx.queue.get_nowait()
    assert out.finished is True
    assert out.finish_reason == "FINISHED_STOP"
    assert out.text == "hello "


def test_non_streaming_no_stop_skips_intermediate_detokenization():
    tok = _CountingReasoningTokenizer()
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.tokenizer = tok
    core._pending_free_ids = []
    req = Request(request_id="r", prompt_token_ids=[1], max_new_tokens=4)
    ctx = _RequestContext(request=req, stream=False)
    core._request_contexts = {"r": ctx}

    for i, tid in enumerate([1, 2, 3], 1):
        req.output_token_ids.append(tid)
        core._publish_outputs([RequestOutput(request_id="r", new_token_id=tid, num_output_tokens=i)])
    assert tok.decode_calls == 0
    assert ctx.queue.qsize() == 0

    req.output_token_ids.append(4)
    core._publish_outputs([
        RequestOutput(
            request_id="r", new_token_id=4, num_output_tokens=4,
            finished=True, finish_reason="FINISHED_LENGTH",
        )
    ])
    assert tok.decode_calls == 1
    assert ctx.queue.qsize() == 1
    assert ctx.queue.get_nowait().text == "hello world!"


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


def test_pipelined_worker_defers_finished_release_during_split_decode():
    import queue
    import threading
    from types import SimpleNamespace
    import torch

    from pypto_serving.config.types import DecodeResult
    from pypto_serving.serving.server.ipc import (
        DecodeRequest,
        NewRequestData,
        ReleaseResult,
        ShutdownCommand,
        StepCommand,
        StepResult,
        decode_result,
        encode_command,
    )
    from pypto_serving.serving.server.serving_worker import WorkerProcess

    reclaim1_entered = threading.Event()
    release_reclaim1 = threading.Event()
    step2_dispatched = threading.Event()
    released_calls: list[list[str]] = []
    dispatches: list[tuple[str, ...]] = []

    class _Executor:
        supports_async_decode_prepare = True
        supports_async_decode_reclaim = True
        supports_async_release_during_decode = True
        supports_device_decode_embedding = True
        supports_device_sampling = False
        device_topk_sampling_k = 0
        supports_async_prefill_reclaim = False

        def prepare_decode(self, _model, batch, *, buffer_slot=0):
            return SimpleNamespace(req_ids=tuple(batch.request_ids), slot=buffer_slot)

        def prepared_decode_requires_token(self, _prepared):
            return False

        def dispatch_prepared_decode(self, _model, batch, _prepared):
            req_ids = tuple(batch.request_ids)
            dispatches.append(req_ids)
            if req_ids == ("req",):
                step2_dispatched.set()
            return SimpleNamespace(req_ids=req_ids)

        def reclaim_prepared_decode(self, pending):
            if pending.req_ids == ("req", "old"):
                reclaim1_entered.set()
                assert release_reclaim1.wait(5)
                return DecodeResult(hidden_states=None, logits=torch.ones(2, 4))
            return DecodeResult(hidden_states=None, logits=torch.ones(1, 4))

        def release_finished_requests(self, request_ids):
            released_calls.append(list(request_ids))

    model = SimpleNamespace(runtime=SimpleNamespace(device="cpu"))
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue, worker.output_queue = queue.Queue(), queue.Queue()
    worker.profile_output_queue = None
    worker.executor = _Executor()
    worker.model_record = SimpleNamespace(runtime_model=model)
    worker.sampler = SimpleNamespace(
        sample=lambda *_args: 11,
        release_requests=lambda _ids: None,
    )
    worker._req_cache = {
        "req": NewRequestData("req", [1], 0.0, 1.0, None),
        "old": NewRequestData("old", [2], 0.0, 1.0, None),
    }
    worker._last_tokens = {"req": [10], "old": [12]}
    thread = threading.Thread(target=worker.busy_loop)
    thread.start()
    try:
        worker.input_queue.put(
            encode_command(
                StepCommand(
                    [],
                    [],
                    [DecodeRequest("req", 10, 2, []), DecodeRequest("old", 12, 2, [])],
                    [],
                    1,
                )
            )
        )
        assert reclaim1_entered.wait(5)
        worker.input_queue.put(
            encode_command(
                StepCommand(
                    [],
                    [],
                    [DecodeRequest("req", 11, 3, [])],
                    ["old"],
                    2,
                )
            )
        )
        # Step 2 must dispatch immediately without waiting for step 1's reclaim of "old".
        assert step2_dispatched.wait(2.0), "step 2 decode stalled on deferred release of old"
        assert released_calls == []
        release_reclaim1.set()

        out1 = decode_result(worker.output_queue.get(timeout=5))
        out2 = decode_result(worker.output_queue.get(timeout=5))
        out3 = decode_result(worker.output_queue.get(timeout=5))
        assert isinstance(out1, StepResult) and out1.step_id == 1 and out1.error is None
        assert isinstance(out2, ReleaseResult) and out2.request_ids == ["old"] and out2.step_id == 2
        assert isinstance(out3, StepResult) and out3.step_id == 2 and out3.error is None
        assert released_calls == [["old"]]
        assert "old" not in worker._req_cache
        assert "req" in worker._req_cache
    finally:
        release_reclaim1.set()
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(5)
        assert not thread.is_alive()
