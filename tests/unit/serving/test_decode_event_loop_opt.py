# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for Decode event-loop CPU optimizations."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from pypto_serving.config.types import GenerateConfig, KVCacheGroupSpec, KVCacheSpec
from pypto_serving.pd.integration import Server as PDServer
from pypto_serving.pd.protocol import Binding, Component, Continuation, Contract, Node, Topology, digest
from pypto_serving.pd.service import Service
from pypto_serving.pd.config import Config, Endpoint
from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, TokenOutput
from pypto_serving.serving.engine.detokenizer import DetokenizerEngine
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Scheduler, SchedulerConfig
from pypto_serving.serving.server.server import ServingServer


class _SimpleTokenizer:
    eos_token_id = 2

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(f"t{t}" for t in token_ids)


def test_add_prefilled_request_uses_external_detokenizer_when_ready():
    kv = KvCacheManager(enable_prefix_cache=True)
    kv.init_groups(
        (KVCacheGroupSpec("kv", (0,), KVCacheSpec(16, 16), 8, num_blocks=32),),
        max_batch_size=4,
    )
    sched = Scheduler(
        SchedulerConfig(max_num_running_reqs=4, max_num_scheduled_tokens=64, max_seq_len=128),
        kv,
    )
    tokenizer = _SimpleTokenizer()
    detok_engine = DetokenizerEngine(tokenizer)
    submitted = []

    class _FakeDetokClient:
        def is_alive(self):
            return True

        def submit_batch(self, batch):
            submitted.append(batch)

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.config = SimpleNamespace(resolve_min_tokens=lambda v: v)
    core.scheduler = sched
    core.kv_cache_manager = kv
    core.tokenizer = tokenizer
    core._request_contexts = {}
    core._worker_known_req_ids = set()
    core._pending_free_ids = []
    core._step_timeout = 5.0
    core._detokenizer = _FakeDetokClient()
    core._detok_task = SimpleNamespace(done=lambda: False)
    core._detok_external_broken = False
    core._detok_registered_req_ids = set()
    core._detok_pending_batches = 0
    core._detok_pending_releases = []

    async def run():
        kv.reserve_group_cache("r1", "r1", 32, prompt_token_count=4)
        kv.authorize_group_cache_write("r1")
        kv.commit_group_cache("r1")
        gen = core.add_prefilled_request(
            reservation_id="r1",
            request_id="r1",
            prompt_token_ids=[10, 11, 12, 13],
            first_token=99,
            max_new_tokens=1,
            stream=True,
        )
        # Advance generator to submit first_output to the external detokenizer.
        first_task = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0)
        assert len(submitted) == 1
        assert core._request_contexts["r1"].use_external_detokenizer is True
        # Deliver the detokenized result as _detok_delivery_loop would.
        result = detok_engine.process_batch(submitted[0])
        core._apply_detok_batch_result(result)
        output = await asyncio.wait_for(first_task, 2)
        assert output.finished and output.text == "t99"
        await gen.aclose()

    asyncio.run(run())


def test_ensure_group_blocks_fast_path_for_non_cacheable_sliding_pool():
    groups = (
        KVCacheGroupSpec(
            "window", (0,), KVCacheSpec(16, 16), 3, num_blocks=16,
            num_partitions=1, sliding_window=16, prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            "full", (0,), KVCacheSpec(16, 16), 32, num_blocks=64,
            num_partitions=1, sliding_window=None, prefix_cacheable=True,
        ),
    )
    kv = KvCacheManager(enable_prefix_cache=True)
    kv.init_groups(groups, max_batch_size=4)
    initial = kv.ensure_group_blocks("req", 64, copy_result=False)
    window_ids = initial["window"]
    assert len(window_ids) == 3

    # Crossing a sliding-window page boundary for a non-cacheable pool must
    # keep the same physical ring pages in place while updating logical_blocks.
    kv.ensure_group_blocks("req", 80, copy_result=False)
    # Full group grew from 4 -> 5 blocks; within that 5th block, window still wraps at 16.
    after_grow = kv.ensure_group_blocks("req", 79, copy_result=False)
    assert after_grow["window"] == window_ids
    assert kv._group_pools["window"].request_logical_blocks["req"] == 5

    # Now advance within an already-allocated full block (65..80 -> still 5 full blocks)
    # after pre-allocating full to 128 tokens, while window crosses from block 5 -> 6.
    kv.ensure_group_blocks("req", 128, copy_result=False)
    assert kv._group_pools["window"].request_logical_blocks["req"] == 8
    kv._group_pools["window"].request_logical_blocks["req"] = 6
    res = kv.ensure_group_blocks("req", 112, copy_result=False)
    assert res["window"] is kv._group_pools["window"].request_local_ids["req"]
    assert kv._group_pools["window"].request_logical_blocks["req"] == 7


def test_stream_chat_chunks_emits_bytes_compatible_with_sse():
    outputs = [
        TokenOutput(text="Hi", token_id=1, prompt_tokens=3, completion_tokens=1),
        TokenOutput(
            text="Hi!", token_id=2, finished=True, finish_reason="FINISHED_EOS",
            prompt_tokens=3, completion_tokens=2,
        ),
    ]

    class _FakeEngine:
        config = SimpleNamespace(
            model_id="test-model",
            executor_cls="",
            runtime_config=SimpleNamespace(num_speculative_tokens=0, max_seq_len=128),
        )
        tokenizer = SimpleNamespace(
            eos_token_id=2,
            apply_chat_template=lambda msgs, **kw: "prompt",
        )
        metrics = None

        async def add_request(self, *args, **kwargs):
            for out in outputs:
                yield out

    server = ServingServer(_FakeEngine(), "test-model", GenerateConfig(max_new_tokens=16))

    async def collect():
        return [
            frame
            async for frame in server._stream_chat_chunks(
                "req-1", "prompt", GenerateConfig(), "test-model",
                output_parser_spec=None, constraint_spec=None, parallel_tool_calls=True,
            )
        ]

    frames = asyncio.run(collect())
    assert all(isinstance(frame, bytes) for frame in frames)
    assert frames[-1] == b"data: [DONE]\n\n"
    parsed = [
        json.loads(frame[len(b"data: "):].strip())
        for frame in frames[:-1]
    ]
    assert parsed[0]["choices"][0]["delta"]["content"] == "Hi"
    assert parsed[1]["choices"][0]["delta"]["content"] == "!"
    assert parsed[1]["choices"][0]["finish_reason"] == "stop"
    assert parsed[2]["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    with TestClient(server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
    assert resp.status_code == 200
    assert "data: [DONE]" in resp.text


def test_pd_large_continuation_and_body_offload_matches_canonical_digest():
    config = Config((Endpoint("p", 8111, "p"),), (Endpoint("d", 8112, "d"),), log_enabled=False)
    contract = Contract("test", "model", "layout", (Component("kv", "kv", "kv"),))
    p = Node("p", "prefill", "bp", contract, "rp", Topology.for_tp(1, 1))
    d = Node("d", "decode", "bd", contract, "rd", Topology.for_tp(1, 1))
    kv = KvCacheManager(enable_prefix_cache=True)
    kv.init_groups((KVCacheGroupSpec("kv", (0,), KVCacheSpec(32, 64), 256, num_blocks=512),), max_batch_size=2)
    core = SimpleNamespace(
        kv_cache_manager=kv,
        scheduler=SimpleNamespace(requests={}),
        config=SimpleNamespace(max_num_running_reqs=4, runtime_config=SimpleNamespace(max_seq_len=16384)),
        is_ready=lambda: True,
    )
    adapter = SimpleNamespace(
        validate=lambda cfg: None,
        prefix_spec=lambda tokens, cache: SimpleNamespace(hashes={}, alignment=32),
        overlap_decode_restore=False,
        needs_prompt_history=False,
        partial_pages=False,
    )
    svc = Service(config, config.endpoint("decode"), "decode", adapter, core, None)
    svc.node = d
    svc.state_slot_capacity = 4
    svc.worker = AsyncMock(return_value={"slot": 0})

    tokens = tuple(range(5000))
    cont = Continuation(tokens, {"max_new_tokens": 16}, None, None)
    expected_cont_digest = digest(cont)

    raw_body = {"messages": [{"role": "user", "content": "x" * 40000}], "stream": True}
    binding = Binding.create(p, d, raw_body)

    async def run():
        # Verify large body digest validation via register_http(input_digest=...)
        entry = svc.register_http(binding, raw_body, input_digest=digest(raw_body))
        import msgspec

        await svc.control(
            p, (), "begin",
            dict(binding=msgspec.to_builtins(binding), continuation=msgspec.to_builtins(cont)),
        )
        assert entry.normalized_digest == expected_cont_digest
        assert PDServer.stream is not None
        await svc.abort(entry, stopped=True)

    asyncio.run(run())


def test_freeze_startup_gc_respects_threshold_and_env(monkeypatch):
    import gc
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.kv_cache_manager = SimpleNamespace(has_groups=False, blocks=[None] * 100)
    assert core._freeze_startup_gc() is False

    called = []
    monkeypatch.setattr(gc, "collect", lambda *a, **kw: called.append("collect"))
    monkeypatch.setattr(gc, "freeze", lambda: called.append("freeze"))
    set_calls = []
    monkeypatch.setattr(gc, "set_threshold", lambda *t: set_calls.append(t))
    monkeypatch.setattr(gc, "get_threshold", lambda: (700, 10, 10))
    core.kv_cache_manager = SimpleNamespace(has_groups=False, blocks=[None] * 20_000)

    monkeypatch.setenv("PYPTO_SERVING_GC_FREEZE", "0")
    assert core._freeze_startup_gc() is False
    assert called == []

    monkeypatch.setenv("PYPTO_SERVING_GC_FREEZE", "1")
    assert core._freeze_startup_gc() is True
    assert called == ["collect", "freeze"]
    assert set_calls == [(50_000, 50, 50)]
    # Repeated freeze is idempotent (no exponential Gen-2 blowup) and stop restores thresholds.
    monkeypatch.setattr(gc, "get_threshold", lambda: (50_000, 50, 50))
    unfrozen = []
    monkeypatch.setattr(gc, "unfreeze", lambda: unfrozen.append(True))
    assert core._freeze_startup_gc() is True
    assert set_calls[-1] == (50_000, 50, 50)
    core._unfreeze_startup_gc()
    assert unfrozen == [True]
    assert set_calls[-1] == (700, 10, 10)


def test_decode_soft_skew_score_preserves_long_prefixes_and_sheds_short_turns():
    from pypto_serving.model.deepseek_v41.pd import V41Adapter
    from pypto_serving.pd.load_balancing import decode_soft_skew_score

    # Partition 0 has 10 reqs (min=4, excess=2 -> penalty=16,384 tokens).
    # Partition 1 has 4 reqs (excess=0 -> penalty=0).
    # Partition 2 has 7 reqs (excess=0 -> penalty=0).
    loads = (
        [("r0_" + str(i), 0, 1024) for i in range(10)]
        + [("r1_" + str(i), 1, 1024) for i in range(4)]
        + [("r2_" + str(i), 2, 1024) for i in range(7)]
    )
    cache = SimpleNamespace(
        group_partition_count=3,
        enable_prefix_cache=True,
        enable_dplb=False,
        _next_group_partition=0,
        _group_request_partitions={rid: p for rid, p, _ in loads},
        reservations=SimpleNamespace(_group_reservations={}),
        iter_group_load=lambda: iter(loads),
    )
    score = V41Adapter.decode_score(cache, {}, SimpleNamespace())
    assert score is not None
    # Short prefix (<= 16k) on hot p0 sheds to cool p1.
    assert score(1, 0) < score(0, 12_288)
    # Long prefix (100k >> 16k) stays pinned on p0 instead of triggering a cold RDMA storm.
    assert score(0, 100_000) < score(1, 0)
    # Within balanced band (<= min+4), any prefix hit wins.
    assert score(2, 4_096) < score(1, 0)
    direct = decode_soft_skew_score(cache, {}, max_skew=4, penalty_tokens_per_excess=8192)
    assert direct(0, 12_288) == score(0, 12_288)


def test_add_prefilled_request_pre_frees_only_when_finished():
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore

    async def run():
        seen = []
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core._executor_fatal_error = None
        core._request_contexts = {}
        core._detok_registered_req_ids = set()
        core._detok_pending_batches = 0
        core.config = SimpleNamespace(resolve_min_tokens=lambda v: v)
        core._detok_external_ready = lambda: SimpleNamespace(submit_batch=lambda _b: None)

        def fake_admit(**kw):
            rid = kw["request_id"]
            req = SimpleNamespace(request_id=rid, eos_token_id=None, stop_strings=())
            out = SimpleNamespace(
                request_id=rid,
                token_id=kw["first_token"],
                finished=(rid == "r-fin"),
            )
            return req, out

        core.scheduler = SimpleNamespace(admit_prefilled=fake_admit)

        def fake_build(outputs, *, registered, pre_freed_ids):
            seen.append((outputs[0].request_id, set(pre_freed_ids)))
            return SimpleNamespace(items=(), released_ids=[]), {}

        core._build_detok_batch = fake_build

        async def empty_iter(_ctx):
            if False:
                yield None

        core._iterate_request_output = empty_iter

        for rid in ("r-cont", "r-fin"):
            gen = core.add_prefilled_request(
                reservation_id=rid,
                request_id=rid,
                prompt_token_ids=[1, 2],
                first_token=10,
                max_new_tokens=8,
            )
            async for _ in gen:
                pass
        assert seen == [("r-cont", set()), ("r-fin", {"r-fin"})]

    asyncio.run(run())
