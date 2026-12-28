# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host unit tests for preemption-replay chunk alignment and PD multi-EOS adoption."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec, RuntimeConfig
from pypto_serving.pd.service import Service
from pypto_serving.serving.engine.async_engine import ReplicaEngineCore, TokenOutput
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import (
    Request,
    RequestStatus,
    ScheduledRequest,
    Scheduler,
    SchedulerConfig,
    SchedulerOutput,
)


def _grouped_manager() -> KvCacheManager:
    groups = (
        KVCacheGroupSpec(
            name="main",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=16, page_size_bytes=1024),
            num_partitions=1,
            max_blocks_per_seq=16,
            prefix_cacheable=True,
        ),
    )
    manager = KvCacheManager(enable_prefix_cache=False)
    manager.initialize(RuntimeConfig(kv_cache_groups=groups), num_blocks=16, group_num_blocks={"main": 16})
    return manager


def test_preemption_replay_chunks_respect_prefill_chunk_alignment():
    manager = KvCacheManager(num_blocks=64, block_size=16, enable_prefix_cache=False)
    scheduler = Scheduler(
        SchedulerConfig(
            max_seq_len=256,
            max_num_scheduled_tokens=64,
            long_prefill_token_threshold=31,
            prefill_chunk_alignment=16,
            enable_prefix_cache=False,
        ),
        manager,
    )
    # Prompt has 20 tokens and 40 committed output tokens must be replayed
    # (num_prefill_tokens = 60). Every non-terminal replay chunk must stay
    # aligned to 16 tokens even after start + scheduled passes num_prompt_tokens.
    request = Request(
        request_id="replay",
        prompt_token_ids=list(range(20)),
        max_new_tokens=50,
        output_token_ids=list(range(100, 140)),
    )
    request.num_replay_tokens = len(request.output_token_ids)
    request.num_computed_tokens = 0
    request.status = RequestStatus.PREEMPTED
    scheduler.waiting.append(request)
    scheduler.requests[request.request_id] = request

    chunks: list[tuple[int, int]] = []
    while request.is_prefill:
        output = scheduler.schedule()
        assert len(output.scheduled_requests) == 1
        scheduled = output.scheduled_requests[0]
        chunks.append((scheduled.num_computed_tokens, scheduled.num_new_tokens))
        scheduler.update_from_output(output, {})

    assert chunks == [(0, 16), (16, 16), (32, 28)]


def test_admit_prefilled_honors_secondary_eos_token_ids():
    manager = _grouped_manager()
    scheduler = Scheduler(
        SchedulerConfig(max_num_running_reqs=4, max_num_scheduled_tokens=1024),
        manager,
    )

    # Secondary EOS on the first adopted token finishes immediately.
    res1 = manager.reserve_group_cache("res-1", "pd-eos-first", token_capacity=16, partition=0)
    manager.authorize_group_cache_write(res1.reservation_id)
    manager.commit_group_cache(res1.reservation_id)
    req1, out1 = scheduler.admit_prefilled(
        reservation_id=res1.reservation_id,
        request_id="pd-eos-first",
        prompt_token_ids=[1, 2, 3, 4],
        first_token=151645,
        max_new_tokens=8,
        eos_token_id=151643,
        eos_token_ids=(151643, 151645),
    )
    assert out1.finished is True
    assert out1.finish_reason == "FINISHED_EOS"
    assert req1.status is RequestStatus.FINISHED_EOS
    assert "pd-eos-first" not in scheduler.requests

    # Secondary EOS on a subsequent decode step also terminates the adopted request.
    res2 = manager.reserve_group_cache("res-2", "pd-eos-decode", token_capacity=16, partition=0)
    manager.authorize_group_cache_write(res2.reservation_id)
    manager.commit_group_cache(res2.reservation_id)
    req2, out2 = scheduler.admit_prefilled(
        reservation_id=res2.reservation_id,
        request_id="pd-eos-decode",
        prompt_token_ids=[1, 2, 3, 4],
        first_token=42,
        max_new_tokens=8,
        eos_token_id=151643,
        eos_token_ids=(151643, 151645),
    )
    assert out2.finished is False
    assert req2.eos_token_ids == (151643, 151645)

    step = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request=req2, num_new_tokens=1, is_prefill=False)]
    )
    outputs = scheduler.update_from_output(step, {"pd-eos-decode": [151645]})
    assert len(outputs) == 1
    assert outputs[0].finished is True
    assert outputs[0].finish_reason == "FINISHED_EOS"
    assert req2.status is RequestStatus.FINISHED_EOS


def test_add_prefilled_request_and_pd_service_outputs_forward_eos_token_ids():
    async def run() -> None:
        # 1. ReplicaEngineCore.add_prefilled_request forwards eos_token_ids to scheduler.admit_prefilled.
        manager = _grouped_manager()
        scheduler = Scheduler(
            SchedulerConfig(max_num_running_reqs=4, max_num_scheduled_tokens=1024),
            manager,
        )
        res = manager.reserve_group_cache("res-core", "req-core", token_capacity=16, partition=0)
        manager.authorize_group_cache_write(res.reservation_id)
        manager.commit_group_cache(res.reservation_id)

        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core.config = SimpleNamespace(resolve_min_tokens=lambda value: value)
        core._step_timeout = 1.0
        core._request_contexts = {}
        core._pending_free_ids = []
        core.scheduler = scheduler
        core._record_scheduler_stats = lambda *args: None
        core.tokenizer = SimpleNamespace(
            eos_token_id=151643,
            eos_token_ids=(151643, 151645),
            decode=lambda ids, **kwargs: "",
        )

        results = [
            token
            async for token in core.add_prefilled_request(
                reservation_id=res.reservation_id,
                request_id="req-core",
                prompt_token_ids=[1, 2, 3],
                first_token=151645,
                max_new_tokens=8,
                eos_token_id=151643,
                eos_token_ids=(151643, 151645),
            )
        ]
        assert len(results) == 1
        assert results[0].finished is True
        assert results[0].finish_reason == "FINISHED_EOS"

        # 2. PD Service.outputs forwards tokenizer.eos_token_ids into core.add_prefilled_request.
        captured_kwargs: dict[str, object] = {}

        async def fake_add_prefilled_request(**kwargs):
            captured_kwargs.update(kwargs)
            yield TokenOutput(token_id=151645, finished=True, finish_reason="FINISHED_EOS")

        service = Service.__new__(Service)
        service.config = SimpleNamespace(request_timeout=1.0, handoff_timeout=1.0)
        service.core = SimpleNamespace(
            tokenizer=SimpleNamespace(eos_token_id=151643, eos_token_ids=(151643, 151645)),
            add_prefilled_request=fake_add_prefilled_request,
        )
        transferred = asyncio.Event()
        transferred.set()
        source_done = asyncio.Event()
        source_done.set()
        entry = SimpleNamespace(
            transferred=transferred,
            source_done=source_done,
            deferred_commit=None,
            error=None,
            cancelled=False,
            admitted=False,
            first_token=151645,
            worker_release_ack=asyncio.Event(),
            continuation=SimpleNamespace(
                tokens=[1, 2, 3],
                config={"max_new_tokens": 8},
                parser=None,
                constraint=None,
            ),
            task=None,
        )
        service.requests = {"pd-req": entry}

        async def noop_close(_entry, _terminal):
            return None

        service.close_output = noop_close

        emitted = [item async for item in service.outputs("pd-req")]
        assert len(emitted) == 1
        assert emitted[0].finish_reason == "FINISHED_EOS"
        assert captured_kwargs["eos_token_id"] == 151643
        assert captured_kwargs["eos_token_ids"] == (151643, 151645)

    asyncio.run(run())
