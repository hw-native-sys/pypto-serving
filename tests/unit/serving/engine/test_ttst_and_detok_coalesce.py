# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for detokenizer MTP token coalescing and aligned prefilled first-token emission."""

from __future__ import annotations

import asyncio
from collections import deque
from types import SimpleNamespace

import pytest

from pypto_serving.serving.engine.async_engine import EngineConfig, ReplicaEngineCore
from pypto_serving.serving.engine.detokenizer import (
    DetokRegistration,
    DetokStepBatch,
    DetokTokenItem,
    DetokenizerEngine,
)
from pypto_serving.serving.reasoning.base import TokenReasoningParser
from pypto_serving.serving.reasoning.deepseek_v4_tools import DeepSeekV4ToolParser
from pypto_serving.serving.reasoning.parser import DeepSeekV4ReasoningParser
from pypto_serving.serving.sched.scheduler import RequestOutput, RequestStatus


class _CountingTokenizer:
    eos_token_id, bos_token_id = 0, 1
    _vocab = {10: "Hello", 11: " ", 12: "world", 13: "!", 14: "STOP", 15: " tail"}

    def __init__(self) -> None:
        self.decode_calls = 0

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        self.decode_calls += 1
        return "".join(self._vocab.get(t, f"<{t}>") for t in token_ids)


def test_detokenizer_mtp_coalescing_and_stop_string_guard():
    assert not TokenReasoningParser.coalesce_safe
    assert DeepSeekV4ReasoningParser.coalesce_safe
    assert not DeepSeekV4ToolParser.coalesce_safe

    tok = _CountingTokenizer()
    reg = DetokRegistration(
        request_id="r1", stream=True, stop_strings=(), min_tokens=0, prompt_tokens=4, generation=1,
    )
    res = DetokenizerEngine(tok).process_batch(DetokStepBatch(
        registrations=(reg,),
        items=(
            DetokTokenItem("r1", 10, 1, False, "", (10,)),
            DetokTokenItem("r1", 11, 2, False, "", (11,)),
            DetokTokenItem("r1", 12, 3, False, "", (12,)),
            DetokTokenItem("r1", 13, 4, True, "FINISHED_STOP", (13,)),
        ),
    ))
    out, = res.outputs
    assert (out.text, out.text_delta, out.completion_tokens, out.finished, out.finish_reason) == (
        "Hello world!", "Hello world!", 4, True, "FINISHED_STOP",
    )
    assert tok.decode_calls <= 2

    reg_stop = DetokRegistration(
        request_id="r1", stream=True, stop_strings=("STOP",), min_tokens=0, prompt_tokens=4, generation=1,
    )
    res_stop = DetokenizerEngine(_CountingTokenizer()).process_batch(DetokStepBatch(
        registrations=(reg_stop,),
        items=(
            DetokTokenItem("r1", 10, 1, False, "", (10,)),
            DetokTokenItem("r1", 14, 2, False, "", (14,)),
            DetokTokenItem("r1", 15, 3, False, "", (15,)),
        ),
    ))
    o_stop, = res_stop.outputs
    assert (o_stop.finished, o_stop.hit_stop_string, o_stop.stop_output_count) == (True, True, 2)
    assert (o_stop.text, o_stop.token_ids) == ("HelloSTOP", (10, 14))


def _make_stub_core(*, in_flight_steps: int = 0) -> tuple[ReplicaEngineCore, list]:
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.config = EngineConfig(model_id="mock", model_dir="/tmp/unused")
    core.tokenizer = _CountingTokenizer()
    core._executor_fatal_error = core._detokenizer = core._detok_task = None
    core._stat_logger = core._deferred_publish = None
    core._detok_external_broken, core._detok_pending_batches, core._step_timeout = False, 0, 5.0
    core._request_contexts, core._worker_free_ids_by_step = {}, {}
    core._detok_registered_req_ids, core._worker_known_req_ids = set(), set()
    core._initialization_steps = set()
    core._detok_pending_releases, core._pending_free_ids = [], []
    core._pending_prefilled_first_outputs, core._aligned_first_outputs_by_step = {}, {}
    core._step_counter = in_flight_steps
    core._batch_queue = deque(
        (sid, SimpleNamespace(scheduled_requests=[], num_prefill_tokens=0))
        for sid in range(1, in_flight_steps + 1)
    )
    published: list[tuple[str, int | None, str, bool]] = []

    def fake_admit(**kw):
        rid, tok, done = kw["request_id"], kw["first_token"], kw["max_new_tokens"] <= 1
        req = SimpleNamespace(
            request_id=rid, prompt_token_ids=list(kw["prompt_token_ids"]), output_token_ids=[tok],
            num_prompt_tokens=len(kw["prompt_token_ids"]), num_prefill_tokens=len(kw["prompt_token_ids"]),
            stop_strings=tuple(kw.get("stop_strings", ())), min_tokens=kw.get("min_tokens", 0),
            temperature=0.0, top_p=1.0, top_k=None, seed=None, eos_token_id=0, eos_token_ids=(),
            constraint_spec=None, requires_initial_step=False, ignore_eos=False, num_output_placeholders=0,
            status=RequestStatus.FINISHED_LENGTH if done else RequestStatus.RUNNING,
            is_finished=done, arrival_time=0.0,
        )
        return req, RequestOutput(rid, tok, done, "FINISHED_LENGTH" if done else "", num_output_tokens=1)

    core.scheduler = SimpleNamespace(
        admit_prefilled=fake_admit, abort_request=lambda _r: None, update_from_output=lambda _s, _t: [],
        advance_after_schedule=lambda _s: None, finish_request=lambda _r, _st: None,
    )
    core._record_scheduler_stats = lambda *_a, **_kw: None
    core._schedule_worker_free = lambda _r: None
    orig_apply = ReplicaEngineCore._apply_detok_batch_result

    def spy_apply(res, **kw):
        published.extend((i.request_id, i.new_token_id, i.text_delta, i.finished) for i in res.outputs)
        return orig_apply(core, res, **kw)

    core._apply_detok_batch_result = spy_apply
    return core, published


def test_aligned_first_token_defer_emit_and_cancel_cleanup(monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN", "1")
    core, published = _make_stub_core(in_flight_steps=2)

    async def _run():
        gen = core.add_prefilled_request(
            reservation_id="r-new", request_id="r-new", prompt_token_ids=[1, 2, 3],
            first_token=10, max_new_tokens=8, stream=True,
        )
        task = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0)
        assert published == [] and "r-new" in core._pending_prefilled_first_outputs

        core._batch_queue.popleft()
        req = core._request_contexts["r-new"].request
        core.scheduler.schedule = lambda **_: SimpleNamespace(
            is_empty=False, rejected_requests={}, preempted_requests=[], num_prefill_tokens=0,
            scheduled_requests=[SimpleNamespace(
                request=req, is_prefill=False, num_computed_tokens=3, num_new_tokens=1,
                block_ids=[], block_ids_by_group={}, cache_partition=0,
            )],
        )
        core._input_queue = SimpleNamespace(put=lambda _: None)
        assert core._try_dispatch_step() is True
        assert "r-new" not in core._pending_prefilled_first_outputs
        assert 2 in core._aligned_first_outputs_by_step and published == []

        empty = SimpleNamespace(scheduled_requests=[], num_prefill_tokens=0)
        aligned = core._aligned_first_outputs_by_step.pop(2)
        core._process_step_output(empty, {}, defer_publish=False, prepended_outputs=aligned)
        first = await asyncio.wait_for(task, timeout=1.0)
        assert (first.token_id, first.text_delta, first.finished) == (10, "Hello", False)
        assert published == [("r-new", 10, "Hello", False)]

        req.output_token_ids.extend([11, 12])
        core.scheduler.update_from_output = lambda _so, _nt: [
            RequestOutput("r-new", 11, False, "", num_output_tokens=2),
            RequestOutput("r-new", 12, True, "FINISHED_STOP", num_output_tokens=3),
        ]
        core._process_step_output(empty, {"r-new": [11, 12]}, defer_publish=False)
        core._request_contexts["r-new"].worker_release_done.set()
        second = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert (second.text_delta, second.text, second.finished) == (" world", "Hello world", True)
        await gen.aclose()

        gen2 = core.add_prefilled_request(
            reservation_id="r-can", request_id="r-can", prompt_token_ids=[1, 2, 3],
            first_token=10, max_new_tokens=8, stream=True,
        )
        task2 = asyncio.create_task(gen2.__anext__())
        await asyncio.sleep(0)
        assert "r-can" in core._pending_prefilled_first_outputs
        task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task2
        await gen2.aclose()
        assert "r-can" not in core._pending_prefilled_first_outputs

    asyncio.run(_run())


@pytest.mark.parametrize("env_val,in_flight,max_new", [("1", 2, 1), ("1", 0, 8), ("0", 2, 8)])
def test_aligned_first_token_emits_immediately_when_bypassed(monkeypatch, env_val, in_flight, max_new):
    monkeypatch.setenv("PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN", env_val)
    core, published = _make_stub_core(in_flight_steps=in_flight)

    async def _run():
        gen = core.add_prefilled_request(
            reservation_id="r-imm", request_id="r-imm", prompt_token_ids=[1, 2],
            first_token=10, max_new_tokens=max_new, stream=True,
        )
        tok = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert tok.token_id == 10 and tok.finished is (max_new == 1)
        await gen.aclose()

    asyncio.run(_run())
    assert len(published) == 1
