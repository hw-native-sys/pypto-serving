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
    eos_token_id = 0
    bos_token_id = 1
    _vocab = {
        10: "Hello",
        11: " ",
        12: "world",
        13: "!",
        14: "STOP",
        15: " tail",
    }

    def __init__(self) -> None:
        self.decode_calls = 0

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        self.decode_calls += 1
        return "".join(self._vocab.get(t, f"<{t}>") for t in token_ids)


def test_reasoning_parser_coalesce_safe_flags():
    assert TokenReasoningParser.coalesce_safe is False
    assert DeepSeekV4ReasoningParser.coalesce_safe is True
    assert DeepSeekV4ToolParser.coalesce_safe is False


def test_detokenizer_coalesces_mtp_tokens_without_stop_strings():
    tok = _CountingTokenizer()
    engine = DetokenizerEngine(tok)
    batch = DetokStepBatch(
        registrations=(
            DetokRegistration(
                request_id="r1",
                stream=True,
                stop_strings=(),
                min_tokens=0,
                prompt_tokens=4,
                generation=1,
            ),
        ),
        items=(
            DetokTokenItem("r1", 10, 1, False, "", (10,)),
            DetokTokenItem("r1", 11, 2, False, "", (11,)),
            DetokTokenItem("r1", 12, 3, False, "", (12,)),
            DetokTokenItem("r1", 13, 4, True, "FINISHED_STOP", (13,)),
        ),
    )
    res = engine.process_batch(batch)
    assert len(res.outputs) == 1
    out = res.outputs[0]
    assert out.text == "Hello world!"
    assert out.text_delta == "Hello world!"
    assert out.completion_tokens == 4
    assert out.finished is True
    assert out.finish_reason == "FINISHED_STOP"
    # Coalescing decodes the 4 MTP tokens once incrementally + once at finalization (2 calls),
    # rather than 2 calls per token (8 calls).
    assert tok.decode_calls <= 2


def test_detokenizer_does_not_coalesce_when_stop_strings_present():
    tok = _CountingTokenizer()
    engine = DetokenizerEngine(tok)
    batch = DetokStepBatch(
        registrations=(
            DetokRegistration(
                request_id="r1",
                stream=True,
                stop_strings=("STOP",),
                min_tokens=0,
                prompt_tokens=4,
                generation=1,
            ),
        ),
        items=(
            DetokTokenItem("r1", 10, 1, False, "", (10,)),
            DetokTokenItem("r1", 14, 2, False, "", (14,)),
            DetokTokenItem("r1", 15, 3, False, "", (15,)),
        ),
    )
    res = engine.process_batch(batch)
    assert len(res.outputs) == 1
    out = res.outputs[0]
    assert out.finished is True
    assert out.hit_stop_string is True
    assert out.stop_output_count == 2
    assert out.text == "HelloSTOP"
    assert out.token_ids == (10, 14)


def _make_stub_core(monkeypatch, *, in_flight_steps: int = 0) -> tuple[ReplicaEngineCore, list]:
    tok = _CountingTokenizer()
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.config = EngineConfig(model_id="mock", model_dir="/tmp/unused")
    core.tokenizer = tok
    core._executor_fatal_error = None
    core._request_contexts = {}
    core._detok_external_broken = False
    core._detokenizer = None
    core._detok_task = None
    core._detok_registered_req_ids = set()
    core._detok_pending_releases = []
    core._detok_pending_batches = 0
    core._worker_known_req_ids = set()
    core._pending_free_ids = []
    core._worker_free_ids_by_step = {}
    core._initialization_steps = set()
    core._pending_prefilled_first_outputs = {}
    core._aligned_first_outputs_by_step = {}
    core._step_counter = in_flight_steps
    core._batch_queue = deque(
        (sid, SimpleNamespace(scheduled_requests=[], num_prefill_tokens=0))
        for sid in range(1, in_flight_steps + 1)
    )
    core._stat_logger = None
    core._deferred_publish = None
    core._step_timeout = 5.0
    published: list[tuple[str, int | None, str, bool]] = []

    def fake_admit(**kwargs):
        rid = kwargs["request_id"]
        first_tok = kwargs["first_token"]
        finished = kwargs["max_new_tokens"] <= 1
        req = SimpleNamespace(
            request_id=rid,
            prompt_token_ids=list(kwargs["prompt_token_ids"]),
            output_token_ids=[first_tok],
            num_prompt_tokens=len(kwargs["prompt_token_ids"]),
            num_prefill_tokens=len(kwargs["prompt_token_ids"]),
            stop_strings=tuple(kwargs.get("stop_strings", ())),
            min_tokens=kwargs.get("min_tokens", 0),
            temperature=0.0,
            top_p=1.0,
            top_k=None,
            seed=None,
            eos_token_id=0,
            eos_token_ids=(),
            constraint_spec=None,
            requires_initial_step=False,
            ignore_eos=False,
            num_output_placeholders=0,
            status=RequestStatus.FINISHED_LENGTH if finished else RequestStatus.RUNNING,
            is_finished=finished,
            arrival_time=0.0,
        )
        out = RequestOutput(
            request_id=rid,
            new_token_id=first_tok,
            finished=finished,
            finish_reason="FINISHED_LENGTH" if finished else "",
            num_output_tokens=1,
        )
        return req, out

    core.scheduler = SimpleNamespace(
        admit_prefilled=fake_admit,
        abort_request=lambda rid: None,
        update_from_output=lambda sched_out, toks: [],
        advance_after_schedule=lambda sched_out: None,
        finish_request=lambda rid, st: None,
    )
    core._record_scheduler_stats = lambda *_a, **_kw: None
    core._schedule_worker_free = lambda rid: None

    orig_apply = ReplicaEngineCore._apply_detok_batch_result

    def spy_apply(result, **kwargs):
        for item in result.outputs:
            published.append((item.request_id, item.new_token_id, item.text_delta, item.finished))
        return orig_apply(core, result, **kwargs)

    core._apply_detok_batch_result = spy_apply
    return core, published


def test_aligned_first_token_defers_until_prior_step_completes(monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN", "1")
    core, published = _make_stub_core(monkeypatch, in_flight_steps=2)

    async def _run():
        gen = core.add_prefilled_request(
            reservation_id="r-new",
            request_id="r-new",
            prompt_token_ids=[1, 2, 3],
            first_token=10,
            max_new_tokens=8,
            stream=True,
        )
        task = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0)
        # While steps 1 and 2 are already in-flight, first token is deferred.
        assert published == []
        assert "r-new" in core._pending_prefilled_first_outputs

        # Simulate step 1 finishing -> step 3 scheduled including r-new (bound to step 2).
        core._batch_queue.popleft()  # step 1 done, step 2 still running
        req = core._request_contexts["r-new"].request
        sched_out = SimpleNamespace(
            is_empty=False,
            rejected_requests={},
            preempted_requests=[],
            scheduled_requests=[
                SimpleNamespace(
                    request=req,
                    is_prefill=False,
                    num_computed_tokens=3,
                    num_new_tokens=1,
                    block_ids=[],
                    block_ids_by_group={},
                    cache_partition=0,
                )
            ],
            num_prefill_tokens=0,
        )
        core.scheduler.schedule = lambda **_: sched_out
        core._input_queue = SimpleNamespace(put=lambda _: None)
        assert core._try_dispatch_step() is True
        assert "r-new" not in core._pending_prefilled_first_outputs
        assert 2 in core._aligned_first_outputs_by_step
        assert published == []

        # When step 2 finishes (exact start of step 3 on device), first token publishes!
        aligned = core._aligned_first_outputs_by_step.pop(2)
        core._process_step_output(
            SimpleNamespace(scheduled_requests=[], num_prefill_tokens=0),
            {},
            defer_publish=False,
            prepended_outputs=aligned,
        )
        first_tok = await asyncio.wait_for(task, timeout=1.0)
        assert first_tok.token_id == 10
        assert first_tok.text_delta == "Hello"
        assert first_tok.finished is False
        assert published == [("r-new", 10, "Hello", False)]

        # Step 3 finishes with tokens 11, 12 -> delivered cleanly after token 10.
        req.output_token_ids.extend([11, 12])
        core.scheduler.update_from_output = lambda so, nt: [
            RequestOutput("r-new", 11, False, "", num_output_tokens=2),
            RequestOutput("r-new", 12, True, "FINISHED_STOP", num_output_tokens=3),
        ]
        core._process_step_output(
            SimpleNamespace(scheduled_requests=[], num_prefill_tokens=0),
            {"r-new": [11, 12]},
            defer_publish=False,
        )
        core._request_contexts["r-new"].worker_release_done.set()
        second_tok = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert second_tok.text_delta == " world"
        assert second_tok.text == "Hello world"
        assert second_tok.finished is True
        await gen.aclose()

    asyncio.run(_run())


def test_aligned_first_token_cleans_up_pending_on_iterator_cancel(monkeypatch):
    monkeypatch.setenv("PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN", "1")
    core, _ = _make_stub_core(monkeypatch, in_flight_steps=2)

    async def _run():
        gen = core.add_prefilled_request(
            reservation_id="r-cancel",
            request_id="r-cancel",
            prompt_token_ids=[1, 2, 3],
            first_token=10,
            max_new_tokens=8,
            stream=True,
        )
        task = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0)
        assert "r-cancel" in core._pending_prefilled_first_outputs
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await gen.aclose()
        assert "r-cancel" not in core._pending_prefilled_first_outputs

    asyncio.run(_run())


def test_aligned_first_token_emits_immediately_for_idle_finished_or_disabled(monkeypatch):
    # Case 1: max_new_tokens=1 (already finished) emits immediately even with in-flight steps.
    monkeypatch.setenv("PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN", "1")
    core, published = _make_stub_core(monkeypatch, in_flight_steps=2)

    async def _run_finished():
        outs = [
            o
            async for o in core.add_prefilled_request(
                reservation_id="r-one",
                request_id="r-one",
                prompt_token_ids=[1, 2],
                first_token=10,
                max_new_tokens=1,
                stream=True,
            )
        ]
        assert len(outs) == 1 and outs[0].finished is True and outs[0].text == "Hello"

    asyncio.run(_run_finished())
    assert len(published) == 1

    # Case 2: idle engine (0 in-flight steps) emits immediately.
    core_idle, published_idle = _make_stub_core(monkeypatch, in_flight_steps=0)

    async def _run_idle():
        gen = core_idle.add_prefilled_request(
            reservation_id="r-idle",
            request_id="r-idle",
            prompt_token_ids=[1, 2],
            first_token=10,
            max_new_tokens=8,
            stream=True,
        )
        tok = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert tok.token_id == 10
        await gen.aclose()

    asyncio.run(_run_idle())
    assert len(published_idle) == 1

    # Case 3: env disabled -> emits immediately even with in-flight steps.
    monkeypatch.setenv("PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN", "0")
    core_off, published_off = _make_stub_core(monkeypatch, in_flight_steps=2)

    async def _run_off():
        gen = core_off.add_prefilled_request(
            reservation_id="r-off",
            request_id="r-off",
            prompt_token_ids=[1, 2],
            first_token=10,
            max_new_tokens=8,
            stream=True,
        )
        tok = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert tok.token_id == 10
        await gen.aclose()

    asyncio.run(_run_off())
    assert len(published_off) == 1
