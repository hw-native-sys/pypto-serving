# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import asyncio
from collections import deque
from types import SimpleNamespace

import pytest

from pypto_serving.serving.engine.async_engine import (
    ReplicaEngineCore,
    TokenOutput,
    _RequestContext,
)
from pypto_serving.serving.server.ipc import (
    StepResult,
    decode_command,
    encode_result,
)
from pypto_serving.serving.sched.scheduler import Request, RequestOutput


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reason", ["stop", "length", "eos"])
def test_prefilled_initial_terminal_token_needs_no_worker_release(stream, reason):
    async def run():
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core.config = SimpleNamespace(resolve_min_tokens=lambda value: value)
        core._step_timeout = .05
        core._request_contexts = {}
        core._pending_free_ids = []
        request = Request("initial", [1], max_new_tokens=1 if reason == "length" else 32,
            output_token_ids=[2], stop_strings=("Paris",) if reason == "stop" else ())
        output = RequestOutput("initial", new_token_id=2, num_output_tokens=1,
            finished=reason != "stop",
            finish_reason={"length": "FINISHED_LENGTH", "eos": "FINISHED_EOS"}.get(reason, ""))
        finished = []
        core.scheduler = SimpleNamespace(admit_prefilled=lambda **kwargs: (request, output),
            finish_request=lambda rid, status: finished.append(rid))
        core._record_scheduler_stats = lambda *args: None
        core.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "Paris" if ids else "")
        receipt = asyncio.Event()
        results = [token async for token in core.add_prefilled_request(reservation_id="initial",
            request_id="initial", prompt_token_ids=[1], first_token=2,
            max_new_tokens=request.max_new_tokens, stop_strings=request.stop_strings, stream=stream,
            worker_release_ack=receipt)]
        assert len(results) == 1 and results[0].finished
        assert results[0].completion_tokens == 1
        assert results[0].finish_reason == "FINISHED_" + reason.upper()
        assert finished == (["initial"] if reason == "stop" else [])
        assert not core._pending_free_ids and not core._request_contexts
        assert not receipt.is_set()  # Logical first-token completion is not a worker ACK.
    asyncio.run(run())


@pytest.mark.parametrize("case", ["ordinary", "nonstream", "empty", "aborted", "failed"])
def test_terminal_delta_never_fakes_a_release(case):
    async def run():
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core._step_timeout = 1
        receipt = None if case == "ordinary" else asyncio.Event()
        ctx = _RequestContext(Request("r", [1], max_new_tokens=2), terminal_output_queued=True,
                              stream=case != "nonstream", worker_release_ack=receipt, worker_release_step=4)
        core._request_contexts = {"r": ctx}
        ctx.queue.put_nowait(TokenOutput(finished=True, text_delta="" if case == "empty" else "end",
            finish_reason="FINISHED_ABORTED" if case == "aborted" else "FINISHED_LENGTH"))
        stream = core._iterate_request_output(ctx)
        if case == "failed":
            async def fail(_):
                raise RuntimeError("unknown transfer")
            core._cache_tiering = SimpleNamespace(wait_worker_release=fail)
            assert not (await anext(stream)).finished
            with pytest.raises(RuntimeError, match="unknown transfer"):
                await anext(stream)
            assert not receipt.is_set()
        else:
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            assert not pending.done()
            core._acknowledge_worker_frees(("r",), 4)
            assert (await pending).finished
        await stream.aclose()
        assert not core._request_contexts
    asyncio.run(run())


def test_worker_step_error_queues_finished_ids_for_executor_release():
    aborted: list[str] = []
    discarded: list[SimpleNamespace] = []
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core.scheduler = SimpleNamespace(
        abort_request=aborted.append,
        discard_scheduled_request=discarded.append,
    )
    core._pending_free_ids = []
    core._batch_queue = deque()
    core._discard_result_step_ids = set()
    contexts = {
        name: SimpleNamespace(queue=asyncio.Queue(), worker_release_done=asyncio.Event())
        for name in ("req-a", "req-b")
    }
    core._request_contexts = dict(contexts)
    scheduler_output = SimpleNamespace(
        scheduled_requests=[
            SimpleNamespace(request=SimpleNamespace(request_id="req-a")),
            SimpleNamespace(request=SimpleNamespace(request_id="req-b")),
        ]
    )

    # Error path: the failed step's result was already consumed (result_pending
    # False); no in-flight batches, so nothing to drain.
    core._handle_step_error(7, scheduler_output, result_pending=False)

    assert aborted == ["req-a", "req-b"]
    assert discarded == scheduler_output.scheduled_requests
    assert core._pending_free_ids == ["req-a", "req-b"]
    assert core._request_contexts == contexts
    for request_id in ("req-a", "req-b"):
        token = contexts[request_id].queue.get_nowait()
        assert isinstance(token, TokenOutput)
        assert token.finished is True
        assert token.finish_reason == "error"
        assert contexts[request_id].terminal_output_queued
    for ctx in contexts.values():
        ctx.worker_release_step = 8
    core._acknowledge_worker_frees(("req-a", "req-b"), 8)
    assert all(ctx.worker_release_done.is_set() for ctx in contexts.values())


def test_abort_request_schedules_worker_cleanup():
    """An aborted request must ride the next StepCommand's finished_request_ids,
    otherwise its worker-side _req_cache entry and device slots leak."""
    aborted: list[str] = []
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core.scheduler = SimpleNamespace(abort_request=aborted.append)
    core._pending_free_ids = []
    core._request_contexts = {"req-x": SimpleNamespace(
        queue=asyncio.Queue(), worker_release_done=asyncio.Event())}

    asyncio.run(core.abort_request("req-x"))

    # The terminal consumer still needs its context to receive the release ACK.
    assert aborted == ["req-x"]
    context = core._request_contexts["req-x"]
    context.worker_release_step = 1
    core._acknowledge_worker_frees(("req-x",), 1)
    assert context.worker_release_done.is_set()
    # The id is queued for worker release exactly once.
    assert core._pending_free_ids == ["req-x"]

    # Idempotent: a second abort (or an abort racing the finish path) must not
    # enqueue a duplicate free id.
    asyncio.run(core.abort_request("req-x"))
    assert core._pending_free_ids == ["req-x"]


def test_abort_request_emits_abort_token_before_scheduling_free():
    """The client-facing queue receives a FINISHED_ABORTED token on abort."""
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core.scheduler = SimpleNamespace(abort_request=lambda _req_id: None)
    core._pending_free_ids = []
    queue: asyncio.Queue = asyncio.Queue()
    core._request_contexts = {"req-y": SimpleNamespace(queue=queue)}

    asyncio.run(core.abort_request("req-y"))

    token = queue.get_nowait()
    assert isinstance(token, TokenOutput)
    assert token.finished is True
    assert token.finish_reason == "FINISHED_ABORTED"
    assert core._pending_free_ids == ["req-y"]


def test_flush_pending_frees_sends_cleanup_only_step_command(monkeypatch):
    """Aborting the last active request must not pin it on the worker: when no
    work is schedulable, _flush_pending_frees emits a cleanup-only StepCommand
    carrying the pending ids and drains the worker reply."""

    async def run_inline(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", run_inline)
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core.config = SimpleNamespace(executor_cls="PyptoQwen14BExecutor")
    core._worker_known_req_ids = {"aborted"}
    core._pending_free_ids = ["aborted"]
    core._batch_queue = deque()
    core._discard_result_step_ids = set()
    core._step_counter = 0
    core._step_timeout = 300.0

    sent: list[bytes] = []
    core._input_queue = SimpleNamespace(put=sent.append)
    # Worker replies with an empty StepResult for the cleanup-only step.
    core._output_queue = SimpleNamespace(get=lambda timeout=None: encode_result(StepResult(new_tokens={}, step_id=1)))

    asyncio.run(core._flush_pending_frees())

    # Exactly one cleanup command was sent, carrying the pending id and no work.
    assert len(sent) == 1
    cmd = decode_command(sent[0])
    assert cmd.finished_request_ids == ["aborted"]
    assert cmd.new_requests == []
    assert cmd.prefill_requests == []
    assert cmd.decode_requests == []
    # Pending list drained; known-set no longer tracks the released id.
    assert core._pending_free_ids == []
    assert "aborted" not in core._worker_known_req_ids


def test_maybe_trim_host_heap_respects_thresholds_and_resets_counter(monkeypatch):
    import pypto_serving.serving.engine.async_engine as engine_mod

    now = [100.0]
    trims: list[int] = []
    gcs: list[tuple] = []

    monkeypatch.setattr(engine_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(engine_mod, "_trim_glibc_heap", lambda: trims.append(1) or True)
    monkeypatch.setattr(engine_mod.gc, "collect", lambda *args: gcs.append(args) or 0)

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._completed_since_heap_trim = 3
    core._last_heap_trim_monotonic = 80.0

    # Below idle count threshold (3 < 4): no trim.
    assert core._maybe_trim_host_heap(idle=True) is False
    assert trims == []

    # At idle threshold (4 >= 4 and 20s >= 10s): full GC + glibc trim.
    core._completed_since_heap_trim = 4
    assert core._maybe_trim_host_heap(idle=True) is True
    assert trims == [1]
    assert gcs == [()]
    assert core._completed_since_heap_trim == 0
    assert core._last_heap_trim_monotonic == 100.0

    # Active load below elapsed threshold (32 completed, only 30s < 60s): no trim.
    core._completed_since_heap_trim = 32
    now[0] = 130.0
    assert core._maybe_trim_host_heap(idle=False) is False
    assert trims == [1]

    # Active load meeting count and elapsed thresholds: gen-1 GC + glibc trim.
    now[0] = 161.0
    assert core._maybe_trim_host_heap(idle=False) is True
    assert trims == [1, 1]
    assert gcs == [(), (1,)]
    assert core._completed_since_heap_trim == 0
    assert core._last_heap_trim_monotonic == 161.0
