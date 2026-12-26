# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host unit tests preventing worker/engine hangs on fatal error paths."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest

from pypto_serving.serving.engine.async_engine import (
    ReplicaEngineCore,
    TokenOutput,
    _RequestContext,
)
from pypto_serving.serving.sched.scheduler import Request
from pypto_serving.serving.server.ipc import (
    DecodeRequest,
    ShutdownCommand,
    StepCommand,
    StepResult,
    decode_result,
    encode_command,
    encode_result,
)
from pypto_serving.serving.server.serving_worker import WorkerProcess


def _minimal_pipelined_worker(
    commands: deque[bytes],
    *,
    supports_decode_embed: bool = False,
) -> WorkerProcess:
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._req_cache = {}
    worker._accepted_output_lengths = {}
    worker._services = None
    worker._last_tokens = {}
    worker.executor = SimpleNamespace(
        supports_async_prefill_reclaim=False,
        supports_device_decode_embedding=supports_decode_embed,
        eplb_enabled=False,
    )
    worker.output_queue = queue.Queue()
    worker._next_command = commands.popleft
    worker._apply_command_lifecycle = lambda cmd, rel: None
    worker._can_split_decode_output = lambda cmd, prep: False
    worker._can_defer_finished_release = lambda cmd, prep: False
    worker._can_split_prefill_output = lambda cmd, prep: False
    worker._wait_for_pending_decode_reclaims = lambda ids: None
    worker._wait_for_pending_prefill_reclaims = lambda ids: None
    return worker


def test_pipelined_busy_loop_exits_cleanly_on_resolve_page_tables_error():
    commands = deque([
        encode_command(
            StepCommand(
                new_requests=[],
                prefill_requests=[],
                decode_requests=[],
                finished_request_ids=[],
                step_id=1,
            )
        )
    ])
    worker = _minimal_pipelined_worker(commands)

    def fail_page_tables(_cmd):
        raise RuntimeError("page table lookup failed")

    worker._resolve_step_page_tables = fail_page_tables

    captured: list[BaseException] = []

    def run_loop() -> None:
        try:
            worker._pipelined_busy_loop()
        except BaseException as exc:
            captured.append(exc)

    started = time.monotonic()
    thread = threading.Thread(target=run_loop, daemon=True)
    thread.start()
    thread.join(timeout=1.0)
    elapsed = time.monotonic() - started

    assert not thread.is_alive(), "_pipelined_busy_loop deadlocked on _resolve_step_page_tables error"
    assert elapsed < 1.0
    assert len(captured) == 1
    assert isinstance(captured[0], RuntimeError)
    assert "page table lookup failed" in str(captured[0])


def test_pipelined_prepare_error_preserves_semaphore_count_when_owned_slot_is_none(monkeypatch):
    commands = deque([
        encode_command(
            StepCommand(
                new_requests=[],
                prefill_requests=[],
                decode_requests=[],
                finished_request_ids=[],
                step_id=1,
            )
        ),
        encode_command(ShutdownCommand()),
    ])
    worker = _minimal_pipelined_worker(commands, supports_decode_embed=False)
    worker._resolve_step_page_tables = lambda cmd: None

    def fail_prepare(_cmd, buffer_slot=None):
        assert buffer_slot is None
        raise RuntimeError("prepare boom")

    worker._prepare_step_command = fail_prepare
    worker._execute_step = lambda cmd, prepared_decode=None: (
        (_ for _ in ()).throw(RuntimeError(prepared_decode.error))
        if prepared_decode is not None and prepared_decode.error is not None
        else StepResult(new_tokens={}, step_id=cmd.step_id)
    )

    created_semaphores: list[threading.Semaphore] = []
    real_semaphore = threading.Semaphore

    def spy_semaphore(value: int = 1):
        sem = real_semaphore(value)
        created_semaphores.append(sem)
        return sem

    monkeypatch.setattr(threading, "Semaphore", spy_semaphore)
    worker._pipelined_busy_loop()

    assert len(created_semaphores) == 2
    assert [sem._value for sem in created_semaphores] == [1, 1]
    result = decode_result(worker.output_queue.get_nowait())
    assert result.step_id == 1
    assert result.error == "prepare boom"


def test_pipelined_prepare_error_releases_owned_slot_when_acquired(monkeypatch):
    commands = deque([
        encode_command(
            StepCommand(
                new_requests=[],
                prefill_requests=[],
                decode_requests=[DecodeRequest(request_id="r", last_token=5, seq_len=2, block_ids=[0])],
                finished_request_ids=[],
                step_id=1,
            )
        ),
        encode_command(ShutdownCommand()),
    ])
    worker = _minimal_pipelined_worker(commands, supports_decode_embed=True)
    worker._resolve_step_page_tables = lambda cmd: None

    def fail_prepare(_cmd, buffer_slot=None):
        assert buffer_slot == 1
        raise RuntimeError("owned slot prepare boom")

    worker._prepare_step_command = fail_prepare
    worker._execute_step = lambda cmd, prepared_decode=None: (
        (_ for _ in ()).throw(RuntimeError(prepared_decode.error))
        if prepared_decode is not None and prepared_decode.error is not None
        else StepResult(new_tokens={}, step_id=cmd.step_id)
    )

    created_semaphores: list[threading.Semaphore] = []
    real_semaphore = threading.Semaphore

    def spy_semaphore(value: int = 1):
        sem = real_semaphore(value)
        created_semaphores.append(sem)
        return sem

    monkeypatch.setattr(threading, "Semaphore", spy_semaphore)
    worker._pipelined_busy_loop()

    assert len(created_semaphores) == 2
    assert [sem._value for sem in created_semaphores] == [1, 1]
    result = decode_result(worker.output_queue.get_nowait())
    assert result.step_id == 1
    assert result.error == "owned slot prepare boom"


def test_worker_cleanup_fatal_wakes_and_fails_waiting_clients_immediately():
    async def run() -> None:
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core._step_timeout = 300.0
        core._worker_cleanup_fatal = False
        core._worker_cleanup_fatal_event = None
        core._executor_fatal_error = None
        core._running = True
        core._pending_free_ids = ["waiting-release"]
        core._worker_known_req_ids = {"waiting-release", "active-req"}
        core._batch_queue = deque()
        core._discard_result_step_ids = set()
        core._step_counter = 0

        waiting_req = Request("waiting-release", [1], max_new_tokens=1)
        waiting_ack = asyncio.Event()
        waiting_ctx = _RequestContext(
            request=waiting_req,
            terminal_output_queued=True,
            worker_release_ack=waiting_ack,
        )
        waiting_ctx.queue.put_nowait(
            TokenOutput(token_id=2, finished=True, finish_reason="FINISHED_LENGTH")
        )

        active_req = Request("active-req", [1], max_new_tokens=4)
        active_ctx = _RequestContext(request=active_req)

        aborted: list[str] = []
        scheduler_requests = {"active-req": active_req}

        def abort_request(rid: str) -> None:
            aborted.append(rid)
            scheduler_requests.pop(rid, None)

        core.scheduler = SimpleNamespace(
            requests=scheduler_requests,
            abort_request=abort_request,
        )
        core._request_contexts = {
            "waiting-release": waiting_ctx,
            "active-req": active_ctx,
        }

        results: deque[bytes] = deque()
        core._input_queue = SimpleNamespace(
            put=lambda raw: results.append(
                encode_result(
                    StepResult(
                        new_tokens={},
                        error="domain release is unconfirmed",
                        executor_fatal=True,
                        step_id=1,
                    )
                )
            )
        )
        core._output_queue = SimpleNamespace(get=lambda timeout=None: results.popleft())

        waiting_consumer = asyncio.create_task(anext(core._iterate_request_output(waiting_ctx)))
        active_consumer = asyncio.create_task(anext(core._iterate_request_output(active_ctx)))
        for _ in range(4):
            await asyncio.sleep(0)
        assert not waiting_consumer.done()
        assert not active_consumer.done()

        started = time.monotonic()
        await core._flush_pending_frees()

        with pytest.raises(RuntimeError, match="domain release is unconfirmed"):
            await asyncio.wait_for(waiting_consumer, timeout=1.0)
        with pytest.raises(RuntimeError, match="domain release is unconfirmed"):
            await asyncio.wait_for(active_consumer, timeout=1.0)
        elapsed = time.monotonic() - started

        assert elapsed < 1.0
        assert core._worker_cleanup_fatal is True
        assert not waiting_ctx.worker_release_done.is_set()
        assert not waiting_ack.is_set()
        assert "waiting-release" in core._pending_free_ids
        assert aborted == ["active-req"]

        # A client arriving after _worker_cleanup_fatal is already set also fails immediately.
        late_req = Request("late-req", [1], max_new_tokens=1)
        late_ctx = _RequestContext(request=late_req, terminal_output_queued=True)
        late_ctx.queue.put_nowait(
            TokenOutput(token_id=3, finished=True, finish_reason="FINISHED_LENGTH")
        )
        core._request_contexts["late-req"] = late_ctx
        late_started = time.monotonic()
        with pytest.raises(RuntimeError, match="domain release is unconfirmed"):
            await asyncio.wait_for(anext(core._iterate_request_output(late_ctx)), timeout=1.0)
        assert time.monotonic() - late_started < 1.0

    asyncio.run(run())


def test_already_released_request_with_healthy_tiering_survives_cleanup_fatal():
    async def run() -> None:
        class _HealthyTiering:
            async def wait_worker_release(self, released: asyncio.Event) -> None:
                waiter = asyncio.create_task(released.wait())
                try:
                    await asyncio.wait((waiter,), return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not waiter.done():
                        waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)

        fatal_event = asyncio.Event()
        fatal_event.set()

        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core._step_timeout = 5.0
        core._worker_cleanup_fatal = True
        core._worker_cleanup_fatal_event = fatal_event
        core._executor_fatal_error = "unrelated later cleanup failed"
        core._cache_tiering = _HealthyTiering()

        req = Request("already-released", [1], max_new_tokens=1)
        ctx = _RequestContext(request=req, terminal_output_queued=True)
        ctx.worker_release_done.set()
        ctx.queue.put_nowait(
            TokenOutput(token_id=7, finished=True, finish_reason="FINISHED_LENGTH")
        )
        core._request_contexts = {"already-released": ctx}

        output = await asyncio.wait_for(anext(core._iterate_request_output(ctx)), timeout=1.0)
        assert output.finished is True
        assert output.token_id == 7
        assert "already-released" not in core._request_contexts

    asyncio.run(run())
