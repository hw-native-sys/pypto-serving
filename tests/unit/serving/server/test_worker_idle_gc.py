# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for deferring worker gen2 GC collections until idle."""

from __future__ import annotations

import asyncio
import gc
import queue
import sys
import threading

import pytest

from pypto_serving.serving.server import serving_worker
from pypto_serving.serving.utils.gc_utils import defer_full_gc


def test_engine_collects_only_after_quiet_interval_and_removes_callback(monkeypatch):
    from unittest.mock import Mock

    loop, collect = Mock(), Mock()
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    monkeypatch.setattr(gc, "get_count", lambda: (0, 0, 11))
    monkeypatch.setattr(gc, "get_threshold", lambda: (700, 10, 10))
    monkeypatch.setattr(gc, "isenabled", lambda: True)
    monkeypatch.setattr(gc, "set_threshold", Mock())
    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(sys, "version_info", (3, 10, 18))
    monkeypatch.setenv("PYPTO_SERVING_GC_DEBUG", "1")
    callbacks = list(gc.callbacks)
    with defer_full_gc(idle=Mock(side_effect=[True, False, True, True])):
        poll = loop.call_later.call_args.args[1]
        for _ in range(3):
            poll()
        collect.assert_not_called()
        poll()
        collect.assert_called_once_with(2)
    loop.call_later.return_value.cancel.assert_called_once()
    assert gc.callbacks == callbacks
    gc.set_threshold.assert_called_with(700, 10, 10)


def _make_bare_worker() -> serving_worker.WorkerProcess:
    worker = serving_worker.WorkerProcess.__new__(serving_worker.WorkerProcess)
    worker._req_cache = {}
    return worker


def test_busy_loop_raises_gen2_threshold_and_restores_on_exit(monkeypatch):
    worker = _make_bare_worker()
    seen_thresholds: list[tuple[int, int, int]] = []
    set_calls: list[tuple[int, int, int]] = []
    current = [700, 10, 10]

    monkeypatch.setattr(gc, "isenabled", lambda: True)
    monkeypatch.setattr(gc, "get_threshold", lambda: tuple(current))

    def _set_threshold(t0, t1, t2):
        current[:] = [t0, t1, t2]
        set_calls.append((t0, t1, t2))

    monkeypatch.setattr(gc, "set_threshold", _set_threshold)
    monkeypatch.setattr(sys, "version_info", (3, 10, 18))

    def _fake_serial():
        seen_thresholds.append(tuple(current))
        raise RuntimeError("boom")

    worker._serial_busy_loop = _fake_serial
    with pytest.raises(RuntimeError, match="boom"):
        worker.busy_loop()

    assert seen_thresholds == [(700, 10, 2000)]
    assert set_calls == [(700, 10, 2000), (700, 10, 10)]


@pytest.mark.parametrize("thresholds", [(0, 10, 10), (700, 0, 10), (700, 10, 0)])
def test_busy_loop_skips_gc_override_when_any_generation_disabled(monkeypatch, thresholds):
    worker = _make_bare_worker()
    set_calls: list[tuple[int, int, int]] = []

    monkeypatch.setattr(gc, "isenabled", lambda: True)
    monkeypatch.setattr(gc, "get_threshold", lambda: thresholds)
    monkeypatch.setattr(gc, "set_threshold", lambda *args: set_calls.append(args))
    monkeypatch.setattr(sys, "version_info", (3, 10, 18))
    worker._serial_busy_loop = lambda: None

    worker.busy_loop()

    assert set_calls == []
    assert worker._idle_gc_threshold is None


def test_next_command_collects_gen2_when_idle_and_over_threshold(monkeypatch):
    worker = _make_bare_worker()
    worker._idle_gc_threshold = 10
    calls: list[float | None] = []
    collects: list[int] = []

    class _FakeQueue:
        def get(self, timeout=None):
            calls.append(timeout)
            if timeout is not None:
                raise queue.Empty
            return b"cmd"

    worker.input_queue = _FakeQueue()
    monkeypatch.setattr(gc, "isenabled", lambda: True)
    monkeypatch.setattr(gc, "get_count", lambda: (0, 0, 11))
    monkeypatch.setattr(gc, "collect", lambda gen=2: collects.append(gen))

    assert worker._next_command() == b"cmd"
    assert calls == [0.25, None]
    assert collects == [2]


def test_next_command_skips_gen2_when_requests_cached_or_in_flight(monkeypatch):
    worker = _make_bare_worker()
    worker._idle_gc_threshold = 10
    worker._pending_decode_condition = threading.Condition()
    worker._pending_decode_request_counts = {"r1": 1}
    worker._pending_prefill_request_counts = {}
    collects: list[int] = []
    attempts = {"n": 0}

    class _FakeQueue:
        def get(self, timeout=None):
            attempts["n"] += 1
            if attempts["n"] == 1:
                assert timeout == 0.25
                # Still busy because decode work is in flight.
                raise queue.Empty
            if attempts["n"] == 2:
                assert timeout == 0.25
                # Clear in-flight decode, but keep a cached request.
                worker._pending_decode_request_counts.clear()
                worker._req_cache["r1"] = object()
                raise queue.Empty
            return b"next"

    worker.input_queue = _FakeQueue()
    monkeypatch.setattr(gc, "isenabled", lambda: True)
    monkeypatch.setattr(gc, "get_count", lambda: (0, 0, 25))
    monkeypatch.setattr(gc, "collect", lambda gen=2: collects.append(gen))

    assert worker._next_command() == b"next"
    assert attempts["n"] == 3
    assert collects == []
