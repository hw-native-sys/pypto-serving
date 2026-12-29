# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Garbage-collection helpers for the serving loop.

A serving process holds a large, permanently-live resident set (model weights,
compiled kernels, KV-cache block objects, tokenizer tables). CPython's cyclic
collector rescans every tracked container on each full (gen2) collection, so
those static objects add a multi-millisecond pause whenever gen2 fires — a
latency spike that can land in the middle of a decode step.

``freeze_gc_heap`` moves the post-warmup heap into the collector's permanent
generation (never rescanned), so subsequent collections only walk per-step
garbage. Call it once per process, after warmup, before serving traffic.
``gc.freeze()`` does not cross a fork/spawn boundary, so each process (engine
and worker) must call it independently.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import gc
import logging
import os
import sys
import time

logger = logging.getLogger(__name__)


def freeze_gc_heap() -> None:
    """Freeze the currently-live heap so the GC stops rescanning static objects.

    Promotes all survivors to the oldest generation, then freezes them into the
    permanent generation. Objects allocated afterward (per-request/per-step)
    are unaffected and remain collectable.
    """
    gc.collect(0)
    gc.collect(1)
    gc.collect(2)
    gc.freeze()
    logger.info("froze %d GC-tracked objects into the permanent generation", gc.get_freeze_count())


def collect_if_due(threshold: int) -> None:
    if gc.isenabled() and gc.get_count()[2] > threshold:
        gc.collect(2)


@contextmanager
def defer_full_gc(*, enabled=True, idle=None):
    """Keep young collections and a finite gen2 cap in a dedicated serving process.

    Workers check for idle on queue timeout. The PD engine has no blocking
    receive, so sample idle twice before collecting on its event loop.
    """
    thresholds = gc.get_threshold()
    if not enabled or not gc.isenabled() or not all(thresholds) or sys.version_info >= (3, 14):
        yield None
        return
    timer = None
    was_idle = False

    def poll():
        nonlocal timer, was_idle
        quiet = idle()
        if quiet and was_idle:
            collect_if_due(thresholds[2])
        was_idle = quiet
        timer = loop.call_later(0.25, poll)

    callback = maybe_attach_gc_debug_callback()
    try:
        gc.set_threshold(*thresholds[:2], min(2**31 - 1, max(thresholds[2] * 200, 2000)))
        if idle is not None:
            loop = asyncio.get_running_loop()
            timer = loop.call_later(0.25, poll)
        yield thresholds[2]
    finally:
        if timer is not None:
            timer.cancel()
        gc.set_threshold(*thresholds)
        if callback is not None:
            gc.callbacks.remove(callback)


def maybe_attach_gc_debug_callback():
    """Attach a gc.callbacks hook logging per-collection pause time.

    Enabled by ``PYPTO_SERVING_GC_DEBUG=1``. Logs, for each collection, the
    generation, elapsed milliseconds, and number of objects collected — used to
    confirm whether (and how often) gen2 collections fire under real traffic.
    """
    if os.environ.get("PYPTO_SERVING_GC_DEBUG", "0") != "1":
        return

    state = {"start_ns": 0}

    def _callback(phase: str, info: dict) -> None:
        generation = info.get("generation")
        if generation is None:
            return
        if phase == "start":
            state["start_ns"] = time.monotonic_ns()
        elif phase == "stop":
            elapsed_ms = (time.monotonic_ns() - state["start_ns"]) / 1e6
            logger.info(
                "GC gen%d took %.3fms, collected %s objects",
                generation,
                elapsed_ms,
                info.get("collected", "?"),
            )

    gc.callbacks.append(_callback)
    logger.info("attached GC debug callback (PYPTO_SERVING_GC_DEBUG=1)")
    return _callback
