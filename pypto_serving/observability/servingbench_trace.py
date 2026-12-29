# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exit-only Chrome JSON view of the ServingBench diagnostic ring."""

import argparse
from contextlib import asynccontextmanager, contextmanager
import heapq
import json
import logging
import os
from pathlib import Path

from . import pd_diag_transport

_LOG = logging.getLogger(__name__)
_SWITCH = "PYPTO_SERVING_PD_DIAG"


def _positive(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("N must be positive")
    return count


def add_trace_argument(parser):
    parser.add_argument(
        "--servingbench-trace", nargs="?", type=_positive, const=0, metavar="N",
        help="Enable PD diagnostics and export all or the oldest N retained records at shutdown "
             "under profile_out/servingbench/ (PD only).",
    )


def _events(records):
    events = []
    for seq, payload in records:
        row = json.loads(payload)
        start = row.get("start_ns")
        event = {
            "name": row.get("span") or row["event"], "cat": row["role"],
            "pid": row["pid"], "tid": 0, "args": {"seq": seq, "source": "pypto", "record": row},
        }
        if start is not None and row.get("end_ns", -1) >= start:
            event.update(ph="X", ts=start / 1000, dur=(row["end_ns"] - start) / 1000)
        else:
            # Durations without local bounds (including remote clocks) are observations only.
            event.update(ph="i", s="t", ts=row["emit_mono_ns"] / 1000)
        events.append(event)

    # Perfetto expects nested or disjoint slices per thread. Assign synthetic lanes
    # in timestamp order without changing the original ring order in the file.
    lanes = {}
    for event in sorted(events, key=lambda e: e["ts"]):
        if event["ph"] == "X":
            heap = lanes.setdefault(event["pid"], [])
            tid = heapq.heappop(heap)[1] if heap and heap[0][0] <= event["ts"] else len(heap) + 1
            event["tid"] = tid
            heapq.heappush(heap, (event["ts"] + event["dur"], tid))
    return events


def _export(role, limit):
    ring = pd_diag_transport._ring
    with ring.lock:
        receivers = list(ring.receivers)
    for receiver in receivers:
        receiver.join(timeout=5)
        if receiver.is_alive():
            _LOG.error("ServingBench queue did not drain, skipping incomplete trace")
            return
    records, metadata = ring.snapshot(limit)
    if not records:
        _LOG.warning("ServingBench %s ring is empty, no trace written", role)
        return
    directory = Path("profile_out/servingbench") / f"{role}-{os.getpid()}-{ring.run}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "trace.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump({"traceEvents": _events(records), "metadata": {
            "role": role, "pid": os.getpid(), **metadata,
        }}, stream, indent=2)
        stream.write("\n")
    temporary.replace(path)
    _LOG.info("Saved %d ServingBench records to %s", len(records), path.resolve())


@contextmanager
def trace_session(role, limit):
    """Enable before app creation so both the query route and spawned workers see it."""
    if limit is None:
        yield lambda app: None
        return

    previous = os.environ.get(_SWITCH)
    os.environ[_SWITCH] = "1"
    closed = False

    def close():
        nonlocal closed
        if not closed:
            closed = True
            try:
                _export(role, limit)
            except Exception:
                _LOG.exception("Could not save ServingBench trace")

    def install(app):
        original = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(application):
            try:
                async with original(application) as state:
                    yield state
            finally:
                # After producer shutdown, before Uvicorn re-raises captured signals.
                close()

        app.router.lifespan_context = lifespan

    try:
        yield install
    finally:
        close()
        if previous is None:
            os.environ.pop(_SWITCH, None)
        else:
            os.environ[_SWITCH] = previous
