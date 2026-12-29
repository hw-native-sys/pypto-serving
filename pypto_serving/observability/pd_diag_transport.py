# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Bounded diagnostic transport for the API process and its spawned workers."""

from collections import deque
from itertools import islice
import json
import logging
import os
from queue import Empty, Full
import threading
import time
import uuid
from weakref import WeakSet

MAX_RECORD_BYTES = 64 * 1024
MAX_READ_BYTES = 4 * 1024 * 1024
_RING_BYTES = 24 * 1024 * 1024
_LOG = logging.getLogger(__name__)


class DiagnosticRing:
    def __init__(self, capacity=_RING_BYTES):
        self.capacity = capacity
        self.run = uuid.uuid4().hex
        self.records = deque()
        self.size = self.head = self.overwritten = 0
        self.lock = threading.Lock()
        self.receivers = WeakSet()

    def snapshot(self, limit):
        """Copy references to the oldest retained payloads without paging or consuming them."""
        with self.lock:
            count = len(self.records)
            records = list(islice(self.records, min(limit, count) if limit else count))
            return records, {
                "run": self.run, "head_seq": self.head, "overwritten": self.overwritten,
                "retained": count, "exported": len(records),
                "first_seq": records[0][0] if records else None,
                "last_seq": records[-1][0] if records else None,
            }

    def append(self, payload):
        with self.lock:
            self.head += 1
            self.records.append((self.head, payload))
            self.size += len(payload)
            while self.size > self.capacity:
                _, old = self.records.popleft()
                self.size -= len(old)
                self.overwritten += 1

    def read(self, run, after, limit):
        if run != self.run:
            after = 0
        with self.lock:
            head, overwritten = self.head, self.overwritten
            oldest = self.records[0][0] if self.records else head + 1
            batch = []
            size = 0
            last = after
            for seq, payload in self.records:
                if seq <= after:
                    continue
                if batch and size + len(payload) + 24 > limit:
                    break
                batch.append((seq, payload))
                last = seq
                size += len(payload) + 24
        body = b"".join(str(seq).encode() + b"\tpypto\t" + payload + b"\n" for seq, payload in batch)
        return body, {
            "X-PD-Run": self.run, "X-PD-First-Seq": str(oldest),
            "X-PD-Head-Seq": str(head), "X-PD-Last-Seq": str(last),
            "X-PD-Overwritten": str(overwritten),
        }


# Spawn starts with fresh globals. The worker entry installs its IPC queue.
_ring = DiagnosticRing()
_worker_queue = None


def set_worker_queue(queue):
    global _worker_queue
    _worker_queue = queue


def emit(row):
    # Pair clocks at the producer. Buffered spans can end well before emission.
    emit_mono_ns = time.perf_counter_ns()
    wall_ns = time.time_ns()
    payload = json.dumps(
        {**row, "emit_mono_ns": emit_mono_ns, "wall_ns": wall_ns}, separators=(",", ":"), allow_nan=False
    ).encode()
    if len(payload) > MAX_RECORD_BYTES:
        return
    if _worker_queue is None:
        _ring.append(payload)
    else:
        try:
            _worker_queue.put_nowait(payload)
        except Full:
            pass


def receive_worker_records(queue, process):
    ring = _ring

    def drain():
        try:
            while True:
                try:
                    ring.append(queue.get(timeout=0.25))
                except Empty:
                    if not process.is_alive():
                        # The feeder may have flushed between the timeout and process exit.
                        while True:
                            try:
                                ring.append(queue.get_nowait())
                            except Empty:
                                return
        except (EOFError, OSError, ValueError):
            _LOG.debug("Diagnostic worker queue closed", exc_info=True)
        finally:
            queue.close()

    receiver = threading.Thread(target=drain, name="pypto-pd-diag-recv", daemon=True)
    with ring.lock:
        ring.receivers.add(receiver)
        receiver.start()


def install_routes(app):
    if os.environ.get("PYPTO_SERVING_PD_DIAG") != "1":
        return
    from fastapi import Query
    from fastapi.responses import Response

    def lines(run: str = "", after: int = Query(0, ge=0),
              max_bytes: int = Query(MAX_READ_BYTES, gt=0, le=MAX_READ_BYTES)):
        if run and run != _ring.run:
            return Response(status_code=409, headers={"X-PD-Run": _ring.run})
        body, headers = _ring.read(run, after, max_bytes)
        return Response(body, headers=headers, media_type="text/plain")

    app.add_api_route("/pd_diag/v1/lines", lines, methods=["GET"], include_in_schema=False)
