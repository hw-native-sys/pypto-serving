# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bounded Host placement diagnostics, adapted from the initial #336 collector.

The allocator serializes immutable observations into a bounded queue; only the
writer touches disk. This phase records policy load, not device execution time.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
import uuid

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _source_info() -> dict:
    """Describe the running package without invoking git in the serving process."""
    try:
        installed_version = package_version("pypto-serving")
    except PackageNotFoundError:
        installed_version = "unknown"
    return dict(
        package="pypto-serving",
        package_version=installed_version,
        python_version=sys.version.split()[0],
    )


@dataclass(frozen=True)
class DplbDfxConfig:
    level: str = "off"
    max_seconds: float = 60.0
    queue_size: int = 1024
    queue_bytes: int = 8 * 1024 * 1024
    max_event_bytes: int = 256 * 1024
    max_bytes: int = 64 * 1024 * 1024  # Per replica; the coordinator divides the capture budget.
    max_requests: int = 65536
    drain_timeout: float = 2.0

    def __post_init__(self) -> None:
        if self.level not in {"off", "load", "timing"}:
            raise ValueError("DPLB DFX level must be off, load, or timing")
        if self.level == "timing":
            raise ValueError("DPLB DFX timing is unavailable: semantic device timing is not connected")
        timeout_max = threading.TIMEOUT_MAX
        if (
            isinstance(self.max_seconds, bool)
            or not isinstance(self.max_seconds, (int, float))
            or not math.isfinite(self.max_seconds)
            or not 0 < self.max_seconds <= timeout_max
        ):
            raise ValueError("DPLB DFX max_seconds must be finite, positive and <= threading.TIMEOUT_MAX")
        if (
            isinstance(self.drain_timeout, bool)
            or not isinstance(self.drain_timeout, (int, float))
            or not math.isfinite(self.drain_timeout)
            or not 0 < self.drain_timeout <= timeout_max
        ):
            raise ValueError("DPLB DFX drain_timeout must be finite, positive and <= threading.TIMEOUT_MAX")
        for name in ("queue_size", "queue_bytes", "max_event_bytes", "max_bytes", "max_requests"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"DPLB DFX {name} must be a positive integer")


class _Sink:
    """Byte- and count-bounded output with a final status outside the data queue."""

    def __init__(self, path: Path, config: DplbDfxConfig, metadata: dict):
        self.path = path
        self.config = config
        self.metadata = metadata
        self.queue: queue.Queue = queue.Queue(maxsize=config.queue_size)
        self.lock = threading.Lock()
        self.closed = False
        self.done = threading.Event()
        self.error: str | None = None
        self.stop_reason: str | None = None
        self.attempted: Counter = Counter()
        self.written: Counter = Counter()
        self.dropped: Counter = Counter()
        self.bytes_written = 0
        self.queued_bytes = 0
        # Raw events are intentionally queued before JSON serialization. Keep
        # a conservative reservation per event so moving serialization off the
        # producer thread cannot make the in-memory queue unbounded by bytes.
        self._reserved_queue_bytes = 0
        self._event_reservation = min(config.max_event_bytes, config.queue_bytes)
        self.peak_queued_bytes = 0
        self.final_fields: dict = {}
        self.thread = threading.Thread(target=self._write, name="dplb-dfx-writer", daemon=True)
        self.thread.start()

    def put(self, event: dict) -> bool:
        kind = event["event"]
        with self.lock:
            self.attempted[kind] += 1
            if self.closed or self.error:
                self.dropped["closed_or_io_error"] += 1
                return False
            if (
                self._reserved_queue_bytes + self._event_reservation > self.config.queue_bytes
            ):
                self.dropped["queue_bytes"] += 1
                return False
            self._reserved_queue_bytes += self._event_reservation
        # Producers may reuse nested observation/group structures immediately
        # after emit() (for example, prefix_lookup is enriched into the later
        # placement_commit event). Snapshot before handing the object to the
        # writer thread so events cannot acquire later mutations.
        try:
            snapshot = copy.deepcopy(event)
        except Exception:
            with self.lock:
                self._reserved_queue_bytes -= self._event_reservation
                self.dropped["serialization"] += 1
            return False
        with self.lock:
            if self.closed or self.error:
                self._reserved_queue_bytes -= self._event_reservation
                self.dropped["closed_or_io_error"] += 1
                return False
            try:
                self.queue.put_nowait((kind, snapshot))
            except queue.Full:
                self._reserved_queue_bytes -= self._event_reservation
                self.dropped["queue_full"] += 1
                return False
            return True

    def seal(self, reason: str, **fields) -> None:
        with self.lock:
            if not self.closed:
                if self.stop_reason is None or reason == "profile_control_failed":
                    self.stop_reason = reason
                self.final_fields = fields
                self.closed = True

    def close(self, timeout: float = 2.0) -> bool:
        self.seal("shutdown")
        return self.done.wait(timeout)

    def _write(self) -> None:
        created = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("xb") as stream:
                created = True
                while True:
                    try:
                        kind, event = self.queue.get(timeout=0.05)
                    except queue.Empty:
                        with self.lock:
                            if (
                                self.closed
                                and self.queued_bytes == 0
                                and self._reserved_queue_bytes == 0
                                and self.queue.empty()
                            ):
                                break
                        continue
                    try:
                        data = (
                            json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n"
                        ).encode()
                    except (TypeError, ValueError, OverflowError):
                        with self.lock:
                            self.dropped["serialization"] += 1
                            self._reserved_queue_bytes -= self._event_reservation
                        continue
                    with self.lock:
                        self.queued_bytes += len(data)
                        self.peak_queued_bytes = max(self.peak_queued_bytes, self.queued_bytes)
                        if len(data) > self.config.max_event_bytes:
                            self.dropped["event_bytes"] += 1
                            self.queued_bytes -= len(data)
                            self._reserved_queue_bytes -= self._event_reservation
                            continue
                        if self.bytes_written + self.queued_bytes > self.config.max_bytes:
                            self.dropped["output_bytes"] += 1
                            self.stop_reason = "output_bytes"
                            self.queued_bytes -= len(data)
                            self._reserved_queue_bytes -= self._event_reservation
                            continue
                        if self.queued_bytes > self.config.queue_bytes:
                            self.dropped["queue_bytes"] += 1
                            self.queued_bytes -= len(data)
                            self._reserved_queue_bytes -= self._event_reservation
                            continue
                    stream.write(data)
                    with self.lock:
                        self.queued_bytes -= len(data)
                        self._reserved_queue_bytes -= self._event_reservation
                        self.bytes_written += len(data)
                        self.written[kind] += 1
        except Exception as exc:
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.closed = True
                self.stop_reason = "io_error"
            logger.warning("DPLB DFX output failed: %s", exc)
        finally:
            try:
                if created:
                    self._write_manifest()
            finally:
                self.done.set()

    def _write_manifest(self) -> None:
        with self.lock:
            status = dict(
                self.metadata | self.final_fields,
                stop_reason=self.stop_reason,
                attempted=dict(self.attempted),
                written=dict(self.written),
                dropped=dict(self.dropped),
                bytes_written=self.bytes_written,
                queued_bytes=self.queued_bytes,
                peak_queued_bytes=self.peak_queued_bytes,
                error=self.error,
                complete=not self.error
                and not self.dropped
                and self.queued_bytes == 0
                and self.attempted == self.written
                and self.stop_reason != "profile_control_failed"
                and not self.final_fields.get("untracked_requests", 0)
                and not self.final_fields.get("open_request_count", 0)
                and not self.final_fields.get("drain_timeout", False)
                and not self.final_fields.get("diagnostic_failures")
                and not self.final_fields.get("runtime_coverage", {}).get("missing_step_ids")
                and self.final_fields.get("runtime_coverage", {}).get("verdict") != "partial",
            )
        try:
            target = self.path.with_suffix(".manifest.json")
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(target)
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            logger.warning("DPLB DFX manifest could not be written: %s", exc)


class DplbDfxRecorder:
    """One capture per replica, with bounded identities for live requests.

    Admission epochs survive nonterminal owner releases (preemption/fallback).
    Terminal events retire identities, so reusing a client request ID is safe.
    No worker command mirrors or device durations are claimed by this collector.
    """

    def __init__(self, config: DplbDfxConfig, output: Path, replica: int = 0):
        self.config = config
        self.output = Path(output)
        self.replica = replica
        self.instance = uuid.uuid4().hex
        self.source = _source_info()
        try:
            self.clock_instance = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        except OSError:
            self.clock_instance = self.instance
        self.capture_id: str | None = None
        self.sink: _Sink | None = None
        self._active = False
        self._profile_start_pending = False
        self._profile_stop_pending = False
        self._profile_failed = False
        self._pending_end: tuple[str, dict] | None = None
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._requests: dict[str, dict] = {}
        self._request_counter = 0
        self._decision_counter = 0
        self._sequence = 0
        self._started_ns = 0
        self._untracked_requests = 0
        self._coverage: dict[str, object] = {}
        self._planned_step_ids: set[int] = set()
        self._observed_step_ids: set[int] = set()
        self._draining = False
        self._draining_step_ids: set[int] = set()
        self._drain_stop_reason: str | None = None
        self._drain_fields: dict = {}
        self._drain_timer: threading.Timer | None = None
        self._drain_token = 0
        self._drain_complete = threading.Event()
        self._drain_complete.set()
        self._counter_snapshot: Callable[[], dict | None] | None = None
        self._diagnostic_failures: list[dict] = []

    @property
    def capturing(self) -> bool:
        if not self._active and not self._draining:
            return False
        with self._lock:
            if (self._active or self._draining) and self.sink is not None:
                if self._draining:
                    self._maybe_complete_drain()
                    return self._draining
                if self.sink.error or self.sink.stop_reason:
                    self._seal(self.sink.stop_reason or "io_error")
                elif time.monotonic_ns() - self._started_ns >= self.config.max_seconds * 1e9:
                    self.stop(reason="duration")
            return self._active or self._draining

    @property
    def ready_for_capture(self) -> bool:
        with self._lock:
            return (not self.capturing and self.config.level != "off"
                    and self._pending_end is None and (self.sink is None or self.sink.done.is_set()))

    @property
    def accepting_new_events(self) -> bool:
        if not self._active and not self._draining:
            return False
        return self.capturing and self._active

    def captures_request_lifecycle(self, request_id: str) -> bool:
        with self._lock:
            return self.capturing and (self._active or request_id in self._requests)

    def start(
        self, capture_id: str | None = None, *,
        counter_snapshot: Callable[[], dict | None] | None = None, **metadata,
    ) -> bool:
        with self._lock:
            if not self.ready_for_capture:
                return False
            capture_id = capture_id or uuid.uuid4().hex
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", capture_id):
                raise ValueError("Invalid DPLB DFX capture ID")
            self.capture_id = capture_id
            self._profile_failed = False
            self._requests.clear()
            self._sequence = self._decision_counter = self._untracked_requests = 0
            self._planned_step_ids.clear()
            self._observed_step_ids.clear()
            self._draining = False
            self._draining_step_ids.clear()
            self._diagnostic_failures.clear()
            self._drain_stop_reason = None
            self._drain_fields = {}
            if self._drain_timer is not None:
                self._drain_timer.cancel()
                self._drain_timer = None
            self._drain_token += 1
            self._drain_complete.clear()
            self._coverage = dict(
                planned_steps=0, observed_steps=0,
                runtime_observed_steps=0, runtime_unavailable_steps=0,
                runtime_valid_rows=0, runtime_physical_rows=0,
                runtime_padded_rows=0, terminal_events=0,
                capture_end_in_flight_step_ids=[],
            )
            self._started_ns = time.monotonic_ns()
            self._counter_snapshot = counter_snapshot
            manifest = dict(
                schema_version=1,
                capture_id=capture_id,
                replica=self.replica,
                replica_instance_id=self.instance,
                device_timing="unavailable",
                observation_level="placement_and_scheduled_load",
                serving_source=self.source,
                output_byte_limit=self.config.max_bytes,
                clock_instance_id=self.clock_instance,
                window_started_ns=self._started_ns,
                **metadata,
            )
            path = self.output / "dplb" / capture_id / f"engine-{self.replica}-{self.instance}.jsonl"
            self.sink = _Sink(path, self.config, manifest)
            self._active = True
            self._timer = threading.Timer(
                self.config.max_seconds,
                self.stop,
                kwargs={"reason": "duration", "expected_capture_id": capture_id},
            )
            self._timer.daemon = True
            self.emit("capture_start", **metadata)
            if self.capturing and self._timer is not None:
                self._timer.start()
            return True

    def emit(self, event: str, *, expected_capture_id: str | None = None, **fields) -> bool:
        with self._lock:
            if (self.sink is None
                    or (expected_capture_id is not None and expected_capture_id != self.capture_id)):
                return False
            if not self._active and not (self._draining and self._is_pending_event(event, fields)):
                return False
            self._sequence += 1
            payload = dict(
                schema_version=1,
                event=event,
                event_seq=self._sequence,
                capture_id=self.capture_id,
                replica=self.replica,
                replica_instance_id=self.instance,
                pid=os.getpid(),
                clock_domain="host_monotonic_ns",
                clock_instance_id=self.clock_instance,
                monotonic_ns=time.monotonic_ns(),
                **fields,
            )
            written = self.sink.put(payload)
            if written:
                self._record_coverage(event, fields)
                if event == "step_outcome":
                    self._maybe_complete_drain()
            return written

    def _is_pending_event(self, event: str, fields: dict) -> bool:
        if event == "step_outcome":
            return fields.get("step_id") in self._draining_step_ids
        if fields.get("request_id") not in self._requests:
            return False
        if event == "request_terminal":
            return True
        if event == "owner_change":
            return fields.get("action") == "released"
        return event == "reservation_change" and fields.get("action") in {"released", "quarantined"}

    def _record_coverage(self, event: str, fields: dict) -> None:
        """Track runtime coverage without making the capture path blocking."""
        if event == "step_plan":
            step_id = fields.get("step_id")
            if type(step_id) is int:
                self._planned_step_ids.add(step_id)
                self._coverage["planned_steps"] = len(self._planned_step_ids)
            return
        if event == "step_outcome":
            step_id = fields.get("step_id")
            if type(step_id) is int:
                self._observed_step_ids.add(step_id)
                self._coverage["observed_steps"] = len(self._observed_step_ids)
                self._draining_step_ids.discard(step_id)
            prepared = fields.get("prepared_work")
            if not isinstance(prepared, dict):
                return
            if prepared.get("status") == "observed":
                self._coverage["runtime_observed_steps"] = (
                    int(self._coverage.get("runtime_observed_steps", 0)) + 1
                )
                for name in ("valid_rows", "physical_rows", "padded_rows"):
                    value = prepared.get(name)
                    if type(value) is int and value >= 0:
                        self._coverage[f"runtime_{name}"] = (
                            int(self._coverage.get(f"runtime_{name}", 0)) + value
                        )
            else:
                self._coverage["runtime_unavailable_steps"] = (
                    int(self._coverage.get("runtime_unavailable_steps", 0)) + 1
                )
            return
        if event == "request_terminal":
            self._coverage["terminal_events"] = int(self._coverage.get("terminal_events", 0)) + 1
            return
        if event == "capture_end":
            in_flight = fields.get("in_flight_step_ids", ())
            if isinstance(in_flight, (list, tuple, set)):
                self._coverage["capture_end_in_flight_step_ids"] = sorted(
                    value for value in in_flight if type(value) is int
                )

    def _maybe_complete_drain(self) -> None:
        if not self._draining or self._requests or self._draining_step_ids:
            return
        self._seal(
            self._drain_stop_reason or "requested",
            drain_complete=True,
            **self._drain_fields,
        )

    def _drain_timeout_reached(self, token: int) -> None:
        with self._lock:
            if not self._draining or token != self._drain_token:
                return
            self._seal(
                self._drain_stop_reason or "requested",
                drain_timeout=True,
                drain_pending_step_ids=sorted(self._draining_step_ids),
                **self._drain_fields,
            )

    def _coverage_snapshot(self, open_request_count: int) -> dict:
        planned_ids = set(self._planned_step_ids)
        observed_ids = set(self._observed_step_ids)
        missing_ids = planned_ids - observed_ids
        runtime_observed = int(self._coverage.get("runtime_observed_steps", 0))
        runtime_unavailable = int(self._coverage.get("runtime_unavailable_steps", 0))
        if not planned_ids:
            verdict = "unavailable"
        elif missing_ids:
            verdict = "partial"
        elif runtime_unavailable or runtime_observed < len(observed_ids):
            verdict = "partial"
        elif open_request_count:
            verdict = "partial"
        else:
            verdict = "complete"
        return dict(
            verdict=verdict,
            planned_step_ids=sorted(planned_ids),
            observed_step_ids=sorted(observed_ids),
            missing_step_ids=sorted(missing_ids),
            open_request_count=open_request_count,
            **self._coverage,
        )

    def request_fields(self, request_id: str, *, acquire: bool = False, preexisting: bool = False) -> dict:
        with self._lock:
            state = self._requests.get(request_id)
            if state is None:
                if not self._active:
                    return dict(request_id=request_id, request_uid=None, admission_epoch=None,
                                identity_status="outside_capture")
                if len(self._requests) >= self.config.max_requests:
                    self._untracked_requests += 1
                    return dict(
                        request_id=request_id,
                        request_uid=None,
                        admission_epoch=None,
                        identity_status="request_limit",
                    )
                self._request_counter += 1
                state = dict(
                    request_id=request_id,
                    request_uid=f"{self.instance}:{self._request_counter}",
                    admission_epoch=0,
                    identity_status="preexisting" if preexisting else "captured",
                )
                self._requests[request_id] = state
            if acquire and self._active:
                state["admission_epoch"] += 1
            return dict(state)

    def begin_decision(self, request_id: str) -> dict:
        with self._lock:
            self._decision_counter += 1
            return dict(**self.request_fields(request_id), decision_id=self._decision_counter)

    def terminal(self, request_id: str, reason: str) -> None:
        with self._lock:
            if self.capturing and request_id in self._requests:
                self.emit("request_terminal", **self.request_fields(request_id), reason=reason)
            self._requests.pop(request_id, None)
            self._maybe_complete_drain()

    def mark_diagnostic_failure(self, hook: str, error: BaseException | str) -> None:
        """Record a diagnostic hook failure without risking the serving path."""
        with self._lock:
            if not (self._active or self._draining) or self.sink is None:
                return
            self._diagnostic_failures.append(
                {
                    "hook": hook,
                    "error": f"{type(error).__name__}: {error}"
                    if isinstance(error, BaseException)
                    else str(error),
                    "monotonic_ns": time.monotonic_ns(),
                }
            )

    def _seal(self, reason: str, **fields) -> None:
        self._active = False
        self._draining = False
        self._drain_token += 1
        self._counter_snapshot = None
        self._draining_step_ids.clear()
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._drain_timer is not None:
            self._drain_timer.cancel()
            self._drain_timer = None
        final_fields = dict(
            ended_ns=time.monotonic_ns(),
            untracked_requests=self._untracked_requests,
            open_request_count=len(self._requests),
            diagnostic_failures=list(self._diagnostic_failures),
            runtime_coverage=self._coverage_snapshot(len(self._requests)),
            **fields,
        )
        self._requests.clear()
        self._drain_stop_reason = None
        self._drain_fields = {}
        self._drain_complete.set()
        self._pending_end = (reason, final_fields)
        self._finish_pending_end()

    def stop(self, *, reason: str = "requested", expected_capture_id: str | None = None, **fields) -> None:
        with self._lock:
            if expected_capture_id is not None and expected_capture_id != self.capture_id:
                return
            if self._active:
                if reason == "duration" and "counters_end" not in fields and self._counter_snapshot is not None:
                    fields["counters_end"] = self._counter_snapshot()
                pending = self._planned_step_ids - self._observed_step_ids
                if "in_flight_step_ids" in fields:
                    pending.intersection_update(fields["in_flight_step_ids"])
                fields["in_flight_step_ids"] = sorted(pending)
                fields["window_ended_ns"] = time.monotonic_ns()
                self.emit("capture_end", reason=reason, **fields)
                self._active = False
                self._draining_step_ids = pending
                if self._requests or self._draining_step_ids:
                    self._draining = True
                    self._drain_stop_reason = reason
                    self._drain_fields = dict(fields)
                    self._drain_token += 1
                    token = self._drain_token
                    self._drain_timer = threading.Timer(
                        self.config.drain_timeout,
                        self._drain_timeout_reached,
                        args=(token,),
                    )
                    self._drain_timer.daemon = True
                    self._drain_timer.start()
                else:
                    self._seal(reason, **fields)

    def begin_profile_start(self) -> None:
        """Defer the manifest until the profile start outcome is known."""
        with self._lock:
            self._profile_start_pending = True

    def finish_profile_start(self, *, failed: bool = False) -> None:
        with self._lock:
            if failed:
                self._profile_failed = True
                self.stop(reason="profile_control_failed")
            self._profile_start_pending = False
            self._finish_pending_end()

    def begin_profile_stop(self, **fields) -> None:
        """Close the observation window while retaining in-flight outcomes."""
        with self._lock:
            self._profile_stop_pending = True
            self.stop(reason="requested", **fields)

    def finish_profile_stop(self, *, failed: bool = False) -> None:
        with self._lock:
            self._profile_failed |= failed
            self._profile_stop_pending = False
            self._finish_pending_end()

    def _finish_pending_end(self, *, force: bool = False) -> None:
        if self._pending_end is not None and (
            force or not (self._profile_start_pending or self._profile_stop_pending)
        ):
            reason, fields = self._pending_end
            self.sink.seal("profile_control_failed" if self._profile_failed else reason, **fields)
            self._pending_end = None
            if force:
                self._profile_start_pending = False
                self._profile_stop_pending = False

    def close(self, *, reason: str = "shutdown", timeout: float = 2.0) -> bool:
        self.stop(reason=reason)
        if self._draining:
            with self._lock:
                drain_reason = self._drain_stop_reason or reason
                if drain_reason == "shutdown":
                    self._seal(
                        drain_reason,
                        drain_pending_step_ids=sorted(self._draining_step_ids),
                        **self._drain_fields,
                    )
            if drain_reason != "shutdown":
                self._drain_complete.wait(timeout=max(0.0, timeout))
                with self._lock:
                    if self._draining:
                        self._seal(
                            drain_reason,
                            drain_timeout=True,
                            drain_pending_step_ids=sorted(self._draining_step_ids),
                            **self._drain_fields,
                        )
        with self._lock:
            # Shutdown cannot wait for a profile acknowledgement that will never
            # arrive; seal with the captured final fields instead of an empty
            # shutdown manifest.
            self._finish_pending_end(force=True)
        sink = self.sink
        return sink is None or sink.close(timeout)
