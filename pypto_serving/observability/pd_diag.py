# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Optional request and step timing for PD Serving."""

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
import os
import socket
import time
import uuid

_HOST = socket.gethostname()
_RUN = uuid.uuid4().hex[:12]
http_id = contextvars.ContextVar("servingbench_http_id", default=None)
_ORDER = count()
_ENTRY = contextvars.ContextVar("router_entry", default=None)
_TRACE_ROLE = "PYPTO_SERVING_BENCH_TRACE_ROLE"
_RID = contextvars.ContextVar("pd_diag_request", default=None)
_ADMISSION = contextvars.ContextVar("pd_diag_admission", default=None)
_PARTS = contextvars.ContextVar("pd_diag_schedule_parts", default=None)
_WORKER_STEP = contextvars.ContextVar("pd_diag_worker_step", default=None)
_SAMPLED = contextvars.ContextVar("pd_diag_sampled", default=None)

# Cached once at import/startup and refreshed only when trace_session switches
# modes. Hot paths must never read the environment or construct a wrapper when
# diagnostics are disabled.
ENABLED = os.environ.get("PYPTO_SERVING_PD_DIAG") == "1"
_TRACE_ROLE_VALUE = os.environ.get(_TRACE_ROLE)

ROUTER_DURATION_HEADER = "x-pypto-pd-router-duration-ns"
ROUTER_ENTRY_MONO_HEADER = "x-pypto-pd-router-entry-mono-ns"
ROUTER_ENTRY_UNIX_HEADER = "x-pypto-pd-router-entry-unix-ns"
ROUTER_ENTRY_HOST_HEADER = "x-pypto-pd-router-entry-host"
ROUTER_HEADERS = (ROUTER_DURATION_HEADER, ROUTER_ENTRY_MONO_HEADER, ROUTER_ENTRY_UNIX_HEADER,
                  ROUTER_ENTRY_HOST_HEADER)


def refresh():
    """Re-cache the diagnostic switch for the current process environment."""
    global ENABLED, _TRACE_ROLE_VALUE
    ENABLED = os.environ.get("PYPTO_SERVING_PD_DIAG") == "1"
    _TRACE_ROLE_VALUE = os.environ.get(_TRACE_ROLE)


def enabled():
    return ENABLED


def _trace_role():
    return _TRACE_ROLE_VALUE


def standalone():
    return ENABLED and _TRACE_ROLE_VALUE in ("mixed", "offline")


def router_entry_active():
    return ENABLED and _TRACE_ROLE_VALUE == "router"


@contextmanager
def router_entry(start):
    """Keep ingress order across async admission retries, including equal clock ticks."""
    if start is None or not router_entry_active():
        yield
        return
    key = f"sb-{_RUN}-{start}-{next(_ORDER)}"
    first = f"{key}.{uuid.uuid4().hex}"
    token = _ENTRY.set((key, first))
    try:
        interval("router.entry", start, end_ns=start, rid=first, role="router")
        yield
    finally:
        _ENTRY.reset(token)


def attempt_id(original):
    # Retain a unique nonce per attempt. Carry the ordering key through existing
    # request IDs, even when the dispatch span has fallen out of a peer ring.
    if not ENABLED:
        return original
    entry = _ENTRY.get()
    if not entry:
        return original
    key, first = entry
    if first:
        _ENTRY.set((key, None))
        return first
    return f"{key}.{original}"


@contextmanager
def lifecycle(request_id, kind):
    if not standalone():
        yield
        return
    start = now_ns()
    interval("request.entry", start, end_ns=start, rid=request_id)
    with measure(kind, rid=request_id, start_ns=start):
        yield


def now_ns():
    return time.perf_counter_ns() if ENABLED else None


def now_ns_paired():
    """Sample the monotonic and wall clocks together (router entry origin)."""
    return (time.perf_counter_ns(), time.time_ns()) if ENABLED else (None, None)


def http_request_id():
    return http_id.get() if ENABLED else None


def _valid_int_header(value):
    return 0 < len(value) <= 19 and value.isascii() and value.isdecimal() and int(value) < 2**63


def set_router_duration(headers, start_ns, entry_unix_ns=None):
    if not ENABLED or start_ns is None:
        return
    headers[ROUTER_DURATION_HEADER] = str(time.perf_counter_ns() - start_ns)
    headers[ROUTER_ENTRY_MONO_HEADER] = str(start_ns)
    if entry_unix_ns is not None:
        headers[ROUTER_ENTRY_UNIX_HEADER] = str(entry_unix_ns)
    headers[ROUTER_ENTRY_HOST_HEADER] = _HOST


def record_router_duration(headers, request_id, role):
    """Keep the elapsed interval from the router's clock on the selected node."""
    if not ENABLED:
        return
    value = headers.get(ROUTER_DURATION_HEADER, "")
    if _valid_int_header(value):
        fields = {"span": "router", "request_id": request_id, "role": role,
                  "scope": "router_dispatch", "duration_ns": int(value), "status": "ok"}
        entry_mono = headers.get(ROUTER_ENTRY_MONO_HEADER, "")
        if _valid_int_header(entry_mono):
            fields["entry_mono_ns"] = int(entry_mono)
        entry_unix = headers.get(ROUTER_ENTRY_UNIX_HEADER, "")
        if _valid_int_header(entry_unix):
            fields["entry_unix_ns"] = int(entry_unix)
        entry_host = headers.get(ROUTER_ENTRY_HOST_HEADER, "")
        if entry_host:
            fields["entry_host"] = entry_host
        _emit(fields)


def has_generated_content(value):
    return isinstance(value, dict) and not value.get("error") and any(
        choice.get("text") or any((choice.get("delta") or {}).get(key)
                                  for key in ("content", "reasoning", "reasoning_content", "tool_calls"))
        for choice in (value.get("choices") or ())
    )


@dataclass
class DecodeTiming:
    request_id: str
    start_ns: int
    step: int = 0
    step_id: int | None = None

    def record_step(self, result):
        if not ENABLED:
            return
        self.step += 1
        self.step_id = result.step_id
        if self.step > 3 and not standalone():
            return
        fields = self._fields()
        start, end = result.decode_forward_ns
        if not standalone():
            interval("forward", start, end_ns=end, sampling_included=result.decode_sampling_fused,
                     scope="executor_wall", **fields)
        if self.request_id in result.decode_sampling_ns:
            start, end = result.decode_sampling_ns[self.request_id]
            interval("sampling", start, end_ns=end, **fields)

    def _fields(self):
        return dict(rid=self.request_id, role="decode", step_id=self.step_id, decode_step=self.step)


def rid_value():
    return _RID.get() if ENABLED else None


@contextmanager
def request_scope(request_id, *, admission_ns=None):
    if not ENABLED:
        yield
        return
    request = _RID.set(request_id)
    admission = _ADMISSION.set(admission_ns)
    try:
        yield
    finally:
        _ADMISSION.reset(admission)
        _RID.reset(request)


def admission_start(request_id):
    if not ENABLED:
        return None
    return _ADMISSION.get() if request_id == _RID.get() else None


def _emit(fields):
    if not ENABLED:
        return
    from pypto_serving.observability import pd_diag_transport

    try:
        row = {"version": 2, "event": "span", "host": _HOST, "pid": os.getpid(),
               "run_id": _RUN, "role": "prefill", **fields}
        if standalone():
            row["role"] = _TRACE_ROLE_VALUE
        pd_diag_transport.emit(row)
    except Exception:
        pass


def worker_step_id():
    if not ENABLED:
        return None
    state = _WORKER_STEP.get()
    return state[0] if state is not None else None


def is_prefill_member(request_id):
    if not ENABLED:
        return False
    state = _WORKER_STEP.get()
    return state is not None and request_id in state[1]


def record_sample_ready(request_id):
    if not ENABLED:
        return
    sampled = _SAMPLED.get()
    if sampled is not None:
        sampled[request_id] = time.perf_counter_ns()


def begin_worker_step(worker, work, *, start_ns=None):
    """Arm worker-step contextvars only when diagnostics are active."""
    if not ENABLED:
        return None
    # Serial execution receives a command, split execution a pending ticket.
    cmd = getattr(work, "cmd", work)
    config = getattr(worker, "config", None)
    role = getattr(config, "executor_kwargs", {}).get("execution_role")
    if (role != "prefill" and not standalone()) or not cmd.prefill_requests:
        return None
    members = [request.request_id for request in cmd.prefill_requests]
    token = _WORKER_STEP.set((cmd.step_id, members))
    sampled = {}
    sample_scope = _SAMPLED.set(sampled)
    if start_ns is None:
        start_ns = time.perf_counter_ns()
    return (cmd.step_id, members, start_ns, sampled, token, sample_scope)


def end_worker_step(state, *, status="ok"):
    """Emit the worker step interval and always restore contextvars."""
    if state is None:
        return None, None
    step_id, members, start_ns, sampled, token, sample_scope = state
    end_ns = time.perf_counter_ns()
    try:
        interval("worker.forward", start_ns, end_ns=end_ns, status=status,
                 step_id=step_id, request_ids=members)
    finally:
        _SAMPLED.reset(sample_scope)
        _WORKER_STEP.reset(token)
    return (start_ns, end_ns), sampled


def interval(name, start_ns, *, end_ns=None, rid=None, status="ok", **fields):
    if not ENABLED or start_ns is None:
        return
    end_ns = time.perf_counter_ns() if end_ns is None else end_ns
    _emit({"span": name, "request_id": rid if rid is not None else _RID.get(),
           "start_ns": start_ns, "end_ns": end_ns, "duration_ns": end_ns - start_ns,
           "status": status, **fields})


@contextmanager
def measure(name, *, rid=None, active=True, start_ns=None, **fields):
    if not ENABLED or not active:
        yield None
        return
    start = start_ns if start_ns is not None else time.perf_counter_ns()
    bounds = [start, None]
    status = "ok"
    try:
        yield bounds
    except BaseException as exc:
        status = "cancelled" if type(exc).__name__ == "CancelledError" else "error"
        raise
    finally:
        bounds[1] = time.perf_counter_ns()
        interval(name, start, end_ns=bounds[1], rid=rid, status=status, **fields)


@contextmanager
def schedule_parts(active):
    if not ENABLED or not active:
        yield None
        return
    parts = []
    token = _PARTS.set(parts)
    try:
        yield parts
    finally:
        _PARTS.reset(token)


def begin_schedule_part(name):
    if not ENABLED:
        return None
    parts = _PARTS.get()
    if parts is None:
        return None
    return name, time.perf_counter_ns(), parts


def end_schedule_part(state):
    if state is not None:
        name, start, parts = state
        parts.append((name, start, time.perf_counter_ns()))


def record_schedule(output, start_ns, end_ns, parts, *, engine_index):
    if not ENABLED or start_ns is None or end_ns is None:
        return
    requests = [row.request for row in output.scheduled_requests]
    request_steps = {}
    for request in requests:
        request.diag_request_step += 1
        request_steps[request.request_id] = request.diag_request_step
    fields = dict(step_id=output.diag_step_id, engine_index=engine_index,
                  request_ids=[request.request_id for request in requests])
    interval("schedule", start_ns, end_ns=end_ns, request_steps=request_steps, **fields)
    for name, start, end in sorted(parts or (), key=lambda part: part[1]):
        interval(f"schedule.{name}", start, end_ns=end, **fields)
    for request in requests:
        queued = request.diag_queue_enter_ns
        if queued is not None and queued <= start_ns:
            interval("schedule.queue_time", queued, end_ns=start_ns, rid=request.request_id, **fields)
            request.diag_queue_enter_ns = None
