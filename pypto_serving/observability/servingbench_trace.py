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
import re
import uuid
from pathlib import Path

from . import pd_diag, pd_diag_transport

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
        help="Enable ServingBench ring collection and export all or the earliest N logical requests "
             "at shutdown under profile_out/servingbench/.",
    )


class _HTTPTrace:
    """Wrap the ASGI send loop too, so completion includes the last SSE chunk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        paths = {"/v1/completions": "cmpl", "/v1/chat/completions": "chatcmpl"}
        prefix = paths.get(scope.get("path"))
        if not prefix or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        rid = f"{prefix}-{uuid.uuid4().hex[:8]}"
        token = pd_diag.http_id.set(rid)
        try:
            with pd_diag.lifecycle(rid, "http_complete"):
                return await self.app(scope, receive, send)
        finally:
            pd_diag.http_id.reset(token)


_ROUTED = re.compile(
    r"(sb-([0-9a-f]{12})-(\d{1,20})-(\d{1,20}))(?:\.[A-Za-z0-9_-]+)?"
)
_START = {"request.entry", "http_complete", "generate_complete", "req_resolve", "end_to_end_ttft"}
_END = {"http_complete", "generate_complete", "request_summary", "pd_proxy_request"}


def _logical(rid):
    if not isinstance(rid, str):
        return rid
    match = _ROUTED.fullmatch(rid)
    return match[1] if match else rid


def _owners(row):
    # A queue span belongs only to its singular owner. The batch is context.
    owner = row.get("request_id")
    if isinstance(owner, str) and owner:
        return [owner]
    members = row.get("request_ids")
    if isinstance(members, list):
        return [rid for rid in members if isinstance(rid, str) and rid]
    return []


def select_requests(records, limit, *, manifest=None, oldest_seq=None, overwritten=0, dropped=False):
    """Group only at shutdown. Explicit membership wins over ambiguous step IDs."""
    truncated = bool(overwritten or dropped)
    first, entries, ends, routers = {}, {}, set(), set()
    unassigned = 0
    for seq, row in records:
        owners = _owners(row)
        if not owners:
            unassigned += 1
        for rid in owners:
            key = _logical(rid)
            first.setdefault(key, seq)
            match = _ROUTED.fullmatch(key) if isinstance(key, str) else None
            if match:
                routers.add(match[2])
                entries[key] = (int(match[3]), int(match[4]))
            elif row.get("span") in _START and type(row.get("start_ns")) is int:
                entries[key] = min(entries.get(key, (float("inf"),)), (row["start_ns"], first[key]))
            if row.get("span") in _END:
                ends.add(key)

    # Never compare monotonic readings across routers or infer entry from completion.
    unknown = set(first) - entries.keys()
    if len(routers) > 1 or (routers and any(not _ROUTED.fullmatch(k) for k in first)):
        unknown = set(first)
    if manifest is not None:
        wanted = list(dict.fromkeys(manifest))
    else:
        def order(key):
            if key in unknown:
                return (1, first[key], 0)
            start, seq = entries[key]
            return (0, start, seq)

        limit = None if not limit else limit
        wanted = sorted(first, key=order)[:limit]
    chosen = set(wanted)
    selected = []
    restricted = manifest is not None or limit is not None
    for seq, row in records:
        if restricted:
            owners = _owners(row)
            if not any(_logical(rid) in chosen for rid in owners):
                continue
            if isinstance(row.get("request_ids"), list):
                members = row["request_ids"]
                kept = [rid for rid in members if isinstance(rid, str) and _logical(rid) in chosen]
                if len(kept) != len(members):
                    row = dict(row, request_ids=kept)
                    row.setdefault("shared_batch_size", len(members))
            if isinstance(row.get("request_steps"), dict):
                row = dict(row, request_steps={
                    rid: step for rid, step in row["request_steps"].items()
                    if _logical(rid) in chosen
                })
        selected.append((seq, row))
    selected_keys = [k for k in wanted if k in first]
    incomplete = {}
    for key in selected_keys:
        reasons = []
        if key in unknown:
            reasons.append("order_unknown")
        if key not in ends:
            reasons.append("missing_completion")
        if truncated:
            reasons.append("possibly_truncated")
        if reasons:
            incomplete[key] = reasons
    return selected, {
        "selection": "router_manifest" if manifest is not None else "retained",
        "limit": limit or 0, "retained_requests": len(first),
        "selected_requests": selected_keys,
        "missing_requests": [k for k in wanted if k not in first],
        "order_unknown": [k for k in first if k in unknown and k in chosen],
        "order_fallback_count": len(unknown),
        "missing_completion": [k for k in wanted if k in first and k not in ends],
        "unassigned_records": unassigned,
        "incomplete_requests": incomplete,
        "possibly_truncated": truncated,
        "exported": len(selected),
        "first_seq": selected[0][0] if selected else None,
        "last_seq": selected[-1][0] if selected else None,
    }


def _events(records):
    events = []
    for seq, row in records:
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
    records, metadata = ring.snapshot(0)
    worker_drops = pd_diag_transport.worker_drop_totals()
    if any(worker_drops.values()):
        drops = metadata.setdefault("dropped_records", {})
        for kind, count in worker_drops.items():
            drops[kind] = drops.get(kind, 0) + count
    drops = metadata.get("dropped_records") or {}
    dropped = any(drops.values())
    if not records:
        _LOG.warning("ServingBench %s ring is empty, no trace written", role)
        return
    records, selection = select_requests(
        [(seq, json.loads(raw)) for seq, raw in records],
        limit,
        oldest_seq=metadata.get("first_seq"),
        overwritten=metadata.get("overwritten", 0),
        dropped=dropped,
    )
    metadata.update(selection)
    if dropped:
        metadata["possibly_truncated"] = True
        metadata["drop_reasons"] = sorted(kind for kind, count in drops.items() if count)
        _LOG.warning("ServingBench %s trace is incomplete: dropped %s", role, drops)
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
    previous = os.environ.get(_SWITCH)
    old_role = os.environ.get(pd_diag._TRACE_ROLE)
    if limit is None:
        # A stale internal marker must not enable standalone ring writes when
        # --servingbench-trace was not requested. Keep PYPTO_SERVING_PD_DIAG
        # itself untouched: it may request the diagnostic route only.
        if old_role is not None:
            os.environ.pop(pd_diag._TRACE_ROLE, None)
        pd_diag.refresh()
        try:
            yield lambda app: None
        finally:
            os.environ.pop(pd_diag._TRACE_ROLE, None)
            pd_diag.refresh()
        return

    os.environ[pd_diag._TRACE_ROLE] = role
    os.environ[_SWITCH] = "1"
    pd_diag.refresh()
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
        if role == "mixed":
            app.add_middleware(_HTTPTrace)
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
        os.environ.pop(pd_diag._TRACE_ROLE, None)
        if previous is None:
            os.environ.pop(_SWITCH, None)
        else:
            os.environ[_SWITCH] = previous
        pd_diag.refresh()


def align_peer(router_path, peer_path):
    """Derive a sidecar from a peer export using the Router selection."""
    router = json.loads(router_path.read_text(encoding="utf-8"))["metadata"]
    peer = json.loads(peer_path.read_text(encoding="utf-8"))
    metadata = peer["metadata"]
    if router.get("role") != "router" or metadata.get("role") not in ("prefill", "decode"):
        raise ValueError("expected a Router trace followed by a Prefill or Decode trace")
    if not isinstance(router.get("run"), str):
        raise ValueError("Router trace has no ring run")
    if not isinstance(router.get("selected_requests"), list):
        raise ValueError("Router trace has no selected_requests manifest")
    if metadata.get("selection") == "router_manifest":
        raise ValueError("peer trace is already aligned")
    records = [(e["args"]["seq"], e["args"]["record"]) for e in peer["traceEvents"]]
    peer_limit = metadata.get("limit")
    peer_drops = metadata.get("dropped_records") or {}
    peer_truncated = bool(metadata.get("possibly_truncated")) or any(peer_drops.values())
    selected, info = select_requests(
        records, 0, manifest=router["selected_requests"],
        oldest_seq=metadata.get("first_seq"), overwritten=metadata.get("overwritten", 0),
        dropped=peer_truncated,
    )
    peer_incomplete = metadata.get("incomplete_requests") or {}
    if isinstance(peer_incomplete, dict):
        for key, reasons in info["incomplete_requests"].items():
            for reason in peer_incomplete.get(key, ()):
                if isinstance(reason, str) and reason not in reasons:
                    reasons.append(reason)
    info["possibly_truncated"] = bool(info["possibly_truncated"] or peer_truncated)
    info["limit"] = router.get("limit", 0)
    info["peer_limit"] = peer_limit
    metadata.update(info, router_run=router["run"])
    path = peer_path.with_name(f"aligned-{uuid.UUID(router['run']).hex}.json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"metadata": metadata, "traceEvents": _events(selected)}, stream, indent=2)
        stream.write("\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=align_peer.__doc__)
    parser.add_argument("router", type=Path)
    parser.add_argument("peers", type=Path, nargs="+")
    args = parser.parse_args()
    for peer in args.peers:
        print(align_peer(args.router, peer))
