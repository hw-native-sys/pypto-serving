# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Retain the timed DSpark device launch before the worker reuses its output directory."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from pypto_serving.observability.dplb_device_timing import (
    collection_issues,
    execution_sequence,
    interval_union_cycles,
)


def _retain(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _capture_name(invocation) -> str:
    digest = hashlib.sha256(invocation.invocation_id.encode("utf-8")).hexdigest()[:12]
    return f"step-{invocation.step_id}-{invocation.pipeline_generation}-{digest}"


def retain_capture(
    root: Path, compiled, invocation, prepared_decode: dict | None = None,
    *, capture_directory: Path | None = None,
) -> None:
    if capture_directory is None:
        raise ValueError("dispatch handle does not expose an execution capture directory")
    root.mkdir(parents=True, exist_ok=True)
    name = _capture_name(invocation)
    with tempfile.TemporaryDirectory(dir=root, prefix=f".{name}-") as staging:
        destination = Path(staging) / name
        destination.mkdir()
        _retain_artifacts(capture_directory, Path(compiled.output_dir), destination)
        (destination / "invocation.json").write_text(
            json.dumps(
                {
                    **invocation.as_profile_args(),
                    "prepared_decode": prepared_decode,
                }
            )
            + "\n"
        )
        destination.rename(root / name)


def _retain_artifacts(runtime_root: Path, compiled_root: Path, destination: Path) -> None:
    sidecars = (
        "dispatch_identity.json",
        "dispatch_identity.timing.json",
        "dispatch_program.json",
        "dispatch_program.timing.json",
    )
    device_files = ("chip_swimlane_records.json", "scope_stats/scope_stats.jsonl")
    programs = set()
    for dispatch in sorted(runtime_root.glob("rank[0-9]*/d[0-9]*")):
        # Simpler keeps the sidecars at the dispatch root, but now emits
        # device files per execution. Never pair scopes from another run.
        executions = list(dispatch.glob("recording_[0-9]*/execution_[0-9]*"))
        if len(executions) > 1:
            raise ValueError(f"ambiguous device executions in {dispatch}")
        execution = executions[0] if executions else dispatch
        if not (execution / "chip_swimlane_records.json").is_file():
            continue
        target_dir = destination / dispatch.relative_to(runtime_root)
        for folder, names in ((dispatch, sidecars), (execution, device_files)):
            for filename in names:
                candidate = folder / filename
                if candidate.is_file():
                    _retain(candidate, target_dir / filename)
        marker = dispatch / "dispatch_program.timing.json"
        if not marker.is_file():
            marker = dispatch / "dispatch_program.json"
        if marker.is_file():
            try:
                descriptor = json.loads(marker.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise ValueError(f"invalid dispatch marker {marker}: {exc}") from exc
            if not isinstance(descriptor, dict):
                raise ValueError(f"dispatch marker is not a JSON object: {marker}")
            program = descriptor.get("program")
            if isinstance(program, str) and program.isidentifier():
                programs.add(program)
    for program in programs:
        source = compiled_root / "next_levels" / program / "orchestration" / f"{program}.cpp"
        if not source.is_file():
            continue
        target = destination / "source" / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, target)
        semantic = source.with_name("semantic_scopes.json")
        if semantic.is_file():
            shutil.copy2(semantic, target.parent / semantic.name)


ATTENTION_KINDS = ("swa", "hca", "csa")


def semantic_scope_sites(source: Path, metadata: Path | dict | None = None) -> dict[str, str]:
    """Load compiler-owned semantic scope metadata for one orchestration.

    ``semantic_scopes.json`` is an explicit compiler contract with the shape
    ``{"sites": {"decode.cpp:42": "swa", ...}}``. Missing or malformed
    metadata makes the timing breakdown unavailable. The report never infers
    attention kinds from generated source comments.
    """
    metadata_path = metadata
    if metadata_path is None:
        metadata_path = source.with_name("semantic_scopes.json")
    if isinstance(metadata_path, (str, Path)):
        try:
            payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"semantic scope metadata unavailable: {metadata_path}") from exc
    else:
        payload = metadata_path
    if not isinstance(payload, dict) or not isinstance(payload.get("sites"), dict):
        raise ValueError("semantic scope metadata must contain a sites object")
    source_sha256 = payload.get("source_sha256")
    if source_sha256 is not None:
        try:
            actual_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"semantic scope source unavailable: {source}") from exc
        if not isinstance(source_sha256, str) or source_sha256 != actual_sha256:
            raise ValueError("semantic scope metadata does not match orchestration source")
    sites = payload["sites"]
    if not sites or any(not isinstance(site, str) or kind not in ATTENTION_KINDS
                        for site, kind in sites.items()):
        raise ValueError("semantic scope metadata contains invalid sites")
    found = set(sites.values())
    missing = [kind for kind in ATTENTION_KINDS if kind not in found]
    if missing:
        raise ValueError(f"semantic scope metadata missing attention kinds: {missing}")
    return dict(sites)


def _semantic_task_ranges(
    path: Path, epoch: int, sites: dict[str, str], sequence: int | None,
) -> dict[int, list]:
    records = []
    for line in path.read_text().splitlines():
        if not line:
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError("runtime scope record must be a JSON object")
        records.append(record)
    if not records or records[0].get("fatal") is not False or records[0].get("dropped") != 0:
        raise ValueError("missing, incomplete or dropped runtime scope records")
    if records[0].get("total") != len(records) - 1:
        raise ValueError("scope record count differs from runtime metadata")
    if sequence is not None:
        header = records[0]
        if header.get("execution_sequence") != sequence:
            raise ValueError("scope and AICore records carry different execution sequences")
        if (
            header.get("execution_status") != 0
            or header.get("execution_dropped_records") != 0
            or header.get("counts_unknown")
            or header.get("collection_verdict") != "published"
        ):
            raise ValueError("incomplete execution scope records")
    open_scopes = []
    ranges = defaultdict(list)
    seen_sites = set()
    for record in records[1:]:
        if sequence is None and record.get("run_epoch") != epoch:
            raise ValueError("scope and AICore records carry different run epochs")
        phase = record.get("phase")
        site = record.get("site")
        ring = record.get("ring")
        depth = record.get("depth")
        head = record.get("task_window_end")
        if (
            phase not in ("begin", "end")
            or not isinstance(site, str)
            or type(ring) is not int
            or ring < 0
            or type(depth) is not int
            or depth < 0
            or type(head) is not int
            or head < 0
        ):
            raise ValueError("malformed runtime scope record")
        kind = sites.get(site)
        if kind is None and ":" in site:
            file, line = site.rsplit(":", 1)
            kind = sites.get(f"{Path(file).name}:{line}")
        identity = (site, ring, depth)
        if phase == "begin":
            open_scopes.append((identity, head))
            continue
        if not open_scopes:
            raise ValueError("scope records are unbalanced")
        start_identity, first_task = open_scopes.pop()
        if identity != start_identity or first_task > head:
            raise ValueError("scope boundaries disagree on task window")
        if kind:
            seen_sites.add(kind)
            if first_task != head:
                ranges[ring].append((first_task, head, kind))
    if open_scopes or seen_sites != set(ATTENTION_KINDS):
        raise ValueError("timed launch lacks complete SWA/HCA/CSA scope boundaries")
    merged_ranges = {}
    for ring, spans in ranges.items():
        merged = []
        for start, end, kind in sorted(spans):
            if merged and start < merged[-1][1]:
                previous_start, previous_end, previous_kind = merged[-1]
                if kind != previous_kind:
                    raise ValueError("one device task belongs to multiple attention kinds")
                # Scope depth can exceed the number of rings. Both the parent and
                # child then observe the same task indices on the final ring.
                merged[-1] = (previous_start, max(previous_end, end), kind)
            else:
                merged.append((start, end, kind))
        merged_ranges[ring] = merged
    return merged_ranges


def _load_json_object(path: Path, label: str) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def summarize_dispatch(dispatch: Path, sites: dict[str, str]) -> dict:
    raw = _load_json_object(dispatch / "chip_swimlane_records.json", "native capture")
    marker = dispatch / "dispatch_identity.timing.json"
    if not marker.is_file():
        marker = dispatch / "dispatch_identity.json"
    identity = _load_json_object(marker, "dispatch identity")
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("native capture metadata must be a JSON object")
    collection = metadata.get("collection") or {}
    if not isinstance(collection, dict):
        raise ValueError("native capture collection metadata must be a JSON object")
    sequence = execution_sequence(collection, identity)
    coverage_issues = collection_issues(metadata)
    reliable = not coverage_issues
    rows = raw.get("aicore_tasks")
    if not isinstance(rows, list) or not rows or metadata.get("runtime") != "tensormap_and_ringbuffer":
        raise ValueError("expected one timed DSpark task-ring launch")
    epoch = identity.get("run_id")
    scheduler_tasks = raw.get("scheduler_tasks") or {}
    if not isinstance(scheduler_tasks, dict):
        raise ValueError("scheduler task container must be a JSON object")
    scheduler_rows = scheduler_tasks.get("records") or []
    if not isinstance(scheduler_rows, list):
        raise ValueError("scheduler records must be an array")

    def matches_run(row: object, width: int) -> bool:
        if not isinstance(row, list) or not all(type(value) is int for value in row):
            return False
        if sequence is not None:
            return len(row) == width
        return len(row) == width + 1 and row[-1] == epoch

    if type(epoch) is not int or epoch <= 0 or not all(matches_run(row, 6) for row in rows):
        raise ValueError("timed dispatch and AICore epochs disagree")
    if not all(matches_run(row, 4) for row in scheduler_rows):
        raise ValueError("timed dispatch and scheduler epochs disagree")
    raw_frequency = metadata.get("clock_freq_hz")
    if type(raw_frequency) is not int or raw_frequency <= 0:
        raise ValueError("invalid device frequency")
    chip_rank = identity.get("chip_rank")
    owner_instance_id = identity.get("owner_instance_id")
    if type(chip_rank) is not int or chip_rank < 0 or not isinstance(owner_instance_id, str):
        raise ValueError("invalid dispatch ranking identity")

    scope_error = None
    try:
        ranges = _semantic_task_ranges(dispatch / "scope_stats/scope_stats.jsonl", epoch, sites, sequence)
    except (OSError, ValueError, KeyError, TypeError) as error:
        ranges = {}
        scope_error = str(error)
    range_starts = {ring: [span[0] for span in spans] for ring, spans in ranges.items()}
    times = {kind: [] for kind in ATTENTION_KINDS}
    seen = set()
    all_times = []
    waits = []
    received_waits = []
    scheduled = {(row[0], row[1]): (row[2], row[3]) for row in scheduler_rows}
    if len(scheduled) != len(scheduler_rows):
        raise ValueError("ambiguous scheduler registration")
    scheduler_matches = 0
    for row in rows:
        core, token, registration, start, end, receive_wait = row[:6]
        key = (core, registration)
        if key in seen or min(core, token, registration, receive_wait) < 0 or not 0 < start < end:
            raise ValueError("invalid or duplicate AICore record")
        seen.add(key)
        all_times.append((start, end))
        if 0 < receive_wait <= start:
            received_waits.append((start - receive_wait, start))
        scheduling = scheduled.get(key)
        if scheduling is not None:
            dispatched, finished = scheduling
            if 0 < dispatched <= start <= end <= finished:
                waits.append((dispatched, start))
                scheduler_matches += 1
        ring = token >> 32
        task_index = token & 0xFFFF_FFFF
        if ring in ranges:
            location = bisect_right(range_starts[ring], task_index) - 1
            if location >= 0:
                _, last, kind = ranges[ring][location]
                if task_index < last:
                    times[kind].append((start, end))

    def us(cycles: int) -> float:
        return round(cycles * 1_000_000 / raw_frequency, 3)

    attention_times = [interval for kind in ATTENTION_KINDS for interval in times[kind]]
    all_busy = interval_union_cycles(all_times)
    envelope = max(end for _, end in all_times) - min(start for start, _ in all_times)
    return {
        "rank": chip_rank,
        "owner_instance_id": owner_instance_id,
        "run_epoch": epoch,
        "clock_freq_hz": raw_frequency,
        "records": len(rows),
        "record_coverage": "observed" if reliable else "partial",
        "coverage_issues": coverage_issues,
        "scope_error": scope_error,
        "attention_kind_us": {
            kind: us(interval_union_cycles(times[kind])) if reliable and scope_error is None else None
            for kind in ATTENTION_KINDS
        },
        "attention_kind_aicore_records": {kind: len(value) for kind, value in times.items()},
        "attention_busy_us": us(interval_union_cycles(attention_times)) if reliable and scope_error is None else None,
        "device_window_us": us(envelope) if reliable else None,
        "device_busy_us": us(all_busy) if reliable else None,
        "in_window_idle_us": us(envelope - all_busy) if reliable else None,
        "dispatch_to_start_us": us(interval_union_cycles(waits)) if reliable and scheduler_matches else None,
        "dispatch_to_start_matched_records": scheduler_matches,
        "dispatch_to_start_status": (
            "partial"
            if not reliable
            else "observed"
            if scheduler_matches == len(rows)
            else "partial"
            if scheduler_matches
            else "unavailable"
        ),
        "receive_to_start_us": us(interval_union_cycles(received_waits)) if reliable else None,
    }
