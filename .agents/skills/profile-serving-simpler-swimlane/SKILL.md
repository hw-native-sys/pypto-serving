---
name: profile-serving-simpler-swimlane
description: Capture serving traces and Simpler host STRACE and combine them into one Perfetto swimlane. Use for a unified view of serving, model host work and runtime execution, or to merge existing traces.
---

# Serving and Simpler Swimlane

Apply these profiling settings to the chosen serving command and workload.
Use a fresh artifact directory and collect both sources from the same run on the
same host. Existing matching artifacts can be converted and merged without rerunning.

## Capture

Enable Simpler STRACE in the serving process and capture stdout/stderr to
`"$ARTIFACT_DIR/run.log"`:

```bash
export PYPTO_RUNTIME_LOG=v9
export SIMPLER_DEVICE_STRACE_ENABLE=0
```

Set `SIMPLER_DEVICE_STRACE_ENABLE=0` for the lowest-overhead host-only trace.
When you need real NPU compute duration (`device_wall`) or hardware launch/end
boundaries (`chip.run.runner_run.device_boundaries`, `aic_start`/`wo_end`) —
for example when single-threaded `chip.run.bind` stretches apparent host
`chip.run.runner_run` duration — set `SIMPLER_DEVICE_STRACE_ENABLE=1`.

Add `--profile --profile-level verbose --profile-output "$ARTIFACT_DIR"` to the
serving command. CLI generation automatically starts/stops profiling. For HTTP,
call `POST /start_profile`, run the intended workload, then call `POST /stop_profile`
on the same server; the stop operation flushes and merges serving fragments into
`trace.json`. Keep any intended warmup outside that window.

## Convert and combine

Use the matching Simpler installation's native converter:

```bash
python -m simpler_setup.tools.strace_timing "$ARTIFACT_DIR/run.log" \
  --swimlane "$ARTIFACT_DIR/simpler-host-swimlane.json"

python .agents/skills/profile-serving-simpler-swimlane/scripts/merge_swimlane.py \
  --serving "$ARTIFACT_DIR/trace.json" \
  --simpler "$ARTIFACT_DIR/simpler-host-swimlane.json" \
  --output "$ARTIFACT_DIR/serving-simpler-swimlane.json"
```

Useful `strace_timing` flags for deeper analysis on the same log:

- `--host-phase-records <path>` (repeatable, with `--swimlane`): overlay
  per-event orchestrator operations from `host_phase_records.jsonl` inside the
  matching `chip.run.bind` spans.
- `--assert-native-overlap` (optionally with `--require-hidden-prepare`):
  automatically verify that `prepare(N+1)` overlaps (or finishes inside)
  `device(N)` and preserves ordered launch.
- `--tree` / `--rounds-table`: print nested `device_wall` sub-phase trees or
  per-round Host/Device/Orch/Sched summaries directly from `$ARTIFACT_DIR/run.log`.

Use `--swimlane`, which preserves host process/thread lanes; `--trace-out` instead
creates synthetic invocation lanes. When `SIMPLER_DEVICE_STRACE_ENABLE=1` is used,
`strace_timing --swimlane` keeps aligned host-clock spans (including
`device_boundaries`) in `traceEvents` and stores raw device-clock spans in
`unalignedDeviceSpans`; `merge_swimlane.py` merges only the host-clock
`traceEvents` and preserves `unalignedDeviceSpans` as metadata (still rejecting
any raw `clk="dev"` entry inside `traceEvents`). Pass multiple log files to the
native converter if needed. Open the combined JSON in Perfetto.

## Check

Confirm the workload succeeded, both traces contain duration events, and the merged
trace contains serving and Simpler lanes with overlapping times. Both sources must
use unshifted host monotonic timestamps in microseconds; overlap alone does not prove
that they came from the same run. Never shift unrelated runs to align them.

Host-only STRACE (`SIMPLER_DEVICE_STRACE_ENABLE=0`) does not provide device-core
lanes or `device_wall`. Host runtime calls (`chip.run.runner_run`,
`chip.run.bind`) may include device execution and waiting, so their durations are
not pure host CPU time; enable `SIMPLER_DEVICE_STRACE_ENABLE=1` and inspect
`strace_timing --tree` / `device_boundaries` when separating host bind overhead
from true NPU execution time. Do not add nested parent and child durations.
Missing model host spans require instrumentation; enabling `verbose` alone cannot
create them.
