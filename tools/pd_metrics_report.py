# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Render PyPTO prefill diagnostics as a standalone HTML report."""

import argparse
from collections import defaultdict
import html
from itertools import groupby
import json
import math
from pathlib import Path


MARKER = "[PD_DIAG] "
COLUMNS = (
    ("ttft", ("P 端", "Prefill TTFT")),
    ("ttft_wall", ("TTFT 对账", "本行墙钟")),
    ("ttft_parts", ("TTFT 对账", "墙钟分解")),
    ("router", ("请求入口", "router")),
    ("req_resolve", ("请求入口", "req_resolve")),
    ("tokenizer", ("请求入口", "tokenizer")),
    ("pd_prepare_wait", ("请求入口", "pd_prepare_wait")),
    ("admission_hash", ("请求入口", "hash")),
    ("admission_other", ("请求入口", "other")),
    ("add_request", ("请求入口", "add_request")),
    ("queue_time", ("schedule", "queue_time")),
    ("hash", ("schedule", "hash")),
    ("lookup", ("schedule", "lookup")),
    ("ddr_restore", ("schedule", "DDR restore")),
    ("alloc", ("schedule", "alloc")),
    ("other", ("schedule", "other")),
    ("dispatch", ("schedule", "dispatch")),
    ("forward", ("模型", "forward · Worker")),
    ("tp", ("模型", "TP")),
    ("device_forward", ("模型", "forward · Device")),
    ("sampling", ("模型", "sampling")),
    ("kv_handoff_wait", ("交接", "kv_handoff_wait")),
    ("kv_transfer_wait", ("交接", "kv_transfer_wait")),
    ("prepare", ("wait_for_save · Step 共享", "prepare")),
    ("put_submit", ("wait_for_save · Step 共享", "put", "submit")),
    ("put_wait", ("wait_for_save · Step 共享", "put", "wait_for_transfer")),
    ("put_finalize", ("wait_for_save · Step 共享", "put", "finalize")),
    ("detokenizer", ("输出", "detokenizer")),
)


def domain(row):
    return tuple(row.get(key) for key in ("host", "pid", "run_id"))


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def read_logs(paths):
    rows, errors = [], []
    for path in paths:
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            for line_no, line in enumerate(stream, 1):
                if MARKER not in line:
                    continue
                try:
                    row = json.loads(line.split(MARKER, 1)[1])
                    if not isinstance(row, dict) or row.get("version") != 2:
                        raise ValueError("expected PyPTO diagnostic version 2")
                    if not isinstance(row.get("event"), str):
                        raise ValueError("event must be a string")
                    for key in ("request_id", "role", "span", "host", "run_id"):
                        if row.get(key) is not None and not isinstance(row[key], str):
                            raise ValueError(f"{key} must be a string")
                    for key in ("pid", "step_id", "engine_index", "chunk", "tp_rank", "device_id"):
                        if row.get(key) is not None and type(row[key]) is not int:
                            raise ValueError(f"{key} must be an integer")
                    members = row.get("request_ids", [])
                    if not isinstance(members, list) or any(not isinstance(rid, str) for rid in members):
                        raise ValueError("request_ids must be a list of strings")
                except ValueError as exc:
                    errors.append(f"{path}:{line_no}: {exc}")
                    continue
                rows.append(row)
    return rows, errors


def interval(row):
    start, end = row.get("start_ns"), row.get("end_ns")
    if type(start) is int and type(end) is int and 0 <= start <= end:
        return start, end
    return None


def good(row):
    return row.get("status", "ok") == "ok"


def metrics(rows, name):
    return [row for row in rows if row.get("span") == name and good(row)]


def measure(rows):
    if not rows:
        return None
    ranges = [interval(row) for row in rows]
    if all(ranges) and len({domain(row) for row in rows}) == 1:
        total = right = 0
        for start, end in sorted(ranges):
            total += max(0, end - max(start, right))
            right = max(right, end)
        return total / 1e6
    if len(rows) == 1 and number(rows[0].get("duration_ns")):
        return rows[0]["duration_ns"] / 1e6
    return None


def request_cells(rows):
    return {
        column: measure(metrics(rows, span))
        for column, span in (
            ("ttft", "prefill_ttft"),
            ("req_resolve", "req_resolve"),
            ("tokenizer", "tokenizer"),
            ("pd_prepare_wait", "pd_prepare_wait"),
            ("admission_hash", "hash"),
            ("admission_other", "other"),
            ("add_request", "add_request"),
            ("queue_time", "schedule.queue_time"),
            ("ddr_restore", "kv.ddr_restore"),
        )
    }


def schedule_cells(rows):
    schedules = metrics(rows, "schedule")
    cells = {
        "schedule": measure(schedules),
        "dispatch": measure(metrics(rows, "schedule.dispatch")),
    }
    parts = []
    for key in ("hash", "lookup", "alloc"):
        events = metrics(rows, f"schedule.{key}")
        cells[key] = measure(events)
        parts.extend(events)
    parents = [interval(row) for row in schedules]
    ranges = [interval(row) for row in parts]
    if parents and all(parents) and all(
        part is not None and any(start <= part[0] <= part[1] <= end for start, end in parents)
        for part in ranges
    ):
        covered = measure(parts) if parts else 0.0
        if covered is not None and cells["schedule"] is not None:
            cells["other"] = max(0.0, cells["schedule"] - covered)
    return cells


def legacy_sampling_return(request, handoff, forward, step):
    ttfts = metrics(request, "prefill_ttft")
    spans = metrics(handoff, "wait_for_save")
    if len(ttfts) != 1 or len(spans) != 1 or len(forward) != 1:
        return None, handoff
    ttft, save, work = (interval(row) for row in (ttfts[0], spans[0], forward[0]))
    if not (ttft and save and work and good(forward[0]) and forward[0]["host"] == ttfts[0]["host"]
            and work[1] == save[0] < ttft[1] <= save[1]):
        return None, handoff
    start, end = save[0], ttft[1]
    returned = {**ttfts[0], "span": "sampling.result_return", "step_id": step,
                "start_ns": start, "end_ns": end, "duration_ns": end - start}
    handoff = [
        {**row, "start_ns": end, "duration_ns": row["end_ns"] - end}
        if row["span"] in ("wait_for_save", "wait_for_save.prepare")
        and (bounds := interval(row)) is not None and bounds[0] == start and bounds[1] >= end
        else row for row in handoff
    ]
    return returned, handoff


def ttft_breakdown(request, steps, worker, transfers, clock, rid, unique_owner):
    ttfts = metrics(request, "prefill_ttft")
    if len(ttfts) != 1 or (bounds := interval(ttfts[0])) is None:
        return {}
    start, end = bounds
    boundaries = [start]
    phases = dict([
        ("req_resolve", metrics(request, "req_resolve")),
        ("tokenizer", metrics(request, "tokenizer")),
        ("add_request", metrics(request, "add_request")),
        ("pd_prepare_wait", metrics(request, "pd_prepare_wait")),
        ("hash", metrics(request, "hash")),
        ("other", metrics(request, "other")),
        ("排队", metrics(request, "schedule.queue_time")),
        ("调度", []),
        ("派发", []),
        ("Worker 执行", []),
        ("采样结果回传", metrics(request, "sampling.result_return")),
        ("kv_handoff_wait", []),
        ("KV 交接", []),
    ])
    for _, step, events in steps:
        scheduled = metrics(events, "schedule")
        queued = [row for row in metrics(events, "schedule.queue_time") if row.get("request_id") == rid]
        starts = [span[0] for row in scheduled + queued if (span := interval(row)) is not None]
        if not starts or not boundaries[-1] <= min(starts) <= end:
            return {}
        boundaries.append(min(starts))
        phases["调度"].extend(scheduled)
        phases["派发"].extend(metrics(events, "schedule.dispatch"))
        forwards = worker[rid, step] if unique_owner else []
        if len(forwards) == 1 and forwards[0]["host"] == clock[0] and good(forwards[0]):
            phases["Worker 执行"].extend(forwards)
        handoff = transfers[clock, rid, step]
        phases["kv_handoff_wait"].extend(metrics(handoff, "kv_handoff_wait"))
        phases["KV 交接"].extend(metrics(handoff, "wait_for_save"))
    boundaries.append(end)
    ranges = [
        (label, span) for label, events in phases.items() for row in events
        if (span := interval(row)) is not None
    ]
    result = {}
    for step, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
        points = {left, right}
        for _, (a, b) in ranges:
            if a < right and b > left:
                points.update((max(left, a), min(right, b)))
        points = sorted(points)
        durations = defaultdict(int)
        for a, b in zip(points, points[1:]):
            label = next((label for label, (x, y) in ranges if x <= a and b <= y), "未归因")
            durations[label] += b - a
        result[step] = {"ttft_wall": right - left, "ttft_parts": durations}
    return result


def group_rows(rows):
    by_request = defaultdict(list)
    by_step = defaultdict(list)
    transfers = defaultdict(list)
    worker = defaultdict(list)
    executor_forward = defaultdict(list)
    devices = defaultdict(list)
    sampling = defaultdict(list)
    router = defaultdict(list)
    for row in rows:
        clock = domain(row)
        rid = row.get("request_id")
        step = row.get("step_id")
        event = row.get("span", "")
        if row.get("role") == "router" and rid and event == "router":
            router[rid].append(row)
        if None in clock or row.get("role") != "prefill":
            continue
        if event == "sampling" and rid:
            sampling[rid, step].append(row)
        elif event == "worker.forward":
            for member in row.get("request_ids", []):
                worker[member, step].append(row)
        elif event == "forward":
            for member in row.get("request_ids", []):
                executor_forward[member, step].append(row)
        elif event in ("device.forward", "device.sampling") and step is not None and row.get("tp_rank") is not None:
            for member in row.get("request_ids", []):
                devices[member, step].append(row)
        elif rid and step is not None and (event.startswith("wait_for_save")
                                          or event in ("kv_handoff_wait", "kv_transfer_wait")):
            transfers[clock, rid, step].append(row)
        elif rid:
            by_request[clock, rid].append(row)
        if step is not None and row.get("engine_index") is not None and event.startswith("schedule"):
            by_step[clock, row["engine_index"], step].append(row)

    by_member = defaultdict(list)
    for (clock, engine, step), events in sorted(by_step.items()):
        members = {rid for event in events for rid in event.get("request_ids", [])}
        for rid in members:
            by_member[clock, rid].append((engine, step, events))

    owners = defaultdict(list)
    for key, request in by_request.items():
        if metrics(request, "req_resolve"):
            owners[key[1]].append(key[0])

    output = []
    for index, (clock, rid) in enumerate(sorted(
        (clock, rid) for rid, clocks in owners.items() for clock in clocks
    ), 1):
        title = f"{rid} · {clock[0]} / {clock[1]} / {clock[2]}"
        steps = by_member[clock, rid]
        request = by_request[clock, rid]
        if steps and len(owners[rid]) == 1 and not metrics(request, "sampling.result_return"):
            _, final_step, _ = steps[-1]
            key = (clock, rid, final_step)
            returned, handoff = legacy_sampling_return(request, transfers[key], worker[rid, final_step], final_step)
            if returned is not None:
                request = [*request, returned]
                transfers[key] = handoff
        breakdown = ttft_breakdown(request, steps, worker, transfers, clock, rid, len(owners[rid]) == 1)
        cells = request_cells(request)
        if len(owners[rid]) == 1:
            cells["router"] = measure(metrics(router[rid], "router"))
        cells.update(breakdown.get(0, {}))
        cells.update(schedule_cells([event for _, _, events in steps for event in events]))
        output.append((index, title, 0, None, cells, "请求入口与调度汇总"))
        for number, (engine, step, events) in enumerate(steps, 1):
            forward = worker[rid, step] if len(owners[rid]) == 1 else []
            # A request/step identifies at most one Worker process in this deployment.
            cells = schedule_cells(events)
            cells.update(breakdown.get(number, {}))
            cells["sampling_return"] = measure([
                row for row in metrics(request, "sampling.result_return") if row.get("step_id") == step
            ])
            queue_events = metrics(events, "schedule.queue_time")
            cells["queue_time"] = measure([
                row for row in queue_events if row.get("request_id") == rid
            ])
            if len(forward) == 1:
                samples = [row for row in sampling[rid, step] if domain(row) == domain(forward[0])]
                cells["sampling"] = measure(metrics(samples, "sampling"))
                spans = [row for row in executor_forward[rid, step] if domain(row) == domain(forward[0])]
                cells["forward"] = measure(metrics(spans, "forward"))
            handoff = transfers[clock, rid, step]
            for phase in ("kv_handoff_wait", "kv_transfer_wait"):
                cells[phase] = measure(metrics(handoff, phase))
            for key, phase in (
                ("prepare", ".prepare"),
                ("put_submit", ".put.submit"), ("put_wait", ".put.wait_for_transfer"),
                ("put_finalize", ".put.finalize"),
            ):
                cells[key] = measure(metrics(handoff, "wait_for_save" + phase))
            note = f"engine {engine} · 原始 step ID {step}"
            ranks = defaultdict(list)
            if len(forward) == 1:
                for event in devices[rid, step]:
                    if domain(event) == domain(forward[0]) and good(event):
                        ranks[event["tp_rank"]].append(event)
            if not ranks:
                output.append((index, title, number, None, cells, note))
            for offset, (rank, observations) in enumerate(sorted(ranks.items())):
                rank_cells = dict(cells) if offset == 0 else {}
                rank_cells["device_forward"] = measure(metrics(observations, "device.forward"))
                rank_cells["device_sampling"] = measure(metrics(observations, "device.sampling"))
                device_ids = {row["device_id"] for row in observations if row.get("device_id") is not None}
                rank_note = f"{note} · device {next(iter(device_ids))}" if len(device_ids) == 1 else note
                output.append((index, title, number, rank, rank_cells, rank_note))
    return output


def header(columns=COLUMNS):
    depth_limit = max(len(path) for _, path in columns)
    rows = [[f'<th rowspan="{depth_limit}">请求</th><th rowspan="{depth_limit}">Step</th>']]
    rows.extend([] for _ in range(1, depth_limit))
    for depth, row in enumerate(rows):
        index = 0
        while index < len(columns):
            path = columns[index][1]
            prefix = path[:depth + 1]
            end = index + 1
            while end < len(columns) and columns[end][1][:depth + 1] == prefix:
                end += 1
            if len(path) > depth:
                height = depth_limit - depth if len(path) == depth + 1 else 1
                row.append(f'<th colspan="{end - index}" rowspan="{height}">{html.escape(path[depth])}</th>')
            index = end
    rows[0].append(f'<th rowspan="{depth_limit}">说明</th>')
    return "".join("<tr>" + "".join(row) + "</tr>" for row in rows)


def render(rows, errors):
    has_legacy = any(cells.get("prepare") is not None or cells.get("add_request") is not None
                     for _, _, _, _, cells, _ in rows)
    legacy_columns = {"add_request", "prepare", "put_submit", "put_wait", "put_finalize", "detokenizer"}
    columns = COLUMNS if has_legacy else tuple(column for column in COLUMNS if column[0] not in legacy_columns)
    options = ['<option value="all">全部请求</option>']
    body = []
    for (index, step), group in groupby(rows, key=lambda row: (row[0], row[2])):
        step_rows = list(group)
        has_device_sampling = any(
            cells.get("device_sampling") is not None
            for _, _, _, rank, cells, _ in step_rows
        )
        rowspan = f' rowspan="{len(step_rows)}"' if len(step_rows) > 1 else ""
        title = step_rows[0][1]
        request_id = title.split(" · ", 1)[0]
        short_id = request_id[:8] + ("…" if len(request_id) > 8 else "")
        short_id, title = map(html.escape, (short_id, title))
        if step == 0:
            options.append(f'<option value="{index}">{title}</option>')
        for offset, (_, _, _, rank, cells, note) in enumerate(step_rows):
            values = []
            if offset == 0:
                values.extend((
                    f'<td class="request-id" title="{title}"{rowspan}>{short_id}</td>',
                    f'<td class="step"{rowspan}>{step}</td>',
                ))
            for key, _ in columns:
                rank_column = key in ("tp", "device_forward") or (key == "sampling" and has_device_sampling)
                if offset and not rank_column:
                    continue
                if key == "tp":
                    value = "-" if rank is None else str(rank)
                elif key == "sampling":
                    samples = (("Device", cells.get("device_sampling")), ("Host", cells.get("sampling")),
                               ("结果回传（Step 共享）", cells.get("sampling_return")))
                    value = "<br>".join(
                        f"{label} {duration:.3f}" for label, duration in samples if duration is not None
                    ) or "-"
                elif key == "ttft_parts":
                    value = "<br>".join(
                        f"{label} {duration / 1e6:.6f}" for label, duration in cells.get(key, {}).items()
                    ) or "-"
                elif key == "ttft_wall":
                    duration = cells.get(key)
                    value = f"{duration / 1e6:.6f}" if duration is not None else "-"
                else:
                    duration = cells.get(key)
                    precision = 6 if key == "ttft" else 3
                    value = f"{duration:.{precision}f}" if duration is not None else "-"
                    if key == "lookup" and duration is None and cells.get("schedule") is not None:
                        value = "0"
                span = "" if rank_column else rowspan
                values.append(f'<td data-stage="{key}"{span}>{value}</td>')
            body.append(f'<tr data-request="{index}">' + "".join(values)
                        + f'<td class="note">{html.escape(note)}</td></tr>')
    if not body:
        body.append(f'<tr><td colspan="{len(columns) + 3}">没有识别到带 prefill 角色的请求日志</td></tr>')
    error_details = ""
    if errors:
        error_details = ("<details><summary>解析问题</summary><pre>"
                         + html.escape("\n".join(errors)) + "</pre></details>")
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyPTO P 节点请求耗时</title><style>
body{font:14px/1.5 system-ui,sans-serif;color:#213047;margin:24px;background:#fff}
h1{font-size:24px;margin:0 0 8px}p{color:#536174}
.sheet{overflow:auto;max-height:76vh;margin-top:16px;border:1px solid #d5dfeb}
select{max-width:88%;padding:5px}
table{border-collapse:separate;border-spacing:0;white-space:nowrap}
th,td{padding:8px;border-right:1px solid #d5dfeb;border-bottom:1px solid #d5dfeb}
thead{position:sticky;top:0;z-index:3;background:#eaf1fa}
thead tr:nth-child(2){background:#eef7f1}thead tr:nth-child(3){background:#fff4df}
td[data-stage]{text-align:right;font-variant-numeric:tabular-nums}
.step,td[data-stage="tp"]{text-align:center}
.request-id,thead tr:first-child th:first-child{position:sticky;left:0;background:#f4f7fb}
.request-id{padding-inline:5px;font:12px ui-monospace,monospace}
.note{text-align:left}tbody tr:hover td{background:#f0f6ff} [hidden]{display:none!important}
</style></head><body><h1>PyPTO P 节点请求耗时</h1>
<p>单位 ms。req_resolve 从 P 端入口量到编码开始。</p>
<p>TTFT 对账采用日志记录的起止点。新日志从 P 请求入口计到 Worker 拿到首 token ID，历史日志采用其原有边界。Step 0 截到首轮起点，后续各行截到下一轮起点，最后一行截到 TTFT 终点。</p>
<p>墙钟分解按入口、排队、调度、派发、Worker 执行、KV 交接的顺序归属重叠区间。仅计入 KV 交接独占的时间，未被日志覆盖的区间显示为未归因。各 TP 的设备读数和调度明细用于解释耗时。</p>
<p>Step 0 展示入口和调度汇总，Step 1 起展示各轮调度。queue_time 按请求记录，lookup、alloc 和 other 是该轮批次共享值。设备 forward 按 TP 展示，sampling 和交接指标按 Step 展示。</p>
<p>schedule.lookup 记录查找可复用 KV 的地址所花的时间。</p>
<p>lookup 为 0 表示该轮有调度记录，但没有 lookup 事件。- 表示该项不适用或无可用读数。Device sampling 按 TP 分行，只有 Host sampling 时按 Step 合并。异步阶段可重叠，各列不相加。</p>
<label for="request">请求 </label><select id="request">""" + "".join(options) + """</select>
<div class="sheet"><table><thead>""" + header(columns) + "</thead><tbody>" + "".join(body) + """</tbody></table></div>
""" + error_details + """<script>
const selector=document.getElementById("request");
selector.addEventListener("change",()=>{
  for(const row of document.querySelectorAll("[data-request]"))
    row.hidden=selector.value!=="all" && row.dataset.request!==selector.value;
});
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("-o", "--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() in {path.resolve() for path in args.logs}:
        parser.error("output must not overwrite an input log")
    rows, errors = read_logs(args.logs)
    report_rows = group_rows(rows)
    args.out.write_text(render(report_rows, errors), encoding="utf-8")
    requests = len({row[0] for row in report_rows})
    print(f"{requests} prefill request(s), {len(errors)} invalid diagnostic(s) -> {args.out}")
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
