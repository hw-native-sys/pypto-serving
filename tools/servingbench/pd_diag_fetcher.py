# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Run the ServingBench v4.2 fetcher with a PyPTO span input adapter (Linux)."""

import argparse
import json
from pathlib import Path
import sys


def adapt(collector):
    """Use upstream request state, closure, late updates, recovery and document writer."""
    original_feed = collector.feed
    original_emit = collector.emit_doc

    def feed(source, side, role, seq, line, now):
        if role != "pypto":
            return original_feed(source, side, role, seq, line, now)
        try:
            span = json.loads(line)
            stamp = span["wall_ns"] // 1_000_000
            name = span["span"]
            rid = span.get("request_id")
            members = [rid] if rid else span.get("request_ids", [])
            if span.get("version") != 2 or not isinstance(name, str) or not isinstance(members, list):
                raise ValueError("unsupported span")
        except (ValueError, KeyError, TypeError):
            collector.c["unparsed"] += 1
            return
        if span.get("event") == "pd_proxy_request":
            # Router line: hand it to the upstream proxy branch (official
            # TTFT/E2E from the Router clock, closure rule "complete").
            # The upstream feed parses full log lines (pdcalc.LINE), so wrap
            # the bare JSON into that shape first.
            from datetime import datetime, timezone
            ts = datetime.fromtimestamp(span["wall_ns"] / 1e9, timezone.utc).isoformat(
                timespec="milliseconds")
            wrapped = f"{ts} (proxy pid=0) INFO [pypto] [PD_DIAG] {line}"
            return original_feed(source, side, "proxy", seq, wrapped, now)
        collector.c["records"] += 1
        collector.sides_of[source] = side
        for rid in dict.fromkeys(m for m in members if isinstance(m, str) and m):
            row = dict(ts=stamp, x=rid, instance=source, side=side, config_id=collector.rules.config_id,
                       pypto_span=span, source_seq=seq, proc="worker", src=(source, role, span.get("pid")))
            flag = None
            if name in ("prefill_ttft", "decode_ttft"):
                flag = (side, "core")
            if name == "http_complete":
                flag = (side, "http")
            if name in ("req_resolve", "http_complete", "prefill_ttft", "decode_ttft"):
                row["proc"] = "api"
            elif name.startswith("schedule") or name in ("hash", "add_request"):
                row["proc"] = "engine"
            collector._add(rid, source, seq, "line", row, now, side=side, flag=flag)

    def emit(doc, version, closed):
        rows = collector.reqs[doc["request_id"]].data["line"]
        details = [r for r in rows if "pypto_span" in r]
        # The scheduler owns request-local ordinals. Resolve shared worker events
        # after collection so the order in which processes were polled is irrelevant.
        rid = doc["request_id"]
        ordinals = {}
        for row in details:
            span = row["pypto_span"]
            if span["span"] == "schedule" and rid in span.get("request_steps", {}):
                ordinals[row["instance"], span["step_id"]] = span["request_steps"][rid]
        spans = []
        for row in details:
            span = row["pypto_span"]
            ordinal = (span.get("decode_step") if span.get("role") == "decode"
                       else ordinals.get((row["instance"], span.get("step_id"))))
            spans.append(dict(span, request_step=ordinal) if ordinal is not None else span)
        doc["pypto_spans"] = spans
        intervals = []
        steps = set()
        for row in details:
            span = row["pypto_span"]
            ns = span.get("duration_ns")
            if span.get("status") != "ok" or type(ns) is not int or ns < 0:
                continue
            side = "d" if row["side"] == "decode" else "p"
            name = span["span"]
            ms = ns / 1_000_000
            if name in ("prefill_ttft", "decode_ttft"):
                doc["latency_ms"][side + "_total"] = ms
            if name == "end_to_end_ttft":
                doc["latency_ms"]["ttft"] = ms
            if name == "output_interval":
                intervals.append(ms)
            phase = "ttft"
            if side == "d" and span.get("decode_step", 0) > 0:
                phase = "tpot"
                steps.add(span["decode_step"])
            node = doc[phase][side]
            if name.startswith("schedule."):
                # Child segments live under the parent's "sub" mapping.
                schedule = node.get("schedule")
                cell = schedule.get("sub", {}).get(name.removeprefix("schedule.")) \
                    if isinstance(schedule, dict) else None
            else:
                cell = node.get(name)
            if cell:
                cell["ms"] = (cell["ms"] or 0) + ms
        doc["tpot"]["steps"] = len(steps)
        for cell in doc["tpot"]["d"].values():
            if cell["ms"] is not None and steps:
                cell["per_step_ms"] = cell["ms"] / len(steps)
        if intervals:
            doc["latency_ms"]["tpot"] = sum(intervals) / len(intervals)
        # Fold the Router's request_summary into tokens/result (they have no
        # other source: the pypto spans carry no api_summary records).
        for row in details:
            span = row["pypto_span"]
            if span.get("span") == "request_summary":
                if doc["tokens"].get("prompt") is None and span.get("prompt_tokens") is not None:
                    doc["tokens"]["prompt"] = span["prompt_tokens"]
                if doc["tokens"].get("output") is None and span.get("output_tokens") is not None:
                    doc["tokens"]["output"] = span["output_tokens"]
                if not doc["result"].get("finish_reason") and span.get("finish_reason"):
                    doc["result"]["finish_reason"] = span["finish_reason"]
                if not doc["result"].get("status") and span.get("status"):
                    doc["result"]["status"] = span["status"]
                break
        # Fold the Router's proxy row into latency_ms (official TTFT/E2E from
        # the Router clock; P/D TTFTs overlap so only the Router sees the real
        # end-to-end). The segments contract has no proxy nodes, so pdcalc's
        # proxy_sourced path is empty - set it here instead.
        proxy_rows = collector.reqs[doc["request_id"]].data["proxy"]
        if proxy_rows:
            px = proxy_rows[-1]
            if px.get("ttft_ms") is not None:
                doc["latency_ms"]["ttft"] = px["ttft_ms"]
                doc["latency_ms"]["starts_at"] = "proxy"
            if px.get("e2e_ms") is not None:
                doc["latency_ms"]["e2e"] = px["e2e_ms"]
            if px.get("http_status") is not None:
                doc["result"]["http_status"] = px["http_status"]
        # The segments contract has no proxy nodes, so pdcalc's not_collected
        # marks latency_ms.ttft/e2e as missing even though we just filled them.
        # Scrub those from the missing list to avoid downstream misjudgment.
        filled = {"latency_ms.ttft", "latency_ms.e2e"}
        doc["missing"] = [m for m in (doc.get("missing") or []) if m not in filled]
        original_emit(doc, version, closed)

    collector.feed = feed
    collector.emit_doc = emit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--servingbench", type=Path, required=True, help="ServingBench checkout")
    parser.add_argument("--config", type=Path, required=True, help="ServingBench fetcher.json")
    args = parser.parse_args()
    upstream = args.servingbench / "panel2-v4/v4.2/pd-diag-fetcher"
    if not (upstream / "pd_fetcher.py").is_file():
        parser.error(f"Missing ServingBench v4.2 fetcher in {upstream}")
    sys.path.insert(0, str(upstream.resolve()))
    from pd_fetcher import Fetcher

    fetcher = Fetcher(str(args.config))
    adapt(fetcher.col)
    fetcher.run()


if __name__ == "__main__":
    main()
