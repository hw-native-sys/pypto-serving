# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Request breakdown contract and integration with the ServingBench v4.2 collector."""

import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from tools.servingbench.pd_diag_fetcher import adapt


PROFILE = Path(__file__).resolve().parents[3] / "tools" / "servingbench" / "config"
P_STAGES = [
    "router", "req_resolve", "tokenizer", "pd_prepare_wait", "add_request", "hash",
    "schedule", "forward", "kv_handoff_wait", "sampling",
]
SCHEDULE = ["queue_time", "lookup", "alloc", "dispatch"]
D_STAGES = ["router", "req_resolve", "prepare", "wait_for_kv", "add_request", "detokenizer"]
DECODE = ["forward", "sampling", "detokenizer"]


class TestPDRequestContract(unittest.TestCase):
    def test_profile_matches_request_breakdown(self):
        sides = json.loads((PROFILE / "segments.json").read_text(encoding="utf-8"))["sides"]
        p_stages = {node["id"]: node for node in sides["prefill"]["ttft"]}
        self.assertEqual(list(p_stages), P_STAGES)
        self.assertEqual([n["id"] for n in p_stages["schedule"]["children"]], SCHEDULE)
        self.assertEqual([n["id"] for n in sides["decode"]["ttft"]], D_STAGES)
        self.assertEqual([n["id"] for n in sides["decode"]["tpot"]], DECODE)

    @unittest.skipUnless(os.getenv("SERVINGBENCH_ROOT"), "Set SERVINGBENCH_ROOT to a ServingBench v4.2 checkout")
    def test_shared_step_and_separate_router_timings_in_upstream_document(self):
        upstream = Path(os.environ["SERVINGBENCH_ROOT"]) / "panel2-v4/v4.2/pd-diag-fetcher"
        with patch.object(sys, "path", [str(upstream), *sys.path]):
            from collector import Collector
            from pdcalc import Rules, segment_defs

        rules = Rules(json.loads((PROFILE / "segments.json").read_text(encoding="utf-8")), "model")
        paths = {definition["doc_path"] for definition in segment_defs(rules)}
        self.assertIn("ttft.p.schedule.sub.lookup.ms", paths)
        config = json.loads((PROFILE / "fetcher.json").read_text(encoding="utf-8"))
        docs = {}
        collector = Collector(rules, config, lambda doc, version, closed: docs.update({doc["request_id"]: doc}), 0)
        adapt(collector)
        seq = 0

        def send(side, name, ms, **fields):
            nonlocal seq
            seq += 1
            event = dict(version=2, span=name, status="ok", wall_ns=1_000_000_000 + seq * 1_000_000,
                         role=side, duration_ns=ms * 1_000_000, **fields)
            collector.feed(side, side, "pypto", seq, json.dumps(event), 1)

        for rid in ("a", "b"):
            send("prefill", "router", 2, request_id=rid)
            send("decode", "router", 7, request_id=rid)
            send("prefill", "add_request", 3, request_id=rid)
            send("prefill", "hash", 1, request_id=rid)
            send("prefill", "schedule.queue_time", 4, request_id=rid, request_ids=["a", "b"], step_id=5)
        for name, ms in [("schedule", 10), ("schedule.lookup", 2), ("schedule.alloc", 3), ("schedule.dispatch", 5)]:
            send("prefill", name, ms, request_ids=["a", "b"], step_id=5)
        send("prefill", "forward", 8, request_ids=["a", "b"], tp_rank=1, step_id=5)
        for rid in ("a", "b"):
            for step in (1, 2, 3):
                for name in DECODE:
                    send("decode", name, step, request_id=rid, decode_step=step)
                send("decode", "output_interval", step * 3, request_id=rid, output_index=step)
            send("decode", "detokenizer", 8, request_id=rid, decode_step=0)
            for side in ("prefill", "decode"):
                send(side, side + "_ttft", 30, request_id=rid)
                send(side, "http_complete", 40, request_id=rid)
        collector.tick(60)

        self.assertEqual(set(docs), {"a", "b"})
        for doc in docs.values():
            p_side = doc["ttft"]["p"]
            self.assertEqual(p_side["add_request"]["ms"], 3)
            self.assertEqual(p_side["router"]["ms"], 2)
            self.assertEqual(doc["ttft"]["d"]["router"]["ms"], 7)
            self.assertEqual(doc["ttft"]["d"]["detokenizer"]["ms"], 8)
            self.assertEqual(doc["tpot"]["steps"], 3)
            for name in DECODE:
                self.assertEqual(doc["tpot"]["d"][name]["per_step_ms"], 2)
            self.assertEqual(doc["latency_ms"]["tpot"], 6)
            self.assertEqual(p_side["schedule"]["ms"], 20)
            self.assertEqual([p_side["schedule"]["sub"][name]["ms"] for name in SCHEDULE], [4, 1, 2, 3, 5])
            self.assertNotIn("other", p_side)
            self.assertTrue(any(s.get("tp_rank") == 1 and s["step_id"] == 5 for s in doc["pypto_spans"]))
