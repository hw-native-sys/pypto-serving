# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression checks for diagnostic context and interval evidence."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "pd_diag_under_test",
    Path(__file__).resolve().parents[3] / "pypto_serving/observability/pd_diag.py",
)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


class TestDiagnosticContext(unittest.TestCase):
    def test_batch_members_keep_independent_request_steps(self):
        a = SimpleNamespace(request_id="a", diag_request_step=0, diag_queue_enter_ns=None)
        b = SimpleNamespace(request_id="b", diag_request_step=0, diag_queue_enter_ns=None)
        with patch.object(diag, "interval") as emit:
            for batch_id, members in [(41, [a]), (45, [a, b]), (46, [b])]:
                rows = [SimpleNamespace(request=r) for r in members]
                output = SimpleNamespace(diag_step_id=batch_id, scheduled_requests=rows)
                diag.record_schedule(output, 100, 120, [], engine_index=0)
        self.assertEqual([c.kwargs["request_steps"] for c in emit.call_args_list],
                         [{"a": 1}, {"a": 2, "b": 1}, {"b": 2}])

    def test_router_dispatch_uses_two_elapsed_intervals_from_one_clock(self):
        with patch.dict(os.environ, {"PYPTO_SERVING_PD_DIAG": "1"}), patch.object(diag, "_emit") as emit:
            with patch.object(diag.time, "perf_counter_ns", side_effect=[115, 125]):
                for role in ("prefill", "decode"):
                    headers = {}
                    diag.set_router_duration(headers, start_ns=100)
                    diag.record_router_duration(headers, "request-1", role)
            events = [call.args[0] for call in emit.call_args_list]
            self.assertEqual([(e["role"], e["duration_ns"]) for e in events], [("prefill", 15), ("decode", 25)])
            for malformed in ("", "-15", "bad", "9" * 40):
                diag.record_router_duration({diag.ROUTER_DURATION_HEADER: malformed}, "request-1", "decode")
            self.assertEqual(emit.call_count, 2)

    def test_nested_measurements_keep_request_and_restore_scope(self):
        with patch.dict(os.environ, {"PYPTO_SERVING_PD_DIAG": "1"}), patch.object(diag, "_emit") as emit:
            with diag.request_scope("request-1"):
                with diag.measure("render"):
                    pass
                self.assertEqual(emit.call_args.args[0]["request_id"], "request-1")
                result = emit.call_args.args[0]
                self.assertEqual(result["duration_ns"], result["end_ns"] - result["start_ns"])
            self.assertIsNone(diag.rid_value())


    def test_disabled_measurement_does_not_read_clock(self):
        with patch.dict(os.environ, {"PYPTO_SERVING_PD_DIAG": "0"}), patch.object(
            diag.time, "perf_counter_ns"
        ) as clock:
            with diag.measure("tokenizer"):
                self.assertIsNone(diag.now_ns())
            clock.assert_not_called()

    def test_failed_measurement_preserves_exception_and_explicit_request(self):
        with patch.dict(os.environ, {"PYPTO_SERVING_PD_DIAG": "1"}), patch.object(diag, "_emit") as emit:
            with self.assertRaisesRegex(ValueError, "invalid input"):
                with diag.measure("tokenize", rid="request-2"):
                    raise ValueError("invalid input")
            fields = emit.call_args.args[0]
            self.assertEqual(fields["status"], "error")
            self.assertEqual(fields["request_id"], "request-2")


    def test_schedule_components_are_scoped(self):
        @diag.schedule_part("lookup")
        def lookup():
            return 42

        self.assertEqual(lookup(), 42)
        with diag.schedule_parts(True) as parts:
            self.assertEqual(lookup(), 42)
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0][0], "lookup")
        lookup()
        self.assertEqual(len(parts), 1)

    def test_worker_result_carries_the_logged_interval(self):
        worker = SimpleNamespace(config=SimpleNamespace(executor_kwargs={"execution_role": "prefill"}))
        cmd = SimpleNamespace(step_id=3, prefill_requests=[SimpleNamespace(request_id="request-1")])

        @diag.worker_step
        def run(worker, cmd):
            self.assertEqual(diag.worker_step_id(), 3)
            diag.record_sample_ready("request-1")
            return SimpleNamespace()

        with patch.dict(os.environ, {"PYPTO_SERVING_PD_DIAG": "1"}), patch.object(diag, "_emit") as emit:
            result = run(worker, cmd)
        log = emit.call_args.args[0]
        self.assertEqual(result.worker_interval_ns, (log["start_ns"], log["end_ns"]))
        self.assertLessEqual(log["start_ns"], result.sample_ready_ns["request-1"])
        self.assertLessEqual(result.sample_ready_ns["request-1"], log["end_ns"])
        self.assertIsNone(diag.worker_step_id())

    def test_stream_timing_skips_frames_without_generated_content(self):
        self.assertFalse(diag.has_generated_content({"choices": [{"delta": {"role": "assistant"}}]}))
        self.assertFalse(diag.has_generated_content({"choices": []}))
        self.assertTrue(diag.has_generated_content({"choices": [{"text": "hello"}]}))
        self.assertTrue(diag.has_generated_content({"choices": [{"delta": {"content": "hello"}}]}))

    def test_decode_timing_keeps_first_token_and_first_three_steps(self):
        timing = diag.DecodeTiming("request-1", 0)
        with patch.dict(os.environ, {"PYPTO_SERVING_PD_DIAG": "1"}), patch.object(diag, "_emit") as emit:
            with timing.detokenizer(True):
                pass
            for step in range(1, 5):
                timing.record_step(SimpleNamespace(
                    step_id=step, decode_forward_ns=(1, 2), decode_sampling_fused=False,
                    decode_sampling_ns={"request-1": (2, 3)},
                ))
                with timing.detokenizer(True):
                    pass
        events = [call.args[0] for call in emit.call_args_list]
        self.assertEqual([row["step_id"] for row in events if row["span"] == "forward"], [1, 2, 3])
        self.assertEqual([row["decode_step"] for row in events if row["span"] == "detokenizer"], [0, 1, 2, 3])
        self.assertEqual(sum(row["span"] == "decode_ttft" for row in events), 1)

    def test_prefill_intervals_render_step_and_transfer_rows(self):
        workspace = Path(__file__).resolve().parents[3]
        request = "req-<test>"
        with TemporaryDirectory() as directory:
            log = Path(directory) / "prefill.log"
            report = Path(directory) / "report.html"

            def span(name, start, end, **fields):
                record = {
                    "version": 2, "event": "span", "role": "prefill", "host": "test", "pid": 1,
                    "run_id": "test-run", "span": name, "start_ns": start * 1_000_000,
                    "end_ns": end * 1_000_000, **fields,
                }
                return "[PD_DIAG] " + json.dumps(record) + "\n"

            step = {"engine_index": 0, "step_id": 1, "request_ids": [request]}
            chunk = {"request_id": request, "chunk": 0, "step_id": 1}
            log.write_text("".join((
                span("req_resolve", 0, 2, request_id=request),
                span("tokenizer", 2, 4, request_id=request),
                span("add_request", 4, 10, request_id=request),
                span("schedule.queue_time", 10, 11, request_id=request, **step),
                span("kv.ddr_restore", 10, 11, request_id=request),
                span("schedule", 11, 14, **step),
                span("schedule.dispatch", 14, 15, **step),
                span("schedule.hash", 11, 12, **step),
                span("schedule.lookup", 12, 13, **step),
                span("worker.forward", 15, 20, pid=2, step_id=1, request_ids=[request]),
                span("sampling", 18, 19, request_id=request, pid=2, step_id=1),
                span("device.forward", 16, 18, pid=2, step_id=1, request_ids=[request],
                     tp_rank=0, device_id=4),
                span("device.forward", 16, 19, pid=2, step_id=1, request_ids=[request],
                     tp_rank=1, device_id=5),
                span("device.sampling", 19, 20, pid=2, step_id=1, request_ids=[request],
                     tp_rank=0, device_id=4),
                span("device.forward", 16, 19, pid=7, step_id=1, request_ids=[request],
                     tp_rank=2, device_id=7),
                span("wait_for_save", 20, 29, **chunk),
                span("wait_for_save.prepare", 20, 22, **chunk),
                span("wait_for_save.put", 22, 29, **chunk),
                span("wait_for_save.put.submit", 22, 23, **chunk),
                span("wait_for_save.put.wait_for_transfer", 23, 28, **chunk),
                span("wait_for_save.put.finalize", 28, 29, **chunk),
                span("wait_for_save.put.finalize", 29, 31, **chunk),
                span("prefill.ready", 0, 31, request_id=request),
            )), encoding="utf-8")
            subprocess.run([sys.executable, str(workspace / "tools/pd_metrics_report.py"),
                            str(log), "-o", str(report)], check=True, capture_output=True)
            text = report.read_text(encoding="utf-8")
            self.assertIn("req-&lt;test&gt;", text)
            self.assertIn("Original step ID 1", text)
            self.assertEqual(text.count('<tr data-request="1">'), 3)
            self.assertIn('<td class="step">0</td>', text)
            self.assertIn('<td class="step" rowspan="2">1</td>', text)
            request_row, worker_row, peer_row = text.split('<tr data-request="1">')[1:]
            self.assertIn('data-stage="device_forward">2.000', worker_row)
            self.assertIn('data-stage="device_forward">3.000', peer_row)
            self.assertIn('data-stage="sampling">Device 1.000<br>Host 1.000', worker_row)
            self.assertIn('data-stage="sampling">-</td>', peer_row)
            self.assertIn("device 4", worker_row)
            self.assertIn("device 5", peer_row)
            self.assertNotIn('data-stage="put_wait"', peer_row)
            self.assertNotIn('data-stage="schedule"', text)
            self.assertIn('data-stage="device_forward">-</td>', request_row)
            self.assertIn('data-stage="lookup">1.000</td>', request_row)
            self.assertIn('data-stage="put_wait" rowspan="2">5.000', worker_row)
            self.assertIn('data-stage="put_finalize" rowspan="2">3.000', worker_row)
            self.assertLess(worker_row.index('data-stage="tp"'), worker_row.index('data-stage="device_forward"'))
            for key, value in (
                ("req_resolve", "2.000"), ("add_request", "6.000"), ("queue_time", "1.000"),
                ("hash", "1.000"), ("detokenizer", "-"),
            ):
                self.assertIn(f'data-stage="{key}">{value}</td>', text)
            self.assertNotIn('data-stage="other"', text)


if __name__ == "__main__":
    unittest.main()
