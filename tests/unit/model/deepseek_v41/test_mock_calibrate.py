# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for tools/v41_mock_calibrate.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_calibrate_module():
    tool_path = Path(__file__).resolve().parents[4] / "tools" / "v41_mock_calibrate.py"
    spec = importlib.util.spec_from_file_location("v41_mock_calibrate", tool_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


CAL = _load_calibrate_module()


def _write_synthetic_trace_dir(
    root: Path,
    *,
    pf_chip_ms: list[float],
    dc_chip_ms: list[float],
    pf_prep_ms: float = 22.0,
    pf_bind_ms: float = 10.0,
    dc_prep_ms: float = 1.1,
    dc_bind_ms: float = 4.2,
    overlap_decode_steps: int = 2,
    pf_outer_seed_ms: float = 9.5,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    trace_events: list[dict[str, object]] = []
    swimlane_events: list[dict[str, object]] = []

    t_us = 1_000_000.0
    step_id = 100
    run_id = 50

    # Emit Prefill steps interleaved with overlapping Decode steps whose Host spans wait on Prefill.
    dc_idx = 0
    for pf_idx, pf_ms in enumerate(pf_chip_ms):
        # First prefill step simulates a smaller partial chunk (half prepare time);
        # subsequent steps simulate full-chunk prepare running async while prior decode finishes.
        prep_dur = (pf_prep_ms * 0.5 if pf_idx == 0 else pf_prep_ms) * 1000.0
        disp_dur = pf_bind_ms * 1000.0
        recl_dur = pf_ms * 1000.0
        prep_ts = t_us - 15_000.0 if pf_idx > 0 else t_us
        trace_events.append({
            "ph": "X", "name": "v41.V41ModelRunner.prepare_prefill",
            "ts": prep_ts, "dur": prep_dur, "pid": 1, "tid": 10,
        })
        disp_ts = max(t_us, prep_ts + prep_dur)
        trace_events.append({
            "ph": "X", "name": "WorkerProcess.dispatch_prefill",
            "ts": disp_ts, "dur": disp_dur, "pid": 1, "tid": 11,
            "args": {"step_id": step_id},
        })
        trace_events.append({
            "ph": "X", "name": "v41.V41ModelRunner.dispatch_prepared_prefill",
            "ts": disp_ts + 10.0, "dur": disp_dur, "pid": 1, "tid": 11,
        })
        recl_ts = disp_ts + disp_dur
        trace_events.append({
            "ph": "X", "name": "v41.V41ModelRunner.reclaim_prepared_prefill",
            "ts": recl_ts, "dur": recl_dur, "pid": 1, "tid": 12,
        })
        # Multi-rank simpler events (rank 7 is slowest, matching real max-rank sync)
        for rank in range(8):
            rank_dur = (pf_ms - 0.5 * (7 - rank)) * 1000.0
            swimlane_events.append({
                "ph": "X", "name": f"run{run_id} Chip Execution",
                "ts": recl_ts, "dur": rank_dur, "pid": 2, "tid": rank,
            })
            if pf_idx == 0 and pf_outer_seed_ms > 0:
                swimlane_events.append({
                    "ph": "X", "name": f"run{run_id} chip.run.bind.calendar.outer_seed",
                    "ts": disp_ts, "dur": pf_outer_seed_ms * 1000.0, "pid": 2, "tid": rank,
                })
        step_id += 1
        run_id += 1

        # Overlapping decode step that blocks inside prepare/dispatch waiting for Prefill!
        if dc_idx < overlap_decode_steps and dc_idx < len(dc_chip_ms):
            dc_ms = dc_chip_ms[dc_idx]
            ov_ts = recl_ts + 5000.0
            trace_events.append({
                "ph": "X", "name": "v41.V41ModelRunner.prepare_decode",
                "ts": ov_ts, "dur": 19_000.0, "pid": 1, "tid": 10,
            })
            trace_events.append({
                "ph": "X", "name": "WorkerProcess.dispatch_decode",
                "ts": ov_ts + 20_000.0, "dur": 350_000.0, "pid": 1, "tid": 11,
                "args": {"step_id": step_id},
            })
            trace_events.append({
                "ph": "X", "name": "v41.V41ModelRunner.dispatch_prepared_decode",
                "ts": ov_ts + 20_010.0, "dur": 350_000.0, "pid": 1, "tid": 11,
            })
            trace_events.append({
                "ph": "X", "name": "v41.V41ModelRunner.reclaim_prepared_decode",
                "ts": recl_ts + recl_dur + 5000.0, "dur": dc_ms * 1000.0, "pid": 1, "tid": 12,
            })
            for rank in range(8):
                swimlane_events.append({
                    "ph": "X", "name": f"run{run_id} Chip Execution",
                    "ts": recl_ts + recl_dur + 5000.0, "dur": (dc_ms - 0.1 * (7 - rank)) * 1000.0,
                    "pid": 2, "tid": rank,
                })
            step_id += 1
            run_id += 1
            dc_idx += 1
            t_us = recl_ts + recl_dur + dc_ms * 1000.0 + 10_000.0
        else:
            t_us = recl_ts + recl_dur + 10_000.0

    # Clean steady-state Decode steps after all Prefills complete.
    for i in range(dc_idx, len(dc_chip_ms)):
        dc_ms = dc_chip_ms[i]
        # Give a single transition queueing spike on the very first clean decode step
        bind_ms = 24.0 if i == dc_idx else dc_bind_ms
        trace_events.append({
            "ph": "X", "name": "v41.V41ModelRunner.prepare_decode",
            "ts": t_us, "dur": dc_prep_ms * 1000.0, "pid": 1, "tid": 10,
        })
        disp_ts = t_us + dc_prep_ms * 1000.0
        trace_events.append({
            "ph": "X", "name": "WorkerProcess.dispatch_decode",
            "ts": disp_ts, "dur": bind_ms * 1000.0, "pid": 1, "tid": 11,
            "args": {"step_id": step_id},
        })
        trace_events.append({
            "ph": "X", "name": "v41.V41ModelRunner.dispatch_prepared_decode",
            "ts": disp_ts + 10.0, "dur": bind_ms * 1000.0, "pid": 1, "tid": 11,
        })
        recl_ts = disp_ts + bind_ms * 1000.0
        trace_events.append({
            "ph": "X", "name": "v41.V41ModelRunner.reclaim_prepared_decode",
            "ts": recl_ts, "dur": dc_ms * 1000.0, "pid": 1, "tid": 12,
        })
        for rank in range(8):
            swimlane_events.append({
                "ph": "X", "name": f"run{run_id} Chip Execution",
                "ts": recl_ts, "dur": (dc_ms - 0.1 * (7 - rank)) * 1000.0,
                "pid": 2, "tid": rank,
            })
        step_id += 1
        run_id += 1
        t_us = recl_ts + dc_ms * 1000.0 + 2_000.0

    (root / "trace.json").write_text(json.dumps({"traceEvents": trace_events}), encoding="utf-8")
    (root / "simpler-host-swimlane.json").write_text(
        json.dumps({"traceEvents": swimlane_events}), encoding="utf-8",
    )
    return root


def test_extract_strips_cross_phase_wait_and_finds_plateau(tmp_path: Path):
    # Ramp-up (10.5, 12.0), plateau (16.0 x 6), tail-drain (10.0 x 3)
    dc_series = [10.5, 12.0, 16.0, 16.1, 15.9, 16.0, 16.2, 15.8, 10.2, 10.0, 9.8]
    pf_series = [235.0, 360.0, 359.5, 360.5]
    tdir = _write_synthetic_trace_dir(
        tmp_path / "run_c64",
        pf_chip_ms=pf_series,
        dc_chip_ms=dc_series,
        pf_prep_ms=48.0,
        pf_bind_ms=19.5,
        dc_prep_ms=1.05,
        dc_bind_ms=4.10,
        overlap_decode_steps=2,
        pf_outer_seed_ms=9.3,
    )

    m = CAL.extract_trace_metrics(trace_dir=tdir)
    assert m.alignment_mode == "exact_step_order"
    assert m.device_source == "simpler_chip_execution"
    assert m.prefill_device.plateau_ms == pytest.approx(360.0, abs=0.3)
    assert m.decode_device.plateau_ms == pytest.approx(16.0, abs=0.2)
    # Cross-phase waits (19ms prep, 350ms disp) and transition spike (24ms) must be stripped!
    assert m.decode_host_filtered_overlap == 2
    assert m.decode_host_prepare_ms == pytest.approx(1.05, abs=0.05)
    assert m.decode_host_bind_ms == pytest.approx(4.10, abs=0.05)
    assert m.prefill_host_prepare_ms == pytest.approx(48.0, abs=0.1)
    assert m.prefill_host_bind_ms == pytest.approx(19.5, abs=0.1)
    assert m.prefill_outer_seed_ms == pytest.approx(9.3, abs=0.05)


def test_fit_prefill_3param_exact_recovery():
    true_base, true_tok, true_quad = 12.5, 0.031, 0.085
    anchors = []
    for n, ctx in [(1024, 0), (2048, 0), (4096, 0), (4096, 32768), (4096, 65536)]:
        quad_m = (n * (ctx + 0.5 * n)) / 1e6
        ms = true_base + true_tok * n + true_quad * quad_m
        anchors.append(CAL.PrefillAnchor(new_tokens=n, ctx_before=ctx, device_ms=ms))

    fit = CAL.fit_prefill_model(anchors, CAL.DEFAULT_TIMING_CONFIG)
    assert "3-param OLS" in fit.mode
    assert fit.params["prefill_base_ms"] == pytest.approx(true_base, abs=1e-3)
    assert fit.params["prefill_per_token_ms"] == pytest.approx(true_tok, abs=1e-5)
    assert fit.params["prefill_attn_quad_ms_per_m"] == pytest.approx(true_quad, abs=1e-4)
    assert fit.max_abs_err_ms is not None and fit.max_abs_err_ms < 1e-3


def test_fit_decode_3param_exact_recovery():
    true_base, true_req, true_kv = 8.4, 0.92, 0.0045
    anchors = []
    for bs, ctx in [(4, 8192), (8, 8192), (16, 8192), (8, 65536), (16, 65536)]:
        ms = true_base + true_req * bs + true_kv * bs * (ctx / 1000.0)
        anchors.append(CAL.DecodeAnchor(batch_per_dp=bs, ctx_len=ctx, device_ms=ms))

    fit = CAL.fit_decode_model(anchors, CAL.DEFAULT_TIMING_CONFIG)
    assert "3-param OLS" in fit.mode
    assert fit.params["decode_base_ms"] == pytest.approx(true_base, abs=1e-3)
    assert fit.params["decode_per_req_ms"] == pytest.approx(true_req, abs=1e-4)
    assert fit.params["decode_kv_per_req_k_ms"] == pytest.approx(true_kv, abs=1e-5)
    assert fit.max_abs_err_ms is not None and fit.max_abs_err_ms < 1e-3


def test_cli_multi_probe_end_to_end_and_config_schema(tmp_path: Path):
    # Create 3 synthetic probes matching a known ground-truth model
    p1 = _write_synthetic_trace_dir(
        tmp_path / "p_b4_8k",
        pf_chip_ms=[10.0 + 0.03 * 2048 + 0.08 * (2048 * 1024 / 1e6)] * 3,
        dc_chip_ms=[8.0 + 0.9 * 4 + 0.004 * 4 * 8.192] * 8,
        dc_prep_ms=0.9,
        dc_bind_ms=3.8,
        overlap_decode_steps=1,
    )
    p2 = _write_synthetic_trace_dir(
        tmp_path / "p_b16_8k",
        pf_chip_ms=[10.0 + 0.03 * 4096 + 0.08 * (4096 * 2048 / 1e6)] * 3,
        dc_chip_ms=[8.0 + 0.9 * 16 + 0.004 * 16 * 8.192] * 8,
        dc_prep_ms=1.1,
        dc_bind_ms=4.0,
        overlap_decode_steps=1,
    )
    p3 = _write_synthetic_trace_dir(
        tmp_path / "p_b8_64k",
        pf_chip_ms=[10.0 + 0.03 * 4096 + 0.08 * (4096 * (65536 + 2048) / 1e6)] * 3,
        dc_chip_ms=[8.0 + 0.9 * 8 + 0.004 * 8 * 65.536] * 8,
        dc_prep_ms=1.0,
        dc_bind_ms=3.9,
        overlap_decode_steps=1,
    )
    out_json = tmp_path / "calibrated.json"
    rc = CAL.main([
        "--probe", f"{p1}:pf_tok=2048,pf_ctx=0,dc_bs=4,dc_ctx=8192",
        "--probe", f"{p2}:pf_tok=4096,pf_ctx=0,dc_bs=16,dc_ctx=8192",
        "--probe", f"{p3}:pf_tok=4096,pf_ctx=65536,dc_bs=8,dc_ctx=65536",
        "--out", str(out_json),
    ])
    assert rc == 0
    cfg = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(cfg.keys()) == set(CAL.DEFAULT_TIMING_CONFIG.keys())
    assert cfg["prefill_base_ms"] == pytest.approx(10.0, abs=0.05)
    assert cfg["prefill_per_token_ms"] == pytest.approx(0.03, abs=1e-4)
    assert cfg["prefill_attn_quad_ms_per_m"] == pytest.approx(0.08, abs=1e-3)
    assert cfg["decode_base_ms"] == pytest.approx(8.0, abs=0.05)
    assert cfg["decode_per_req_ms"] == pytest.approx(0.9, abs=1e-3)
    assert cfg["decode_kv_per_req_k_ms"] == pytest.approx(0.004, abs=1e-4)
    assert cfg["decode_host_prepare_ms"] == pytest.approx(1.0, abs=0.05)
    assert cfg["decode_host_bind_ms"] == pytest.approx(3.9, abs=0.05)


def test_parse_probe_spec_rejects_unknown_key():
    with pytest.raises(ValueError, match="Unknown probe key"):
        CAL.parse_probe_spec("/tmp/foo:bad_key=1")


def test_calibrated_config_schema_matches_timing_config(tmp_path: Path, monkeypatch):
    from pypto_serving.model.deepseek_v41.mock_sim import V41MockTimingConfig

    assert set(CAL.DEFAULT_TIMING_CONFIG.keys()) == set(V41MockTimingConfig.__dataclass_fields__.keys())
    out_json = tmp_path / "roundtrip.json"
    rc = CAL.main([
        "--prefill-anchor", "4096,0,165.0",
        "--decode-anchor", "8,8192,15.8",
        "--out", str(out_json),
    ])
    assert rc == 0
    monkeypatch.setenv("PYPTO_V41_MOCK_CONFIG", str(out_json))
    cfg = V41MockTimingConfig.from_env()
    assert cfg.prefill_ep_weight == pytest.approx(0.5)
    assert cfg.decode_base_ms > 0.0
