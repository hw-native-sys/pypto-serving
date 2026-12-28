# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Calibrate DeepSeek V4.1 TimedMock parameters from real NPU trace/swimlane artifacts.

Extracts pure NPU device execution times (from ``simpler-host-swimlane.json`` when
available, with ``trace.json`` reclaim spans as fallback) and cross-phase-wait-stripped
Host prepare/bind times (from ``trace.json``), then fits decoupled Prefill and Decode
timing parameters via ordinary least squares and emits a ``PYPTO_V41_MOCK_CONFIG`` JSON.

Examples:
    # Inspect a single trace directory (no fitting needed):
    python tools/v41_mock_calibrate.py --trace-dir /path/to/trace_dir

    # Fit from multiple tagged single-node probe directories:
    python tools/v41_mock_calibrate.py \
        --probe /path/short_b4:pf_tok=4096,pf_ctx=0,dc_bs=4,dc_ctx=8192 \
        --probe /path/short_b16:pf_tok=4096,pf_ctx=0,dc_bs=16,dc_ctx=8192 \
        --probe /path/long_b8:pf_tok=4096,pf_ctx=65536,dc_bs=8,dc_ctx=65536 \
        --out calibrated_v41_mock.json

    # Fit directly from explicit measured anchors + optional trace for Host timings:
    python tools/v41_mock_calibrate.py \
        --prefill-anchor 2048,0,78.0 \
        --prefill-anchor 4096,0,146.0 \
        --prefill-anchor 4096,65536,167.0 \
        --decode-anchor 4,8192,11.2 \
        --decode-anchor 16,8192,22.0 \
        --decode-anchor 8,65536,16.2 \
        --trace-dir /path/to/trace_dir \
        --out calibrated_v41_mock.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import statistics
import sys


# Defaults mirroring V41MockTimingConfig in pypto_serving/model/deepseek_v41/mock_sim.py.
DEFAULT_TIMING_CONFIG: dict[str, object] = {
    "time_scale": 1.0,
    "prefill_base_ms": 10.0,
    "prefill_per_token_ms": 0.033,
    "prefill_ep_weight": 0.5,
    "prefill_attn_quad_ms_per_m": 0.075,
    "prefill_host_prepare_ms": 12.0,
    "prefill_host_bind_ms": 8.0,
    "prefill_calendar_miss_ms": 55.0,
    "decode_base_ms": 7.6,
    "decode_per_req_ms": 0.88,
    "decode_kv_per_req_k_ms": 0.003,
    "decode_non_uniform_skew_ms": 2.7,
    "decode_lm_head_tp8_ms": 0.35,
    "decode_inter_step_gap_ms": 0.15,
    "decode_host_prepare_ms": 0.85,
    "decode_host_bind_ms": 1.25,
    "decode_calendar_miss_ms": 35.0,
    "transfer_base_ms": 5.5,
    "transfer_bw_gbps": 4.0,
    "dspark_accept_probs": [0.10, 0.20, 0.35, 0.35],
    "window_pages": -1,
    "c2a_pages": -1,
    "c1a_pages": -1,
    "output_token_id": -1,
    "stats_out_path": "",
}

_RUN_OP_RE = re.compile(r"^run(\d+)\s+(.+)$")


@dataclass(frozen=True)
class PrefillAnchor:
    """Single measured Prefill device anchor point."""

    new_tokens: int
    ctx_before: int
    device_ms: float
    source: str = "cli"

    @property
    def quad_m(self) -> float:
        """Quadratic attention term matching V41MockModelRunner._estimate_prefill_ms."""
        avg_ctx = self.ctx_before + 0.5 * self.new_tokens
        return (self.new_tokens * avg_ctx) / 1e6


@dataclass(frozen=True)
class DecodeAnchor:
    """Single measured uniform Decode device anchor point."""

    batch_per_dp: int
    ctx_len: int
    device_ms: float
    source: str = "cli"

    @property
    def batch_ctx_k(self) -> float:
        """KV scaling term matching V41MockModelRunner._estimate_decode_ms."""
        return self.batch_per_dp * (self.ctx_len / 1000.0)


@dataclass
class PhaseDistribution:
    """Summary statistics of per-step durations (milliseconds)."""

    count: int = 0
    min_ms: float | None = None
    p50_ms: float | None = None
    p90_ms: float | None = None
    max_ms: float | None = None
    plateau_ms: float | None = None
    plateau_count: int = 0
    plateau_indices: list[int] = field(default_factory=list)

    def select(self, mode: str) -> float | None:
        if mode == "median":
            return self.p50_ms
        return self.plateau_ms if self.plateau_ms is not None else self.p50_ms


@dataclass
class TraceMetrics:
    """Extracted device and wait-stripped Host metrics from one trace directory."""

    label: str
    trace_path: Path | None
    swimlane_path: Path | None
    alignment_mode: str = "none"
    device_source: str = "none"
    prefill_device: PhaseDistribution = field(default_factory=PhaseDistribution)
    decode_device: PhaseDistribution = field(default_factory=PhaseDistribution)
    prefill_host_prepare_ms: float | None = None
    prefill_host_prepare_n: int = 0
    prefill_host_bind_ms: float | None = None
    prefill_host_bind_n: int = 0
    decode_host_prepare_ms: float | None = None
    decode_host_prepare_n: int = 0
    decode_host_bind_ms: float | None = None
    decode_host_bind_n: int = 0
    decode_host_filtered_overlap: int = 0
    prefill_outer_seed_ms: float | None = None
    prefill_outer_seed_n: int = 0
    decode_outer_seed_ms: float | None = None
    decode_outer_seed_n: int = 0


@dataclass
class FitResult:
    """Result of fitting a subset of timing parameters."""

    params: dict[str, float]
    mode: str
    residuals: list[dict[str, object]]
    mae_ms: float | None = None
    max_abs_err_ms: float | None = None


def _percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _summarize_phase(values: list[float], *, drop_warmup: int = 0) -> PhaseDistribution:
    if not values:
        return PhaseDistribution()
    trimmed = values[drop_warmup:] if len(values) > drop_warmup else list(values)
    offset = len(values) - len(trimmed)
    p50 = statistics.median(trimmed)
    p90 = _percentile(trimmed, 0.90)
    lo_band = 0.90 * p90
    hi_band = 1.05 * p90
    plateau_pairs = [
        (offset + i, v) for i, v in enumerate(trimmed) if lo_band <= v <= hi_band
    ]
    if not plateau_pairs:
        plateau_pairs = [(offset + i, v) for i, v in enumerate(trimmed)]
    plateau_vals = [v for _, v in plateau_pairs]
    return PhaseDistribution(
        count=len(trimmed),
        min_ms=min(trimmed),
        p50_ms=p50,
        p90_ms=p90,
        max_ms=max(trimmed),
        plateau_ms=statistics.median(plateau_vals),
        plateau_count=len(plateau_vals),
        plateau_indices=[i for i, _ in plateau_pairs],
    )


def _load_trace_events(path: Path) -> list[dict[str, object]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        events = raw.get("traceEvents", [])
    elif isinstance(raw, list):
        events = raw
    else:
        raise ValueError(f"Unsupported Chrome trace JSON format in {path}")
    return [e for e in events if isinstance(e, dict)]


def _events_by_name(events: list[dict[str, object]], names: tuple[str, ...]) -> list[dict[str, object]]:
    for name in names:
        matched = [
            e for e in events
            if e.get("ph") == "X" and e.get("name") == name and "ts" in e and "dur" in e
        ]
        if matched:
            matched.sort(key=lambda e: float(e["ts"]))
            return matched
    return []


def _overlaps_any(ts: float, dur: float, windows: list[tuple[float, float]]) -> bool:
    end = ts + dur
    return any(not (end <= ws or ts >= we) for ws, we in windows)


def _filter_wait_outliers(values: list[float], *, factor: float = 2.5) -> list[float]:
    """Drop post-transition queueing spikes (> factor * median) while preserving normal spread."""
    if len(values) < 4:
        return list(values)
    med = statistics.median(values)
    if med <= 0.0:
        return list(values)
    filtered = [v for v in values if v <= factor * med]
    return filtered if filtered else list(values)


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve Ax = b via Gaussian elimination with partial pivoting. Returns None if singular."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _ols_fit(features: list[list[float]], targets: list[float]) -> list[float] | None:
    """Ordinary least squares fit for X @ beta ~= y using normal equations."""
    if not features or len(features) != len(targets):
        return None
    p = len(features[0])
    if len(features) < p:
        return None
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(features, targets):
        for i in range(p):
            xty[i] += row[i] * y
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    return _solve_linear_system(xtx, xty)


def extract_trace_metrics(
    trace_dir: Path | None = None,
    *,
    trace_json: Path | None = None,
    swimlane_json: Path | None = None,
    prefill_threshold_ms: float = 50.0,
    drop_warmup: int = 0,
    label: str | None = None,
) -> TraceMetrics:
    """Extract pure device timings and wait-stripped Host timings from trace artifacts."""
    if trace_dir is not None:
        if trace_json is None:
            cand = trace_dir / "trace.json"
            if cand.is_file():
                trace_json = cand
        if swimlane_json is None:
            cand = trace_dir / "simpler-host-swimlane.json"
            if cand.is_file():
                swimlane_json = cand
    if trace_json is None and swimlane_json is None:
        raise FileNotFoundError(
            f"Neither trace.json nor simpler-host-swimlane.json found in {trace_dir}"
        )

    metrics = TraceMetrics(
        label=label or str(trace_dir or swimlane_json or trace_json),
        trace_path=trace_json,
        swimlane_path=swimlane_json,
    )

    trace_steps: list[tuple[int, str, float]] = []
    pf_prep_events: list[dict[str, object]] = []
    pf_disp_events: list[dict[str, object]] = []
    pf_recl_events: list[dict[str, object]] = []
    dc_prep_events: list[dict[str, object]] = []
    dc_disp_events: list[dict[str, object]] = []
    dc_recl_events: list[dict[str, object]] = []

    if trace_json is not None:
        events = _load_trace_events(trace_json)
        for idx, ev in enumerate(events):
            if ev.get("ph") != "X":
                continue
            name = ev.get("name")
            if name in ("WorkerProcess.dispatch_prefill", "WorkerProcess.dispatch_decode"):
                phase = "prefill" if str(name).endswith("prefill") else "decode"
                args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
                step_id = int(args["step_id"]) if "step_id" in args else idx
                trace_steps.append((step_id, phase, float(ev["ts"])))
        trace_steps.sort(key=lambda x: (x[0], x[2]))

        pf_prep_events = _events_by_name(
            events, ("v41.V41ModelRunner.prepare_prefill", "WorkerProcess.prepare_prefill"),
        )
        pf_disp_events = _events_by_name(
            events,
            ("v41.V41ModelRunner.dispatch_prepared_prefill", "WorkerProcess.dispatch_prefill"),
        )
        pf_recl_events = _events_by_name(
            events,
            ("v41.V41ModelRunner.reclaim_prepared_prefill", "WorkerProcess.reclaim_prefill"),
        )
        dc_prep_events = _events_by_name(
            events, ("v41.V41ModelRunner.prepare_decode", "WorkerProcess.prepare_decode"),
        )
        dc_disp_events = _events_by_name(
            events,
            ("v41.V41ModelRunner.dispatch_prepared_decode", "WorkerProcess.dispatch_decode"),
        )
        dc_recl_events = _events_by_name(
            events,
            ("v41.V41ModelRunner.reclaim_prepared_decode", "WorkerProcess.reclaim_decode"),
        )

    # 1. Pure device execution times (simpler-host-swimlane.json preferred over trace.json reclaim).
    pf_chip_ms: list[float] = []
    dc_chip_ms: list[float] = []
    pf_seed_ms: list[float] = []
    dc_seed_ms: list[float] = []

    if swimlane_json is not None:
        sevents = _load_trace_events(swimlane_json)
        runs: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for ev in sevents:
            if ev.get("ph") != "X" or "dur" not in ev:
                continue
            m = _RUN_OP_RE.match(str(ev.get("name", "")))
            if not m:
                continue
            run_id = int(m.group(1))
            op_name = m.group(2)
            runs[run_id][op_name].append(float(ev["dur"]) / 1000.0)

        run_ids = sorted(rid for rid, ops in runs.items() if "Chip Execution" in ops)
        if trace_steps and len(trace_steps) == len(run_ids):
            metrics.alignment_mode = "exact_step_order"
            phases = [phase for _, phase, _ in trace_steps]
        else:
            metrics.alignment_mode = f"threshold_{prefill_threshold_ms:g}ms"
            phases = [
                "prefill" if max(runs[rid]["Chip Execution"]) >= prefill_threshold_ms else "decode"
                for rid in run_ids
            ]

        for rid, phase in zip(run_ids, phases):
            ops = runs[rid]
            chip_max = max(ops["Chip Execution"])
            outer_seed = (
                max(ops["chip.run.bind.calendar.outer_seed"])
                if "chip.run.bind.calendar.outer_seed" in ops
                else 0.0
            )
            if phase == "prefill":
                pf_chip_ms.append(chip_max)
                if outer_seed > 0.5:
                    pf_seed_ms.append(outer_seed)
            else:
                dc_chip_ms.append(chip_max)
                if outer_seed > 0.5:
                    dc_seed_ms.append(outer_seed)

        metrics.device_source = "simpler_chip_execution"
        metrics.prefill_device = _summarize_phase(pf_chip_ms, drop_warmup=drop_warmup)
        metrics.decode_device = _summarize_phase(dc_chip_ms, drop_warmup=drop_warmup)
        if pf_seed_ms:
            metrics.prefill_outer_seed_ms = statistics.median(pf_seed_ms)
            metrics.prefill_outer_seed_n = len(pf_seed_ms)
        if dc_seed_ms:
            metrics.decode_outer_seed_ms = statistics.median(dc_seed_ms)
            metrics.decode_outer_seed_n = len(dc_seed_ms)
    elif trace_json is not None:
        metrics.device_source = "trace_reclaim_fallback"
        metrics.alignment_mode = "trace_only"
        pf_recl_ms = [float(e["dur"]) / 1000.0 for e in pf_recl_events]
        dc_recl_ms = [float(e["dur"]) / 1000.0 for e in dc_recl_events]
        metrics.prefill_device = _summarize_phase(pf_recl_ms, drop_warmup=drop_warmup)
        metrics.decode_device = _summarize_phase(dc_recl_ms, drop_warmup=drop_warmup)

    # 2. Wait-stripped Host prepare/bind spans from trace.json.
    if trace_json is not None:
        pf_windows = [
            (float(d["ts"]), float(r["ts"]) + float(r["dur"]))
            for d, r in zip(pf_disp_events, pf_recl_events)
        ]
        dc_windows = [
            (float(d["ts"]), float(r["ts"]) + float(r["dur"]))
            for d, r in zip(dc_disp_events, dc_recl_events)
        ]

        # Prefill Host prepare/bind:
        # prepare_prefill runs asynchronously on the prepare thread and does NOT block on
        # in-flight decodes, so it must NOT be filtered against decode NPU windows.
        # Prefer plateau prefill steps when aligned so partial first/last chunks do not skew.
        pf_plateau_set = set(metrics.prefill_device.plateau_indices)
        pf_prep_all = [float(e["dur"]) / 1000.0 for e in pf_prep_events]
        pf_prep_plateau = [
            float(e["dur"]) / 1000.0 for idx, e in enumerate(pf_prep_events) if idx in pf_plateau_set
        ]
        pf_prep_pool = pf_prep_plateau if len(pf_prep_plateau) >= 2 else pf_prep_all
        if pf_prep_pool:
            pf_prep_use = _filter_wait_outliers(pf_prep_pool)
            metrics.prefill_host_prepare_ms = statistics.median(pf_prep_use)
            metrics.prefill_host_prepare_n = len(pf_prep_use)

        # dispatch_prepared_prefill can wait on in-flight decodes; drop decode-overlapping spans
        # only if clean spans remain, then prefer plateau steps and strip wait outliers.
        pf_disp_clean_pairs = [
            (idx, float(e["dur"]) / 1000.0)
            for idx, e in enumerate(pf_disp_events)
            if not _overlaps_any(float(e["ts"]), float(e["dur"]), dc_windows)
        ]
        if len(pf_disp_clean_pairs) < max(1, len(pf_disp_events) // 2):
            pf_disp_clean_pairs = [(idx, float(e["dur"]) / 1000.0) for idx, e in enumerate(pf_disp_events)]
        pf_disp_plateau = [v for idx, v in pf_disp_clean_pairs if idx in pf_plateau_set]
        pf_disp_pool = pf_disp_plateau if len(pf_disp_plateau) >= 2 else [v for _, v in pf_disp_clean_pairs]
        if pf_disp_pool:
            pf_disp_use = _filter_wait_outliers(pf_disp_pool)
            metrics.prefill_host_bind_ms = statistics.median(pf_disp_use)
            metrics.prefill_host_bind_n = len(pf_disp_use)

        # Decode Host prepare/bind: strictly drop spans overlapping Prefill active windows.
        # When decode plateau indices are known and align with dc_prep/dc_disp, prefer clean
        # plateau steps so tail-drain small-batch L3 rebuild jitter does not distort steady-state.
        plateau_set = set(metrics.decode_device.plateau_indices)
        dc_prep_all_clean: list[float] = []
        dc_prep_plateau_clean: list[float] = []
        for idx, ev in enumerate(dc_prep_events):
            if _overlaps_any(float(ev["ts"]), float(ev["dur"]), pf_windows):
                metrics.decode_host_filtered_overlap += 1
                continue
            val = float(ev["dur"]) / 1000.0
            dc_prep_all_clean.append(val)
            if idx in plateau_set:
                dc_prep_plateau_clean.append(val)

        dc_disp_all_clean: list[float] = []
        dc_disp_plateau_clean: list[float] = []
        for idx, ev in enumerate(dc_disp_events):
            if _overlaps_any(float(ev["ts"]), float(ev["dur"]), pf_windows):
                continue
            val = float(ev["dur"]) / 1000.0
            dc_disp_all_clean.append(val)
            if idx in plateau_set:
                dc_disp_plateau_clean.append(val)

        prep_pool = dc_prep_plateau_clean if len(dc_prep_plateau_clean) >= 3 else dc_prep_all_clean
        disp_pool = dc_disp_plateau_clean if len(dc_disp_plateau_clean) >= 3 else dc_disp_all_clean
        if prep_pool:
            prep_use = _filter_wait_outliers(prep_pool)
            metrics.decode_host_prepare_ms = statistics.median(prep_use)
            metrics.decode_host_prepare_n = len(prep_use)
        if disp_pool:
            disp_use = _filter_wait_outliers(disp_pool)
            metrics.decode_host_bind_ms = statistics.median(disp_use)
            metrics.decode_host_bind_n = len(disp_use)

    return metrics


def _compute_residuals(
    measured: list[tuple[str, float]],
    predicted: list[float],
) -> tuple[list[dict[str, object]], float | None, float | None]:
    if not measured:
        return [], None, None
    rows: list[dict[str, object]] = []
    abs_errs: list[float] = []
    for (desc, y), yhat in zip(measured, predicted):
        err = yhat - y
        abs_errs.append(abs(err))
        rows.append({
            "anchor": desc,
            "measured_ms": round(y, 3),
            "predicted_ms": round(yhat, 3),
            "error_ms": round(err, 3),
            "error_pct": round((err / y) * 100.0, 2) if y > 0 else 0.0,
        })
    return rows, sum(abs_errs) / len(abs_errs), max(abs_errs)


def fit_prefill_model(
    anchors: list[PrefillAnchor],
    base_cfg: dict[str, object],
) -> FitResult:
    """Fit (prefill_base_ms, prefill_per_token_ms, prefill_attn_quad_ms_per_m) from anchors."""
    base = float(base_cfg["prefill_base_ms"])
    per_tok = float(base_cfg["prefill_per_token_ms"])
    quad = float(base_cfg["prefill_attn_quad_ms_per_m"])

    if not anchors:
        return FitResult(
            params={
                "prefill_base_ms": base,
                "prefill_per_token_ms": per_tok,
                "prefill_attn_quad_ms_per_m": quad,
            },
            mode="default (no prefill anchors)",
            residuals=[],
        )

    distinct_n = {a.new_tokens for a in anchors}
    distinct_ctx = {a.ctx_before for a in anchors}

    if len(anchors) == 1:
        a = anchors[0]
        if a.new_tokens > 0:
            rem = a.device_ms - base - quad * a.quad_m
            if rem >= 0.0:
                per_tok = rem / float(a.new_tokens)
                mode = "1-point slope fit (base & quad from default)"
            else:
                scale = max(0.0, a.device_ms) / max(1e-6, base + per_tok * a.new_tokens + quad * a.quad_m)
                base *= scale
                per_tok *= scale
                quad *= scale
                mode = "1-point proportional scale (device_ms < default base)"
        else:
            mode = "default (zero new_tokens anchor)"
    else:
        fitted = False
        if len(anchors) >= 3 and len(distinct_n) >= 2 and len(distinct_ctx) >= 2:
            beta = _ols_fit([[1.0, float(a.new_tokens), a.quad_m] for a in anchors], [a.device_ms for a in anchors])
            if beta is not None and all(v >= 0.0 for v in beta):
                base, per_tok, quad = beta
                mode = "3-param OLS (base, per_token, attn_quad)"
                fitted = True
        if not fitted and len(distinct_n) >= 2:
            targets = [a.device_ms - quad * a.quad_m for a in anchors]
            beta = _ols_fit([[1.0, float(a.new_tokens)] for a in anchors], targets)
            if beta is not None and beta[0] >= 0.0 and beta[1] >= 0.0:
                base, per_tok = beta
                mode = "2-param OLS (base, per_token; quad from default)"
                fitted = True
            elif beta is not None and beta[1] >= 0.0:
                # Clamp negative intercept to 0 and refit slope through origin.
                denom = sum(float(a.new_tokens) ** 2 for a in anchors)
                num = sum(float(a.new_tokens) * t for a, t in zip(anchors, targets))
                base = 0.0
                per_tok = max(0.0, num / denom) if denom > 0 else per_tok
                mode = "2-param clamped OLS (base=0, per_token; quad from default)"
                fitted = True
        if not fitted and len(distinct_ctx) >= 2:
            targets = [a.device_ms - base for a in anchors]
            beta = _ols_fit([[float(a.new_tokens), a.quad_m] for a in anchors], targets)
            if beta is not None and beta[0] >= 0.0 and beta[1] >= 0.0:
                per_tok, quad = beta
                mode = "2-param OLS (per_token, attn_quad; base from default)"
                fitted = True
        if not fitted:
            # Degenerate duplicate anchors: fit per_token with default base/quad.
            denom = sum(float(a.new_tokens) ** 2 for a in anchors)
            num = sum(
                float(a.new_tokens) * max(0.0, a.device_ms - base - quad * a.quad_m)
                for a in anchors
            )
            if denom > 0:
                per_tok = num / denom
            mode = "fallback slope fit (collinear anchors; base & quad from default)"

    predicted = [base + per_tok * a.new_tokens + quad * a.quad_m for a in anchors]
    measured = [(f"tok={a.new_tokens},ctx={a.ctx_before} ({a.source})", a.device_ms) for a in anchors]
    residuals, mae, max_err = _compute_residuals(measured, predicted)
    return FitResult(
        params={
            "prefill_base_ms": round(base, 4),
            "prefill_per_token_ms": round(per_tok, 6),
            "prefill_attn_quad_ms_per_m": round(quad, 5),
        },
        mode=mode,
        residuals=residuals,
        mae_ms=mae,
        max_abs_err_ms=max_err,
    )


def fit_decode_model(
    anchors: list[DecodeAnchor],
    base_cfg: dict[str, object],
) -> FitResult:
    """Fit (decode_base_ms, decode_per_req_ms, decode_kv_per_req_k_ms) from anchors."""
    base = float(base_cfg["decode_base_ms"])
    per_req = float(base_cfg["decode_per_req_ms"])
    kv_per_req_k = float(base_cfg["decode_kv_per_req_k_ms"])

    if not anchors:
        return FitResult(
            params={
                "decode_base_ms": base,
                "decode_per_req_ms": per_req,
                "decode_kv_per_req_k_ms": kv_per_req_k,
            },
            mode="default (no decode anchors)",
            residuals=[],
        )

    distinct_bs = {a.batch_per_dp for a in anchors}
    distinct_ctx = {a.ctx_len for a in anchors}

    if len(anchors) == 1:
        a = anchors[0]
        rem = a.device_ms - per_req * a.batch_per_dp - kv_per_req_k * a.batch_ctx_k
        if rem >= 0.0:
            base = rem
            mode = "1-point intercept fit (per_req & kv from default)"
        else:
            default_pred = base + per_req * a.batch_per_dp + kv_per_req_k * a.batch_ctx_k
            scale = max(0.0, a.device_ms) / max(1e-6, default_pred)
            base *= scale
            per_req *= scale
            kv_per_req_k *= scale
            mode = "1-point proportional scale (device_ms < default slope term)"
    else:
        fitted = False
        if len(anchors) >= 3 and len(distinct_bs) >= 2 and len(distinct_ctx) >= 2:
            beta = _ols_fit(
                [[1.0, float(a.batch_per_dp), a.batch_ctx_k] for a in anchors],
                [a.device_ms for a in anchors],
            )
            if beta is not None and all(v >= 0.0 for v in beta):
                base, per_req, kv_per_req_k = beta
                mode = "3-param OLS (base, per_req, kv_per_req_k)"
                fitted = True
        if not fitted and len(distinct_bs) >= 2:
            targets = [a.device_ms - kv_per_req_k * a.batch_ctx_k for a in anchors]
            beta = _ols_fit([[1.0, float(a.batch_per_dp)] for a in anchors], targets)
            if beta is not None and beta[0] >= 0.0 and beta[1] >= 0.0:
                base, per_req = beta
                mode = "2-param OLS (base, per_req; kv from default)"
                fitted = True
            elif beta is not None and beta[1] >= 0.0:
                denom = sum(float(a.batch_per_dp) ** 2 for a in anchors)
                num = sum(float(a.batch_per_dp) * t for a, t in zip(anchors, targets))
                base = 0.0
                per_req = max(0.0, num / denom) if denom > 0 else per_req
                mode = "2-param clamped OLS (base=0, per_req; kv from default)"
                fitted = True
        if not fitted and len(distinct_ctx) >= 2:
            targets = [a.device_ms - base for a in anchors]
            beta = _ols_fit([[float(a.batch_per_dp), a.batch_ctx_k] for a in anchors], targets)
            if beta is not None and beta[0] >= 0.0 and beta[1] >= 0.0:
                per_req, kv_per_req_k = beta
                mode = "2-param OLS (per_req, kv_per_req_k; base from default)"
                fitted = True
        if not fitted:
            mean_rem = statistics.mean(
                a.device_ms - per_req * a.batch_per_dp - kv_per_req_k * a.batch_ctx_k
                for a in anchors
            )
            base = max(0.0, mean_rem)
            mode = "fallback intercept fit (collinear anchors; slopes from default)"

    predicted = [base + per_req * a.batch_per_dp + kv_per_req_k * a.batch_ctx_k for a in anchors]
    measured = [(f"bs={a.batch_per_dp},ctx={a.ctx_len} ({a.source})", a.device_ms) for a in anchors]
    residuals, mae, max_err = _compute_residuals(measured, predicted)
    return FitResult(
        params={
            "decode_base_ms": round(base, 4),
            "decode_per_req_ms": round(per_req, 5),
            "decode_kv_per_req_k_ms": round(kv_per_req_k, 6),
        },
        mode=mode,
        residuals=residuals,
        mae_ms=mae,
        max_abs_err_ms=max_err,
    )


def parse_probe_spec(spec: str) -> tuple[Path, dict[str, int]]:
    """Parse ``PATH`` or ``PATH:pf_tok=4096,pf_ctx=0,dc_bs=8,dc_ctx=8192``."""
    raw_path = spec
    meta_str = ""
    if ":" in spec:
        left, right = spec.rsplit(":", 1)
        if "=" in right:
            raw_path, meta_str = left, right
    meta: dict[str, int] = {}
    valid_keys = {"pf_tok", "pf_ctx", "dc_bs", "dc_ctx"}
    if meta_str:
        for item in meta_str.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Invalid probe metadata item {item!r} in {spec!r}; expected key=int")
            k, v = item.split("=", 1)
            k = k.strip()
            if k not in valid_keys:
                raise ValueError(
                    f"Unknown probe key {k!r} in {spec!r}; expected one of {sorted(valid_keys)}"
                )
            meta[k] = int(v.strip())
    return Path(raw_path), meta


def parse_prefill_anchor(spec: str) -> PrefillAnchor:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid --prefill-anchor {spec!r}; expected new_tokens,ctx_before,ms")
    return PrefillAnchor(new_tokens=int(parts[0]), ctx_before=int(parts[1]), device_ms=float(parts[2]))


def parse_decode_anchor(spec: str) -> DecodeAnchor:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid --decode-anchor {spec!r}; expected batch_per_dp,ctx_len,ms")
    return DecodeAnchor(batch_per_dp=int(parts[0]), ctx_len=int(parts[1]), device_ms=float(parts[2]))


def _fmt_opt(val: float | None, digits: int = 2) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def _print_report(
    extracted: list[TraceMetrics],
    pf_fit: FitResult,
    dc_fit: FitResult,
    final_cfg: dict[str, object],
    host_sources: dict[str, str],
    device_stat: str,
) -> None:
    if extracted:
        print("=== Extracted Trace Metrics ===")
        for m in extracted:
            print(f"[{m.label}] align={m.alignment_mode} device_src={m.device_source}")
            print(
                f"  Prefill device (n={m.prefill_device.count}): "
                f"min={_fmt_opt(m.prefill_device.min_ms)} "
                f"p50={_fmt_opt(m.prefill_device.p50_ms)} "
                f"plateau={_fmt_opt(m.prefill_device.plateau_ms)} (n={m.prefill_device.plateau_count}) "
                f"max={_fmt_opt(m.prefill_device.max_ms)} ms"
            )
            print(
                f"  Decode  device (n={m.decode_device.count}): "
                f"min={_fmt_opt(m.decode_device.min_ms)} "
                f"p50={_fmt_opt(m.decode_device.p50_ms)} "
                f"plateau={_fmt_opt(m.decode_device.plateau_ms)} (n={m.decode_device.plateau_count}) "
                f"max={_fmt_opt(m.decode_device.max_ms)} ms"
            )
            print(
                f"  Host clean median: "
                f"pf_prep={_fmt_opt(m.prefill_host_prepare_ms)}ms(n={m.prefill_host_prepare_n}) "
                f"pf_bind={_fmt_opt(m.prefill_host_bind_ms)}ms(n={m.prefill_host_bind_n}) | "
                f"dc_prep={_fmt_opt(m.decode_host_prepare_ms)}ms(n={m.decode_host_prepare_n}) "
                f"dc_bind={_fmt_opt(m.decode_host_bind_ms)}ms(n={m.decode_host_bind_n}) "
                f"[overlap_filtered={m.decode_host_filtered_overlap}]"
            )
            if m.prefill_outer_seed_ms is not None or m.decode_outer_seed_ms is not None:
                print(
                    f"  Calendar outer_seed: "
                    f"pf={_fmt_opt(m.prefill_outer_seed_ms)}ms(n={m.prefill_outer_seed_n}) "
                    f"dc={_fmt_opt(m.decode_outer_seed_ms)}ms(n={m.decode_outer_seed_n})"
                )
        print()

    print(f"=== Fitted Parameters (device_stat={device_stat}) ===")
    print(f"Prefill fit: {pf_fit.mode}")
    for k, v in pf_fit.params.items():
        print(f"  {k}: {v}")
    if pf_fit.residuals:
        print(f"  Residuals (MAE={pf_fit.mae_ms:.3f}ms, max={pf_fit.max_abs_err_ms:.3f}ms):")
        for r in pf_fit.residuals:
            print(
                f"    {r['anchor']}: meas={r['measured_ms']}ms "
                f"pred={r['predicted_ms']}ms err={r['error_ms']:+.3f}ms ({r['error_pct']:+.2f}%)"
            )

    print(f"Decode fit:  {dc_fit.mode}")
    for k, v in dc_fit.params.items():
        print(f"  {k}: {v}")
    if dc_fit.residuals:
        print(f"  Residuals (MAE={dc_fit.mae_ms:.3f}ms, max={dc_fit.max_abs_err_ms:.3f}ms):")
        for r in dc_fit.residuals:
            print(
                f"    {r['anchor']}: meas={r['measured_ms']}ms "
                f"pred={r['predicted_ms']}ms err={r['error_ms']:+.3f}ms ({r['error_pct']:+.2f}%)"
            )

    print("Host & calendar parameters:")
    for key in (
        "prefill_host_prepare_ms",
        "prefill_host_bind_ms",
        "decode_host_prepare_ms",
        "decode_host_bind_ms",
        "prefill_calendar_miss_ms",
        "decode_calendar_miss_ms",
    ):
        print(f"  {key}: {final_cfg[key]}  [{host_sources.get(key, 'default')}]")


def calibrate(
    *,
    base_cfg: dict[str, object] | None = None,
    probes: list[tuple[Path, dict[str, int]]] | None = None,
    trace_dirs: list[Path] | None = None,
    prefill_anchors: list[PrefillAnchor] | None = None,
    decode_anchors: list[DecodeAnchor] | None = None,
    device_stat: str = "plateau",
    prefill_threshold_ms: float = 50.0,
    drop_warmup: int = 0,
    fit_host: bool = True,
    fit_calendar_miss: bool = False,
) -> tuple[dict[str, object], list[TraceMetrics], FitResult, FitResult, dict[str, str]]:
    """Run trace extraction + parameter fitting and return a validated V41MockTimingConfig dict."""
    cfg = dict(DEFAULT_TIMING_CONFIG)
    if base_cfg:
        unknown = sorted(set(base_cfg) - set(DEFAULT_TIMING_CONFIG))
        if unknown:
            raise ValueError(f"Unknown base config key(s): {', '.join(unknown)}")
        cfg.update(base_cfg)

    pf_list = list(prefill_anchors or [])
    dc_list = list(decode_anchors or [])
    extracted: list[TraceMetrics] = []

    all_trace_inputs: list[tuple[Path, dict[str, int]]] = []
    for p, meta in probes or []:
        all_trace_inputs.append((p, meta))
    for d in trace_dirs or []:
        all_trace_inputs.append((d, {}))

    for path, meta in all_trace_inputs:
        if path.is_file():
            if path.name == "simpler-host-swimlane.json":
                tm = extract_trace_metrics(
                    swimlane_json=path,
                    prefill_threshold_ms=prefill_threshold_ms,
                    drop_warmup=drop_warmup,
                    label=path.name,
                )
            else:
                tm = extract_trace_metrics(
                    trace_json=path,
                    prefill_threshold_ms=prefill_threshold_ms,
                    drop_warmup=drop_warmup,
                    label=path.name,
                )
        else:
            tm = extract_trace_metrics(
                trace_dir=path,
                prefill_threshold_ms=prefill_threshold_ms,
                drop_warmup=drop_warmup,
                label=path.name,
            )
        extracted.append(tm)
        if "pf_tok" in meta:
            pf_ms = tm.prefill_device.select(device_stat)
            if pf_ms is not None:
                pf_list.append(
                    PrefillAnchor(
                        new_tokens=meta["pf_tok"],
                        ctx_before=meta.get("pf_ctx", 0),
                        device_ms=pf_ms,
                        source=tm.label,
                    )
                )
        if "dc_bs" in meta:
            dc_ms = tm.decode_device.select(device_stat)
            if dc_ms is not None:
                dc_list.append(
                    DecodeAnchor(
                        batch_per_dp=meta["dc_bs"],
                        ctx_len=meta.get("dc_ctx", 8192),
                        device_ms=dc_ms,
                        source=tm.label,
                    )
                )

    pf_fit = fit_prefill_model(pf_list, cfg)
    dc_fit = fit_decode_model(dc_list, cfg)
    cfg.update(pf_fit.params)
    cfg.update(dc_fit.params)

    host_sources: dict[str, str] = {}
    if fit_host and extracted:
        for cfg_key, attr in (
            ("prefill_host_prepare_ms", "prefill_host_prepare_ms"),
            ("prefill_host_bind_ms", "prefill_host_bind_ms"),
            ("decode_host_prepare_ms", "decode_host_prepare_ms"),
            ("decode_host_bind_ms", "decode_host_bind_ms"),
        ):
            vals = [getattr(m, attr) for m in extracted if getattr(m, attr) is not None]
            if vals:
                cfg[cfg_key] = round(statistics.median(vals), 3)
                host_sources[cfg_key] = f"trace median ({len(vals)} trace(s))"
    if fit_calendar_miss and extracted:
        for cfg_key, attr in (
            ("prefill_calendar_miss_ms", "prefill_outer_seed_ms"),
            ("decode_calendar_miss_ms", "decode_outer_seed_ms"),
        ):
            vals = [getattr(m, attr) for m in extracted if getattr(m, attr) is not None]
            if vals:
                cfg[cfg_key] = round(statistics.median(vals), 3)
                host_sources[cfg_key] = f"outer_seed median ({len(vals)} trace(s))"

    return cfg, extracted, pf_fit, dc_fit, host_sources


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Calibrate DeepSeek V4.1 TimedMock parameters from trace/swimlane artifacts.",
    )
    p.add_argument(
        "--trace-dir",
        action="append",
        default=[],
        help="Trace directory (or single trace/swimlane JSON file) to inspect and extract Host timings from.",
    )
    p.add_argument(
        "--probe",
        action="append",
        default=[],
        help=(
            "Tagged probe spec: PATH[:pf_tok=N,pf_ctx=C,dc_bs=B,dc_ctx=C]. "
            "Repeatable across short/long and small/large batch runs."
        ),
    )
    p.add_argument(
        "--prefill-anchor",
        action="append",
        default=[],
        help="Explicit Prefill device anchor: new_tokens,ctx_before,device_ms (repeatable).",
    )
    p.add_argument(
        "--decode-anchor",
        action="append",
        default=[],
        help="Explicit Decode device anchor: batch_per_dp,ctx_len,device_ms (repeatable).",
    )
    p.add_argument(
        "--base-config",
        default="",
        help="Optional existing PYPTO_V41_MOCK_CONFIG JSON to use as starting defaults.",
    )
    p.add_argument(
        "--device-stat",
        choices=("plateau", "median"),
        default="plateau",
        help="Statistic used from each trace phase (default: plateau, immune to ramp-up/tail-drain).",
    )
    p.add_argument(
        "--prefill-threshold-ms",
        type=float,
        default=50.0,
        help="Fallback Chip Execution duration threshold separating Prefill vs Decode when trace.json is absent.",
    )
    p.add_argument(
        "--drop-warmup",
        type=int,
        default=0,
        help="Number of leading steps per phase to drop before summarizing device latency.",
    )
    p.add_argument(
        "--no-fit-host",
        action="store_true",
        help="Do not overwrite Host prepare/bind parameters from traces.",
    )
    p.add_argument(
        "--fit-calendar-miss",
        action="store_true",
        help="Also overwrite prefill/decode_calendar_miss_ms from Simpler outer_seed events when present.",
    )
    p.add_argument(
        "--out",
        default="",
        help="Optional output path to write the calibrated PYPTO_V41_MOCK_CONFIG JSON.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    base_cfg = None
    if args.base_config:
        base_cfg = json.loads(Path(args.base_config).read_text(encoding="utf-8"))
        if not isinstance(base_cfg, dict):
            raise ValueError("--base-config must point to a JSON object")

    probes = [parse_probe_spec(s) for s in args.probe]
    trace_dirs = [Path(d) for d in args.trace_dir]
    pf_anchors = [parse_prefill_anchor(s) for s in args.prefill_anchor]
    dc_anchors = [parse_decode_anchor(s) for s in args.decode_anchor]

    if not probes and not trace_dirs and not pf_anchors and not dc_anchors:
        print("Error: provide at least one --trace-dir, --probe, --prefill-anchor, or --decode-anchor.", file=sys.stderr)
        return 2

    cfg, extracted, pf_fit, dc_fit, host_sources = calibrate(
        base_cfg=base_cfg,
        probes=probes,
        trace_dirs=trace_dirs,
        prefill_anchors=pf_anchors,
        decode_anchors=dc_anchors,
        device_stat=args.device_stat,
        prefill_threshold_ms=args.prefill_threshold_ms,
        drop_warmup=args.drop_warmup,
        fit_host=not args.no_fit_host,
        fit_calendar_miss=args.fit_calendar_miss,
    )
    _print_report(extracted, pf_fit, dc_fit, cfg, host_sources, args.device_stat)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nWrote calibrated config to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
