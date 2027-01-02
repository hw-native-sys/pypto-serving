# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Calibrated CPU-only timed mock executor for DeepSeek V4.1 A5 performance simulation.

Replaces only the NPU device execution layer while keeping the real HTTP server,
tokenizer/detokenizer, async scheduler, KV cache page allocator, 3-thread worker
pipeline, RequestLedger, and Perfetto profiling intact. Activate via
``PYPTO_V41_MOCK_SIM=1`` with any existing V4.1 CLI launch command.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
from types import MappingProxyType

import torch

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    PrefillBatch,
    PrefillResult,
    RuntimeModel,
    SamplingParams,
)
from pypto_serving.model.common.executor.executor import ModelExecutor
from pypto_serving.tools.profile import profile_span

from .dspark_resources import DSPARK_DRAFT_PAGES_PER_SLOT, DSPARK_DRAFT_WINDOW
from .npu_runner import (
    MAX_PREFILL_TOKENS_PER_DP,
    V41PendingDecode,
    V41PendingPrefill,
    V41PreparedDecode,
    V41PreparedPrefill,
    decode_requests,
    prefill_requests,
    validate_page_tables,
)
from .resident_resources import _bucket_dspark_decode_requests
from .task_args import ForwardStep, RequestLedger, RequestProgress, prefill_replay_start
from .topology import SegmentTopology, _resolve_lm_head_tp

_LOG = logging.getLogger(__name__)

# Bounded telemetry retention to avoid unbounded memory growth during long runs.
_MAX_GAP_SAMPLES = 10_000
_MAX_CALENDAR_KEYS = 4_096

# V4.1 cache buffer element widths matching cache_pools.py / pd.py.
_WINDOW_CACHE_BYTES = 528
_COMPRESSED_CACHE_BYTES = 288
_INDEX_DIM = 128
_INDEX_CACHE_GROUP = 32
_STATE_CAPACITY = 8
_STATE_WIDTH = 1024
_DSPARK_DRAFT_LAYERS = 3
_DSPARK_DRAFT_WINDOW_ROWS = 192


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _sleep_seconds(seconds: float) -> None:
    """Sleep without busy-spinning to avoid CPU/GIL contention under high concurrency."""
    if seconds > 0.0:
        time.sleep(seconds)


def _record_bounded_key(seen: dict[object, None], key: object) -> bool:
    """Insert ``key`` into a bounded FIFO cache; return True on miss."""
    if key in seen:
        return False
    if len(seen) >= _MAX_CALENDAR_KEYS:
        seen.pop(next(iter(seen)))
    seen[key] = None
    return True


@dataclass
class V41MockTimingConfig:
    """Calibrated A5 DP8 EP8 K=3 latency parameters (all times in milliseconds)."""

    time_scale: float = 1.0
    # Prefill device model (calibrated to 8xA5 V4.1 DSA: 8K 4K-chunk ~148ms, 128K 4K-chunk ~180ms)
    prefill_base_ms: float = 10.0
    prefill_per_token_ms: float = 0.033
    prefill_ep_weight: float = 0.5
    prefill_attn_quad_ms_per_m: float = 0.075
    prefill_host_prepare_ms: float = 12.0
    prefill_host_bind_ms: float = 8.0
    prefill_calendar_miss_ms: float = 55.0
    # Decode device model (calibrated to 8xA5 V4.1 DP8 EP8 K=3 DSA sparse attention:
    # B4 ~11.5ms, B8 ~15ms, B16 ~23ms, B32 ~44ms; 128K context adds only ~1-2ms indexer cost)
    decode_base_ms: float = 7.6
    decode_per_req_ms: float = 0.88
    decode_kv_per_req_k_ms: float = 0.003
    decode_non_uniform_skew_ms: float = 2.7
    decode_lm_head_tp8_ms: float = 0.35
    decode_inter_step_gap_ms: float = 0.15
    decode_host_prepare_ms: float = 0.85
    decode_host_bind_ms: float = 1.25
    decode_calendar_miss_ms: float = 35.0
    # PD Fabric V2 KV transfer model (calibrated to real 1P1D A5 persistent write: p10 ~6.3ms)
    transfer_base_ms: float = 5.5
    transfer_bw_gbps: float = 4.0
    # Speculative acceptance probabilities for accepting 1..K+1 tokens (default K=3, mean ~2.95)
    dspark_accept_probs: tuple[float, ...] = (0.10, 0.20, 0.35, 0.35)
    # Simulated KV cache capacities (-1 = default slot-based sizing matching cache_pools.py)
    window_pages: int = -1
    c2a_pages: int = -1
    c1a_pages: int = -1
    # Safe printable non-EOS token ID (-1 = auto-select printable ASCII token from tokenizer)
    output_token_id: int = -1
    # Optional JSON output path for simulation telemetry summary
    stats_out_path: str = ""

    @classmethod
    def from_env(cls) -> V41MockTimingConfig:
        data: dict[str, object] = {}
        cfg_path = os.environ.get("PYPTO_V41_MOCK_CONFIG", "").strip()
        if cfg_path:
            loaded = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("PYPTO_V41_MOCK_CONFIG must point to a JSON object")
            unknown = sorted(set(loaded) - set(cls.__dataclass_fields__))
            if unknown:
                raise ValueError(f"Unknown V41MockTimingConfig key(s) in {cfg_path}: {', '.join(unknown)}")
            data.update(loaded)
        cfg = cls(**{
            k: tuple(float(x) for x in v) if k == "dspark_accept_probs" else v
            for k, v in data.items()
        })
        cfg.time_scale = max(0.0, _env_float("PYPTO_V41_MOCK_TIME_SCALE", cfg.time_scale))
        cfg.prefill_base_ms = _env_float("PYPTO_V41_MOCK_PREFILL_BASE_MS", cfg.prefill_base_ms)
        cfg.prefill_per_token_ms = _env_float("PYPTO_V41_MOCK_PREFILL_PER_TOK_MS", cfg.prefill_per_token_ms)
        if not 0.0 <= cfg.prefill_ep_weight <= 1.0:
            raise ValueError(f"prefill_ep_weight must be in [0.0, 1.0], got {cfg.prefill_ep_weight}")
        cfg.prefill_host_prepare_ms = _env_float("PYPTO_V41_MOCK_PREFILL_PREPARE_MS", cfg.prefill_host_prepare_ms)
        cfg.prefill_host_bind_ms = _env_float("PYPTO_V41_MOCK_PREFILL_BIND_MS", cfg.prefill_host_bind_ms)
        cfg.decode_base_ms = _env_float("PYPTO_V41_MOCK_DECODE_BASE_MS", cfg.decode_base_ms)
        cfg.decode_per_req_ms = _env_float("PYPTO_V41_MOCK_DECODE_PER_REQ_MS", cfg.decode_per_req_ms)
        cfg.decode_kv_per_req_k_ms = _env_float("PYPTO_V41_MOCK_DECODE_KV_MS", cfg.decode_kv_per_req_k_ms)
        cfg.decode_non_uniform_skew_ms = _env_float(
            "PYPTO_V41_MOCK_DECODE_SKEW_MS", cfg.decode_non_uniform_skew_ms,
        )
        cfg.decode_inter_step_gap_ms = _env_float(
            "PYPTO_V41_MOCK_DECODE_GAP_MS", cfg.decode_inter_step_gap_ms,
        )
        cfg.decode_host_prepare_ms = _env_float("PYPTO_V41_MOCK_DECODE_PREPARE_MS", cfg.decode_host_prepare_ms)
        cfg.decode_host_bind_ms = _env_float("PYPTO_V41_MOCK_DECODE_BIND_MS", cfg.decode_host_bind_ms)
        cfg.transfer_base_ms = _env_float("PYPTO_V41_MOCK_TRANSFER_BASE_MS", cfg.transfer_base_ms)
        cfg.transfer_bw_gbps = _env_float("PYPTO_V41_MOCK_TRANSFER_BW_GBPS", cfg.transfer_bw_gbps)
        cfg.window_pages = _env_int("PYPTO_V41_MOCK_WINDOW_PAGES", cfg.window_pages)
        cfg.c2a_pages = _env_int("PYPTO_V41_MOCK_C2A_PAGES", cfg.c2a_pages)
        cfg.c1a_pages = _env_int("PYPTO_V41_MOCK_C1A_PAGES", cfg.c1a_pages)
        cfg.output_token_id = _env_int("PYPTO_V41_MOCK_TOKEN_ID", cfg.output_token_id)
        cfg.stats_out_path = os.environ.get("PYPTO_V41_MOCK_STATS_OUT", cfg.stats_out_path).strip()
        return cfg


@dataclass
class _MockDeviceTask:
    kind: str  # "prefill" | "decode"
    duration_ms: float
    gap_ms: float
    meta: dict[str, object]
    submit_ns: int
    event: threading.Event = field(default_factory=threading.Event)
    error: Exception | None = None
    start_ns: int = 0
    end_ns: int = 0


class _MockFutureHandle:
    """Mimics a PyPTO/Simpler async submission handle backed by _MockDeviceQueue."""

    def __init__(self, task: _MockDeviceTask) -> None:
        self._task = task

    def result(self) -> None:
        self._task.event.wait()
        if self._task.error is not None:
            raise self._task.error


class _MockDeviceQueue:
    """Single FIFO simulated NPU execution queue with Perfetto spans and telemetry."""

    def __init__(self, timing: V41MockTimingConfig) -> None:
        self._timing = timing
        self._queue: queue.Queue[_MockDeviceTask | None] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._first_start_ns: int | None = None
        self._last_end_ns: int | None = None
        self._stats: dict[str, object] = {
            "prefill_steps": 0,
            "decode_steps": 0,
            "prefill_device_ms": 0.0,
            "decode_device_ms": 0.0,
            "prefill_exposed_gap_sum_ms": 0.0,
            "decode_exposed_gap_sum_ms": 0.0,
            "prefill_exposed_gaps_ms": deque(maxlen=_MAX_GAP_SAMPLES),
            "decode_exposed_gaps_ms": deque(maxlen=_MAX_GAP_SAMPLES),
            "prefill_calendar_misses": 0,
            "decode_calendar_misses": 0,
            "decode_non_uniform_steps": 0,
            "max_in_flight_prefills": 0,
            "max_in_flight_decodes": 0,
        }
        self._thread = threading.Thread(
            target=self._run_loop, name="v41-mock-npu-device", daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        kind: str,
        duration_ms: float,
        *,
        gap_ms: float = 0.0,
        meta: dict[str, object] | None = None,
    ) -> _MockFutureHandle:
        task = _MockDeviceTask(
            kind=kind,
            duration_ms=max(0.0, duration_ms),
            gap_ms=max(0.0, gap_ms),
            meta=dict(meta or {}),
            submit_ns=time.monotonic_ns(),
        )
        self._queue.put(task)
        return _MockFutureHandle(task)

    def record_stat(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self._stats[key] = int(self._stats[key]) + delta

    def record_max(self, key: str, value: int) -> None:
        with self._lock:
            if value > int(self._stats[key]):
                self._stats[key] = value

    def _run_loop(self) -> None:
        scale = self._timing.time_scale
        prev_end_ns: int | None = None
        while True:
            task = self._queue.get()
            if task is None:
                return
            try:
                if task.gap_ms > 0.0 and prev_end_ns is not None:
                    gap_sec = (task.gap_ms * scale) / 1000.0
                    elapsed_sec = (time.monotonic_ns() - prev_end_ns) / 1e9
                    if elapsed_sec < gap_sec:
                        _sleep_seconds(gap_sec - elapsed_sec)
                start_ns = time.monotonic_ns()
                task.start_ns = start_ns
                if prev_end_ns is not None:
                    exposed_ms = max(0.0, (start_ns - prev_end_ns) / 1e6)
                    # Ignore long idle pauses between separate benchmark phases
                    idle_cutoff_ms = max(150.0, 400.0 * max(scale, 0.1))
                    if exposed_ms <= idle_cutoff_ms:
                        if task.kind == "prefill":
                            key, sum_key = "prefill_exposed_gaps_ms", "prefill_exposed_gap_sum_ms"
                        else:
                            key, sum_key = "decode_exposed_gaps_ms", "decode_exposed_gap_sum_ms"
                        with self._lock:
                            self._stats[key].append(exposed_ms)
                            self._stats[sum_key] = float(self._stats[sum_key]) + exposed_ms
                span_name = "mock.device.prefill" if task.kind == "prefill" else "mock.device.decode"
                with profile_span(span_name, cat="device", args=task.meta):
                    _sleep_seconds((task.duration_ms * scale) / 1000.0)
                end_ns = time.monotonic_ns()
                task.end_ns = end_ns
                prev_end_ns = end_ns
                actual_ms = (end_ns - start_ns) / 1e6
                with self._lock:
                    if self._first_start_ns is None:
                        self._first_start_ns = start_ns
                    self._last_end_ns = end_ns
                    if task.kind == "prefill":
                        self._stats["prefill_steps"] += 1
                        self._stats["prefill_device_ms"] += actual_ms
                    else:
                        self._stats["decode_steps"] += 1
                        self._stats["decode_device_ms"] += actual_ms
            except Exception as exc:
                task.error = exc
            finally:
                task.event.set()

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            total_busy = float(self._stats["prefill_device_ms"]) + float(self._stats["decode_device_ms"])
            wall_ms = (
                (self._last_end_ns - self._first_start_ns) / 1e6
                if self._first_start_ns is not None and self._last_end_ns is not None
                and self._last_end_ns > self._first_start_ns
                else 0.0
            )

            def _pct(vals: list[float], p: float) -> float:
                if not vals:
                    return 0.0
                s = sorted(vals)
                idx = min(len(s) - 1, int(len(s) * p))
                return round(s[idx], 3)

            pf_gaps = list(self._stats["prefill_exposed_gaps_ms"])
            dc_gaps = list(self._stats["decode_exposed_gaps_ms"])
            active_span = (
                total_busy
                + float(self._stats["prefill_exposed_gap_sum_ms"])
                + float(self._stats["decode_exposed_gap_sum_ms"])
            )
            return {
                "time_scale": self._timing.time_scale,
                "prefill_steps": int(self._stats["prefill_steps"]),
                "decode_steps": int(self._stats["decode_steps"]),
                "prefill_device_ms": round(float(self._stats["prefill_device_ms"]), 2),
                "decode_device_ms": round(float(self._stats["decode_device_ms"]), 2),
                "device_wall_span_ms": round(wall_ms, 2),
                "sim_npu_util_pct": round(100.0 * total_busy / active_span, 2) if active_span > 0 else 0.0,
                "prefill_gap_p50_ms": _pct(pf_gaps, 0.50),
                "prefill_gap_p90_ms": _pct(pf_gaps, 0.90),
                "decode_gap_p50_ms": _pct(dc_gaps, 0.50),
                "decode_gap_p90_ms": _pct(dc_gaps, 0.90),
                "prefill_calendar_misses": int(self._stats["prefill_calendar_misses"]),
                "decode_calendar_misses": int(self._stats["decode_calendar_misses"]),
                "decode_non_uniform_steps": int(self._stats["decode_non_uniform_steps"]),
                "max_in_flight_prefills": int(self._stats["max_in_flight_prefills"]),
                "max_in_flight_decodes": int(self._stats["max_in_flight_decodes"]),
            }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=5.0)
        summary = self.snapshot()
        _LOG.info("V4.1 TimedMock summary: %s", json.dumps(summary))
        if self._timing.stats_out_path:
            out = Path(self._timing.stats_out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


class V41TimedMockRunner:
    """Mock V4.1 runner preserving RequestLedger, locking, and 3-lane async semantics."""

    is_timed_mock = True

    def __init__(
        self,
        *,
        runtime,
        cache_groups,
        dp_size: int,
        lm_head_tp: int,
        request_slots: int,
        vocab_size: int,
        timing: V41MockTimingConfig,
        device_ids: Sequence[int] | None = None,
    ) -> None:
        self.runtime = runtime
        self.dp_size = dp_size
        self.device_ids = tuple(device_ids) if device_ids is not None else tuple(range(dp_size))
        self.lm_head_tp = lm_head_tp
        self.request_slots = request_slots
        self.decode_batch = (
            runtime.max_decode_requests_per_partition
            if runtime.max_decode_requests_per_partition is not None
            else request_slots
        )
        self.vocab_size = vocab_size
        self.timing = timing
        if runtime.num_speculative_tokens > 0:
            expected_len = runtime.num_speculative_tokens + 1
            probs = timing.dspark_accept_probs
            if len(probs) != expected_len or any(p < 0.0 for p in probs) or sum(probs) <= 0.0:
                raise ValueError(
                    f"dspark_accept_probs must have length {expected_len} (for K={runtime.num_speculative_tokens}) "
                    f"with nonnegative entries summing to > 0, got length {len(probs)}"
                )
        self.bindings = type("_MockBindings", (), {
            "cache_groups": cache_groups,
            "segment_topology": SegmentTopology.for_decode(
                tp=1, dp=dp_size, lm_head_tp=lm_head_tp, max_requests=self.decode_batch,
            ),
        })()
        self.ledger = RequestLedger(
            max_requests=request_slots,
            max_seq_len=runtime.max_seq_len,
            partitions=dp_size,
            sliding_groups=tuple(g.name for g in cache_groups if g.sliding_window is not None),
        )
        self._lock = threading.Lock()
        self._prefill_cond = threading.Condition(self._lock)
        self._decode_cond = threading.Condition(self._lock)
        self._in_flight_prefills = 0
        self._in_flight_prefill_slots: set[int] = set()
        self._in_flight_decodes = 0
        self._in_flight_decode_slots: set[int] = set()
        self._committed_upper_bounds: dict[str, int] = {}
        self._seen_prefill_keys: dict[object, None] = {}
        self._seen_decode_keys: dict[object, None] = {}
        self._device_queue = _MockDeviceQueue(timing)
        self.failed = False
        self.closed = False
        self._pool_sizes = self._build_pool_sizes(cache_groups)

    def _build_pool_sizes(self, cache_groups) -> dict[str, int]:
        win = next((g for g in cache_groups if g.sliding_window is not None), None)
        win_stride = win.max_blocks_per_seq if win is not None else 3
        default_window = self.request_slots * win_stride
        window_pages = self.timing.window_pages if self.timing.window_pages > 0 else default_window
        history_max_seq_blocks = max(
            (g.max_blocks_per_seq for g in cache_groups if g.sliding_window is None),
            default=max(1, (self.runtime.max_seq_len + 127) // 128),
        )
        # Match cache_pools.py slot-based history sizing bounded by Simpler's uint32 stride ceiling.
        max_compressed_blocks = ((1 << 32) - 1) // (64 * _COMPRESSED_CACHE_BYTES) - 1
        effective_slots = min(self.request_slots, max(1, max_compressed_blocks // history_max_seq_blocks))
        default_history = effective_slots * history_max_seq_blocks
        sizes: dict[str, int] = {}
        for group in cache_groups:
            if group.sliding_window is not None:
                sizes[group.name] = window_pages
            elif "c2a" in group.name.lower() or "compress" in group.name.lower():
                sizes[group.name] = self.timing.c2a_pages if self.timing.c2a_pages > 0 else default_history
            else:
                sizes[group.name] = self.timing.c1a_pages if self.timing.c1a_pages > 0 else default_history
        return sizes

    @property
    def pool_sizes(self) -> dict[str, int]:
        return dict(self._pool_sizes)

    @property
    def supports_device_embedding(self) -> bool:
        return not self.closed and not self.failed

    @property
    def supports_device_decode_embedding(self) -> bool:
        return not self.closed and not self.failed

    @property
    def supports_async_prefill_reclaim(self) -> bool:
        return not self.closed and not self.failed

    @property
    def supports_async_decode_prepare(self) -> bool:
        return (
            not self.closed
            and not self.failed
            and self.runtime.num_speculative_tokens > 0
        )

    @property
    def supports_async_decode_reclaim(self) -> bool:
        return self.supports_async_decode_prepare

    def prepared_decode_requires_token(self, prepared) -> bool:
        return not isinstance(prepared, V41PreparedDecode)

    def can_defer_finished_release(self, finished_request_ids, batch: DecodeBatch) -> bool:
        if self.closed or self.failed:
            return False
        finished = set(finished_request_ids)
        return not any(req_id in finished for req_id in batch.request_ids)

    def _prefill_pipeline_depth(self) -> int:
        return max(1, min(_env_int("PYPTO_V41_PREFILL_PIPELINE_DEPTH", 2), 2))

    def _wait_for_in_flight_prefills(self) -> None:
        with self._prefill_cond:
            while self._in_flight_prefills > 0:
                self._prefill_cond.wait()

    def _wait_for_in_flight_decodes(self) -> None:
        with self._decode_cond:
            while self._in_flight_decodes > 0:
                self._decode_cond.wait()

    def _reset_request(self, key: str, owner: RequestProgress) -> None:
        return None

    def _deterministic_token(self, request_id: str, position: int) -> int:
        tok = self.timing.output_token_id
        if 0 <= tok < self.vocab_size:
            return tok
        return min(100, max(1, self.vocab_size - 1))

    def _deterministic_accept_count(self, request_id: str, position: int, max_width: int) -> int:
        if max_width <= 1:
            return 1
        digest = hashlib.blake2b(
            f"{request_id}:{position}".encode("utf-8"), digest_size=4,
        ).digest()
        probs = self.timing.dspark_accept_probs
        total = sum(probs)
        u = (int.from_bytes(digest, "little") / float(1 << 32)) * total
        acc = 0.0
        for idx, p in enumerate(probs):
            acc += p
            if u < acc:
                return min(idx + 1, max_width)
        return min(len(probs), max_width)

    def _mock_logits_for_requests(self, requests) -> torch.Tensor:
        logits = torch.full((len(requests), self.vocab_size), -10.0, dtype=torch.float32)
        for row, req in enumerate(requests):
            tok = self._deterministic_token(req.request_id, req.end)
            logits[row, tok] = 10.0
        return logits

    def _estimate_prefill_ms(self, step: ForwardStep) -> tuple[float, dict[str, object]]:
        tokens_by_rank = [0] * self.dp_size
        quad_by_rank = [0.0] * self.dp_size
        for req in step.requests:
            n = len(req.token_ids)
            tokens_by_rank[req.partition] += n
            avg_ctx = req.start + 0.5 * n
            quad_by_rank[req.partition] += (n * avg_ctx) / 1e6
        max_tok = max(tokens_by_rank) if tokens_by_rank else 0
        mean_tok = (sum(tokens_by_rank) / float(self.dp_size)) if tokens_by_rank else 0.0
        w = self.timing.prefill_ep_weight
        # DP+EP MoE prefill splits between DP-replicated attention/MLP (max rank)
        # and EP-sharded routed MoE + all-to-all (mean tokens across DP ranks).
        eff_tok = (1.0 - w) * max_tok + w * mean_tok
        max_quad = max(quad_by_rank) if quad_by_rank else 0.0
        device_ms = (
            self.timing.prefill_base_ms
            + self.timing.prefill_per_token_ms * eff_tok
            + self.timing.prefill_attn_quad_ms_per_m * max_quad
        )
        meta = {
            "num_reqs": len(step.requests),
            "max_rank_tokens": max_tok,
            "eff_rank_tokens": round(eff_tok, 1),
            "terminal": any(step.terminal_prefill),
            "est_ms": round(device_ms, 2),
        }
        return device_ms, meta

    def _estimate_decode_ms(self, step: ForwardStep) -> tuple[float, dict[str, object]]:
        reqs_by_rank = [0] * self.dp_size
        ctx_sum_by_rank = [0] * self.dp_size
        for req in step.requests:
            reqs_by_rank[req.partition] += 1
            ctx_sum_by_rank[req.partition] += req.start
        bkt_mode = os.environ.get("PYPTO_V41_DECODE_BUCKETING", "all")
        raw_max = max(reqs_by_rank) if reqs_by_rank else 0
        if raw_max > 0 and bkt_mode != "0":
            bkt = _bucket_dspark_decode_requests(raw_max, self.request_slots)
            if bkt_mode == "all":
                eff_reqs = [bkt] * self.dp_size
            else:
                eff_reqs = [bkt if r > 0 else 0 for r in reqs_by_rank]
        else:
            eff_reqs = list(reqs_by_rank)
        is_uniform = len(set(eff_reqs)) <= 1
        if not is_uniform:
            self._device_queue.record_stat("decode_non_uniform_steps", 1)
        cal_miss = False
        with self._lock:
            if self.lm_head_tp == 1:
                for rank, cnt in enumerate(eff_reqs):
                    if _record_bounded_key(self._seen_decode_keys, (rank, cnt)):
                        cal_miss = True
            else:
                group_max = max(eff_reqs) if eff_reqs else 0
                for rank, cnt in enumerate(eff_reqs):
                    if _record_bounded_key(self._seen_decode_keys, (rank, cnt, group_max)):
                        cal_miss = True
        if cal_miss:
            self._device_queue.record_stat("decode_calendar_misses", 1)
        max_reqs = max(eff_reqs) if eff_reqs else 0
        # Use the busiest rank's total KV tokens rather than multiplying max_reqs
        # across ranks by a separate rank's mean context length.
        max_kv_k = (max(ctx_sum_by_rank) / 1000.0) if ctx_sum_by_rank else 0.0
        device_ms = (
            self.timing.decode_base_ms
            + self.timing.decode_per_req_ms * max_reqs
            + self.timing.decode_kv_per_req_k_ms * max_kv_k
            + (0.0 if is_uniform else self.timing.decode_non_uniform_skew_ms)
            + (self.timing.decode_lm_head_tp8_ms if self.lm_head_tp > 1 else 0.0)
            + (self.timing.decode_calendar_miss_ms if cal_miss else 0.0)
        )
        meta = {
            "num_reqs": len(step.requests),
            "eff_max_reqs": max_reqs,
            "uniform": is_uniform,
            "lm_head_tp": self.lm_head_tp,
            "calendar_miss": cal_miss,
            "est_ms": round(device_ms, 2),
        }
        return device_ms, meta

    def prepare_prefill(self, model, batch: PrefillBatch, *, buffer_slot: int = 0) -> V41PreparedPrefill | None:
        with profile_span("v41.mock.prepare_prefill", cat="v41.host", level="verbose"):
            requests = prefill_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
            hits = batch.prefix_cache_hit_tokens
            prefix_hits = dict(zip(batch.request_ids, hits)) if hits else {}
            with self._lock:
                if buffer_slot in self._in_flight_prefill_slots:
                    raise RuntimeError(f"V4.1 mock prefill buffer_slot {buffer_slot} is still in flight")
                available = [list(slots) for slots in self.ledger.free]
                predicted_slots: dict[str, tuple[int, int]] = {}
                total_tokens = 0
                for item in requests:
                    key, partition = item[0], item[1]
                    tokens = item[3]
                    total_tokens += len(tokens)
                    owner = self.ledger.owners.get(key)
                    shared = prefix_hits.get(key, 0 if owner is None else owner.shared_prefix_tokens)
                    if owner is not None:
                        slot = owner.slot
                    else:
                        if not available[partition]:
                            return None
                        slot = available[partition].pop()
                    predicted_slots[key] = (slot, shared)
            # Simulate Host metadata + Engram staging outside self._lock (just like real runner)
            cap_per_dp = max(1, self.runtime.max_num_batched_tokens_per_partition or 4096)
            prep_scale = min(1.0, max(0.15, total_tokens / float(self.dp_size * cap_per_dp)))
            _sleep_seconds((self.timing.prefill_host_prepare_ms * prep_scale * self.timing.time_scale) / 1000.0)
            return V41PreparedPrefill(
                buffer_slot=buffer_slot,
                requests=tuple(requests),
                prefix_hits=MappingProxyType(prefix_hits),
                predicted_slots=MappingProxyType(predicted_slots),
                embeddings=None,
                device_embedding=True,
            )

    def dispatch_prepared_prefill(self, model, batch: PrefillBatch, prepared: V41PreparedPrefill) -> V41PendingPrefill:
        with profile_span("v41.mock.dispatch_prefill", cat="v41.host", level="verbose"):
            self._wait_for_in_flight_decodes()
            with self._prefill_cond:
                new_requests = tuple(
                    item[0] for item in prepared.requests if item[0] not in self.ledger.owners
                )
                has_initial = any(
                    item[2] == prefill_replay_start(
                        prepared.prefix_hits.get(
                            item[0],
                            0 if (o := self.ledger.owners.get(item[0])) is None else o.shared_prefix_tokens,
                        )
                    )
                    for item in prepared.requests
                )
                can_overlap = (not new_requests) and (not has_initial) and self._prefill_pipeline_depth() >= 2
                max_in_flight = self._prefill_pipeline_depth() if can_overlap else 1
                if not can_overlap:
                    self._prefill_cond.wait_for(lambda: self._in_flight_prefills == 0)
                else:
                    self._prefill_cond.wait_for(
                        lambda: (
                            self._in_flight_prefills < max_in_flight
                            and prepared.buffer_slot not in self._in_flight_prefill_slots
                        )
                    )
                step = self.ledger.begin_prefill(
                    prepared.requests,
                    prefix_cache_hits=dict(prepared.prefix_hits),
                    sampling_params=dict(getattr(batch, "sampling_params", None) or {}),
                    max_in_flight=max_in_flight,
                )
                self._in_flight_prefill_slots.add(prepared.buffer_slot)
                self._in_flight_prefills += 1
                self._device_queue.record_max("max_in_flight_prefills", self._in_flight_prefills)
            try:
                # Simulate Host bind outside self._lock
                _sleep_seconds((self.timing.prefill_host_bind_ms * self.timing.time_scale) / 1000.0)
                device_ms, meta = self._estimate_prefill_ms(step)
                handle = self._device_queue.submit("prefill", device_ms, meta=meta)
            except BaseException:
                with self._prefill_cond:
                    self.ledger.poisoned = True
                    self._in_flight_prefill_slots.discard(prepared.buffer_slot)
                    self._in_flight_prefills -= 1
                    self._prefill_cond.notify_all()
                raise
            allow_follow = self._prefill_pipeline_depth() >= 2
            return V41PendingPrefill(
                prepared=prepared,
                step=step,
                handle=handle,
                model_id=getattr(getattr(model, "config", None), "model_id", None),
                wait_for_scratch=None if allow_follow else self._wait_for_in_flight_prefills,
                dispatch_seq=1,
            )

    def reclaim_prepared_prefill(self, pending: V41PendingPrefill) -> PrefillResult:
        with profile_span("v41.mock.reclaim_prefill", cat="v41.host", level="verbose"):
            pending.handle.result()
            with self._prefill_cond:
                try:
                    self.ledger.commit(pending.step)
                    terminal_flags = pending.step.terminal_prefill
                    if not any(terminal_flags):
                        return PrefillResult(last_hidden=None, logits=torch.empty((0, 0), dtype=torch.float32))
                    sampling = pending.step.sampling_params
                    all_device_sampled = bool(sampling) and all(
                        req.request_id in sampling
                        for req, is_term in zip(pending.step.requests, terminal_flags, strict=True)
                        if is_term
                    )
                    if all_device_sampled:
                        sampled = torch.tensor(
                            [self._deterministic_token(req.request_id, req.end) for req in pending.step.requests],
                            dtype=torch.int32,
                        )
                        return PrefillResult(last_hidden=None, logits=None, sampled_token_ids=sampled)
                    return PrefillResult(
                        last_hidden=None,
                        logits=self._mock_logits_for_requests(pending.step.requests),
                    )
                finally:
                    self._in_flight_prefill_slots.discard(pending.prepared.buffer_slot)
                    self._in_flight_prefills -= 1
                    self._prefill_cond.notify_all()

    def run_prefill_in_slot(
        self, model, batch: PrefillBatch, *, buffer_slot: int = 0, prepared: V41PreparedPrefill | None = None,
    ) -> PrefillResult:
        if prepared is None:
            return self.run_prefill(model, batch)
        pending = self.dispatch_prepared_prefill(model, batch, prepared)
        return self.reclaim_prepared_prefill(pending)

    def run_prefill(self, model, batch: PrefillBatch) -> PrefillResult:
        prepared = self.prepare_prefill(model, batch, buffer_slot=0)
        if prepared is None:
            raise RuntimeError("V4.1 mock prefill slot capacity exhausted")
        return self.run_prefill_in_slot(model, batch, buffer_slot=0, prepared=prepared)

    def finalize_prefill(
        self,
        request_ids: Sequence[str],
        sampled_token_ids: Sequence[int],
        sampling_params=None,
        *,
        defer_device_copy: bool = False,
    ) -> None:
        if self.runtime.num_speculative_tokens == 0:
            return
        with self._lock:
            for req_id, tok in zip(request_ids, sampled_token_ids, strict=True):
                owner = self.ledger.owners.get(req_id)
                if owner is None:
                    raise ValueError(f"mock finalize_prefill missing owner for {req_id!r}")
                owner.anchor_token = int(tok)

    def prepare_decode(self, model, batch: DecodeBatch, *, buffer_slot: int = 0) -> V41PreparedDecode:
        with profile_span("v41.mock.prepare_decode", cat="v41.host", level="verbose"):
            raw_requests = decode_requests(
                batch, model.config, self.runtime, self.bindings.cache_groups, validate_pages=False,
            )
            spec_k = self.runtime.num_speculative_tokens
            needs_anchor = spec_k > 0
            with self._prefill_cond:
                while self._in_flight_prefills > 0:
                    needs_prefill = any(
                        (owner := self.ledger.owners.get(key)) is None
                        or owner.length < owner.prompt_length
                        or (needs_anchor and owner.anchor_token is None)
                        for key, _, _, _, _ in raw_requests
                    )
                    if not needs_prefill:
                        break
                    self._prefill_cond.wait()
                if buffer_slot in self._in_flight_decode_slots:
                    raise RuntimeError(f"V4.1 mock decode buffer_slot {buffer_slot} is still in flight")
                per_rank_counts: dict[int, int] = {}
                for _, part, _, _, _ in raw_requests:
                    per_rank_counts[part] = per_rank_counts.get(part, 0) + 1
                    if per_rank_counts[part] > self.decode_batch:
                        raise ValueError(
                            f"V4.1 mock decode rank {part} batch {per_rank_counts[part]} "
                            f"exceeds decode_batch={self.decode_batch}"
                        )
                planned_drafts: dict[str, tuple[int, ...]] = {}
                predecessor_upper_bounds: dict[str, int] = {}
                ends: list[int] = []
                previous_pages = []
                max_seq_len = self.ledger.max_seq_len
                for key, _, start, _, _ in raw_requests:
                    owner = self.ledger.owners.get(key)
                    if owner is None or owner.length < owner.prompt_length or (
                        needs_anchor and owner.anchor_token is None
                    ):
                        raise ValueError(f"decode requires finalized prefill for {key!r}")
                    previous_pages.append(owner.pages)
                    max_adv = self.ledger._in_flight_max_advance(key)
                    upper = max(owner.length + max_adv, self._committed_upper_bounds.get(key, owner.length))
                    if upper > owner.length:
                        predecessor_upper_bounds[key] = upper
                    min_anchor = owner.length + self.ledger._in_flight_min_advance(key)
                    count = spec_k if (spec_k > 0 and min_anchor + spec_k < max_seq_len) else 0
                    planned_drafts[key] = (0,) * count
                    ends.append(min(max_seq_len, start + 1 + count))
            validated_pages = validate_page_tables(
                batch.block_ids_by_group,
                batch.cache_partitions,
                ends,
                self.bindings.cache_groups,
                defer_ownership=True,
                previous_pages=previous_pages,
            )
            requests = tuple(
                (key, partition, start, token, pages)
                for (key, partition, start, token, _), pages in zip(raw_requests, validated_pages, strict=True)
            )
            _sleep_seconds((self.timing.decode_host_prepare_ms * self.timing.time_scale) / 1000.0)
            return V41PreparedDecode(
                buffer_slot=buffer_slot,
                request_ids=tuple(batch.request_ids),
                requests=requests,
                planned_drafts=MappingProxyType(planned_drafts),
                request_ranks=tuple(r[1] for r in requests),
                request_rows=tuple(range(len(requests))),
                bound_args=(),
                optimistic=True,
                predecessor_upper_bounds=MappingProxyType(predecessor_upper_bounds),
            )

    def _resolve_decode_plan_locked(self, prepared: V41PreparedDecode):
        rebased_requests = []
        rebased_drafts: dict[str, tuple[int, ...]] = {}
        spec_k = self.runtime.num_speculative_tokens
        needs_anchor = spec_k > 0
        for key, partition, start, token, pages in prepared.requests:
            owner = self.ledger.owners.get(key)
            if owner is None or owner.length < owner.prompt_length or (
                needs_anchor and owner.anchor_token is None
            ):
                raise ValueError(f"decode requires finalized prefill for {key!r}")
            max_adv = self.ledger._in_flight_max_advance(key)
            min_adv = self.ledger._in_flight_min_advance(key)
            if owner.length <= start <= owner.length + max_adv:
                eff_start = start
            elif owner.length + max_adv < start <= max(
                prepared.predecessor_upper_bounds.get(key, owner.length),
                self._committed_upper_bounds.get(key, owner.length),
            ):
                eff_start = owner.length + max_adv
            else:
                eff_start = owner.length + max_adv
            min_anchor = owner.length + min_adv
            count = (
                spec_k
                if spec_k > 0 and min_anchor + spec_k < self.ledger.max_seq_len
                else 0
            )
            rebased_requests.append((key, partition, eff_start, token, pages))
            rebased_drafts[key] = (0,) * count
        return tuple(rebased_requests), MappingProxyType(rebased_drafts)

    def dispatch_prepared_decode(self, model, batch: DecodeBatch, prepared: V41PreparedDecode) -> V41PendingDecode:
        with profile_span("v41.mock.dispatch_decode", cat="v41.host", level="verbose"):
            self._wait_for_in_flight_prefills()
            with self._decode_cond:
                if prepared.buffer_slot in self._in_flight_decode_slots:
                    raise RuntimeError(f"V4.1 mock decode buffer_slot {prepared.buffer_slot} is already in flight")
                requests, drafts = self._resolve_decode_plan_locked(prepared)
                step = self.ledger.begin_decode(
                    requests, drafts=drafts, max_in_flight=2, optimistic=True,
                )
                self._in_flight_decode_slots.add(prepared.buffer_slot)
                self._in_flight_decodes += 1
                self._device_queue.record_max("max_in_flight_decodes", self._in_flight_decodes)
            try:
                _sleep_seconds((self.timing.decode_host_bind_ms * self.timing.time_scale) / 1000.0)
                device_ms, meta = self._estimate_decode_ms(step)
                handle = self._device_queue.submit(
                    "decode", device_ms, gap_ms=self.timing.decode_inter_step_gap_ms, meta=meta,
                )
            except BaseException:
                with self._decode_cond:
                    self.ledger.poisoned = True
                    self._in_flight_decode_slots.discard(prepared.buffer_slot)
                    self._in_flight_decodes -= 1
                    self._decode_cond.notify_all()
                raise
            return V41PendingDecode(
                prepared=prepared,
                step=step,
                handle=handle,
                model_id=getattr(getattr(model, "config", None), "model_id", None),
            )

    def reclaim_prepared_decode(self, pending: V41PendingDecode) -> DecodeResult:
        with profile_span("v41.mock.reclaim_decode", cat="v41.host", level="verbose"):
            pending.handle.result()
            with self._decode_cond:
                try:
                    accepted_ids: list[list[int]] = []
                    proposed_counts: list[int] = []
                    accepted_counts: list[int] = []
                    for req in pending.step.requests:
                        owner = self.ledger.owners[req.request_id]
                        remaining = max(1, self.ledger.max_seq_len - owner.length)
                        width = min(len(req.token_ids), remaining)
                        k = self._deterministic_accept_count(req.request_id, owner.length, width)
                        toks = [self._deterministic_token(req.request_id, owner.length + i) for i in range(k)]
                        accepted_ids.append(toks)
                        accepted_counts.append(k)
                        proposed_counts.append(max(0, width - 1))
                        owner.anchor_token = toks[-1]
                        self._committed_upper_bounds[req.request_id] = owner.length + k
                    self.ledger.commit(pending.step, accepted_counts=accepted_counts)
                    return DecodeResult(
                        hidden_states=None,
                        logits=None,
                        accepted_token_ids=accepted_ids,
                        num_draft_tokens=proposed_counts,
                    )
                finally:
                    self._in_flight_decode_slots.discard(pending.prepared.buffer_slot)
                    self._in_flight_decodes -= 1
                    self._decode_cond.notify_all()

    def run_prepared_decode(self, model, batch: DecodeBatch, prepared: V41PreparedDecode) -> DecodeResult:
        return self.reclaim_prepared_decode(self.dispatch_prepared_decode(model, batch, prepared))

    def run_dspark_decode_batch(self, model, batch: DecodeBatch) -> DecodeResult:
        prepared = self.prepare_decode(model, batch, buffer_slot=0)
        return self.run_prepared_decode(model, batch, prepared)

    def run_decode(self, model, batch: DecodeBatch) -> DecodeResult:
        if self.runtime.num_speculative_tokens > 0:
            return self.run_dspark_decode_batch(model, batch)
        # K0 (non-speculative) synchronous decode matching V41ModelRunner.run_decode.
        self._wait_for_in_flight_prefills()
        self._wait_for_in_flight_decodes()
        with self._decode_cond:
            requests = decode_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
            sampling: dict[str, SamplingParams] = {}
            if (
                batch.allow_device_greedy_sampling
                and not batch.stop_token_masks
                and not batch.constraint_states
            ):
                params = batch.sampling_params or (SamplingParams(temperature=0.0, top_p=1.0),) * len(requests)
                sampling = dict(zip(batch.request_ids, params, strict=True))
            step = self.ledger.begin_decode(requests, sampling_params=sampling)
            self._in_flight_decodes += 1
            self._device_queue.record_max("max_in_flight_decodes", self._in_flight_decodes)
        try:
            _sleep_seconds(
                ((self.timing.decode_host_prepare_ms + self.timing.decode_host_bind_ms) * self.timing.time_scale)
                / 1000.0
            )
            device_ms, meta = self._estimate_decode_ms(step)
            handle = self._device_queue.submit(
                "decode", device_ms, gap_ms=self.timing.decode_inter_step_gap_ms, meta=meta,
            )
            handle.result()
            with self._decode_cond:
                self.ledger.commit(step)
                if sampling:
                    sampled = torch.tensor(
                        [self._deterministic_token(req.request_id, req.end) for req in step.requests],
                        dtype=torch.int32,
                    )
                    return DecodeResult(hidden_states=None, logits=None, sampled_token_ids=sampled)
                return DecodeResult(
                    hidden_states=None,
                    logits=self._mock_logits_for_requests(step.requests),
                )
        except BaseException:
            with self._decode_cond:
                self.ledger.poisoned = True
            raise
        finally:
            with self._decode_cond:
                self._in_flight_decodes -= 1
                self._decode_cond.notify_all()

    def release_finished_requests(self, request_ids: Sequence[str]) -> None:
        with self._decode_cond:
            targets = [rid for rid in request_ids if rid in self.ledger.owners]
            if targets:
                self.ledger.release(targets, self._reset_request)
            for rid in request_ids:
                self._committed_upper_bounds.pop(rid, None)
            self._decode_cond.notify_all()

    def close(self) -> None:
        self._wait_for_in_flight_prefills()
        self._wait_for_in_flight_decodes()
        self.closed = True
        self._device_queue.close()


class _MockShard:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = int(nbytes)


class _MockStackedTensor:
    def __init__(self, shards: tuple[_MockShard, ...]) -> None:
        self.shards = shards


class _MockA5Owner:
    """Zero-NPU Fabric V2 rank transfer owner with calibrated per-rank serialization."""

    native_export = True

    def __init__(self, settings, rank: int, *, timing: V41MockTimingConfig) -> None:
        self.settings = settings
        self.rank = rank
        self._timing = timing
        self._write_lock = threading.Lock()
        self.retained: dict[object, object] = {}
        self.started = False
        self._data_pid = (os.getpid() & 0x7FFF) * 100 + rank + 1

    def start(self, device: int) -> None:
        self.started = True

    def register(self, runtime, tensor: _MockShard, name: str):
        from pypto_serving.pd.transfer import Region

        if self.settings.role == "prefill":
            return Region(self.settings.boot, self.rank, name, tensor.nbytes, {"data_pid": self._data_pid})
        return Region(self.settings.boot, self.rank, name, tensor.nbytes, {"mock_rank": self.rank})

    def call(self, operation: str, **payload):
        if operation in ("prepare", "install"):
            return None
        if operation == "write":
            copies = payload.get("copies") or ()
            total_bytes = sum(int(c.length) for c in copies)
            bw_bytes_per_ms = max(0.1, self._timing.transfer_bw_gbps) * 1e6
            est_ms = self._timing.transfer_base_ms + total_bytes / bw_bytes_per_ms
            t0 = time.perf_counter()
            with self._write_lock:
                with profile_span(
                    "mock.pd.transfer_write",
                    cat="pd",
                    args={"rank": self.rank, "bytes": total_bytes, "ranges": len(copies)},
                ):
                    _sleep_seconds((est_ms * self._timing.time_scale) / 1000.0)
            actual_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "native_ms": round(actual_ms, 3),
                "map_ms": 0.0,
                "unmap_ms": 0.0,
                "ranges": len(copies),
            }
        raise ValueError(f"unsupported mock A5 rank operation {operation!r}")

    def release(self) -> None:
        return None

    def close(self, *, startup_failed: bool = False) -> None:
        return None


class V41MockPDExtension:
    """Zero-NPU PD extension mirroring V41Extension over V41TimedMockRunner."""

    exportable_cache_fields = frozenset()

    def __init__(self, *, settings, runner: V41TimedMockRunner, progress_channel=None, **_ignored) -> None:
        from pypto_serving.pd.worker import WorkerRuntime

        self.runner = runner
        self.ranks = runner.dp_size
        self.tp = 1
        self.use_dspark = runner.runtime.num_speculative_tokens > 0
        self.transfer = WorkerRuntime(settings, self, progress_channel)
        self.transfer.owners = tuple(
            _MockA5Owner(settings, rank, timing=runner.timing)
            for rank in range(self.ranks)
        )
        self._source_slots: dict[str, int] = {}
        self._source_lock = threading.Lock()
        self._regions: dict[str, _MockStackedTensor] | None = None
        self._geometry = None

    def worker(self):
        return type("_MockWorker", (), {
            "dc": type("_MockDC", (), {"device_ids": self.runner.device_ids})(),
        })()

    def chip_service_factories(self):
        return None

    def geometry(self):
        if self._geometry is None:
            from pypto_serving.pd.planner import Geometry
            from .pd import HISTORY_FIELDS, STATE

            groups = {g.name: g for g in self.runner.bindings.cache_groups}
            pools = self.runner.pool_sizes
            win = next((g for g in self.runner.bindings.cache_groups if g.sliding_window is not None), None)
            if win is None:
                raise ValueError("V4.1 mock PD requires a sliding-window cache group")
            c2a = groups.get("c2a") or next(g for g in self.runner.bindings.cache_groups if g.name != win.name)
            c1a = groups.get("c1a") or next(
                (g for g in self.runner.bindings.cache_groups if g.name not in (win.name, c2a.name)), c2a,
            )
            field_specs = {
                "kv": (_COMPRESSED_CACHE_BYTES, str(torch.uint8)),
                "index": (_INDEX_DIM // 2, str(torch.uint8)),
                "scale": (_INDEX_DIM // _INDEX_CACHE_GROUP, str(torch.float8_e8m0fnu)),
            }
            items = [
                Geometry(
                    "window", tuple(win.layer_indices), pools[win.name] + 1,
                    win.spec.storage_block_size, _WINDOW_CACHE_BYTES, str(torch.uint8),
                ),
            ]
            for short, grp in (("c2a", c2a), ("c1a", c1a)):
                layers = tuple(grp.layer_indices)
                blocks = pools[grp.name] + 1
                rows = grp.spec.storage_block_size
                for field_name in HISTORY_FIELDS:
                    width, dtype_str = field_specs[field_name]
                    items.append(Geometry(f"{short}_{field_name}", layers, blocks, rows, width, dtype_str))
            items.append(
                Geometry(
                    STATE, tuple(c2a.layer_indices), self.runner.request_slots + 1,
                    _STATE_CAPACITY, _STATE_WIDTH * 4, str(torch.float32),
                ),
            )
            if self.use_dspark:
                items.append(
                    Geometry(
                        DSPARK_DRAFT_WINDOW,
                        tuple(range(_DSPARK_DRAFT_LAYERS)),
                        self.runner.request_slots + 1,
                        _DSPARK_DRAFT_WINDOW_ROWS * DSPARK_DRAFT_PAGES_PER_SLOT,
                        _WINDOW_CACHE_BYTES,
                        str(torch.uint8),
                    ),
                )
            self._geometry = tuple(items)
        return self._geometry

    def regions(self):
        if self._regions is None:
            regions: dict[str, _MockStackedTensor] = {}
            for geom in self.geometry():
                shards = tuple(_MockShard(geom.extent) for _ in range(self.ranks))
                regions[geom.name] = _MockStackedTensor(shards)
            self._regions = regions
        return self._regions

    def prefill_complete(self, request_ids: Sequence[str]) -> None:
        if self.transfer.settings.role == "prefill":
            ledger = self.runner.ledger
            with self._source_lock:
                for request in request_ids:
                    owner = ledger.owners.get(request)
                    if owner is not None and owner.length == owner.prompt_length:
                        self._source_slots[request] = owner.slot

    def source_state(self, request: str) -> dict[str, int]:
        from .pd import STATE

        with self._source_lock:
            if request not in self._source_slots:
                raise ValueError("confirmed terminal V4.1 state is not available")
            return {STATE: self._source_slots[request]}

    def retire(self, request_ids: Sequence[str]) -> None:
        with self._source_lock:
            for request in request_ids:
                self._source_slots.pop(request, None)

    def is_host_only_command(self, operation):
        from .pd import V41Adapter

        return operation in V41Adapter.independent_state_operations

    def handle(self, operation: str, value):
        from .pd import STATE

        runner = self.runner
        if operation == "reserve_state":
            request = value["request"]
            partition = value["partition"]
            prompt_len = value["prompt_len"]
            with runner._lock:
                owner = runner.ledger.reserve_import(request, partition, prompt_len)
                if owner is None:
                    return {"capacity_exhausted": True}
                return {STATE: owner.slot}
        if operation == "commit_state":
            request, tokens = value["request"], value["tokens"]
            if set(value["pages"]) != {g.name for g in runner.bindings.cache_groups}:
                raise ValueError("imported V4.1 pages must match all cache groups")
            with runner._lock:
                runner.ledger.commit_import(
                    request,
                    value.get("prompt_len", tokens),
                    value["pages"],
                    value["hit"],
                )
            if self.use_dspark:
                runner.finalize_prefill((request,), (value["first_token"],), defer_device_copy=True)
            return None
        if operation == "discard_state":
            runner.release_finished_requests((value,))
            return None
        raise ValueError(f"unknown V4.1 mock PD operation {operation!r}")

    def set_profile_active(self, active: bool) -> None:
        return None


class DeepSeekV41TimedMockExecutor(ModelExecutor):
    """Drop-in CPU-only timed mock for DeepSeekV41PyptoExecutor."""

    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform: str = "a5",
        device_ids: Sequence[int] = tuple(range(8)),
        pypto_build_dir=None,
        bindings=None,
        lm_head_tp_size: int | None = None,
        dspark_lowering_provider=None,
        cache_offload_factory=None,
        runner_extension_factory=None,
    ) -> None:
        super().__init__(kv_cache_manager)
        self.platform = platform
        self.device_ids = tuple(device_ids)
        self.lm_head_tp_size = lm_head_tp_size
        self.runner_extension_factory = runner_extension_factory
        self._pd_extensions: dict[str, V41MockPDExtension] = {}
        self.runners: dict[str, V41TimedMockRunner] = {}
        self.timing = V41MockTimingConfig.from_env()

    def register_model(self, model_id: str, record) -> int:
        if model_id in self.runners:
            raise ValueError("model already registered")
        groups = record.runtime.kv_cache_groups
        dp_size = groups[0].num_partitions if groups else len(self.device_ids)
        request_slots = (
            groups[0].max_requests_per_partition
            if groups
            else max(1, (record.runtime.max_batch_size + dp_size - 1) // dp_size)
        )
        lm_head_tp = _resolve_lm_head_tp(dp_size, self.lm_head_tp_size)
        if self.timing.output_token_id < 0:
            tok_obj = getattr(record, "tokenizer", None)
            chosen = min(2058, max(1, record.config.vocab_size - 1))
            if tok_obj is not None and hasattr(tok_obj, "encode"):
                special = set(getattr(tok_obj, "all_special_ids", ()) or ())
                special.update(getattr(tok_obj, "eos_token_ids", ()) or ())
                eos_id = getattr(record.config, "eos_token_id", None)
                if eos_id is not None:
                    special.add(int(eos_id))
                for sample_text in (" hello", " world", " test", " ok"):
                    try:
                        encoded = tok_obj.encode(sample_text)
                    except TypeError:
                        try:
                            encoded = tok_obj.encode(sample_text, add_special_tokens=False)
                        except Exception:
                            encoded = ()
                    except Exception:
                        encoded = ()
                    found = None
                    for tid in encoded:
                        tid_int = int(tid)
                        if tid_int in special or not (0 <= tid_int < record.config.vocab_size):
                            continue
                        if hasattr(tok_obj, "decode"):
                            try:
                                text = tok_obj.decode([tid_int], skip_special_tokens=True)
                                if not text or "\ufffd" in text:
                                    continue
                            except Exception:
                                pass
                        found = tid_int
                        break
                    if found is not None:
                        chosen = found
                        break
            self.timing.output_token_id = chosen
        runner = V41TimedMockRunner(
            runtime=record.runtime,
            cache_groups=groups,
            dp_size=dp_size,
            lm_head_tp=lm_head_tp,
            request_slots=request_slots,
            vocab_size=record.config.vocab_size,
            timing=self.timing,
            device_ids=self.device_ids[:dp_size],
        )
        if self.runner_extension_factory is not None:
            extension = self.runner_extension_factory(runner=runner)
            self._pd_extensions[model_id] = extension
            extension.transfer.worker_ready()
        self.runners[model_id] = runner
        _LOG.info(
            "V4.1 TimedMockExecutor ready (no NPU): dp=%d lm_head_tp=%d slots/dp=%d "
            "time_scale=%.3f output_token_id=%d pd=%s pools=%s",
            dp_size, lm_head_tp, request_slots, self.timing.time_scale,
            self.timing.output_token_id, bool(self._pd_extensions), runner.pool_sizes,
        )
        return runner.pool_sizes[groups[0].name] if groups else self.timing.window_pages

    def runtime_extensions(self):
        return tuple(self._pd_extensions.values())

    def cache_group_sizes(self, model_id: str) -> dict[str, int]:
        runner = self.runners.get(model_id)
        return runner.pool_sizes if runner is not None else {}

    @property
    def supports_device_sampling(self) -> bool:
        return True

    @property
    def supports_device_embedding(self) -> bool:
        return bool(self.runners) and all(r.supports_device_embedding for r in self.runners.values())

    @property
    def supports_device_decode_embedding(self) -> bool:
        return bool(self.runners) and all(r.supports_device_decode_embedding for r in self.runners.values())

    @property
    def supports_async_prefill_reclaim(self) -> bool:
        return bool(self.runners) and all(r.supports_async_prefill_reclaim for r in self.runners.values())

    @property
    def supports_async_decode_prepare(self) -> bool:
        return bool(self.runners) and all(r.supports_async_decode_prepare for r in self.runners.values())

    @property
    def supports_async_decode_reclaim(self) -> bool:
        return bool(self.runners) and all(r.supports_async_decode_reclaim for r in self.runners.values())

    @property
    def supports_async_finished_release(self) -> bool:
        return self.supports_async_decode_reclaim and not self._pd_extensions

    def can_defer_finished_release(self, finished_request_ids, batch: DecodeBatch) -> bool:
        return all(r.can_defer_finished_release(finished_request_ids, batch) for r in self.runners.values())

    def prepared_decode_requires_token(self, prepared) -> bool:
        return any(r.prepared_decode_requires_token(prepared) for r in self.runners.values())

    @property
    def max_prefill_batch_size(self) -> int | None:
        return min((r.runtime.max_batch_size for r in self.runners.values()), default=None)

    @property
    def max_prefill_requests_per_partition(self) -> int:
        return min((r.request_slots for r in self.runners.values()), default=16)

    @property
    def max_prefill_tokens_per_partition(self) -> int:
        if not self.runners:
            return MAX_PREFILL_TOKENS_PER_DP
        return min(
            min(
                r.runtime.max_num_batched_tokens_per_partition or r.runtime.max_num_batched_tokens,
                MAX_PREFILL_TOKENS_PER_DP,
            )
            for r in self.runners.values()
        )

    @property
    def max_prefill_tokens(self) -> int:
        if not self.runners:
            return MAX_PREFILL_TOKENS_PER_DP
        return min(
            min(r.runtime.max_num_batched_tokens, self.max_prefill_tokens_per_partition * r.dp_size)
            for r in self.runners.values()
        )

    def lookup_embeddings(self, model: RuntimeModel, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((int(token_ids.numel()), model.config.hidden_size), dtype=torch.bfloat16)

    def prepare_prefill(self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int = 0):
        return self.runners[model.config.model_id].prepare_prefill(model, batch, buffer_slot=buffer_slot)

    def dispatch_prepared_prefill(self, model: RuntimeModel, batch: PrefillBatch, prepared):
        return self.runners[model.config.model_id].dispatch_prepared_prefill(model, batch, prepared)

    def reclaim_prepared_prefill(self, pending) -> PrefillResult:
        model_id = getattr(pending, "model_id", None)
        if model_id is not None and model_id in self.runners:
            return self.runners[model_id].reclaim_prepared_prefill(pending)
        return next(iter(self.runners.values())).reclaim_prepared_prefill(pending)

    def run_prefill_in_slot(
        self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int = 0, prepared=None,
    ) -> PrefillResult:
        return self.runners[model.config.model_id].run_prefill_in_slot(
            model, batch, buffer_slot=buffer_slot, prepared=prepared,
        )

    def run_prefill(self, model: RuntimeModel, batch: PrefillBatch) -> PrefillResult:
        return self.runners[model.config.model_id].run_prefill(model, batch)

    def finalize_prefill(
        self,
        model: RuntimeModel,
        request_ids: Sequence[str],
        sampled_token_ids: Sequence[int],
        sampling_params=None,
        *,
        defer_device_copy: bool = False,
    ) -> None:
        model_id = model.config.model_id
        extension = self._pd_extensions.get(model_id)
        if extension is not None:
            extension.prefill_complete(request_ids)
        else:
            self.runners[model_id].finalize_prefill(
                request_ids, sampled_token_ids, sampling_params, defer_device_copy=defer_device_copy,
            )

    def prepare_decode(self, model: RuntimeModel, batch: DecodeBatch, *, buffer_slot: int = 0):
        return self.runners[model.config.model_id].prepare_decode(model, batch, buffer_slot=buffer_slot)

    def dispatch_prepared_decode(self, model: RuntimeModel, batch: DecodeBatch, prepared):
        return self.runners[model.config.model_id].dispatch_prepared_decode(model, batch, prepared)

    def reclaim_prepared_decode(self, pending) -> DecodeResult:
        model_id = getattr(pending, "model_id", None)
        if model_id is not None and model_id in self.runners:
            return self.runners[model_id].reclaim_prepared_decode(pending)
        return next(iter(self.runners.values())).reclaim_prepared_decode(pending)

    def run_prepared_decode(self, model: RuntimeModel, batch: DecodeBatch, prepared) -> DecodeResult:
        return self.runners[model.config.model_id].run_prepared_decode(model, batch, prepared)

    def run_decode(self, model: RuntimeModel, batch: DecodeBatch) -> DecodeResult:
        return self.runners[model.config.model_id].run_decode(model, batch)

    def release_finished_requests(self, request_ids: Sequence[str]) -> None:
        if self._pd_extensions:
            request_ids = tuple(request_ids)
            for extension in self._pd_extensions.values():
                extension.retire(request_ids)
        for runner in self.runners.values():
            runner.release_finished_requests(request_ids)

    def close(self) -> None:
        for extension in self._pd_extensions.values():
            extension.transfer.close()
        self._pd_extensions.clear()
        for runner in self.runners.values():
            runner.close()
        self.runners.clear()

    def stats_snapshot(self) -> dict[str, dict[str, object]]:
        return {mid: r._device_queue.snapshot() for mid, r in self.runners.items()}
