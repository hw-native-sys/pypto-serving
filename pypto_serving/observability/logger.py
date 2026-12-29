# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily

from . import pd_diag
from .stats import FinishedRequestStats, IterationStats, SchedulerStats
from .vllm import histogram_buckets, render_metric_families, render_vllm

_LATENCY_BUCKETS = (
    0.001,
    0.005,
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    2.5,
    5.0,
    7.5,
    10.0,
    20.0,
    40.0,
    80.0,
    160.0,
    640.0,
    2560.0,
)

_TTFT_DIAG_BUCKETS = tuple(sorted((*_LATENCY_BUCKETS, 0.0001, 0.0002, 0.0003, 0.0005, 0.00075,
                                   0.0015, 0.002, 0.003, 0.004, 0.0075, 0.015, 0.03)))

_TPOT_BUCKETS = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.3,
    0.4,
    0.5,
    0.75,
    1.0,
    2.5,
    5.0,
    10.0,
    20.0,
    40.0,
    80.0,
)


@dataclass
class _Histogram:
    buckets: tuple[float, ...]
    bucket_counts: list[int] = field(init=False)
    count: int = 0
    total: float = 0.0

    def __post_init__(self) -> None:
        self.bucket_counts = [0] * len(self.buckets)

    def observe(self, value: float) -> None:
        value = max(0.0, float(value))
        self.count += 1
        self.total += value
        for index, boundary in enumerate(self.buckets):
            if value <= boundary:
                self.bucket_counts[index] += 1

    def snapshot(self) -> dict:
        return {
            "buckets": [
                {"le": boundary, "count": count}
                for boundary, count in zip(self.buckets, self.bucket_counts)
            ],
            "count": self.count,
            "sum": self.total,
        }


@dataclass
class _RequestState:
    arrival_monotonic: float
    num_prompt_tokens: int
    num_generation_tokens: int = 0
    first_token_monotonic: float | None = None
    last_token_monotonic: float | None = None
    finished: bool = False
    queued_monotonic: float | None = None
    scheduled_monotonic: float | None = None
    max_tokens: int | None = None


@dataclass
class _EngineMetrics:
    running: int = 0
    waiting: int = 0
    kv_cache_usage: float = 0.0
    prompt_tokens: int = 0
    processed_prompt_tokens: int = 0
    prefill_tokens: int = 0
    generation_tokens: int = 0
    prefix_cache_queries: int = 0
    prefix_cache_query_tokens: int = 0
    prefix_cache_hits: int = 0
    preemptions: int = 0
    speculative_drafts: int = 0
    draft_tokens: int = 0
    accepted_tokens: int = 0
    speculative_fallbacks: int = 0
    accepted_tokens_per_pos: list[int] = field(default_factory=list)
    # Compatibility histograms retain different buckets and ITL/TPOT semantics.
    vllm_histograms: dict[str, _Histogram] = field(default_factory=dict)
    finish_reasons: dict[str, int] = field(default_factory=dict)
    ttft: _Histogram = field(default_factory=lambda: _Histogram(_LATENCY_BUCKETS))
    itl: _Histogram = field(default_factory=lambda: _Histogram(_TPOT_BUCKETS))
    tpot: _Histogram = field(default_factory=lambda: _Histogram(_TPOT_BUCKETS))
    e2e: _Histogram = field(default_factory=lambda: _Histogram(_LATENCY_BUCKETS))


class InMemoryStatLogger:
    """Thread-safe cumulative metrics registry for one API server process."""

    def __init__(
        self, model_name: str, engine_indexes: list[int], *,
        max_model_len: int = 4096, num_speculative_tokens: int = 0,
    ) -> None:
        self.model_name = model_name
        self.server_id = uuid.uuid4().hex
        self.started_at = time.time()
        self._lock = threading.RLock()
        pd_diag.refresh()
        self._ttft_buckets = _TTFT_DIAG_BUCKETS if pd_diag.ENABLED else _LATENCY_BUCKETS
        self._vllm_buckets = histogram_buckets(max_model_len, detailed=pd_diag.ENABLED)
        self._num_speculative_tokens = num_speculative_tokens
        self._engines: dict[int, _EngineMetrics] = {}
        for index in engine_indexes:
            self._engine(index)
        self._requests: dict[tuple[int, str], _RequestState] = {}

    def start_request(
        self,
        engine_index: int,
        request_id: str,
        *,
        arrival_monotonic: float,
        num_prompt_tokens: int,
        max_tokens: int | None = None,
    ) -> None:
        with self._lock:
            key = (engine_index, request_id)
            if key in self._requests:
                return
            self._requests[key] = _RequestState(
                arrival_monotonic=arrival_monotonic,
                num_prompt_tokens=num_prompt_tokens,
                max_tokens=max_tokens,
            )
            self._engine(engine_index).prompt_tokens += num_prompt_tokens

    def record_queued(self, engine_index: int, request_id: str, *, timestamp: float | None = None) -> None:
        with self._lock:
            state = self._requests.get((engine_index, request_id))
            if state is not None and state.queued_monotonic is None:
                state.queued_monotonic = time.monotonic() if timestamp is None else timestamp

    def record_scheduled(self, engine_index: int, request_id: str, *, timestamp: float | None = None) -> None:
        with self._lock:
            state = self._requests.get((engine_index, request_id))
            if state is not None and state.scheduled_monotonic is None:
                state.scheduled_monotonic = time.monotonic() if timestamp is None else timestamp

    def record_output(
        self,
        engine_index: int,
        request_id: str,
        *,
        completion_tokens: int,
        timestamp: float | None = None,
    ) -> None:
        now = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            state = self._requests.get((engine_index, request_id))
            if state is None or state.finished:
                return
            new_tokens = max(0, int(completion_tokens) - state.num_generation_tokens)
            if new_tokens == 0:
                return

            iteration = IterationStats(num_generation_tokens=new_tokens)
            engine = self._engine(engine_index)
            if state.first_token_monotonic is None:
                # vLLM records the complete prompt, including cache hits, on first output.
                engine.processed_prompt_tokens += state.num_prompt_tokens
                state.first_token_monotonic = now
                iteration.time_to_first_tokens.append(now - state.arrival_monotonic)
                remaining = new_tokens - 1
            else:
                remaining = new_tokens

            if state.last_token_monotonic is not None and remaining > 0:
                elapsed = max(0.0, now - state.last_token_monotonic)
                # vLLM ITL observes one interval per output batch, including speculative batches.
                engine.vllm_histograms["itl"].observe(elapsed)
                iteration.inter_token_latencies.append(elapsed)
                iteration.inter_token_latencies.extend([0.0] * (remaining - 1))
            elif remaining > 0:
                iteration.inter_token_latencies.extend([0.0] * remaining)

            state.num_generation_tokens += new_tokens
            state.last_token_monotonic = now
            self._record_iteration_locked(engine_index, iteration)

    def finish_request(
        self,
        engine_index: int,
        request_id: str,
        finish_reason: str,
        *,
        timestamp: float | None = None,
    ) -> None:
        now = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            state = self._requests.get((engine_index, request_id))
            if state is None or state.finished:
                return
            state.finished = True
            ttft = (
                state.first_token_monotonic - state.arrival_monotonic
                if state.first_token_monotonic is not None
                else None
            )
            tpot = None
            if state.num_generation_tokens > 1 and state.first_token_monotonic is not None:
                last = state.last_token_monotonic or now
                tpot = (last - state.first_token_monotonic) / (
                    state.num_generation_tokens - 1
                )
            finished = FinishedRequestStats(
                finish_reason=finish_reason,
                e2e_latency=max(0.0, now - state.arrival_monotonic),
                num_prompt_tokens=state.num_prompt_tokens,
                num_generation_tokens=state.num_generation_tokens,
                time_to_first_token=ttft,
                mean_time_per_output_token=tpot,
            )
            self._record_iteration_locked(
                engine_index,
                IterationStats(finished_requests=[finished]),
            )
            histograms = self._engine(engine_index).vllm_histograms
            histograms["max_generation_tokens"].observe(state.num_generation_tokens)
            histograms["n"].observe(1)
            if state.max_tokens is not None:
                histograms["max_tokens"].observe(state.max_tokens)
            scheduled = state.scheduled_monotonic
            queued = state.queued_monotonic
            first = state.first_token_monotonic
            last = state.last_token_monotonic
            if queued is not None and scheduled is not None:
                histograms["queue"].observe(scheduled - queued)
            if scheduled is not None and first is not None:
                histograms["prefill"].observe(first - scheduled)
            if scheduled is not None and last is not None:
                histograms["inference"].observe(last - scheduled)
            if first is not None and last is not None:
                histograms["decode"].observe(last - first)
            del self._requests[(engine_index, request_id)]

    def record_scheduler(self, engine_index: int, stats: SchedulerStats) -> None:
        with self._lock:
            engine = self._engine(engine_index)
            engine.running = stats.num_running_reqs
            engine.waiting = stats.num_waiting_reqs
            engine.kv_cache_usage = min(1.0, max(0.0, stats.kv_cache_usage))
            engine.prefix_cache_queries += stats.prefix_cache_queries
            engine.prefix_cache_query_tokens += stats.prefix_cache_query_tokens
            engine.prefix_cache_hits += stats.prefix_cache_hits
            engine.preemptions += stats.num_preemptions

    def record_iteration(self, engine_index: int, stats: IterationStats) -> None:
        with self._lock:
            self._record_iteration_locked(engine_index, stats)

    def _record_iteration_locked(self, engine_index: int, stats: IterationStats) -> None:
        engine = self._engine(engine_index)
        engine.prefill_tokens += stats.num_prefill_tokens
        engine.generation_tokens += stats.num_generation_tokens
        engine.speculative_drafts += stats.num_speculative_drafts
        engine.draft_tokens += stats.num_draft_tokens
        engine.accepted_tokens += stats.num_accepted_tokens
        engine.speculative_fallbacks += stats.num_speculative_fallbacks
        positions = stats.num_accepted_tokens_per_pos
        if len(positions) > len(engine.accepted_tokens_per_pos):
            engine.accepted_tokens_per_pos.extend([0] * (len(positions) - len(engine.accepted_tokens_per_pos)))
        for pos, count in enumerate(positions):
            engine.accepted_tokens_per_pos[pos] += count
        if stats.num_iteration_tokens is not None:
            engine.vllm_histograms["iteration_tokens"].observe(stats.num_iteration_tokens)
        for value in stats.time_to_first_tokens:
            engine.ttft.observe(value)
        for value in stats.inter_token_latencies:
            engine.itl.observe(value)
        for finished in stats.finished_requests:
            reason = finished.finish_reason.lower()
            engine.finish_reasons[reason] = engine.finish_reasons.get(reason, 0) + 1
            engine.e2e.observe(finished.e2e_latency)
            engine.vllm_histograms["e2e"].observe(finished.e2e_latency)
            engine.vllm_histograms["prompt_tokens"].observe(finished.num_prompt_tokens)
            engine.vllm_histograms["generation_tokens"].observe(finished.num_generation_tokens)
            engine.vllm_histograms["tpot"].observe(finished.mean_time_per_output_token or 0.0)
            if finished.mean_time_per_output_token is not None:
                engine.tpot.observe(finished.mean_time_per_output_token)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "schema_version": 1,
                "server_id": self.server_id,
                "started_at": self.started_at,
                "timestamp": time.time(),
                "model_name": self.model_name,
                "replicas": [
                    self._engine_snapshot(index, metrics)
                    for index, metrics in sorted(self._engines.items())
                ],
            }

    def render_prometheus(self) -> str:
        snapshot = self.snapshot()
        families: list = []
        self._render_gauge(families, snapshot, "num_requests_running", "Requests in execution batches", "running")
        self._render_gauge(families, snapshot, "num_requests_waiting", "Requests waiting to be processed", "waiting")
        self._render_gauge(families, snapshot, "kv_cache_usage_perc", "KV cache usage from zero to one", "kv_cache_usage")
        self._render_gauge(
            families, snapshot, "draft_acceptance_rate", "Cumulative accepted fraction of verified drafts",
            "draft_acceptance_rate",
        )
        self._render_gauge(
            families, snapshot, "mean_acceptance_length", "Cumulative tokens per speculative verification round",
            "mean_acceptance_length",
        )
        self._render_counter(families, snapshot, "prompt_tokens", "Prompt tokens received", "prompt_tokens")
        self._render_counter(families, snapshot, "prefill_tokens", "Prefill tokens computed", "prefill_tokens")
        self._render_counter(families, snapshot, "generation_tokens", "Generation tokens produced", "generation_tokens")
        self._render_counter(families, snapshot, "prefix_cache_queries", "Prefix cache queried tokens", "prefix_cache_queries")
        self._render_counter(families, snapshot, "prefix_cache_hits", "Prefix cache hit tokens", "prefix_cache_hits")
        self._render_counter(families, snapshot, "num_preemptions", "Cumulative scheduler preemptions", "preemptions")
        self._render_finish_reasons(families, snapshot)
        for key, description in (
            ("speculative_drafts", "Request rounds verifying at least one draft"),
            ("draft_tokens", "Draft tokens submitted for verification"),
            ("accepted_tokens", "Accepted draft tokens excluding the bonus token"),
            ("speculative_fallbacks", "Speculative request rounds with no drafts"),
        ):
            self._render_counter(families, snapshot, key, description, key)
        self._render_histogram(families, snapshot, "time_to_first_token_seconds", "Time to first token", "ttft")
        self._render_histogram(families, snapshot, "inter_token_latency_seconds", "Inter-token latency", "itl")
        self._render_histogram(families, snapshot, "request_time_per_output_token_seconds", "Mean time per output token per request", "tpot")
        self._render_histogram(families, snapshot, "e2e_request_latency_seconds", "End-to-end request latency", "e2e")
        return render_vllm(snapshot) + render_metric_families(families)

    def _engine(self, engine_index: int) -> _EngineMetrics:
        if engine_index not in self._engines:
            self._engines[engine_index] = _EngineMetrics(
                accepted_tokens_per_pos=[0] * self._num_speculative_tokens,
                vllm_histograms={key: _Histogram(buckets) for key, buckets in self._vllm_buckets.items()},
                ttft=_Histogram(self._ttft_buckets),
            )
        return self._engines[engine_index]

    @staticmethod
    def _engine_snapshot(index: int, metrics: _EngineMetrics) -> dict:
        return {
            "engine": index,
            "gauges": {
                "running": metrics.running,
                "waiting": metrics.waiting,
                "kv_cache_usage": metrics.kv_cache_usage,
                "draft_acceptance_rate": (
                    metrics.accepted_tokens / metrics.draft_tokens if metrics.draft_tokens else None
                ),
                "mean_acceptance_length": (
                    1 + metrics.accepted_tokens / metrics.speculative_drafts
                    if metrics.speculative_drafts else None
                ),
            },
            "counters": {
                "prompt_tokens": metrics.prompt_tokens,
                "processed_prompt_tokens": metrics.processed_prompt_tokens,
                "prefill_tokens": metrics.prefill_tokens,
                "generation_tokens": metrics.generation_tokens,
                "prefix_cache_queries": metrics.prefix_cache_queries,
                "prefix_cache_query_tokens": metrics.prefix_cache_query_tokens,
                "prefix_cache_hits": metrics.prefix_cache_hits,
                "preemptions": metrics.preemptions,
                "speculative_drafts": metrics.speculative_drafts,
                "draft_tokens": metrics.draft_tokens,
                "accepted_tokens": metrics.accepted_tokens,
                "speculative_fallbacks": metrics.speculative_fallbacks,
                "requests_finished": sum(metrics.finish_reasons.values()),
                "requests_error": metrics.finish_reasons.get("error", 0),
                "requests_aborted": metrics.finish_reasons.get("finished_aborted", 0),
            },
            "finish_reasons": dict(sorted(metrics.finish_reasons.items())),
            "accepted_tokens_per_pos": list(metrics.accepted_tokens_per_pos),
            "vllm_histograms": {key: value.snapshot() for key, value in metrics.vllm_histograms.items()},
            "histograms": {
                "ttft": metrics.ttft.snapshot(),
                "itl": metrics.itl.snapshot(),
                "tpot": metrics.tpot.snapshot(),
                "e2e": metrics.e2e.snapshot(),
            },
        }

    @staticmethod
    def _render_gauge(families: list, snapshot: dict, name: str, help_text: str, key: str) -> None:
        metric = GaugeMetricFamily(f"pypto:{name}", help_text, labels=["model_name", "engine"])
        for replica in snapshot["replicas"]:
            value = replica["gauges"][key]
            metric.add_metric([snapshot["model_name"], str(replica["engine"])],
                              value if value is not None else float("nan"))
        families.append(metric)

    @staticmethod
    def _render_counter(families: list, snapshot: dict, name: str, help_text: str, key: str) -> None:
        metric = CounterMetricFamily(f"pypto:{name}", help_text, labels=["model_name", "engine"])
        for replica in snapshot["replicas"]:
            metric.add_metric([snapshot["model_name"], str(replica["engine"])], replica["counters"][key])
        families.append(metric)

    @staticmethod
    def _render_finish_reasons(families: list, snapshot: dict) -> None:
        metric = CounterMetricFamily("pypto:request_success", "Count of terminated requests.",
                                     labels=["model_name", "engine", "finished_reason"])
        for replica in snapshot["replicas"]:
            for reason, count in replica["finish_reasons"].items():
                metric.add_metric([snapshot["model_name"], str(replica["engine"]), reason], count)
        families.append(metric)

    @staticmethod
    def _render_histogram(families: list, snapshot: dict, name: str, help_text: str, key: str) -> None:
        metric = HistogramMetricFamily(f"pypto:{name}", help_text, labels=["model_name", "engine"])
        for replica in snapshot["replicas"]:
            histogram = replica["histograms"][key]
            buckets = [(str(float(bucket["le"])), bucket["count"]) for bucket in histogram["buckets"]]
            buckets.append(("+Inf", histogram["count"]))
            metric.add_metric([snapshot["model_name"], str(replica["engine"])], buckets, histogram["sum"])
        families.append(metric)
