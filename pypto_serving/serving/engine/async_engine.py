# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import functools
import gc
import logging
import os
import queue
import re
import sys
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import msgspec

from pypto_serving.config.parallel import ParallelConfig
from pypto_serving.config.types import GenerateConfig, GenerateResult, RuntimeConfig
from pypto_serving.observability import InMemoryStatLogger, IterationStats, SchedulerStats
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.engine.detokenizer import (
    DetokBatchResult,
    DetokRegistration,
    DetokStepBatch,
    DetokTokenItem,
    DetokenizerClient,
    DetokenizerEngine,
)
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.reasoning import (
    OutputParserSpec, ParsedToolCall, ToolCallDelta,
)
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities, sampling_capabilities
from pypto_serving.serving.utils.env import (
    worker_init_timeout_seconds,
    worker_step_timeout_seconds,
)
from pypto_serving.serving.sched.scheduler import (
    Request,
    RequestStatus,
    Scheduler,
    SchedulerConfig,
    SchedulerOutput,
)
from pypto_serving.serving.server.ipc import (
    PLACEHOLDER_TOKEN,
    WORKER_INIT_FAILED,
    DecodeRequest,
    NewRequestData,
    ControlCommand,
    MAX_CONTROL_PAYLOAD_BYTES,
    PrefillRequest,
    ProfileCommand,
    ReleaseResult,
    ShutdownCommand,
    StepCommand,
    decode_profile_result,
    decode_control_result,
    decode_result,
    encode_command,
)
from pypto_serving.serving.server.serving_worker import spawn_worker
from pypto_serving.tools.profile import (
    ProfileConfig,
    create_profile_config,
    profile_instant,
    profile_span,
)

logger = logging.getLogger(__name__)

# How long to wait at each stage of reaping a worker, after the cooperative
# shutdown command has had its turn. A worker inside a device call cannot be
# interrupted, so each stage escalates once instead of repeating a signal that
# has already been delivered.
WORKER_TERM_GRACE_SECONDS = 10.0
WORKER_KILL_GRACE_SECONDS = 5.0
WORKER_SHUTDOWN_TIMEOUT_SECONDS = 90.0
# How long to give the engine loop to notice it is stopping before the worker is
# reaped without it. Clearing _running does not interrupt a pending read, and the
# loop usually sits in a worker read governed by SERVING_WORKER_STEP_TIMEOUT --
# twenty minutes by default -- so waiting it out would put the whole bounded
# sequence behind an unbounded wait. Stopping the worker is what ends that read.
LOOP_DRAIN_GRACE_SECONDS = 5.0

# Isolate heavy prompt tokenization / chat-template rendering onto a small
# dedicated pool so bursts of 128K-1M requests cannot saturate Python's default
# executor and starve ReplicaEngineCore's blocking _output_queue.get() reads.
_TOKENIZE_POOL_MAX_WORKERS = 4
_TOKENIZE_EXECUTOR: ThreadPoolExecutor | None = None
_TOKENIZE_EXECUTOR_LOCK = threading.Lock()
_PARALLEL_ENCODE_MIN_CHARS = 16384
def _build_parallel_encode_plan(tokenizer):
    """Build a self-verified, bit-exact special-token split plan for fast Rust tokenizers.

    Fast HuggingFace tokenizers (Rust ``tokenizers``) execute single-string ``encode`` on
    one thread, which takes 150-1300 ms on 80K-500K multi-turn prompts. Splitting a
    rendered prompt on verified special-token boundaries and calling ``encode_batch``
    leverages Rayon multi-threading (10-15x faster) while guaranteeing bit-exact token IDs.
    Supports both raw HuggingFace fast tokenizers and ``TransformersTokenizerAdapter``.
    """
    inner = tokenizer
    if not getattr(inner, "is_fast", False):
        wrapped = getattr(tokenizer, "tokenizer", None)
        if wrapped is not None and getattr(wrapped, "is_fast", False):
            inner = wrapped
        else:
            return None
    backend = getattr(inner, "_tokenizer", None)
    if (
        backend is None
        or not hasattr(backend, "encode_batch")
        or not hasattr(backend, "get_added_tokens_decoder")
        or getattr(backend, "padding", None) is not None
        or getattr(backend, "truncation", None) is not None
    ):
        return None
    try:
        probe_a_def = list(tokenizer.encode("alpha"))
        probe_a_raw = list(inner.encode("alpha", add_special_tokens=False))
        if not probe_a_raw:
            return None
        prefix_len = None
        for idx in range(len(probe_a_def) - len(probe_a_raw) + 1):
            if probe_a_def[idx:idx + len(probe_a_raw)] == probe_a_raw:
                prefix_len = idx
                break
        if prefix_len is None:
            return None
        prefix = tuple(probe_a_def[:prefix_len])
        suffix = tuple(probe_a_def[prefix_len + len(probe_a_raw):])
        probe_b_raw = list(inner.encode(" beta", add_special_tokens=False))
        if list(tokenizer.encode(" beta")) != [*prefix, *probe_b_raw, *suffix]:
            return None
        if prefix:
            # Reject tokenizers with conditional BOS deduplication so prepending ``prefix``
            # can never duplicate a leading BOS token in rendered chat prompts.
            bos_str = getattr(inner, "bos_token", None)
            if isinstance(bos_str, str) and bos_str:
                bos_tid = inner.convert_tokens_to_ids(bos_str)
                if (
                    isinstance(bos_tid, int)
                    and bos_tid >= 0
                    and list(tokenizer.encode(f"{bos_str}alpha")) != [*prefix, bos_tid, *probe_a_raw, *suffix]
                ):
                    return None
        added = backend.get_added_tokens_decoder()
        verified: list[tuple[str, int]] = []
        seen: set[str] = set()
        for token_str in getattr(inner, "all_special_tokens", ()):
            if not isinstance(token_str, str) or not token_str or token_str in seen:
                continue
            tid = inner.convert_tokens_to_ids(token_str)
            if not isinstance(tid, int) or tid < 0:
                continue
            added_tok = added.get(tid)
            if (
                added_tok is None
                or not added_tok.special
                or added_tok.lstrip
                or added_tok.rstrip
                or added_tok.single_word
                or added_tok.normalized
            ):
                continue
            sample = f"alpha{token_str}beta{token_str} gamma"
            expected = (
                list(inner.encode("alpha", add_special_tokens=False))
                + [tid]
                + list(inner.encode("beta", add_special_tokens=False))
                + [tid]
                + list(inner.encode(" gamma", add_special_tokens=False))
            )
            if list(inner.encode(sample, add_special_tokens=False)) != expected:
                continue
            if list(tokenizer.encode(f"{token_str}alpha")) != [*prefix, tid, *probe_a_raw, *suffix]:
                continue
            seen.add(token_str)
            verified.append((token_str, tid))
    except Exception:
        return None
    if not verified:
        return None
    unverified_added = {
        content
        for tok in added.values()
        for content in (getattr(tok, "content", None),)
        if isinstance(content, str) and content and content not in seen
    }
    if unverified_added:
        verified = [
            (tok_s, tid)
            for tok_s, tid in verified
            if not any(tok_s in other for other in unverified_added)
        ]
    if not verified:
        return None
    verified.sort(key=lambda item: len(item[0]), reverse=True)
    pattern = re.compile("(" + "|".join(re.escape(tok_s) for tok_s, _ in verified) + ")")
    return (backend, pattern, dict(verified), prefix, suffix)


def _encode_prompt_with_plan(tokenizer, prompt: str, plan) -> list[int]:
    """Encode ``prompt`` via parallel ``encode_batch`` when beneficial, else fallback."""
    if plan is None or len(prompt) < _PARALLEL_ENCODE_MIN_CHARS:
        return list(tokenizer.encode(prompt))
    backend, pattern, special_map, prefix, suffix = plan
    parts = [part for part in pattern.split(prompt) if part]
    text_parts = [part for part in parts if part not in special_map]
    if len(text_parts) < 2:
        return list(tokenizer.encode(prompt))
    encodings = backend.encode_batch(text_parts, add_special_tokens=False)
    enc_iter = iter(encodings)
    out: list[int] = list(prefix)
    for part in parts:
        sid = special_map.get(part)
        if sid is not None:
            out.append(sid)
        else:
            out.extend(next(enc_iter).ids)
    if suffix:
        out.extend(suffix)
    return out
_LIBC_MALLOC_TRIM = None
_LIBC_MALLOC_TRIM_PROBED = False


def _trim_glibc_heap() -> bool:
    """Release free glibc multi-thread arena pages back to the OS on Linux."""
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_PROBED
    if not _LIBC_MALLOC_TRIM_PROBED:
        _LIBC_MALLOC_TRIM_PROBED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            trim_fn = getattr(libc, "malloc_trim", None)
            if trim_fn is not None:
                trim_fn.argtypes = [ctypes.c_size_t]
                trim_fn.restype = ctypes.c_int
                _LIBC_MALLOC_TRIM = trim_fn
        except OSError:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is None:
        return False
    try:
        return bool(_LIBC_MALLOC_TRIM(0))
    except Exception:
        return False


def _get_tokenize_executor() -> ThreadPoolExecutor:
    global _TOKENIZE_EXECUTOR
    executor = _TOKENIZE_EXECUTOR
    if executor is None:
        with _TOKENIZE_EXECUTOR_LOCK:
            executor = _TOKENIZE_EXECUTOR
            if executor is None:
                executor = ThreadPoolExecutor(
                    max_workers=_TOKENIZE_POOL_MAX_WORKERS,
                    thread_name_prefix="pypto-tokenize",
                )
                _TOKENIZE_EXECUTOR = executor
    return executor


async def run_in_tokenize_pool(func: Callable, /, *args, **kwargs):
    """Run CPU-heavy prompt formatting/tokenization on a bounded dedicated pool."""
    loop = asyncio.get_running_loop()
    call = functools.partial(func, *args, **kwargs) if (args or kwargs) else func
    return await loop.run_in_executor(_get_tokenize_executor(), call)


@dataclass
class EngineConfig:
    # Model
    model_id: str = ""
    model_dir: str = ""

    # Device / executor
    platform: str = "a2a3"
    device_id: int = 0
    device_ids: tuple[int, ...] = ()
    parallel_config: ParallelConfig | None = None
    dp_rank: int = 0
    executor_cls: str = "PyptoQwen14BExecutor"
    executor_kwargs: dict = field(default_factory=dict)

    # Runtime
    runtime_config: RuntimeConfig | None = None
    profile_config: ProfileConfig = field(
        default_factory=lambda: create_profile_config(enabled=False)
    )

    # Scheduler / serving
    max_num_running_reqs: int = 32
    max_num_scheduled_tokens: int = 4096
    long_prefill_token_threshold: int = 2048
    engine_loop_interval: float = 0.001
    default_temperature: float = 0.0
    default_chat_max_new_tokens: int | None = None

    # Feature flags
    enable_prefix_cache: bool = True
    enable_dplb: bool = False
    enable_chunk_prefill: bool = True
    # Async (pipelined) scheduling. None = auto (on). Speculative/MTP decoders
    # are supported: the scheduler optimistically reserves the upper bound of
    # tokens per step and subtracts the shortfall once the worker replies.
    async_scheduling: bool | None = None

    def resolve_dplb(self) -> bool:
        """Keep existing count balancing unless KV-aware admission is requested."""
        return self.enable_dplb

    def resolve_async_scheduling(self) -> bool:
        """Resolve the async-scheduling flag (default on for all executors)."""
        if self.async_scheduling is not None:
            return self.async_scheduling
        return True

    def resolve_min_tokens(self, min_tokens: int) -> int:
        """Return the minimum length supported by the selected decode path."""
        return min_tokens if self.sampling_capabilities().honor_min_tokens else 0

    def sampling_capabilities(self) -> SamplingCapabilities:
        return sampling_capabilities(
            self.executor_cls, self.resolve_runtime_config().num_speculative_tokens
        )

    def resolve_runtime_config(self) -> RuntimeConfig:
        """Return runtime settings with executor requirements resolved."""
        runtime = self.runtime_config or RuntimeConfig()
        if runtime.chip_runtime == "host_build_graph" and self.executor_cls not in {
            "PyptoQwen14BExecutor", "PyptoDeepSeekV41Executor", "PyptoDeepSeekV4DSparkExecutor",
        }:
            raise ValueError(f"HBG is unsupported by executor {self.executor_cls}")
        is_deepseek_v4 = self.executor_cls == "PyptoDeepSeekV4Executor"
        is_deepseek_v41 = self.executor_cls in (
            "PyptoDeepSeekV41Executor", "PyptoDeepSeekV41A3Executor",
        )
        homogeneous_prefill_decode = (
            runtime.requires_homogeneous_prefill_decode or is_deepseek_v4 or is_deepseek_v41
        )
        retention_interval = runtime.prefix_cache_retention_interval if self.enable_prefix_cache else 0
        max_num_batched_tokens = runtime.max_num_batched_tokens
        max_num_batched_tokens_per_partition = runtime.max_num_batched_tokens_per_partition
        max_prefill_tokens_per_request = runtime.max_prefill_tokens_per_request
        if is_deepseek_v41:
            # Matches deepseek_v41 (8192) / deepseek_v41_a3 w8a8 (8192) without importing torch.
            v41_capacity = 8192
            partitions = (
                runtime.kv_cache_groups[0].num_partitions
                if runtime.kv_cache_groups else 1
            )
            per_partition = (
                max_num_batched_tokens_per_partition
                if max_num_batched_tokens_per_partition is not None
                else min(max_num_batched_tokens, v41_capacity)
            )
            max_num_batched_tokens_per_partition = min(per_partition, v41_capacity)
            max_num_batched_tokens = min(
                max_num_batched_tokens,
                max_num_batched_tokens_per_partition * partitions,
            )
            max_prefill_tokens_per_request = min(
                max_prefill_tokens_per_request or max_num_batched_tokens_per_partition,
                max_num_batched_tokens_per_partition,
            )
        if (runtime.requires_homogeneous_prefill_decode == homogeneous_prefill_decode
                and runtime.prefix_cache_retention_interval == retention_interval
                and runtime.max_num_batched_tokens == max_num_batched_tokens
                and runtime.max_num_batched_tokens_per_partition == max_num_batched_tokens_per_partition
                and runtime.max_prefill_tokens_per_request == max_prefill_tokens_per_request):
            return runtime
        return replace(
            runtime,
            requires_homogeneous_prefill_decode=homogeneous_prefill_decode,
            prefix_cache_retention_interval=retention_interval,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_batched_tokens_per_partition=max_num_batched_tokens_per_partition,
            max_prefill_tokens_per_request=max_prefill_tokens_per_request,
        )

    def worker_device_ids(self) -> tuple[int, ...]:
        """Return the device ids this engine worker should own."""
        if self.parallel_config is not None:
            groups = self.parallel_config.replica_device_groups
            if len(groups) == 1:
                return groups[0]
            if 0 <= self.dp_rank < len(groups):
                return groups[self.dp_rank]
            raise ValueError(
                f"dp_rank {self.dp_rank} is outside configured replica groups: "
                f"{len(groups)}"
            )
        if self.device_ids:
            return tuple(int(device) for device in self.device_ids)
        return (int(self.device_id),)


@dataclass
class _RequestContext:
    request: Request
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    # The public terminal output is held until the worker has acknowledged the
    # FIFO release command.  In async mode a speculative step may already be in
    # flight when the request reaches its token limit; publishing completion
    # before that step drains leaves request-local K7 state visible to metrics.
    worker_release_done: asyncio.Event = field(default_factory=asyncio.Event)
    worker_release_step: int | None = None
    # Optional receipt for externally reserved state. Unlike release_done,
    # only an actual worker ACK sets it, never an initial terminal token.
    worker_release_ack: asyncio.Event | None = None
    # The terminal output is queued, but its worker release may still be in
    # flight. Cancellation must not schedule a second release in that window.
    terminal_output_queued: bool = False
    # When False (non-streaming), intermediate TokenOutputs are suppressed and
    # only the final one is enqueued — one queue push / one HTTP wake-up per
    # request instead of one per token. Stop-string detection still runs every
    # step; only publishing is deferred (cf. vLLM's FINAL_ONLY output kind).
    stream: bool = True
    output_parser: object | None = None
    output_parser_spec: OutputParserSpec | None = None
    use_external_detokenizer: bool = True
    detok_synced_tokens: int = 0
    detok_generation: int = 0


@dataclass
class TokenOutput:
    token_id: int | None = None
    text: str = ""
    reasoning: str = ""
    text_delta: str = ""
    reasoning_delta: str = ""
    finished: bool = False
    finish_reason: str = ""
    # Authoritative token counts from the engine, so the HTTP layer can report
    # OpenAI-style usage without re-tokenizing the prompt or counting deltas.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Populated on the final output only. Keeping intermediate streaming
    # outputs empty avoids copying the complete token history once per step,
    # while offline callers can still build a structured GenerateResult.
    token_ids: tuple[int, ...] = ()
    tool_call_deltas: tuple[ToolCallDelta, ...] = ()
    tool_calls: tuple[ParsedToolCall, ...] = ()


class ReplicaEngineCore:
    """Engine core for one serving replica.

    A core owns all mutable serving state for one replica: one scheduler, one
    KV cache manager, one worker process, one executor/model runtime, and one
    tensor-parallel device group. Requests assigned to this core are scheduled
    only against this core's local KV cache and worker state.
    """

    def __init__(
        self,
        config: EngineConfig,
        tokenizer,
        *,
        scheduler_factory=Scheduler,
        worker_factory=spawn_worker,
    ) -> None:
        self._worker_factory = worker_factory
        runtime = config.resolve_runtime_config()
        self.config = replace(config, runtime_config=runtime)
        self.tokenizer = tokenizer
        block_size = runtime.page_size
        self._runtime = runtime
        # Block metadata is initialised lazily after the worker reports the
        # actual device-side KV cache page count (computed from remaining
        # NPU memory after model weight upload).
        self.kv_cache_manager = KvCacheManager(
            num_blocks=None,
            block_size=block_size,
            enable_prefix_cache=self.config.enable_prefix_cache,
            enable_dplb=self.config.resolve_dplb(),
        )
        self._cache_tiering = None
        if runtime.kv_offload_bytes < 0:
            raise ValueError("DDR offload capacity must not be negative")
        if runtime.kv_ssd_bytes < 0 or bool(runtime.kv_ssd_bytes) != bool(runtime.kv_ssd_path):
            raise ValueError("SSD offload requires a positive capacity and an SSD path together")
        if runtime.kv_ssd_bytes and (
            self.config.platform != "a5" or self.config.executor_cls != "PyptoDeepSeekV41Executor"
            or not self.config.enable_prefix_cache or not runtime.kv_offload_bytes
        ):
            raise ValueError("SSD offload requires A5 V4.1 with DDR offload and prefix caching")
        if runtime.kv_offload_bytes:
            from pypto_serving.serving.memory.tiering.integration import Session
            self._cache_tiering = Session(self)
            self.config = self._cache_tiering.configure(self.config)
        self._async_scheduling = self.config.resolve_async_scheduling()
        max_num_scheduled_tokens = self.config.max_num_scheduled_tokens
        if self.config.executor_cls in ("PyptoDeepSeekV41Executor", "PyptoDeepSeekV41A3Executor"):
            max_num_scheduled_tokens = min(max_num_scheduled_tokens, runtime.max_num_batched_tokens)
        scheduler_config = SchedulerConfig(
            max_num_running_reqs=self.config.max_num_running_reqs,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            max_num_scheduled_tokens_per_partition=runtime.max_num_batched_tokens_per_partition,
            max_decode_requests_per_partition=runtime.max_decode_requests_per_partition,
            decode_scheduling_policy=runtime.decode_scheduling_policy,
            long_prefill_token_threshold=self.config.long_prefill_token_threshold,
            max_prefill_tokens_per_request=runtime.max_prefill_tokens_per_request,
            prefill_chunk_alignment=runtime.prefill_chunk_alignment,
            prefill_chunk_size_choices=runtime.prefill_chunk_size_choices,
            preserve_prefill_chunks=runtime.preserve_prefill_chunks,
            max_seq_len=runtime.max_seq_len,
            enable_prefix_cache=self.config.enable_prefix_cache,
            enable_chunk_prefill=self.config.enable_chunk_prefill,
            num_speculative_tokens=runtime.num_speculative_tokens,
            supports_stochastic_speculation=self.config.sampling_capabilities().supports_stochastic_speculation,
            supports_chunked_prefill_with_speculation=(
                runtime.supports_chunked_prefill_with_speculation
            ),
            speculative_prefix_cache_replay_tokens=runtime.speculative_prefix_cache_replay_tokens,
            prefix_cache_replay_before_hit=runtime.prefix_cache_replay_before_hit,
            prefix_cache_retention_interval=runtime.prefix_cache_retention_interval,
            requires_homogeneous_prefill_decode=(
                runtime.requires_homogeneous_prefill_decode
            ),
            async_scheduling=self._async_scheduling,
        )
        # Validate before worker startup, while the manager's pools are still lazy.
        scheduler_config.validate_cache_groups(runtime.kv_cache_groups)
        self.scheduler = scheduler_factory(config=scheduler_config, kv_cache_manager=self.kv_cache_manager)

        self._request_contexts: dict[str, _RequestContext] = {}
        self._running = False
        self._executor_fatal_error: str | None = None
        self._worker_cleanup_fatal = False
        self._loop_task: asyncio.Task | None = None
        self._request_counter = 0
        self._pending_free_ids: list[str] = []

        self._worker_process = None
        self._input_queue = None
        self._output_queue = None
        self._profile_output_queue = None
        # Sticky: set once a worker has outlived every signal. The handle is
        # dropped at that point, so without it the next stop sees no process and
        # reports a clean one.
        self._worker_stranded = False
        self._profile_lock = asyncio.Lock()
        self._control_counter = 0
        # Tracks which request_ids the worker has already received via
        # NewRequestData — prompt tokens are sent only when an executor needs
        # prefix-cache replay tokens.
        self._worker_known_req_ids: set[str] = set()
        self._worker_requires_prefill_prefix_tokens = False
        self._worker_sent_pages: dict[str, dict[str, list[int]]] = {}
        # Async (pipelined) scheduling: in-flight steps dispatched to the worker
        # but whose results have not yet been applied. Depth 2 keeps one step
        # executing on the device while the next is scheduled. Each entry is the
        # SchedulerOutput awaiting its StepResult. Sync mode leaves this empty.
        self._batch_queue: deque[tuple[int, SchedulerOutput]] = deque()
        # Request ids released by each queued worker step.  A successful reply
        # is the acknowledgement that the FIFO worker applied the release
        # before executing that step.
        self._worker_free_ids_by_step: dict[int, tuple[str, ...]] = {}
        # Requests admitted with an existing cache may need one step to seed
        # model-local recurrent state. Apply that result before pipelining.
        self._initialization_steps: set[int] = set()
        self._max_in_flight = 2 if self._async_scheduling else 1
        self._step_counter = 0
        # step_ids of dispatched steps whose worker StepResult has NOT yet been
        # consumed off _output_queue but whose batch was discarded (error/timeout
        # dropped the pipeline). The worker is FIFO and emits exactly one result
        # per command, so these results are still in transit and must be drained
        # and ignored before the next live result is applied — otherwise a stale
        # result would be misapplied to a later batch.
        self._discard_result_step_ids: set[int] = set()
        # Deferred output publishing for async mode: detokenization, parsing,
        # and queue delivery for step N run right after step N+2 is dispatched
        # to the worker, hiding host text processing behind NPU execution.
        self._deferred_publish: tuple[list, set[str], IterationStats | None] | None = None
        # Deferred prefilled first-token outputs aligned with the immediately
        # preceding in-flight decode step for TTST / detok IPC coalescing.
        self._pending_prefilled_first_outputs: dict[str, Any] = {}
        self._aligned_first_outputs_by_step: dict[int, list[Any]] = {}
        # Optional dedicated detokenizer child process for async scheduling:
        # moves detokenization and reasoning/tool-call parsing off the main
        # asyncio process GIL so mp.Queue's feeder thread flushes commands
        # immediately without blocking on pipe backpressure.
        self._detokenizer: DetokenizerClient | None = None
        self._detok_task: asyncio.Task | None = None
        self._detok_registered_req_ids: set[str] = set()
        self._detok_pending_releases: list[str] = []
        self._completed_since_heap_trim = 0
        self._last_heap_trim_monotonic = time.monotonic()
        self._detok_pending_batches: int = 0
        # In-process fallback / sync / PD detokenizer sharing the exact same
        # DetokenizerEngine implementation as the child process.
        self._local_detokenizer: DetokenizerEngine | None = None
        self._local_detok_registered_req_ids: set[str] = set()
        # Worker timeouts are env-driven and process-level; resolve once at
        # construction rather than re-reading os.environ every pipelined step.
        self._init_timeout = worker_init_timeout_seconds()
        self._step_timeout = worker_step_timeout_seconds()
        self._stat_logger: InMemoryStatLogger | None = None
        self._engine_index = int(config.dp_rank)

    def set_stat_logger(
        self,
        stat_logger: InMemoryStatLogger,
        engine_index: int,
    ) -> None:
        """Attach the API-process metrics publisher for this replica."""
        self._stat_logger = stat_logger
        self._engine_index = engine_index

    def _record_scheduler_stats(self, output: SchedulerOutput | None = None) -> None:
        stat_logger = getattr(self, "_stat_logger", None)
        if stat_logger is not None:
            stat_logger.record_scheduler(
                getattr(self, "_engine_index", 0),
                SchedulerStats(
                    num_running_reqs=len(self.scheduler.running),
                    num_waiting_reqs=self.scheduler.num_waiting_reqs,
                    kv_cache_usage=self.kv_cache_manager.usage,
                    prefix_cache_queries=output.prefix_cache_queries if output else 0,
                    prefix_cache_query_tokens=output.prefix_cache_query_tokens if output else 0,
                    prefix_cache_hits=output.prefix_cache_hits if output else 0,
                    num_preemptions=len(output.preempted_requests) if output else 0,
                ),
            )

    async def start(self) -> None:
        """Start worker process and engine loop."""
        with profile_span("AsyncLLMEngine.start", cat="serving"):
            worker_options = ({"on_starting": self._cache_tiering.worker_starting}
                              if self._cache_tiering is not None else {})
            (
                process,
                input_q,
                output_q,
                profile_output_q,
                ready_event,
                cache_capacity,
            ) = self._worker_factory(self.config, **worker_options)
            self._worker_process = process
            self._input_queue = input_q
            self._output_queue = output_q
            self._profile_output_queue = profile_output_q

            detok_client: DetokenizerClient | None = None
            if (
                self._async_scheduling
                and self.config.model_dir
                and Path(self.config.model_dir).is_dir()
            ):
                try:
                    detok_client = DetokenizerClient(self.config.model_dir)
                except Exception:
                    logger.warning(
                        "Failed to start detokenizer child process; using in-process publishing",
                        exc_info=True,
                    )
                    detok_client = None

            logger.info("Waiting for worker to initialize model...")
            try:
                ready = await asyncio.to_thread(ready_event.wait, timeout=self._init_timeout)
                if not ready:
                    raise RuntimeError(
                        f"Worker failed to initialize within {self._init_timeout:g}s timeout; "
                        "set PYPTO_WORKER_INIT_TIMEOUT to allow more time for large checkpoints"
                    )
                if cache_capacity[0] == WORKER_INIT_FAILED:
                    try:
                        reason = await asyncio.to_thread(output_q.get, timeout=5)
                    except (queue.Empty, EOFError, OSError):
                        reason = "check the worker log for the startup error"
                    raise RuntimeError(f"Worker failed to initialize: {reason}")
                logger.info("Worker ready")

                # Synchronise block metadata with the actual device-side KV cache
                # size. Grouped runners report the first group's rank-local block
                # count; generic runners report their single-pool page count.
                reported_num_blocks = cache_capacity[0]
                group_sizes = {group.name: cache_capacity[index]
                               for index, group in enumerate(self._runtime.kv_cache_groups, 1)}
                async_cap_index = 1 + len(self._runtime.kv_cache_groups)
                if (
                    self._async_scheduling
                    and self._runtime.num_speculative_tokens > 0
                    and len(cache_capacity) > async_cap_index
                    and not cache_capacity[async_cap_index]
                ):
                    logger.info(
                        "Speculative executor does not support async decode prepare; "
                        "disabling async scheduling"
                    )
                    self._async_scheduling = False
                    self._max_in_flight = 1
                    self.scheduler.config.async_scheduling = False
                prefix_cap_index = 2 + len(self._runtime.kv_cache_groups)
                if len(cache_capacity) > prefix_cap_index:
                    self._worker_requires_prefill_prefix_tokens = bool(cache_capacity[prefix_cap_index])
                self.kv_cache_manager.initialize(
                    self._runtime,
                    num_blocks=reported_num_blocks,
                    group_num_blocks=group_sizes if any(group_sizes.values()) else None,
                )
                if self.kv_cache_manager.has_groups:
                    logger.info(
                        "Grouped KV cache pools initialised: %s",
                        ", ".join(
                            f"{name}={self.kv_cache_manager.group_num_blocks(name)}"
                            for name in self.kv_cache_manager.group_names
                        ),
                    )
                else:
                    logger.info(
                        "KV cache block pool initialised: num_blocks=%d, block_size=%d",
                        reported_num_blocks,
                        self._runtime.page_size,
                    )
            except BaseException:
                if detok_client is not None:
                    await asyncio.to_thread(detok_client.close)
                await asyncio.to_thread(self._shutdown_worker, timeout=5)
                raise

        if detok_client is not None:
            if self._async_scheduling:
                try:
                    await asyncio.to_thread(detok_client.wait_ready, timeout=60.0)
                    self._detok_external_broken = False
                    self._detokenizer = detok_client
                    logger.info("Detokenizer child process ready")
                except Exception:
                    logger.warning(
                        "Detokenizer child process failed to initialize; using in-process publishing",
                        exc_info=True,
                    )
                    await asyncio.to_thread(detok_client.close)
                except BaseException:
                    await asyncio.to_thread(detok_client.close)
                    raise
            else:
                await asyncio.to_thread(detok_client.close)

        if self._cache_tiering is not None:
            await self._cache_tiering.start()
        if not getattr(self, "_defer_startup_gc_freeze", False):
            self._freeze_startup_gc()

        self._running = True
        self._loop_task = asyncio.create_task(self._engine_loop())
        if self._detokenizer is not None:
            self._detok_task = asyncio.create_task(self._detok_delivery_loop())
        logger.info("ReplicaEngineCore started")

    def is_ready(self) -> bool:
        """Report whether this replica can still serve requests.

        Covers the two silent deaths a route-liveness check misses: a worker
        process that exited (the engine would keep blocking on its output queue
        until SERVING_WORKER_STEP_TIMEOUT, 1200s by default), and an engine loop
        that raised with its exception never retrieved — which leaves _running
        True while nothing is ever scheduled again.
        """
        detok = getattr(self, "_detokenizer", None)
        detok_task = getattr(self, "_detok_task", None)
        detok_ok = detok is None or (
            detok.is_alive() and detok_task is not None and not detok_task.done()
        )
        return (
            self._running
            and getattr(self, "_executor_fatal_error", None) is None
            and self._loop_task is not None
            and not self._loop_task.done()
            and self._worker_process is not None
            and self._worker_process.is_alive()
            and detok_ok
        )

    async def retire_cache_tiering(self, *, stop_detokenizer: bool = False) -> None:
        """Drain local cache copies without stopping the model or its other owners."""
        self._running = False
        await self._drain_loop_task()
        if stop_detokenizer:
            await self._shutdown_detokenizer()
        if self._cache_tiering is not None:
            await self._cache_tiering.close()
            self._cache_tiering = None

    async def stop(self) -> bool:
        """Stop engine loop and worker process.

        False means the worker outlived every signal, so its devices are still
        held and the caller must not report a clean stop.
        """
        try:
            await self.retire_cache_tiering(stop_detokenizer=True)
        except BaseException:
            try:
                await asyncio.to_thread(self._shutdown_worker, timeout=WORKER_SHUTDOWN_TIMEOUT_SECONDS)
            except Exception:
                logger.exception("Worker shutdown failed after DDR close failed; mappings remain retained")
            raise
        reaped = await asyncio.to_thread(
            self._shutdown_worker, timeout=WORKER_SHUTDOWN_TIMEOUT_SECONDS,
        )
        self._unfreeze_startup_gc()
        if reaped:
            logger.info("ReplicaEngineCore stopped")
        return reaped

    async def start_profile(self) -> None:
        """Start SA profiling in this replica's worker."""
        await self._set_profile_active(True)

    def can_reset_prefix_cache(self) -> bool:
        """Return whether this replica core is idle and safe for prefix cache reset."""
        return (
            self.is_ready()
            and not self.scheduler.running
            and not self.scheduler.waiting
            and not self._batch_queue
            and not self._request_contexts
            and not getattr(self, "_pending_free_ids", None)
            and not getattr(self, "_worker_free_ids_by_step", None)
            and getattr(self, "_deferred_publish", None) is None
            and getattr(self, "_detok_pending_batches", 0) == 0
            and self.kv_cache_manager.can_reset_prefix_cache()
        )

    def _freeze_startup_gc(self) -> bool:
        """Freeze long-lived KV block pools to prevent cyclic GC STW pauses.

        Grouped 1M-context deployments pre-allocate millions of doubly-linked
        ``KVCacheBlock`` objects. On CPython < 3.14, default cyclic GC scans
        traverse those permanent objects while holding the GIL (400-500 ms per
        pause under high concurrency). Freezing startup objects moves them to
        the permanent generation, matching vLLM's EngineCore pattern.
        """
        raw = os.environ.get("PYPTO_SERVING_GC_FREEZE", "1").strip().lower()
        if raw in ("0", "false", "off", "no"):
            return False
        if not gc.isenabled() or sys.version_info >= (3, 14):
            return False
        kv = self.kv_cache_manager
        if kv.has_groups:
            total_blocks = sum(len(pool.blocks) for pool in kv._group_pools.values())
        else:
            total_blocks = len(kv.blocks)
        if total_blocks < 10_000:
            return False
        thresholds = gc.get_threshold()
        if getattr(self, "_gc_saved_thresholds", None) is None:
            self._gc_saved_thresholds = thresholds
        gc.collect()
        gc.freeze()
        if thresholds[0] and thresholds[1] and thresholds[2]:
            new_gen0 = max(thresholds[0], 50_000)
            new_gen1 = max(thresholds[1], 50)
            new_gen2 = max(thresholds[2], 50)
            gc.set_threshold(new_gen0, new_gen1, new_gen2)
        self._gc_frozen = True
        logger.info(
            "Froze startup KV cache objects for GC (blocks=%d, thresholds=%s)",
            total_blocks,
            gc.get_threshold(),
        )
        return True

    def _unfreeze_startup_gc(self) -> None:
        """Restore GC thresholds and unfreeze startup objects on shutdown."""
        if not getattr(self, "_gc_frozen", False):
            return
        self._gc_frozen = False
        saved = getattr(self, "_gc_saved_thresholds", None)
        self._gc_saved_thresholds = None
        if hasattr(gc, "unfreeze"):
            gc.unfreeze()
        if saved is not None:
            gc.set_threshold(*saved)

    def reset_prefix_cache(self) -> int | None:
        """Clear all prefix-cache hash entries when this replica core is idle."""
        if not self.is_ready():
            raise RuntimeError("Serving engine is not ready")
        if not self.can_reset_prefix_cache():
            return None
        cleared = self.kv_cache_manager.reset_prefix_cache()
        if cleared:
            gc.collect()
        return cleared

    async def stop_profile(self) -> None:
        """Flush and stop SA profiling in this replica's worker."""
        await self._set_profile_active(False)

    async def _set_profile_active(self, active: bool) -> None:
        """Send an ordered worker profile command and wait for its acknowledgement."""
        result = await self._call_worker_command(ProfileCommand(active=active), decode_profile_result)
        if result.error:
            raise RuntimeError(result.error)
        if result.active != active:
            raise RuntimeError(
                f"Worker profile state mismatch: requested active={active}, "
                f"received active={result.active}"
            )

    async def call_worker(self, operation: str, payload: bytes = b"") -> bytes:
        """Run an ordered owner/cache operation in the spawned worker process."""
        if not isinstance(operation, str) or not operation or len(operation) > 128:
            raise ValueError("worker operation must be a nonempty bounded string")
        if (
            not isinstance(payload, bytes)
            or len(payload) > MAX_CONTROL_PAYLOAD_BYTES
        ):
            raise ValueError(
                "worker payload must be bytes no larger than "
                f"{MAX_CONTROL_PAYLOAD_BYTES >> 20} MiB"
            )
        result = await self._call_worker_command(
            ControlCommand(command_id=0, operation=operation, payload=payload), decode_control_result,
        )
        if result.error:
            raise RuntimeError(result.error)
        return result.payload

    async def _call_worker_command(self, command, decode_reply):
        """Correlate the shared control/profile queue, including late replies."""
        async with self._profile_lock:
            input_queue = self._input_queue
            output_queue = self._profile_output_queue
            if input_queue is None or output_queue is None:
                raise RuntimeError("Serving worker is not running")
            self._control_counter += 1
            command_id = self._control_counter
            command.command_id = command_id
            input_queue.put(encode_command(command))

            def receive_reply():
                deadline = time.monotonic() + self._step_timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty
                    raw = output_queue.get(timeout=remaining)
                    reply_id = msgspec.msgpack.decode(raw)["command_id"]
                    if type(reply_id) is not int:
                        raise RuntimeError("Worker control response has an invalid command ID")
                    if reply_id < command_id:
                        continue
                    if reply_id != command_id:
                        raise RuntimeError("Worker control response ordering mismatch")
                    return decode_reply(raw)

            response = asyncio.create_task(asyncio.to_thread(receive_reply))
            try:
                return await asyncio.shield(response)
            except asyncio.CancelledError:
                # A cancelled to_thread waiter cannot stop queue.get(). Keep
                # ownership of the queue until it drains or reaches its deadline.
                while not response.done():
                    try:
                        await asyncio.shield(response)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not response.cancelled():
                    response.exception()
                raise
            except queue.Empty as exc:
                raise RuntimeError(
                    f"Worker {type(command).__name__} timed out ({self._step_timeout:g}s)"
                ) from exc

    def finish_prefilled_request(self, request_id):
        self.scheduler.finish_prefilled_request(request_id)
        self._schedule_worker_free(request_id)
        context = self._request_contexts.get(request_id)
        if context is not None:
            context.queue.put_nowait(TokenOutput(finished=True, finish_reason="FINISHED_PREFILL"))

    def generate_request_id(self) -> str:
        self._request_counter += 1
        return f"serving-req-{self._request_counter}"

    def pending_token_load(self) -> int:
        """Estimate unfinished work for routing new data-parallel requests."""
        load = 0
        for request in self.scheduler.requests.values():
            if request.status.is_finished:
                continue
            prompt_remaining = max(0, request.num_prefill_tokens - request.num_computed_tokens)
            generation_remaining = max(0, request.max_new_tokens - len(request.output_token_ids))
            load += prompt_remaining + generation_remaining
        return load

    async def add_request(
        self,
        request_id: str,
        prompt: str,
        config,
        *,
        on_queued: Callable[[], None] | None = None,
        prompt_token_ids: Sequence[int] | None = None,
        group_block_hashes: dict[str, list[bytes]] | None = None,
        output_parser_spec: OutputParserSpec | None = None,
        constraint_spec: ConstraintSpec | None = None,
    ) -> AsyncGenerator[TokenOutput, None]:
        """Add a request and yield token outputs as they are generated."""
        if getattr(self, "_executor_fatal_error", None) is not None:
            raise RuntimeError(self._executor_fatal_error)
        caps_fn = getattr(self.config, "sampling_capabilities", None)
        if callable(caps_fn):
            caps_fn().validate(config)
        with profile_span(
            "ReplicaEngineCore.add_request",
            cat="serving",
            args={"request_id": request_id, "max_new_tokens": config.max_new_tokens},
        ):
            request = Request(
                request_id=request_id,
                prompt_token_ids=prompt_token_ids,
                max_new_tokens=config.max_new_tokens,
                min_tokens=self.config.resolve_min_tokens(getattr(config, "min_tokens", 0)),
                arrival_time=time.time(),
                stop_strings=tuple(config.stop) if config.stop else (),
                eos_token_id=self.tokenizer.eos_token_id,
                eos_token_ids=getattr(self.tokenizer, "eos_token_ids", ()),
                ignore_eos=config.ignore_eos,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                seed=config.seed,
                constraint_spec=constraint_spec,
                group_block_hashes=group_block_hashes if group_block_hashes is not None else {},
            )

            if request_id in self._request_contexts:
                raise ValueError(f"request {request_id!r} is already active")
            ctx = _RequestContext(
                request=request,
                stream=getattr(config, "stream", True),
                output_parser_spec=output_parser_spec,
            )
            self._request_contexts[request_id] = ctx
            try:
                self.scheduler.add_request(request)
            except BaseException:
                self._request_contexts.pop(request_id, None)
                raise
            stat_logger = getattr(self, "_stat_logger", None)
            if stat_logger is not None:
                stat_logger.record_queued(getattr(self, "_engine_index", 0), request_id)
            logger.info(
                "request %s received: prompt=%d tokens, max_new_tokens=%d",
                request_id, len(prompt_token_ids), config.max_new_tokens,
            )
            if on_queued is not None:
                on_queued()
            profile_instant(
                "request.queued",
                cat="serving",
                args={"request_id": request_id, "prompt_tokens": len(prompt_token_ids)},
            )
        # Drop large prompt string and caller token-list reference before waiting on decode.
        prompt = ""
        prompt_token_ids = None
        group_block_hashes = None

        async with contextlib.aclosing(self._iterate_request_output(ctx)) as outputs:
            async for output in outputs:
                yield output

    async def _wait_worker_release(self, ctx):
        tiering = getattr(self, "_cache_tiering", None)
        try:
            await asyncio.wait_for(
                tiering.wait_worker_release(ctx.worker_release_done) if tiering is not None
                else ctx.worker_release_done.wait(),
                timeout=self._step_timeout,
            )
        except asyncio.TimeoutError as exc:
            raise RuntimeError(f"worker request release timed out ({self._step_timeout:g}s)") from exc

    async def _iterate_request_output(self, ctx):
        request = ctx.request
        request_id = request.request_id
        prompt_len = request.num_prompt_tokens
        finished_normally = False
        try:
            while True:
                queued = await ctx.queue.get()
                if isinstance(queued, BaseException):
                    self._request_contexts.pop(request_id, None)
                    raise queued
                output: TokenOutput = queued
                if output.finished:
                    try:
                        # PD can stream the final parsed delta while the worker drains.
                        # Keep cumulative text for plain completions and clear only
                        # deltas on the terminal frame so neither API repeats content.
                        if (ctx.stream and not ctx.worker_release_done.is_set()
                                and ctx.worker_release_ack is not None
                                and output.finish_reason in ("FINISHED_LENGTH", "FINISHED_EOS", "FINISHED_STOP")
                                and (output.text_delta or output.reasoning_delta or output.tool_call_deltas)):
                            yield replace(output, finished=False, finish_reason="", token_ids=(), tool_calls=())
                            output = replace(output, token_id=None, text_delta="", reasoning_delta="",
                                             tool_call_deltas=())
                    finally:
                        # A disconnect at the early yield must still observe the FIFO receipt.
                        await self._wait_worker_release(ctx)
                    finished_normally = True
                    self._request_contexts.pop(request_id, None)
                    self._completed_since_heap_trim = getattr(self, "_completed_since_heap_trim", 0) + 1
                    e2e = time.time() - request.arrival_time
                    n_out = len(request.output_token_ids)
                    logger.info(
                        "request %s finished: prompt=%d out=%d reason=%s e2e=%.2fs (%.1f tok/s)",
                        request_id, prompt_len, n_out, output.finish_reason,
                        e2e, (n_out / e2e) if e2e > 0 else 0.0,
                    )
                    yield output
                    break
                yield output
        finally:
            # Only cancellation/disconnect needs cleanup here. On normal
            # completion the request already finished in the scheduler and
            # _process_step_output already scheduled the worker free, so
            # re-scheduling would double-release: the id may have been drained
            # into a StepCommand before this finally runs, defeating a plain
            # membership check and freeing the same request on the worker twice.
            if not finished_normally and request_id in self._request_contexts:
                self._request_contexts.pop(request_id, None)
                self._discard_pending_prefilled_first(request_id)
                if not ctx.terminal_output_queued:
                    self._schedule_detok_release(request_id)
                    self.scheduler.abort_request(request_id)
                    stat_logger = getattr(self, "_stat_logger", None)
                    if stat_logger is not None:
                        stat_logger.finish_request(
                            getattr(self, "_engine_index", 0),
                            request_id,
                            "FINISHED_ABORTED",
                        )
                    # Aborted/cancelled ids must ride the next StepCommand's
                    # finished_request_ids, otherwise they leak in _req_cache /
                    # _worker_known_req_ids and pin device resources.
                    self._schedule_worker_free(request_id)

    async def abort_request(self, request_id: str) -> None:
        ctx = self._request_contexts.get(request_id)
        if ctx is None:
            # Already finished/cleaned up: nothing pinned to release, and the
            # scheduler no longer tracks it. Avoid scheduling a duplicate free.
            return
        if getattr(ctx, "terminal_output_queued", False):
            # The terminal consumer still needs the context to observe the
            # release acknowledgement. Its finally block handles disconnects.
            return
        # Keep the consumer's ACK binding until it observes the terminal output.
        ctx.terminal_output_queued = True
        self._schedule_detok_release(request_id)
        self.scheduler.abort_request(request_id)
        self._record_scheduler_stats()
        stat_logger = getattr(self, "_stat_logger", None)
        if stat_logger is not None:
            stat_logger.finish_request(
                getattr(self, "_engine_index", 0),
                request_id,
                "FINISHED_ABORTED",
            )
        await ctx.queue.put(
            TokenOutput(finished=True, finish_reason="FINISHED_ABORTED")
        )
        self._discard_pending_prefilled_first(request_id)
        # See note in add_request's finally block: schedule worker-side cleanup.
        self._schedule_worker_free(request_id)

    def _discard_pending_prefilled_first(self, request_id: str) -> None:
        pending_first = getattr(self, "_pending_prefilled_first_outputs", None)
        if pending_first is not None:
            pending_first.pop(request_id, None)

    @staticmethod
    def _align_prefilled_first_token_enabled() -> bool:
        raw = os.environ.get("PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN", "1").strip().lower()
        return raw not in ("0", "false", "no", "off")

    def _emit_prefilled_first_outputs(
        self,
        first_outputs: Sequence[Any],
        *,
        release_worker: bool = False,
    ) -> None:
        if not first_outputs:
            return
        detok = self._detok_external_ready()
        if detok is not None:
            pre_freed = {
                out.request_id for out in first_outputs if getattr(out, "finished", False)
            }
            pending_releases = getattr(self, "_detok_pending_releases", None)
            released = tuple(pending_releases) if pending_releases else ()
            if pending_releases:
                pending_releases.clear()
            build_kwargs: dict[str, Any] = {
                "registered": self._detok_registered_req_ids,
                "pre_freed_ids": pre_freed,
            }
            if released:
                build_kwargs["released_ids"] = released
            batch, _ = self._build_detok_batch(first_outputs, **build_kwargs)
            if batch.items or batch.released_ids:
                detok.submit_batch(batch)
                self._detok_pending_batches += 1
        else:
            self._publish_outputs(first_outputs, release_worker=release_worker)

    async def add_prefilled_request(
        self,
        *,
        reservation_id: str,
        request_id: str,
        prompt_token_ids: Sequence[int],
        first_token: int,
        max_new_tokens: int,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        seed: int | None = None,
        stop_strings: tuple[str, ...] = (),
        eos_token_id: int | None = None,
        stream: bool = True,
        output_parser_spec: OutputParserSpec | None = None,
        constraint_spec: ConstraintSpec | None = None,
        worker_release_ack: asyncio.Event | None = None,
    ) -> AsyncGenerator[TokenOutput, None]:
        """Continue from an initialized cache lease using normal output delivery."""
        if getattr(self, "_executor_fatal_error", None) is not None:
            raise RuntimeError(self._executor_fatal_error)
        caps_fn = getattr(self.config, "sampling_capabilities", None)
        if callable(caps_fn):
            caps_fn().validate(top_k=top_k)
        request, first_output = self.scheduler.admit_prefilled(
            reservation_id=reservation_id,
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
            first_token=first_token,
            max_new_tokens=max_new_tokens,
            min_tokens=self.config.resolve_min_tokens(min_tokens),
            ignore_eos=ignore_eos,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop_strings=stop_strings,
            eos_token_id=eos_token_id,
            constraint_spec=constraint_spec,
        )
        detok = self._detok_external_ready()
        use_external = detok is not None
        ctx = _RequestContext(
            request=request,
            stream=stream,
            output_parser_spec=output_parser_spec,
            use_external_detokenizer=use_external,
            worker_release_ack=worker_release_ack,
        )
        self._request_contexts[request_id] = ctx
        # When Decode already has in-flight pipelined steps, deferring a
        # non-terminal streaming first_token until the immediately preceding
        # step finishes (just as this request's first Decode step begins on
        # device) aligns TTST to ~1 Decode step and coalesces detok IPC.
        should_align = (
            self._align_prefilled_first_token_enabled()
            and stream
            and not first_output.finished
            and not stop_strings
            and bool(getattr(self, "_batch_queue", None))
        )
        if should_align:
            pending_first = getattr(self, "_pending_prefilled_first_outputs", None)
            if pending_first is None:
                pending_first = {}
                self._pending_prefilled_first_outputs = pending_first
            pending_first[request_id] = first_output
        else:
            self._emit_prefilled_first_outputs([first_output], release_worker=False)
        if first_output.finished or ctx.terminal_output_queued:
            # Publication can also finish the first token through a stop
            # string. No Decode execution was scheduled; externally reserved
            # state still needs its owner's explicit release, not a fake ACK.
            ctx.worker_release_done.set()
        async with contextlib.aclosing(self._iterate_request_output(ctx)) as outputs:
            async for output in outputs:
                yield output

    def _schedule_worker_free(self, request_id: str) -> None:
        """Queue a request id for worker-side release on the next StepCommand.

        Idempotent against ids still queued; combined with the single-owner
        cleanup paths (normal completion vs. abort/cancel) this guarantees each
        request is released on the worker exactly once.
        """
        if request_id not in self._pending_free_ids:
            self._pending_free_ids.append(request_id)

    def _acknowledge_worker_frees(self, request_ids: Sequence[str], step_id: int) -> None:
        """Publish worker FIFO release acknowledgements to request producers."""
        pending = getattr(self, "_worker_free_ids_by_step", {})
        if step_id in pending:
            remaining = tuple(request for request in pending[step_id] if request not in request_ids)
            if remaining:
                pending[step_id] = remaining
            else:
                pending.pop(step_id)
        for request_id in request_ids:
            context = self._request_contexts.get(request_id)
            if context is not None and getattr(context, "worker_release_step", None) == step_id:
                context.worker_release_step = None
                context.worker_release_done.set()
                receipt = getattr(context, "worker_release_ack", None)
                if receipt is not None:
                    receipt.set()

    async def _engine_loop(self) -> None:
        """Pipelined schedule/execute loop.

        Depth is 1 in sync mode (dispatch a step, immediately await its result)
        and 2 in async mode (dispatch step N+1 while step N executes on the
        device, hiding host scheduling/IPC latency behind worker execution).

        Each iteration:
          1. If the in-flight queue has room and there is schedulable work,
             schedule + dispatch a new step (non-blocking). In async mode this
             also advances scheduler state optimistically so the next schedule
             sees consistent counts.
          2. Otherwise (queue full, or nothing new to schedule), block on the
             OLDEST in-flight step's result and apply it. The worker is FIFO, so
             results return in dispatch order.
        """
        logger.info("Engine loop started (async_scheduling=%s)", self._async_scheduling)
        try:
            while self._running:
                dispatched = False
                if len(self._batch_queue) < self._max_in_flight and self.scheduler.has_work():
                    dispatched = self._try_dispatch_step()

                self._flush_deferred_publish()
                self._maybe_trim_host_heap(idle=False)

                if self._batch_queue:
                    # Block on the oldest in-flight step when the queue is full, or
                    # when we could not dispatch anything new this iteration.  A
                    # request's initialization step must also complete before
                    # steady-state pipelining begins.
                    oldest_step_id = self._batch_queue[0][0]
                    if (
                        len(self._batch_queue) >= self._max_in_flight
                        or not dispatched
                        or oldest_step_id in self._initialization_steps
                    ):
                        applied = await self._await_and_apply_oldest(
                            defer_publish=self._async_scheduling
                        )
                        if not applied:
                            continue
                elif not dispatched:
                    # Nothing in flight and nothing to dispatch: flush any pending
                    # frees (e.g. a just-aborted request) and idle briefly.
                    await self._flush_pending_frees()
                    self._maybe_trim_host_heap(idle=True)
                    await asyncio.sleep(self.config.engine_loop_interval)
        finally:
            self._flush_deferred_publish()

        logger.info("Engine loop stopped")

    def _maybe_trim_host_heap(self, *, idle: bool) -> bool:
        """Periodically return freed multi-thread glibc arena pages to the OS."""
        completed = getattr(self, "_completed_since_heap_trim", 0)
        if completed <= 0:
            return False
        now = time.monotonic()
        last = getattr(self, "_last_heap_trim_monotonic", 0.0)
        elapsed = now - last
        if idle:
            if completed < 4 or elapsed < 10.0:
                return False
            gc.collect()
        else:
            if completed < 32 or elapsed < 60.0:
                return False
            gc.collect(1)
        _trim_glibc_heap()
        self._completed_since_heap_trim = 0
        self._last_heap_trim_monotonic = now
        return True

    def _try_dispatch_step(self) -> bool:
        """Schedule one step and dispatch it to the worker without blocking.

        Returns True if a non-empty step was dispatched (and enqueued as
        in-flight), False if the scheduler produced nothing.
        """
        if getattr(self, "_executor_fatal_error", None) is not None:
            return False
        with profile_span("scheduler.schedule", cat="scheduler"):
            scheduler_output = self.scheduler.schedule(
                allow_reject_stalled=not self._batch_queue
            )
        for request_id, reason in scheduler_output.rejected_requests.items():
            logger.warning("request %s rejected during scheduling: %s", request_id, reason)
            ctx = self._request_contexts.get(request_id)
            if ctx is not None:
                ctx.queue.put_nowait(ValueError(reason))
            if request_id in self._worker_known_req_ids:
                self._schedule_worker_free(request_id)
        self._record_scheduler_stats(scheduler_output)
        # Preempted requests must release their worker-side cache / device slots;
        # queue their ids so the next StepCommand frees them.
        for request in scheduler_output.preempted_requests:
            self._schedule_worker_free(request.request_id)
        if scheduler_output.is_empty:
            return False

        finished_ids = self._pending_free_ids.copy()
        self._pending_free_ids.clear()
        requires_initial_step = any(
            scheduled.request.requires_initial_step
            and scheduled.request.request_id not in self._worker_known_req_ids
            for scheduled in scheduler_output.scheduled_requests
        )
        self._step_counter += 1
        with profile_span(
            "scheduler.queue_worker_step",
            cat="scheduler",
            args={"scheduled": len(scheduler_output.scheduled_requests)},
        ):
            try:
                step_cmd = self._build_step_command(
                    scheduler_output, finished_ids, step_id=self._step_counter
                )
                encoded = encode_command(step_cmd)
            except Exception:
                # Nothing reached the worker: release pre-dispatch read pins.
                for scheduled in scheduler_output.scheduled_requests:
                    self.scheduler.discard_scheduled_request(scheduled)
                raise
            self._input_queue.put(encoded)
        reregistered_ids = {
            request.request_id for request in step_cmd.new_requests
        }
        release_only_ids = tuple(
            request_id
            for request_id in finished_ids
            if request_id not in reregistered_ids
        )
        if release_only_ids:
            self._worker_free_ids_by_step[self._step_counter] = release_only_ids

        stat_logger = getattr(self, "_stat_logger", None)
        if stat_logger is not None:
            scheduled_at = time.monotonic()
            for scheduled in scheduler_output.scheduled_requests:
                stat_logger.record_scheduled(
                    getattr(self, "_engine_index", 0), scheduled.request.request_id, timestamp=scheduled_at,
                )

        # Advance scheduler state optimistically so the NEXT schedule() (which may
        # run before this step's tokens return) sees consistent counts. No-op in
        # sync mode.
        self.scheduler.advance_after_schedule(scheduler_output)

        # Bind any deferred prefilled first-token outputs for requests scheduled
        # in this step to the immediately preceding in-flight step (or emit
        # immediately if this step starts executing right away).
        pending_first = getattr(self, "_pending_prefilled_first_outputs", None)
        if pending_first:
            newly_scheduled_first = []
            for scheduled in scheduler_output.scheduled_requests:
                first_out = pending_first.pop(scheduled.request.request_id, None)
                if first_out is not None:
                    newly_scheduled_first.append(first_out)
            if newly_scheduled_first:
                if self._batch_queue:
                    prev_step_id = self._batch_queue[-1][0]
                    by_step = getattr(self, "_aligned_first_outputs_by_step", None)
                    if by_step is None:
                        by_step = {}
                        self._aligned_first_outputs_by_step = by_step
                    by_step.setdefault(prev_step_id, []).extend(newly_scheduled_first)
                else:
                    self._emit_prefilled_first_outputs(newly_scheduled_first, release_worker=True)

        self._batch_queue.append((self._step_counter, scheduler_output))
        if requires_initial_step:
            if not hasattr(self, "_initialization_steps"):
                self._initialization_steps = set()
            self._initialization_steps.add(self._step_counter)
        return True

    async def _await_and_apply_oldest(self, *, defer_publish: bool = False) -> bool:
        """Block on the oldest in-flight step's result and apply it.

        Returns True on success, False if the step errored/timed out (the batch
        and any dependent in-flight batches are dropped and the failure handled).
        The worker is FIFO and emits exactly one result per command, so the
        oldest dispatched step is the next result off the output queue.
        """
        step_id, scheduler_output = self._batch_queue.popleft()
        getattr(self, "_initialization_steps", set()).discard(step_id)
        pending = getattr(self, "_worker_free_ids_by_step", {})
        try:
            with profile_span("scheduler.wait_worker_output", cat="scheduler"):
                step_result = await self._get_live_step_result()
        except queue.Empty:
            logger.error(f"Worker response timed out ({self._step_timeout:g}s)")
            # Timeout: the failed step's own result is still in transit.
            self._handle_step_error(step_id, scheduler_output, result_pending=True,
                                    finished_ids=pending.pop(step_id, ()))
            return False
        except (EOFError, BrokenPipeError, OSError) as exc:
            logger.error("Worker output pipe disconnected: %s", exc)
            self._handle_step_error(
                step_id,
                scheduler_output,
                result_pending=False,
                finished_ids=pending.pop(step_id, ()),
            )
            self._handle_executor_fatal(f"Worker process disconnected: {exc}")
            return False

        finished_ids = pending.pop(step_id, ())
        if step_result.step_id != step_id:
            # Should never happen: the worker is FIFO and stale results are
            # drained in _get_live_result. Treat as a fatal desync rather than
            # silently misapplying tokens. This result is already consumed.
            logger.error(
                "Pipeline desync: expected step_id=%d, got %d; aborting batch",
                step_id, step_result.step_id,
            )
            self._handle_step_error(step_id, scheduler_output, result_pending=False, finished_ids=finished_ids)
            return False
        if step_result.error or step_result.executor_fatal:
            logger.error("Worker returned error: %s", step_result.error or "Executor failed irrecoverably")
            # This step's result was just consumed; only in-flight steps pend.
            self._handle_step_error(step_id, scheduler_output, result_pending=False, finished_ids=finished_ids)
            if step_result.executor_fatal:
                self._handle_executor_fatal(step_result.error)
            return False

        # Unwrap list[int] values back to int | list[int] for update_from_output.
        new_tokens: dict[str, int | list[int]] = {
            req_id: (tokens[0] if len(tokens) == 1 else tokens)
            for req_id, tokens in step_result.new_tokens.items()
        }
        aligned_by_step = getattr(self, "_aligned_first_outputs_by_step", None)
        aligned_first = aligned_by_step.pop(step_id, None) if aligned_by_step else None
        process_kwargs: dict[str, Any] = {"defer_publish": defer_publish}
        if aligned_first:
            process_kwargs["prepended_outputs"] = aligned_first
        with profile_span(
            "scheduler.process_step_output",
            cat="scheduler",
            args={"new_tokens": len(new_tokens)},
        ):
            self._process_step_output(
                scheduler_output,
                new_tokens,
                step_result.num_draft_tokens,
                **process_kwargs,
            )
        return True

    def _handle_executor_fatal(self, error: str | None) -> None:
        """Retain executor failure and terminate all requests on this replica."""
        self._executor_fatal_error = error or "Executor failed irrecoverably"
        for request_id in tuple(self.scheduler.requests):
            ctx = self._request_contexts.get(request_id)
            if ctx is not None and not getattr(ctx, "terminal_output_queued", False):
                ctx.terminal_output_queued = True
                ctx.queue.put_nowait(TokenOutput(finished=True, finish_reason="error"))
            self._schedule_worker_free(request_id)
            self.scheduler.abort_request(request_id)

    async def _recv_output_raw(self, timeout: float):
        """Read one raw result frame, preferring direct epoll over to_thread."""
        output_q = self._output_queue
        recv_fd_fn = getattr(output_q, "recv_fd", None)
        if recv_fd_fn is None:
            return await asyncio.to_thread(output_q.get, timeout=max(0.0, timeout))
        try:
            return output_q.get_nowait()
        except queue.Empty:
            pass
        loop = asyncio.get_running_loop()
        fd = recv_fd_fn()
        ready = loop.create_future()

        def _on_readable() -> None:
            if not ready.done():
                ready.set_result(None)

        loop.add_reader(fd, _on_readable)
        try:
            await asyncio.wait_for(ready, timeout=max(0.0, timeout))
        except asyncio.TimeoutError as exc:
            raise queue.Empty from exc
        finally:
            loop.remove_reader(fd)
        return output_q.get(timeout=0.0)

    async def _get_live_raw_and_result(self):
        """Return the next non-discarded ``(raw, decoded)`` StepResult pair, draining stale ones.

        Results for batches discarded by a prior error/timeout are still in
        transit (the worker had already been sent those commands). Drain and
        drop them so a stale result is never applied to a live batch.
        """
        deadline = time.monotonic() + self._step_timeout
        while True:
            raw = await self._recv_output_raw(max(0.0, deadline - time.monotonic()))
            result = decode_result(raw)
            if isinstance(result, ReleaseResult):
                self._acknowledge_worker_frees(result.request_ids, result.step_id)
                continue
            if not self._discard_result_step_ids:
                return raw, result
            sid = result.step_id
            if sid in self._discard_result_step_ids:
                self._discard_result_step_ids.discard(sid)
                if result.executor_fatal:
                    self._handle_executor_fatal(result.error)
                logger.info("Drained stale result for discarded step_id=%d", sid)
                continue
            return raw, result

    async def _get_live_step_result(self):
        """Return the next non-discarded decoded StepResult, draining stale ones."""
        _, result = await self._get_live_raw_and_result()
        return result

    async def _get_live_result(self) -> bytes:
        """Return the next non-discarded raw StepResult bytes, draining stale ones."""
        raw, _ = await self._get_live_raw_and_result()
        return raw

    def _encode_grouped_pages(
        self,
        req_id: str,
        block_ids_by_group: dict[str, list[int]],
    ) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        """Delta-encode append-only grouped page tables against worker state."""
        if not block_ids_by_group:
            return {}, {}
        sent_pages = getattr(self, "_worker_sent_pages", None)
        if sent_pages is None:
            sent_pages = {}
            self._worker_sent_pages = sent_pages
        req_cache = sent_pages.get(req_id)
        if req_cache is None:
            req_cache = {}
            sent_pages[req_id] = req_cache
        full_groups: dict[str, list[int]] = {}
        delta_groups: dict[str, list[int]] = {}
        for name, block_ids in block_ids_by_group.items():
            cached = req_cache.get(name)
            if cached is not None:
                prev, prev_len = cached
                if block_ids is prev and len(block_ids) == prev_len:
                    delta_groups[name] = []
                    continue
                if len(block_ids) >= prev_len and block_ids[:prev_len] == prev[:prev_len]:
                    delta = list(block_ids[prev_len:])
                    delta_groups[name] = delta
                    req_cache[name] = (block_ids, len(block_ids))
                    continue
            copied = list(block_ids)
            full_groups[name] = copied
            stored = block_ids if type(block_ids) is list else copied
            req_cache[name] = (stored, len(stored))
        return full_groups, delta_groups

    def _build_step_command(
        self,
        scheduler_output: SchedulerOutput,
        finished_ids: list[str],
        step_id: int = 0,
    ) -> StepCommand:
        """Build a lightweight StepCommand from the scheduler output.

        Prefill tokens for each worker registration, including committed tokens
        after preemption, are shipped once as ``NewRequestData``. Later steps carry only
        per-request deltas (~1 KB total at batch 16).

        In async mode a decode input token for step N+1 may not be sampled yet
        (its step N result has not returned); such tokens are sent as
        ``PLACEHOLDER_TOKEN`` and the worker substitutes from its own cache.
        """
        new_requests: list[NewRequestData] = []
        prefill_requests: list[PrefillRequest] = []
        decode_requests: list[DecodeRequest] = []

        # A preempted request may be restarted in this same scheduler pass.
        # Forget released IDs before building deltas so such a request carries
        # a fresh NewRequestData record for the worker cache.
        sent_pages = getattr(self, "_worker_sent_pages", None)
        for req_id in finished_ids:
            self._worker_known_req_ids.discard(req_id)
            if sent_pages is not None:
                sent_pages.pop(req_id, None)
            context = self._request_contexts.get(req_id)
            if context is not None:
                context.worker_release_step = step_id

        for sr in scheduler_output.scheduled_requests:
            req = sr.request
            req_id = req.request_id

            # Register with worker the first time this request is scheduled.
            if req_id not in self._worker_known_req_ids:
                context = self._request_contexts.get(req_id)
                release_done = getattr(context, "worker_release_done", None)
                if release_done is not None:
                    # A preempted request may release and re-register in this
                    # same FIFO command.  Its old-incarnation acknowledgement
                    # must not satisfy the eventual terminal release barrier.
                    release_done.clear()
                    context.worker_release_step = None
                receipt = getattr(context, "worker_release_ack", None)
                if receipt is not None:
                    receipt.clear()
                prefix_tokens = (
                    list(req.prefill_token_ids[:req.prefix_cache_hit_tokens])
                    if (
                        getattr(self, "_worker_requires_prefill_prefix_tokens", False)
                        and req.prefix_cache_hit_tokens > 0
                    )
                    else []
                )
                new_requests.append(NewRequestData(
                    request_id=req_id,
                    prompt_token_ids=prefix_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    seed=req.seed,
                    min_tokens=req.min_tokens,
                    eos_token_id=req.eos_token_id,
                    eos_token_ids=req.eos_token_ids,
                    initial_output_tokens=len(req.output_token_ids),
                    constraint_spec=req.constraint_spec.to_wire() if req.constraint_spec else None,
                    initialize_from_cache=req.requires_initial_step,
                    allow_token_feedback=req.ignore_eos and not req.stop_strings,
                    initial_output_token_ids=(
                        (int(req.output_token_ids[0]),) if req.requires_initial_step else ()
                    ),
                    num_prompt_tokens=req.num_prefill_tokens,
                ))
                self._worker_known_req_ids.add(req_id)
                if sent_pages is not None:
                    sent_pages.pop(req_id, None)

            if sr.is_prefill:
                num_computed = sr.num_computed_tokens
                num_new = sr.num_new_tokens
                if hasattr(req, "prefill_token_slice"):
                    chunk_tokens = req.prefill_token_slice(num_computed, num_computed + num_new)
                else:
                    chunk_tokens = list(req.prefill_token_ids[num_computed: num_computed + num_new])
                full_groups, delta_groups = self._encode_grouped_pages(req_id, sr.block_ids_by_group)
                prefill_requests.append(PrefillRequest(
                    request_id=req_id,
                    chunk_tokens=chunk_tokens,
                    num_computed_tokens=num_computed,
                    block_ids=list(sr.block_ids),
                    block_ids_by_group=full_groups,
                    block_ids_delta_by_group=delta_groups,
                    cache_partition=sr.cache_partition,
                    prefix_cache_hit_tokens=req.prefix_cache_hit_tokens,
                    read_block_ids_by_group=sr.read_block_ids_by_group,
                    checkpoint_ends=sr.checkpoint_plan.boundaries if sr.checkpoint_plan else (),
                    state_write_block_ids_by_group=sr.checkpoint_plan.write_blocks if sr.checkpoint_plan else {},
                    checkpoint_block_ids_by_group=sr.checkpoint_plan.publication_blocks if sr.checkpoint_plan else {},
                ))
            else:
                output_ids = req.output_token_ids
                prompt_ids = req.prompt_token_ids
                # In async mode a request scheduled while a prior token is still
                # in flight (num_output_placeholders > 0) has a stale
                # output_token_ids tail. Send a placeholder so the worker uses the
                # token it last committed (FIFO guarantees it is cached by the
                # time the worker runs this step).
                if req.num_output_placeholders > 0:
                    last_token = PLACEHOLDER_TOKEN
                else:
                    last_token = output_ids[-1] if output_ids else prompt_ids[-1]
                full_groups, delta_groups = self._encode_grouped_pages(req_id, sr.block_ids_by_group)
                decode_requests.append(DecodeRequest(
                    request_id=req_id,
                    last_token=last_token,
                    # Context length for THIS step, snapshotted at schedule time:
                    # positions already computed plus the token(s) this step adds.
                    # Do not use req.num_tokens — under async scheduling it also
                    # counts in-flight placeholders from *other* steps, which would
                    # inflate seq_len past the KV actually written and shift the
                    # kernel's positions (observed as duplicated/misplaced tokens
                    # with chunked prefill at pipeline depth 2).
                    seq_len=sr.num_computed_tokens + sr.num_new_tokens,
                    block_ids=list(sr.block_ids) if sr.block_ids else [],
                    block_ids_by_group=full_groups,
                    block_ids_delta_by_group=delta_groups,
                    cache_partition=sr.cache_partition,
                ))

        return StepCommand(
            new_requests=new_requests,
            prefill_requests=prefill_requests,
            decode_requests=decode_requests,
            finished_request_ids=finished_ids,
            step_id=step_id,
        )

    async def _flush_pending_frees(self) -> None:
        """Send a cleanup-only StepCommand when frees are pending but no work is
        schedulable, so an aborted request's worker cache / device slot is not
        pinned until unrelated future work happens to carry the free along.

        The worker tolerates empty prefill/decode batches and replies with an
        empty StepResult, which we drain to keep the request/response queues in
        lock-step with the normal loop.
        """
        if not self._pending_free_ids or getattr(self, "_worker_cleanup_fatal", False):
            return
        # Only safe to run its own request/response round-trip when nothing else
        # is in flight; the caller (engine loop) only invokes this with an empty
        # batch queue. Assert to catch a future ordering regression.
        assert not self._batch_queue, "flush must not run with in-flight steps"

        finished_ids = self._pending_free_ids.copy()
        self._pending_free_ids.clear()
        sent_pages = getattr(self, "_worker_sent_pages", None)
        for req_id in finished_ids:
            self._worker_known_req_ids.discard(req_id)
            if sent_pages is not None:
                sent_pages.pop(req_id, None)

        self._step_counter += 1
        for req_id in finished_ids:
            context = self._request_contexts.get(req_id)
            if context is not None:
                context.worker_release_step = self._step_counter
        cleanup_cmd = StepCommand(
            new_requests=[],
            prefill_requests=[],
            decode_requests=[],
            finished_request_ids=finished_ids,
            step_id=self._step_counter,
        )
        try:
            self._input_queue.put(encode_command(cleanup_cmd))
            # Drains any stale results from previously-discarded steps first, so
            # the cleanup reply is not confused with a leftover in-transit result.
            step_result = await self._get_live_step_result()
            if step_result.step_id != cleanup_cmd.step_id:
                raise RuntimeError("Worker cleanup response ordering mismatch")
            if step_result.executor_fatal:
                # Retain the release obligation, but never retry device control
                # after the worker reports that reclamation is unsafe.
                self._worker_cleanup_fatal = True
                self._handle_executor_fatal(step_result.error)
                for request_id in finished_ids:
                    self._schedule_worker_free(request_id)
                return
            if step_result.error:
                raise RuntimeError(step_result.error)
        except queue.Empty:
            self._discard_result_step_ids.add(cleanup_cmd.step_id)
            logger.error("Worker cleanup-step timed out (%gs)", self._step_timeout)
        except Exception:
            logger.exception("Worker cleanup-step failed")
        else:
            return
        # Release is idempotent. Preserve IDs until a positive ACK; a late
        # timeout reply is drained before the next attempt is acknowledged.
        for request_id in finished_ids:
            self._schedule_worker_free(request_id)

    def _handle_step_error(
        self,
        failed_step_id: int,
        scheduler_output: SchedulerOutput,
        *,
        result_pending: bool = True,
        finished_ids: Sequence[str] = (),
    ) -> None:
        """On worker error/timeout, abort all requests in the failed batch.

        In async mode any still-in-flight steps were built on the failed step's
        optimistic state and can no longer be reconciled, so their batches are
        discarded too and their requests aborted.

        The worker is FIFO and emits exactly one result per dispatched command,
        so every discarded step still has a StepResult in transit. Their step_ids
        are recorded in ``_discard_result_step_ids`` and drained (ignored) by
        ``_get_live_result`` before any live result is applied, preventing a
        stale result from being misapplied to a later batch. ``result_pending``
        is False when the caller already consumed the failed step's own result
        (worker returned an error / step_id desync); True on timeout, where the
        failed step's result is still coming.
        """
        failed_batches = [scheduler_output]
        for request_id in finished_ids:
            self._schedule_worker_free(request_id)
        if result_pending:
            self._discard_result_step_ids.add(failed_step_id)
        # Any remaining in-flight batches depend on the failed step; drop them.
        # Their results are still in transit and must be drained.
        aligned_by_step = getattr(self, "_aligned_first_outputs_by_step", None)
        if aligned_by_step is not None:
            aligned_by_step.pop(failed_step_id, None)
        while self._batch_queue:
            sid, batch = self._batch_queue.popleft()
            getattr(self, "_initialization_steps", set()).discard(sid)
            if aligned_by_step is not None:
                aligned_by_step.pop(sid, None)
            for request_id in getattr(self, "_worker_free_ids_by_step", {}).pop(sid, ()):
                self._schedule_worker_free(request_id)
            self._discard_result_step_ids.add(sid)
            failed_batches.append(batch)

        seen: set[str] = set()
        for batch in failed_batches:
            for sr in batch.scheduled_requests:
                self.scheduler.discard_scheduled_request(sr)
                request_id = sr.request.request_id
                if request_id in seen:
                    continue
                seen.add(request_id)
                ctx = self._request_contexts.get(request_id)
                if ctx is not None and not getattr(ctx, "terminal_output_queued", False):
                    ctx.terminal_output_queued = True
                    ctx.queue.put_nowait(
                        TokenOutput(finished=True, finish_reason="error")
                    )
                stat_logger = getattr(self, "_stat_logger", None)
                if stat_logger is not None:
                    stat_logger.finish_request(
                        getattr(self, "_engine_index", 0),
                        request_id,
                        "error",
                    )
                self._schedule_worker_free(request_id)
                self.scheduler.abort_request(request_id)
        self._record_scheduler_stats()

    def _get_local_detokenizer(self) -> DetokenizerEngine:
        """Return the lazily created in-process DetokenizerEngine."""
        detok = getattr(self, "_local_detokenizer", None)
        if detok is None:
            detok = DetokenizerEngine(self.tokenizer)
            self._local_detokenizer = detok
        return detok

    def _get_local_detok_registered_req_ids(self) -> set[str]:
        """Return the set of request IDs registered in the local detokenizer."""
        registered = getattr(self, "_local_detok_registered_req_ids", None)
        if registered is None:
            registered = set()
            self._local_detok_registered_req_ids = registered
        return registered

    def _schedule_detok_release(self, request_id: str) -> None:
        """Schedule state cleanup for an aborted request in external or local detokenizer."""
        registered = getattr(self, "_detok_registered_req_ids", None)
        if registered is not None and request_id in registered:
            registered.discard(request_id)
            self._detok_pending_releases.append(request_id)
        local_registered = getattr(self, "_local_detok_registered_req_ids", None)
        if local_registered is not None and request_id in local_registered:
            local_registered.discard(request_id)
            local_detok = getattr(self, "_local_detokenizer", None)
            if local_detok is not None:
                local_detok.release(request_id)

    def _build_detok_batch(
        self,
        request_outputs,
        *,
        registered: set[str],
        released_ids: tuple[str, ...] = (),
        pre_freed_ids: set[str] | None = None,
        include_local_parsers: bool = False,
    ) -> tuple[DetokStepBatch, dict[str, object] | None]:
        """Convert scheduler RequestOutputs into a DetokStepBatch for DetokenizerEngine."""
        registrations: list[DetokRegistration] = []
        items: list[DetokTokenItem] = []
        local_parsers: dict[str, object] | None = {} if include_local_parsers else None
        for req_output in request_outputs:
            if req_output.prefill_finished:
                continue
            ctx = self._request_contexts.get(req_output.request_id)
            if ctx is None or ctx.terminal_output_queued:
                continue
            req_id = req_output.request_id
            synced = getattr(ctx, "detok_synced_tokens", 0)
            if req_id not in registered:
                registered.add(req_id)
                generation = getattr(ctx, "detok_generation", 0)
                if generation == 0:
                    generation = getattr(self, "_detok_generation_counter", 0) + 1
                    self._detok_generation_counter = generation
                    ctx.detok_generation = generation
                registrations.append(
                    DetokRegistration(
                        request_id=req_id,
                        stream=ctx.stream,
                        stop_strings=ctx.request.stop_strings,
                        min_tokens=ctx.request.min_tokens,
                        prompt_tokens=ctx.request.num_prompt_tokens,
                        output_parser_spec=getattr(ctx, "output_parser_spec", None),
                        initial_token_ids=(
                            tuple(ctx.request.output_token_ids[:synced])
                            if synced > 0
                            else ()
                        ),
                        generation=generation,
                    )
                )
                if local_parsers is not None and ctx.output_parser is not None:
                    local_parsers[req_id] = ctx.output_parser
            output_count = (
                req_output.num_output_tokens
                if req_output.num_output_tokens is not None
                else len(ctx.request.output_token_ids)
            )
            if output_count > synced:
                new_token_ids = tuple(ctx.request.output_token_ids[synced:output_count])
                ctx.detok_synced_tokens = output_count
            else:
                new_token_ids = ()
            items.append(
                DetokTokenItem(
                    request_id=req_id,
                    new_token_id=req_output.new_token_id,
                    output_count=output_count,
                    finished=req_output.finished,
                    finish_reason=req_output.finish_reason,
                    new_token_ids=new_token_ids,
                )
            )
        batch = DetokStepBatch(
            registrations=tuple(registrations),
            items=tuple(items),
            released_ids=released_ids,
            pre_freed_ids=frozenset(pre_freed_ids) if pre_freed_ids else frozenset(),
        )
        return batch, (local_parsers or None)

    async def _shutdown_detokenizer(self) -> None:
        """Stop the detokenizer delivery loop and child process cleanly."""
        detok_task = getattr(self, "_detok_task", None)
        self._detok_task = None
        if detok_task is not None and not detok_task.done():
            done, _ = await asyncio.wait({detok_task}, timeout=2.0)
            if detok_task not in done:
                detok_task.cancel()
                with contextlib.suppress(BaseException):
                    await detok_task
        detok = getattr(self, "_detokenizer", None)
        self._detokenizer = None
        if detok is not None:
            await asyncio.to_thread(detok.close)

    def _detok_external_ready(self) -> DetokenizerClient | None:
        """Return the external detokenizer client when both child and delivery loop are alive."""
        if getattr(self, "_detok_external_broken", False):
            return None
        detok = getattr(self, "_detokenizer", None)
        if detok is None or not detok.is_alive():
            return None
        detok_task = getattr(self, "_detok_task", None)
        if detok_task is not None and detok_task.done():
            return None
        return detok

    def _fail_external_detok_requests(self, reason: str) -> None:
        """Fail all requests owned by a dead or errored external detokenizer child."""
        self._detok_external_broken = True
        self._detok_pending_batches = 0
        pending_releases = getattr(self, "_detok_pending_releases", None)
        if pending_releases is not None:
            pending_releases.clear()
        registered = getattr(self, "_detok_registered_req_ids", None)
        if not registered:
            return
        affected = tuple(registered)
        registered.clear()
        stat_logger = getattr(self, "_stat_logger", None)
        engine_index = getattr(self, "_engine_index", 0)
        for req_id in affected:
            ctx = self._request_contexts.pop(req_id, None)
            if ctx is not None and not ctx.terminal_output_queued:
                ctx.terminal_output_queued = True
                ctx.queue.put_nowait(RuntimeError(reason))
            self.scheduler.abort_request(req_id)
            self._schedule_worker_free(req_id)
            if stat_logger is not None:
                stat_logger.finish_request(engine_index, req_id, "error")
        self._record_scheduler_stats()

    def _flush_deferred_publish(self) -> None:
        """Publish outputs and deferred step metrics from the previous async step."""
        pending = getattr(self, "_deferred_publish", None)
        if pending is None:
            detok = self._detok_external_ready()
            pending_releases = getattr(self, "_detok_pending_releases", None)
            if detok is not None and pending_releases:
                released = tuple(pending_releases)
                pending_releases.clear()
                detok.submit_batch(
                    DetokStepBatch(registrations=(), items=(), released_ids=released)
                )
                self._detok_pending_batches += 1
            return
        self._deferred_publish = None
        request_outputs, pre_freed_ids, deferred_iteration = pending
        stat_logger = getattr(self, "_stat_logger", None)
        if stat_logger is not None and deferred_iteration is not None:
            stat_logger.record_iteration(
                getattr(self, "_engine_index", 0), deferred_iteration
            )
        self._record_scheduler_stats()
        detok = self._detok_external_ready()
        if detok is not None:
            external_outputs = []
            local_outputs = []
            for req_output in request_outputs:
                if req_output.prefill_finished:
                    continue
                ctx = self._request_contexts.get(req_output.request_id)
                if ctx is None or ctx.terminal_output_queued:
                    continue
                has_unpicklable_parser = (
                    ctx.output_parser is not None
                    and getattr(ctx, "output_parser_spec", None) is None
                )
                if not getattr(ctx, "use_external_detokenizer", True) or has_unpicklable_parser:
                    local_outputs.append(req_output)
                else:
                    external_outputs.append(req_output)
            released = tuple(self._detok_pending_releases)
            if released:
                self._detok_pending_releases.clear()
            batch, _ = self._build_detok_batch(
                external_outputs,
                registered=self._detok_registered_req_ids,
                released_ids=released,
                pre_freed_ids=pre_freed_ids,
            )
            if batch.items or batch.released_ids:
                with profile_span(
                    "scheduler.offload_publish",
                    cat="scheduler",
                    args={"outputs": len(batch.items)},
                ):
                    detok.submit_batch(batch)
                    self._detok_pending_batches += 1
            if local_outputs:
                with profile_span(
                    "scheduler.publish_outputs",
                    cat="scheduler",
                    args={"outputs": len(local_outputs)},
                ):
                    self._publish_outputs(local_outputs, pre_freed_ids=pre_freed_ids)
            return

        if getattr(self, "_detok_registered_req_ids", None):
            # Requests with prior child-delivered text cannot safely replay
            # locally from offset zero without duplicating deltas; fail them
            # cleanly and let brand-new requests continue on the local engine.
            self._fail_external_detok_requests(
                "Detokenizer child process is unavailable"
            )

        with profile_span(
            "scheduler.publish_outputs",
            cat="scheduler",
            args={"outputs": len(request_outputs)},
        ):
            self._publish_outputs(request_outputs, pre_freed_ids=pre_freed_ids)

    async def _detok_delivery_loop(self) -> None:
        """Consume detokenized batches from the child process on the event loop."""
        while self._running or self._detok_pending_batches > 0:
            detok = getattr(self, "_detokenizer", None)
            if detok is None:
                return
            try:
                result = await asyncio.to_thread(detok.get_result, timeout=0.2)
            except queue.Empty:
                if not detok.is_alive():
                    if self._running:
                        logger.error("Detokenizer child process exited unexpectedly")
                    self._fail_external_detok_requests(
                        "Detokenizer child process exited unexpectedly"
                    )
                    return
                continue
            except Exception as exc:
                if self._running:
                    logger.exception("Detokenizer delivery loop failed")
                self._fail_external_detok_requests(
                    f"Detokenizer delivery loop failed: {exc}"
                )
                return
            self._detok_pending_batches = max(0, self._detok_pending_batches - 1)
            if isinstance(result, BaseException):
                logger.error("Detokenizer child returned error: %s", result)
                self._fail_external_detok_requests(
                    f"Detokenizer child batch failed: {result}"
                )
                return
            with profile_span(
                "detok.deliver_outputs",
                cat="scheduler",
                args={"outputs": len(result.outputs)},
            ):
                self._apply_detok_batch_result(result)

    def _apply_detok_batch_result(
        self,
        result: DetokBatchResult,
        *,
        registered: set[str] | None = None,
        release_worker: bool = True,
    ) -> None:
        """Deliver one detokenized batch onto request queues and apply stop/error updates."""
        stat_logger = getattr(self, "_stat_logger", None)
        engine_index = getattr(self, "_engine_index", 0)
        pre_freed_ids = result.pre_freed_ids
        if registered is None:
            registered = getattr(self, "_detok_registered_req_ids", None)
        for item in result.outputs:
            ctx = self._request_contexts.get(item.request_id)
            if (
                ctx is None
                or ctx.terminal_output_queued
                or (item.generation and getattr(ctx, "detok_generation", 0) != item.generation)
            ):
                if (
                    registered is not None
                    and ctx is None
                    and (item.finished or item.parser_error is not None)
                ):
                    registered.discard(item.request_id)
                continue

            if item.hit_stop_string and item.stop_output_count is not None:
                del ctx.request.output_token_ids[item.stop_output_count :]
                self.scheduler.finish_request(
                    item.request_id, RequestStatus.FINISHED_STOP
                )
                self._record_scheduler_stats()

            if item.parser_error is not None:
                if registered is not None:
                    registered.discard(item.request_id)
                self._request_contexts.pop(item.request_id, None)
                ctx.queue.put_nowait(ValueError(item.parser_error))
                self.scheduler.abort_request(item.request_id)
                if release_worker and (
                    item.request_id not in pre_freed_ids
                    or (
                        item.request_id in self._worker_known_req_ids
                        and getattr(ctx, "worker_release_step", None) is None
                    )
                ):
                    self._schedule_worker_free(item.request_id)
                if stat_logger is not None:
                    stat_logger.finish_request(engine_index, item.request_id, "error")
                self._record_scheduler_stats()
                logger.error(
                    "request %s output parser failed: %s",
                    item.request_id,
                    item.parser_error,
                )
                continue

            if stat_logger is not None and item.new_token_id is not None:
                stat_logger.record_output(
                    engine_index,
                    item.request_id,
                    completion_tokens=item.completion_tokens,
                )

            if item.finished:
                if registered is not None:
                    registered.discard(item.request_id)
                if release_worker and (
                    item.request_id not in pre_freed_ids
                    or (
                        item.request_id in self._worker_known_req_ids
                        and getattr(ctx, "worker_release_step", None) is None
                    )
                ):
                    self._schedule_worker_free(item.request_id)
                elif (
                    item.request_id in pre_freed_ids
                    and getattr(ctx, "worker_release_step", None) is None
                    and item.request_id not in self._worker_known_req_ids
                ):
                    # First-token completion (e.g. prefilled max_new_tokens=1 or
                    # stop string) never entered the Decode worker.
                    ctx.worker_release_done.set()
                if stat_logger is not None:
                    stat_logger.finish_request(
                        engine_index, item.request_id, item.finish_reason
                    )

            if not item.emit:
                continue

            token_output = TokenOutput(
                token_id=item.new_token_id,
                text=item.text,
                reasoning=item.reasoning,
                text_delta=item.text_delta,
                reasoning_delta=item.reasoning_delta,
                tool_call_deltas=item.tool_call_deltas,
                tool_calls=item.tool_calls,
                finished=item.finished,
                finish_reason=item.finish_reason,
                prompt_tokens=item.prompt_tokens,
                completion_tokens=item.completion_tokens,
                token_ids=item.token_ids,
            )
            if item.finished:
                ctx.terminal_output_queued = True
            ctx.queue.put_nowait(token_output)

    def _process_step_output(
        self,
        scheduler_output: SchedulerOutput,
        new_tokens: dict[str, int | list[int]],
        num_draft_tokens: dict[str, int] | None = None,
        *,
        defer_publish: bool = False,
        prepended_outputs: Sequence[Any] | None = None,
    ) -> None:
        """Process worker results: update scheduler state, push tokens to request queues."""
        stat_logger = getattr(self, "_stat_logger", None)
        engine_index = getattr(self, "_engine_index", 0)
        iteration: IterationStats | None = None
        if stat_logger is not None:
            iteration = IterationStats(num_prefill_tokens=scheduler_output.num_prefill_tokens)
            live_request_ids = {
                scheduled.request.request_id for scheduled in scheduler_output.scheduled_requests
                if not scheduled.request.status.is_finished
                and scheduled.request.status is not RequestStatus.PREEMPTED
            }
            # Count verified drafts before EOS/length/stop truncation in the scheduler.
            for request_id, proposed in (num_draft_tokens or {}).items():
                if request_id not in live_request_ids:
                    continue
                if proposed > 0:
                    tokens = new_tokens[request_id]
                    iteration.num_speculative_drafts += 1
                    iteration.num_draft_tokens += proposed
                    accepted = len(tokens) - 1 if isinstance(tokens, list) else 0
                    iteration.num_accepted_tokens += accepted
                    positions = iteration.num_accepted_tokens_per_pos
                    if len(positions) < proposed:
                        positions.extend([0] * (proposed - len(positions)))
                    for pos in range(accepted):
                        positions[pos] += 1
                else:
                    iteration.num_speculative_fallbacks += 1
        request_outputs = self.scheduler.update_from_output(scheduler_output, new_tokens)
        if iteration is not None:
            iteration.num_iteration_tokens = scheduler_output.num_prefill_tokens + sum(
                output.new_token_id is not None for output in request_outputs
            )
        if prepended_outputs:
            request_outputs = [*prepended_outputs, *request_outputs]

        if defer_publish:
            if getattr(self, "_deferred_publish", None) is not None:
                self._flush_deferred_publish()
            pre_freed_ids: set[str] = set()
            for req_output in request_outputs:
                if req_output.prefill_finished or not req_output.finished:
                    continue
                if req_output.request_id in self._request_contexts:
                    self._schedule_worker_free(req_output.request_id)
                    pre_freed_ids.add(req_output.request_id)
            self._deferred_publish = (request_outputs, pre_freed_ids, iteration)
            return

        if stat_logger is not None and iteration is not None:
            stat_logger.record_iteration(engine_index, iteration)
        self._record_scheduler_stats()
        self._publish_outputs(request_outputs)

    def _publish_outputs(
        self,
        request_outputs,
        *,
        release_worker: bool = True,
        pre_freed_ids: set[str] | None = None,
    ) -> None:
        """Detokenize, parse, and publish outputs in-process via DetokenizerEngine."""
        local_detok = self._get_local_detokenizer()
        registered = self._get_local_detok_registered_req_ids()
        batch, local_parsers = self._build_detok_batch(
            request_outputs,
            registered=registered,
            pre_freed_ids=pre_freed_ids,
            include_local_parsers=True,
        )
        if not batch.items and not batch.released_ids:
            return
        result = local_detok.process_batch(batch, local_parsers=local_parsers)
        self._apply_detok_batch_result(
            result,
            registered=registered,
            release_worker=release_worker,
        )

    def _shutdown_worker(self, *, timeout: float) -> bool:
        """Stop the worker and reap it. Returns whether it is really gone.

        Three stages, each escalating once rather than repeating itself: ask the
        worker to stop, SIGTERM, SIGKILL. Re-sending a signal buys nothing --
        one already pending is not queued twice, and a worker blocked in an
        uninterruptible device call is no more reachable by the second than by
        the first -- so what is repeated is the waiting, not the signal.

        Returning before the worker is reaped is what strands device memory: the
        HTTP endpoint closes with this process, so from the outside the replica
        looks stopped while its cards are still held, and whatever is launched
        onto them next fails for want of memory. If even SIGKILL leaves it
        alive, that is reported rather than passed off as a clean stop.
        """
        input_q = self._input_queue
        output_q = self._output_queue
        process = self._worker_process
        self._worker_process = None
        self._input_queue = None
        self._output_queue = None
        self._profile_output_queue = None

        def _close_pipes() -> None:
            for q in (input_q, output_q):
                close_fn = getattr(q, "close", None)
                if close_fn is not None:
                    with contextlib.suppress(Exception):
                        close_fn()

        if process is None:
            _close_pipes()
            # Not necessarily "nothing to do": a worker that survived an earlier
            # stop left its handle cleared behind it. start() shuts the worker
            # down when initialization fails and the caller then calls stop(),
            # so the second call must not call devices reclaimed that the first
            # one could not reclaim.
            return not self._worker_stranded

        if input_q is not None:
            shutdown_bytes = encode_command(ShutdownCommand())
            send_timeout = min(max(timeout, 0.1), 2.0)
            with contextlib.suppress(Exception):
                # Cooperative first: the worker closes its own device context.
                # Bound the send so a stalled worker with a full pipe never
                # delays SIGTERM/SIGKILL escalation past the shutdown deadline.
                try:
                    input_q.put(shutdown_bytes, timeout=send_timeout)
                except TypeError:
                    input_q.put(shutdown_bytes)
            if self._reap(process, timeout):
                _close_pipes()
                return True

        logger.warning(
            "Worker shutdown escalated to SIGTERM after cooperative shutdown exceeded %.1fs",
            timeout,
        )
        with contextlib.suppress(Exception):
            process.terminate()
        if self._reap(process, WORKER_TERM_GRACE_SECONDS):
            _close_pipes()
            return True

        logger.warning(
            "Worker shutdown escalated to SIGKILL after SIGTERM exceeded %.1fs",
            WORKER_TERM_GRACE_SECONDS,
        )
        with contextlib.suppress(Exception):
            process.kill()
        if self._reap(process, WORKER_KILL_GRACE_SECONDS):
            _close_pipes()
            return True
        _close_pipes()

        self._worker_stranded = True
        logger.error(
            "Worker process %s survived SIGKILL; device(s) %s may still be held. It is most "
            "likely stuck in an uninterruptible device call, which no further signal can "
            "reach -- the cards do not come back until it does",
            getattr(process, "pid", "?"),
            ",".join(str(device) for device in self.config.device_ids) or self.config.device_id,
        )
        return False

    async def _drain_loop_task(self) -> None:
        """Let the engine loop finish, but never wait on it to stop the worker.

        Two ways this used to skip the stop entirely. A loop that raised -- and
        nothing retrieves that exception, as is_ready() already notes -- made
        `await self._loop_task` re-raise here, so the worker was never sent a
        command, never signalled, and kept its devices while the parent exited.
        And a loop still parked in a worker read does not come back for as long
        as that read is allowed to take, which is not the shutdown's budget.

        Neither is worth waiting for, and the stop no longer depends on it.

        What this does not fix is the process exit. A read already dispatched
        to the default executor keeps that thread parked -- mp.Queue.get() does
        not wake because its writer died -- and asyncio.run() joins the default
        executor on the way out, so the process can linger for the rest of
        SERVING_WORKER_STEP_TIMEOUT after a stop whose stages are all bounded.
        Its worker is reaped by then, so no device memory is held, but a
        broker-managed launch keeps its allocation until the process is gone.
        Closing that needs the worker read off the default executor, which is
        the hot path and belongs in its own change.
        """
        task, self._loop_task = self._loop_task, None
        if task is None:
            return
        done, _pending = await asyncio.wait({task}, timeout=LOOP_DRAIN_GRACE_SECONDS)
        if task not in done:
            logger.warning(
                "Engine loop still running %.0fs into shutdown; stopping the worker anyway",
                LOOP_DRAIN_GRACE_SECONDS,
            )
            # Best effort. A read already dispatched to a thread cannot be
            # cancelled, so this only stops the loop from starting another one.
            task.cancel()
            return
        if not task.cancelled() and task.exception() is not None:
            logger.error("Engine loop failed before shutdown: %s", task.exception())

    @staticmethod
    def _reap(process, timeout: float) -> bool:
        """Wait out one stage, and say whether the worker is gone."""
        with contextlib.suppress(Exception):
            process.join(timeout=timeout)
        with contextlib.suppress(Exception):
            return not process.is_alive()
        return False


class AsyncLLMEngine:
    """Async serving engine that routes requests across replica cores.

    The engine owns one or more ``ReplicaEngineCore`` instances and exposes the
    server-facing async API: ``start``, ``stop``, ``add_request``,
    ``abort_request``, and ``generate_request_id``. With one serving replica it
    wraps a single core. With multiple replicas it selects a core for each
    request and records request placement so aborts reach the correct replica.
    """

    def __init__(
        self,
        config: EngineConfig,
        tokenizer,
        *,
        core_factory: Callable[..., ReplicaEngineCore] = ReplicaEngineCore,
    ) -> None:
        config = replace(config, runtime_config=config.resolve_runtime_config())
        parallel = config.parallel_config
        if parallel is None:
            worker_devices = config.worker_device_ids()
            parallel = ParallelConfig(
                tensor_parallel_size=len(worker_devices),
                devices=worker_devices,
            )
            config = replace(config, parallel_config=parallel)

        self.config = config
        self.tokenizer = tokenizer
        assert self.tokenizer is not None
        self._parallel_encode_plan = _build_parallel_encode_plan(self.tokenizer)
        if self._parallel_encode_plan is not None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
        self.eos_token_id = tokenizer.eos_token_id
        self.bos_token_id = tokenizer.bos_token_id
        self.parallel_config = parallel
        self._request_counter = 0
        self._route_counter = 0
        self._request_to_replica: dict[str, int] = {}
        self._pending_tokenization: set[str] = set()
        self._aborted_during_tokenization: set[str] = set()
        self._route_extra_load = [0 for _ in parallel.replica_device_groups]
        self._cores: list[ReplicaEngineCore] = []
        self._core_records_metrics: list[bool] = []
        self.metrics = InMemoryStatLogger(
            config.model_id,
            list(range(len(parallel.replica_device_groups))),
            max_model_len=config.runtime_config.max_seq_len,
            num_speculative_tokens=config.runtime_config.num_speculative_tokens,
        )

        for dp_rank, device_group in enumerate(parallel.replica_device_groups):
            replica_parallel = parallel.for_replica(device_group)
            replica_config = replace(
                config,
                device_id=device_group[0],
                parallel_config=replica_parallel,
                dp_rank=dp_rank,
            )
            core = core_factory(
                config=replica_config,
                tokenizer=tokenizer,
            )
            records_metrics = callable(getattr(core, "set_stat_logger", None))
            self._core_records_metrics.append(records_metrics)
            if records_metrics:
                core.set_stat_logger(self.metrics, dp_rank)
            self._cores.append(core)

    async def start(self) -> None:
        """Start all DP engine cores in parallel."""
        multi_core = len(self._cores) > 1
        if multi_core:
            for core in self._cores:
                core._defer_startup_gc_freeze = True
        tasks = [asyncio.create_task(core.start()) for core in self._cores]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.stop()
            raise
        if multi_core and self._cores:
            self._cores[0]._freeze_startup_gc()

    async def stop(self) -> bool:
        """Stop all DP engine cores. False if a worker could not be reaped."""
        # return_exceptions: without it one core's failure propagates before its
        # siblings have finished, leaving their workers unsignalled on their
        # devices -- the opposite of what stopping is for.
        results = await asyncio.gather(
            *(core.stop() for core in reversed(self._cores)), return_exceptions=True,
        )
        failures = [result for result in results if isinstance(result, BaseException)]
        for failure in failures:
            logger.error("Stopping a replica core failed: %s", failure)
        # ``is False`` rather than falsy: a core that reports nothing is not a
        # core that reported a failure. A core that raised is counted too -- what
        # became of its worker is exactly what it could not tell us.
        stranded = sum(1 for result in results if result is False) + len(failures)
        if stranded:
            logger.error(
                "%d of %d worker(s) could not be reaped; their device(s) are still held",
                stranded, len(results),
            )
        return not stranded

    def is_ready(self) -> bool:
        """Report whether every replica core can still serve requests."""
        return bool(self._cores) and all(core.is_ready() for core in self._cores)

    def reset_prefix_cache(self) -> int | None:
        """Clear all prefix-cache hash entries across every replica when idle."""
        if not self.is_ready():
            raise RuntimeError("Serving engine is not ready")
        if getattr(self, "_pending_tokenization", None):
            return None
        if not all(core.can_reset_prefix_cache() for core in self._cores):
            return None
        cleared = 0
        for core in self._cores:
            result = core.reset_prefix_cache()
            if result is None:
                return None
            cleared += result
        return cleared

    async def start_profile(self) -> None:
        """Start SA profiling in every replica worker."""
        results = await asyncio.gather(
            *(core.start_profile() for core in self._cores),
            return_exceptions=True,
        )
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            await asyncio.gather(
                *(core.stop_profile() for core in self._cores),
                return_exceptions=True,
            )
            raise RuntimeError(f"Failed to start profiling in a worker: {errors[0]}")

    async def stop_profile(self) -> None:
        """Flush and stop SA profiling in every replica worker."""
        results = await asyncio.gather(
            *(core.stop_profile() for core in self._cores),
            return_exceptions=True,
        )
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise RuntimeError(f"Failed to stop profiling in a worker: {errors[0]}")

    def generate_request_id(self) -> str:
        self._request_counter += 1
        return f"serving-req-{self._request_counter}"

    def pending_token_load(self) -> int:
        return sum(core.pending_token_load() for core in self._cores)

    async def generate_result(
        self,
        prompt: str,
        config: GenerateConfig | None = None,
    ) -> GenerateResult:
        """Generate one non-streaming result through the serving scheduler.

        This is the offline counterpart to :meth:`add_request`. It deliberately
        uses the same worker, scheduler, grouped-cache, and speculative-decode
        paths as online serving, which is required by distributed model
        integrations such as DeepSeek V4.
        """
        generate_config = config or GenerateConfig(stream=False)
        if generate_config.stream:
            raise ValueError("generate_result requires stream=False")

        request_id = self.generate_request_id()
        final_output: TokenOutput | None = None
        async for output in self.add_request(request_id, prompt, generate_config):
            if output.finished:
                final_output = output

        if final_output is None:
            raise RuntimeError(f"Generation for request {request_id!r} ended without a final output")
        if final_output.finish_reason == "error":
            raise RuntimeError(f"Generation failed for request {request_id!r}")

        return GenerateResult(
            text=final_output.text,
            token_ids=list(final_output.token_ids),
            finish_reason=self.normalize_finish_reason(final_output.finish_reason),
        )

    async def generate_batch(
        self,
        prompts: Sequence[str],
        config: GenerateConfig | None = None,
    ) -> list[GenerateResult]:
        """Generate non-streaming results for prompts with continuous batching."""
        generate_config = config or GenerateConfig(stream=False)
        if generate_config.stream:
            raise ValueError("generate_batch requires stream=False")
        tasks = [
            asyncio.create_task(self.generate_result(prompt, generate_config))
            for prompt in prompts
        ]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    @property
    def scheduler(self) -> Scheduler:
        return self.single_core().scheduler

    @property
    def kv_cache_manager(self) -> KvCacheManager:
        return self.single_core().kv_cache_manager

    def _tokenize_prompt_with_hashes(self, prompt: str) -> tuple[list[int], dict[str, list[bytes]] | None]:
        token_ids = self._tokenize_prompt(prompt)
        group_hashes = None
        cores = getattr(self, "_cores", None)
        if cores:
            core0 = cores[0]
            sched = getattr(core0, "scheduler", None)
            kv_mgr = getattr(core0, "kv_cache_manager", None)
            if (
                sched is not None
                and kv_mgr is not None
                and sched.config.enable_prefix_cache
                and kv_mgr.has_groups
            ):
                group_hashes = kv_mgr.compute_group_block_hashes(token_ids)
        return token_ids, group_hashes

    async def add_request(
        self,
        request_id: str,
        prompt: str,
        config,
        *,
        output_parser_spec: OutputParserSpec | None = None,
        constraint_spec: ConstraintSpec | None = None,
    ) -> AsyncGenerator[TokenOutput, None]:
        arrival_monotonic = time.monotonic()
        group_block_hashes: dict[str, list[bytes]] | None = None
        if len(prompt) >= 4096:
            pending = getattr(self, "_pending_tokenization", None)
            aborted_set = getattr(self, "_aborted_during_tokenization", None)
            if pending is not None:
                pending.add(request_id)
            aborted = False
            try:
                prompt_token_ids, group_block_hashes = await run_in_tokenize_pool(
                    self._tokenize_prompt_with_hashes, prompt,
                )
            finally:
                if pending is not None:
                    pending.discard(request_id)
                if aborted_set is not None:
                    aborted = request_id in aborted_set
                    aborted_set.discard(request_id)
            if aborted:
                return
        else:
            prompt_token_ids = self._tokenize_prompt(prompt)
        replica_idx = self._select_replica()
        self.metrics.start_request(
            replica_idx,
            request_id,
            arrival_monotonic=arrival_monotonic,
            num_prompt_tokens=len(prompt_token_ids),
            max_tokens=config.max_new_tokens,
        )
        request_load = self._estimate_request_load(prompt_token_ids, config)
        self._route_extra_load[replica_idx] += request_load
        self._request_to_replica[request_id] = replica_idx
        route_extra_active = True

        def clear_route_extra_load() -> None:
            nonlocal route_extra_active
            if not route_extra_active:
                return
            self._route_extra_load[replica_idx] = max(
                0,
                self._route_extra_load[replica_idx] - request_load,
            )
            route_extra_active = False

        terminal_output_seen = False
        try:
            core = self._cores[replica_idx]
            request_options = {}
            if group_block_hashes is not None:
                request_options["group_block_hashes"] = group_block_hashes
            if output_parser_spec is not None:
                request_options["output_parser_spec"] = output_parser_spec
            if constraint_spec is not None:
                request_options["constraint_spec"] = constraint_spec
            outputs = core.add_request(
                request_id,
                prompt,
                config,
                on_queued=clear_route_extra_load,
                prompt_token_ids=prompt_token_ids,
                **request_options,
            )
            prompt = ""
            prompt_token_ids = None
            group_block_hashes = None
            async with contextlib.aclosing(outputs):
                async for output in outputs:
                    if not self._core_records_metrics[replica_idx]:
                        self.metrics.record_output(
                            replica_idx, request_id, completion_tokens=output.completion_tokens,
                        )
                    if output.finished:
                        terminal_output_seen = True
                        if not self._core_records_metrics[replica_idx]:
                            self.metrics.finish_request(replica_idx, request_id, output.finish_reason)
                    yield output
        except (asyncio.CancelledError, GeneratorExit):
            if not terminal_output_seen:
                self.metrics.finish_request(
                    replica_idx,
                    request_id,
                    "FINISHED_ABORTED",
                )
            raise
        except BaseException:
            if not terminal_output_seen:
                self.metrics.finish_request(replica_idx, request_id, "error")
            raise
        finally:
            self._request_to_replica.pop(request_id, None)
            clear_route_extra_load()

    async def abort_request(self, request_id: str) -> None:
        pending = getattr(self, "_pending_tokenization", None)
        if pending is not None and request_id in pending:
            aborted_set = getattr(self, "_aborted_during_tokenization", None)
            if aborted_set is not None:
                aborted_set.add(request_id)
            return
        replica_idx = self._request_to_replica.get(request_id)
        if replica_idx is not None:
            await self._cores[replica_idx].abort_request(request_id)
            return
        for core in self._cores:
            await core.abort_request(request_id)

    def _select_replica(self) -> int:
        loads = [
            core.pending_token_load() + self._route_extra_load[idx]
            for idx, core in enumerate(self._cores)
        ]
        replica_count = len(self._cores)
        ordered = [
            (loads[idx], (idx - self._route_counter) % replica_count, idx)
            for idx in range(replica_count)
        ]
        replica_idx = min(ordered)[2]
        self._route_counter = (replica_idx + 1) % replica_count
        return replica_idx

    def single_core(self):
        if len(self._cores) != 1:
            raise AttributeError("scheduler and kv_cache_manager are only exposed for single-replica engines")
        return self._cores[0]

    def _tokenize_prompt(self, prompt: str) -> Sequence[int] | None:
        plan = getattr(self, "_parallel_encode_plan", None)
        prompt_token_ids = _encode_prompt_with_plan(self.tokenizer, prompt, plan)
        if not prompt_token_ids and self.tokenizer.bos_token_id is not None:
            prompt_token_ids = [self.tokenizer.bos_token_id]
        if not prompt_token_ids:
            raise ValueError("Prompt tokenization produced no tokens.")
        return prompt_token_ids

    def _estimate_request_load(self, prompt_token_ids: Sequence[int] | None, config) -> int:
        prompt_tokens = len(prompt_token_ids) if prompt_token_ids is not None else 0
        return prompt_tokens + int(getattr(config, "max_new_tokens", 0))

    @staticmethod
    def normalize_finish_reason(reason: str) -> str:
        """Map scheduler status names to the public GenerateResult values."""
        return {
            "FINISHED_EOS": "eos",
            "FINISHED_LENGTH": "length",
            "FINISHED_STOP": "stop",
            "FINISHED_ABORTED": "aborted",
        }.get(reason, reason.lower())
