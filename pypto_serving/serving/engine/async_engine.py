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
import logging
import queue
import time
import uuid
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field, replace
from typing import Callable

import msgspec

from pypto_serving.config.parallel import ParallelConfig
from pypto_serving.config.types import GenerateConfig, GenerateResult, RuntimeConfig
from pypto_serving.observability import InMemoryStatLogger, IterationStats, SchedulerStats
from pypto_serving.observability.dplb_dfx import DplbDfxConfig, DplbDfxRecorder
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.reasoning import (
    OutputParserSpec, ParsedToolCall, ToolCallDelta, create_output_parser,
)
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities, sampling_capabilities
from pypto_serving.serving.utils.env import (
    worker_init_timeout_seconds,
    worker_step_timeout_seconds,
)
from pypto_serving.serving.utils.gc_utils import freeze_gc_heap
from pypto_serving.serving.sched.scheduler import (
    Request,
    RequestStatus,
    Scheduler,
    SchedulerConfig,
    SchedulerOutput,
)
from pypto_serving.serving.server.ipc import (
    PLACEHOLDER_TOKEN,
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
# The worker's asynchronous decode lane owns two ping-pong device buffers. Keep
# the identity contract aligned with that ownership even when scheduling is sync.
_DISPATCH_EXECUTION_SLOTS = 2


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
    dplb_dfx_config: DplbDfxConfig = field(default_factory=DplbDfxConfig)

    # Scheduler / serving
    max_num_running_reqs: int = 32
    max_num_scheduled_tokens: int = 4096
    long_prefill_token_threshold: int = 2048
    engine_loop_interval: float = 0.001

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
            "PyptoQwen14BExecutor", "PyptoDeepSeekV41Executor",
        }:
            raise ValueError("HBG requires a Qwen3-14B or DeepSeek V4.1 executor")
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
            # Matches deepseek_v41 (4096) / deepseek_v41_a3 w8a8 (8192) without importing torch.
            v41_capacity = 8192 if self.executor_cls == "PyptoDeepSeekV41A3Executor" else 4096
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
    # Incremental-detokenization state (avoids re-decoding the full output each
    # step, which would be O(N^2) over a generation). detok_text is the running
    # cumulative text; the offsets bound the per-step decode window.
    detok_text: str = ""
    detok_prefix_offset: int = 0
    detok_read_offset: int = 0
    output_parser: object | None = None
    parser_detok_parts: list[str] = field(default_factory=list)
    parser_detok_prefix_offset: int = 0
    parser_detok_read_offset: int = 0
    parser_token_offset: int = 0
    parser_reasoning_parts: list[str] = field(default_factory=list)
    parser_content_parts: list[str] = field(default_factory=list)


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
        self._dplb_dfx = None
        if config.dplb_dfx_config.level != "off":
            if not config.profile_config.enabled:
                raise ValueError("DPLB DFX requires --profile")
            self._dplb_dfx = DplbDfxRecorder(
                config.dplb_dfx_config, config.profile_config.trace_file.parent, config.dp_rank,
            )
            self.kv_cache_manager.dplb_dfx = self._dplb_dfx
            self._dfx_profile_lock = asyncio.Lock()
        self._async_scheduling = self.config.resolve_async_scheduling()
        max_num_scheduled_tokens = self.config.max_num_scheduled_tokens
        if self.config.executor_cls in ("PyptoDeepSeekV41Executor", "PyptoDeepSeekV41A3Executor"):
            max_num_scheduled_tokens = min(max_num_scheduled_tokens, runtime.max_num_batched_tokens)
        scheduler_config = SchedulerConfig(
            max_num_running_reqs=self.config.max_num_running_reqs,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            max_num_scheduled_tokens_per_partition=runtime.max_num_batched_tokens_per_partition,
            long_prefill_token_threshold=self.config.long_prefill_token_threshold,
            max_prefill_tokens_per_request=runtime.max_prefill_tokens_per_request,
            prefill_chunk_alignment=runtime.prefill_chunk_alignment,
            prefill_chunk_size_choices=runtime.prefill_chunk_size_choices,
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
        # NewRequestData — prompt tokens are sent exactly once per request.
        self._worker_known_req_ids: set[str] = set()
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
        self._dispatch_instance_id = uuid.uuid4().hex[:12]
        self._pipeline_slot_generations: dict[int, int] = {}
        self._dfx_dispatch_ordinal = 0
        self._dfx_dispatch_ordinals: dict[int, int] = {}
        self._dfx_step_contexts: dict[int, dict] = {}
        # step_ids of dispatched steps whose worker StepResult has NOT yet been
        # consumed off _output_queue but whose batch was discarded (error/timeout
        # dropped the pipeline). The worker is FIFO and emits exactly one result
        # per command, so these results are still in transit and must be drained
        # and ignored before the next live result is applied — otherwise a stale
        # result would be misapplied to a later batch.
        self._discard_result_step_ids: set[int] = set()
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

    @staticmethod
    def _dfx_length_distribution(values: list[int]) -> dict:
        """Return a bounded summary while retaining the per-request lengths."""
        return dict(
            count=len(values),
            sum=sum(values),
            min=min(values) if values else 0,
            max=max(values) if values else 0,
            values=values,
        )

    def _dfx_group_snapshot(self, request_rows: list[dict]) -> list[dict]:
        """Build the logical DP-group view for one submitted StepCommand.

        The topology is known from the worker device layout.  The per-step
        rows describe only requests participating in this command; the
        ``policy_load`` field retains the allocator's complete logical owner
        view when grouped DPLB is enabled.
        """
        topology = self._dfx_topology()
        policy_groups = []
        groups_fn = getattr(self.kv_cache_manager, "_dfx_groups", None)
        if callable(groups_fn):
            try:
                policy_groups = groups_fn()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                logger.debug("Unable to snapshot DPLB policy groups", exc_info=True)
        policy_by_id = {row.get("group_id"): row for row in policy_groups}
        known_partitions = {
            row.get("cache_partition")
            for row in request_rows
            if row.get("cache_partition") is not None
        }
        if not topology and known_partitions:
            topology = [
                dict(
                    group_id=partition,
                    tp_ranks=None,
                    devices=None,
                    status="mapping_unavailable",
                )
                for partition in sorted(known_partitions)
            ]

        groups = []
        for topology_row in topology:
            group_id = topology_row.get("group_id")
            members = [
                row for row in request_rows
                if row.get("cache_partition") == group_id
            ]
            groups.append(
                dict(
                    **topology_row,
                    participating_request_ids=[row["request_id"] for row in members],
                    participating_request_count=len(members),
                    participating_logical_tokens=sum(
                        row["logical_length_after"] for row in members
                    ),
                    participating_prefill_tokens=sum(
                        row["prefill_tokens"] for row in members
                    ),
                    participating_decode_tokens=sum(
                        row["decode_tokens"] for row in members
                    ),
                    policy_load=policy_by_id.get(group_id),
                )
            )
        return groups

    def _dfx_step_request_rows(self, scheduler_output: SchedulerOutput) -> list[dict]:
        dfx = getattr(self, "_dplb_dfx", None)
        if dfx is None:
            return []
        rows = []
        for scheduled in scheduler_output.scheduled_requests:
            request = scheduled.request
            stage = "prefill" if scheduled.is_prefill else "decode"
            planned_decode_tokens = (
                scheduled.num_new_tokens + scheduled.num_speculative_tokens
                if stage == "decode" else 0
            )
            identity = dfx.request_fields(request.request_id)
            rows.append(
                dict(
                    **identity,
                    stage=stage,
                    is_prefill=scheduled.is_prefill,
                    prompt_tokens=request.num_prompt_tokens,
                    num_computed_tokens=scheduled.num_computed_tokens,
                    num_new_tokens=scheduled.num_new_tokens,
                    logical_length_before=scheduled.num_computed_tokens,
                    logical_length_after=(
                        scheduled.num_computed_tokens + scheduled.num_new_tokens
                    ),
                    optimistic_output_placeholders=request.num_output_placeholders,
                    logical_length_status=(
                        "includes_in_flight_placeholders"
                        if request.num_output_placeholders
                        else "committed_snapshot"
                    ),
                    prefill_tokens=scheduled.num_new_tokens if scheduled.is_prefill else 0,
                    decode_tokens=planned_decode_tokens,
                    speculative_budget_tokens=scheduled.num_speculative_tokens,
                    cache_partition=scheduled.cache_partition,
                    block_table_extents={
                        name: len(block_ids)
                        for name, block_ids in scheduled.block_ids_by_group.items()
                    },
                    row_extent=dict(
                        valid_rows=None,
                        padded_rows=None,
                        status="unavailable",
                        unavailable_reason="runner_prepare_not_observed",
                    ),
                )
            )
        return rows

    def _emit_dfx_step_plan(
        self,
        scheduler_output: SchedulerOutput,
        step_command: StepCommand,
        *,
        dispatch_ordinal: int,
    ) -> None:
        """Record the exact Host command submitted for one scheduling step."""
        dfx = getattr(self, "_dplb_dfx", None)
        if dfx is None or not dfx.accepting_new_events:
            return
        capture_id = dfx.capture_id
        request_rows = self._dfx_step_request_rows(scheduler_output)
        context = dict(
            capture_id=capture_id,
            dispatch_ordinal=dispatch_ordinal,
            invocation_id=step_command.invocation_id,
            execution_slot=step_command.execution_slot,
            pipeline_generation=step_command.pipeline_generation,
            requests=[
                {key: row[key] for key in (
                    "request_id", "request_uid", "admission_epoch", "identity_status", "cache_partition",
                )} for row in request_rows
            ],
        )
        stages = {row["stage"] for row in request_rows}
        prefill_lengths = [row["num_new_tokens"] for row in request_rows if row["is_prefill"]]
        decode_lengths = [row["logical_length_after"] for row in request_rows if not row["is_prefill"]]
        written = dfx.emit(
            "step_plan",
            expected_capture_id=capture_id,
            view="scheduler_planned",
            step_id=step_command.step_id,
            invocation_id=step_command.invocation_id,
            execution_slot=step_command.execution_slot,
            pipeline_generation=step_command.pipeline_generation,
            dispatch_ordinal=dispatch_ordinal,
            stage=next(iter(stages)) if len(stages) == 1 else "mixed",
            active_count=len(request_rows),
            running_count=len(self.scheduler.running),
            prefill_tokens=scheduler_output.num_prefill_tokens,
            decode_tokens=scheduler_output.num_decode_tokens,
            speculative_budget_tokens=sum(
                row["speculative_budget_tokens"] for row in request_rows
            ),
            length_distribution=dict(
                prefill=self._dfx_length_distribution(prefill_lengths),
                decode=self._dfx_length_distribution(decode_lengths),
            ),
            command_shape=dict(
                new_requests=len(step_command.new_requests),
                prefill_requests=len(step_command.prefill_requests),
                decode_requests=len(step_command.decode_requests),
                finished_requests=len(step_command.finished_request_ids),
            ),
            finished_request_ids=list(step_command.finished_request_ids),
            execution_slots=[],
            execution_slot_status="worker_prepare_not_observed",
            topology=self._dfx_topology(),
            groups=self._dfx_group_snapshot(request_rows),
            requests=request_rows,
            submission_status="submitted",
        )
        if written:
            if not hasattr(self, "_dfx_step_contexts"):
                self._dfx_step_contexts = {}
            self._dfx_step_contexts[step_command.step_id] = context

    def _emit_dfx_step_outcome(
        self,
        step_id: int,
        scheduler_output: SchedulerOutput,
        new_tokens: dict[str, int | list[int]],
        num_draft_tokens: dict[str, int] | None = None,
        prepared_work: dict | None = None,
        *,
        status: str = "completed",
        error: str | None = None,
    ) -> None:
        """Record worker completion without claiming device-level timing."""
        getattr(self, "_dfx_dispatch_ordinals", {}).pop(step_id, None)
        context = getattr(self, "_dfx_step_contexts", {}).pop(step_id, None)
        dfx = getattr(self, "_dplb_dfx", None)
        if dfx is None or not dfx.capturing:
            return
        if context is None or context["capture_id"] != dfx.capture_id:
            return
        drafts = num_draft_tokens or {}
        runtime_rows = {
            row.get("request_id"): row
            for row in (prepared_work or {}).get("request_rows", [])
            if isinstance(row, dict) and row.get("request_id") is not None
        }
        outcomes = []
        for scheduled, identity in zip(scheduler_output.scheduled_requests, context["requests"]):
            request_id = scheduled.request.request_id
            value = new_tokens.get(request_id, ())
            returned = len(value) if isinstance(value, (list, tuple)) else int(value is not None)
            proposed = int(drafts.get(request_id, 0))
            outcomes.append(
                dict(
                    **identity,
                    result_disposition=(
                        "discarded" if scheduled.request.status.is_finished
                        or scheduled.request.status is RequestStatus.PREEMPTED
                        or status != "completed" else "pending_scheduler_apply"
                    ),
                    returned_tokens=returned if status == "completed" else None,
                    speculative_proposed_tokens=proposed if status == "completed" else None,
                    speculative_accepted_tokens=(
                        max(0, returned - 1) if proposed else 0
                    ) if status == "completed" else None,
                    runtime_prepared_work=runtime_rows.get(request_id),
                )
            )
        dfx.emit(
            "step_outcome",
            expected_capture_id=context["capture_id"],
            view="worker_returned_before_scheduler_apply",
            step_id=step_id,
            invocation_id=context["invocation_id"],
            execution_slot=context["execution_slot"],
            pipeline_generation=context["pipeline_generation"],
            dispatch_ordinal=context["dispatch_ordinal"],
            status=status,
            error=error,
            prepared_work=prepared_work or {},
            requests=outcomes,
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

            logger.info("Waiting for worker to initialize model...")
            try:
                ready = await asyncio.to_thread(ready_event.wait, timeout=self._init_timeout)
                if not ready:
                    raise RuntimeError(
                        f"Worker failed to initialize within {self._init_timeout:g}s timeout; "
                        "set PYPTO_WORKER_INIT_TIMEOUT to allow more time for large checkpoints"
                    )
            except BaseException:
                await asyncio.to_thread(self._shutdown_worker, timeout=5)
                raise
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

        if self._cache_tiering is not None:
            await self._cache_tiering.start()
        # The KV-cache block pool, scheduler tables and tokenizer are now
        # resident. Freeze the engine-process heap so the GC won't rescan them
        # during serving (see gc_utils). Per-process: the worker freezes its
        # own heap separately.
        freeze_gc_heap()

        self._running = True
        self._loop_task = asyncio.create_task(self._engine_loop())
        logger.info("ReplicaEngineCore started")

    def is_ready(self) -> bool:
        """Report whether this replica can still serve requests.

        Covers the two silent deaths a route-liveness check misses: a worker
        process that exited (the engine would keep blocking on its output queue
        until SERVING_WORKER_STEP_TIMEOUT, 1200s by default), and an engine loop
        that raised with its exception never retrieved — which leaves _running
        True while nothing is ever scheduled again.
        """
        return (
            self._running
            and getattr(self, "_executor_fatal_error", None) is None
            and self._loop_task is not None
            and not self._loop_task.done()
            and self._worker_process is not None
            and self._worker_process.is_alive()
        )

    async def stop(self) -> bool:
        """Stop engine loop and worker process.

        False means the worker outlived every signal, so its devices are still
        held and the caller must not report a clean stop.
        """
        self._running = False
        await self._drain_loop_task()
        try:
            try:
                if self._cache_tiering is not None:
                    await self._cache_tiering.close()
            except BaseException:
                try:
                    await asyncio.to_thread(
                        self._shutdown_worker, timeout=WORKER_SHUTDOWN_TIMEOUT_SECONDS,
                    )
                except Exception:
                    logger.exception("Worker shutdown failed after DDR close failed; mappings remain retained")
                raise
            reaped = await asyncio.to_thread(
                self._shutdown_worker, timeout=WORKER_SHUTDOWN_TIMEOUT_SECONDS,
            )
        finally:
            dfx = getattr(self, "_dplb_dfx", None)
            if dfx is not None:
                # Engine shutdown is a terminal lifecycle boundary.  Requests
                # that have not reached the normal KV release path still need
                # an explicit diagnostic terminal event before the writer is
                # sealed, otherwise a clean process stop appears as an open
                # request in the capture manifest.
                for request_id in tuple(
                    getattr(getattr(self, "scheduler", None), "requests", {})
                ):
                    dfx.terminal(request_id, "engine_shutdown")
                await asyncio.to_thread(dfx.close)
        if reaped:
            logger.info("ReplicaEngineCore stopped")
        return reaped

    async def start_profile(
        self, capture_id: str | None = None, *, capture_host: bool = True, coordinated: bool = False,
    ) -> None:
        """Start SA profiling in this replica's worker."""
        await self._set_profile_active(True, capture_id=capture_id, capture_host=capture_host,
                                       coordinated=coordinated)

    async def stop_profile(self) -> None:
        """Flush and stop SA profiling in this replica's worker."""
        await self._set_profile_active(False)

    async def _set_profile_active(
        self, active: bool, *, capture_id: str | None = None, capture_host: bool = True,
        coordinated: bool = False,
    ) -> None:
        dfx = getattr(self, "_dplb_dfx", None)
        if dfx is None:
            await self._set_worker_profile_active(active)
            return
        async with self._dfx_profile_lock:
            if active:
                if not coordinated:
                    dfx.begin_profile_start()
            else:
                dfx.begin_profile_stop(
                    counters_end=self._dfx_counters(),
                    in_flight_step_ids=sorted(
                        sid for sid, context in self._dfx_step_contexts.items()
                        if context["capture_id"] == dfx.capture_id
                    ),
                )
            try:
                if active and capture_host:
                    self._start_host_capture(dfx, capture_id)
                await self._set_worker_profile_active(active)
            except BaseException:
                if coordinated:
                    raise
                if active:
                    dfx.finish_profile_start(failed=True)
                else:
                    dfx.finish_profile_stop(failed=True)
                await asyncio.to_thread(dfx.close)
                raise
            if active:
                dfx.emit("profile_control_ack", active=True)
                if not coordinated:
                    dfx.finish_profile_start()
            else:
                dfx.finish_profile_stop()
                await asyncio.to_thread(dfx.close)

    def _start_host_capture(self, dfx: DplbDfxRecorder, capture_id: str | None) -> None:
        started = dfx.start(
            capture_id,
            topology=self._dfx_topology(),
            policy=self.kv_cache_manager._dfx_policy(),
            settings=dict(executor=self.config.executor_cls,
                          max_model_len=self._runtime.max_seq_len,
                          max_num_seqs=self.config.max_num_running_reqs,
                          max_scheduled_tokens=self.config.max_num_scheduled_tokens,
                          speculative_tokens=self._runtime.num_speculative_tokens,
                          prefix_cache=self.config.enable_prefix_cache),
            in_flight_step_ids=sorted(
                sid for sid, context in self._dfx_step_contexts.items()
                if context["capture_id"] == capture_id
            ),
            counters_start=self._dfx_counters(),
            counter_snapshot=self._dfx_counters,
        )
        if started:
            self.kv_cache_manager.dfx_baseline()
            for request in self.scheduler.requests.values():
                if not request.status.is_finished:
                    dfx.emit("request_baseline",
                             **dfx.request_fields(request.request_id, preexisting=True),
                             status=request.status.name, prompt_tokens=request.num_prompt_tokens,
                             group_id=request.cache_partition)

    def _dfx_counters(self) -> dict | None:
        stat_logger = getattr(self, "_stat_logger", None)
        return stat_logger.snapshot() if stat_logger is not None else None

    def _dfx_topology(self) -> list[dict]:
        devices = self.config.worker_device_ids()
        count = self.kv_cache_manager.group_partition_count
        if not self.kv_cache_manager.has_groups:
            return []
        if len(devices) % count:
            return [dict(group_id=p, tp_ranks=None, devices=None, status="mapping_unavailable")
                    for p in range(count)]
        width = len(devices) // count
        return [dict(group_id=p, tp_ranks=list(range(p * width, (p + 1) * width)),
                     devices=list(devices[p * width:(p + 1) * width])) for p in range(count)]

    async def _set_worker_profile_active(self, active: bool) -> None:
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
        output_parser_spec: OutputParserSpec | None = None,
        constraint_spec: ConstraintSpec | None = None,
    ) -> AsyncGenerator[TokenOutput, None]:
        """Add a request and yield token outputs as they are generated."""
        if getattr(self, "_executor_fatal_error", None) is not None:
            raise RuntimeError(self._executor_fatal_error)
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
            )

            if request_id in self._request_contexts:
                raise ValueError(f"request {request_id!r} is already active")
            ctx = _RequestContext(
                request=request,
                stream=getattr(config, "stream", True),
                output_parser=create_output_parser(output_parser_spec, self.tokenizer),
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

        async with contextlib.aclosing(self._iterate_request_output(ctx)) as outputs:
            async for output in outputs:
                yield output

    async def _iterate_request_output(self, ctx):
        request = ctx.request
        request_id = request.request_id
        prompt_token_ids = request.prompt_token_ids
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
                        tiering = getattr(self, "_cache_tiering", None)
                        await asyncio.wait_for(
                            tiering.wait_worker_release(ctx.worker_release_done) if tiering is not None
                            else ctx.worker_release_done.wait(),
                            timeout=self._step_timeout,
                        )
                    except TimeoutError as exc:
                        raise RuntimeError(
                            f"worker request release timed out ({self._step_timeout:g}s)"
                        ) from exc
                    finished_normally = True
                    self._request_contexts.pop(request_id, None)
                    e2e = time.time() - request.arrival_time
                    n_out = len(request.output_token_ids)
                    logger.info(
                        "request %s finished: prompt=%d out=%d reason=%s e2e=%.2fs (%.1f tok/s)",
                        request_id, len(prompt_token_ids), n_out, output.finish_reason,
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
                if not ctx.terminal_output_queued:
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
        # See note in add_request's finally block: schedule worker-side cleanup.
        self._schedule_worker_free(request_id)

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
        parser = create_output_parser(output_parser_spec, self.tokenizer)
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
        ctx = _RequestContext(
            request=request,
            stream=stream,
            output_parser=parser,
            worker_release_ack=worker_release_ack,
        )
        self._request_contexts[request_id] = ctx
        self._publish_outputs([first_output], release_worker=False)
        if first_output.finished:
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
        while self._running:
            dispatched = False
            if len(self._batch_queue) < self._max_in_flight and self.scheduler.has_work():
                dispatched = self._try_dispatch_step()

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
                    applied = await self._await_and_apply_oldest()
                    if not applied:
                        continue
            elif not dispatched:
                # Nothing in flight and nothing to dispatch: flush any pending
                # frees (e.g. a just-aborted request) and idle briefly.
                await self._flush_pending_frees()
                await asyncio.sleep(self.config.engine_loop_interval)

        logger.info("Engine loop stopped")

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
        dfx = getattr(self, "_dplb_dfx", None)
        if dfx is not None and dfx.accepting_new_events:
            self._dfx_dispatch_ordinal = getattr(self, "_dfx_dispatch_ordinal", 0) + 1
            self._dfx_dispatch_ordinals[self._step_counter] = self._dfx_dispatch_ordinal
            self._emit_dfx_step_plan(
                scheduler_output,
                step_cmd,
                dispatch_ordinal=self._dfx_dispatch_ordinal,
            )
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

        self._batch_queue.append((self._step_counter, scheduler_output))
        if requires_initial_step:
            if not hasattr(self, "_initialization_steps"):
                self._initialization_steps = set()
            self._initialization_steps.add(self._step_counter)
        return True

    async def _await_and_apply_oldest(self) -> bool:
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
                raw_output = await self._get_live_result()
        except queue.Empty:
            logger.error(f"Worker response timed out ({self._step_timeout:g}s)")
            # Timeout: the failed step's own result is still in transit.
            self._handle_step_error(step_id, scheduler_output, result_pending=True,
                                    finished_ids=pending.pop(step_id, ()))
            return False

        step_result = decode_result(raw_output)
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
        self._emit_dfx_step_outcome(
            step_id,
            scheduler_output,
            new_tokens,
            step_result.num_draft_tokens,
            prepared_work=step_result.prepared_work,
        )
        with profile_span(
            "scheduler.process_step_output",
            cat="scheduler",
            args={"new_tokens": len(new_tokens)},
        ):
            self._process_step_output(scheduler_output, new_tokens, step_result.num_draft_tokens)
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

    async def _get_live_result(self) -> bytes:
        """Return the next non-discarded StepResult, draining stale ones.

        Results for batches discarded by a prior error/timeout are still in
        transit (the worker had already been sent those commands). Drain and
        drop them so a stale result is never applied to a live batch.
        """
        deadline = time.monotonic() + self._step_timeout
        while True:
            raw = await asyncio.to_thread(self._output_queue.get, timeout=max(0, deadline - time.monotonic()))
            result = decode_result(raw)
            if isinstance(result, ReleaseResult):
                self._acknowledge_worker_frees(result.request_ids, result.step_id)
                continue
            if not self._discard_result_step_ids:
                return raw
            sid = result.step_id
            if sid in self._discard_result_step_ids:
                self._discard_result_step_ids.discard(sid)
                if result.executor_fatal:
                    self._handle_executor_fatal(result.error)
                logger.info("Drained stale result for discarded step_id=%d", sid)
                continue
            return raw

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
        for req_id in finished_ids:
            self._worker_known_req_ids.discard(req_id)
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
                new_requests.append(NewRequestData(
                    request_id=req_id,
                    prompt_token_ids=list(req.prefill_token_ids),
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
                ))
                self._worker_known_req_ids.add(req_id)

            if sr.is_prefill:
                num_computed = sr.num_computed_tokens
                num_new = sr.num_new_tokens
                chunk_tokens = req.prefill_token_ids[num_computed: num_computed + num_new]
                prefill_requests.append(PrefillRequest(
                    request_id=req_id,
                    chunk_tokens=list(chunk_tokens),
                    num_computed_tokens=num_computed,
                    block_ids=list(sr.block_ids),
                    block_ids_by_group={
                        name: list(block_ids)
                        for name, block_ids in sr.block_ids_by_group.items()
                    },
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
                    block_ids=list(sr.block_ids),
                    block_ids_by_group={
                        name: list(block_ids)
                        for name, block_ids in sr.block_ids_by_group.items()
                    },
                    cache_partition=sr.cache_partition,
                ))

        execution_slot = step_id % _DISPATCH_EXECUTION_SLOTS
        generations = getattr(self, "_pipeline_slot_generations", None)
        if generations is None:
            generations = {}
            self._pipeline_slot_generations = generations
        pipeline_generation = generations.get(execution_slot, 0) + 1
        generations[execution_slot] = pipeline_generation
        instance_id = getattr(self, "_dispatch_instance_id", "legacy")
        dfx = getattr(self, "_dplb_dfx", None)
        return StepCommand(
            new_requests=new_requests,
            prefill_requests=prefill_requests,
            decode_requests=decode_requests,
            finished_request_ids=finished_ids,
            step_id=step_id,
            invocation_id=f"{instance_id}:{step_id}",
            execution_slot=execution_slot,
            pipeline_generation=pipeline_generation,
            collect_prepared_work=dfx is not None and dfx.accepting_new_events,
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
        for req_id in finished_ids:
            self._worker_known_req_ids.discard(req_id)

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
            raw_output = await self._get_live_result()
            step_result = decode_result(raw_output)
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
        self._emit_dfx_step_outcome(
            failed_step_id,
            scheduler_output,
            {},
            status="error",
            error="worker_timeout" if result_pending else "worker_step_error",
        )
        for request_id in finished_ids:
            self._schedule_worker_free(request_id)
        if result_pending:
            self._discard_result_step_ids.add(failed_step_id)
        # Any remaining in-flight batches depend on the failed step; drop them.
        # Their results are still in transit and must be drained.
        while self._batch_queue:
            sid, batch = self._batch_queue.popleft()
            getattr(self, "_initialization_steps", set()).discard(sid)
            self._emit_dfx_step_outcome(
                sid,
                batch,
                {},
                status="discarded",
                error="upstream_step_error",
            )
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

    def _process_step_output(
        self,
        scheduler_output: SchedulerOutput,
        new_tokens: dict[str, int | list[int]],
        num_draft_tokens: dict[str, int] | None = None,
    ) -> None:
        """Process worker results: update scheduler state, push tokens to request queues."""
        stat_logger = getattr(self, "_stat_logger", None)
        engine_index = getattr(self, "_engine_index", 0)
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
        if stat_logger is not None:
            iteration.num_iteration_tokens = scheduler_output.num_prefill_tokens + sum(
                output.new_token_id is not None for output in request_outputs
            )
            stat_logger.record_iteration(engine_index, iteration)
        self._record_scheduler_stats()

        self._publish_outputs(request_outputs)

    def _publish_outputs(self, request_outputs, *, release_worker=True):
        stat_logger = getattr(self, "_stat_logger", None)
        engine_index = getattr(self, "_engine_index", 0)
        for req_output in request_outputs:
            if req_output.prefill_finished:
                continue
            ctx = self._request_contexts.get(req_output.request_id)
            if ctx is None:
                continue

            if req_output.num_output_tokens is not None:
                output_count = req_output.num_output_tokens
            else:
                output_count = len(ctx.request.output_token_ids)
            previous_text = ctx.detok_text
            text = self._detokenize_incrementally(ctx, end_offset=output_count)
            text_delta = (
                text[len(previous_text) :]
                if text.startswith(previous_text)
                else ""
            )

            if (req_output.new_token_id is not None
                    and (not req_output.finished or req_output.finish_reason == "FINISHED_LENGTH")
                    and ctx.request.stop_strings
                    and output_count > ctx.request.min_tokens):
                for stop in ctx.request.stop_strings:
                    if stop and text.endswith(stop):
                        del ctx.request.output_token_ids[output_count:]
                        req_output.finished = True
                        req_output.finish_reason = "FINISHED_STOP"
                        self.scheduler.finish_request(
                            req_output.request_id, RequestStatus.FINISHED_STOP
                        )
                        self._record_scheduler_stats()
                        break

            if stat_logger is not None and req_output.new_token_id is not None:
                stat_logger.record_output(
                    engine_index,
                    req_output.request_id,
                    completion_tokens=output_count,
                )

            if req_output.finished:
                # Flush the authoritative full decode: if generation ends while a
                # multi-token character is incomplete (or a token legitimately
                # decodes to U+FFFD), the incremental path withholds that tail
                # forever. A one-shot full decode at finish guarantees the final
                # text matches the offline baseline instead of being truncated.
                text = self._finalize_detokenization(ctx)
                if release_worker:
                    self._schedule_worker_free(req_output.request_id)

            # Stop detection above operates on the original generated text.
            # Semantic parsing only changes the public presentation channels.
            reasoning = ""
            reasoning_delta = ""
            tool_call_deltas: tuple[ToolCallDelta, ...] = ()
            tool_calls: tuple[ParsedToolCall, ...] = ()
            if ctx.output_parser is not None:
                try:
                    truncated = req_output.finish_reason in ("FINISHED_LENGTH", "FINISHED_ABORTED")
                    if ctx.stream:
                        parser_text_delta = self._detokenize_parser_incrementally(ctx, end_offset=output_count)
                        token_ids = ctx.request.output_token_ids
                        delta_token_ids = token_ids[ctx.parser_token_offset : output_count]
                        ctx.parser_token_offset = output_count
                        parsed = ctx.output_parser.feed(
                            parser_text_delta,
                            delta_token_ids,
                        )
                        reasoning_delta = parsed.reasoning
                        text_delta = parsed.content
                        tool_call_deltas = parsed.tool_call_deltas

                        if req_output.finished:
                            final_parser_text = self._finalize_parser_detokenization(ctx)
                            if final_parser_text:
                                tail = ctx.output_parser.feed(final_parser_text, ())
                                reasoning_delta += tail.reasoning
                                text_delta += tail.content
                                tool_call_deltas += tail.tool_call_deltas
                            tail = ctx.output_parser.finish(truncated=truncated)
                            reasoning_delta += tail.reasoning
                            text_delta += tail.content
                            tool_call_deltas += tail.tool_call_deltas
                            tool_calls = tail.tool_calls

                        if reasoning_delta:
                            ctx.parser_reasoning_parts.append(reasoning_delta)
                        if text_delta:
                            ctx.parser_content_parts.append(text_delta)
                        if req_output.finished:
                            reasoning = "".join(ctx.parser_reasoning_parts)
                            text = "".join(ctx.parser_content_parts)
                        else:
                            reasoning = ""
                            text = ""
                    elif req_output.finished:
                        raw_text = self.tokenizer.decode(
                            ctx.request.output_token_ids,
                            skip_special_tokens=False,
                        )
                        parsed = ctx.output_parser.parse_complete(
                            raw_text,
                            ctx.request.output_token_ids,
                            truncated=truncated,
                        )
                        text = parsed.content
                        reasoning = parsed.reasoning
                        text_delta = text
                        reasoning_delta = reasoning
                        tool_calls = parsed.tool_calls
                except ValueError as exc:
                    # Parser failures are request-local presentation errors.
                    # Remove ownership before waking the consumer so its
                    # add_request() finally block cannot schedule a duplicate
                    # worker free while this loop explicitly releases state.
                    self._request_contexts.pop(req_output.request_id, None)
                    ctx.queue.put_nowait(exc)
                    self.scheduler.abort_request(req_output.request_id)
                    if release_worker:
                        self._schedule_worker_free(req_output.request_id)
                    if stat_logger is not None:
                        stat_logger.finish_request(engine_index, req_output.request_id, "error")
                    self._record_scheduler_stats()
                    logger.exception(
                        "request %s output parser failed",
                        req_output.request_id,
                    )
                    continue

            if req_output.finished and stat_logger is not None:
                stat_logger.finish_request(
                    engine_index, req_output.request_id, req_output.finish_reason,
                )

            # Non-streaming requests only need the final output: suppress
            # intermediate ones to save a queue push and HTTP-coroutine wake-up
            # per token. Detok + stop detection above still ran this step, so the
            # final text is complete.
            if not ctx.stream and not req_output.finished:
                continue

            token_output = TokenOutput(
                token_id=req_output.new_token_id,
                text=text,
                reasoning=reasoning,
                text_delta=text_delta,
                reasoning_delta=reasoning_delta,
                tool_call_deltas=tool_call_deltas,
                tool_calls=tool_calls,
                finished=req_output.finished,
                finish_reason=req_output.finish_reason,
                prompt_tokens=ctx.request.num_prompt_tokens,
                completion_tokens=output_count,
                token_ids=(
                    tuple(ctx.request.output_token_ids)
                    if req_output.finished
                    else ()
                ),
            )
            if req_output.finished:
                # Keep the context until the worker acknowledges its release;
                # otherwise the terminal consumer cannot observe the barrier.
                ctx.terminal_output_queued = True
            ctx.queue.put_nowait(token_output)

    def _detokenize_incrementally(
        self, ctx: _RequestContext, *, end_offset: int | None = None
    ) -> str:
        """Decode only the newly-completed text and append it to the running text.

        O(1) amortized per step (bounded decode window) instead of re-decoding
        the full output_token_ids every step (O(N^2) over a generation).
        Returns the cumulative decoded text so far.
        """
        (
            ctx.detok_text,
            ctx.detok_prefix_offset,
            ctx.detok_read_offset,
            _,
        ) = self._advance_detokenization(
            ctx.request.output_token_ids,
            text=ctx.detok_text,
            prefix_offset=ctx.detok_prefix_offset,
            read_offset=ctx.detok_read_offset,
            skip_special_tokens=True,
            end_offset=end_offset,
        )
        return ctx.detok_text

    def _detokenize_parser_incrementally(
        self, ctx: _RequestContext, *, end_offset: int | None = None
    ) -> str:
        """Return newly released raw text for one stateful output parser."""
        (
            _,
            ctx.parser_detok_prefix_offset,
            ctx.parser_detok_read_offset,
            delta,
        ) = self._advance_detokenization(
            ctx.request.output_token_ids,
            text="",
            prefix_offset=ctx.parser_detok_prefix_offset,
            read_offset=ctx.parser_detok_read_offset,
            skip_special_tokens=False,
            end_offset=end_offset,
        )
        if delta:
            ctx.parser_detok_parts.append(delta)
        return delta

    def _advance_detokenization(
        self,
        output_ids: Sequence[int],
        *,
        text: str,
        prefix_offset: int,
        read_offset: int,
        skip_special_tokens: bool,
        end_offset: int | None = None,
    ) -> tuple[str, int, int, str]:
        """Advance one bounded-context detokenizer and return its text delta."""
        if not output_ids:
            return text, prefix_offset, read_offset, ""

        if end_offset is None:
            end_offset = len(output_ids)
        prefix_ids = output_ids[prefix_offset:read_offset]
        new_ids = output_ids[prefix_offset:end_offset]

        def decode(token_ids: Sequence[int]) -> str:
            if skip_special_tokens:
                return self.tokenizer.decode(token_ids)
            return self.tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
            )

        prefix_text = decode(prefix_ids) if prefix_ids else ""
        new_text = decode(new_ids)
        if len(new_text) <= len(prefix_text) or new_text.endswith("�"):
            return text, prefix_offset, read_offset, ""

        delta = new_text[len(prefix_text) :]
        text += delta
        read_offset = end_offset
        prefix_offset = max(0, read_offset - 3)
        return text, prefix_offset, read_offset, delta

    def _finalize_detokenization(self, ctx: _RequestContext) -> str:
        """Return the authoritative final text for a finished request.

        The incremental path withholds a trailing U+FFFD (an incomplete
        multi-token character) waiting for a token that never arrives once
        generation stops. A single full decode of the whole output at finish
        matches the offline baseline; O(N) once per request is negligible.
        """
        output_ids = ctx.request.output_token_ids
        if not output_ids:
            return ctx.detok_text
        final_text = self.tokenizer.decode(output_ids)
        ctx.detok_text = final_text
        ctx.detok_read_offset = len(output_ids)
        ctx.detok_prefix_offset = max(0, ctx.detok_read_offset - 3)
        return final_text

    def _finalize_parser_detokenization(self, ctx: _RequestContext) -> str:
        """Flush raw parser text without changing an already streamed prefix."""
        output_ids = ctx.request.output_token_ids
        if not output_ids:
            return ""
        final_text = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=False,
        )
        streamed_text = "".join(ctx.parser_detok_parts)
        if not final_text.startswith(streamed_text):
            raise ValueError(
                "final parser detokenization changed an already emitted prefix"
            )
        delta = final_text[len(streamed_text) :]
        if delta:
            ctx.parser_detok_parts.append(delta)
        ctx.parser_detok_read_offset = len(output_ids)
        ctx.parser_detok_prefix_offset = max(
            0,
            ctx.parser_detok_read_offset - 3,
        )
        return delta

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
        process = self._worker_process
        self._worker_process = None
        self._input_queue = None
        self._output_queue = None
        self._profile_output_queue = None

        if process is None:
            # Not necessarily "nothing to do": a worker that survived an earlier
            # stop left its handle cleared behind it. start() shuts the worker
            # down when initialization fails and the caller then calls stop(),
            # so the second call must not call devices reclaimed that the first
            # one could not reclaim.
            return not self._worker_stranded

        if input_q is not None:
            with contextlib.suppress(Exception):
                # Cooperative first: the worker closes its own device context.
                input_q.put(encode_command(ShutdownCommand()))
            if self._reap(process, timeout):
                return True

        logger.warning(
            "Worker shutdown escalated to SIGTERM after cooperative shutdown exceeded %.1fs",
            timeout,
        )
        with contextlib.suppress(Exception):
            process.terminate()
        if self._reap(process, WORKER_TERM_GRACE_SECONDS):
            return True

        logger.warning(
            "Worker shutdown escalated to SIGKILL after SIGTERM exceeded %.1fs",
            WORKER_TERM_GRACE_SECONDS,
        )
        with contextlib.suppress(Exception):
            process.kill()
        if self._reap(process, WORKER_KILL_GRACE_SECONDS):
            return True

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
        self.eos_token_id = tokenizer.eos_token_id
        self.bos_token_id = tokenizer.bos_token_id
        self.parallel_config = parallel
        self._request_counter = 0
        self._route_counter = 0
        self._request_to_replica: dict[str, int] = {}
        self._route_extra_load = [0 for _ in parallel.replica_device_groups]
        self._cores: list[ReplicaEngineCore] = []
        self._core_records_metrics: list[bool] = []
        self._dfx_profile_lock = asyncio.Lock()
        self.metrics = InMemoryStatLogger(
            config.model_id,
            list(range(len(parallel.replica_device_groups))),
            max_model_len=config.runtime_config.max_seq_len,
            num_speculative_tokens=config.runtime_config.num_speculative_tokens,
        )

        if (config.dplb_dfx_config.level != "off"
                and config.dplb_dfx_config.max_bytes < len(parallel.replica_device_groups)):
            raise ValueError("DPLB DFX output budget must allow at least one byte per replica")
        for dp_rank, device_group in enumerate(parallel.replica_device_groups):
            replica_parallel = parallel.for_replica(device_group)
            dfx_config = config.dplb_dfx_config
            if dfx_config.level != "off":
                dfx_config = replace(
                    dfx_config, max_bytes=dfx_config.max_bytes // len(parallel.replica_device_groups),
                )
            replica_config = replace(
                config,
                device_id=device_group[0],
                parallel_config=replica_parallel,
                dp_rank=dp_rank,
                dplb_dfx_config=dfx_config,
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

    async def start_profile(self) -> None:
        """Start SA profiling in every replica worker."""
        async with self._dfx_profile_lock:
            recorders = [
                recorder for core in self._cores if (recorder := getattr(core, "_dplb_dfx", None)) is not None
            ]
            capture_host = bool(recorders) and not any(recorder.capturing for recorder in recorders)
            if capture_host and not all(recorder.ready_for_capture for recorder in recorders):
                raise RuntimeError("Previous DPLB Host capture is still being written; retry start_profile")
            capture_id = uuid.uuid4().hex if capture_host else None
            for recorder in recorders:
                recorder.begin_profile_start()
            failed = True
            try:
                results = await asyncio.gather(
                    *(
                        core.start_profile(capture_id, capture_host=capture_host, coordinated=True)
                        if getattr(core, "_dplb_dfx", None) is not None else core.start_profile()
                        for core in self._cores
                    ),
                    return_exceptions=True,
                )
                errors = [result for result in results if isinstance(result, BaseException)]
                if errors:
                    raise RuntimeError(f"Failed to start profiling in a worker: {errors[0]}") from errors[0]
                failed = False
            finally:
                for recorder in recorders:
                    recorder.finish_profile_start(failed=failed)
                if failed:
                    await asyncio.gather(
                        *(core.stop_profile() for core in self._cores),
                        return_exceptions=True,
                    )

    async def stop_profile(self) -> None:
        """Flush and stop SA profiling in every replica worker."""
        async with self._dfx_profile_lock:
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
        replica_idx = self._select_replica()
        prompt_token_ids = self._tokenize_prompt(prompt)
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
        prompt_token_ids = self.tokenizer.encode(prompt)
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
