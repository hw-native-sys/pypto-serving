# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

from collections import deque
import fcntl
import logging
import multiprocessing as mp
import os
import pickle
import queue
import select
import struct
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import torch

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    ExecutorFatalError,
    PrefillBatch,
    SamplingParams,
    StaleDecodeMetadata,
    StopTokenMask,
)
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.constraints.provider import ConstraintState, XGrammarProvider
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities
from pypto_serving.serving.sampling.stop_rules import blocked_token_ids
from pypto_serving.observability.decode_metrics import DecodeStepRecorder
from pypto_serving.serving.utils.gc_utils import collect_if_due, defer_full_gc, freeze_gc_heap
from pypto_serving.serving.utils.env import configure_runtime_logging
from pypto_serving.serving.server.ipc import (
    PLACEHOLDER_TOKEN,
    WORKER_INIT_FAILED,
    DecodeRequest,
    NewRequestData,
    ControlCommand,
    ControlResult,
    PrefillRequest,
    ProfileCommand,
    ProfileResult,
    ReleaseResult,
    ShutdownCommand,
    StepCommand,
    StepResult,
    decode_command,
    encode_control_result,
    encode_profile_result,
    encode_result,
)
from pypto_serving.serving.utils.prefill import pack_prefill_batch
from pypto_serving.tools.profile import configure_profiler, get_profiler, profile_span

if TYPE_CHECKING:
    from pypto_serving.serving.engine.async_engine import EngineConfig

logger = logging.getLogger(__name__)

_DECODE_PIPELINE_SLOTS = 2
_MISSING_REQUEST = object()
_DEFAULT_SAMPLING_CAPABILITIES = SamplingCapabilities()


@dataclass(frozen=True)
class _PreparedDecodeWork:
    """Owned decode slot, optionally staged ahead of device execution.

    Mixed commands reserve the slot on receipt but leave ``prepared`` unset
    until their prefill has finished on the device lane.
    """

    prepared: object | None
    buffer_slot: int
    batch: DecodeBatch | None = None
    error: str | None = None
    prefill_prepared: object | None = None
    prefill_batch: PrefillBatch | None = None


@dataclass(frozen=True)
class _PendingDecodeOutput:
    """Submitted decode ticket completed and consumed by the output lane."""

    cmd: StepCommand
    scheduled: tuple[DecodeRequest, ...]
    pending: object
    buffer_slot: int
    batch: DecodeBatch
    started_ns: int = 0


@dataclass(frozen=True)
class _PendingPrefillOutput:
    cmd: StepCommand
    scheduled: tuple[PrefillRequest, ...]
    pending: object
    buffer_slot: int
    batch: PrefillBatch | None = None


@dataclass(frozen=True)
class _CompletedStepOutput:
    """Already materialized fallback-path result."""

    result: StepResult
    buffer_slot: int | None = None


@dataclass(frozen=True)
class _DeferredFinishedRelease:
    """Finished-request release deferred onto the FIFO output lane during split decode."""

    step_id: int
    request_ids: tuple[str, ...]
    expected_cache_entries: dict[str, object]


@dataclass(frozen=True)
class _DecodeCommandFailure:
    """Malformed input forwarded through the ordered device/output lanes."""

    result: StepResult


@dataclass(frozen=True)
class _ProfileBarrier:
    """FIFO barrier that keeps profiler control ordered with output reclaim."""

    command: ProfileCommand
    completed: threading.Event


@dataclass(frozen=True)
class _ControlBarrier:
    """FIFO barrier for owner/cache control relative to device dispatch."""

    command: ControlCommand
    completed: threading.Event


@dataclass(frozen=True)
class _RegistrationBarrier:
    """Drain prior consumers before replacing an existing registration."""

    completed: threading.Event


@dataclass
class _EplbDrainBarrier:
    """Acknowledge prior output consumption without moving work to the output lane."""

    completed: threading.Event
    error: str | None = None


class WorkerProcess:
    """Dedicated process that owns a single NPU device and executes model inference.

    Architecture (single-card, extensible to multi-card by spawning multiple workers):
      Main Process  --[input_queue]--> WorkerProcess --[output_queue]--> Main Process
    """

    _decode_metrics: DecodeStepRecorder | None = None
    _eplb_attempt = 0

    def __init__(
        self,
        config: EngineConfig,
        input_queue: mp.Queue,
        output_queue: mp.Queue,
        profile_output_queue: mp.Queue | None = None,
        services_factory=None,
    ):
        self.config = config
        self._sampling_capabilities = config.sampling_capabilities()
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.profile_output_queue = profile_output_queue
        self._decode_metrics = DecodeStepRecorder.from_env()

        self._services_factory = services_factory
        self._services = None
        self._batch_builder = self._make_decode_batch
        self.executor = None
        self.sampler = None
        self.model_record = None
        self._page_size: int = 64
        # Request cache: prompt tokens + sampling params registered once per request.
        # Populated by StepCommand.new_requests; entries removed when the request finishes.
        self._req_cache: dict[str, NewRequestData] = {}
        # Latest sampled token per request. Under async scheduling the engine sends
        # PLACEHOLDER_TOKEN for a decode input it hasn't sampled yet; the worker
        # substitutes from here. Entries cleared when a request is released.
        self._last_tokens: dict[str, list[int]] = {}
        self._constraint_states: dict[str, ConstraintState] = {}
        self._accepted_output_lengths: dict[str, int] = {}
        self._xgrammar_provider: XGrammarProvider | None = None
        self._eplb_reclaim_error: str | None = None
        self._executor_fatal_error: str | None = None

    def init_device_and_model(self) -> int:
        from pypto_serving.config.types import ModelRecord
        from pypto_serving.model.common.executor.sampler import Sampler
        from pypto_serving.model.model_loader import ModelLoader

        device_ids = self.config.worker_device_ids()
        device_label = ",".join(str(device_id) for device_id in device_ids)
        pypto_build_dir = self._configure_pypto_build_dir(device_ids)
        configure_profiler(
            self.config.profile_config,
            process_name=f"serving-worker-{device_label}",
            initially_active=False,
        )
        with profile_span(
            "WorkerProcess.init_device_and_model",
            cat="worker",
            args={
                "model_id": self.config.model_id,
                "device_id": self.config.device_id,
                "device_ids": list(device_ids),
                "dp_rank": self.config.dp_rank,
                "pypto_build_dir": str(pypto_build_dir),
            },
        ):
            logger.info(
                f"Worker initializing: platform={self.config.platform}, "
                f"devices={list(device_ids)}, dp_rank={self.config.dp_rank}, "
                f"pypto_build_dir={pypto_build_dir}"
            )

            self.sampler = Sampler()

            executor_cls = self._resolve_executor_cls()
            self.executor = executor_cls(
                platform=self.config.platform,
                device_ids=device_ids,
                pypto_build_dir=str(pypto_build_dir) if pypto_build_dir is not None else None,
                **self.config.executor_kwargs,
            )

            loaded = ModelLoader().load(
                model_id=self.config.model_id,
                model_dir=self.config.model_dir,
                runtime_config=self.config.runtime_config,
            )

            self.model_record = ModelRecord(
                config=loaded.config,
                runtime=loaded.runtime_model.runtime,
                tokenizer=loaded.tokenizer,
                layer_specs=loaded.layer_specs,
                runtime_model=loaded.runtime_model,
            )

            self._page_size = loaded.runtime_model.runtime.page_size

            register_model = getattr(self.executor, "register_model", None)
            if callable(register_model):
                num_pages = register_model(self.config.model_id, self.model_record)
            else:
                raise RuntimeError("Executor has no register_model method")

            if self.config.resolve_runtime_config().kv_offload_bytes:
                from pypto_serving.serving.memory.tiering.integration import initialize_loaded
                initialize_loaded(self.executor)
            if self._services_factory is not None:
                self._services = self._services_factory(
                    self.executor.runtime_extensions(), self._req_cache.__getitem__,
                )
                self._batch_builder = self._services.wrap_batch(self._make_decode_batch)
            logger.info("Worker model loaded and ready")
            return num_pages

    def _resolve_executor_cls(self):
        if self.config.executor_cls == "PyptoDeepSeekV41A3Executor":
            from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor

            return DeepSeekV41A3PyptoExecutor
        if self.config.executor_cls == "PyptoDeepSeekV41Executor":
            from pypto_serving.serving.utils.env import v41_mock_sim_enabled

            if v41_mock_sim_enabled():
                from pypto_serving.model.deepseek_v41.mock_sim import DeepSeekV41TimedMockExecutor

                return DeepSeekV41TimedMockExecutor
            from pypto_serving.model.deepseek_v41.npu_executor import DeepSeekV41PyptoExecutor

            return DeepSeekV41PyptoExecutor
        if self.config.executor_cls == "PyptoQwen14BExecutor":
            from pypto_serving.model.qwen.npu_executor import Qwen314BPyptoExecutor

            return Qwen314BPyptoExecutor
        if self.config.executor_cls == "PyptoQwen38Executor":
            from pypto_serving.model.qwen3_8_27b.npu_executor import Qwen38PyptoExecutor

            return Qwen38PyptoExecutor
        if self.config.executor_cls == "PyptoDeepSeekV4Executor":
            from pypto_serving.model.deepseek.npu_executor import DeepSeekV4PyptoExecutor

            return DeepSeekV4PyptoExecutor
        if self.config.executor_cls == "PyptoDeepSeekV4DSparkExecutor":
            from pypto_serving.model.deepseek_dspark.npu_executor import (
                DeepSeekV4DSparkPyptoExecutor,
            )

            return DeepSeekV4DSparkPyptoExecutor
        if self.config.executor_cls == "PyptoGlm53Executor":
            from pypto_serving.model.glm53.npu_executor import Glm53PyptoExecutor

            return Glm53PyptoExecutor
        from pypto_serving.model.common.executor.executor import ModelExecutor

        return ModelExecutor

    def _configure_pypto_build_dir(self, device_ids: tuple[int, ...]) -> Path | None:
        """Namespace explicitly requested output without disabling JIT reuse by default."""
        requested = os.environ.get("PYPTO_PROG_BUILD_DIR")
        if not requested:
            return None
        base = Path(requested)
        device_label = "_".join(str(device_id) for device_id in device_ids)
        worker_dir = base / f"serving_dp{self.config.dp_rank}_d{device_label}"
        # PyPTO treats this variable as an explicit output/rebuild request.
        # Injecting a default would silently bypass both JIT cache levels.
        os.environ["PYPTO_PROG_BUILD_DIR"] = str(worker_dir)
        return worker_dir

    def busy_loop(self) -> None:
        logger.info("Worker entering busy loop")
        config = getattr(self, "config", None)
        executor = getattr(self, "executor", None)
        async_enabled = bool(config is not None and config.resolve_async_scheduling())
        with defer_full_gc() as self._idle_gc_threshold:
            if async_enabled and executor is not None and (
                executor.supports_async_decode_prepare or getattr(executor, "supports_async_prefill_reclaim", False)
            ):
                self._pipelined_busy_loop()
            else:
                self._serial_busy_loop()
        logger.info("Worker exiting")

    def _worker_is_idle(self) -> bool:
        if getattr(self, "_req_cache", None):
            return False
        cond = getattr(self, "_pending_decode_condition", None)
        if cond is None:
            return True
        with cond:
            return not (
                getattr(self, "_pending_decode_request_counts", None)
                or getattr(self, "_pending_prefill_request_counts", None)
            )

    def _next_command(self) -> bytes:
        threshold = getattr(self, "_idle_gc_threshold", None)
        if threshold is None:
            return self.input_queue.get()
        # A quiet queue alone can also mean a long prefill is in flight.
        while True:
            try:
                return self.input_queue.get(timeout=0.25)
            except queue.Empty:
                if self._worker_is_idle():
                    collect_if_due(threshold)
                    return self.input_queue.get()

    def _resolve_step_page_tables(self, cmd: StepCommand) -> None:
        """Reconstruct full grouped page tables from FIFO IPC deltas.

        Unchanged groups reuse the exact cached immutable tuple and unchanged
        requests reuse the exact cached MappingProxyType so downstream
        validators and staging tables hit O(1) identity fast paths.
        """
        tables = getattr(self, "_req_page_tables", None)
        if tables is None:
            tables = {}
            self._req_page_tables = tables
        for request_id in cmd.finished_request_ids:
            tables.pop(request_id, None)
        for new_request in cmd.new_requests:
            tables.pop(new_request.request_id, None)
        for item in (*cmd.prefill_requests, *cmd.decode_requests):
            full_groups = item.block_ids_by_group
            delta_groups = item.block_ids_delta_by_group
            if not full_groups and not delta_groups:
                continue
            slot = tables.get(item.request_id)
            if slot is None:
                req_tables: dict[str, tuple[list[int], tuple[int, ...]]] = {}
                slot = [req_tables, None]
                tables[item.request_id] = slot
            else:
                req_tables = slot[0]
            if not full_groups and slot[1] is not None and len(delta_groups) == len(req_tables):
                all_empty = True
                for delta in delta_groups.values():
                    if delta:
                        all_empty = False
                        break
                if all_empty:
                    item.block_ids_by_group = slot[1]
                    item.block_ids_delta_by_group = {}
                    continue
            changed = slot[1] is None
            resolved = {}
            for name, full_ids in full_groups.items():
                lst = list(full_ids)
                tup = tuple(lst)
                req_tables[name] = (lst, tup)
                resolved[name] = tup
                changed = True
            for name, delta in delta_groups.items():
                entry = req_tables.get(name)
                if entry is None:
                    raise RuntimeError(
                        f"Missing cached page table for request {item.request_id!r} group {name!r}"
                    )
                lst, tup = entry
                if delta:
                    lst.extend(delta)
                    tup = tuple(lst)
                    req_tables[name] = (lst, tup)
                    changed = True
                resolved[name] = tup
            if changed or len(resolved) != len(req_tables):
                proxy = MappingProxyType(resolved)
                if len(resolved) == len(req_tables):
                    slot[1] = proxy
                item.block_ids_by_group = proxy
            else:
                item.block_ids_by_group = slot[1]
            item.block_ids_delta_by_group = {}

    def _serial_busy_loop(self) -> None:
        """Original one-command-at-a-time worker path."""
        while True:
            try:
                raw: bytes = self._next_command()
            except Exception:
                break

            try:
                cmd = decode_command(raw)
            except Exception as e:
                logger.error(f"Worker failed to decode command: {e}", exc_info=True)
                self.output_queue.put(encode_result(StepResult(new_tokens={}, error=str(e))))
                continue

            if isinstance(cmd, ShutdownCommand):
                logger.info("Worker received shutdown command")
                break

            if isinstance(cmd, ProfileCommand):
                self._handle_profile_command(cmd)
                continue

            if isinstance(cmd, ControlCommand):
                self._handle_control_command(cmd)
                continue

            if getattr(self, "_executor_fatal_error", None) is None:
                try:
                    self._maintain_eplb()
                except Exception as exc:
                    logger.error("Worker EPLB maintenance failed; stopping model submissions", exc_info=True)
                    self._executor_fatal_error = f"EPLB maintenance failed: {exc}"
            if getattr(self, "_executor_fatal_error", None) is not None:
                if self._release_after_fatal(cmd):
                    self.output_queue.put(encode_result(StepResult(new_tokens={}, step_id=cmd.step_id)))
                    continue
                self.output_queue.put(encode_result(StepResult(
                    new_tokens={}, error=self._executor_fatal_error, step_id=cmd.step_id, executor_fatal=True,
                )))
                continue
            self._resolve_step_page_tables(cmd)
            self._handle_step_command(cmd)

    def _pipelined_busy_loop(self) -> None:
        """Run prepare, device dispatch, and host reclaim as three FIFO stages.

        The device lane submits steady fused-MTP work to PyPTO. It hands the
        asynchronous handle and ping-ponged output ticket to the reclaim lane,
        then immediately consumes the next prepared command.
        Prefill and lifecycle-heavy restart commands retain the serial fallback.
        """
        work_queue: queue.Queue[
            tuple[object, _PreparedDecodeWork | None, dict[str, object]]
        ] = queue.Queue(maxsize=_DECODE_PIPELINE_SLOTS)
        output_work_queue: queue.Queue[object] = queue.Queue()
        slot_ownership = [threading.Semaphore(1) for _ in range(_DECODE_PIPELINE_SLOTS)]
        self._pending_decode_condition = threading.Condition()
        self._pending_decode_request_counts: dict[str, int] = {}
        self._pending_prefill_request_counts: dict[str, int] = {}
        output_thread = threading.Thread(
            target=self._output_reclaim_loop,
            args=(output_work_queue, slot_ownership),
            name="pypto-output",
        )
        device_thread = threading.Thread(
            target=self._device_execution_loop,
            args=(work_queue, output_work_queue),
            name="pypto-device",
        )
        output_thread.start()
        device_thread.start()
        try:
            while True:
                try:
                    raw: bytes = self._next_command()
                except Exception:
                    work_queue.put((ShutdownCommand(), None, {}))
                    break
                try:
                    cmd = decode_command(raw)
                except Exception as exc:
                    logger.error("Worker failed to decode command: %s", exc, exc_info=True)
                    work_queue.put(
                        (
                            _DecodeCommandFailure(
                                StepResult(new_tokens={}, error=str(exc))
                            ),
                            None,
                            {},
                        )
                    )
                    continue
                release_cache_entries: dict[str, object] = {}
                if isinstance(cmd, StepCommand):
                    if cmd.new_requests:
                        # Only drain in-flight device/output lanes when a
                        # registration reuses an ID that is currently cached or
                        # still in flight; brand-new IDs cannot race with prior
                        # consumers.
                        with self._pending_decode_condition:
                            needs_barrier = any(
                                new_request.request_id in self._req_cache
                                or new_request.request_id in self._pending_decode_request_counts
                                or new_request.request_id in self._pending_prefill_request_counts
                                for new_request in cmd.new_requests
                            )
                        if needs_barrier:
                            barrier = _RegistrationBarrier(completed=threading.Event())
                            work_queue.put((barrier, None, {}))
                            barrier.completed.wait()
                    # Snapshot the entries this command intends to release before
                    # publishing newer registrations. Lifecycle release remains
                    # on the FIFO device lane; the snapshots prevent it from
                    # deleting a later registration that reused the same ID.
                    release_cache_entries = {
                        request_id: self._req_cache.get(request_id, _MISSING_REQUEST)
                        for request_id in cmd.finished_request_ids
                    }
                    for new_request in cmd.new_requests:
                        getattr(self, "_accepted_output_lengths", {}).pop(new_request.request_id, None)
                        self._req_cache[new_request.request_id] = new_request
                    self._resolve_step_page_tables(cmd)
                owned_slot = None
                if (
                    isinstance(cmd, StepCommand)
                    and ((cmd.prefill_requests and getattr(self.executor, "supports_async_prefill_reclaim", False))
                         or (cmd.decode_requests and self.executor.supports_device_decode_embedding))
                ):
                    # Every writer must own its slot, including the decode
                    # half of a mixed command that stages later on the device
                    # lane while this thread prepares the following command.
                    owned_slot = cmd.step_id % _DECODE_PIPELINE_SLOTS
                    slot_ownership[owned_slot].acquire()
                try:
                    prepared = (
                        self._prepare_step_command(cmd, buffer_slot=owned_slot)
                        if isinstance(cmd, StepCommand)
                        else None
                    )
                    if prepared is None and owned_slot is not None:
                        prepared = _PreparedDecodeWork(prepared=None, buffer_slot=owned_slot)
                except Exception as exc:
                    logger.error("Worker step preparation failed: %s", exc, exc_info=True)
                    prepared = _PreparedDecodeWork(
                        prepared=None,
                        buffer_slot=owned_slot if owned_slot is not None else 0,
                        batch=None,
                        error=str(exc),
                    )
                work_queue.put((cmd, prepared, release_cache_entries))
                if (
                    isinstance(cmd, StepCommand)
                    and cmd.prefill_requests
                    and owned_slot is not None
                    and getattr(self.executor, "supports_async_prefill_reclaim", False)
                    and (prepared is None or prepared.prefill_prepared is None)
                ):
                    # Synchronous prefill fallback executes on prefill_slot=0 in the
                    # device lane; wait for it to finish before preparing slot 0.
                    barrier = _RegistrationBarrier(threading.Event())
                    work_queue.put((barrier, None, {}))
                    barrier.completed.wait()
                if isinstance(cmd, ShutdownCommand):
                    break
        finally:
            device_thread.join()
            output_thread.join()

    def _device_execution_loop(
        self,
        work_queue: queue.Queue[
            tuple[object, _PreparedDecodeWork | None, dict[str, object]]
        ],
        output_work_queue: queue.Queue[object],
    ) -> None:
        """Dispatch FIFO device work without reclaiming host outputs."""
        wait_for_scratch = None
        pending_terminal_prefill_ids: tuple[str, ...] = ()
        while True:
            cmd, prepared, release_cache_entries = work_queue.get()
            if isinstance(cmd, ShutdownCommand):
                output_work_queue.put(cmd)
                return
            if isinstance(cmd, _RegistrationBarrier):
                output_work_queue.put(cmd)
                continue
            if isinstance(cmd, _DecodeCommandFailure):
                output_work_queue.put(_CompletedStepOutput(cmd.result))
                continue
            if isinstance(cmd, ProfileCommand):
                barrier = _ProfileBarrier(command=cmd, completed=threading.Event())
                output_work_queue.put(barrier)
                barrier.completed.wait()
                continue
            if isinstance(cmd, ControlCommand):
                if self._services is not None and self._services.is_host_only_command(cmd.operation):
                    self._handle_control_command(cmd)
                    continue
                barrier = _ControlBarrier(command=cmd, completed=threading.Event())
                output_work_queue.put(barrier)
                barrier.completed.wait()
                continue
            assert isinstance(cmd, StepCommand)
            if getattr(self, "_executor_fatal_error", None) is None:
                try:
                    self._maintain_eplb(output_work_queue)
                except Exception as exc:
                    logger.error("Worker EPLB maintenance failed; stopping model submissions", exc_info=True)
                    self._executor_fatal_error = f"EPLB maintenance failed: {exc}"
            if getattr(self, "_executor_fatal_error", None) is not None:
                if self._release_after_fatal(cmd, release_cache_entries):
                    output_work_queue.put(_CompletedStepOutput(StepResult(new_tokens={}, step_id=cmd.step_id),
                        buffer_slot=prepared.buffer_slot if prepared is not None else None))
                    continue
                output_work_queue.put(_CompletedStepOutput(
                    StepResult(new_tokens={}, error=self._executor_fatal_error, step_id=cmd.step_id, executor_fatal=True),
                    buffer_slot=prepared.buffer_slot if prepared is not None else None,
                ))
                continue
            try:
                split_decode = self._can_split_decode_output(cmd, prepared)
                defer_finished_release = bool(
                    split_decode and self._can_defer_finished_release_for_batch(cmd, prepared)
                    # An unregistered ID has no cache entry to fence its next
                    # dispatch. Keep its release on the FIFO device lane.
                    and _MISSING_REQUEST not in release_cache_entries.values()
                )
                if (getattr(self.executor, "supports_async_decode_reclaim", False)
                        and not split_decode):
                    with self._pending_decode_condition:
                        prior = list(self._pending_decode_request_counts)
                    self._wait_for_pending_decode_reclaims(prior)
                if not defer_finished_release:
                    self._wait_for_pending_decode_reclaims(cmd.finished_request_ids)
                accepted_lengths = getattr(self, "_accepted_output_lengths", {})
                # Both grammar and stop-token masks depend on committed output.
                self._wait_for_pending_decode_reclaims(
                    [
                        request.request_id
                        for request in cmd.decode_requests
                        if (cached := self._req_cache.get(request.request_id)) is not None
                        and (cached.constraint_spec is not None
                             or self._min_tokens_mask_active(
                                 cached,
                                 accepted_lengths.get(request.request_id, 0),
                             ))
                    ]
                )
                if pending_terminal_prefill_ids and (
                    cmd.prefill_requests or cmd.decode_requests or cmd.finished_request_ids
                ):
                    # When finalize_prefill may issue eager device copies, wait for
                    # terminal prefill reclaim before submitting the next device run
                    # while keeping prepare_prefill / prepare_decode overlapped.
                    self._wait_for_pending_prefill_reclaims(pending_terminal_prefill_ids)
                    pending_terminal_prefill_ids = ()
                if cmd.decode_requests:
                    self._wait_for_pending_prefill_reclaims(
                        [request.request_id for request in cmd.decode_requests]
                    )
                if not defer_finished_release:
                    self._wait_for_pending_prefill_reclaims(cmd.finished_request_ids)
                    self._apply_command_lifecycle(cmd, release_cache_entries)
                elif cmd.new_requests:
                    self._register_new_requests(cmd.new_requests)
                split_prefill = self._can_split_prefill_output(cmd, prepared)
                if cmd.prefill_requests and wait_for_scratch is not None:
                    # The previous ticket knows the last device reader. Its Host
                    # slot and request references remain owned by the output lane.
                    try:
                        wait_for_scratch()
                    finally:
                        wait_for_scratch = None
                elif cmd.prefill_requests and (not split_prefill or getattr(
                    self.executor, "prefill_tail_requires_reclaim_before_dispatch", False
                )):
                    with self._pending_decode_condition:
                        prior_requests = tuple(self._pending_prefill_request_counts)
                    self._wait_for_pending_prefill_reclaims(prior_requests)
            except Exception as exc:
                logger.error("Worker command preparation for dispatch failed: %s", exc, exc_info=True)
                output_work_queue.put(
                    _CompletedStepOutput(
                        self._step_failure(exc, cmd.step_id),
                        buffer_slot=prepared.buffer_slot if prepared is not None else None,
                    )
                )
                continue
            if split_prefill:
                assert prepared is not None and prepared.prefill_batch is not None
                try:
                    with profile_span("WorkerProcess.dispatch_prefill", cat="worker",
                                      args={"step_id": cmd.step_id, "buffer_slot": prepared.buffer_slot}):
                        pending = self.executor.dispatch_prepared_prefill(
                            self.model_record.runtime_model, prepared.prefill_batch,
                            prepared.prefill_prepared,
                        )
                    wait_for_scratch = getattr(pending, "wait_for_scratch", None)
                    if (
                        prepared.prefill_batch.has_terminal_chunk
                        and not getattr(self.executor, "supports_deferred_prefill_finalize", False)
                    ):
                        pending_terminal_prefill_ids = tuple(
                            pr.request_id for pr in cmd.prefill_requests
                        )
                    self._track_pending_prefill_requests(cmd.prefill_requests)
                    output_work_queue.put(_PendingPrefillOutput(
                        cmd=cmd, scheduled=tuple(cmd.prefill_requests),
                        pending=pending, buffer_slot=prepared.buffer_slot,
                        batch=prepared.prefill_batch,
                    ))
                except Exception as exc:
                    logger.error("Worker prefill dispatch failed: %s", exc, exc_info=True)
                    output_work_queue.put(_CompletedStepOutput(
                        self._step_failure(exc, cmd.step_id),
                        buffer_slot=prepared.buffer_slot,
                    ))
                continue
            if split_decode:
                assert prepared is not None and prepared.batch is not None
                try:
                    if self.executor.prepared_decode_requires_token(prepared.prepared):
                        self._wait_for_pending_decode_reclaims(
                            [request.request_id for request in cmd.decode_requests]
                        )
                    with profile_span(
                        "WorkerProcess.dispatch_decode",
                        cat="worker",
                        args={"step_id": cmd.step_id, "buffer_slot": prepared.buffer_slot},
                    ):
                        dispatch_batch = self._late_bind_prepared_decode_batch(
                            prepared,
                            tuple(cmd.decode_requests),
                        )
                        started_ns = self._decode_metrics.start() if self._decode_metrics else 0
                        model = self.model_record.runtime_model
                        try:
                            pending = self.executor.dispatch_prepared_decode(model, dispatch_batch, prepared.prepared)
                        except StaleDecodeMetadata:
                            dispatch_batch = self._late_bind_prepared_decode_batch(
                                prepared, tuple(cmd.decode_requests), force_host_token=True,
                            )
                            ticket = self.executor.prepare_decode(model, dispatch_batch, buffer_slot=prepared.buffer_slot)
                            pending = self.executor.dispatch_prepared_decode(model, dispatch_batch, ticket)
                    self._track_pending_decode_requests(cmd.decode_requests)
                    if defer_finished_release:
                        # Enqueue ahead of this step's pending decode so FIFO
                        # ordering guarantees older decodes/prefills have already
                        # reclaimed while this new decode stays in flight.
                        output_work_queue.put(
                            _DeferredFinishedRelease(
                                step_id=cmd.step_id,
                                request_ids=tuple(cmd.finished_request_ids),
                                expected_cache_entries=release_cache_entries,
                            )
                        )
                    output_work_queue.put(
                        _PendingDecodeOutput(
                            cmd=cmd,
                            scheduled=tuple(cmd.decode_requests),
                            pending=pending,
                            buffer_slot=prepared.buffer_slot,
                            batch=dispatch_batch,
                            started_ns=started_ns,
                        )
                    )
                except Exception as exc:
                    logger.error("Worker decode dispatch failed: %s", exc, exc_info=True)
                    cleanup_fatal: ExecutorFatalError | None = None
                    if defer_finished_release:
                        try:
                            self._wait_for_pending_decode_reclaims(cmd.finished_request_ids)
                            self._wait_for_pending_prefill_reclaims(cmd.finished_request_ids)
                            released = self._release_finished_request_state(
                                cmd.finished_request_ids,
                                expected_cache_entries=release_cache_entries,
                            )
                            self._publish_release(released, cmd.step_id)
                        except ExecutorFatalError as cleanup_exc:
                            logger.exception(
                                "Worker deferred release cleanup after decode dispatch failure failed"
                            )
                            cleanup_fatal = cleanup_exc
                        except Exception:
                            logger.exception(
                                "Worker deferred release cleanup after decode dispatch failure failed"
                            )
                    if cleanup_fatal is not None and not isinstance(exc, ExecutorFatalError):
                        result = self._step_failure(cleanup_fatal, cmd.step_id)
                    else:
                        result = self._step_failure(exc, cmd.step_id)
                    output_work_queue.put(
                        _CompletedStepOutput(
                            result,
                            buffer_slot=prepared.buffer_slot,
                        )
                    )
                continue
            try:
                result = self._execute_step(cmd, prepared_decode=prepared)
            except Exception as exc:
                logger.error("Worker step failed: %s", exc, exc_info=True)
                for request in cmd.decode_requests:
                    self._last_tokens.pop(request.request_id, None)
                result = self._step_failure(exc, cmd.step_id)
            output_work_queue.put(
                _CompletedStepOutput(
                    result,
                    buffer_slot=prepared.buffer_slot if prepared is not None else None,
                )
            )

    def _output_reclaim_loop(
        self,
        output_work_queue: queue.Queue[object],
        slot_ownership: list[threading.Semaphore],
    ) -> None:
        """Reclaim completed outputs and publish StepResults in dispatch order."""
        deferred_release_errors: dict[int, Exception] = {}
        while True:
            work = output_work_queue.get()
            if isinstance(work, ShutdownCommand):
                return
            if isinstance(work, _RegistrationBarrier):
                work.completed.set()
                continue
            if isinstance(work, _EplbDrainBarrier):
                work.error = getattr(self, "_eplb_reclaim_error", None)
                work.completed.set()
                continue
            if isinstance(work, _ProfileBarrier):
                try:
                    self._handle_profile_command(work.command)
                finally:
                    work.completed.set()
                continue
            if isinstance(work, _ControlBarrier):
                try:
                    self._handle_control_command(work.command)
                finally:
                    work.completed.set()
                continue
            if isinstance(work, _DeferredFinishedRelease):
                try:
                    with profile_span(
                        "WorkerProcess.release_finished",
                        cat="worker",
                        args={"step_id": work.step_id, "count": len(work.request_ids)},
                    ):
                        released = self._release_finished_request_state(
                            list(work.request_ids),
                            expected_cache_entries=work.expected_cache_entries,
                        )
                    self._publish_release(released, work.step_id)
                except Exception as exc:
                    logger.error("Worker deferred finished release failed: %s", exc, exc_info=True)
                    self._eplb_reclaim_error = str(exc)
                    if isinstance(exc, ExecutorFatalError):
                        self._executor_fatal_error = str(exc)
                    deferred_release_errors[work.step_id] = exc
                continue
            if isinstance(work, _CompletedStepOutput):
                result = work.result
                buffer_slot = work.buffer_slot
            elif isinstance(work, _PendingDecodeOutput):
                try:
                    result = self._reclaim_pending_decode(work)
                finally:
                    self._finish_pending_decode_reclaims(work.scheduled)
                release_exc = deferred_release_errors.pop(work.cmd.step_id, None)
                if release_exc is not None:
                    release_failure = self._step_failure(release_exc, work.cmd.step_id)
                    if (release_failure.executor_fatal and not result.executor_fatal) or not result.error:
                        result = release_failure
                buffer_slot = work.buffer_slot
                if result.error:
                    self._eplb_reclaim_error = result.error
            elif isinstance(work, _PendingPrefillOutput):
                try:
                    result = self._reclaim_pending_prefill(work)
                finally:
                    self._finish_pending_prefill_reclaims(work.scheduled)
                buffer_slot = work.buffer_slot
                if result.error:
                    self._eplb_reclaim_error = result.error
            else:
                raise TypeError(f"unexpected output work item: {type(work).__name__}")
            try:
                self.output_queue.put(encode_result(result))
            finally:
                if buffer_slot is not None:
                    slot_ownership[buffer_slot].release()

    def _release_after_fatal(self, cmd, expected_cache_entries=None):
        if cmd.new_requests or cmd.prefill_requests or cmd.decode_requests or not cmd.finished_request_ids:
            return False
        try:
            self._wait_for_pending_decode_reclaims(cmd.finished_request_ids)
            self._wait_for_pending_prefill_reclaims(cmd.finished_request_ids)
            released = self._release_finished_request_state(
                cmd.finished_request_ids, expected_cache_entries=expected_cache_entries)
        except Exception:
            logger.exception("Worker cleanup after fatal maintenance failed")
            return False
        self._publish_release(released, cmd.step_id)
        return True

    def _maintain_eplb(self, output_work_queue: queue.Queue[object] | None = None) -> None:
        if getattr(self.executor, "eplb_enabled", False) is not True:
            return
        model = self.model_record.runtime_model
        plan = self.executor.take_ready_eplb_plan(model)
        if plan is None:
            return
        self._eplb_attempt += 1
        pause_started = perf_counter()
        settings = getattr(self.executor, "eplb_config", None)
        deadline = pause_started + getattr(settings, "maintenance_timeout_seconds", 1.0)
        services = getattr(self, "_services", None)
        config = getattr(self, "config", None)
        role = getattr(config, "executor_kwargs", {}).get("execution_role", "mixed")
        generation = getattr(plan, "base_generation", None)
        sampled_at = getattr(plan, "sampled_at", None)
        age_ms = (monotonic() - sampled_at) * 1000 if sampled_at is not None else None
        acquired = False
        output_seconds = kv_seconds = 0.0
        maintenance_started = None
        outcome = "failed"

        def defer():
            operation = getattr(self.executor, "defer_eplb_plan", None)
            if callable(operation):
                operation(model, plan)

        try:
            if output_work_queue is not None:
                barrier = _EplbDrainBarrier(threading.Event())
                output_work_queue.put(barrier)
                drained = barrier.completed.wait(max(0, deadline - perf_counter()))
                output_seconds = perf_counter() - pause_started
                if not drained:
                    outcome = "deferred_output"
                    defer()
                    return
                if barrier.error is not None:
                    raise RuntimeError(f"EPLB output drain failed: {barrier.error}")
            if services is not None:
                waiting = perf_counter()
                acquired = services.begin_maintenance(max(0, deadline - waiting))
                kv_seconds = perf_counter() - waiting
                if not acquired:
                    outcome = "deferred_kv"
                    defer()
                    return
            current = getattr(self.executor, "eplb_plan_is_current", None)
            if callable(current) and not current(model, plan):
                outcome = "rejected_at_install"
                return
            # apply rechecks the base and quiescence immediately before writing.
            maintenance_started = perf_counter()
            if sampled_at is not None:
                age_ms = (monotonic() - sampled_at) * 1000
            self.executor.apply_eplb_plan(model, plan)
            outcome = "committed"
        except BaseException as error:
            if services is not None:
                services.end_maintenance(error)
                acquired = False
            raise
        finally:
            if acquired:
                services.end_maintenance()
            resumed = perf_counter()
            pause = resumed - pause_started
            logger.info("[eplb] maintenance role=%s base_generation=%s attempt=%d outcome=%s "
                        "start_ns=%d end_ns=%d age_ms=%s output_drain_ms=%.3f kv_wait_ms=%.3f "
                        "drain_ms=%.3f maintenance_ms=%.3f pause_ms=%.3f",
                        role, generation, self._eplb_attempt, outcome, int(pause_started * 1e9), int(resumed * 1e9),
                        f"{age_ms:.3f}" if age_ms is not None else "n/a",
                        output_seconds * 1000, kv_seconds * 1000,
                        ((maintenance_started or resumed) - pause_started) * 1000,
                        (resumed - maintenance_started) * 1000 if maintenance_started is not None else 0,
                        pause * 1000)
        record_pause = getattr(self.executor, "record_eplb_pause", None)
        if callable(record_pause):
            record_pause(model, plan, pause)

    def _track_pending_decode_requests(self, requests: list[DecodeRequest]) -> None:
        """Retain request lifecycle state until this decode is reclaimed."""
        request_ids = {request.request_id for request in requests}
        with self._pending_decode_condition:
            for request_id in request_ids:
                self._pending_decode_request_counts[request_id] = (
                    self._pending_decode_request_counts.get(request_id, 0) + 1
                )

    def _finish_pending_decode_reclaims(
        self, requests: tuple[DecodeRequest, ...]
    ) -> None:
        """Drop one pending reference per request and wake lifecycle release."""
        request_ids = {request.request_id for request in requests}
        with self._pending_decode_condition:
            for request_id in request_ids:
                count = self._pending_decode_request_counts.get(request_id, 0)
                if count <= 1:
                    self._pending_decode_request_counts.pop(request_id, None)
                else:
                    self._pending_decode_request_counts[request_id] = count - 1
            self._pending_decode_condition.notify_all()

    def _wait_for_pending_decode_reclaims(self, request_ids: list[str]) -> None:
        """Wait before releasing state still referenced by a pending decode."""
        if not request_ids:
            return
        finished = set(request_ids)
        with self._pending_decode_condition:
            self._pending_decode_condition.wait_for(
                lambda: not any(
                    request_id in self._pending_decode_request_counts
                    for request_id in finished
                )
            )

    def _track_pending_prefill_requests(self, requests: list[PrefillRequest]) -> None:
        with self._pending_decode_condition:
            for request_id in {request.request_id for request in requests}:
                self._pending_prefill_request_counts[request_id] = (
                    self._pending_prefill_request_counts.get(request_id, 0) + 1
                )

    def _finish_pending_prefill_reclaims(self, requests: tuple[PrefillRequest, ...]) -> None:
        with self._pending_decode_condition:
            for request_id in {request.request_id for request in requests}:
                count = self._pending_prefill_request_counts[request_id]
                if count == 1:
                    del self._pending_prefill_request_counts[request_id]
                else:
                    self._pending_prefill_request_counts[request_id] = count - 1
            self._pending_decode_condition.notify_all()

    def _wait_for_pending_prefill_reclaims(self, request_ids: list[str] | tuple[str, ...]) -> None:
        if not request_ids:
            return
        with self._pending_decode_condition:
            self._pending_decode_condition.wait_for(
                lambda: not any(request_id in self._pending_prefill_request_counts
                                for request_id in request_ids)
            )

    def _can_split_prefill_output(self, cmd: StepCommand, prepared: _PreparedDecodeWork | None) -> bool:
        if not (
            prepared is not None and prepared.error is None
            and prepared.prefill_prepared is not None and prepared.prefill_batch is not None
            and cmd.prefill_requests and not cmd.decode_requests
            and bool(getattr(self.executor, "supports_async_prefill_reclaim", False))
        ):
            return False
        batch = prepared.prefill_batch
        if not batch.has_terminal_chunk:
            return True
        if not bool(getattr(self.executor, "supports_async_terminal_prefill", False)):
            return False
        self._bind_prefill_sampling(batch, cmd.prefill_requests)
        return bool(
            batch.sampling_params
            and not batch.constraint_states
            and not batch.stop_token_masks
        )

    def _reclaim_pending_prefill(self, work: _PendingPrefillOutput) -> StepResult:
        try:
            with profile_span("WorkerProcess.reclaim_prefill", cat="worker",
                              args={"step_id": work.cmd.step_id}):
                prefill_result = self.executor.reclaim_prepared_prefill(work.pending)
                new_tokens: dict[str, list[int]] = {}
                if work.batch is not None and work.batch.has_terminal_chunk:
                    self._consume_prefill_result(
                        work.scheduled,
                        prefill_result,
                        work.batch,
                        self.model_record.runtime_model,
                        new_tokens,
                        defer_finalize_copy=bool(
                            getattr(self.executor, "supports_deferred_prefill_finalize", False)
                        ),
                    )
                    for req_id, tokens in new_tokens.items():
                        if tokens:
                            self._record_last_tokens(req_id, tokens)
            return StepResult(new_tokens=new_tokens, step_id=work.cmd.step_id)
        except Exception as exc:
            logger.error("Worker prefill reclaim failed: %s", exc, exc_info=True)
            return self._step_failure(exc, work.cmd.step_id)

    def _can_split_decode_output(
        self,
        cmd: StepCommand,
        prepared: _PreparedDecodeWork | None,
    ) -> bool:
        """Return whether a command is safe for independent host reclaim."""
        return bool(
            prepared is not None
            and prepared.error is None
            and prepared.prepared is not None
            and prepared.batch is not None
            and cmd.decode_requests
            and not cmd.prefill_requests
            and bool(getattr(self.executor, "supports_async_decode_reclaim", False))
            and (not cmd.new_requests or self._can_overlap_decode_join(cmd, prepared))
        )

    def _can_defer_finished_release_for_batch(
        self,
        cmd: StepCommand,
        prepared: _PreparedDecodeWork | None,
    ) -> bool:
        if not (
            cmd.finished_request_ids
            and prepared is not None
            and prepared.batch is not None
            and bool(getattr(self.executor, "supports_async_finished_release", False))
        ):
            return False
        active_decode_ids = {request.request_id for request in cmd.decode_requests}
        if any(request_id in active_decode_ids for request_id in cmd.finished_request_ids):
            return False
        can_defer = getattr(self.executor, "can_defer_finished_release", None)
        if callable(can_defer):
            return bool(can_defer(cmd.finished_request_ids, prepared.batch))
        return True

    def _can_overlap_decode_join(self, cmd, prepared):
        # A pure join consumes the imported seed and cannot alias an older
        # registration. When finished_request_ids are also present, allow
        # overlap only if the IDs are disjoint and finished release can also be
        # deferred to the FIFO output lane.
        allow = getattr(self.executor, "can_overlap_decode_join", None)
        if not callable(allow):
            return False
        if cmd.finished_request_ids:
            new_ids = {item.request_id for item in cmd.new_requests}
            if any(rid in new_ids for rid in cmd.finished_request_ids):
                return False
            if not self._can_defer_finished_release_for_batch(cmd, prepared):
                return False
        with self._pending_decode_condition:
            if any(item.request_id in self._pending_decode_request_counts for item in cmd.new_requests):
                return False
        return allow(prepared.prepared, prepared.batch, cmd.new_requests)

    def _can_defer_finished_release(
        self,
        cmd: StepCommand,
        prepared: _PreparedDecodeWork | None,
    ) -> bool:
        """Return whether finished-request release can run on the FIFO output lane."""
        return bool(
            self._can_split_decode_output(cmd, prepared)
            and self._can_defer_finished_release_for_batch(cmd, prepared)
        )

    def _step_failure(self, error: Exception, step_id: int) -> StepResult:
        """Publish permanent executor failures through the engine readiness contract."""
        fatal = isinstance(error, ExecutorFatalError)
        if fatal:
            self._executor_fatal_error = str(error)
        return StepResult(new_tokens={}, error=str(error), step_id=step_id, executor_fatal=fatal)

    def _reclaim_pending_decode(self, work: _PendingDecodeOutput) -> StepResult:
        """Materialize tokens and lifecycle updates off the device lane."""
        try:
            with profile_span(
                "WorkerProcess.reclaim_decode",
                cat="worker",
                args={"step_id": work.cmd.step_id},
            ):
                decode_result = self.executor.reclaim_prepared_decode(work.pending)
                new_tokens: dict[str, list[int]] = {}
                num_draft_tokens = self._consume_decode_result(
                    work.scheduled, decode_result, new_tokens, batch=work.batch
                )
                for req_id, tokens in new_tokens.items():
                    if tokens:
                        self._record_last_tokens(req_id, tokens)
            if self._decode_metrics:
                self._decode_metrics.record(
                    step_id=work.cmd.step_id, started_ns=work.started_ns,
                    request_ids=[r.request_id for r in work.scheduled], new_tokens=new_tokens,
                    num_draft_tokens=num_draft_tokens, mode="async",
                )
            return StepResult(
                new_tokens=new_tokens, step_id=work.cmd.step_id, num_draft_tokens=num_draft_tokens
            )
        except Exception as exc:
            logger.error("Worker decode reclaim failed: %s", exc, exc_info=True)
            return self._step_failure(exc, work.cmd.step_id)

    def _late_bind_prepared_decode_batch(
        self,
        prepared: _PreparedDecodeWork,
        scheduled: tuple[DecodeRequest, ...],
        *,
        force_host_token: bool = False,
    ) -> DecodeBatch:
        """Bind live constraints and patch a token only when the executor needs it.

        DeepSeek fused MTP finalizes persistent state during prefill, so both
        cold and steady descriptors return the early-prepared batch unchanged.
        """
        assert prepared.batch is not None
        batch = prepared.batch
        # Early prepare may precede registration on the command lane. Bind the
        # live policy states only after the command has registered the request.
        constraints = {}
        stop_masks = {}
        for request in scheduled:
            cached = self._req_cache[request.request_id]
            if cached.constraint_spec is not None:
                state = self._constraint_states.get(request.request_id)
                if state is None:
                    raise RuntimeError(f"constraint state is not registered for {request.request_id!r}")
                constraints[request.request_id] = state
            if mask := self._stop_token_mask(request.request_id):
                stop_masks[request.request_id] = mask
        if constraints or stop_masks or batch.constraint_states or batch.stop_token_masks:
            capabilities = getattr(self, "_sampling_capabilities", _DEFAULT_SAMPLING_CAPABILITIES)
            updates: dict[str, object] = {
                "constraint_states": constraints,
                "stop_token_masks": stop_masks,
            }
            if constraints and capabilities.constraint_mode != "device":
                updates["allow_device_greedy_sampling"] = False
                updates["allow_device_topk_sampling"] = False
            batch = replace(batch, **updates)
        requires_token = (
            force_host_token
            or (batch.token_ids_from_predecessor and bool(constraints or stop_masks))
            or self.executor.prepared_decode_requires_token(prepared.prepared)
        )
        if not requires_token:
            return batch
        self._wait_for_pending_decode_reclaims([request.request_id for request in scheduled])
        tokens = [self._resolve_decode_token(request) for request in scheduled]
        token_ids = torch.tensor(
            tokens,
            dtype=torch.long,
            device=self.model_record.runtime_model.runtime.device,
        ).unsqueeze(1)
        return replace(batch, token_ids=token_ids, token_ids_from_predecessor=False)

    def _handle_profile_command(self, cmd: ProfileCommand) -> None:
        """Apply a profile command and acknowledge it after the file is flushed."""
        profiler = get_profiler(initially_active=False)
        error = None
        transfer_profile = self._services.set_profile_active if self._services is not None else None
        try:
            if cmd.active:
                profiler.start()
                if callable(transfer_profile):
                    transfer_profile(True)
            else:
                try:
                    if callable(transfer_profile):
                        transfer_profile(False)
                finally:
                    profiler.stop()
            if profiler.active != cmd.active:
                error = "SA profiling is not configured in the worker process"
        except Exception as exc:
            if cmd.active:
                profiler.stop()
            error = str(exc)
            logger.error("Worker profile command failed: %s", exc, exc_info=True)

        if self.profile_output_queue is not None:
            self.profile_output_queue.put(
                encode_profile_result(ProfileResult(active=profiler.active, error=error, command_id=cmd.command_id))
            )

    def _handle_control_command(self, cmd: ControlCommand) -> None:
        """Run a PD operation at its ordered Worker control point."""
        error = None
        payload = b""
        try:
            if self._services is None:
                raise RuntimeError("worker extension control is not configured")
            payload = self._services.handle_command(cmd.operation, cmd.payload)
            if not isinstance(payload, bytes):
                raise TypeError("worker control handler must return bytes")
        except Exception as exc:
            error = str(exc)
            logger.error("Worker control failed: %s", exc, exc_info=True)
        if self.profile_output_queue is not None:
            self.profile_output_queue.put(
                encode_control_result(
                    ControlResult(
                        command_id=cmd.command_id,
                        payload=payload,
                        error=error,
                    )
                )
            )

    def _handle_step_command(self, cmd: StepCommand) -> None:
        """Handle a StepCommand and push an encoded StepResult.

        The whole body is guarded: an exception during request registration or
        device-resource release (steps 1-2) would otherwise propagate out of the
        busy loop and crash the worker. Any failure is reported back to the
        engine as an error result so the loop keeps serving.
        """
        self.output_queue.put(encode_result(self._run_step_command(cmd, None)))

    def _run_step_command(
        self,
        cmd: StepCommand,
        prepared: _PreparedDecodeWork | None,
    ) -> StepResult:
        """Apply lifecycle deltas and execute one FIFO command."""
        try:
            self._apply_command_lifecycle(cmd)
            return self._execute_step(cmd, prepared_decode=prepared)
        except Exception as e:
            logger.error(f"Worker step failed: {e}", exc_info=True)
            return self._step_failure(e, cmd.step_id)

    def _register_new_requests(self, new_requests: list[NewRequestData]) -> None:
        """Apply new-request registrations on the FIFO device lane."""
        if not hasattr(self, "_constraint_states"):
            self._constraint_states = {}
        if not hasattr(self, "_accepted_output_lengths"):
            self._accepted_output_lengths = {}
        for new_request in new_requests:
            self._last_tokens.pop(new_request.request_id, None)
            release_sampler = getattr(getattr(self, "sampler", None), "release_requests", None)
            if new_request.initial_output_tokens == 0 and callable(release_sampler):
                release_sampler([new_request.request_id])
            previous_state = self._constraint_states.pop(new_request.request_id, None)
            if previous_state is not None:
                previous_state.close()
            self._accepted_output_lengths[new_request.request_id] = new_request.initial_output_tokens
            if new_request.constraint_spec is not None:
                spec = ConstraintSpec.from_wire(new_request.constraint_spec)
                if spec.provider_id != "xgrammar":
                    raise ValueError(f"unsupported constraint provider {spec.provider_id!r}")
                if self._xgrammar_provider is None:
                    self._xgrammar_provider = XGrammarProvider(
                        self.model_record.tokenizer, self.model_record.config.vocab_size
                    )
                with profile_span("WorkerProcess.constraint_compile", cat="constraints"):
                    state = self._xgrammar_provider.compile(spec)
                try:
                    if new_request.initial_output_token_ids:
                        state.accept(new_request.initial_output_token_ids)
                except BaseException:
                    state.close()
                    raise
                self._constraint_states[new_request.request_id] = state
            self._req_cache[new_request.request_id] = new_request

    def _apply_command_lifecycle(
        self,
        cmd: StepCommand,
        expected_cache_entries: dict[str, object] | None = None,
    ) -> None:
        """Apply request release and registration on the FIFO device lane."""
        if not hasattr(self, "_constraint_states"):
            self._constraint_states = {}
        if not hasattr(self, "_accepted_output_lengths"):
            self._accepted_output_lengths = {}
        released = self._release_finished_request_state(
            cmd.finished_request_ids,
            expected_cache_entries=expected_cache_entries,
        )
        self._publish_release(released, cmd.step_id)
        self._register_new_requests(cmd.new_requests)

    def _release_finished_request_state(
        self,
        request_ids: list[str],
        *,
        expected_cache_entries: dict[str, object] | None = None,
    ) -> list[str]:
        """Release executor and worker mirrors after older device work is safe."""
        if not request_ids:
            return []
        released = []
        release_finished = getattr(self.executor, "release_finished_requests", None)
        if callable(release_finished):
            # A PD reservation may exist before registration. Retire it unless
            # a later registration already owns that formerly missing ID.
            owned = request_ids
            if expected_cache_entries is not None and (
                len(expected_cache_entries) < len(request_ids) or _MISSING_REQUEST in expected_cache_entries.values()
            ):
                owned = [rid for rid in request_ids if rid not in self._req_cache
                         or expected_cache_entries.get(rid, _MISSING_REQUEST) is not _MISSING_REQUEST]
            if owned:
                release_finished(owned)
        for req_id in request_ids:
            if expected_cache_entries is not None:
                expected = expected_cache_entries.get(req_id, _MISSING_REQUEST)
                if expected is _MISSING_REQUEST:
                    # A cancellation can arrive before this ID was registered.
                    # Acknowledge it without touching a concurrent registration.
                    released.append(req_id)
                    continue
                if self._req_cache.get(req_id) is not expected:
                    continue
            getattr(self, "_req_sampling_params", {}).pop(req_id, None)
            self._last_tokens.pop(req_id, None)
            constraint_state = getattr(self, "_constraint_states", {}).pop(req_id, None)
            if constraint_state is not None:
                constraint_state.close()
            getattr(self, "_accepted_output_lengths", {}).pop(req_id, None)
            release_sampler = getattr(
                getattr(self, "sampler", None),
                "release_requests",
                None,
            )
            if callable(release_sampler):
                release_sampler([req_id])
            # The prepare lane uses this entry to detect a previous incarnation.
            # Keep it visible until all of that incarnation's state is retired.
            self._req_cache.pop(req_id, None)
            released.append(req_id)
        return released

    def _publish_release(self, request_ids, step_id: int) -> None:
        """Send the FIFO release acknowledgement the engine's barrier waits for."""
        if request_ids:
            self.output_queue.put(encode_result(ReleaseResult(request_ids, step_id)))

    def _execute_step(
        self,
        cmd: StepCommand,
        prepared_decode: _PreparedDecodeWork | None = None,
    ) -> StepResult:
        """Execute one step using the lightweight IPC protocol."""
        runtime_model = self.model_record.runtime_model
        new_tokens: dict[str, list[int]] = {}
        num_draft_tokens: dict[str, int] = {}

        with profile_span(
            "WorkerProcess.execute_step",
            cat="worker",
            args={"prefill": len(cmd.prefill_requests), "decode": len(cmd.decode_requests)},
        ):
            if cmd.prefill_requests:
                if prepared_decode is not None and prepared_decode.error is not None:
                    raise RuntimeError(prepared_decode.error)
                max_prefill_batch = self.executor.max_prefill_batch_size
                max_prefill_tokens = getattr(self.executor, "max_prefill_tokens", None)
                if prepared_decode is not None and prepared_decode.prefill_prepared is not None:
                    # One already packed terminal (possibly mixed-length) prefill.
                    self._batch_prefill(cmd.prefill_requests, runtime_model, new_tokens,
                                        prefill_slot=prepared_decode.buffer_slot, prepared=prepared_decode)
                elif max_prefill_batch is None and max_prefill_tokens is None:
                    if prepared_decode is not None and getattr(self.executor, "supports_async_prefill_reclaim", False):
                        self._batch_prefill(cmd.prefill_requests, runtime_model, new_tokens,
                                            prefill_slot=prepared_decode.buffer_slot)
                    else:
                        self._batch_prefill(cmd.prefill_requests, runtime_model, new_tokens)
                else:
                    if max_prefill_batch is not None and max_prefill_batch <= 0:
                        raise ValueError("executor max_prefill_batch_size must be positive")
                    for chunk in self._partitioned_prefill_chunks(
                        cmd.prefill_requests,
                        max_prefill_batch,
                        max_requests_per_partition=getattr(
                            self.executor, "max_prefill_requests_per_partition", 1
                        ),
                        max_tokens_per_partition=getattr(
                            self.executor, "max_prefill_tokens_per_partition", None
                        ),
                        max_tokens=max_prefill_tokens,
                    ):
                        if prepared_decode is not None and getattr(self.executor, "supports_async_prefill_reclaim", False):
                            self._batch_prefill(chunk, runtime_model, new_tokens,
                                                prefill_slot=prepared_decode.buffer_slot)
                        else:
                            self._batch_prefill(chunk, runtime_model, new_tokens)
            if cmd.decode_requests:
                num_draft_tokens = self._batch_decode(
                    cmd.decode_requests,
                    runtime_model,
                    new_tokens,
                    prepared_decode=prepared_decode,
                    step_id=cmd.step_id,
                    prefill_requests=len(cmd.prefill_requests),
                )

        # Retain the tokens just sampled so a following pipelined decode step can
        # resolve its PLACEHOLDER_TOKEN input from the worker cache.
        for req_id, tokens in new_tokens.items():
            if tokens:
                self._record_last_tokens(req_id, tokens)

        return StepResult(new_tokens=new_tokens, step_id=cmd.step_id, num_draft_tokens=num_draft_tokens)

    def _record_last_tokens(self, request_id: str, tokens: list[int]) -> None:
        """Remember the latest sampled token for async placeholder resolution."""
        recent = self._last_tokens.get(request_id, [])
        recent.extend(int(t) for t in tokens)
        self._last_tokens[request_id] = recent[-1:]

    @staticmethod
    def _partitioned_prefill_chunks(
        scheduled: list,
        max_batch: int | None,
        *,
        max_requests_per_partition: int = 1,
        max_tokens_per_partition: int | None = None,
        max_tokens: int | None = None,
    ) -> list[list]:
        """Pack requests within the executor's batch and per-partition budgets."""
        if (max_batch is not None and max_batch <= 0) or max_requests_per_partition <= 0:
            raise ValueError("prefill batch and partition request limits must be positive")
        if max_tokens is not None:
            if max_tokens <= 0:
                raise ValueError("prefill total token limit must be positive")
            if any(len(item.chunk_tokens) > max_tokens for item in scheduled):
                raise ValueError("prefill request chunk exceeds the total token budget")
        if max_tokens_per_partition is not None:
            if max_tokens_per_partition <= 0:
                raise ValueError("prefill partition token limit must be positive")
            if any(len(item.chunk_tokens) > max_tokens_per_partition for item in scheduled):
                raise ValueError("prefill request chunk exceeds the partition token budget")
        pending = list(scheduled)
        chunks: list[list] = []
        while pending:
            chunk = []
            deferred = []
            chunk_tokens = 0
            partition_counts: dict[int, int] = {}
            partition_tokens: dict[int, int] = {}
            for item in pending:
                partition = item.cache_partition
                item_tokens = len(item.chunk_tokens)
                can_add = (
                    (max_batch is None or len(chunk) < max_batch)
                    and (max_tokens is None or chunk_tokens + item_tokens <= max_tokens)
                    and (
                        partition is None or (
                            partition_counts.get(partition, 0) < max_requests_per_partition
                            and (
                                max_tokens_per_partition is None
                                or partition_tokens.get(partition, 0) + item_tokens
                                <= max_tokens_per_partition
                            )
                        )
                    )
                )
                if can_add:
                    chunk.append(item)
                    chunk_tokens += item_tokens
                    if partition is not None:
                        partition_counts[partition] = partition_counts.get(partition, 0) + 1
                        partition_tokens[partition] = (
                            partition_tokens.get(partition, 0) + item_tokens
                        )
                else:
                    deferred.append(item)
            if not chunk:
                raise RuntimeError("unable to form a prefill dispatch chunk")
            chunks.append(chunk)
            pending = deferred
        return chunks

    @staticmethod
    def _cached_prompt_length(cached) -> int:
        prompt_length = getattr(cached, "prompt_length", None)
        if prompt_length is not None:
            return prompt_length
        return len(cached.prompt_token_ids)

    def _make_prefill_batch(self, scheduled: list[PrefillRequest], runtime_model) -> PrefillBatch:
        device = runtime_model.runtime.device
        embedding_lookup = None
        if not self.executor.supports_device_embedding:
            embedding_lookup = lambda token_ids: self.executor.lookup_embeddings(runtime_model, token_ids)
        batch = pack_prefill_batch(
            request_ids=[pr.request_id for pr in scheduled],
            token_chunks=[pr.chunk_tokens for pr in scheduled],
            seq_lens=[pr.num_computed_tokens + len(pr.chunk_tokens) for pr in scheduled],
            prompt_lens=[self._cached_prompt_length(self._req_cache[pr.request_id]) for pr in scheduled],
            prefix_cache_hit_tokens=[pr.prefix_cache_hit_tokens for pr in scheduled],
            chunk_starts=[pr.num_computed_tokens for pr in scheduled],
            device=device, embedding_lookup=embedding_lookup,
            block_ids=[pr.block_ids for pr in scheduled],
            block_ids_by_group=[pr.block_ids_by_group for pr in scheduled],
            read_block_ids_by_group=[pr.read_block_ids_by_group for pr in scheduled],
            checkpoint_ends=[pr.checkpoint_ends for pr in scheduled],
            state_write_block_ids_by_group=[pr.state_write_block_ids_by_group for pr in scheduled],
            checkpoint_block_ids_by_group=[pr.checkpoint_block_ids_by_group for pr in scheduled],
            cache_partitions=[pr.cache_partition for pr in scheduled],
        )

        if getattr(self.executor, "requires_prefill_prefix_tokens", False):
            batch.prefix_token_ids = {
                pr.request_id: tuple(self._req_cache[pr.request_id].prompt_token_ids[:pr.num_computed_tokens])
                for pr in scheduled
                if (
                    pr.num_computed_tokens
                    and pr.prefix_cache_hit_tokens
                    and pr.num_computed_tokens <= pr.prefix_cache_hit_tokens
                )
            }
        return batch

    def _bind_prefill_sampling(self, batch: PrefillBatch, scheduled: list[PrefillRequest]) -> None:
        # Grammar and accepted length exist only after the FIFO lifecycle step.
        terminal = [pr for pr, end, prompt in zip(scheduled, batch.seq_lens, batch.prompt_lens, strict=True)
                    if end >= prompt]
        batch.allow_device_greedy_sampling = self._allow_device_sampled_ids(terminal, phase="prefill")
        batch.allow_device_topk_sampling = self._allow_device_topk_sampling(terminal, phase="prefill")
        batch.constraint_states = {
            pr.request_id: state
            for pr in terminal
            if (state := getattr(self, "_constraint_states", {}).get(pr.request_id)) is not None
        }
        batch.stop_token_masks = {
            pr.request_id: mask
            for pr in terminal
            if (mask := self._stop_token_mask(pr.request_id)) is not None
        }
        capabilities = getattr(self, "_sampling_capabilities", _DEFAULT_SAMPLING_CAPABILITIES)
        if capabilities.top_p_on_device and batch.allow_device_greedy_sampling:
            batch.sampling_params = {
                pr.request_id: self._sampling_params(pr.request_id) for pr in terminal
            }

    def _batch_prefill(
        self,
        scheduled: list[PrefillRequest],
        runtime_model,
        new_tokens: dict[str, list[int]],
        prefill_slot: int | None = None,
        prepared: _PreparedDecodeWork | None = None,
    ) -> None:
        with profile_span(
            "WorkerProcess.batch_prefill",
            cat="worker",
            args={"batch_size": len(scheduled), "request_ids": [pr.request_id for pr in scheduled]},
        ):
            batch = (prepared.prefill_batch if prepared is not None
                     else self._make_prefill_batch(scheduled, runtime_model))
            assert batch is not None
            self._bind_prefill_sampling(batch, scheduled)
            allow_device_greedy_sampling = batch.allow_device_greedy_sampling
            allow_device_topk_sampling = batch.allow_device_topk_sampling
            if prepared is not None:
                prefill_result = self.executor.run_prefill_in_slot(
                    runtime_model, batch, buffer_slot=prepared.buffer_slot, prepared=prepared.prefill_prepared,
                )
            elif prefill_slot is not None and getattr(self.executor, "supports_async_prefill_reclaim", False):
                prefill_result = self.executor.run_prefill_in_slot(
                    runtime_model, batch, buffer_slot=prefill_slot,
                )
            else:
                prefill_result = self.executor.run_prefill(runtime_model, batch)

            self._consume_prefill_result(scheduled, prefill_result, batch, runtime_model, new_tokens)

    def _consume_prefill_result(
        self,
        scheduled: list[PrefillRequest] | tuple[PrefillRequest, ...],
        prefill_result,
        batch: PrefillBatch,
        runtime_model,
        new_tokens: dict[str, list[int]],
        *,
        defer_finalize_copy: bool = False,
    ) -> None:
        allow_device_greedy_sampling = batch.allow_device_greedy_sampling
        allow_device_topk_sampling = batch.allow_device_topk_sampling
        # Sample only for requests whose prefill chunk completes the prompt.
        completed_request_ids: list[str] = []
        completed_token_ids: list[int] = []
        completed_sampling_params: list[SamplingParams] = []
        for i, pr in enumerate(scheduled):
            cached = self._req_cache[pr.request_id]
            # prompt_length is the authoritative prefill length cached on registration.
            will_be_computed = pr.num_computed_tokens + len(pr.chunk_tokens)
            if will_be_computed >= self._cached_prompt_length(cached):
                logits = (
                    prefill_result.logits[i]
                    if prefill_result.logits is not None and prefill_result.logits.dim() > 1
                    else prefill_result.logits
                )
                params = self._sampling_params(pr.request_id)
                constraint_state = getattr(self, "_constraint_states", {}).get(pr.request_id)
                allowed_bitmask = self._host_constraint_bitmask(
                    constraint_state, prefill_result, allow_device_greedy_sampling,
                )
                token_id = self._sample_result_row(
                    prefill_result,
                    logits,
                    params,
                    pr.request_id,
                    i,
                    allow_device_greedy_sampling,
                    allow_device_topk_sampling=allow_device_topk_sampling,
                    allowed_token_bitmask=allowed_bitmask,
                )
                new_tokens[pr.request_id] = [token_id]
                if constraint_state is not None:
                    constraint_state.accept((token_id,))
                self._accept_output_tokens(pr.request_id, 1)
                completed_request_ids.append(pr.request_id)
                completed_token_ids.append(token_id)
                completed_sampling_params.append(params)

        # MTP and V4.1 DSpark prefill need the first sampled output token
        # to seed decode state without blocking first-token delivery on a
        # separate draft proposal pass.
        if completed_request_ids:
            if defer_finalize_copy:
                self.executor.finalize_prefill(
                    runtime_model,
                    completed_request_ids,
                    completed_token_ids,
                    completed_sampling_params,
                    defer_device_copy=True,
                )
            else:
                self.executor.finalize_prefill(
                    runtime_model,
                    completed_request_ids,
                    completed_token_ids,
                    completed_sampling_params,
                )

    def _resolve_decode_token(self, dr: DecodeRequest) -> int:
        """Return the decode input token, substituting from cache on placeholder.

        Sync scheduling sends the real ``last_token``. Async scheduling may send
        ``PLACEHOLDER_TOKEN`` when the step was built before the prior token was
        sampled; the worker then uses the most recent token it sampled.
        """
        if dr.last_token != PLACEHOLDER_TOKEN:
            return dr.last_token
        recent = self._last_tokens.get(dr.request_id)
        if not recent:
            raise RuntimeError(
                f"No cached token to resolve placeholder decode input for {dr.request_id!r}"
            )
        return recent[-1]

    def _prepare_step_command(
        self,
        cmd: StepCommand,
        *,
        buffer_slot: int | None = None,
    ) -> _PreparedDecodeWork | None:
        """Prepare prefill or decode metadata before FIFO dispatch."""
        if cmd.prefill_requests:
            if getattr(getattr(self, "executor", None), "supports_async_prefill_reclaim", False):
                if buffer_slot is None:
                    buffer_slot = cmd.step_id % _DECODE_PIPELINE_SLOTS
                scheduled = cmd.prefill_requests
                max_batch = self.executor.max_prefill_batch_size
                max_tokens = getattr(self.executor, "max_prefill_tokens", None)
                if max_batch is not None or max_tokens is not None:
                    chunks = self._partitioned_prefill_chunks(
                        scheduled, max_batch,
                        max_requests_per_partition=getattr(self.executor, "max_prefill_requests_per_partition", 1),
                        max_tokens_per_partition=getattr(self.executor, "max_prefill_tokens_per_partition", None),
                        max_tokens=max_tokens,
                    )
                    if len(chunks) != 1:
                        return _PreparedDecodeWork(prepared=None, buffer_slot=buffer_slot)
                if cmd.decode_requests or any(item.request_id in cmd.finished_request_ids for item in scheduled):
                    return _PreparedDecodeWork(prepared=None, buffer_slot=buffer_slot)
                model = self.model_record.runtime_model
                batch = self._make_prefill_batch(scheduled, model)
                with profile_span("WorkerProcess.prepare_prefill", cat="worker",
                                  args={"step_id": cmd.step_id, "buffer_slot": buffer_slot}):
                    plan = self.executor.prepare_prefill(model, batch, buffer_slot=buffer_slot)
                return _PreparedDecodeWork(prepared=None, buffer_slot=buffer_slot,
                                           prefill_prepared=plan, prefill_batch=batch)
            return None
        if not cmd.decode_requests:
            return None
        if not self.executor.supports_device_decode_embedding:
            # Placeholder tokens cannot be embedded correctly until the prior
            # device result is available. Keep this executor on the serial path.
            return None
        if self._needs_host_stop_token_mask(cmd.decode_requests, "decode"):
            return None
        # Constraints do not prevent acceptance-independent metadata preparation.
        # The device lane still waits for these requests' prior output reclaim
        # before touching matchers or drafts and staging the next mask.
        runtime_model = self.model_record.runtime_model
        if buffer_slot is None:
            buffer_slot = cmd.step_id % _DECODE_PIPELINE_SLOTS
        allow_device_greedy_sampling = self._allow_device_sampled_ids(cmd.decode_requests, phase="decode")
        allow_device_topk_sampling = self._allow_device_topk_sampling(cmd.decode_requests, phase="decode")
        # Tokens remain placeholders during early preparation. Executors with a
        # host-token dependency may patch them on the device lane; fused MTP
        # consumes persistent state finalized by the terminal-prefill command.
        batch = self._batch_builder(
            cmd.decode_requests,
            runtime_model,
            resolve_tokens=False,
            allow_device_greedy_sampling=allow_device_greedy_sampling,
            allow_device_topk_sampling=allow_device_topk_sampling,
            bind_policy=False,
        )
        batch.prepared_step_id = cmd.step_id
        batch.token_ids_from_predecessor = all(dr.last_token == PLACEHOLDER_TOKEN for dr in cmd.decode_requests)
        with profile_span(
            "WorkerProcess.prepare_decode",
            cat="worker",
            args={"step_id": cmd.step_id, "buffer_slot": buffer_slot},
        ):
            prepared = self.executor.prepare_decode(
                runtime_model,
                batch,
                buffer_slot=buffer_slot,
            )
        return _PreparedDecodeWork(prepared=prepared, buffer_slot=buffer_slot, batch=batch)

    def _sampling_params_for(self, request_id: str, cached) -> SamplingParams:
        """Return a cached SamplingParams for the active NewRequestData registration."""
        cache = getattr(self, "_req_sampling_params", None)
        if cache is None:
            cache = {}
            self._req_sampling_params = cache
        entry = cache.get(request_id)
        if entry is not None and entry[0] is cached:
            return entry[1]
        params = SamplingParams(
            temperature=cached.temperature,
            top_p=cached.top_p,
            top_k=cached.top_k,
            seed=cached.seed,
        )
        cache[request_id] = (cached, params)
        return params

    def _make_decode_batch(
        self,
        scheduled: list[DecodeRequest],
        runtime_model,
        *,
        resolve_tokens: bool,
        allow_device_greedy_sampling: bool,
        allow_device_topk_sampling: bool,
        bind_policy: bool = True,
    ) -> DecodeBatch:
        """Build a decode batch snapshot, optionally resolving prior output tokens."""
        device = runtime_model.runtime.device
        decode_tokens = (
            [self._resolve_decode_token(dr) for dr in scheduled]
            if resolve_tokens
            else [0] * len(scheduled)
        )
        decode_token_tensor = torch.tensor(decode_tokens, dtype=torch.long, device=device)
        if self.executor.supports_device_decode_embedding:
            decode_embeddings = None
        else:
            decode_embeddings = self.executor.lookup_embeddings(runtime_model, decode_token_tensor)
        req_cache = self._req_cache
        cached_reqs = tuple(req_cache[dr.request_id] for dr in scheduled)
        return DecodeBatch(
            request_ids=[dr.request_id for dr in scheduled],
            request_generations=cached_reqs,
            token_ids=decode_token_tensor.unsqueeze(1),
            hidden_states=decode_embeddings,
            seq_lens=torch.tensor(
                [dr.seq_len for dr in scheduled], dtype=torch.int32, device=device
            ),
            allow_device_greedy_sampling=allow_device_greedy_sampling,
            allow_device_topk_sampling=allow_device_topk_sampling,
            sampling_params=[
                self._sampling_params_for(dr.request_id, cached)
                for dr, cached in zip(scheduled, cached_reqs)
            ],
            block_ids=[dr.block_ids for dr in scheduled],
            block_ids_by_group=[dr.block_ids_by_group for dr in scheduled],
            cache_partitions=[dr.cache_partition for dr in scheduled],
            constraint_states={
                dr.request_id: state
                for dr in scheduled
                if (state := getattr(self, "_constraint_states", {}).get(dr.request_id)) is not None
            } if bind_policy else {},
            stop_token_masks={
                dr.request_id: mask
                for dr in scheduled
                if (mask := self._stop_token_mask(dr.request_id)) is not None
            } if bind_policy else {},
        )

    def _batch_decode(
        self,
        scheduled: list[DecodeRequest],
        runtime_model,
        new_tokens: dict[str, list[int]],
        prepared_decode: _PreparedDecodeWork | None = None,
        step_id: int = 0,
        prefill_requests: int = 0,
    ) -> dict[str, int]:
        with profile_span(
            "WorkerProcess.batch_decode",
            cat="worker",
            args={"batch_size": len(scheduled), "request_ids": [dr.request_id for dr in scheduled]},
        ):
            allow_device_greedy_sampling = self._allow_device_sampled_ids(scheduled, phase="decode")
            allow_device_topk_sampling = self._allow_device_topk_sampling(scheduled, phase="decode")

            batch = self._batch_builder(
                scheduled,
                runtime_model,
                resolve_tokens=True,
                allow_device_greedy_sampling=allow_device_greedy_sampling,
                allow_device_topk_sampling=allow_device_topk_sampling,
            )
            if prepared_decode is None:
                started_ns = self._decode_metrics.start() if self._decode_metrics else 0
                decode_result = self.executor.run_decode(runtime_model, batch)
            else:
                if prepared_decode.error is not None:
                    raise RuntimeError(prepared_decode.error)
                batch.prepared_step_id = step_id
                prepared = prepared_decode.prepared
                if prepared is None:
                    # Prefill has now completed. Stage the mixed command's
                    # decode into its reserved slot instead of run_decode's
                    # default slot, which may belong to a prepared future step.
                    prepared = self.executor.prepare_decode(
                        runtime_model,
                        batch,
                        buffer_slot=prepared_decode.buffer_slot,
                    )
                started_ns = self._decode_metrics.start() if self._decode_metrics else 0
                try:
                    decode_result = self.executor.run_prepared_decode(runtime_model, batch, prepared)
                except StaleDecodeMetadata:
                    prepared = self.executor.prepare_decode(
                        runtime_model, batch, buffer_slot=prepared_decode.buffer_slot,
                    )
                    decode_result = self.executor.run_prepared_decode(runtime_model, batch, prepared)
            num_draft_tokens = self._consume_decode_result(scheduled, decode_result, new_tokens, batch=batch)
            if self._decode_metrics:
                self._decode_metrics.record(
                    step_id=step_id, started_ns=started_ns,
                    request_ids=[r.request_id for r in scheduled], new_tokens=new_tokens,
                    num_draft_tokens=num_draft_tokens,
                    mode="sync_prepared" if prepared_decode is not None else "sync_unprepared",
                    prefill_requests=prefill_requests,
                )
            return num_draft_tokens

    def _consume_decode_result(
        self,
        scheduled: tuple[DecodeRequest, ...] | list[DecodeRequest],
        decode_result: DecodeResult,
        new_tokens: dict[str, list[int]],
        *,
        batch: DecodeBatch | None = None,
    ) -> dict[str, int]:
        """Convert a runner result to tokens on either serial or reclaim lane."""
        if decode_result.accepted_token_ids is not None:
            for i, dr in enumerate(scheduled):
                tokens = list(decode_result.accepted_token_ids[i])
                constraint_state = getattr(self, "_constraint_states", {}).get(dr.request_id)
                if constraint_state is not None:
                    constraint_state.accept(tokens)
                self._accept_output_tokens(dr.request_id, len(tokens))
                new_tokens[dr.request_id] = tokens
            if decode_result.num_draft_tokens is None:
                return {}
            return {
                dr.request_id: count
                for dr, count in zip(scheduled, decode_result.num_draft_tokens, strict=True)
            }
        if batch is None:
            raise RuntimeError("decode sampling requires the dispatched batch")
        allow_device_greedy_sampling = batch.allow_device_greedy_sampling
        allow_device_topk_sampling = batch.allow_device_topk_sampling
        for i, dr in enumerate(scheduled):
            logits = None
            if decode_result.logits is not None:
                logits = (
                    decode_result.logits[i]
                    if decode_result.logits.dim() > 1
                    else decode_result.logits
                )
            params = self._sampling_params(dr.request_id)
            constraint_state = getattr(self, "_constraint_states", {}).get(dr.request_id)
            allowed_bitmask = self._host_constraint_bitmask(
                constraint_state, decode_result, allow_device_greedy_sampling,
            )
            token_id = self._sample_result_row(
                decode_result,
                logits,
                params,
                dr.request_id,
                i,
                allow_device_greedy_sampling,
                allow_device_topk_sampling=allow_device_topk_sampling,
                allowed_token_bitmask=allowed_bitmask,
            )
            new_tokens[dr.request_id] = [token_id]
            if constraint_state is not None:
                constraint_state.accept((token_id,))
            self._accept_output_tokens(dr.request_id, 1)
        return {}

    def close(self) -> None:
        """Release executor-owned runtime and device resources."""
        for constraint_state in getattr(self, "_constraint_states", {}).values():
            constraint_state.close()
        if hasattr(self, "_constraint_states"):
            self._constraint_states.clear()
        if hasattr(self, "_accepted_output_lengths"):
            self._accepted_output_lengths.clear()
        executor = self.executor
        self.executor = None
        if executor is None:
            return

        close = getattr(executor, "close", None)
        if callable(close):
            close()

    @staticmethod
    def _host_constraint_bitmask(
        constraint_state: ConstraintState | None,
        result,
        allow_device_sampled: bool,
    ):
        if constraint_state is None:
            return None
        if allow_device_sampled and getattr(result, "sampled_token_ids", None) is not None:
            return None
        _, rows = constraint_state.plan_draft_rows(())
        return rows[0]

    def _sample_result_row(
        self,
        result,
        logits: torch.Tensor | None,
        params: SamplingParams,
        request_id: str,
        row_idx: int,
        allow_device_sampled: bool,
        allow_device_topk_sampling: bool,
        *,
        allowed_token_bitmask=None,
    ) -> int:
        """Return a sampled token from executor output, falling back to host sampling."""
        sampled = getattr(result, "sampled_token_ids", None)
        if allow_device_sampled and sampled is not None:
            flat = sampled.view(-1)
            if flat.numel() <= row_idx:
                raise ValueError(
                    f"sampled_token_ids has {flat.numel()} rows, expected row {row_idx}"
                )
            return int(flat[row_idx].item())
        candidates = getattr(result, "sampling_candidates", None)
        if allow_device_topk_sampling and candidates is not None:
            return self.sampler.sample_from_candidates(
                candidates,
                row_idx,
                params,
                request_id,
            )
        if logits is None or logits.numel() == 0:
            raise ValueError("host sampling requires logits when device sampling is unavailable")
        if allowed_token_bitmask is not None:
            return self.sampler.sample(
                logits, params, request_id, allowed_token_bitmask=allowed_token_bitmask,
            )
        return self.sampler.sample(logits, params, request_id)

    def _accept_output_tokens(self, request_id: str, count: int) -> None:
        lengths = getattr(self, "_accepted_output_lengths", {})
        if request_id in lengths:
            lengths[request_id] += count

    @staticmethod
    def _min_tokens_mask_active(cached: NewRequestData, accepted_count: int) -> bool:
        has_eos = cached.eos_token_id is not None or bool(cached.eos_token_ids)
        return has_eos and accepted_count < cached.min_tokens

    def _stop_token_mask(self, request_id: str) -> StopTokenMask | None:
        cached = self._req_cache[request_id]
        if cached.min_tokens <= 0 or (cached.eos_token_id is None and not cached.eos_token_ids):
            return None
        lengths = getattr(self, "_accepted_output_lengths", {})
        if request_id not in lengths:
            raise RuntimeError(f"accepted output length is not registered for {request_id!r}")
        if not self._min_tokens_mask_active(cached, lengths[request_id]):
            return None
        remaining = cached.min_tokens - lengths[request_id]
        primary = () if cached.eos_token_id is None else (cached.eos_token_id,)
        all_eos = tuple(dict.fromkeys(primary + (cached.eos_token_ids or ())))
        stop_ids = blocked_token_ids(all_eos, remaining)
        return StopTokenMask(stop_ids, remaining) if stop_ids else None

    def _sampling_params(self, request_id: str) -> SamplingParams:
        cached = self._req_cache[request_id]
        mask = self._stop_token_mask(request_id)
        forbidden = mask.stop_token_ids if mask is not None else ()
        return SamplingParams(
            temperature=cached.temperature, top_p=cached.top_p,
            top_k=cached.top_k, seed=cached.seed,
            forbidden_token_ids=forbidden,
        )

    def _needs_host_stop_token_mask(
        self, scheduled: list, phase: Literal["prefill", "decode"]
    ) -> bool:
        capabilities = getattr(self, "_sampling_capabilities", _DEFAULT_SAMPLING_CAPABILITIES)
        if capabilities.stop_mask_on_device(phase):
            return False
        # Early preparation can precede FIFO registration; assume zero output until then.
        lengths = getattr(self, "_accepted_output_lengths", {})
        return any(
            self._min_tokens_mask_active(
                self._req_cache[item.request_id], lengths.get(item.request_id, 0)
            )
            for item in scheduled
        )

    def _has_scheduled_constraints(self, scheduled: list) -> bool:
        constraints = getattr(self, "_constraint_states", {})
        return any(
            item.request_id in constraints
            or getattr(self._req_cache.get(item.request_id), "constraint_spec", None) is not None
            for item in scheduled
        )

    def _allow_device_topk_sampling(
        self, scheduled: list, *, phase: Literal["prefill", "decode"]
    ) -> bool:
        """Return whether a scheduled batch can use executor top-k candidates."""
        if not scheduled:
            return False
        max_device_topk = self.executor.device_topk_sampling_k
        if self._needs_host_stop_token_mask(scheduled, phase):
            return False
        if self._has_scheduled_constraints(scheduled):
            return False
        cached_requests = [self._req_cache[item.request_id] for item in scheduled]
        return (
            max_device_topk > 0
            and all(request.temperature > 0.0 for request in cached_requests)
            and all(request.top_k is not None for request in cached_requests)
            and all(request.top_k > 0 for request in cached_requests)
            and all(request.top_k <= max_device_topk for request in cached_requests)
        )

    def _allow_device_sampled_ids(
        self, scheduled: list, *, phase: Literal["prefill", "decode"]
    ) -> bool:
        """Return whether the executor can perform every request's sampling policy."""
        if not scheduled:
            return False
        if not self.executor.supports_device_sampling:
            return False
        if self._needs_host_stop_token_mask(scheduled, phase):
            return False
        capabilities = getattr(self, "_sampling_capabilities", _DEFAULT_SAMPLING_CAPABILITIES)
        if capabilities.constraint_mode != "device" and self._has_scheduled_constraints(scheduled):
            return False
        if capabilities.top_p_on_device:
            return True
        requests = [self._req_cache[item.request_id] for item in scheduled]
        return all(
            request.temperature <= 0.0
            or (
                getattr(self.executor, "supports_device_stochastic_sampling", False)
                and request.top_p >= 1.0
            )
            for request in requests
        )


def _worker_entry(
    config: EngineConfig,
    input_queue: mp.Queue,
    output_queue: mp.Queue,
    ready_event,
    cache_capacity,
    profile_output_queue: mp.Queue | None = None,
    services_factory=None,
):
    """Entry point for the worker subprocess."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Restore default SIGTERM handling so spawned workers do not inherit SIG_IGN
    # from an isolated EngineCore / PD Decode core parent and still respond to
    # escalated process.terminate().
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    # Spawned workers do not inherit the parent's logging config; configure a
    # stderr handler so per-stage progress logs (weight load, preflight) are
    # visible alongside kernel/perf output.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    configure_runtime_logging()

    worker = None
    initialized = False
    try:
        worker = WorkerProcess(config, input_queue, output_queue, profile_output_queue, services_factory)
        num_pages = worker.init_device_and_model()
        sizes = worker.executor.cache_group_sizes(config.model_id)
        groups = config.resolve_runtime_config().kv_cache_groups
        if sizes and set(sizes) != {group.name for group in groups}:
            raise ValueError("executor must report capacity for every cache group")
        if sizes and (any(type(size) is not int or size <= 0 for size in sizes.values())
                      or sizes[groups[0].name] != num_pages):
            raise ValueError("invalid executor cache group capacities")
        for index, group in enumerate(groups, 1):
            cache_capacity[index] = sizes.get(group.name, 0)
        cache_capacity[0] = num_pages
        async_cap_index = 1 + len(groups)
        if len(cache_capacity) > async_cap_index:
            cache_capacity[async_cap_index] = (
                1 if bool(getattr(worker.executor, "supports_async_decode_prepare", False)) else 0
            )
        prefix_cap_index = 2 + len(groups)
        if len(cache_capacity) > prefix_cap_index:
            cache_capacity[prefix_cap_index] = (
                1 if bool(getattr(worker.executor, "requires_prefill_prefix_tokens", False)) else 0
            )
        # Model weights, compiled kernels and KV-cache objects are now resident.
        # Freeze them so the GC won't rescan them during decode (avoids
        # multi-ms gen2 pauses landing mid-step). Must happen in this process:
        # gc.freeze() does not cross the spawn boundary.
        freeze_gc_heap()
        initialized = True
        ready_event.set()
        worker.busy_loop()
    except Exception as e:
        logger.error(f"Worker process failed: {e}", exc_info=True)
        if not initialized:
            cache_capacity[0] = WORKER_INIT_FAILED
            output_queue.put(f"{type(e).__name__}: {e}")
            ready_event.set()
    finally:
        try:
            if worker is not None:
                worker.close()
        except Exception:
            logger.exception("Worker process cleanup failed")
        get_profiler(initially_active=False).stop()


_F_SETPIPE_SZ = 1031
_PIPE_BUFFER_BYTES = 1 << 20
_PIPE_FRAME_HEADER = struct.Struct("!I")


class _DirectPipeQueue:
    """Drop-in unidirectional queue over ``multiprocessing.Pipe``.

    Uses a non-blocking direct ``os.write`` fast path (zero feeder-thread GIL
    overhead in the normal case), falls back to a lazy daemon drainer thread if
    the kernel pipe buffer ever fills so the asyncio event loop never blocks,
    supports bounded ``put(..., timeout=...)`` for cooperative shutdown, and
    exposes ``recv_fd()`` so asyncio can wait via ``add_reader``.
    """

    def __init__(self, recv_conn, send_conn) -> None:
        self._recv = recv_conn
        self._send = send_conn
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        self._send_lock = threading.Lock()
        self._send_cond = threading.Condition(self._send_lock)
        self._recv_lock = threading.Lock()
        self._pending: deque[memoryview] = deque()
        self._drain_thread: threading.Thread | None = None
        self._nonblock_set = False
        self._closed = False
        self._send_error: BaseException | None = None

    def __getstate__(self):
        return (self._recv, self._send)

    def __setstate__(self, state):
        self._recv, self._send = state
        self._init_runtime_state()

    def _ensure_nonblocking_send(self) -> int:
        fd = self._send.fileno()
        if not self._nonblock_set:
            os.set_blocking(fd, False)
            self._nonblock_set = True
        return fd

    def _ensure_drainer_locked(self) -> None:
        if self._drain_thread is not None and self._drain_thread.is_alive():
            return
        thread = threading.Thread(
            target=self._drain_loop,
            name="direct-pipe-drain",
            daemon=True,
        )
        self._drain_thread = thread
        thread.start()

    def _drain_loop(self) -> None:
        while True:
            with self._send_cond:
                while not self._pending and not self._closed:
                    self._send_cond.wait(timeout=0.5)
                if self._closed or not self._pending or self._send is None:
                    return
                try:
                    fd = self._send.fileno()
                except (OSError, ValueError):
                    return
            try:
                _, writable, _ = select.select([], [fd], [], 0.05)
            except (OSError, ValueError):
                return
            if not writable:
                continue
            with self._send_cond:
                if self._closed or not self._pending or self._send is None:
                    return
                chunk = self._pending[0]
                try:
                    written = os.write(fd, chunk)
                except BlockingIOError:
                    continue
                except (BrokenPipeError, OSError) as exc:
                    self._send_error = exc
                    self._pending.clear()
                    self._send_cond.notify_all()
                    return
                if written >= len(chunk):
                    self._pending.popleft()
                    if not self._pending:
                        self._send_cond.notify_all()
                elif written > 0:
                    self._pending[0] = chunk[written:]

    def put(self, item, block: bool = True, timeout: float | None = None) -> None:
        if self._send is None:
            raise RuntimeError("DirectPipeQueue endpoint is read-only")
        if type(item) is bytes:
            payload = b"B" + item
        else:
            payload = b"P" + pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)
        frame = _PIPE_FRAME_HEADER.pack(len(payload)) + payload

        with self._send_cond:
            if self._closed:
                raise BrokenPipeError("DirectPipeQueue is closed")
            if self._send_error is not None:
                raise self._send_error
            fd = self._ensure_nonblocking_send()

            if timeout is not None or not block:
                deadline = monotonic() + (0.0 if not block else max(0.0, timeout or 0.0))
                while self._pending:
                    remaining = deadline - monotonic()
                    if remaining <= 0.0:
                        raise queue.Full
                    self._send_cond.wait(timeout=remaining)
                    if self._closed:
                        raise BrokenPipeError("DirectPipeQueue is closed")
                    if self._send_error is not None:
                        raise self._send_error
                view = memoryview(frame)
                written = 0
                total = len(view)
                while written < total:
                    try:
                        n = os.write(fd, view[written:])
                        written += n
                        continue
                    except BlockingIOError:
                        pass
                    remaining = deadline - monotonic()
                    if remaining <= 0.0:
                        if written > 0:
                            self._pending.append(view[written:])
                            self._ensure_drainer_locked()
                        raise queue.Full
                    _, writable, _ = select.select([], [fd], [], remaining)
                    if not writable:
                        if written > 0:
                            self._pending.append(view[written:])
                            self._ensure_drainer_locked()
                        raise queue.Full
                return

            if not self._pending:
                try:
                    written = os.write(fd, frame)
                except BlockingIOError:
                    written = 0
                if written == len(frame):
                    return
                self._pending.append(memoryview(frame)[written:])
            else:
                self._pending.append(memoryview(frame))
            self._ensure_drainer_locked()
            self._send_cond.notify_all()

    @staticmethod
    def _decode(payload: bytes):
        tag = payload[:1]
        if tag == b"B":
            return payload[1:]
        if tag == b"P":
            return pickle.loads(payload[1:])
        raise ValueError("corrupted direct pipe frame")

    @staticmethod
    def _read_exact(fd: int, size: int) -> bytes:
        buf = bytearray(size)
        view = memoryview(buf)
        received = 0
        while received < size:
            chunk = os.read(fd, size - received)
            if not chunk:
                raise EOFError("DirectPipeQueue writer closed")
            end = received + len(chunk)
            view[received:end] = chunk
            received = end
        return bytes(buf)

    def get(self, block: bool = True, timeout: float | None = None):
        if self._recv is None:
            raise RuntimeError("DirectPipeQueue endpoint is write-only")
        with self._recv_lock:
            fd = self._recv.fileno()
            if not block:
                readable, _, _ = select.select([fd], [], [], 0.0)
                if not readable:
                    raise queue.Empty
            elif timeout is not None:
                readable, _, _ = select.select([fd], [], [], max(0.0, timeout))
                if not readable:
                    raise queue.Empty
            header = self._read_exact(fd, _PIPE_FRAME_HEADER.size)
            (size,) = _PIPE_FRAME_HEADER.unpack(header)
            return self._decode(self._read_exact(fd, size))

    def get_nowait(self):
        return self.get(block=False)

    def recv_fd(self) -> int:
        if self._recv is None:
            raise RuntimeError("DirectPipeQueue endpoint is write-only")
        return self._recv.fileno()

    def empty(self) -> bool:
        if self._recv is None:
            return True
        try:
            readable, _, _ = select.select([self._recv.fileno()], [], [], 0.0)
            return not readable
        except (OSError, ValueError):
            return True

    def close(self) -> None:
        with self._send_cond:
            self._closed = True
            self._pending.clear()
            self._send_cond.notify_all()
        for conn in (self._recv, self._send):
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


def _make_direct_pipe_pair(ctx) -> tuple[_DirectPipeQueue, _DirectPipeQueue, bool]:
    pipe_fn = getattr(ctx, "Pipe", None)
    if pipe_fn is None:
        q = ctx.Queue()
        return q, q, False
    recv_conn, send_conn = pipe_fn(duplex=False)
    try:
        fcntl.fcntl(send_conn.fileno(), _F_SETPIPE_SZ, _PIPE_BUFFER_BYTES)
    except OSError:
        pass
    return _DirectPipeQueue(recv_conn, None), _DirectPipeQueue(None, send_conn), True


def spawn_worker(config: EngineConfig, *, services_factory=None, on_starting=None):
    """Spawn a worker process and return its process, queues, and ready state.

    ``cache_capacity`` reports primary and optional per-group physical counts
    through one shared array after model initialization. The main process
    initializes allocator metadata from these exact sizes. Profile replies use a
    dedicated output queue so they cannot be mistaken for inference results.
    If initialization fails, the primary capacity carries a failure marker and
    the output queue carries the startup error.
    """
    ctx = mp.get_context("spawn")
    input_reader, input_writer, input_is_pipe = _make_direct_pipe_pair(ctx)
    output_reader, output_writer, output_is_pipe = _make_direct_pipe_pair(ctx)
    profile_output_queue = ctx.Queue()
    ready_event = ctx.Event()
    cache_capacity = ctx.Array("q", 3 + len(config.resolve_runtime_config().kv_cache_groups))

    process = ctx.Process(
        target=_worker_entry,
        args=(
            config,
            input_reader,
            output_writer,
            ready_event,
            cache_capacity,
            profile_output_queue,
            services_factory,
        ),
        daemon=False,
    )
    # Setup failures above prove that no process borrowed owner resources.
    # Once start() is attempted, failure remains on the acknowledgement path.
    if on_starting is not None:
        on_starting()
    try:
        process.start()
    finally:
        # Parent closes child-owned pipe ends so broken-pipe / EOF propagate on crash.
        if input_is_pipe:
            input_reader.close()
        if output_is_pipe:
            output_writer.close()
    return (
        process,
        input_writer,
        output_reader,
        profile_output_queue,
        ready_event,
        cache_capacity,
    )
