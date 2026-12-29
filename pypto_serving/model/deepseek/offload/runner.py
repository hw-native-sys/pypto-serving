# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DeepSeek V4 runner for Host-mapped experts with one shared slot pool."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from pypto_serving.config.types import ExecutorFatalError

from ..npu_runner import DeepSeekV4CompiledKernels, DeepSeekV4ModelRunner
from .config import ROUTED_FIELDS
from .expert_pool import ExpertPool
from .weight_stream import open_window_sources

logger = logging.getLogger(__name__)


def _check_shm_capacity(required_bytes: int) -> None:
    """Check space for Host CommDomain windows before materializing routed experts."""
    try:
        usage = os.statvfs("/dev/shm")
    except FileNotFoundError:
        return
    available = usage.f_bavail * usage.f_frsize
    if available < required_bytes:
        raise RuntimeError(
            f"DeepSeekV4 expert offload requires {required_bytes} bytes in /dev/shm "
            f"for routed weights, but only {available} bytes are available"
        )


class DeepSeekV4OffloadRunner(DeepSeekV4ModelRunner):
    """Serialize access to the expert cache shared by all phases and decode slots."""

    _include_routed = False
    _allow_multi_request_async_ar = True

    def __init__(self, *, compiled: DeepSeekV4CompiledKernels) -> None:
        if compiled.offload is None:
            raise ValueError("DeepSeekV4 expert offload requires a cache plan")
        super().__init__(compiled=compiled)
        self._plan = compiled.offload
        self._expert_pool: ExpertPool | None = None
        self._expert_dispatch_lock = threading.Lock()
        self._dispatch_failed = False

    @staticmethod
    def _inherited_tensors(weights: dict[str, torch.Tensor]) -> Iterable[torch.Tensor]:
        # Routed sidecar tensors are mapped into Host domains after worker startup.
        return (tensor for name, tensor in weights.items() if name not in ROUTED_FIELDS)

    def _routed_weight_bytes(self) -> int:
        return self._plan.slot_bytes * self._compiled.n_routed_experts * self._plan.layers

    def _materialize_resident_weights(self) -> None:
        # Fail before starting a worker or uploading even the embedding table.
        if self._expert_pool is None:
            if self._compiled.expert_cache is None:
                raise RuntimeError("DeepSeekV4 expert cache initializer is unavailable")
            _check_shm_capacity(self._routed_weight_bytes())
        super()._materialize_resident_weights()

    def _upload_model_weights(self, worker: Any) -> None:
        if self._expert_pool is not None:
            return
        weights = self._stacked_host_weights
        if weights is None:
            raise RuntimeError("DeepSeekV4 stacked Host weights are not retained")
        plan = self._plan
        routed_bytes = self._routed_weight_bytes()
        resident = {name: tensor for name, tensor in weights.items() if name not in ROUTED_FIELDS}
        state = self._compiled.expert_cache.initial_state()

        with ExitStack() as rollback:
            uploaded = self._upload_weight_group(worker, resident)
            for tensor in uploaded.values():
                rollback.callback(worker.free_stacked_tensor, tensor)

            # Domain initialization consumes sources synchronously. A failure
            # closing any stream must also roll back the pool and resident group.
            with open_window_sources(self._compiled.weight_store, plan, weights) as sources:
                # Worker startup or concurrent host jobs may have reduced
                # available /dev/shm since preflight.
                _check_shm_capacity(routed_bytes)
                pool = ExpertPool(worker, plan, sources, state)
                rollback.callback(pool.close)
            self._stacked_device_weights = uploaded
            self._expert_pool = pool
            rollback.pop_all()

        self._compiled.prepacked_layer_weights = None
        self._stacked_host_weights = None
        logger.info(
            "DeepSeekV4 MoE weights across %d ranks: resident HBM bytes uploaded=%d, "
            "Host-mapped routed bytes=%d, HBM slot pool bytes=%d",
            plan.ranks, sum(t.nbytes for t in resident.values()),
            routed_bytes,
            plan.ranks * plan.slot_bytes * plan.slots,
        )

    def _require_expert_pool(self) -> ExpertPool:
        if self._expert_pool is None:
            raise RuntimeError("DeepSeekV4 expert pool is unavailable")
        return self._expert_pool

    @contextmanager
    def _exclusive_pool(self) -> Iterator[ExpertPool]:
        with self._expert_dispatch_lock:
            if self._dispatch_failed:
                raise ExecutorFatalError(
                    "DeepSeekV4 expert dispatch failed, recreate the worker before reuse"
                )
            yield self._require_expert_pool()

    def _run_l3(self, callable_spec: Any, *args: Any, config: Any = None) -> None:
        with self._exclusive_pool():
            try:
                super()._run_l3(callable_spec, *args, config=config)
            except Exception as exc:
                # Slots may be partially updated. Fail closed like V4.1 and signal
                # serving_worker to stop accepting requests on this worker.
                self._dispatch_failed = True
                if isinstance(exc, ExecutorFatalError):
                    raise
                raise ExecutorFatalError(f"DeepSeekV4 expert dispatch failed: {exc}") from exc
            except BaseException:
                self._dispatch_failed = True
                raise

    def expert_offload_stats(self) -> dict[str, Any]:
        """Read a consistent snapshot of the per-rank expert cache counters."""
        with self._exclusive_pool() as pool:
            return pool.stats()

    def close(self) -> None:
        # Domain release requires a live worker, including after a failed dispatch.
        with self._expert_dispatch_lock, ExitStack() as teardown:
            teardown.callback(setattr, self._compiled, "prepacked_layer_weights", None)
            teardown.callback(super().close)
            if self._expert_pool is not None:
                teardown.callback(self._expert_pool.close)
                self._expert_pool = None
