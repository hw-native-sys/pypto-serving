# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dispatch geometry and single-device execution for hybrid Qwen models."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import cached_property
from math import prod
from typing import Any

import torch
from pypto.runtime import DeviceTensor

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    ModelConfig,
    ModelRecord,
    PrefillBatch,
    PrefillResult,
    RuntimeConfig,
    RuntimeModel,
)
from pypto_serving.model.common.compiler.l3_callable import align_positional_args
from pypto_serving.model.common.runner.buffer_set import StaticDeviceTensor, resolve_l3_arg
from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin
from pypto_serving.model.common.runner.model_runner import ModelRunner
from pypto_serving.model.common.runner.task_args import TaskArgs
from pypto_serving.model.qwen3_8_27b import kernel_api
from pypto_serving.model.qwen3_8_27b.cache import build_qwen38_cache_group_specs
from pypto_serving.model.qwen3_8_27b.weight_spec import (
    QWEN38_COMMON_RULES,
    QWEN38_GDN_RULES,
)


def resident_view(tensor: DeviceTensor, offset: int, shape: tuple[int, ...]) -> Any:
    """Name a contiguous subrange of a worker allocation without uploading it again.

    PyPTO dispatch accepts a simpler Tensor backed by the resident Buffer. Its
    byte offset is the only supported way to pass a layer slice of a single
    device allocation to a separately compiled L3 program.
    """
    if tensor.buffer is None:
        raise ValueError("Resident views require a worker-owned Buffer")
    if offset < 0 or not shape or any(dim <= 0 for dim in shape):
        raise ValueError("Resident view needs a non-negative offset and positive shape")
    if offset + prod(shape) > prod(tensor.shape):
        raise ValueError("Resident view exceeds its device allocation")
    from simpler.task_interface import DataType  # noqa: PLC0415

    dtypes = {
        torch.bfloat16: DataType.BFLOAT16,
        torch.float16: DataType.FLOAT16,
        torch.float32: DataType.FLOAT32,
        torch.int8: DataType.INT8,
        torch.int32: DataType.INT32,
    }
    try:
        dtype = dtypes[tensor.dtype]
    except KeyError as exc:
        raise TypeError(f"Unsupported resident view dtype: {tensor.dtype}") from exc
    return tensor.buffer.tensor(shape, dtype, byte_offset=offset * tensor.dtype.itemsize)


@dataclass(frozen=True)
class Qwen38Layout:
    """Shapes and offsets for the two physical cache pools on one NPU."""

    max_seq_len: int
    max_batch_size: int
    prefill_tokens: int
    num_kv_pages: int
    config: kernel_api.Qwen38Config = field(default_factory=lambda: kernel_api.model_config("qwen3_8_27b"))
    packed_prefill: bool = True

    @cached_property
    def kernel_config(self):
        """Keep dispatch geometry tied to the checkout selected at construction."""
        return kernel_api.load_module("config")

    @property
    def page_size(self) -> int:
        return self.kernel_config.KV_PAGE_SIZE

    @cached_property
    def gdn_layers(self) -> tuple[int, ...]:
        return self.config.layers_of_type(self.kernel_config.LINEAR_ATTENTION)

    @cached_property
    def attention_layers(self) -> tuple[int, ...]:
        return self.config.layers_of_type(self.kernel_config.FULL_ATTENTION)

    def __post_init__(self) -> None:
        max_batch = self.kernel_config.MAX_DECODE_BATCH
        if not 0 < self.max_batch_size <= max_batch:
            raise ValueError(f"{self.config.name} max_batch_size must be in [1, {max_batch}]")
        if not 0 < self.prefill_tokens <= self.max_seq_len:
            raise ValueError(f"{self.config.name} prefill_tokens must be in [1, max_seq_len]")
        if self.num_kv_pages < self.max_blocks_per_seq:
            raise ValueError(f"{self.config.name} KV pool cannot hold one maximum-length sequence")
        if self.num_kv_pages % self.max_blocks_per_seq:
            raise ValueError(f"{self.config.name} KV pages must be a multiple of max_blocks_per_seq")

    @property
    def max_blocks_per_seq(self) -> int:
        return (self.max_seq_len + self.page_size - 1) // self.page_size

    @property
    def capacity_slots(self) -> int:
        return self.num_kv_pages // self.max_blocks_per_seq

    @property
    def max_prefill_rows(self) -> int:
        # Every owner must contribute at least one complete attention tile.
        return min(self.max_batch_size, self.prefill_tokens // self.kernel_config.PREFILL_REQUEST_ALIGN)

    @property
    def max_prefill_kernel_rows(self) -> int:
        if not self.packed_prefill:
            return 0
        # A partial launch can carry one additional scratch owner.
        return min(self.max_prefill_rows + 1, self.prefill_tokens // self.kernel_config.PREFILL_REQUEST_ALIGN)

    @property
    def decode_batch_pad(self) -> int:
        tile = self.kernel_config.DECODE_BATCH_TILE
        return ((self.max_batch_size + tile - 1) // tile) * tile

    @property
    def kv_layer_stride(self) -> int:
        # Prefill and decode run serially and share scratch pages beyond the live pool.
        prefill_pages = self.prefill_tokens // self.page_size if self.packed_prefill else 0
        scratch_pages = max(self.decode_batch_pad, prefill_pages)
        return (self.num_kv_pages + scratch_pages) * self.page_size

    @property
    def kv_pool_shape(self) -> tuple[int, int]:
        return (len(self.attention_layers) * self.kv_layer_stride, self.config.attention_kv_width)

    @property
    def decode_scratch_state_base(self) -> int:
        # Only packed prefill needs an extra state block for padding.
        return self.prefill_scratch_state_base + (len(self.gdn_layers) if self.packed_prefill else 0)

    @property
    def conv_pool_shape(self) -> tuple[int, int, int]:
        return (self.decode_scratch_state_base + self.decode_batch_pad,
                self.config.linear_conv_kernel_dim - 1, self.config.qkv_width)

    @property
    def recurrent_pool_shape(self) -> tuple[int, int, int, int]:
        return (self.decode_scratch_state_base + self.decode_batch_pad,
                self.config.linear_num_value_heads, self.config.linear_value_head_dim,
                self.config.linear_key_head_dim)

    @property
    def prefill_scratch_state_base(self) -> int:
        return self.capacity_slots * len(self.gdn_layers)

    def decode_scratch_state_row(self, batch_row: int) -> int:
        if not 0 <= batch_row < self.decode_batch_pad:
            raise IndexError(f"decode row {batch_row} outside [0, {self.decode_batch_pad})")
        return self.decode_scratch_state_base + batch_row

    def decode_scratch_kv_page(self, batch_row: int) -> int:
        if not 0 <= batch_row < self.decode_batch_pad:
            raise IndexError(f"decode row {batch_row} outside [0, {self.decode_batch_pad})")
        return self.num_kv_pages + batch_row

    def state_row(self, block_id: int, global_layer: int) -> int:
        """Map one scheduler state block to the kernel's flattened layer row."""
        if not 0 <= block_id < self.capacity_slots:
            raise IndexError(f"state block {block_id} outside [0, {self.capacity_slots})")
        try:
            local = self.gdn_layers.index(global_layer)
        except ValueError as exc:
            raise ValueError(f"layer {global_layer} is not a GDN layer") from exc
        return block_id * len(self.gdn_layers) + local

    def attention_layer_base(self, global_layer: int) -> int:
        """Return the first K/V row for an attention layer's physical page pool."""
        try:
            local = self.attention_layers.index(global_layer)
        except ValueError as exc:
            raise ValueError(f"layer {global_layer} is not a full-attention layer") from exc
        return local * self.kv_layer_stride


@dataclass(frozen=True)
class Qwen38CompiledKernels:
    """Kernel handles, staged weights and dimensions produced by the executor."""

    prefill_by_rows: dict[int, Any]
    decode_fwd_by_rows: dict[int, Any]
    decode_embedding: Any
    final_head: Any
    weights: dict[str, torch.Tensor]
    globals: dict[str, torch.Tensor]
    layout: Qwen38Layout
    kernel_dir: str
    prefill_ring_heap: tuple[int, ...] = ()


def layout_from_runtime(
    runtime: RuntimeConfig, *, num_kv_pages: int, config: kernel_api.Qwen38Config | None = None,
    packed_prefill: bool = True,
) -> Qwen38Layout:
    """Freeze dispatch shapes after the device has reported cache capacity."""
    if config is None:
        config = kernel_api.model_config("qwen3_8_27b")
    if runtime.kv_cache_groups != build_qwen38_cache_group_specs(runtime.max_seq_len, config):
        raise ValueError(f"{config.name} runtime must carry its two declared cache groups")
    return Qwen38Layout(
        max_seq_len=runtime.max_seq_len,
        max_batch_size=runtime.max_batch_size,
        prefill_tokens=min(runtime.max_prefill_tokens_per_request or runtime.max_num_batched_tokens,
                           runtime.max_seq_len),
        num_kv_pages=num_kv_pages,
        config=config,
        packed_prefill=packed_prefill,
    )


# The runner below consumes the geometry above: Qwen38CompiledKernels is what the executor
# hands it, and Qwen38Layout fixes every shape it fills.


logger = logging.getLogger(__name__)
_COMMON_NAMES = frozenset(rule.name for rule in QWEN38_COMMON_RULES)
_GDN_NAMES = frozenset(rule.name for rule in QWEN38_GDN_RULES)


@dataclass
class _HybridCache:
    k_pages: DeviceTensor
    v_pages: DeviceTensor
    conv_state: DeviceTensor
    final_state: DeviceTensor


def _rotary_tables(
    positions: torch.Tensor, theta: float, rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the text-only partial RoPE table in pypto-lib's reference."""
    exponent = torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim
    inv_freq = 1.0 / (theta ** exponent)
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().float(), angles.sin().float()


def _static_tables(page_size: int) -> dict[str, torch.Tensor]:
    """Build the small masks accepted by the tested PyPTO kernel fixtures."""
    rows = torch.arange(128)
    bias_rows = torch.arange(64)[:, None]
    bias_cols = torch.arange(448)[None, :]
    tail_cols = torch.arange(page_size)[None, :]
    tail_valid = torch.arange(page_size + 1)[:, None]
    return {
        "tril": torch.tril(torch.ones(128, 128, dtype=torch.float32)),
        "mask_strict": (rows[:, None] > rows[None, :]).float(),
        "neg_eye_block": -torch.eye(128, dtype=torch.float16),
        "mask_bias": torch.where(bias_cols <= bias_rows + 192, 0.0, -1.0e30).float(),
        "tail_mask": torch.where(tail_cols < tail_valid, 0.0, -1.0e30).float(),
    }


class Qwen38ModelRunner(L3DispatchMixin, ModelRunner):
    """Own shared weights, physical hybrid caches and request-level dispatch."""

    def __init__(self, *, model_id: str, compiled: Qwen38CompiledKernels, device_id: int = 0) -> None:
        super().__init__()
        self._init_l3_dispatch(stacked=False)
        self.model_id = model_id
        self._compiled = compiled
        self._layout = compiled.layout
        self._device_id = device_id
        self._cache: _HybridCache | None = None
        self._cache_pending_free: dict[str, DeviceTensor] = {}
        self._device: dict[str, DeviceTensor] = {}
        self._decode_weight_views: dict[str, Any] = {}
        self._scratch: dict[str, DeviceTensor] = {}
        self._active_values: dict[str, Any] = {}
        self._run_config: Any | None = None
        self._static_host = {**compiled.weights, **compiled.globals, **_static_tables(self._layout.page_size)}
        if self._layout.packed_prefill:
            self._static_host["zero_prefill_residual"] = torch.zeros(
                self._layout.prefill_tokens, self._layout.config.hidden_size, dtype=torch.float32
            )
        self._static_host["zero_decode_residual"] = torch.zeros(
            self._layout.decode_batch_pad, self._layout.config.hidden_size, dtype=torch.float32
        )
        zero_rows = max(self._layout.config.num_linear_layers, self._layout.decode_batch_pad)
        self._zero_conv_rows = torch.zeros(
            zero_rows, *self._layout.conv_pool_shape[1:], dtype=torch.bfloat16
        ).share_memory_()
        self._zero_state_rows = torch.zeros(
            zero_rows, *self._layout.recurrent_pool_shape[1:], dtype=torch.float32
        ).share_memory_()
        for name, tensor in self._static_host.items():
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            self._static_host[name] = tensor if tensor.is_shared() else tensor.share_memory_()

        from pypto_serving.model.qwen3_8_27b.task_args import (  # noqa: PLC0415
            decode_task_args,
            embedding_task_args,
            final_head_task_args,
            prefill_task_args,
        )

        source = lambda name: self._active_values[name]
        self._prefill_tasks = {
            rows: prefill_task_args(self._layout, source, rows)
            for rows in compiled.prefill_by_rows
        }
        self._tasks = {
            "decode": decode_task_args(self._layout, source),
            "embed": embedding_task_args(self._layout, source),
            "head": final_head_task_args(self._layout, source),
        }
        for task in (*self._prefill_tasks.values(), *self._tasks.values()):
            task.allocate_host_shared(self._layout)

    def _shared_l3_worker(self) -> Any:
        worker = self._l3_worker
        if worker is None:
            from pypto.runtime import DistributedWorker  # noqa: PLC0415

            kernels = self._compiled
            inherited = [*self._static_host.values(), self._zero_conv_rows, self._zero_state_rows]
            inherited.extend(tensor for task in (*self._prefill_tasks.values(), *self._tasks.values())
                             for tensor in task.tensors.values())
            worker = DistributedWorker(
                [*(kernel.compiled for kernel in kernels.prefill_by_rows.values()),
                 *(kernel.compiled for kernel in kernels.decode_fwd_by_rows.values()),
                 kernels.decode_embedding.compiled,
                 kernels.final_head.compiled],
                persistent=True,
                inherited_host_tensors=inherited,
                config=self._run_config,
            )
            self._l3_worker = worker
        return worker

    def _alloc_kv_cache_tensor(self, shape: tuple[int, ...], dtype: torch.dtype) -> DeviceTensor:
        """Allocate one worker-resident K/V pool, cleared before any kernel reads it."""
        # Attention reads full KV pages: zero weights cannot suppress NaNs
        # left in the unused value-page tail (0 * NaN is NaN).
        return self._shared_l3_worker().alloc_tensor(shape, dtype, init=torch.zeros(shape, dtype=dtype))

    def _free_kv_cache_tensor(self, tensor: DeviceTensor) -> None:
        if self._l3_worker is not None:
            self._l3_worker.free_tensor(tensor)

    def _upload_static(self) -> None:
        worker = self._shared_l3_worker()
        for name, tensor in self._static_host.items():
            try:
                self._device[name] = resolve_l3_arg(
                    worker, StaticDeviceTensor(tensor), self._l3_static_tensors, stacked=False
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{self._layout.config.name} upload of {name} ({tensor.nbytes} bytes) "
                    f"to NPU {self._device_id} failed: {exc}"
                ) from exc

    def _scratch_specs(self) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        hidden = self._layout.config.hidden_size
        decode_shape = (self._layout.decode_batch_pad, hidden)
        specs = {
            "decode_delta_a": (decode_shape, torch.bfloat16),
            "decode_delta_b": (decode_shape, torch.bfloat16),
            "decode_residual_b": (decode_shape, torch.float32),
        }
        if self._layout.packed_prefill:
            prefill_shape = (self._layout.prefill_tokens, hidden)
            specs["prefill_residual"] = (prefill_shape, torch.float32)
            specs["prefill_delta"] = (prefill_shape, torch.bfloat16)
        return specs

    def init_kv_cache(self, model_id: str, config: ModelConfig, runtime: RuntimeConfig) -> int:
        """Allocate fixed-shape K/V and GDN pools after resident weights and rings."""
        layout = self._layout
        if model_id != self.model_id or config.num_hidden_layers != layout.config.num_hidden_layers:
            raise ValueError(f"{layout.config.name} runner received another model")
        if self._cache is not None:
            return layout.num_kv_pages
        if runtime.total_kv_pages is not None and runtime.total_kv_pages != layout.num_kv_pages:
            raise ValueError(
                f"{layout.config.name} compiled pool requires total_kv_pages={layout.num_kv_pages}"
            )
        from pypto.runtime import RunConfig  # noqa: PLC0415

        ring_heap = runtime.ring_heap
        if ring_heap is None and self._compiled.prefill_ring_heap:
            ring_heap = list(self._compiled.prefill_ring_heap)
        self._run_config = RunConfig(
            ring_heap=ring_heap,
            ring_task_window=runtime.ring_task_window,
            ring_dep_pool=runtime.ring_dep_pool,
        )
        self._l3_run_config = self._run_config
        worker = self._shared_l3_worker()
        try:
            cache_specs = (
                (layout.kv_pool_shape, torch.bfloat16, self._alloc_kv_cache_tensor),
                (layout.kv_pool_shape, torch.bfloat16, self._alloc_kv_cache_tensor),
                (layout.conv_pool_shape, torch.bfloat16, worker.alloc_tensor),
                (layout.recurrent_pool_shape, torch.float32, worker.alloc_tensor),
            )
            scratch_specs = self._scratch_specs()
            static_bytes = sum(tensor.nbytes for tensor in self._static_host.values())
            scratch_bytes = sum(prod(shape) * dtype.itemsize for shape, dtype in scratch_specs.values())
            cache_bytes = sum(prod(shape) * dtype.itemsize for shape, dtype, _ in cache_specs)
            free_bytes, total_bytes = worker.device_memory_info(0)
            budget = int(total_bytes * runtime.npu_memory_utilization) - (total_bytes - free_bytes)
            if static_bytes + scratch_bytes + cache_bytes > budget:
                raise RuntimeError(
                    f"{layout.config.name} cannot fit on NPU {self._device_id}: "
                    f"resident weights and tables need {static_bytes / 2**30:.2f} GiB, "
                    f"scratch needs {scratch_bytes / 2**30:.2f} GiB, "
                    f"and the hybrid cache needs {cache_bytes / 2**30:.2f} GiB. "
                    f"After runtime initialization, {free_bytes / 2**30:.2f} of "
                    f"{total_bytes / 2**30:.2f} GiB is free and "
                    f"{max(0, budget) / 2**30:.2f} GiB is inside --npu-memory-utilization "
                    f"({runtime.npu_memory_utilization:g}). Use an idle NPU with enough memory. "
                    "If weights and scratch fit, lowering --max-num-seqs or --max-model-len reduces cache usage."
                )
            self._upload_static()
            for name, (shape, dtype) in scratch_specs.items():
                self._scratch[name] = worker.alloc_tensor(shape, dtype)
            free_bytes, total_bytes = worker.device_memory_info(0)
            budget = int(total_bytes * runtime.npu_memory_utilization) - (total_bytes - free_bytes)
            if cache_bytes > budget:
                raise RuntimeError(
                    f"{layout.config.name} fixed hybrid cache needs {cache_bytes} bytes, "
                    f"but only {max(0, budget)} bytes remain inside npu_memory_utilization. "
                    "Reduce max_num_seqs or max_model_len"
                )
            allocated: list[DeviceTensor] = []
            try:
                # The K/V pools are cleared on allocation; the GDN pools are cleared per
                # block, by _zero_state_range below and when a sequence takes a slot.
                for shape, dtype, alloc in cache_specs:
                    allocated.append(alloc(shape, dtype))
            except Exception:
                for tensor in allocated:
                    worker.free_tensor(tensor)
                raise
            self._cache = _HybridCache(*allocated)
            if layout.packed_prefill:
                self._zero_state_range(layout.prefill_scratch_state_base, layout.config.num_linear_layers)
            self._zero_state_range(layout.decode_scratch_state_row(0), layout.decode_batch_pad)
            logger.info("%s cache: %d attention pages, %d sequence slots", layout.config.name,
                        layout.num_kv_pages, layout.capacity_slots)
            return layout.num_kv_pages
        except Exception:
            self.close()
            raise

    def _zero_state_range(self, first: int, rows: int) -> None:
        cache = self._require_cache()
        if first < 0 or rows <= 0 or any(
            rows > zero.shape[0] or first + rows > tensor.shape[0]
            for tensor, zero in ((cache.conv_state, self._zero_conv_rows),
                                 (cache.final_state, self._zero_state_rows))
        ):
            raise ValueError("State reset exceeds the cache or host zero buffer")
        worker = self._shared_l3_worker()
        for tensor, zero in ((cache.conv_state, self._zero_conv_rows),
                             (cache.final_state, self._zero_state_rows)):
            row_bytes = math.prod(tensor.shape[1:]) * tensor.dtype.itemsize
            worker.copy_to(tensor.data_ptr, zero.data_ptr(), rows * row_bytes,
                           dst_offset=first * row_bytes)

    def _require_cache(self) -> _HybridCache:
        if self._cache is None:
            raise RuntimeError(f"{self._layout.config.name} hybrid cache is not initialized")
        return self._cache

    def preflight(self, record: ModelRecord) -> None:
        """Dispatch the configured kernels before reporting readiness."""
        try:
            self.warmup(record.runtime_model)
        except Exception:
            self.close()
            raise

    def warmup(self, model: RuntimeModel) -> None:
        """Warm up packed prefill when available and always exercise decode."""
        layout = self._layout
        if self._prefill_tasks:
            self._zero_state_range(layout.prefill_scratch_state_base, layout.config.num_linear_layers)
            tokens = torch.zeros(layout.prefill_tokens, dtype=torch.int32)
            pages = list(range(layout.num_kv_pages,
                               layout.num_kv_pages + layout.prefill_tokens // layout.page_size))
            self._run_prefill_chunk(model, [tokens], [0], [pages], [layout.prefill_scratch_state_base])
        self._zero_state_range(layout.decode_scratch_state_row(0), layout.decode_batch_pad)
        self._run_decode_tokens(model, torch.zeros(1, dtype=torch.int32), [1],
                                [[layout.decode_scratch_kv_page(0)]], [0], scratch=True)

    def _full_weight(self, name: str) -> Any:
        slab = self._compiled.weights[name]
        handle = self._device[name]
        config = self._layout.config
        count = (config.num_hidden_layers if name in _COMMON_NAMES else
                 config.num_linear_layers if name in _GDN_NAMES else config.num_full_attention_layers)
        if slab.shape[0] == count:
            return resident_view(handle, 0, (slab.numel(),))
        return handle

    def _run_task(self, kernel: Any, task: TaskArgs) -> None:
        args = align_positional_args(kernel, task.names, task.build())
        self._run_l3(kernel, *args)

    def _run_prefill_chunk(
        self, model: RuntimeModel, tokens: list[torch.Tensor], starts: list[int],
        page_ids: list[list[int]], state_bases: list[int],
    ) -> torch.Tensor:
        """Pack aligned request spans and return one final-token logit row per owner."""
        from pypto_serving.model.qwen3_8_27b.task_args import _PREFILL_ORDER  # noqa: PLC0415

        layout = self._layout
        live_rows = len(tokens)
        lengths = [span.numel() for span in tokens]
        padding = layout.prefill_tokens - sum(lengths)
        rows = live_rows + int(padding > 0)
        alignment = layout.kernel_config.PREFILL_REQUEST_ALIGN
        if (padding < 0 or not live_rows or rows not in self._prefill_tasks
                or len(starts) != live_rows or len(page_ids) != live_rows or len(state_bases) != live_rows
                or any(length <= 0 or length % alignment for length in lengths)
                or any(start < 0 or start % alignment for start in starts)):
            raise ValueError(
                f"{layout.config.name} text prefill requires aligned spans matching a compiled shape"
            )
        if padding:
            self._zero_state_range(layout.prefill_scratch_state_base, layout.config.num_linear_layers)
            tokens = [*tokens, tokens[0].new_zeros(padding)]
            lengths.append(padding)
            starts = [*starts, 0]
            scratch_pages = range(layout.num_kv_pages,
                                  layout.num_kv_pages + padding // layout.page_size)
            page_ids = [*page_ids, list(scratch_pages)]
            state_bases = [*state_bases, layout.prefill_scratch_state_base]
        cache = self._require_cache()
        task = self._prefill_tasks[rows]
        buffers = task.tensors
        buffers["input_ids"].copy_(torch.cat([span.reshape(-1) for span in tokens]).to(torch.int32))
        positions = torch.cat([torch.arange(start, start + length)
                               for start, length in zip(starts, lengths, strict=True)])
        cos, sin = _rotary_tables(positions, model.config.rope_theta, layout.config.rotary_dim)
        buffers["rope_cos"].copy_(cos)
        buffers["rope_sin"].copy_(sin)
        buffers["block_table"].fill_(0)
        base = 0
        for row, (start, length, pages) in enumerate(zip(starts, lengths, page_ids, strict=True)):
            end = base + length
            buffers["row_base"][base:end] = base
            buffers["row_owner"][base:end] = row
            buffers["row_ends"][row] = end
            buffers["page_bases"][row] = start // layout.page_size
            buffers["visible_pages"][row] = (start + length) // layout.page_size
            buffers["block_table"][row, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
            base = end
        # Kernel ABI is layer-major, while the physical state pool is owner-major.
        buffers["state_rows"].copy_((
            torch.arange(layout.config.num_linear_layers, dtype=torch.int32)[:, None]
            + torch.tensor(state_bases, dtype=torch.int32)[None, :]
        ).reshape(-1))
        buffers["logit_ids"].fill_(layout.prefill_tokens - 1)
        buffers["logit_ids"][:live_rows].copy_(buffers["row_ends"][:live_rows] - 1)
        values: dict[str, Any] = dict(self._device)
        values.update({
            name: self._full_weight(name) for name in _PREFILL_ORDER if name in self._compiled.weights
        })
        values.update({
            "residual": self._device["zero_prefill_residual"],
            "conv_state": cache.conv_state,
            "final_state": cache.final_state,
            "k_pages": cache.k_pages,
            "v_pages": cache.v_pages,
            "residual_out": self._scratch["prefill_residual"],
            "mlp_out": self._scratch["prefill_delta"],
            "valid_rows": live_rows,
        })
        self._active_values = values
        self._run_task(self._compiled.prefill_by_rows[rows], task)
        return buffers["logits"][:live_rows].clone()

    @staticmethod
    def _group_ids(row: dict[str, list[int]], layout: Qwen38Layout, seq_len: int) -> tuple[list[int], int]:
        try:
            attention = row["attn_kv"]
            state = row["gdn_state"]
        except KeyError as exc:
            raise ValueError(f"{layout.config.name} batch requires attn_kv and gdn_state block IDs") from exc
        if len(state) != 1 or not 0 <= state[0] < layout.capacity_slots:
            raise ValueError(f"{layout.config.name} request requires exactly one valid GDN state block")
        pages = math.ceil(seq_len / layout.page_size)
        if (len(attention) < pages or len(attention) > layout.max_blocks_per_seq
                or any(not 0 <= page < layout.num_kv_pages for page in attention)):
            raise ValueError(f"{layout.config.name} request lacks valid attention pages for {seq_len} tokens")
        return attention, state[0]

    def _run_decode_tokens(
        self, model: RuntimeModel, token_ids: torch.Tensor, seq_lens: list[int],
        attention_pages: list[list[int]], state_blocks: list[int], *, scratch: bool = False,
        emit_logits: bool = True,
    ) -> torch.Tensor | None:
        from pypto_serving.model.qwen3_8_27b.task_args import _DECODE_ORDER  # noqa: PLC0415

        layout = self._layout
        cache = self._require_cache()
        batch_size = len(seq_lens)
        if not 0 < batch_size <= layout.max_batch_size or token_ids.numel() != batch_size:
            raise ValueError(f"{layout.config.name} decode batch size or token count is invalid")
        if len(attention_pages) != batch_size or len(state_blocks) != batch_size:
            raise ValueError(f"{layout.config.name} decode cache metadata does not match its batch")
        pad = layout.decode_batch_pad
        embed = self._tasks["embed"]
        embed.tensors["input_ids"].zero_()
        embed.tensors["input_ids"][:batch_size] = token_ids.to(torch.int32).reshape(-1)
        self._active_values = {
            "embed_weight": self._device["embed_weight"],
            "out": self._scratch["decode_delta_a"],
        }
        self._run_task(self._compiled.decode_embedding, embed)

        decode = self._tasks["decode"]
        attn = decode.tensors
        request_pages = torch.zeros((pad, layout.max_blocks_per_seq), dtype=torch.int32)
        attn["seq_lens"].fill_(1)
        positions = torch.zeros(pad, dtype=torch.int64)
        for row in range(pad):
            if row < batch_size:
                length = int(seq_lens[row])
                if not 0 < length <= layout.max_seq_len:
                    raise ValueError(
                        f"{layout.config.name} decode sequence length is outside configured context"
                    )
                pages = attention_pages[row]
                required_pages = math.ceil(length / layout.page_size)
                if not required_pages <= len(pages) <= layout.max_blocks_per_seq:
                    raise ValueError(f"{layout.config.name} decode is missing attention pages")
                request_pages[row, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
                attn["seq_lens"][row] = length
                positions[row] = length - 1
            else:
                request_pages[row, 0] = layout.decode_scratch_kv_page(row)
        cos, sin = _rotary_tables(positions, model.config.rope_theta, layout.config.rotary_dim)
        attn["rope_cos"].copy_(cos)
        attn["rope_sin"].copy_(sin)

        state_rows = attn["state_rows"].view(layout.config.num_linear_layers, pad)
        for local, layer in enumerate(layout.gdn_layers):
            for row in range(pad):
                state_rows[local, row] = (
                    layout.decode_scratch_state_row(row)
                    if scratch or row >= batch_size
                    else layout.state_row(state_blocks[row], layer)
                )
        tables = attn["block_tables"].view(len(layout.attention_layers), pad, -1)
        for local, layer in enumerate(layout.attention_layers):
            page_base = layout.attention_layer_base(layer) // layout.page_size
            torch.add(request_pages, page_base, out=tables[local])

        if not self._decode_weight_views:
            self._decode_weight_views = {
                name: self._full_weight(name) for name in _DECODE_ORDER if name in self._compiled.weights
            }
        residual = self._scratch["decode_residual_b"]
        delta = self._scratch["decode_delta_b"]
        self._active_values = {
            **self._decode_weight_views,
            "residual": self._device["zero_decode_residual"],
            "delta": self._scratch["decode_delta_a"],
            "residual_out": residual, "mlp_out": delta, "group_start": 0,
            "tail_mask": self._device["tail_mask"],
            "conv_state": cache.conv_state, "final_state": cache.final_state,
            "k_pages": cache.k_pages, "v_pages": cache.v_pages,
        }
        kernels = self._compiled.decode_fwd_by_rows
        self._run_task(kernels.get(batch_size, kernels[pad]), decode)

        # Intermediate prompt tokens only need their recurrent and KV updates.
        # The next input token is already known, so their logits are discarded.
        if not emit_logits:
            return None

        head = self._tasks["head"]
        self._active_values = {
            "residual": residual, "delta": delta,
            "norm_w": self._device["final_norm_w"], "lm_w": self._device["lm_w"],
            "valid_rows": batch_size,
        }
        self._run_task(self._compiled.final_head, head)
        return head.tensors["logits"][:batch_size, :layout.config.vocab_size].clone()

    def run_prefill(self, model: RuntimeModel, batch: PrefillBatch) -> PrefillResult:
        """Prefill aligned spans and handle remaining tokens with decode."""
        model_name = self._layout.config.name
        count = len(batch.request_ids)
        if not 0 < count <= self._layout.max_batch_size or len(batch.block_ids_by_group) != count:
            raise ValueError(f"{model_name} prefill needs a nonempty batch with grouped cache IDs")
        if any(len(values) != count for values in (
            batch.chunk_starts, batch.chunk_lens, batch.seq_lens, batch.chunk_offsets,
        )):
            raise ValueError(f"{model_name} prefill metadata does not match its request count")
        token_ids = batch.token_ids.reshape(-1)
        starts: list[int] = []
        lengths: list[int] = []
        offsets: list[int] = []
        page_ids: list[list[int]] = []
        state_blocks: list[int] = []
        for row in range(count):
            start = batch.chunk_starts[row]
            length = batch.chunk_lens[row]
            seq_len = batch.seq_lens[row]
            offset = batch.chunk_offsets[row]
            if length <= 0 or start < 0 or seq_len != start + length or seq_len > self._layout.max_seq_len:
                raise ValueError(f"{model_name} prefill chunk positions are inconsistent")
            if offset < 0 or offset + length > token_ids.numel():
                raise ValueError(f"{model_name} prefill token offset exceeds packed input")
            pages, state_block = self._group_ids(batch.block_ids_by_group[row], self._layout, seq_len)
            starts.append(start)
            lengths.append(length)
            offsets.append(offset)
            page_ids.append(pages)
            state_blocks.append(state_block)

        if len(set(state_blocks)) != count:
            raise ValueError(f"{model_name} prefill requests must own distinct GDN state blocks")
        page_owners: dict[int, bool] = {}
        for start, length, pages in zip(starts, lengths, page_ids, strict=True):
            visible = pages[:math.ceil((start + length) / self._layout.page_size)]
            if len(set(visible)) != len(visible):
                raise ValueError(f"{model_name} prefill logical pages must map to distinct physical pages")
            for index, page in enumerate(visible):
                writable = index >= start // self._layout.page_size
                if page in page_owners and (writable or page_owners[page]):
                    raise ValueError(f"{model_name} prefill writes overlap another request's attention pages")
                page_owners[page] = writable

        gdn_count = self._layout.config.num_linear_layers
        for row, start in enumerate(starts):
            if start == 0:
                self._zero_state_range(state_blocks[row] * gdn_count, gdn_count)

        consumed = [0] * count
        logits: list[torch.Tensor | None] = [None] * count
        alignment = self._layout.kernel_config.PREFILL_REQUEST_ALIGN
        while any(consumed[row] < lengths[row] for row in range(count)):
            packed_rows: list[int] = []
            packed_lengths: list[int] = []
            budget = self._layout.prefill_tokens if self._layout.packed_prefill else 0
            for row in range(count):
                position = starts[row] + consumed[row]
                remaining = lengths[row] - consumed[row]
                length = min(budget, remaining - remaining % alignment) if position % alignment == 0 else 0
                if length:
                    packed_rows.append(row)
                    packed_lengths.append(length)
                    budget -= length
                if budget == 0:
                    break
            active = [row for row in range(count) if consumed[row] < lengths[row]]
            # Give an unaligned owner a chance to contribute to the full extent.
            unaligned = [row for row in active if (starts[row] + consumed[row]) % alignment]
            if packed_rows and (budget == 0 or not unaligned):
                spans = [token_ids[offsets[row] + consumed[row]:offsets[row] + consumed[row] + length]
                         for row, length in zip(packed_rows, packed_lengths, strict=True)]
                packed_logits = self._run_prefill_chunk(
                    model, spans, [starts[row] + consumed[row] for row in packed_rows],
                    [page_ids[row] for row in packed_rows],
                    [state_blocks[row] * gdn_count for row in packed_rows],
                )
                for index, (row, length) in enumerate(zip(packed_rows, packed_lengths, strict=True)):
                    logits[row] = packed_logits[index]
                    consumed[row] += length
                continue

            decode_rows = unaligned if self._layout.packed_prefill and unaligned else active
            if decode_rows:
                tokens = torch.stack([
                    token_ids[offsets[row] + consumed[row]] for row in decode_rows
                ])
                positions = [starts[row] + consumed[row] + 1 for row in decode_rows]
                needs_logits = any(consumed[row] + 1 == lengths[row] for row in decode_rows)
                decoded = self._run_decode_tokens(
                    model, tokens, positions,
                    [page_ids[row] for row in decode_rows],
                    [state_blocks[row] for row in decode_rows],
                    emit_logits=needs_logits,
                )
                for index, row in enumerate(decode_rows):
                    consumed[row] += 1
                    if consumed[row] == lengths[row]:
                        if decoded is None:
                            raise RuntimeError(f"{model_name} terminal prefill token produced no logits")
                        logits[row] = decoded[index]

        if any(value is None for value in logits):
            raise RuntimeError(f"{model_name} prefill produced no logits for a request")
        for row, seq_len in enumerate(batch.seq_lens):
            if row < len(batch.kv_allocations):
                batch.kv_allocations[row].tokens_used = max(
                    batch.kv_allocations[row].tokens_used, seq_len
                )
        return PrefillResult(last_hidden=None,
                             logits=torch.stack([value for value in logits if value is not None]))

    def run_decode(self, model: RuntimeModel, batch: DecodeBatch) -> DecodeResult:
        """Embed one token per request, run all layers, and score the last stream."""
        model_name = self._layout.config.name
        count = len(batch.request_ids)
        if not 0 < count <= self._layout.max_batch_size or len(batch.block_ids_by_group) != count:
            raise ValueError(f"{model_name} decode needs a nonempty batch with grouped cache IDs")
        lengths = [int(value) for value in batch.seq_lens.reshape(-1).tolist()]
        if len(lengths) != count:
            raise ValueError(f"{model_name} decode token and sequence rows disagree")
        pages, states = zip(*(
            self._group_ids(row, self._layout, length)
            for row, length in zip(batch.block_ids_by_group, lengths, strict=True)
        ), strict=True)
        logits = self._run_decode_tokens(model, batch.token_ids.reshape(-1), lengths,
                                         list(pages), list(states))
        for row, allocation in enumerate(batch.kv_allocations):
            allocation.tokens_used = max(allocation.tokens_used, lengths[row])
        return DecodeResult(hidden_states=None, logits=logits)

    def close(self) -> None:
        """Release physical caches, scratch and static uploads before closing the worker."""
        self._decode_weight_views.clear()
        worker = self._l3_worker
        if worker is None:
            return
        cache = self._cache
        if cache is not None:
            self._cache_pending_free.update(
                k_pages=cache.k_pages, v_pages=cache.v_pages,
                conv_state=cache.conv_state, final_state=cache.final_state,
            )
            self._cache = None
        try:
            for tensors in (self._cache_pending_free, self._scratch, self._device):
                for name, tensor in list(tensors.items()):
                    try:
                        worker.free_tensor(tensor)
                    except Exception:
                        logger.exception("Failed to free %s device tensor %s", self._layout.config.name, name)
                    else:
                        del tensors[name]
        finally:
            # Worker shutdown also reclaims allocations whose explicit free failed.
            worker.close()
            self._cache_pending_free.clear()
            self._scratch.clear()
            self._device.clear()
            self._reset_l3_dispatch()
            self._l3_worker = None
