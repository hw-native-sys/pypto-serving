# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native 2-slot ping-pong runner for DeepSeek V4.1 A3 W8A8 kernels."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import threading

import torch

from pypto_serving.config.types import DecodeBatch, DecodeResult, PrefillBatch, PrefillResult, RuntimeConfig
from pypto_serving.tools.profile import profile_span

from .cache_pools import A3CacheLayout, A3CachePools, BLOCK_SIZE
from .device_views import resident_graph_argument
from .dspark import (
    A3DSparkEngine,
    DSPARK_CONTEXT_ROWS,
    DSPARK_DECODE_CONTEXT_ROWS,
    DSPARK_SPEC_TOKENS,
    DSPARK_VERIFY_ROWS,
    accept_verified_tokens,
)
from .engram import HostEngram
from .lib_loader import build_a3_run_config, compile_a3_programs, load_w8a8_modules
from .weights import ENGRAM_K, V41_A3_DEFAULTS, AttentionFormat, Checkpoint, ResidentWeights

logger = logging.getLogger(__name__)

PIPELINE_SLOTS = 2
PREFILL_REPLAY_SLOT = PIPELINE_SLOTS
PREFILL_HOST_SLOTS = PIPELINE_SLOTS + 1
MAX_LOGIT_ROWS = 16
SAMPLED_IDS_PAD = 8
PREFILL_CAPACITY = 8192
PREFILL_MOE_TOKENS = 2048
INDEX_TOPK = 512
CANDIDATE_TOPK_BLOCKS = 2048
TAP_WIDTH = 15360


@dataclass
class RequestState:
    """Live per-request ownership inside one A3 DP partition."""

    request_id: str
    dp: int
    state_slot: int
    prompt_len: int
    committed: int = 0


@dataclass(frozen=True)
class PreparedPrefillSlot:
    """Host-prepared metadata bound to one prefill ping-pong slot."""

    buffer_slot: int
    dp_groups: dict[int, list[tuple[str, int, int, int, tuple[int, ...], dict[str, tuple[int, ...]], bool]]]
    row_to_selection: list[tuple[int, int] | None]  # (owner_rank, logit_slot) or None for intermediate
    dense_engram_uploads: dict[int, torch.Tensor]
    prefix_restores: tuple[tuple[str, int, int, tuple[int, ...], dict[str, tuple[int, ...]]], ...]
    tap_plans: tuple[tuple[str, int, int, tuple[int, ...]], ...] = ()


@dataclass(frozen=True)
class PreparedDecodeSlot:
    """Host-prepared metadata bound to one decode ping-pong slot."""

    buffer_slot: int
    rows: tuple[tuple[str, int, int, int, int], ...]  # (request_id, dp, position, owner_rank, logit_slot)
    dp_token_positions: dict[int, list[tuple[str, int, int]]]  # dp -> [(request_id, local_row, position)]


@dataclass
class PendingPrefill:
    buffer_slot: int
    handle: object
    batch: PrefillBatch
    prepared: PreparedPrefillSlot
    allow_device_greedy: bool
    wait_for_scratch: object = None
    scratch_released: threading.Event = field(default_factory=threading.Event)
    reclaim_error: BaseException | None = None

    def wait_scratch_released(self) -> None:
        self.scratch_released.wait()
        if self.reclaim_error is not None:
            raise self.reclaim_error


@dataclass
class PendingDecode:
    buffer_slot: int
    handle: object
    batch: DecodeBatch
    prepared: PreparedDecodeSlot
    allow_device_greedy: bool


def _window_slots_and_indices(
    positions: list[int],
    owners: list[int],
    window_tables: list[tuple[int, ...]],
    window_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute paged SWA write slots and causal read indices supporting cyclic window rings."""
    count = len(positions)
    if count == 0:
        return torch.empty(0, dtype=torch.int64), torch.empty((0, window_size), dtype=torch.int32)
    slots = torch.empty(count, dtype=torch.int64)
    indices = torch.full((count, window_size), -1, dtype=torch.int32)
    for row, (pos, req) in enumerate(zip(positions, owners, strict=True)):
        table = window_tables[req]
        ring_len = len(table)
        if ring_len <= 0:
            raise ValueError("A3 window block table must not be empty")
        write_block = table[(pos // BLOCK_SIZE) % ring_len]
        if write_block < 0:
            raise ValueError("A3 window write block has no physical allocation")
        slots[row] = write_block * BLOCK_SIZE + (pos % BLOCK_SIZE)
        vis_len = min(pos + 1, window_size)
        start = pos - vis_len + 1
        for k in range(vis_len):
            vp = start + k
            read_block = table[(vp // BLOCK_SIZE) % ring_len]
            if read_block < 0:
                raise ValueError("A3 window read block has no physical allocation")
            indices[row, k] = read_block * BLOCK_SIZE + (vp % BLOCK_SIZE)
    return slots, indices


def _compressed_slots(
    positions: list[int],
    owners: list[int],
    block_tables: list[tuple[int, ...]],
    *,
    ratio: int,
    publish_only_complete: bool,
) -> torch.Tensor:
    """Map absolute token positions to physical compressed KV/index rows."""
    count = len(positions)
    slots = torch.full((count,), -1, dtype=torch.int64)
    for row, (pos, req) in enumerate(zip(positions, owners, strict=True)):
        if publish_only_complete and ratio > 1 and (pos + 1) % ratio != 0:
            continue
        logical = pos // ratio
        logical_page = logical // BLOCK_SIZE
        offset = logical % BLOCK_SIZE
        table = block_tables[req]
        if logical_page >= len(table) or table[logical_page] < 0:
            raise ValueError(f"A3 compressed block table missing logical page {logical_page}")
        slots[row] = table[logical_page] * BLOCK_SIZE + offset
    return slots


def _select_decode_capacity(request_slots: int) -> int:
    for cap in (16, 32, 80):
        if request_slots <= cap:
            return cap
    raise ValueError(f"request_slots={request_slots} exceeds A3 decode capacity")


def _bind_program_args(callable_spec, bindings: dict[str, object]) -> tuple[object, ...]:
    """Order bound arguments strictly according to compiled L3Callable.param_names."""
    param_names = callable_spec.param_names
    if not param_names:
        raise RuntimeError(f"Compiled callable {callable_spec.name!r} has no param_names metadata")
    missing = [name for name in param_names if name not in bindings]
    if missing:
        raise KeyError(f"Missing arguments for {callable_spec.name}: {missing}")
    return tuple(bindings[name] for name in param_names)


def _extract_outputs(
    logits_buf: torch.Tensor,
    sampled_buf: torch.Tensor,
    selections: list[tuple[int, int] | None],
    vocab_size: int,
    *,
    allow_device_greedy: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Extract either device greedy token IDs or host FP32 logits from one completed slot."""
    if not selections:
        return (
            (None, torch.empty(0, dtype=torch.int64))
            if allow_device_greedy
            else (torch.empty((0, vocab_size), dtype=torch.float32), None)
        )
    if allow_device_greedy:
        token_ids = [
            int(sampled_buf[rank, row, 0].item()) if sel is not None else 0
            for sel in selections
            for rank, row in ((sel if sel is not None else (0, 0)),)
        ]
        return None, torch.tensor(token_ids, dtype=torch.int64)
    rows = []
    for sel in selections:
        if sel is None:
            rows.append(torch.zeros(vocab_size, dtype=torch.float32))
        else:
            rank, slot_idx = sel
            row = logits_buf[rank, slot_idx]
            if row.numel() != vocab_size:
                raise ValueError(f"A3 graph returned {row.numel()} logits, expected {vocab_size}")
            rows.append(row.float().clone())
    return torch.stack(rows), None


class A3ModelRunner:
    """Native Serving runner for DeepSeek V4.1 A3 backed by pypto-lib w8a8 and 2-slot async ping-pong."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        device_ids: tuple[int, ...] | list[int],
        runtime: RuntimeConfig,
        vocab_size: int,
        execution_role: str = "mixed",
        num_speculative_tokens: int = 0,
        capture_prefill_tail: bool = False,
        tp_size: int = 4,
        dp_size: int = 4,
        ep_size: int = 16,
        pypto_build_dir: str | None = None,
        ring_heap=None,
        ring_dep_pool=None,
        ring_task_window=None,
        lib_root: str | Path | None = None,
    ):
        if len(device_ids) != ep_size or len(set(device_ids)) != ep_size:
            raise ValueError(f"DeepSeek V4.1 A3 serving requires {ep_size} distinct devices")
        if tp_size * dp_size != ep_size or tp_size not in (1, 2, 4):
            raise ValueError(f"Unsupported A3 topology tp={tp_size}, dp={dp_size}, ep={ep_size}")
        if num_speculative_tokens not in (0, DSPARK_SPEC_TOKENS):
            raise ValueError(
                f"DeepSeek V4.1 A3 supports num_speculative_tokens in (0, {DSPARK_SPEC_TOKENS}), "
                f"got {num_speculative_tokens}"
            )

        self.model_path = Path(model_dir).expanduser().resolve()
        self.device_ids = tuple(int(d) for d in device_ids)
        self.runtime_config = runtime
        self.vocab_size = vocab_size
        self.execution_role = execution_role
        self.num_speculative_tokens = num_speculative_tokens
        self.capture_prefill_tail = bool(capture_prefill_tail)
        self.speculative = num_speculative_tokens == DSPARK_SPEC_TOKENS
        self.has_draft_cache = self.speculative or self.capture_prefill_tail
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.ep_size = ep_size
        self.groups = {g.name: g for g in runtime.kv_cache_groups}
        self.context_capacity = runtime.max_seq_len
        self.request_slots = int(self.groups["c1a"].max_requests_per_partition or 1)
        self.decode_capacity = 80 if self.speculative else _select_decode_capacity(self.request_slots)
        self.prefill_capacity = PREFILL_CAPACITY
        self._prefill_tap_rows = self.request_slots * DSPARK_CONTEXT_ROWS if self.has_draft_cache else 1
        self._decode_tap_slots = min(self.request_slots, MAX_LOGIT_ROWS)
        self._decode_tap_rows = (
            self._decode_tap_slots * DSPARK_DECODE_CONTEXT_ROWS if self.speculative else 1
        )
        self.prefix_alignment = math.lcm(*(g.spec.token_capacity for g in runtime.kv_cache_groups))

        self.phases: tuple[str, ...] = (
            ("prefill", "decode") if execution_role == "mixed" else (execution_role,)
        )
        self.attention_format = AttentionFormat.read(self.model_path)
        self._modules = load_w8a8_modules(
            attention_format=self.attention_format,
            tp_size=tp_size,
            dp_size=dp_size,
            ep_size=ep_size,
            request_slots=self.request_slots,
            decode_capacity=self.decode_capacity,
            capture_decode_taps=self.speculative,
            phases=self.phases,
            include_dspark_context=self.has_draft_cache,
            include_dspark_drafter=self.speculative,
            lib_root=lib_root,
        )
        w8a8_cfg = self._modules["config"]
        self.packed_routed_weights = bool(w8a8_cfg.PACKED_ROUTED_WEIGHTS)
        self.run_config = build_a3_run_config(
            device_ids=self.device_ids,
            pypto_build_dir=pypto_build_dir,
            ring_heap=ring_heap,
            ring_dep_pool=ring_dep_pool,
            ring_task_window=ring_task_window,
            include_prefill="prefill" in self.phases,
        )
        self.programs = compile_a3_programs(
            self._modules,
            run_config=self.run_config,
            phases=self.phases,
            tp_size=tp_size,
            include_dspark_context=self.has_draft_cache,
            include_dspark_drafter=self.speculative,
            canonicalize_devices=True,
        )

        # Load checkpoint metadata, weights helper, and host Engram.
        from tokenizers import Tokenizer

        self.checkpoint = Checkpoint(self.model_path)
        native_tokenizer = Tokenizer.from_file(str(self.model_path / "tokenizer.json"))
        native_tokenizer.no_padding()
        self.weights = ResidentWeights(
            self.checkpoint,
            tp_size=tp_size,
            ep_size=ep_size,
            packed_routed_weights=self.packed_routed_weights,
        )
        self.engram = HostEngram(
            self.checkpoint,
            native_tokenizer,
            engram_ops=self._modules["engram"],
        )

        # Cache layout & block table widths.
        self.cache_layout = A3CacheLayout.from_groups(
            self.groups,
            request_slots=self.request_slots,
            include_draft_cache=self.has_draft_cache,
        )
        self.c2a_table_pages = self.groups["c2a"].max_blocks_per_seq
        self.c1a_table_pages = self.groups["c1a"].max_blocks_per_seq

        self.dspark: A3DSparkEngine | None = (
            A3DSparkEngine(
                checkpoint=self.checkpoint,
                modules=self._modules,
                programs=self.programs,
                tp_size=tp_size,
                dp_size=dp_size,
                ep_size=ep_size,
                include_drafter=self.speculative,
                run_config=self.run_config,
            )
            if self.has_draft_cache
            else None
        )

        # Pre-allocate shared-memory host buffers BEFORE DistributedWorker forks:
        # 2 ping-pong pipeline slots plus 1 dedicated prefill prefix-replay slot.
        self._prefill_host_slots: list[dict[str, torch.Tensor]] = []
        self._prefill_replay_slot = PREFILL_REPLAY_SLOT
        self._decode_host_slots: list[dict[str, torch.Tensor]] = []
        inherited: list[torch.Tensor] = []
        if "prefill" in self.phases:
            for _ in range(PREFILL_HOST_SLOTS):
                slot_bufs = self._alloc_prefill_host_slot()
                self._prefill_host_slots.append(slot_bufs)
                inherited.extend(slot_bufs.values())
        if "decode" in self.phases:
            for _ in range(PIPELINE_SLOTS):
                slot_bufs = self._alloc_decode_host_slot()
                self._decode_host_slots.append(slot_bufs)
                inherited.extend(slot_bufs.values())
        if self.dspark is not None:
            inherited.extend(self.dspark.inherited_host_tensors())

        from pypto.runtime import DistributedWorker

        compiled_list = [spec.compiled for spec in self.programs.values()]
        self.worker = DistributedWorker(
            compiled_list,
            config=self.run_config,
            persistent=True,
            reset_persistent_windows=False,
            inherited_host_tensors=inherited,
        )
        self.worker._reset_persistent_windows = False

        # Allocate exportable native KV/index/state/draft cache pools directly on DistributedWorker.
        self.cache_pools = A3CachePools(
            self.worker,
            self.cache_layout,
            ranks=self.ep_size,
            exportable=True,
        )

        # Allocate and upload resident weights + RoPE tables + static/scratch device tensors.
        self._resident_args: dict[str, object] = {}
        self._prefill_scratch_args: dict[str, object] = {}
        self._decode_scratch_args: dict[str, object] = {}
        self._prefill_target_hidden_shards: list = []
        self._decode_target_hidden_shards: list = []
        self._prefill_engram_device_shards: list = []
        self._init_device_resources()

        # Pre-bind per-slot L3 argument tuples.
        self._prefill_bound_args: list[tuple[object, ...]] = []
        self._decode_bound_args: list[tuple[object, ...]] = []
        if "prefill" in self.phases:
            for slot in range(len(self._prefill_host_slots)):
                bindings = self._build_phase_bindings("prefill", self._prefill_host_slots[slot])
                self._prefill_bound_args.append(_bind_program_args(self.programs["prefill"], bindings))
        if "decode" in self.phases:
            for slot in range(PIPELINE_SLOTS):
                bindings = self._build_phase_bindings("decode", self._decode_host_slots[slot])
                self._decode_bound_args.append(_bind_program_args(self.programs["decode"], bindings))

        # Request slot tracking and synchronization.
        self._lock = threading.RLock()
        self._requests: dict[str, RequestState] = {}
        self._free_slots: list[list[int]] = [list(range(self.request_slots)) for _ in range(self.dp_size)]
        self._in_flight_prefill: PendingPrefill | None = None
        self._in_flight_decode: dict[int, PendingDecode] = {}
        self.extension = None

    def _alloc_prefill_host_slot(self) -> dict[str, torch.Tensor]:
        ranks = self.ep_size
        cap = self.prefill_capacity
        d = V41_A3_DEFAULTS.hidden_size
        hc_mult = V41_A3_DEFAULTS.hc_mult
        engram_heads = (V41_A3_DEFAULTS.engram_max_ngram_size - 1) * V41_A3_DEFAULTS.engram_n_heads
        engram_width = V41_A3_DEFAULTS.engram_head_dim
        slots = self.request_slots

        initial_pre = torch.zeros((ranks, cap, hc_mult), dtype=torch.float32).share_memory_()
        initial_pre[:, :, 0] = 1.0
        engram_inverse = torch.zeros((ranks, 1 + 2 * cap * engram_heads), dtype=torch.int32).share_memory_()
        engram_inverse[:, 0] = 1  # idle sentinel: zeroes engram_lookup on-device

        return {
            "embedding": torch.zeros((ranks, cap, d), dtype=torch.bfloat16).share_memory_(),
            "engram_unique": torch.zeros((ranks, cap * 2, engram_width), dtype=torch.bfloat16).share_memory_(),
            "engram_inverse": engram_inverse,
            "embedding_ids": torch.zeros((ranks, cap), dtype=torch.int64).share_memory_(),
            "initial_pre": initial_pre,
            "identity_rows": torch.full((ranks, cap), -1, dtype=torch.int32).share_memory_(),
            "replay_rows": torch.full((ranks, cap), -1, dtype=torch.int32).share_memory_(),
            "counts": torch.zeros((ranks, 2), dtype=torch.int32).share_memory_(),
            "position_ids": torch.full((ranks, 2, cap), -1, dtype=torch.int32).share_memory_(),
            "window_slots": torch.full((ranks, 2, cap), -1, dtype=torch.int64).share_memory_(),
            "window_indices": torch.full((ranks, 2, cap, 128), -1, dtype=torch.int32).share_memory_(),
            "c2a_compressed_slots": torch.full((ranks, cap), -1, dtype=torch.int64).share_memory_(),
            "c1a_compressed_slots": torch.full((ranks, cap), -1, dtype=torch.int64).share_memory_(),
            "token_to_req_indices": torch.full((ranks, 2, cap), -1, dtype=torch.int32).share_memory_(),
            "query_start_loc": torch.zeros((ranks, 2, slots + 1), dtype=torch.int32).share_memory_(),
            "c2a_index_block_table": torch.full(
                (ranks, slots, self.c2a_table_pages), -1, dtype=torch.int32
            ).share_memory_(),
            "c1a_index_block_table": torch.full(
                (ranks, slots, self.c1a_table_pages), -1, dtype=torch.int32
            ).share_memory_(),
            "state_block_table": torch.full((ranks, slots, 1), -1, dtype=torch.int32).share_memory_(),
            "logit_rows": torch.full((ranks, MAX_LOGIT_ROWS), -1, dtype=torch.int32).share_memory_(),
            "tap_row_indices": torch.full(
                (ranks, getattr(self, "_prefill_tap_rows", 1)), -1, dtype=torch.int32
            ).share_memory_(),
            "logits": torch.zeros((ranks, MAX_LOGIT_ROWS, self.vocab_size), dtype=torch.float32).share_memory_(),
            "sampled_ids": torch.zeros((ranks, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32).share_memory_(),
        }

    def _alloc_decode_host_slot(self) -> dict[str, torch.Tensor]:
        ranks = self.ep_size
        cap = self.decode_capacity
        d = V41_A3_DEFAULTS.hidden_size
        hc_mult = V41_A3_DEFAULTS.hc_mult
        slots = self.request_slots

        pre_mix = torch.zeros((ranks, cap, hc_mult), dtype=torch.float32).share_memory_()
        pre_mix[:, :, 0] = 1.0
        return {
            "engram_lookup": torch.zeros((ranks, 2, cap, ENGRAM_K), dtype=torch.bfloat16).share_memory_(),
            "x_hc": torch.zeros((ranks, cap, hc_mult, d), dtype=torch.float32).share_memory_(),
            "pre_mix": pre_mix,
            "window_slots": torch.full((ranks, cap), -1, dtype=torch.int64).share_memory_(),
            "window_indices": torch.full((ranks, cap, 128), -1, dtype=torch.int32).share_memory_(),
            "c2a_compressed_slots": torch.full((ranks, cap), -1, dtype=torch.int64).share_memory_(),
            "c1a_compressed_slots": torch.full((ranks, cap), -1, dtype=torch.int64).share_memory_(),
            "token_to_req_indices": torch.full((ranks, cap), -1, dtype=torch.int32).share_memory_(),
            "position_ids": torch.full((ranks, cap), -1, dtype=torch.int32).share_memory_(),
            "query_start_loc": torch.zeros((ranks, slots + 1), dtype=torch.int32).share_memory_(),
            "c2a_index_block_table": torch.full(
                (ranks, slots, self.c2a_table_pages), -1, dtype=torch.int32
            ).share_memory_(),
            "c1a_index_block_table": torch.full(
                (ranks, slots, self.c1a_table_pages), -1, dtype=torch.int32
            ).share_memory_(),
            "state_block_table": torch.full((ranks, slots, 1), -1, dtype=torch.int32).share_memory_(),
            "moe_num_tokens": torch.zeros((ranks,), dtype=torch.int32).share_memory_(),
            "attention_num_tokens": torch.zeros((ranks,), dtype=torch.int32).share_memory_(),
            "logit_row_indices": torch.full((ranks, MAX_LOGIT_ROWS), -1, dtype=torch.int32).share_memory_(),
            "tap_row_indices": torch.full(
                (ranks, getattr(self, "_decode_tap_rows", 1)), -1, dtype=torch.int32
            ).share_memory_(),
            "logits": torch.zeros((ranks, MAX_LOGIT_ROWS, self.vocab_size), dtype=torch.float32).share_memory_(),
            "sampled_ids": torch.zeros((ranks, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32).share_memory_(),
        }

    def _init_device_resources(self) -> None:
        from pypto.runtime import StackedDeviceTensor

        worker_ids = list(range(self.ep_size))
        needed_weights: set[str] = set()
        for phase in self.phases:
            needed_weights.update(self.programs[phase].param_names)

        # Allocate and upload resident model weights in parallel across ranks.
        per_rank_weights: list[dict[str, object]] = [{} for _ in range(self.ep_size)]
        for name, (shape, dtype) in self.weights.tensor_layouts.items():
            if name not in needed_weights:
                continue
            shards = [
                self.worker.alloc_tensor(shape, dtype, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            for rank, shard in enumerate(shards):
                per_rank_weights[rank][name] = shard
            self._resident_args[name] = shards

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="a3-weight-upload") as pool:
            futures = [
                pool.submit(self.weights.upload, self.worker, rank, per_rank_weights[rank])
                for rank in range(self.ep_size)
            ]
            for fut in futures:
                fut.result()

        # RoPE tables (static resident on device).
        rope_cos, rope_sin = self._modules["utils"].prepare_forward_rope_tables(self.context_capacity)
        for name, table in (("freqs_cos", rope_cos), ("freqs_sin", rope_sin)):
            shards = [
                self.worker.alloc_tensor(table.shape, table.dtype, init=table, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._resident_args[name] = StackedDeviceTensor(shards, (self.ep_size, *table.shape), worker_ids)

        if "decode" in self.phases:
            self._decode_target_hidden_shards = [
                self.worker.alloc_tensor((self._decode_tap_rows, TAP_WIDTH), torch.bfloat16, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._decode_scratch_args["target_hidden"] = StackedDeviceTensor(
                self._decode_target_hidden_shards,
                (self.ep_size, self._decode_tap_rows, TAP_WIDTH),
                worker_ids,
            )

        if "prefill" in self.phases:
            self._prefill_target_hidden_shards = [
                self.worker.alloc_tensor((self._prefill_tap_rows, TAP_WIDTH), torch.bfloat16, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._prefill_scratch_args["target_hidden"] = StackedDeviceTensor(
                self._prefill_target_hidden_shards,
                (self.ep_size, self._prefill_tap_rows, TAP_WIDTH),
                worker_ids,
            )
            d = V41_A3_DEFAULTS.hidden_size
            layers = V41_A3_DEFAULTS.num_hidden_layers
            hc_mult = V41_A3_DEFAULTS.hc_mult
            cap = self.prefill_capacity
            moe_rounds = math.ceil(cap / (PREFILL_MOE_TOKENS * self.tp_size))
            local_moe_rows = moe_rounds * PREFILL_MOE_TOKENS
            index_pool_blocks = min(
                CANDIDATE_TOPK_BLOCKS,
                ((self.c1a_table_pages + 1) * 16 + 31) // 32 * 32,
            )

            layer_range_init = torch.tensor([0, layers], dtype=torch.int32)
            layer_range_shards = [
                self.worker.alloc_tensor((2,), torch.int32, init=layer_range_init, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._prefill_scratch_args["layer_range"] = StackedDeviceTensor(
                layer_range_shards, (self.ep_size, 2), worker_ids
            )

            self._prefill_engram_device_shards = [
                self.worker.alloc_tensor((2, cap, ENGRAM_K), torch.bfloat16, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._prefill_scratch_args["engram_lookup"] = StackedDeviceTensor(
                self._prefill_engram_device_shards, (self.ep_size, 2, cap, ENGRAM_K), worker_ids
            )

            scratch_specs = {
                "topk_indices": ((cap, INDEX_TOPK), torch.int32),
                "pool_block_ids": ((cap, index_pool_blocks), torch.int32),
                "pool_block_counts": ((cap,), torch.int32),
                "moe_statistics": ((layers, moe_rounds, 3), torch.int32),
                "moe_gate_inputs": ((local_moe_rows, d), torch.bfloat16),
                "moe_route_indices": ((layers, local_moe_rows, 6), torch.int32),
                "moe_route_weights": ((layers, local_moe_rows, 6), torch.float32),
                "x_hc_out": ((cap, hc_mult, d), torch.float32),
                "attn_hc_out": ((cap, hc_mult, d), torch.float32),
                "pre_mix_out": ((cap, hc_mult), torch.float32),
            }
            for name, (shape, dtype) in scratch_specs.items():
                shards = [
                    self.worker.alloc_tensor(shape, dtype, worker_id=rank)
                    for rank in range(self.ep_size)
                ]
                self._prefill_scratch_args[name] = StackedDeviceTensor(
                    shards, (self.ep_size, *shape), worker_ids
                )

        if self.dspark is not None:
            self.dspark.attach(
                self.worker,
                self.cache_pools,
                rope_cos_cpu=rope_cos,
                rope_sin_cpu=rope_sin,
            )

    def _build_phase_bindings(self, phase: str, host_slot: dict[str, torch.Tensor]) -> dict[str, object]:
        from pypto.runtime import StackedDeviceTensor

        worker_ids = list(range(self.ep_size))
        callable_spec = self.programs[phase]
        program = callable_spec.compiled
        get_metadata = getattr(program, "_get_metadata", None)
        if callable(get_metadata):
            param_infos, _, _ = get_metadata()
            param_meta = {p.name.partition("__ssa_v")[0]: p for p in param_infos}
        else:
            param_meta = {p.name.partition("__ssa_v")[0]: p for p in program.parameters}
        bindings: dict[str, object] = {}

        # Weights (bound as NZ banks where required by compiled parameter metadata).
        for name, value in self._resident_args.items():
            if name not in param_meta:
                continue
            if isinstance(value, list):
                bindings[name] = resident_graph_argument(value, worker_ids, param_meta[name])
            else:
                bindings[name] = value

        # Exportable native caches (5D/4D for prefill, flattened views for decode).
        cache_map = (
            self.cache_pools.prefill_shards if phase == "prefill" else self.cache_pools.decode_shards
        )
        for name, shards in cache_map.items():
            if name in param_meta:
                bindings[name] = StackedDeviceTensor(shards, (self.ep_size, *shards[0].shape), worker_ids)

        if phase == "prefill":
            bindings.update(self._prefill_scratch_args)
        else:
            bindings.update(self._decode_scratch_args)

        bindings.update(host_slot)
        return bindings

    # --- Request slot management ---

    def request_state(self, request_id: str) -> RequestState:
        with self._lock:
            return self._requests[request_id]

    def reserve_request(self, request_id: str, dp: int, prompt_len: int) -> RequestState | None:
        """Reserve a state slot in one DP partition (returns None when full)."""
        with self._lock:
            existing = self._requests.get(request_id)
            if existing is not None:
                return existing
            if not self._free_slots[dp]:
                return None
            slot = self._free_slots[dp].pop(0)
            state = RequestState(request_id=request_id, dp=dp, state_slot=slot, prompt_len=prompt_len)
            self._requests[request_id] = state
            return state

    def _admit_or_get(self, request_id: str, dp: int | None, prompt_len: int) -> RequestState:
        with self._lock:
            existing = self._requests.get(request_id)
            if existing is not None:
                return existing
            if dp is None:
                dp = max(range(self.dp_size), key=lambda p: len(self._free_slots[p]))
            state = self.reserve_request(request_id, dp, prompt_len)
            if state is None:
                raise RuntimeError(f"A3 DP partition {dp} has no free state slots for {request_id!r}")
            return state

    def mark_committed(self, request_id: str, committed: int) -> None:
        with self._lock:
            self._requests[request_id].committed = committed

    def _drain_in_flight_decode(self) -> None:
        with self._lock:
            pending_decodes = tuple(self._in_flight_decode.items())
        for slot, pending in pending_decodes:
            pending.handle.result()
            with self._lock:
                if self._in_flight_decode.get(slot) is pending:
                    self._in_flight_decode.pop(slot, None)

    def _drain_in_flight(self, *, request_ids: tuple[str, ...] | None = None) -> None:
        with self._lock:
            pending_prefill = self._in_flight_prefill
        if pending_prefill is not None:
            should_release_pending = request_ids is None or any(
                rid in pending_prefill.batch.request_ids for rid in request_ids
            )
            try:
                pending_prefill.handle.result()
            finally:
                if should_release_pending:
                    with self._lock:
                        if self._in_flight_prefill is pending_prefill:
                            self._in_flight_prefill = None
                    pending_prefill.scratch_released.set()
        self._drain_in_flight_decode()

    def release(self, request_ids) -> None:
        ids = tuple(request_ids)
        if not ids:
            return
        self._drain_in_flight(request_ids=ids)
        with self._lock:
            for rid in ids:
                if self.extension is not None:
                    self.extension.release_request(rid)
                self.engram.release(rid)
                state = self._requests.pop(rid, None)
                if state is not None:
                    self.cache_pools.reset_state_slot(state.dp, state.state_slot, tp_size=self.tp_size)
                    if getattr(self, "has_draft_cache", False):
                        self.cache_pools.reset_draft_slot(state.dp, state.state_slot, tp_size=self.tp_size)
                    self._free_slots[state.dp].append(state.state_slot)
                    self._free_slots[state.dp].sort()

    # --- Prefill 2-slot async pipeline ---

    def prepare_prefill(self, batch: PrefillBatch, *, buffer_slot: int) -> PreparedPrefillSlot:
        """Stage prefill metadata, embeddings, and compact Engram wave into host slot off-lane."""
        with profile_span("a3.prepare_prefill", args={"slot": buffer_slot}):
            chunks = tuple(tuple(tokens.tolist()) for tokens in batch.token_ids.split(batch.chunk_lens))
            partitions = batch.cache_partitions or [None] * len(batch.request_ids)
            dp_groups: dict[int, list] = {dp: [] for dp in range(self.dp_size)}
            row_to_selection: list[tuple[int, int] | None] = [None] * len(batch.request_ids)
            logit_counts = [0] * self.dp_size
            prefix_restores: list[tuple[str, int, int, tuple[int, ...], dict[str, tuple[int, ...]]]] = []
            tap_plans: list[tuple[str, int, int, tuple[int, ...]]] = []

            for row_idx, (rid, chunk, start, prompt_len, tables, dp) in enumerate(
                zip(
                    batch.request_ids,
                    chunks,
                    batch.chunk_starts,
                    batch.prompt_lens,
                    batch.block_ids_by_group,
                    partitions,
                    strict=True,
                )
            ):
                if dp is None:
                    state = self._requests.get(rid)
                    dp = state.dp if state is not None else (row_idx % self.dp_size)
                is_terminal = start + len(chunk) >= prompt_len
                prefix = batch.prefix_token_ids.get(rid)
                existing = self._requests.get(rid)
                if prefix and (existing is None or existing.committed == 0):
                    prefix_restores.append((rid, dp, prompt_len, tuple(prefix), tables))
                dp_groups[dp].append((rid, row_idx, start, prompt_len, chunk, tables, is_terminal))
                if is_terminal:
                    slot_idx = logit_counts[dp]
                    if slot_idx >= MAX_LOGIT_ROWS:
                        raise ValueError(f"A3 DP {dp} exceeded MAX_LOGIT_ROWS={MAX_LOGIT_ROWS}")
                    row_to_selection[row_idx] = (dp * self.tp_size, slot_idx)
                    logit_counts[dp] += 1

            bufs = self._prefill_host_slots[buffer_slot]
            dense_engram_uploads: dict[int, torch.Tensor] = {}

            for dp in range(self.dp_size):
                group = dp_groups[dp]
                owner = dp * self.tp_size
                peers = range(owner, owner + self.tp_size)
                if not group:
                    for rank in peers:
                        bufs["counts"][rank].zero_()
                        bufs["logit_rows"][rank].fill_(-1)
                        bufs["tap_row_indices"][rank].fill_(-1)
                        bufs["engram_inverse"][rank, 0] = 1
                    continue

                if len(group) > self.request_slots:
                    raise ValueError(f"A3 DP {dp} batch size {len(group)} exceeds request_slots={self.request_slots}")

                all_tokens: list[int] = []
                positions: list[int] = []
                owners: list[int] = []
                query_ends: list[int] = []
                window_tables: list[tuple[int, ...]] = []
                c2a_tables: list[tuple[int, ...]] = []
                c1a_tables: list[tuple[int, ...]] = []
                logit_rows = torch.full((MAX_LOGIT_ROWS,), -1, dtype=torch.int32)
                tap_rows = torch.full((getattr(self, "_prefill_tap_rows", 1),), -1, dtype=torch.int32)
                logit_idx = 0
                c2a_bt = torch.full((self.request_slots, self.c2a_table_pages), -1, dtype=torch.int32)
                c1a_bt = torch.full((self.request_slots, self.c1a_table_pages), -1, dtype=torch.int32)

                for local_req, (rid, _row_idx, start, _prompt_len, chunk, tables, is_terminal) in enumerate(group):
                    req_row_start = len(all_tokens)
                    chunk_len = len(chunk)
                    all_tokens.extend(chunk)
                    positions.extend(range(start, start + chunk_len))
                    owners.extend([local_req] * chunk_len)
                    query_ends.append(len(all_tokens))
                    window_tables.append(tuple(tables["window"]))
                    c2a_t = tuple(tables["c2a"])
                    c1a_t = tuple(tables["c1a"])
                    c2a_tables.append(c2a_t)
                    c1a_tables.append(c1a_t)
                    c2a_bt[local_req, : len(c2a_t)] = torch.tensor(c2a_t, dtype=torch.int32)
                    c1a_bt[local_req, : len(c1a_t)] = torch.tensor(c1a_t, dtype=torch.int32)
                    if is_terminal:
                        logit_rows[logit_idx] = len(all_tokens) - 1
                        logit_idx += 1
                    if getattr(self, "has_draft_cache", False) and chunk_len > 0:
                        tail_len = min(chunk_len, DSPARK_CONTEXT_ROWS)
                        tail_row_start = req_row_start + (chunk_len - tail_len)
                        tap_offset = local_req * DSPARK_CONTEXT_ROWS
                        tap_rows[tap_offset : tap_offset + tail_len] = torch.arange(
                            tail_row_start, tail_row_start + tail_len, dtype=torch.int32
                        )
                        tail_positions = tuple(range(start + chunk_len - tail_len, start + chunk_len))
                        tap_plans.append((rid, dp, tap_offset, tail_positions))

                count = len(all_tokens)
                if count > self.prefill_capacity:
                    raise ValueError(
                        f"A3 DP {dp} prefill chunk tokens {count} exceed capacity {self.prefill_capacity}"
                    )

                token_tensor = torch.tensor(all_tokens, dtype=torch.int64)
                emb = self.weights.lookup_rows(token_tensor)
                w_slots, w_indices = _window_slots_and_indices(positions, owners, window_tables)
                c2a_slots = _compressed_slots(
                    positions, owners, c2a_tables, ratio=2, publish_only_complete=True
                )
                c1a_slots = _compressed_slots(
                    positions, owners, c1a_tables, ratio=1, publish_only_complete=False
                )
                pos_tensor = torch.tensor(positions, dtype=torch.int32)
                owner_tensor = torch.tensor(owners, dtype=torch.int32)
                q_starts = torch.tensor(
                    [0, *query_ends, *([count] * (self.request_slots - len(group)))],
                    dtype=torch.int32,
                )
                order = torch.arange(count, dtype=torch.int32)

                for rank in peers:
                    bufs["embedding"][rank, :count].copy_(emb)
                    if count < self.prefill_capacity:
                        bufs["embedding"][rank, count:].zero_()
                    bufs["embedding_ids"][rank, :count].copy_(order.long())
                    if count < self.prefill_capacity:
                        bufs["embedding_ids"][rank, count:].zero_()
                    bufs["identity_rows"][rank, :count].copy_(order)
                    bufs["replay_rows"][rank, :count].copy_(order)
                    if count < self.prefill_capacity:
                        bufs["identity_rows"][rank, count:].fill_(-1)
                        bufs["replay_rows"][rank, count:].fill_(-1)
                    bufs["counts"][rank, 0] = count
                    bufs["counts"][rank, 1] = count
                    for stage in (0, 1):
                        bufs["position_ids"][rank, stage, :count].copy_(pos_tensor)
                        bufs["window_slots"][rank, stage, :count].copy_(w_slots)
                        bufs["window_indices"][rank, stage, :count].copy_(w_indices)
                        bufs["token_to_req_indices"][rank, stage, :count].copy_(owner_tensor)
                        if count < self.prefill_capacity:
                            bufs["position_ids"][rank, stage, count:].fill_(-1)
                            bufs["window_slots"][rank, stage, count:].fill_(-1)
                            bufs["window_indices"][rank, stage, count:].fill_(-1)
                            bufs["token_to_req_indices"][rank, stage, count:].fill_(-1)
                        bufs["query_start_loc"][rank, stage].copy_(q_starts)
                    bufs["c2a_compressed_slots"][rank, :count].copy_(c2a_slots)
                    bufs["c1a_compressed_slots"][rank, :count].copy_(c1a_slots)
                    if count < self.prefill_capacity:
                        bufs["c2a_compressed_slots"][rank, count:].fill_(-1)
                        bufs["c1a_compressed_slots"][rank, count:].fill_(-1)
                    bufs["c2a_index_block_table"][rank].copy_(c2a_bt)
                    bufs["c1a_index_block_table"][rank].copy_(c1a_bt)
                    bufs["tap_row_indices"][rank].copy_(tap_rows)
                    if rank == owner:
                        bufs["logit_rows"][rank].copy_(logit_rows)
                    else:
                        bufs["logit_rows"][rank].fill_(-1)

            return PreparedPrefillSlot(
                buffer_slot=buffer_slot,
                dp_groups=dp_groups,
                row_to_selection=row_to_selection,
                dense_engram_uploads=dense_engram_uploads,
                prefix_restores=tuple(prefix_restores),
                tap_plans=tuple(tap_plans),
            )

    def _wait_prefill_scratch(self) -> None:
        with self._lock:
            pending = self._in_flight_prefill
        if pending is not None:
            pending.wait_scratch_released()

    def dispatch_prepared_prefill(
        self, batch: PrefillBatch, prepared: PreparedPrefillSlot
    ) -> PendingPrefill:
        """Bind request state slots and Engram hashes on device lane, then submit non-blocking."""
        with profile_span("a3.dispatch_prefill", args={"slot": prepared.buffer_slot}):
            # Wait until prior prefill reclaim finishes reading shared device scratch and commits positions.
            self._wait_prefill_scratch()
            bufs = self._prefill_host_slots[prepared.buffer_slot]

            # Handle optional PD or standalone prefix checkpoint restore or replay fallback.
            replay_slot = getattr(self, "_prefill_replay_slot", PREFILL_REPLAY_SLOT)
            for rid, dp, prompt_len, prefix_tokens, tables in prepared.prefix_restores:
                state = self._admit_or_get(rid, dp, prompt_len)
                if state.committed >= len(prefix_tokens):
                    continue
                restored = False
                if self.extension is not None:
                    restored = self.extension.restore_prefix(rid, dp, state.state_slot, prefix_tokens, tables)
                if restored:
                    state.committed = len(prefix_tokens)
                else:
                    # Evicted rolling checkpoint or standalone prefix hit: replay chunks in dedicated slot.
                    self._replay_prefix_chunks(
                        rid, dp, prefix_tokens, tables, replay_slot=replay_slot
                    )

            for dp, group in prepared.dp_groups.items():
                owner = dp * self.tp_size
                peers = range(owner, owner + self.tp_size)
                if not group:
                    for rank in peers:
                        bufs["state_block_table"][rank].fill_(-1)
                    continue

                state_bt = torch.full((self.request_slots, 1), -1, dtype=torch.int32)
                hash_parts: list[torch.Tensor] = []
                for local_req, (rid, _row_idx, start, prompt_len, chunk, _tables, _term) in enumerate(group):
                    state = self._admit_or_get(rid, dp, prompt_len)
                    if start > 0 and state.committed != start:
                        raise ValueError(
                            f"A3 Prefill chunk start mismatch for {rid!r}: "
                            f"committed={state.committed} start={start}"
                        )
                    state_bt[local_req, 0] = state.state_slot
                    hash_parts.append(self.engram.hash_ids(chunk, start_pos=start, request_id=rid))

                hashes = torch.cat(hash_parts, dim=1)
                wave = self.engram.prepare_wave(hashes, self.prefill_capacity)
                inv = wave["engram_inverse"]
                for rank in peers:
                    bufs["state_block_table"][rank].copy_(state_bt)
                    bufs["engram_inverse"][rank, : inv.numel()].copy_(inv)
                    if "engram_unique" in wave:
                        uniq = wave["engram_unique"]
                        bufs["engram_unique"][rank, : uniq.shape[0]].copy_(uniq)
                    elif "engram_lookup" in wave:
                        lookup = wave["engram_lookup"]
                        dst = self._prefill_engram_device_shards[rank]
                        self.worker.copy_to(dst.data_ptr, lookup.data_ptr(), lookup.nbytes, worker_id=rank)

            args = self._prefill_bound_args[prepared.buffer_slot]
            handle = self.worker.submit(self.programs["prefill"].compiled, *args, config=self.run_config)
            pending = PendingPrefill(
                buffer_slot=prepared.buffer_slot,
                handle=handle,
                batch=batch,
                prepared=prepared,
                allow_device_greedy=bool(batch.allow_device_greedy_sampling),
            )
            pending.wait_for_scratch = pending.wait_scratch_released
            with self._lock:
                self._in_flight_prefill = pending
            return pending

    def _publish_prefill_taps(self, prepared: PreparedPrefillSlot) -> None:
        """Project captured prefill-tail target taps in parallel across DPs into draft_cache."""
        dspark = getattr(self, "dspark", None)
        if dspark is None or not prepared.tap_plans:
            return
        by_dp: dict[int, list[tuple[int, int, list[int]]]] = {}
        for rid, dp, tap_offset, tail_positions in prepared.tap_plans:
            state = self._requests[rid]
            by_dp.setdefault(dp, []).append((state.state_slot, tap_offset, list(tail_positions)))
        max_waves = max((len(items) for items in by_dp.values()), default=0)
        for wave_idx in range(max_waves):
            wave = {dp: items[wave_idx] for dp, items in by_dp.items() if wave_idx < len(items)}
            dspark.publish_context_wave(
                wave,
                self._prefill_target_hidden_shards,
                window_rows=DSPARK_CONTEXT_ROWS,
            )

    def _replay_prefix_chunks(
        self,
        request_id: str,
        dp: int,
        prefix_tokens: tuple[int, ...],
        tables: dict[str, tuple[int, ...]],
        *,
        replay_slot: int = PREFILL_REPLAY_SLOT,
    ) -> None:
        """Recompute evicted rolling window/state/draft_cache by replaying prefix chunks synchronously."""
        if replay_slot < PIPELINE_SLOTS or replay_slot >= len(self._prefill_host_slots):
            raise ValueError(
                f"A3 prefix replay requires a dedicated host slot outside ping-pong slots "
                f"0..{PIPELINE_SLOTS - 1}, got replay_slot={replay_slot} "
                f"(allocated={len(self._prefill_host_slots)})"
            )
        total = len(prefix_tokens)
        for start in range(0, total, self.prefill_capacity):
            chunk = prefix_tokens[start : start + self.prefill_capacity]
            replay_batch = PrefillBatch(
                request_ids=[request_id],
                token_ids=torch.tensor(chunk, dtype=torch.int64),
                input_embeddings=None,
                seq_lens=[start + len(chunk)],
                chunk_starts=[start],
                chunk_lens=[len(chunk)],
                chunk_offsets=[0],
                prompt_lens=[total + 1],  # non-terminal so no logits required
                block_ids=[],
                block_ids_by_group=[tables],
                cache_partitions=[dp],
            )
            prepared = self.prepare_prefill(replay_batch, buffer_slot=replay_slot)
            pending = self.dispatch_prepared_prefill(replay_batch, prepared)
            try:
                pending.handle.result()
                self._publish_prefill_taps(prepared)
                self.mark_committed(request_id, start + len(chunk))
            except BaseException as exc:
                pending.reclaim_error = exc
                raise
            finally:
                with self._lock:
                    if self._in_flight_prefill is pending:
                        self._in_flight_prefill = None
                pending.scratch_released.set()
        self.mark_committed(request_id, total)

    def reclaim_prepared_prefill(self, pending: PendingPrefill) -> PrefillResult:
        """Wait for prefill completion, project DSpark tail taps, extract outputs, and publish PD metadata."""
        with profile_span("a3.reclaim_prefill", args={"slot": pending.buffer_slot}):
            try:
                pending.handle.result()
                self._publish_prefill_taps(pending.prepared)
                for group in pending.prepared.dp_groups.values():
                    for rid, _row_idx, start, _prompt_len, chunk, _tables, _term in group:
                        self.mark_committed(rid, start + len(chunk))
                if self.extension is not None:
                    self.extension.publish(pending.batch)
            except BaseException as exc:
                pending.reclaim_error = exc
                raise
            finally:
                with self._lock:
                    if self._in_flight_prefill is pending:
                        self._in_flight_prefill = None
                pending.scratch_released.set()
            bufs = self._prefill_host_slots[pending.buffer_slot]
            logits, sampled_ids = _extract_outputs(
                bufs["logits"],
                bufs["sampled_ids"],
                pending.prepared.row_to_selection,
                self.vocab_size,
                allow_device_greedy=pending.allow_device_greedy,
            )
            return PrefillResult(last_hidden=None, logits=logits, sampled_token_ids=sampled_ids)

    def run_prefill_in_slot(
        self, batch: PrefillBatch, *, buffer_slot: int = 0, prepared: PreparedPrefillSlot | None = None
    ) -> PrefillResult:
        if prepared is None:
            prepared = self.prepare_prefill(batch, buffer_slot=buffer_slot)
        return self.reclaim_prepared_prefill(self.dispatch_prepared_prefill(batch, prepared))

    # --- Decode 2-slot async pipeline ---

    def prepare_decode(self, batch: DecodeBatch, *, buffer_slot: int) -> PreparedDecodeSlot:
        """Stage decode block tables, window indices, and counts into host slot off-lane."""
        with profile_span("a3.prepare_decode", args={"slot": buffer_slot}):
            partitions = batch.cache_partitions or [None] * len(batch.request_ids)
            seq_lens = batch.seq_lens.tolist()
            dp_groups: dict[int, list] = {dp: [] for dp in range(self.dp_size)}
            rows: list[tuple[str, int, int, int, int]] = []
            dp_token_positions: dict[int, list[tuple[str, int, int]]] = {dp: [] for dp in range(self.dp_size)}
            logit_counts = [0] * self.dp_size

            for row_idx, (rid, end_len, tables, dp) in enumerate(
                zip(batch.request_ids, seq_lens, batch.block_ids_by_group, partitions, strict=True)
            ):
                if dp is None:
                    dp = self._requests[rid].dp
                pos = int(end_len) - 1
                slot_idx = logit_counts[dp]
                if slot_idx >= MAX_LOGIT_ROWS:
                    raise ValueError(f"A3 DP {dp} decode batch exceeded MAX_LOGIT_ROWS={MAX_LOGIT_ROWS}")
                owner = dp * self.tp_size
                rows.append((rid, dp, pos, owner, slot_idx))
                dp_groups[dp].append((rid, pos, tables, slot_idx))
                dp_token_positions[dp].append((rid, len(dp_token_positions[dp]), pos))
                logit_counts[dp] += 1

            bufs = self._decode_host_slots[buffer_slot]
            for dp in range(self.dp_size):
                group = dp_groups[dp]
                owner = dp * self.tp_size
                peers = range(owner, owner + self.tp_size)
                if not group:
                    for rank in peers:
                        bufs["moe_num_tokens"][rank] = 0
                        bufs["attention_num_tokens"][rank] = 0
                        bufs["logit_row_indices"][rank].fill_(-1)
                        bufs["window_slots"][rank].fill_(-1)
                        bufs["window_indices"][rank].fill_(-1)
                        bufs["c2a_compressed_slots"][rank].fill_(-1)
                        bufs["c1a_compressed_slots"][rank].fill_(-1)
                        bufs["token_to_req_indices"][rank].fill_(-1)
                        bufs["position_ids"][rank].fill_(-1)
                        bufs["query_start_loc"][rank].zero_()
                        bufs["state_block_table"][rank].fill_(-1)
                    continue

                count = len(group)
                if count > self.decode_capacity:
                    raise ValueError(
                        f"A3 DP {dp} decode batch {count} exceeds decode_capacity={self.decode_capacity}"
                    )
                positions = [item[1] for item in group]
                owners = list(range(count))
                window_tables = [tuple(item[2]["window"]) for item in group]
                c2a_tables = [tuple(item[2]["c2a"]) for item in group]
                c1a_tables = [tuple(item[2]["c1a"]) for item in group]
                w_slots, w_indices = _window_slots_and_indices(positions, owners, window_tables)
                c2a_slots = _compressed_slots(
                    positions, owners, c2a_tables, ratio=2, publish_only_complete=True
                )
                c1a_slots = _compressed_slots(
                    positions, owners, c1a_tables, ratio=1, publish_only_complete=False
                )
                pos_tensor = torch.tensor(positions, dtype=torch.int32)
                owner_tensor = torch.tensor(owners, dtype=torch.int32)
                q_starts = torch.tensor(
                    [0, *range(1, count + 1), *([count] * (self.request_slots - count))],
                    dtype=torch.int32,
                )
                c2a_bt = torch.full((self.request_slots, self.c2a_table_pages), -1, dtype=torch.int32)
                c1a_bt = torch.full((self.request_slots, self.c1a_table_pages), -1, dtype=torch.int32)
                for req_idx, (c2a_t, c1a_t) in enumerate(zip(c2a_tables, c1a_tables, strict=True)):
                    c2a_bt[req_idx, : len(c2a_t)] = torch.tensor(c2a_t, dtype=torch.int32)
                    c1a_bt[req_idx, : len(c1a_t)] = torch.tensor(c1a_t, dtype=torch.int32)
                logit_rows = torch.full((MAX_LOGIT_ROWS,), -1, dtype=torch.int32)
                for req_idx in range(count):
                    logit_rows[req_idx] = req_idx

                for rank in peers:
                    bufs["moe_num_tokens"][rank] = count
                    bufs["attention_num_tokens"][rank] = count
                    bufs["window_slots"][rank, :count].copy_(w_slots)
                    bufs["window_indices"][rank, :count].copy_(w_indices)
                    bufs["c2a_compressed_slots"][rank, :count].copy_(c2a_slots)
                    bufs["c1a_compressed_slots"][rank, :count].copy_(c1a_slots)
                    bufs["token_to_req_indices"][rank, :count].copy_(owner_tensor)
                    bufs["position_ids"][rank, :count].copy_(pos_tensor)
                    if count < self.decode_capacity:
                        bufs["window_slots"][rank, count:].fill_(-1)
                        bufs["window_indices"][rank, count:].fill_(-1)
                        bufs["c2a_compressed_slots"][rank, count:].fill_(-1)
                        bufs["c1a_compressed_slots"][rank, count:].fill_(-1)
                        bufs["token_to_req_indices"][rank, count:].fill_(-1)
                        bufs["position_ids"][rank, count:].fill_(-1)
                    bufs["query_start_loc"][rank].copy_(q_starts)
                    bufs["c2a_index_block_table"][rank].copy_(c2a_bt)
                    bufs["c1a_index_block_table"][rank].copy_(c1a_bt)
                    if rank == owner:
                        bufs["logit_row_indices"][rank].copy_(logit_rows)
                    else:
                        bufs["logit_row_indices"][rank].fill_(-1)

            return PreparedDecodeSlot(
                buffer_slot=buffer_slot,
                rows=tuple(rows),
                dp_token_positions=dp_token_positions,
            )

    def dispatch_prepared_decode(
        self, batch: DecodeBatch, prepared: PreparedDecodeSlot
    ) -> PendingDecode:
        """Bind late-arriving tokens (embeddings + Engram + state slots) and submit non-blocking."""
        with profile_span("a3.dispatch_decode", args={"slot": prepared.buffer_slot}):
            prior = self._in_flight_decode.pop(prepared.buffer_slot, None)
            if prior is not None:
                prior.handle.result()
            if self.extension is not None:
                self.extension.restore(batch)

            bufs = self._decode_host_slots[prepared.buffer_slot]
            tokens_by_rid = {
                rid: int(tok)
                for rid, tok in zip(batch.request_ids, batch.token_ids.view(-1).tolist(), strict=True)
            }
            for dp, entries in prepared.dp_token_positions.items():
                owner = dp * self.tp_size
                peers = range(owner, owner + self.tp_size)
                if not entries:
                    continue
                count = len(entries)
                tok_ids = [tokens_by_rid[rid] for rid, _row, _pos in entries]
                emb = self.weights.lookup_rows(torch.tensor(tok_ids, dtype=torch.int64)).float()
                state_bt = torch.full((self.request_slots, 1), -1, dtype=torch.int32)
                engram_parts: list[torch.Tensor] = []
                for req_idx, (rid, _local_row, pos) in enumerate(entries):
                    state = self._requests[rid]
                    if state.committed != pos or state.dp != dp:
                        raise ValueError(
                            f"A3 Decode position or partition differs for {rid!r}: "
                            f"committed={state.committed} pos={pos} dp={state.dp} expected_dp={dp}"
                        )
                    state_bt[req_idx, 0] = state.state_slot
                    engram_parts.append(self.engram.lookup([tokens_by_rid[rid]], 1, start_pos=pos, request_id=rid))
                engram_cat = torch.cat(engram_parts, dim=1)  # [2, count, ENGRAM_K]

                for rank in peers:
                    bufs["state_block_table"][rank].copy_(state_bt)
                    bufs["x_hc"][rank, :count].copy_(emb.unsqueeze(1).expand(-1, V41_A3_DEFAULTS.hc_mult, -1))
                    if count < self.decode_capacity:
                        bufs["x_hc"][rank, count:].zero_()
                    bufs["pre_mix"][rank].zero_()
                    bufs["pre_mix"][rank, :, 0] = 1.0
                    bufs["engram_lookup"][rank, :, :count].copy_(engram_cat)
                    if count < self.decode_capacity:
                        bufs["engram_lookup"][rank, :, count:].zero_()

            args = self._decode_bound_args[prepared.buffer_slot]
            handle = self.worker.submit(self.programs["decode"].compiled, *args, config=self.run_config)
            for rid, _dp, pos, _owner, _slot_idx in prepared.rows:
                self.mark_committed(rid, pos + 1)
            pending = PendingDecode(
                buffer_slot=prepared.buffer_slot,
                handle=handle,
                batch=batch,
                prepared=prepared,
                allow_device_greedy=bool(batch.allow_device_greedy_sampling),
            )
            self._in_flight_decode[prepared.buffer_slot] = pending
            return pending

    def reclaim_prepared_decode(self, pending: PendingDecode) -> DecodeResult:
        """Wait for decode completion on output thread and extract greedy tokens or FP32 logits."""
        with profile_span("a3.reclaim_decode", args={"slot": pending.buffer_slot}):
            pending.handle.result()
            self._in_flight_decode.pop(pending.buffer_slot, None)
            selections: list[tuple[int, int] | None] = [
                (owner, slot_idx) for _rid, _dp, _pos, owner, slot_idx in pending.prepared.rows
            ]
            bufs = self._decode_host_slots[pending.buffer_slot]
            logits, sampled_ids = _extract_outputs(
                bufs["logits"],
                bufs["sampled_ids"],
                selections,
                self.vocab_size,
                allow_device_greedy=pending.allow_device_greedy,
            )
            return DecodeResult(hidden_states=None, logits=logits, sampled_token_ids=sampled_ids)

    def run_prepared_decode(
        self, batch: DecodeBatch, prepared: PreparedDecodeSlot | None = None, *, buffer_slot: int = 0
    ) -> DecodeResult:
        if prepared is None:
            prepared = self.prepare_decode(batch, buffer_slot=buffer_slot)
        return self.reclaim_prepared_decode(self.dispatch_prepared_decode(batch, prepared))

    def _can_speculate(self, anchor_pos: int, tables: dict[str, tuple[int, ...]]) -> bool:
        """Check whether five drafts plus the anchor fit both context capacity and allocated blocks."""
        if not self.speculative or self.dspark is None:
            return False
        if anchor_pos + DSPARK_VERIFY_ROWS > self.context_capacity:
            return False
        last_pos = anchor_pos + DSPARK_SPEC_TOKENS
        window_t = tables.get("window", ())
        c1a_t = tables.get("c1a", ())
        c2a_t = tables.get("c2a", ())
        if not window_t:
            return False
        c1a_page = last_pos // BLOCK_SIZE
        c2a_page = (last_pos // 2) // BLOCK_SIZE
        return (
            c1a_page < len(c1a_t)
            and c1a_t[c1a_page] >= 0
            and c2a_page < len(c2a_t)
            and c2a_t[c2a_page] >= 0
        )

    def run_speculative_decode(self, batch: DecodeBatch) -> DecodeResult:
        """Run one synchronous DSpark K=5 propose -> verify -> accept -> context-publish decode step."""
        if not self.speculative or self.dspark is None:
            raise RuntimeError("A3ModelRunner was not initialized for DSpark K=5 speculative decode")
        if not batch.request_ids:
            return DecodeResult(hidden_states=None, logits=None, accepted_token_ids=[], num_draft_tokens=[])

        with profile_span("a3.speculative_decode", args={"batch_size": len(batch.request_ids)}):
            self._wait_prefill_scratch()
            self._drain_in_flight_decode()
            if self.extension is not None:
                self.extension.restore(batch)

            partitions = batch.cache_partitions or [None] * len(batch.request_ids)
            seq_lens = batch.seq_lens.tolist()
            anchor_ids = batch.token_ids.view(-1).tolist()

            # Group incoming requests by DP partition and validate committed positions.
            dp_entries: dict[int, list[dict[str, object]]] = {dp: [] for dp in range(self.dp_size)}
            spec_by_dp: dict[int, list[dict[str, object]]] = {dp: [] for dp in range(self.dp_size)}

            for row_idx, (rid, anchor_tok, end_len, raw_tables, dp) in enumerate(
                zip(
                    batch.request_ids,
                    anchor_ids,
                    seq_lens,
                    batch.block_ids_by_group,
                    partitions,
                    strict=True,
                )
            ):
                state = self._requests[rid]
                if dp is None:
                    dp = state.dp
                anchor_pos = int(end_len) - 1
                if state.committed != anchor_pos or state.dp != dp:
                    raise ValueError(
                        f"A3 speculative Decode position or partition differs for {rid!r}: "
                        f"committed={state.committed} pos={anchor_pos} dp={state.dp} expected_dp={dp}"
                    )
                tables = {k: tuple(v) for k, v in raw_tables.items()}
                sp = batch.sampling_params[row_idx] if row_idx < len(batch.sampling_params) else None
                stop_mask = batch.stop_token_masks.get(rid)
                entry: dict[str, object] = {
                    "row_idx": row_idx,
                    "rid": rid,
                    "dp": dp,
                    "state": state,
                    "anchor_id": int(anchor_tok),
                    "anchor_pos": anchor_pos,
                    "tables": tables,
                    "sampling_params": sp,
                    "stop_mask": stop_mask,
                    "drafts": [],
                }
                dp_entries[dp].append(entry)
                if self._can_speculate(anchor_pos, tables):
                    spec_by_dp[dp].append(entry)

            # Stage 1: Propose 5 drafts in parallel across DPs (at most 1 request per DP per wave).
            max_propose_waves = max((len(items) for items in spec_by_dp.values()), default=0)
            for wave_idx in range(max_propose_waves):
                wave_map: dict[int, tuple[str, int, int, int]] = {}
                for dp, items in spec_by_dp.items():
                    if wave_idx < len(items):
                        item = items[wave_idx]
                        wave_map[dp] = (
                            item["rid"],
                            item["state"].state_slot,
                            item["anchor_id"],
                            item["anchor_pos"],
                        )
                proposed = self.dspark.propose_wave(wave_map)
                for dp, items in spec_by_dp.items():
                    if wave_idx < len(items):
                        rid = items[wave_idx]["rid"]
                        items[wave_idx]["drafts"] = proposed[rid]

            # Stage 2: Pack verify sub-waves per DP so total verify rows <= MAX_LOGIT_ROWS (16).
            dp_subwaves: dict[int, list[list[dict[str, object]]]] = {}
            for dp, items in dp_entries.items():
                subwaves: list[list[dict[str, object]]] = []
                current: list[dict[str, object]] = []
                current_rows = 0
                for item in items:
                    req_rows = 1 + len(item["drafts"])
                    if current and (
                        current_rows + req_rows > MAX_LOGIT_ROWS
                        or len(current) >= self._decode_tap_slots
                    ):
                        subwaves.append(current)
                        current = []
                        current_rows = 0
                    current.append(item)
                    current_rows += req_rows
                if current:
                    subwaves.append(current)
                dp_subwaves[dp] = subwaves

            accepted_by_row: list[list[int]] = [[] for _ in batch.request_ids]
            draft_counts_by_row: list[int] = [0] * len(batch.request_ids)
            bufs = self._decode_host_slots[0]
            max_verify_waves = max((len(sw) for sw in dp_subwaves.values()), default=0)

            for wave_idx in range(max_verify_waves):
                wave_layout: list[tuple[int, int, int, int, dict[str, object]]] = []
                for dp in range(self.dp_size):
                    owner = dp * self.tp_size
                    peers = range(owner, owner + self.tp_size)
                    subwaves = dp_subwaves[dp]
                    group = subwaves[wave_idx] if wave_idx < len(subwaves) else []
                    if not group:
                        for rank in peers:
                            bufs["moe_num_tokens"][rank] = 0
                            bufs["attention_num_tokens"][rank] = 0
                            bufs["logit_row_indices"][rank].fill_(-1)
                            bufs["tap_row_indices"][rank].fill_(-1)
                            bufs["window_slots"][rank].fill_(-1)
                            bufs["window_indices"][rank].fill_(-1)
                            bufs["c2a_compressed_slots"][rank].fill_(-1)
                            bufs["c1a_compressed_slots"][rank].fill_(-1)
                            bufs["token_to_req_indices"][rank].fill_(-1)
                            bufs["position_ids"][rank].fill_(-1)
                            bufs["query_start_loc"][rank].zero_()
                            bufs["state_block_table"][rank].fill_(-1)
                        continue

                    all_tokens: list[int] = []
                    positions: list[int] = []
                    owners: list[int] = []
                    query_ends: list[int] = []
                    window_tables: list[tuple[int, ...]] = []
                    c2a_tables: list[tuple[int, ...]] = []
                    c1a_tables: list[tuple[int, ...]] = []
                    engram_parts: list[torch.Tensor] = []
                    state_bt = torch.full((self.request_slots, 1), -1, dtype=torch.int32)
                    c2a_bt = torch.full((self.request_slots, self.c2a_table_pages), -1, dtype=torch.int32)
                    c1a_bt = torch.full((self.request_slots, self.c1a_table_pages), -1, dtype=torch.int32)
                    tap_rows = torch.full((self._decode_tap_rows,), -1, dtype=torch.int32)

                    for local_req, item in enumerate(group):
                        rid = item["rid"]
                        anchor_id = int(item["anchor_id"])
                        anchor_pos = int(item["anchor_pos"])
                        drafts = list(item["drafts"])
                        verify_tokens = [anchor_id, *drafts]
                        n_rows = len(verify_tokens)
                        token_offset = len(all_tokens)

                        all_tokens.extend(verify_tokens)
                        positions.extend(range(anchor_pos, anchor_pos + n_rows))
                        owners.extend([local_req] * n_rows)
                        query_ends.append(len(all_tokens))

                        tables = item["tables"]
                        window_tables.append(tables["window"])
                        c2a_t = tables["c2a"]
                        c1a_t = tables["c1a"]
                        c2a_tables.append(c2a_t)
                        c1a_tables.append(c1a_t)
                        c2a_bt[local_req, : len(c2a_t)] = torch.tensor(c2a_t, dtype=torch.int32)
                        c1a_bt[local_req, : len(c1a_t)] = torch.tensor(c1a_t, dtype=torch.int32)
                        state_bt[local_req, 0] = item["state"].state_slot

                        # Non-polluting Engram lookup; only accepted prefix is committed after verification.
                        engram_parts.append(
                            self.engram.lookup(
                                verify_tokens,
                                n_rows,
                                start_pos=anchor_pos,
                                request_id=rid,
                                commit=False,
                            )
                        )
                        tap_base = local_req * DSPARK_DECODE_CONTEXT_ROWS
                        tap_rows[tap_base : tap_base + n_rows] = torch.arange(
                            token_offset, token_offset + n_rows, dtype=torch.int32
                        )
                        wave_layout.append((dp, local_req, token_offset, n_rows, item))

                    count = len(all_tokens)
                    emb = self.weights.lookup_rows(torch.tensor(all_tokens, dtype=torch.int64)).float()
                    engram_cat = torch.cat(engram_parts, dim=1)
                    w_slots, w_indices = _window_slots_and_indices(positions, owners, window_tables)
                    c2a_slots = _compressed_slots(
                        positions, owners, c2a_tables, ratio=2, publish_only_complete=True
                    )
                    c1a_slots = _compressed_slots(
                        positions, owners, c1a_tables, ratio=1, publish_only_complete=False
                    )
                    pos_tensor = torch.tensor(positions, dtype=torch.int32)
                    owner_tensor = torch.tensor(owners, dtype=torch.int32)
                    q_starts = torch.tensor(
                        [0, *query_ends, *([count] * (self.request_slots - len(group)))],
                        dtype=torch.int32,
                    )
                    logit_rows = torch.full((MAX_LOGIT_ROWS,), -1, dtype=torch.int32)
                    logit_rows[:count] = torch.arange(count, dtype=torch.int32)

                    for rank in peers:
                        bufs["moe_num_tokens"][rank] = count
                        bufs["attention_num_tokens"][rank] = count
                        bufs["state_block_table"][rank].copy_(state_bt)
                        bufs["x_hc"][rank, :count].copy_(
                            emb.unsqueeze(1).expand(-1, V41_A3_DEFAULTS.hc_mult, -1)
                        )
                        if count < self.decode_capacity:
                            bufs["x_hc"][rank, count:].zero_()
                        bufs["pre_mix"][rank].zero_()
                        bufs["pre_mix"][rank, :, 0] = 1.0
                        bufs["engram_lookup"][rank, :, :count].copy_(engram_cat)
                        if count < self.decode_capacity:
                            bufs["engram_lookup"][rank, :, count:].zero_()
                        bufs["window_slots"][rank, :count].copy_(w_slots)
                        bufs["window_indices"][rank, :count].copy_(w_indices)
                        bufs["c2a_compressed_slots"][rank, :count].copy_(c2a_slots)
                        bufs["c1a_compressed_slots"][rank, :count].copy_(c1a_slots)
                        bufs["token_to_req_indices"][rank, :count].copy_(owner_tensor)
                        bufs["position_ids"][rank, :count].copy_(pos_tensor)
                        if count < self.decode_capacity:
                            bufs["window_slots"][rank, count:].fill_(-1)
                            bufs["window_indices"][rank, count:].fill_(-1)
                            bufs["c2a_compressed_slots"][rank, count:].fill_(-1)
                            bufs["c1a_compressed_slots"][rank, count:].fill_(-1)
                            bufs["token_to_req_indices"][rank, count:].fill_(-1)
                            bufs["position_ids"][rank, count:].fill_(-1)
                        bufs["query_start_loc"][rank].copy_(q_starts)
                        bufs["c2a_index_block_table"][rank].copy_(c2a_bt)
                        bufs["c1a_index_block_table"][rank].copy_(c1a_bt)
                        bufs["tap_row_indices"][rank].copy_(tap_rows)
                        if rank == owner:
                            bufs["logit_row_indices"][rank].copy_(logit_rows)
                        else:
                            bufs["logit_row_indices"][rank].fill_(-1)

                # Execute target verify forward for this sub-wave.
                args = self._decode_bound_args[0]
                self.worker.submit(self.programs["decode"].compiled, *args, config=self.run_config).result()

                # Stage 3: Accept verified tokens, commit Engram history, and publish taps in parallel waves.
                ctx_by_dp: dict[int, list[tuple[int, int, list[int]]]] = {}
                for dp, local_req, token_offset, n_rows, item in wave_layout:
                    owner = dp * self.tp_size
                    rid = item["rid"]
                    state = item["state"]
                    anchor_id = int(item["anchor_id"])
                    anchor_pos = int(item["anchor_pos"])
                    drafts = list(item["drafts"])
                    target_sampled = bufs["sampled_ids"][owner, token_offset : token_offset + n_rows, 0].tolist()
                    target_logits = bufs["logits"][owner, token_offset : token_offset + n_rows]
                    acc = accept_verified_tokens(
                        drafts,
                        target_sampled,
                        target_logits,
                        sampling_params=item["sampling_params"],
                        stop_mask=item["stop_mask"],
                        anchor_pos=anchor_pos,
                    )
                    row_idx = int(item["row_idx"])
                    accepted_by_row[row_idx] = list(acc.emitted_ids)
                    draft_counts_by_row[row_idx] = len(drafts)

                    committed_tokens = [anchor_id, *drafts[: acc.matched_drafts]]
                    self.engram.hash_ids(committed_tokens, start_pos=anchor_pos, request_id=rid)
                    ctx_by_dp.setdefault(dp, []).append(
                        (
                            state.state_slot,
                            local_req * DSPARK_DECODE_CONTEXT_ROWS,
                            list(range(anchor_pos, anchor_pos + acc.committed_rows)),
                        )
                    )
                    self.mark_committed(rid, anchor_pos + acc.committed_rows)

                max_ctx_waves = max((len(items) for items in ctx_by_dp.values()), default=0)
                for ctx_wave_idx in range(max_ctx_waves):
                    ctx_wave = {
                        dp: items[ctx_wave_idx]
                        for dp, items in ctx_by_dp.items()
                        if ctx_wave_idx < len(items)
                    }
                    self.dspark.publish_context_wave(
                        ctx_wave,
                        self._decode_target_hidden_shards,
                        window_rows=DSPARK_DECODE_CONTEXT_ROWS,
                    )

            return DecodeResult(
                hidden_states=None,
                logits=None,
                accepted_token_ids=accepted_by_row,
                num_draft_tokens=draft_counts_by_row,
            )

    def cache_group_sizes(self) -> dict[str, int]:
        return {
            "window": self.cache_layout.window_usable_blocks,
            "c2a": self.cache_layout.c2a_usable_blocks,
            "c1a": self.cache_layout.c1a_usable_blocks,
        }

    def close(self) -> None:
        self._drain_in_flight()
        if self.extension is not None:
            self.extension.transfer.close()
        self.worker.close()
