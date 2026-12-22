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

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import threading
import time

import torch

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    ExecutorFatalError,
    PrefillBatch,
    PrefillResult,
    RuntimeConfig,
    StaleDecodeMetadata,
)
from pypto_serving.model.deepseek_v41.topology import SAMPLING_EPS, _encode_sampling_seed
from pypto_serving.tools.profile import profile_span

from .cache_pools import A3CacheLayout, A3CachePools, BLOCK_SIZE, PREFILL_TAIL_PAGES
from .device_views import await_all_results, resident_graph_argument, slice_device_tensor
from .dspark import (
    A3DSparkEngine,
    DSPARK_CONTEXT_ROWS,
    DSPARK_DECODE_CONTEXT_ROWS,
    DSPARK_SPEC_TOKENS,
    DSPARK_VERIFY_ROWS,
    accept_verified_tokens,
)
from .engram import EngramWindowSources, HostEngram
from .lib_loader import build_a3_run_config, compile_a3_programs, load_w8a8_modules
from .timing import A3StepTimingTracker
from .weights import ENGRAM_K, V41_A3_DEFAULTS, AttentionFormat, Checkpoint, ResidentWeights

logger = logging.getLogger(__name__)

# First dispatch takes another ~1.3 GiB on A3. Allow for PD registration and VMM alignment too.
PREFILL_RESERVE_BYTES = 2 * 1024**3
PIPELINE_SLOTS = 2
PREFILL_REPLAY_SLOT = PIPELINE_SLOTS
PREFILL_HOST_SLOTS = PIPELINE_SLOTS + 1
MAX_LOGIT_ROWS = 16
SAMPLED_IDS_PAD = 8
PREFILL_CAPACITY = 8192
PREFILL_MOE_TOKENS = 2048
C2A_BLOCK_TOKENS = BLOCK_SIZE * 2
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
    generation: int = 1
    device_seeded: bool = False
    engram_tail: tuple[int, ...] = ()
    window_tail: int | None = None
    last_anchor_token: int | None = None
    optimistic_committed: int = 0
    in_flight_steps: int = 0
    in_flight_max_advance: int = 0
    pending_device_seed: tuple[int, int, tuple[int, ...]] | None = None
    pending_partial_reset: tuple[int, dict[str, int]] | None = None

    def sync_optimistic_committed(self) -> None:
        if self.in_flight_steps == 0:
            self.in_flight_max_advance = 0
            self.optimistic_committed = self.committed
        else:
            self.optimistic_committed = self.committed + self.in_flight_max_advance

    def mark_seeded(self, anchor_token: int, engram_tail: tuple[int, ...]) -> None:
        self.pending_device_seed = None
        self.pending_partial_reset = None
        self.device_seeded = True
        self.last_anchor_token = int(anchor_token)
        self.engram_tail = tuple(int(t) for t in engram_tail[:3])

    def stage_handoff_seed(self, anchor_token: int, anchor_pos: int, engram_tail: tuple[int, ...]) -> None:
        tail = tuple(int(t) for t in engram_tail[:3])
        self.last_anchor_token = int(anchor_token)
        self.engram_tail = tail
        self.pending_device_seed = (int(anchor_token), int(anchor_pos), tail)
        self.device_seeded = True

    def invalidate_device_seed(self) -> None:
        self.device_seeded = False
        self.pending_device_seed = None

    def record_in_flight(self, advance: int) -> None:
        self.in_flight_steps += 1
        self.in_flight_max_advance += advance
        self.optimistic_committed = self.committed + self.in_flight_max_advance

    def complete_in_flight(self, accepted: int, scheduled_advance: int) -> int:
        old_committed = self.committed
        self.committed = old_committed + accepted
        self.in_flight_steps = max(0, self.in_flight_steps - 1)
        self.in_flight_max_advance = (
            0 if self.in_flight_steps == 0 else max(0, self.in_flight_max_advance - scheduled_advance)
        )
        self.optimistic_committed = self.committed + self.in_flight_max_advance
        return old_committed

    def assert_fused_dispatch_invariants(self) -> None:
        if self.state_slot < 0 or self.generation < 1:
            raise AssertionError(
                f"Invalid slot state for {self.request_id!r}: slot={self.state_slot} gen={self.generation}"
            )
        if self.committed < 0 or self.in_flight_steps < 0 or self.in_flight_max_advance < 0:
            raise AssertionError(
                f"Negative progress counters for {self.request_id!r}: "
                f"committed={self.committed} in_flight={self.in_flight_steps}/{self.in_flight_max_advance}"
            )
        if self.optimistic_committed < self.committed:
            raise AssertionError(
                f"optimistic_committed={self.optimistic_committed} behind committed={self.committed} "
                f"for {self.request_id!r}"
            )


@dataclass(frozen=True)
class PreparedPrefillSlot:
    """Host-prepared metadata bound to one prefill ping-pong slot."""

    buffer_slot: int
    dp_groups: dict[int, list[tuple[str, int, int, int, tuple[int, ...], dict[str, tuple[int, ...]], bool]]]
    row_to_selection: list[tuple[int, int] | None]  # (owner_rank, logit_slot) or None for intermediate
    dense_engram_uploads: dict[int, torch.Tensor]
    prefix_restores: tuple[tuple[str, int, int, tuple[int, ...], dict[str, tuple[int, ...]]], ...]
    tap_plans: tuple[tuple[str, int, int, tuple[int, ...]], ...] = ()
    host_prepare_ms: float = 0.0
    total_tokens: int = 0


@dataclass(frozen=True)
class PreparedDecodeSlot:
    """Host-prepared metadata bound to one decode ping-pong slot."""

    buffer_slot: int
    rows: tuple[tuple[str, int, int, int, int], ...]  # (request_id, dp, position, owner_rank, logit_slot)
    dp_token_positions: dict[int, list[tuple[str, int, int]]]  # dp -> [(request_id, local_row, position)]
    requires_host_token: bool = True
    host_prepare_ms: float = 0.0


@dataclass(frozen=True)
class PreparedFusedDSparkSlot:
    """Host-prepared metadata for one fused 2-slot async DSpark decode step."""

    buffer_slot: int
    row_map: tuple[tuple[int, str, int, int, bool], ...]  # (row_idx, rid, dp, req_idx, spec_requested)
    requires_host_token: bool = False
    assumed_seeded_rids: frozenset[str] = frozenset()
    host_prepare_ms: float = 0.0
    index_views: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True)
class PreparedFallbackSpeculativeSlot:
    """Marker routing a non-greedy or oversized speculative batch through the sync fallback path."""

    buffer_slot: int
    requires_host_token: bool = True
    host_prepare_ms: float = 0.0


@dataclass
class PendingPrefill:
    buffer_slot: int
    handle: object
    batch: PrefillBatch
    prepared: PreparedPrefillSlot
    allow_device_greedy: bool
    producer_handle: object = None
    wait_for_scratch: object = None
    scratch_released: threading.Event = field(default_factory=threading.Event)
    reclaim_error: BaseException | None = None
    host_scratch_wait_ms: float = 0.0
    host_dispatch_ms: float = 0.0
    host_submit_ms: float = 0.0
    submit_ts_ms: float = 0.0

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
    producer_handle: object = None
    embed_handle: object = None
    host_prev_slot_wait_ms: float = 0.0
    host_dispatch_ms: float = 0.0
    host_submit_ms: float = 0.0
    submit_ts_ms: float = 0.0


@dataclass
class PendingFusedDSpark:
    buffer_slot: int
    handle: object
    batch: DecodeBatch
    prepared: PreparedFusedDSparkSlot
    producer_handle: object = None
    host_prev_slot_wait_ms: float = 0.0
    host_dispatch_ms: float = 0.0
    host_submit_ms: float = 0.0
    submit_ts_ms: float = 0.0


@dataclass
class PendingFallbackSpeculative:
    buffer_slot: int
    batch: DecodeBatch
    result: DecodeResult
    producer_handle: object = None
    handle: object = None


def _wait_ordered_handles(primary: object | None, *aux_handles: object | None) -> None:
    """Wait for a phase graph and all auxiliary handles, preserving error precedence."""
    await_all_results((primary, *aux_handles))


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
    if len(positions) != len(owners):
        raise ValueError("A3 window positions and owners must have matching lengths")
    num_tables = len(window_tables)
    owner_tensor = torch.tensor(owners, dtype=torch.int64)
    if num_tables == 0 or bool(((owner_tensor < 0) | (owner_tensor >= num_tables)).any()):
        raise ValueError("A3 window owner is outside the block-table list")

    # Build a compact [num_requests, max_pages] table once per wave and index by
    # owner_tensor to avoid per-token Python loops on 8k-token prefill chunks.
    table_lengths = torch.tensor([len(t) for t in window_tables], dtype=torch.int64)
    ring_lengths = table_lengths[owner_tensor]
    if bool((ring_lengths <= 0).any()):
        raise ValueError("A3 window block table must not be empty")
    max_pages = int(table_lengths.max())
    req_table = torch.full((num_tables, max_pages), -1, dtype=torch.int64)
    for req_idx, values in enumerate(window_tables):
        if values:
            req_table[req_idx, : len(values)] = torch.tensor(values, dtype=torch.int64)

    pos = torch.tensor(positions, dtype=torch.int64)
    write_page = (pos // BLOCK_SIZE).remainder(ring_lengths)
    write_block = req_table[owner_tensor, write_page]
    if bool((write_block < 0).any()):
        raise ValueError("A3 window write block has no physical allocation")
    slots = write_block * BLOCK_SIZE + pos.remainder(BLOCK_SIZE)

    visible = torch.minimum(pos + 1, torch.full_like(pos, window_size))
    starts = pos - visible + 1
    offsets = torch.arange(window_size, dtype=torch.int64)
    absolute = starts[:, None] + offsets[None, :]
    page = (absolute // BLOCK_SIZE).remainder(ring_lengths[:, None])
    read_block = req_table[owner_tensor[:, None], page]
    valid = offsets[None, :] < visible[:, None]
    if bool((read_block.masked_select(valid) < 0).any()):
        raise ValueError("A3 window read block has no physical allocation")
    indices = read_block * BLOCK_SIZE + absolute.remainder(BLOCK_SIZE)
    return slots, indices.masked_fill(~valid, -1).to(torch.int32)


def _prefill_budget(samples: list[tuple[int, int]], limit: float) -> tuple[int, int]:
    """Use the same page geometry on all TP peers, even with asymmetric available HBM."""
    budgets = [int(total * limit) - (total - free) - PREFILL_RESERVE_BYTES for free, total in samples]
    return min(enumerate(budgets), key=lambda pair: pair[1])


def _chunk_window(ring, start, count, prompt, scratch):
    """Map this chunk's transient rows into a disjoint slice of the DP workspace."""
    if start % C2A_BLOCK_TOKENS or (start + count < prompt and count % C2A_BLOCK_TOKENS):
        raise ValueError("A3 shared SWA requires 256-token chunk boundaries")
    first = start // BLOCK_SIZE
    stop = (start + count + BLOCK_SIZE - 1) // BLOCK_SIZE
    keep = (prompt + BLOCK_SIZE - 1) // BLOCK_SIZE - PREFILL_TAIL_PAGES
    # Only the preceding page is read. Dispatch patches the two live boundaries
    # once the previous step (or a synchronous prefix restore) has completed.
    table = [-1] * (stop - first + 1)
    for page in range(max(0, first - 1), stop):
        table[page % len(table)] = (scratch + page - first if first <= page < keep
                                    else ring[page % len(ring)])
    return tuple(table)


def _bind_window_edges(bufs, peers, offset, state, start, count, base):
    """Patch at most 127 read rows and 128 write rows without redoing the 8K lookup."""
    keep = ((state.prompt_len + BLOCK_SIZE - 1) // BLOCK_SIZE - PREFILL_TAIL_PAGES) * BLOCK_SIZE
    end = start + count
    reads = bufs["window_indices"]
    slots = bufs["window_slots"]
    if start and start <= keep:
        if state.window_tail is None:
            raise ValueError("A3 continuation has no live SWA page")
        rows = min(count, BLOCK_SIZE - 1)
        target = reads[peers, :, offset:offset + rows]
        # Each successive row reads one fewer column of the preceding page.
        indices = torch.arange(1, BLOCK_SIZE + rows).unfold(0, BLOCK_SIZE, 1)
        torch.where(indices < BLOCK_SIZE, indices.int() + state.window_tail * BLOCK_SIZE, target, out=target)
    if end <= keep:
        first = base + 2 * state.state_slot
        page = first + int(state.window_tail == first)
        target = reads[peers, :, offset + count - BLOCK_SIZE:offset + count]
        indices = torch.arange(1 - BLOCK_SIZE, BLOCK_SIZE).unfold(0, BLOCK_SIZE, 1)
        torch.where(indices >= 0, indices.int() + page * BLOCK_SIZE, target, out=target)
        slots[peers, :, offset + count - BLOCK_SIZE:offset + count].copy_(
            torch.arange(BLOCK_SIZE) + page * BLOCK_SIZE
        )
        state.window_tail = page
    else:
        state.window_tail = None


def _prefill_window_indices(positions, query_ends, window_tables, *, origins=None):
    """Map each contiguous prompt segment once, then slide a causal view over its physical slots."""
    slots = torch.empty(len(positions), dtype=torch.int64)
    reads = torch.empty((len(positions), BLOCK_SIZE), dtype=torch.int32)
    begin = 0
    if origins is None:
        origins = [0] * len(query_ends)
    for end, ring, origin in zip(query_ends, window_tables, origins, strict=True):
        if end == begin:
            continue
        if not ring:
            raise ValueError("A3 window block table must not be empty")
        start, count = positions[begin], end - begin
        if start < origin:
            raise ValueError("A3 prefill row precedes the replay window")
        absolute = torch.arange(max(origin, start - BLOCK_SIZE + 1), start + count)
        blocks = torch.tensor(ring, dtype=torch.int64)[(absolute // BLOCK_SIZE) % len(ring)]
        if (blocks < 0).any():
            raise ValueError("A3 window block has no physical allocation")
        stream = blocks * BLOCK_SIZE + absolute % BLOCK_SIZE
        slots[begin:end].copy_(stream[-count:])
        # Rows before the first full window have valid columns on the left.
        # Clip reads at the absolute replay origin even on a continuation chunk.
        start -= origin
        short = min(count, max(0, BLOCK_SIZE - 1 - start))
        if short:
            width = start + short
            rows = reads[begin:begin + short]
            rows.fill_(-1)
            rows[:, :width].copy_(stream[:width])
            rows[:, :width].masked_fill_(torch.arange(width)[None, :] > torch.arange(start, width)[:, None], -1)
        if short < count:
            reads[begin + short:end].copy_(stream.int().unfold(0, BLOCK_SIZE, 1))
        begin = end
    return slots, reads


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
    if len(positions) != len(owners):
        raise ValueError("A3 compressed positions and owners must have matching lengths")
    if count == 0:
        return torch.empty(0, dtype=torch.int64)
    num_tables = len(block_tables)
    owner_tensor = torch.tensor(owners, dtype=torch.int64)
    if num_tables == 0 or bool(((owner_tensor < 0) | (owner_tensor >= num_tables)).any()):
        raise ValueError("A3 compressed owner is outside the block-table list")
    table_lengths = torch.tensor([len(t) for t in block_tables], dtype=torch.int64)
    lengths = table_lengths[owner_tensor]
    pos = torch.tensor(positions, dtype=torch.int64)
    logical = pos // ratio
    logical_page = logical // BLOCK_SIZE
    active = torch.ones(count, dtype=torch.bool)
    if publish_only_complete and ratio > 1:
        active = pos.remainder(ratio).eq(ratio - 1)
    if bool((active & lengths.eq(0)).any()):
        raise ValueError("A3 compressed block table must not be empty")
    max_pages = max(1, int(table_lengths.max()))
    req_table = torch.full((num_tables, max_pages), -1, dtype=torch.int64)
    for req_idx, values in enumerate(block_tables):
        if values:
            req_table[req_idx, : len(values)] = torch.tensor(values, dtype=torch.int64)
    missing_page = active & (logical_page >= lengths)
    if bool(missing_page.any()):
        bad = int(pos[missing_page.nonzero(as_tuple=False)[0, 0]])
        raise ValueError(f"A3 compressed block table missing logical page for position {bad}")
    safe_page = logical_page.clamp(min=0, max=max_pages - 1)
    blocks = req_table[owner_tensor, safe_page]
    if bool((blocks.masked_select(active) < 0).any()):
        raise ValueError("A3 compressed block table has no physical allocation")
    slots = blocks * BLOCK_SIZE + logical.remainder(BLOCK_SIZE)
    return slots.masked_fill(~active, -1)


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


def _reset_sampling_buffers(bufs: dict[str, torch.Tensor]) -> None:
    """Reset per-slot device sampling inputs to fast greedy defaults."""
    if "sampling_temperatures" in bufs:
        bufs["sampling_temperatures"].zero_()
    if "sampling_top_ks" in bufs:
        bufs["sampling_top_ks"].fill_(-1)
    if "sampling_top_ps" in bufs:
        bufs["sampling_top_ps"].fill_(1.0)
    if "sampling_seeds" in bufs:
        bufs["sampling_seeds"].zero_()
    if "sampling_positions" in bufs:
        bufs["sampling_positions"].zero_()


def _stage_sampling_row(
    bufs: dict[str, torch.Tensor],
    rank: int,
    slot_idx: int,
    *,
    request_id: str,
    params,
    position: int,
    vocab_size: int,
) -> None:
    """Populate one row of device sampling tensors from SamplingParams."""
    if "sampling_temperatures" not in bufs:
        return
    if "sampling_positions" in bufs:
        bufs["sampling_positions"][rank, slot_idx] = int(position)
    if params is None or float(getattr(params, "temperature", 0.0) or 0.0) < SAMPLING_EPS:
        bufs["sampling_temperatures"][rank, slot_idx] = 0.0
        if "sampling_top_ks" in bufs:
            bufs["sampling_top_ks"][rank, slot_idx] = -1
        if "sampling_top_ps" in bufs:
            bufs["sampling_top_ps"][rank, slot_idx] = 1.0
        if "sampling_seeds" in bufs:
            bufs["sampling_seeds"][rank, slot_idx] = 0
        return
    bufs["sampling_temperatures"][rank, slot_idx] = float(params.temperature)
    if "sampling_top_ks" in bufs:
        raw_k = getattr(params, "top_k", None)
        top_k = int(raw_k) if raw_k is not None else -1
        bufs["sampling_top_ks"][rank, slot_idx] = min(top_k, vocab_size) if top_k > 0 else -1
    if "sampling_top_ps" in bufs:
        bufs["sampling_top_ps"][rank, slot_idx] = float(getattr(params, "top_p", 1.0) or 1.0)
    if "sampling_seeds" in bufs:
        bufs["sampling_seeds"][rank, slot_idx] = _encode_sampling_seed(
            request_id, getattr(params, "seed", None)
        )


def _sampling_params_by_request(batch) -> dict[str, object]:
    """Normalize dict- or sequence-form batch.sampling_params to {request_id: params}."""
    raw = getattr(batch, "sampling_params", None)
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    return {
        rid: sp
        for rid, sp in zip(batch.request_ids, raw, strict=False)
        if sp is not None
    }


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
        engram_storage: str = "host",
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
        if engram_storage not in ("host", "device"):
            raise ValueError("engram_storage must be 'host' or 'device'")
        self.engram_storage = engram_storage
        self.speculative = num_speculative_tokens == DSPARK_SPEC_TOKENS
        self.device_engram_forward = engram_storage == "device"
        self.device_embedding = True
        self.has_draft_cache = self.speculative or self.capture_prefill_tail
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.ep_size = ep_size
        self.groups = {g.name: g for g in runtime.kv_cache_groups}
        self.context_capacity = runtime.max_seq_len
        self.request_slots = int(self.groups["c1a"].max_requests_per_partition or 1)
        self.phases: tuple[str, ...] = (
            ("prefill", "decode") if execution_role == "mixed" else (execution_role,)
        )
        self.fused_dspark = bool(
            self.speculative and "decode" in self.phases and tp_size == 1 and self.device_engram_forward
        )
        if self.fused_dspark:
            self.decode_capacity = 16 if self.request_slots <= 2 else 32
        elif self.speculative:
            self.decode_capacity = 80
        else:
            self.decode_capacity = _select_decode_capacity(self.request_slots)
        self.fused_dspark_max_reqs = 2 if self.decode_capacity <= 16 else 4
        self.prefill_capacity = PREFILL_CAPACITY
        self._prefill_tap_rows = self.request_slots * DSPARK_CONTEXT_ROWS if self.has_draft_cache else 1
        self._decode_tap_slots = min(self.request_slots, MAX_LOGIT_ROWS)
        self._decode_tap_rows = (
            max(self.decode_capacity, self._decode_tap_slots * DSPARK_DECODE_CONTEXT_ROWS)
            if self.speculative
            else 1
        )
        self.prefix_alignment = math.lcm(*(g.spec.token_capacity for g in runtime.kv_cache_groups))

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
            include_fused_dspark=self.fused_dspark,
            engram_storage="device" if self.device_engram_forward else "host",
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
            include_fused_dspark=self.fused_dspark,
            canonicalize_devices=True,
        )
        self._decode_device_embed = bool(
            self.device_embedding and "decode" in self.phases and "input_pack" in self.programs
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
        if self.device_engram_forward:
            engram_device_mod = self._modules["engram_device"]
            compiled_engram_rows = int(engram_device_mod.ENGRAM_SHARD_ROWS) * int(engram_device_mod.EP_SIZE)
            self.engram_window_sources = EngramWindowSources(
                self.checkpoint,
                ranks=self.ep_size,
                compiled_rows=compiled_engram_rows,
            )
        else:
            self.engram_window_sources = None

        # Cache layout & block table widths.
        # Private terminal pages are scheduler-owned. Intermediate pages are only
        # live during one forward. Two pages per slot bridge adjacent forwards.
        self.shared_window = (
            execution_role == "prefill" and self.groups["window"].max_blocks_per_seq == PREFILL_TAIL_PAGES
            and self.groups["c1a"].max_blocks_per_seq > PREFILL_TAIL_PAGES
            and runtime.max_prefill_tokens_per_request == PREFILL_CAPACITY
        )
        self.cache_layout = A3CacheLayout.from_groups(
            self.groups,
            request_slots=self.request_slots,
            include_draft_cache=self.has_draft_cache,
            compact_history=execution_role == "prefill",
            window_scratch=self.prefill_capacity // BLOCK_SIZE + 2 * self.request_slots if self.shared_window else 0,
        )
        self.window_table_pages = self.groups["window"].max_blocks_per_seq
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
        self._fused_dspark_host_slots: list[dict[str, torch.Tensor]] = []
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
            if self.fused_dspark:
                for _ in range(PIPELINE_SLOTS):
                    fused_bufs = self._alloc_fused_dspark_host_slot()
                    self._fused_dspark_host_slots.append(fused_bufs)
                    inherited.extend(fused_bufs.values())
        if self.dspark is not None:
            inherited.extend(self.dspark.inherited_host_tensors())

        from pypto.runtime import DistributedWorker

        compiled_list = [spec.compiled for spec in self.programs.values()]
        self._engram_domain = None
        self._engram_payload = None
        self._engram_scales = None
        worker = None
        try:
            worker = DistributedWorker(
                compiled_list,
                config=self.run_config,
                persistent=True,
                inherited_host_tensors=inherited,
            )
            self.worker = worker
            if self.engram_window_sources is not None:
                with self.engram_window_sources.open() as sources:
                    self._engram_domain = self.worker.create_comm_domain(
                        members=tuple(range(self.engram_window_sources.ranks)),
                        buffers=self.engram_window_sources.domain_buffer_specs(),
                        memory_source="host",
                        workspace_engines=(),
                        window_sources=sources,
                    )
                self._engram_scales = self._engram_domain.tensor("engram_scales")
                self._engram_payload = self._engram_domain.tensor("engram_payload")

            # Allocate and upload resident weights + RoPE tables + static/scratch device tensors.
            self._resident_args: dict[str, object] = {}
            self._prefill_scratch_args: dict[str, object] = {}
            self._decode_scratch_args: dict[str, object] = {}
            self._prefill_target_hidden_shards: list = []
            self._decode_target_hidden_shards: list = []
            self._prefill_engram_device_shards: list = []
            self._decode_engram_device_shards: list[list] = []
            self._decode_engram_device_slots: list[object] = []
            self._target_embedding_shards: list = []
            self._target_embedding_arg: object = None
            self._draft_embedding_shards: list = []
            self._draft_embedding_arg: object = None
            self._decode_x_hc_device_slots: list[object] = []
            self._decode_pre_mix_device_slots: list[object] = []
            self._prefill_device_logits: object = None
            self._decode_device_logits_slots: list[object] = []
            self._state_tokens_shards: list = []
            self._state_meta_shards: list = []
            self._fused_device_args: dict[str, object] = {}
            self._init_device_resources()

            # Pre-bind per-slot L3 argument tuples.
            self._prefill_bound_args: list[tuple[object, ...]] = []
            self._prefill_device_logits_bound_args: list[tuple[object, ...]] = []
            self._decode_bound_args: list[tuple[object, ...]] = []
            self._decode_device_logits_bound_args: list[tuple[object, ...]] = []
            self._input_pack_bound_args: list[tuple[object, ...]] = []
            self._fused_dspark_bound_args: list[tuple[object, ...]] = []
            self._engram_device_bound_args: dict[str, list[tuple[object, ...]]] = {
                "prefill": [], "decode": [],
            }
            if "prefill" in self.phases:
                for slot in range(len(self._prefill_host_slots)):
                    bindings = self._build_phase_bindings("prefill", self._prefill_host_slots[slot])
                    self._prefill_bound_args.append(_bind_program_args(self.programs["prefill"], bindings))
                    if self._prefill_device_logits is not None:
                        dev_bindings = dict(bindings, logits=self._prefill_device_logits)
                        self._prefill_device_logits_bound_args.append(
                            _bind_program_args(self.programs["prefill"], dev_bindings)
                        )
                    if self.device_engram_forward:
                        self._engram_device_bound_args["prefill"].append(
                            self._build_engram_device_args("prefill", self._prefill_host_slots[slot])
                        )
            if "decode" in self.phases:
                for slot in range(PIPELINE_SLOTS):
                    bindings = self._build_phase_bindings("decode", self._decode_host_slots[slot])
                    if self.device_engram_forward:
                        bindings["engram_lookup"] = self._decode_engram_device_slots[slot]
                    if self._decode_device_embed:
                        bindings["x_hc"] = self._decode_x_hc_device_slots[slot]
                        bindings["pre_mix"] = self._decode_pre_mix_device_slots[slot]
                        self._input_pack_bound_args.append(
                            _bind_program_args(
                                self.programs["input_pack"],
                                {
                                    "input_ids": self._decode_host_slots[slot]["token_ids"],
                                    "embed_weight": self._target_embedding_arg,
                                    "x_hc": self._decode_x_hc_device_slots[slot],
                                    "pre_mix": self._decode_pre_mix_device_slots[slot],
                                },
                            )
                        )
                    self._decode_bound_args.append(_bind_program_args(self.programs["decode"], bindings))
                    if slot < len(self._decode_device_logits_slots):
                        dev_bindings = dict(bindings, logits=self._decode_device_logits_slots[slot])
                        self._decode_device_logits_bound_args.append(
                            _bind_program_args(self.programs["decode"], dev_bindings)
                        )
                    if self.device_engram_forward:
                        self._engram_device_bound_args["decode"].append(
                            self._build_engram_device_args("decode", self._decode_host_slots[slot], slot)
                        )
                if self.fused_dspark:
                    for slot in range(PIPELINE_SLOTS):
                        fused_bindings = self._build_fused_dspark_bindings(self._fused_dspark_host_slots[slot])
                        self._fused_dspark_bound_args.append(
                            _bind_program_args(self.programs["decode_dspark"], fused_bindings)
                        )
        except BaseException:
            engram_domain = getattr(self, "_engram_domain", None)
            if engram_domain is not None:
                try:
                    engram_domain.release()
                except BaseException:
                    logger.warning("Ignoring Engram domain release error during startup cleanup", exc_info=True)
                finally:
                    self._engram_domain = None
            if worker is not None:
                try:
                    worker.close()
                except BaseException:
                    logger.warning("Ignoring worker close error during startup cleanup", exc_info=True)
            raise

        # Request slot tracking, deferred quarantine, and Host vs Model timing.
        self._lock = threading.RLock()
        self._device_io_lock = threading.RLock()
        self._requests: dict[str, RequestState] = {}
        self._free_slots: list[list[int]] = [list(range(self.request_slots)) for _ in range(self.dp_size)]
        self._slot_generations: list[list[int]] = [
            [1] * self.request_slots for _ in range(self.dp_size)
        ]
        self._quarantined_slots: list[tuple[int, int]] = []
        self._in_flight_prefill: PendingPrefill | None = None
        self._in_flight_decode: dict[int, PendingDecode | PendingFusedDSpark] = {}
        self._prefill_engram_last_counts = torch.zeros((self.ep_size,), dtype=torch.int32)
        self._timing = A3StepTimingTracker(role=execution_role)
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

        buffers = {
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
            "sampling_temperatures": torch.zeros((ranks, MAX_LOGIT_ROWS), dtype=torch.float32).share_memory_(),
            "sampling_top_ks": torch.full((ranks, MAX_LOGIT_ROWS), -1, dtype=torch.int32).share_memory_(),
            "sampling_top_ps": torch.ones((ranks, MAX_LOGIT_ROWS), dtype=torch.float32).share_memory_(),
            "sampling_seeds": torch.zeros((ranks, MAX_LOGIT_ROWS), dtype=torch.int64).share_memory_(),
            "sampling_positions": torch.zeros((ranks, MAX_LOGIT_ROWS), dtype=torch.int32).share_memory_(),
            "tap_row_indices": torch.full(
                (ranks, getattr(self, "_prefill_tap_rows", 1)), -1, dtype=torch.int32
            ).share_memory_(),
            "logits": torch.zeros((ranks, MAX_LOGIT_ROWS, self.vocab_size), dtype=torch.float32).share_memory_(),
            "sampled_ids": torch.zeros((ranks, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32).share_memory_(),
        }
        if not getattr(self, "device_embedding", False):
            buffers["embedding"] = torch.zeros((ranks, cap, d), dtype=torch.bfloat16).share_memory_()
        if getattr(self, "device_engram_forward", False):
            buffers["engram_ids"] = torch.full(
                (ranks, 2 * cap * engram_heads, 1), -1, dtype=torch.int32
            ).share_memory_()
            buffers["engram_active_counts"] = torch.zeros((ranks,), dtype=torch.int32).share_memory_()
            buffers["engram_previous_counts"] = torch.zeros((ranks,), dtype=torch.int32).share_memory_()
        return buffers

    def _alloc_decode_host_slot(self) -> dict[str, torch.Tensor]:
        ranks = self.ep_size
        cap = self.decode_capacity
        d = V41_A3_DEFAULTS.hidden_size
        hc_mult = V41_A3_DEFAULTS.hc_mult
        slots = self.request_slots

        pre_mix = torch.zeros((ranks, cap, hc_mult), dtype=torch.float32).share_memory_()
        pre_mix[:, :, 0] = 1.0
        buffers = {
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
            "sampling_temperatures": torch.zeros((ranks, MAX_LOGIT_ROWS), dtype=torch.float32).share_memory_(),
            "sampling_top_ks": torch.full((ranks, MAX_LOGIT_ROWS), -1, dtype=torch.int32).share_memory_(),
            "sampling_top_ps": torch.ones((ranks, MAX_LOGIT_ROWS), dtype=torch.float32).share_memory_(),
            "sampling_seeds": torch.zeros((ranks, MAX_LOGIT_ROWS), dtype=torch.int64).share_memory_(),
            "sampling_positions": torch.zeros((ranks, MAX_LOGIT_ROWS), dtype=torch.int32).share_memory_(),
            "tap_row_indices": torch.full(
                (ranks, getattr(self, "_decode_tap_rows", 1)), -1, dtype=torch.int32
            ).share_memory_(),
            "logits": torch.zeros((ranks, MAX_LOGIT_ROWS, self.vocab_size), dtype=torch.float32).share_memory_(),
            "sampled_ids": torch.zeros((ranks, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32).share_memory_(),
        }
        if getattr(self, "_decode_device_embed", False):
            buffers["token_ids"] = torch.zeros((ranks, cap), dtype=torch.int64).share_memory_()
        else:
            buffers["x_hc"] = torch.zeros((ranks, cap, hc_mult, d), dtype=torch.float32).share_memory_()
            buffers["pre_mix"] = pre_mix
        if not getattr(self, "device_engram_forward", False):
            buffers["engram_lookup"] = torch.zeros(
                (ranks, 2, cap, ENGRAM_K), dtype=torch.bfloat16
            ).share_memory_()
        if getattr(self, "device_engram_forward", False):
            buffers["engram_ids"] = torch.full(
                (ranks, 2 * cap * ((V41_A3_DEFAULTS.engram_max_ngram_size - 1) * V41_A3_DEFAULTS.engram_n_heads), 1),
                -1,
                dtype=torch.int32,
            ).share_memory_()
            buffers["engram_active_counts"] = torch.zeros((ranks,), dtype=torch.int32).share_memory_()
            buffers["engram_previous_counts"] = torch.zeros((ranks,), dtype=torch.int32).share_memory_()
        return buffers

    def _alloc_fused_dspark_host_slot(self) -> dict[str, torch.Tensor]:
        ranks = self.ep_size
        max_reqs = self.fused_dspark_max_reqs
        return {
            "slot_ids": torch.full((ranks, max_reqs), -1, dtype=torch.int32).share_memory_(),
            "generations": torch.zeros((ranks, max_reqs), dtype=torch.int32).share_memory_(),
            "can_speculate": torch.zeros((ranks, max_reqs), dtype=torch.int32).share_memory_(),
            "seed_payload": torch.zeros((ranks, max_reqs, 16), dtype=torch.int64).share_memory_(),
            "window_table": torch.full(
                (ranks, max_reqs, self.window_table_pages), -1, dtype=torch.int32
            ).share_memory_(),
            "window_ring_lens": torch.zeros((ranks, max_reqs), dtype=torch.int32).share_memory_(),
            "c2a_index_block_table": torch.full(
                (ranks, max_reqs, self.c2a_table_pages), -1, dtype=torch.int32
            ).share_memory_(),
            "c1a_index_block_table": torch.full(
                (ranks, max_reqs, self.c1a_table_pages), -1, dtype=torch.int32
            ).share_memory_(),
            "propose_num_tokens": torch.zeros((ranks,), dtype=torch.int32).share_memory_(),
            "moe_num_tokens": torch.zeros((ranks,), dtype=torch.int32).share_memory_(),
            "attention_num_tokens": torch.zeros((ranks,), dtype=torch.int32).share_memory_(),
            "sampling_temperatures": torch.zeros((ranks, max_reqs), dtype=torch.float32).share_memory_(),
            "sampling_top_ks": torch.full((ranks, max_reqs), -1, dtype=torch.int32).share_memory_(),
            "sampling_top_ps": torch.ones((ranks, max_reqs), dtype=torch.float32).share_memory_(),
            "sampling_seeds": torch.zeros((ranks, max_reqs), dtype=torch.int64).share_memory_(),
            "active_widths": torch.zeros((ranks, max_reqs), dtype=torch.int32).share_memory_(),
            "draft_ids": torch.zeros((ranks, max_reqs, DSPARK_SPEC_TOKENS), dtype=torch.int32).share_memory_(),
            "accepted_ids": torch.full(
                (ranks, max_reqs, DSPARK_VERIFY_ROWS), -1, dtype=torch.int32
            ).share_memory_(),
            "accepted_counts": torch.zeros((ranks, max_reqs), dtype=torch.int32).share_memory_(),
            "last_sampled": torch.zeros((ranks, max_reqs), dtype=torch.int64).share_memory_(),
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

        t_weights0 = time.perf_counter()
        self.weights.upload_all(self.worker, per_rank_weights)
        logger.info("[a3-startup] resident weights uploaded in %.2fs", time.perf_counter() - t_weights0)

        # RoPE tables (static resident on device).
        rope_cos, rope_sin = self._modules["utils"].prepare_forward_rope_tables(self.context_capacity)
        for name, table in (("freqs_cos", rope_cos), ("freqs_sin", rope_sin)):
            shards = [
                self.worker.alloc_tensor(table.shape, table.dtype, init=table, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._resident_args[name] = StackedDeviceTensor(shards, (self.ep_size, *table.shape), worker_ids)

        # Stream-upload replicated BF16 embedding tables to device (bounded ~20 MiB Host RSS).
        d = V41_A3_DEFAULTS.hidden_size
        vocab = V41_A3_DEFAULTS.vocab_size
        if self.device_embedding:
            self._target_embedding_shards = [
                self.worker.alloc_tensor((vocab, d), torch.bfloat16, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self.weights.upload_embedding(self.worker, self._target_embedding_shards, name="embed.weight")
            self._target_embedding_arg = StackedDeviceTensor(
                self._target_embedding_shards, (self.ep_size, vocab, d), worker_ids
            )
            self._resident_args["embedding"] = self._target_embedding_arg

        if "decode" in self.phases:
            cap = self.decode_capacity
            hc_mult = V41_A3_DEFAULTS.hc_mult
            if self.device_engram_forward:
                for _slot in range(PIPELINE_SLOTS):
                    shards = [
                        self.worker.alloc_tensor((2, cap, ENGRAM_K), torch.bfloat16, worker_id=rank)
                        for rank in range(self.ep_size)
                    ]
                    self._decode_engram_device_shards.append(shards)
                    self._decode_engram_device_slots.append(
                        StackedDeviceTensor(shards, (self.ep_size, 2, cap, ENGRAM_K), worker_ids)
                    )
            if self._decode_device_embed:
                for _slot in range(PIPELINE_SLOTS):
                    xhc_shards = [
                        self.worker.alloc_tensor((cap, hc_mult, d), torch.float32, worker_id=rank)
                        for rank in range(self.ep_size)
                    ]
                    pm_shards = [
                        self.worker.alloc_tensor((cap, hc_mult), torch.float32, worker_id=rank)
                        for rank in range(self.ep_size)
                    ]
                    self._decode_x_hc_device_slots.append(
                        StackedDeviceTensor(xhc_shards, (self.ep_size, cap, hc_mult, d), worker_ids)
                    )
                    self._decode_pre_mix_device_slots.append(
                        StackedDeviceTensor(pm_shards, (self.ep_size, cap, hc_mult), worker_ids)
                    )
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

            # Keep prefill engram_lookup resident on device in both host and device
            # modes: l3_prefill_fwd declares engram_lookup as InOut (3 GiB across 16
            # ranks), so binding a host tensor would trigger full H2D+D2H copies on
            # every step even for compact host waves.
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
                "moe_route_indices": ((layers, local_moe_rows, 8), torch.int32),
                "moe_route_weights": ((layers, local_moe_rows, 8), torch.float32),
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
            prefill_logits_shards = [
                self.worker.alloc_tensor((MAX_LOGIT_ROWS, self.vocab_size), torch.float32, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._prefill_device_logits = StackedDeviceTensor(
                prefill_logits_shards, (self.ep_size, MAX_LOGIT_ROWS, self.vocab_size), worker_ids
            )

        if "decode" in self.phases:
            for _slot in range(PIPELINE_SLOTS):
                decode_logits_shards = [
                    self.worker.alloc_tensor((MAX_LOGIT_ROWS, self.vocab_size), torch.float32, worker_id=rank)
                    for rank in range(self.ep_size)
                ]
                self._decode_device_logits_slots.append(
                    StackedDeviceTensor(
                        decode_logits_shards, (self.ep_size, MAX_LOGIT_ROWS, self.vocab_size), worker_ids
                    )
                )

        if self.dspark is not None:
            t_dspark0 = time.perf_counter()
            self.dspark.attach(
                self.worker,
                rope_cos_cpu=rope_cos,
                rope_sin_cpu=rope_sin,
            )
            logger.info("[a3-startup] dspark weights uploaded in %.2fs", time.perf_counter() - t_dspark0)

        if self.execution_role == "prefill":
            # Simpler prewarms the ring arena at worker creation. It is already in device usage.
            samples = [self.worker.device_memory_info(i) for i in range(self.ep_size)]
            limit = self.runtime_config.npu_memory_utilization
            rank, budget = _prefill_budget(samples, limit)
            self.cache_layout = self.cache_layout.fit_history(budget, self.c2a_table_pages)
            logger.info(
                "[a3-prefill] rank=%d free=%d total=%d utilization=%s reserve=%d budget=%d "
                "cache_bytes=%d pages=%s history_tokens_per_dp=%d",
                rank, *samples[rank], limit, PREFILL_RESERVE_BYTES, budget,
                self.cache_layout.allocation_bytes(), self.cache_group_sizes(),
                self.cache_layout.c1a_usable_blocks * BLOCK_SIZE,
            )
        self.cache_pools = A3CachePools(self.worker, self.cache_layout, ranks=self.ep_size, exportable=True)
        if self.dspark is not None:
            self.dspark.cache_pools = self.cache_pools
        if self.fused_dspark:
            self._init_fused_dspark_resources()

    def _init_fused_dspark_resources(self) -> None:
        from pypto.runtime import StackedDeviceTensor

        worker_ids = list(range(self.ep_size))
        d = V41_A3_DEFAULTS.hidden_size
        vocab = V41_A3_DEFAULTS.vocab_size
        # Upload distinct mtp.0.embed.weight for on-device drafter embedding lookup.
        self._draft_embedding_shards = [
            self.worker.alloc_tensor((vocab, d), torch.bfloat16, worker_id=rank)
            for rank in range(self.ep_size)
        ]
        self.weights.upload_embedding(self.worker, self._draft_embedding_shards, name="mtp.0.embed.weight")
        self._draft_embedding_arg = StackedDeviceTensor(
            self._draft_embedding_shards, (self.ep_size, vocab, d), worker_ids
        )

        # Persistent per-slot device state_tokens [request_slots, 8] INT64 and state_meta [request_slots, 16] INT32.
        zero_tokens = torch.zeros((self.request_slots, 8), dtype=torch.int64)
        zero_meta = torch.zeros((self.request_slots, 16), dtype=torch.int32)
        self._state_tokens_shards = [
            self.worker.alloc_tensor((self.request_slots, 8), torch.int64, init=zero_tokens, worker_id=rank)
            for rank in range(self.ep_size)
        ]
        self._state_meta_shards = [
            self.worker.alloc_tensor((self.request_slots, 16), torch.int32, init=zero_meta, worker_id=rank)
            for rank in range(self.ep_size)
        ]
        self._fused_device_args["state_tokens"] = StackedDeviceTensor(
            self._state_tokens_shards, (self.ep_size, self.request_slots, 8), worker_ids
        )
        self._fused_device_args["state_meta"] = StackedDeviceTensor(
            self._state_meta_shards, (self.ep_size, self.request_slots, 16), worker_ids
        )

        # Upload compact Engram hash tables (~517 KB/rank) for on-device dspark_engram_hash.
        engram_tables = {
            "engram_token_map": self.engram.token_map.to(torch.int32).contiguous(),
            "engram_multipliers": self.engram.multipliers.to(torch.int64).contiguous(),
            "engram_primes": self.engram.primes.to(torch.int32).contiguous(),
            "engram_offsets": self.engram.offsets.to(torch.int32).contiguous(),
        }
        for name, table in engram_tables.items():
            shards = [
                self.worker.alloc_tensor(table.shape, table.dtype, init=table, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._fused_device_args[name] = StackedDeviceTensor(shards, (self.ep_size, *table.shape), worker_ids)

        # Zero-copy flat view of exportable draft_cache: [request_slots * 3 * 384, head_dim] BF16.
        draft_rows = self.request_slots * 3 * 384
        head_dim = V41_A3_DEFAULTS.head_dim
        flat_draft_shards = [
            slice_device_tensor(shard, shape=(draft_rows, head_dim), dtype=torch.bfloat16, byte_offset=0)
            for shard in self.cache_pools.prefill_shards["draft_cache"]
        ]
        self._fused_device_args["draft_cache_flat"] = StackedDeviceTensor(
            flat_draft_shards, (self.ep_size, draft_rows, head_dim), worker_ids
        )

        # Reuse slot-0 resident decode scratch (serialized in-order on device stream).
        self._fused_device_args["target_x_hc"] = self._decode_x_hc_device_slots[0]
        self._fused_device_args["target_pre_mix"] = self._decode_pre_mix_device_slots[0]
        self._fused_device_args["engram_lookup"] = self._decode_engram_device_slots[0]
        self._fused_device_args["target_hidden"] = self._decode_scratch_args["target_hidden"]

    def _build_fused_dspark_bindings(self, host_slot: dict[str, torch.Tensor]) -> dict[str, object]:
        from pypto.runtime import StackedDeviceTensor

        worker_ids = list(range(self.ep_size))
        callable_spec = self.programs["decode_dspark"]
        program = callable_spec.compiled
        get_metadata = getattr(program, "_get_metadata", None)
        if callable(get_metadata):
            param_infos, _, _ = get_metadata()
            param_meta = {p.name.partition("__ssa_v")[0]: p for p in param_infos}
        else:
            param_meta = {p.name.partition("__ssa_v")[0]: p for p in program.parameters}
        bindings: dict[str, object] = {}

        # Target weights + RoPE.
        for name, value in self._resident_args.items():
            if name not in param_meta:
                continue
            if isinstance(value, list):
                bindings[name] = resident_graph_argument(value, worker_ids, param_meta[name])
            else:
                bindings[name] = value

        # Embeddings and Host-window Engram domain tensors.
        bindings["target_embedding_weight"] = self._target_embedding_arg
        bindings["draft_embedding_weight"] = self._draft_embedding_arg
        bindings["engram_payload"] = self._engram_payload
        bindings["engram_scales"] = self._engram_scales

        # Drafter, Markov, and Context weights (zero-copy reuse of A3DSparkEngine shards).
        assert self.dspark is not None
        for name, shards in self.dspark._drafter_shards.items():
            param_name = f"draft_{name}"
            if param_name in param_meta:
                bindings[param_name] = resident_graph_argument(shards, worker_ids, param_meta[param_name])
        for name, shards in self.dspark._markov_shards.items():
            param_name = f"markov_{name}"
            if param_name in param_meta:
                bindings[param_name] = resident_graph_argument(shards, worker_ids, param_meta[param_name])
        for name, shards in self.dspark._context_shards.items():
            param_name = f"ctx_{name}"
            if param_name in param_meta:
                bindings[param_name] = resident_graph_argument(shards, worker_ids, param_meta[param_name])

        # Target KV/index/state caches.
        for name, shards in self.cache_pools.decode_shards.items():
            if name in param_meta:
                bindings[name] = StackedDeviceTensor(shards, (self.ep_size, *shards[0].shape), worker_ids)

        bindings.update(self._fused_device_args)
        bindings.update(host_slot)
        return bindings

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

        bindings.update({
            name: value
            for name, value in host_slot.items()
            if not (getattr(self, "device_engram_forward", False) and name == "engram_lookup")
        })
        return bindings

    def _build_engram_device_args(
        self, phase: str, host_slot: dict[str, torch.Tensor], buffer_slot: int = 0
    ) -> tuple[object, ...]:
        if not getattr(self, "device_engram_forward", False) or self._engram_payload is None or self._engram_scales is None:
            raise RuntimeError("A3 device Engram resources are not initialized")
        output = (
            self._prefill_scratch_args["engram_lookup"]
            if phase == "prefill"
            else self._decode_engram_device_slots[buffer_slot]
        )
        bindings = {
            "ids": host_slot["engram_ids"],
            "table": self._engram_payload,
            "scales": self._engram_scales,
            "output": output,
            "active_counts": host_slot["engram_active_counts"],
            "previous_counts": host_slot["engram_previous_counts"],
        }
        return _bind_program_args(self.programs["engram_device"], bindings)

    def _run_device_engram(self, phase: str, buffer_slot: int) -> object | None:
        """Queue BF16 lookup rows before the phase forward dispatch.

        DistributedWorker orders submissions on one worker, so the phase graph
        naturally waits for this producer.  Returning without a host-side
        ``result()`` keeps the aux lookup out of the dispatch critical path.
        """
        if not getattr(self, "device_engram_forward", False):
            return None
        with profile_span("a3.device_engram", cat="a3.engram", level="verbose", args={"phase": phase}):
            args = self._engram_device_bound_args[phase][buffer_slot]
            return self.worker.submit(self.programs["engram_device"].compiled, *args, config=self.run_config)

    # --- Request slot management ---

    def request_state(self, request_id: str) -> RequestState:
        with self._lock:
            return self._requests[request_id]

    def reserve_request(self, request_id: str, dp: int, prompt_len: int) -> RequestState | None:
        """Reserve a state slot in one DP partition (returns None when full)."""
        for attempt in range(2):
            need_flush = False
            with self._lock:
                existing = self._requests.get(request_id)
                if existing is not None:
                    return existing
                if self._free_slots[dp]:
                    slot = self._free_slots[dp].pop(0)
                    gens = getattr(self, "_slot_generations", None)
                    gen = gens[dp][slot] if gens is not None else 1
                    state = RequestState(
                        request_id=request_id,
                        dp=dp,
                        state_slot=slot,
                        prompt_len=prompt_len,
                        generation=gen,
                    )
                    self._requests[request_id] = state
                    return state
                quarantined = getattr(self, "_quarantined_slots", None)
                if attempt == 0 and quarantined and any(q_dp == dp for q_dp, _ in quarantined):
                    need_flush = True
            if not need_flush:
                return None
            # Flush outside self._lock so lock acquisition order remains strictly _device_io_lock -> _lock.
            self._flush_quarantined_slots(drain_if_needed=True)
        return None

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
            state = self._requests[request_id]
            state.committed = committed
            state.sync_optimistic_committed()

    @contextmanager
    def device_control(self):
        """Serialize out-of-band worker.copy_to/copy_from against in-flight async dispatches."""
        io_lock = getattr(self, "_device_io_lock", None)
        if io_lock is None:
            self._drain_in_flight()
            yield
            return
        with io_lock:
            self._drain_in_flight()
            yield

    def _seed_device_slot(
        self,
        state: RequestState,
        anchor_token: int,
        anchor_pos: int,
        engram_tail: tuple[int, ...],
    ) -> None:
        """Seed one request's persistent device state_tokens and state_meta header (128 bytes)."""
        if not getattr(self, "fused_dspark", False) or not getattr(self, "_state_tokens_shards", None):
            return
        rank = state.dp * self.tp_size
        tok_row = torch.zeros((8,), dtype=torch.int64)
        tok_row[0] = int(anchor_token)
        meta_row = torch.zeros((16,), dtype=torch.int32)
        meta_row[0] = 1  # STATE_VALID
        meta_row[1] = int(state.generation)
        meta_row[2] = int(anchor_pos)
        meta_row[3] = int(anchor_pos)
        meta_row[4] = 0  # STATE_DRAFT_COUNT
        meta_row[5] = int(self.context_capacity)
        for idx in range(3):
            meta_row[6 + idx] = int(engram_tail[idx]) if idx < len(engram_tail) else -1
        with self.device_control():
            self.worker.copy_to(
                self._state_tokens_shards[rank].data_ptr,
                tok_row.data_ptr(),
                tok_row.nbytes,
                worker_id=rank,
                dst_offset=state.state_slot * tok_row.nbytes,
            )
            self.worker.copy_to(
                self._state_meta_shards[rank].data_ptr,
                meta_row.data_ptr(),
                meta_row.nbytes,
                worker_id=rank,
                dst_offset=state.state_slot * meta_row.nbytes,
            )
        state.mark_seeded(anchor_token, engram_tail)

    def record_pending_partial_reset(
        self, request_id: str, prompt_len: int, tail_blocks: dict[str, int]
    ) -> None:
        """Defer partial-page trailing resets to in-graph dspark_apply_seeds without draining decode."""
        with self._lock:
            state = self._requests.get(request_id)
            if state is not None:
                state.pending_partial_reset = (int(prompt_len), dict(tail_blocks))

    def seed_handoff_request(
        self,
        request_id: str,
        prompt_tokens: tuple[int, ...] | list[int],
        *,
        first_token: int | None = None,
    ) -> None:
        """Finalize PD handoff on Decode without re-hashing the full prompt or draining in-flight decode."""
        tail = tuple(int(t) for t in reversed(prompt_tokens[-3:]))
        self._commit_engram_history(prompt_tokens, 0, request_id)
        with self._lock:
            state = self._requests[request_id]
            state.committed = len(prompt_tokens)
            state.in_flight_max_advance = 0
            state.optimistic_committed = len(prompt_tokens)
            state.engram_tail = tail
            if first_token is not None:
                if getattr(self, "fused_dspark", False):
                    state.stage_handoff_seed(first_token, len(prompt_tokens), tail)
                else:
                    state.last_anchor_token = int(first_token)

    def finalize_prefill(self, request_ids, token_ids) -> None:
        """Seed completed prefill requests on device for single-node mixed fused DSpark."""
        if not getattr(self, "fused_dspark", False):
            return
        for rid, tok in zip(request_ids, token_ids, strict=True):
            with self._lock:
                state = self._requests.get(rid)
            if state is None:
                continue
            self._seed_device_slot(state, int(tok), state.committed, state.engram_tail)

    def _reset_slot_hardware(self, dp: int, slot: int, zero_meta: torch.Tensor) -> None:
        """Reset per-slot state/draft caches and fused metadata header on device."""
        self.cache_pools.reset_state_slot(dp, slot, tp_size=self.tp_size)
        if getattr(self, "has_draft_cache", False):
            self.cache_pools.reset_draft_slot(dp, slot, tp_size=self.tp_size)
        if getattr(self, "fused_dspark", False) and getattr(self, "_state_meta_shards", None):
            rank = dp * self.tp_size
            self.worker.copy_to(
                self._state_meta_shards[rank].data_ptr,
                zero_meta.data_ptr(),
                zero_meta.nbytes,
                worker_id=rank,
                dst_offset=slot * zero_meta.nbytes,
            )

    def _flush_quarantined_slots(
        self, *, drain_if_needed: bool = False, raise_on_error: bool = True
    ) -> None:
        """Reset quarantined hardware slots once no in-flight work touches the NPU."""
        quarantined = getattr(self, "_quarantined_slots", None)
        if not quarantined:
            return
        with self._lock:
            has_in_flight = (
                bool(self._in_flight_decode)
                or getattr(self, "_in_flight_prefill", None) is not None
            )
        if has_in_flight and not drain_if_needed:
            return
        io_lock = getattr(self, "_device_io_lock", None)
        control_ctx = (
            self.device_control()
            if drain_if_needed
            else (io_lock if io_lock is not None else nullcontext())
        )
        with control_ctx:
            with self._lock:
                if (
                    self._in_flight_decode
                    or getattr(self, "_in_flight_prefill", None) is not None
                    or not self._quarantined_slots
                ):
                    return
                pending_resets = list(self._quarantined_slots)
                self._quarantined_slots.clear()
            zero_meta = torch.zeros((16,), dtype=torch.int32)
            for idx, (dp, slot) in enumerate(pending_resets):
                try:
                    self._reset_slot_hardware(dp, slot, zero_meta)
                except BaseException as exc:
                    with self._lock:
                        self._quarantined_slots[:0] = pending_resets[idx:]
                    if isinstance(exc, ExecutorFatalError):
                        raise
                    if not raise_on_error and isinstance(exc, Exception):
                        logger.warning(
                            "Deferred quarantine slot reset failed; leaving %d slot(s) quarantined",
                            len(pending_resets) - idx,
                            exc_info=True,
                        )
                        return
                    raise
                with self._lock:
                    self._free_slots[dp].append(slot)
                    self._free_slots[dp].sort()

    def _lookup_engram_wave(
        self,
        token_ids: list[tuple[int, ...]],
        starts: list[int],
        request_ids: list[str],
        *,
        commit: bool = True,
    ) -> torch.Tensor:
        """Gather one DP Engram wave, with compatibility for test adapters."""
        lookup_batch = getattr(self.engram, "lookup_batch", None)
        if callable(lookup_batch):
            kwargs = {"commit": False} if not commit else {}
            return lookup_batch(token_ids, starts, request_ids, **kwargs)
        parts = []
        for ids, start, request_id in zip(token_ids, starts, request_ids, strict=True):
            kwargs = dict(start_pos=start, request_id=request_id)
            if not commit:
                kwargs["commit"] = False
            parts.append(self.engram.lookup(ids, max(1, len(ids)), **kwargs))
        return torch.cat(parts, dim=1) if parts else torch.empty(0)

    def _hash_engram_wave(
        self,
        token_ids: list[tuple[int, ...]],
        starts: list[int],
        request_ids: list[str],
        *,
        commit: bool = True,
    ) -> torch.Tensor:
        """Hash one DP Engram wave, with compatibility for test adapters."""
        hash_batch = getattr(self.engram, "hash_batch", None)
        if callable(hash_batch):
            return hash_batch(token_ids, starts, request_ids, commit=commit)
        parts = []
        for ids, start, request_id in zip(token_ids, starts, request_ids, strict=True):
            kwargs = dict(start_pos=start, request_id=request_id)
            if not commit:
                kwargs["commit"] = False
            parts.append(self.engram.hash_ids(ids, **kwargs))
        return torch.cat(parts, dim=1) if parts else torch.empty(0)

    def _commit_engram_history(self, token_ids, start: int, request_id: str) -> None:
        commit_tokens = getattr(self.engram, "commit_tokens", None)
        if callable(commit_tokens):
            commit_tokens(token_ids, start_pos=start, request_id=request_id)
        else:
            self.engram.hash_ids(token_ids, start_pos=start, request_id=request_id)

    def _drain_in_flight_decode(self, *, request_ids: tuple[str, ...] | None = None) -> None:
        with self._lock:
            pending_decodes = tuple(self._in_flight_decode.items())
        for slot, pending in pending_decodes:
            if request_ids is not None and not any(rid in pending.batch.request_ids for rid in request_ids):
                continue
            embed_handle = getattr(pending, "embed_handle", None)
            _wait_ordered_handles(pending.handle, pending.producer_handle, embed_handle)
            with self._lock:
                if self._in_flight_decode.get(slot) is pending:
                    self._in_flight_decode.pop(slot, None)

    def _drain_in_flight(
        self, *, request_ids: tuple[str, ...] | None = None, release_prefill: bool = False
    ) -> None:
        with self._lock:
            pending_prefill = self._in_flight_prefill
        if pending_prefill is not None:
            should_release_pending = release_prefill and (
                request_ids is None or any(rid in pending_prefill.batch.request_ids for rid in request_ids)
            )
            try:
                _wait_ordered_handles(pending_prefill.handle, pending_prefill.producer_handle)
            finally:
                if should_release_pending:
                    with self._lock:
                        if self._in_flight_prefill is pending_prefill:
                            self._in_flight_prefill = None
                    pending_prefill.scratch_released.set()
        self._drain_in_flight_decode(request_ids=request_ids)

    def can_defer_finished_release(self, finished_request_ids, batch: DecodeBatch) -> bool:
        """Return whether ``finished_request_ids`` can be released on the FIFO output lane."""
        active_ids = set(batch.request_ids)
        if any(rid in active_ids for rid in finished_request_ids):
            return False
        with self._lock:
            can_recycle_nonblocking = (
                getattr(self, "_quarantined_slots", None) is not None
                or (getattr(self, "phases", None) == ("decode",) and self.extension is not None)
            )
            if not can_recycle_nonblocking:
                return False
            finished_slots = {
                (state.dp, state.state_slot)
                for rid in finished_request_ids
                if (state := self._requests.get(rid)) is not None
            }
            if not finished_slots:
                return True
            for rid in active_ids:
                state = self._requests.get(rid)
                if state is not None and (state.dp, state.state_slot) in finished_slots:
                    return False
        return True

    def release(self, request_ids) -> None:
        ids = tuple(request_ids)
        if not ids:
            return
        # When 2-slot async decode is active, wait only for in-flight steps touching `ids`
        # and recycle/quarantine released slots instead of stalling unrelated in-flight decodes.
        defer_quarantine = bool(getattr(self, "fused_dspark", False)) or (
            getattr(self, "_quarantined_slots", None) is not None
            and "decode" in getattr(self, "phases", ())
        )
        self._drain_in_flight(request_ids=ids if defer_quarantine else None)
        pd_decode_direct_recycle = (
            defer_quarantine
            and getattr(self, "phases", None) == ("decode",)
            and self.extension is not None
        )
        with self._lock:
            has_unrelated_in_flight = bool(self._in_flight_decode)
            released_slots: list[tuple[int, int]] = []
            for rid in ids:
                if self.extension is not None:
                    self.extension.release_request(rid)
                self.engram.release(rid)
                state = self._requests.pop(rid, None)
                if state is not None:
                    gens = getattr(self, "_slot_generations", None)
                    if gens is not None:
                        gens[state.dp][state.state_slot] += 1
                    released_slots.append((state.dp, state.state_slot))
            if pd_decode_direct_recycle and released_slots:
                # On PD decode, the next reservation overwrites state_cache/draft_cache via RDMA
                # and overwrites state_tokens/state_meta in-graph via dspark_apply_seeds.
                for dp, slot in released_slots:
                    self._free_slots[dp].append(slot)
                    self._free_slots[dp].sort()
                return
            if defer_quarantine and has_unrelated_in_flight and released_slots:
                self._quarantined_slots.extend(released_slots)
                return
        if released_slots:
            with self.device_control():
                zero_meta = torch.zeros((16,), dtype=torch.int32)
                for idx, (dp, slot) in enumerate(released_slots):
                    try:
                        self._reset_slot_hardware(dp, slot, zero_meta)
                    except BaseException:
                        with self._lock:
                            if hasattr(self, "_quarantined_slots"):
                                self._quarantined_slots.extend(released_slots[idx:])
                        raise
                    with self._lock:
                        self._free_slots[dp].append(slot)
                        self._free_slots[dp].sort()
        self._flush_quarantined_slots(drain_if_needed=False)

    # --- Prefill 2-slot async pipeline ---

    def prepare_prefill(self, batch: PrefillBatch, *, buffer_slot: int) -> PreparedPrefillSlot:
        """Stage prefill metadata, token IDs (or embeddings), and compact Engram wave off-lane."""
        t_prep0 = time.perf_counter()
        with profile_span("a3.prepare_prefill", args={"slot": buffer_slot}):
            chunks = tuple(tuple(tokens.tolist()) for tokens in batch.token_ids.split(batch.chunk_lens))
            total_tokens = sum(len(c) for c in chunks)
            partitions = batch.cache_partitions or [None] * len(batch.request_ids)
            dp_groups: dict[int, list] = {dp: [] for dp in range(self.dp_size)}
            row_to_selection: list[tuple[int, int] | None] = [None] * len(batch.request_ids)
            logit_counts = [0] * self.dp_size
            prefix_restores: list[tuple[str, int, int, tuple[int, ...], dict[str, tuple[int, ...]]]] = []
            tap_plans: list[tuple[str, int, int, tuple[int, ...]]] = []
            aligned_replay = getattr(getattr(self, "extension", None), "aligned_replay", False)
            runtime = getattr(self, "runtime_config", None)
            bounded = getattr(runtime, "bounded_decoder_replay", False)
            replay_prefix = getattr(runtime, "prefix_cache_replay_before_hit", False)
            if replay_prefix and runtime.speculative_prefix_cache_replay_tokens != C2A_BLOCK_TOKENS:
                raise ValueError(f"A3 requires speculative_prefix_cache_replay_tokens={C2A_BLOCK_TOKENS} for replay")
            prefix_hits = getattr(batch, "prefix_cache_hit_tokens", ()) if aligned_replay or replay_prefix else ()
            if prefix_hits and len(prefix_hits) != len(batch.request_ids):
                raise ValueError("A3 prefix_cache_hit_tokens must have one entry per request")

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
                if prefix:
                    if replay_prefix:
                        # The worker also sends history at the hit boundary. The
                        # previous chunk may still be in flight during prepare.
                        if not prefix_hits or len(prefix) != start:
                            raise ValueError("A3 bounded prefix replay requires matching prefix history")
                        restore = start == prefix_hits[row_idx] - C2A_BLOCK_TOKENS
                    else:
                        existing = self._requests.get(rid)
                        restore = existing is None or existing.committed == 0
                    if restore:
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
                        # Clear the last live rows before losing this slot's counts.
                        for stage, previous in enumerate(bufs["counts"][rank].tolist()):
                            if previous:
                                bufs["window_indices"][rank, stage, :previous].fill_(-1)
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

                shared_history = []
                encoder_origins = []
                decoder_origins = []
                decoder_ends = []
                replay_rows = []
                for local_req, (rid, row_idx, start, prompt_len, chunk, tables, is_terminal) in enumerate(group):
                    req_row_start = len(all_tokens)
                    chunk_len = len(chunk)
                    hit = prefix_hits[row_idx] if prefix_hits else 0
                    encoder_origins.append(max(0, hit - C2A_BLOCK_TOKENS) if replay_prefix else 0)
                    if hit > start:
                        cached = min(chunk_len, hit - start)
                        shared_history.append(slice(req_row_start, req_row_start + cached))
                    all_tokens.extend(chunk)
                    positions.extend(range(start, start + chunk_len))
                    owners.extend([local_req] * chunk_len)
                    query_ends.append(len(all_tokens))
                    ring = tuple(tables["window"])
                    if getattr(self, "shared_window", False) and chunk_len:
                        scratch = self.cache_layout.window_usable_blocks + 2 * self.request_slots + req_row_start // BLOCK_SIZE
                        ring = _chunk_window(ring, start, chunk_len, prompt_len, scratch)
                    window_tables.append(ring)
                    c2a_t = tuple(tables["c2a"])
                    c1a_t = tuple(tables["c1a"])
                    c2a_tables.append(c2a_t)
                    c1a_tables.append(c1a_t)
                    c2a_bt[local_req, : len(c2a_t)] = torch.tensor(c2a_t, dtype=torch.int32)
                    c1a_bt[local_req, : len(c1a_t)] = torch.tensor(c1a_t, dtype=torch.int32)
                    # Publish every encoder row. Only pack the overlap with the
                    # final SWA window into the decoder's independent row space.
                    origin = max(0, prompt_len - BLOCK_SIZE) if bounded else encoder_origins[-1]
                    decoder_origins.append(origin)
                    skip = min(chunk_len, max(0, origin - start))
                    replay_rows.extend(range(req_row_start + skip, len(all_tokens)))
                    decoder_ends.append(len(replay_rows))
                    if is_terminal:
                        logit_rows[logit_idx] = len(replay_rows) - 1
                        logit_idx += 1
                    needs_taps = start + chunk_len > prompt_len - DSPARK_CONTEXT_ROWS
                    tail_len = min(chunk_len - skip, DSPARK_CONTEXT_ROWS)
                    if getattr(self, "has_draft_cache", False) and tail_len and needs_taps:
                        tail_row_start = len(replay_rows) - tail_len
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
                use_device_embed = bool(getattr(self, "device_embedding", False))
                emb = None if use_device_embed else self.weights.lookup_rows(token_tensor)
                w_slots, w_indices = _prefill_window_indices(
                    positions, query_ends, window_tables, origins=encoder_origins
                )
                c2a_slots = _compressed_slots(
                    positions, owners, c2a_tables, ratio=2, publish_only_complete=True
                )
                c1a_slots = _compressed_slots(
                    positions, owners, c1a_tables, ratio=1, publish_only_complete=False
                )
                # Replay can read these published pages but must only rebuild private SWA/state.
                for rows in shared_history:
                    c1a_slots[rows].fill_(-1)
                    c2a_slots[rows].fill_(-1)
                pos_tensor = torch.tensor(positions, dtype=torch.int32)
                owner_tensor = torch.tensor(owners, dtype=torch.int32)
                q_starts = torch.tensor(
                    [0, *query_ends, *([count] * (self.request_slots - len(group)))],
                    dtype=torch.int32,
                )
                order = torch.arange(count, dtype=torch.int32)

                decoder_count = len(replay_rows)
                selection = torch.tensor(replay_rows, dtype=torch.int32)
                encoder = (pos_tensor, w_slots, w_indices, owner_tensor, q_starts)
                decoder = encoder
                if bounded:
                    dec_positions = [positions[i] for i in replay_rows]
                    dec_slots, dec_indices = _prefill_window_indices(
                        dec_positions, decoder_ends, window_tables, origins=decoder_origins
                    )
                    dec_starts = torch.tensor(
                        [0, *decoder_ends, *([decoder_count] * (self.request_slots - len(group)))],
                        dtype=torch.int32,
                    )
                    decoder = (pos_tensor[selection], dec_slots, dec_indices, owner_tensor[selection], dec_starts)

                for rank in peers:
                    if use_device_embed:
                        bufs["embedding_ids"][rank, :count].copy_(token_tensor)
                    else:
                        assert emb is not None
                        bufs["embedding"][rank, :count].copy_(emb)
                        if count < self.prefill_capacity:
                            bufs["embedding"][rank, count:].zero_()
                        bufs["embedding_ids"][rank, :count].copy_(order.long())
                    if count < self.prefill_capacity:
                        bufs["embedding_ids"][rank, count:].zero_()
                    bufs["identity_rows"][rank, :count].copy_(order)
                    bufs["identity_rows"][rank, count:].fill_(-1)
                    bufs["replay_rows"][rank, :decoder_count].copy_(selection)
                    bufs["replay_rows"][rank, decoder_count:].fill_(-1)
                    previous_counts = bufs["counts"][rank].tolist()
                    for stage, (pos, slots, indices, reqs, starts) in enumerate((encoder, decoder)):
                        size = pos.numel()
                        window = bufs["window_indices"][rank, stage]
                        window[:size].copy_(indices)
                        if size < previous_counts[stage]:
                            window[size:previous_counts[stage]].fill_(-1)
                        bufs["counts"][rank, stage] = size
                        for key, values in (
                            ("position_ids", pos), ("window_slots", slots),
                            ("token_to_req_indices", reqs),
                        ):
                            target = bufs[key][rank, stage]
                            target[:size].copy_(values)
                            target[size:].fill_(-1)
                        bufs["query_start_loc"][rank, stage].copy_(starts)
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
                host_prepare_ms=(time.perf_counter() - t_prep0) * 1000.0,
                total_tokens=total_tokens,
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
            t_wait0 = time.perf_counter()
            self._wait_prefill_scratch()
            t_disp0 = time.perf_counter()
            scratch_wait_ms = (t_disp0 - t_wait0) * 1000.0
            bufs = self._prefill_host_slots[prepared.buffer_slot]
            engram_ids = None
            engram_active_counts = None
            engram_previous_counts = None
            engram_last_counts = None
            if getattr(self, "device_engram_forward", False):
                engram_ids = bufs["engram_ids"].view(
                    self.ep_size,
                    2,
                    self.prefill_capacity,
                    (V41_A3_DEFAULTS.engram_max_ngram_size - 1) * V41_A3_DEFAULTS.engram_n_heads,
                )
                engram_active_counts = bufs["engram_active_counts"]
                engram_previous_counts = bufs["engram_previous_counts"]
                engram_last_counts = getattr(self, "_prefill_engram_last_counts", None)
                if engram_last_counts is None:
                    engram_last_counts = torch.zeros((self.ep_size,), dtype=torch.int32)
                    self._prefill_engram_last_counts = engram_last_counts

            # Handle optional PD or standalone prefix checkpoint restore or incremental replay fallback.
            replay_slot = getattr(self, "_prefill_replay_slot", PREFILL_REPLAY_SLOT)
            for rid, dp, prompt_len, prefix_tokens, tables in prepared.prefix_restores:
                state = self._admit_or_get(rid, dp, prompt_len)
                if state.committed >= len(prefix_tokens):
                    continue
                restored_tokens = 0
                if getattr(getattr(self, "runtime_config", None), "prefix_cache_replay_before_hit", False):
                    # The scheduler starts at hit - 256. The scheduled rows rebuild
                    # private SWA and compressor state, so only seed Engram here.
                    self._commit_engram_history(prefix_tokens, 0, rid)
                    restored_tokens = len(prefix_tokens)
                elif self.extension is not None and (
                    not getattr(self.extension, "aligned_replay", False)
                    or prompt_len - len(prefix_tokens) >= 2 * self.prefix_alignment
                ):
                    restored_tokens = int(
                        self.extension.restore_prefix_partial(rid, dp, state.state_slot, prefix_tokens, tables)
                    )
                if restored_tokens > 0:
                    state.committed = restored_tokens
                    tail = tuple(
                        int(t) for t in reversed(prefix_tokens[max(0, restored_tokens - 3) : restored_tokens])
                    )
                    state.engram_tail = (tail + state.engram_tail)[:3]
                if restored_tokens < len(prefix_tokens):
                    # Missing exact-boundary checkpoint or standalone prefix hit: replay only the
                    # uncached tail [restored_tokens .. len(prefix_tokens)) in the dedicated slot.
                    self._replay_prefix_chunks(
                        rid,
                        dp,
                        prefix_tokens,
                        tables,
                        start_pos=restored_tokens,
                        replay_slot=replay_slot,
                        prompt_len=prompt_len,
                    )

            for dp, group in prepared.dp_groups.items():
                owner = dp * self.tp_size
                peers = range(owner, owner + self.tp_size)
                if not group:
                    for rank in peers:
                        bufs["state_block_table"][rank].fill_(-1)
                    if getattr(self, "device_engram_forward", False):
                        assert (
                            engram_active_counts is not None
                            and engram_previous_counts is not None
                            and engram_last_counts is not None
                        )
                        peer_slice = slice(owner, owner + self.tp_size)
                        engram_previous_counts[peer_slice].copy_(engram_last_counts[peer_slice])
                        engram_active_counts[peer_slice] = 0
                        engram_last_counts[peer_slice] = 0
                    continue

                state_bt = torch.full((self.request_slots, 1), -1, dtype=torch.int32)
                hash_tokens: list[tuple[int, ...]] = []
                hash_starts: list[int] = []
                hash_requests: list[str] = []
                offset = 0
                for local_req, (rid, _row_idx, start, prompt_len, chunk, _tables, _term) in enumerate(group):
                    state = self._admit_or_get(rid, dp, prompt_len)
                    if start > 0 and state.committed != start:
                        raise ValueError(
                            f"A3 Prefill chunk start mismatch for {rid!r}: "
                            f"committed={state.committed} start={start}"
                        )
                    state_bt[local_req, 0] = state.state_slot
                    if chunk and getattr(self, "shared_window", False):
                        _bind_window_edges(
                            bufs, slice(owner, owner + self.tp_size), offset, state, start, len(chunk),
                            self.cache_layout.window_usable_blocks,
                        )
                        offset += len(chunk)
                    if chunk:
                        tail = tuple(int(t) for t in reversed(chunk[-3:]))
                        state.engram_tail = (tail + state.engram_tail)[:3]
                    hash_tokens.append(tuple(chunk))
                    hash_starts.append(start)
                    hash_requests.append(rid)

                for rank in peers:
                    bufs["state_block_table"][rank].copy_(state_bt)

                hashes = self._hash_engram_wave(hash_tokens, hash_starts, hash_requests)
                count = hashes.shape[1]
                if getattr(self, "device_engram_forward", False):
                    assert (
                        engram_ids is not None
                        and engram_active_counts is not None
                        and engram_previous_counts is not None
                        and engram_last_counts is not None
                    )
                    hashes = hashes.to(torch.int32)
                    peer_slice = slice(owner, owner + self.tp_size)
                    engram_previous_counts[peer_slice].copy_(engram_last_counts[peer_slice])
                    engram_ids[peer_slice, :, :count].copy_(hashes)
                    engram_active_counts[peer_slice] = count
                    engram_last_counts[peer_slice] = count
                else:
                    wave = self.engram.prepare_wave(hashes, self.prefill_capacity)
                    inv = wave["engram_inverse"]
                    for rank in peers:
                        bufs["engram_inverse"][rank, : inv.numel()].copy_(inv)
                        if "engram_unique" in wave:
                            uniq = wave["engram_unique"]
                            bufs["engram_unique"][rank, : uniq.shape[0]].copy_(uniq)
                        elif "engram_lookup" in wave:
                            lookup = wave["engram_lookup"]
                            dst = self._prefill_engram_device_shards[rank]
                            self.worker.copy_to(dst.data_ptr, lookup.data_ptr(), lookup.nbytes, worker_id=rank)

            _reset_sampling_buffers(bufs)
            allow_device_sampled = bool(batch.allow_device_greedy_sampling)
            if allow_device_sampled:
                params_by_rid = _sampling_params_by_request(batch)
                if params_by_rid:
                    for dp, group in prepared.dp_groups.items():
                        owner = dp * self.tp_size
                        logit_idx = 0
                        for rid, _row_idx, start, prompt_len, chunk, _tables, is_terminal in group:
                            if not is_terminal:
                                continue
                            pos = max(0, int(prompt_len) - 1) if prompt_len > 0 else max(0, start + len(chunk) - 1)
                            _stage_sampling_row(
                                bufs,
                                owner,
                                logit_idx,
                                request_id=rid,
                                params=params_by_rid.get(rid),
                                position=pos,
                                vocab_size=getattr(self, "vocab_size", V41_A3_DEFAULTS.vocab_size),
                            )
                            logit_idx += 1

            t_sub0 = time.perf_counter()
            host_dispatch_ms = (t_sub0 - t_disp0) * 1000.0
            timing = getattr(self, "_timing", None)
            submit_ts_ms = timing.now_ms() if timing is not None else 0.0
            io_lock = getattr(self, "_device_io_lock", None)
            with io_lock if io_lock is not None else nullcontext():
                producer_handle = self._run_device_engram("prefill", prepared.buffer_slot)
                dev_args = getattr(self, "_prefill_device_logits_bound_args", None)
                if allow_device_sampled and dev_args and prepared.buffer_slot < len(dev_args):
                    args = dev_args[prepared.buffer_slot]
                else:
                    args = self._prefill_bound_args[prepared.buffer_slot]
                try:
                    handle = self.worker.submit(self.programs["prefill"].compiled, *args, config=self.run_config)
                except BaseException:
                    try:
                        _wait_ordered_handles(producer_handle)
                    except BaseException:
                        pass
                    raise
                host_submit_ms = (time.perf_counter() - t_sub0) * 1000.0
                pending = PendingPrefill(
                    buffer_slot=prepared.buffer_slot,
                    handle=handle,
                    batch=batch,
                    prepared=prepared,
                    allow_device_greedy=bool(batch.allow_device_greedy_sampling),
                    producer_handle=producer_handle,
                    host_scratch_wait_ms=scratch_wait_ms,
                    host_dispatch_ms=host_dispatch_ms,
                    host_submit_ms=host_submit_ms,
                    submit_ts_ms=submit_ts_ms,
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
        io_lock = getattr(self, "_device_io_lock", None)
        for wave_idx in range(max_waves):
            wave = {dp: items[wave_idx] for dp, items in by_dp.items() if wave_idx < len(items)}
            with io_lock if io_lock is not None else nullcontext():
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
        start_pos: int = 0,
        replay_slot: int = PREFILL_REPLAY_SLOT,
        prompt_len: int | None = None,
    ) -> None:
        """Recompute missing rolling window/state/draft_cache by replaying prefix tail chunks synchronously."""
        if replay_slot < PIPELINE_SLOTS or replay_slot >= len(self._prefill_host_slots):
            raise ValueError(
                f"A3 prefix replay requires a dedicated host slot outside ping-pong slots "
                f"0..{PIPELINE_SLOTS - 1}, got replay_slot={replay_slot} "
                f"(allocated={len(self._prefill_host_slots)})"
            )
        total = len(prefix_tokens)
        if start_pos < 0 or start_pos >= total:
            raise ValueError(f"A3 prefix replay start_pos={start_pos} out of bounds for total={total}")
        for start in range(start_pos, total, self.prefill_capacity):
            chunk = prefix_tokens[start : start + self.prefill_capacity]
            replay_batch = PrefillBatch(
                request_ids=[request_id],
                token_ids=torch.tensor(chunk, dtype=torch.int64),
                input_embeddings=None,
                seq_lens=[start + len(chunk)],
                chunk_starts=[start],
                chunk_lens=[len(chunk)],
                chunk_offsets=[0],
                # The synthetic non-terminal length alone cannot locate the actual draft tail.
                prompt_lens=[max(total + 1, prompt_len or 0)],
                prefix_cache_hit_tokens=[total],
                block_ids=[],
                block_ids_by_group=[tables],
                cache_partitions=[dp],
            )
            prepared = self.prepare_prefill(replay_batch, buffer_slot=replay_slot)
            pending = self.dispatch_prepared_prefill(replay_batch, prepared)
            try:
                _wait_ordered_handles(pending.handle, pending.producer_handle)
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
        if self.extension is not None:
            state = self._requests[request_id]
            self.extension.save_prefix_checkpoint(dp, state.state_slot, tables, total, state.window_tail)

    def reclaim_prepared_prefill(self, pending: PendingPrefill) -> PrefillResult:
        """Wait for prefill completion, project DSpark tail taps, extract outputs, and publish PD metadata."""
        with profile_span("a3.reclaim_prefill", args={"slot": pending.buffer_slot}):
            timing = getattr(self, "_timing", None)
            t_wait0 = time.perf_counter()
            dspark_ctx_ms = 0.0
            try:
                with profile_span("a3.prefill.device_wait", args={"slot": pending.buffer_slot}):
                    _wait_ordered_handles(pending.handle, pending.producer_handle)
                t_wait_done = time.perf_counter()
                wait_done_ts_ms = timing.now_ms() if timing is not None else 0.0
                t_ctx0 = time.perf_counter()
                self._publish_prefill_taps(pending.prepared)
                dspark_ctx_ms = (time.perf_counter() - t_ctx0) * 1000.0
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
            t_done = time.perf_counter()
            if timing is not None:
                timing.record(
                    "prefill",
                    slot=pending.buffer_slot,
                    batch_size=len(pending.batch.request_ids),
                    total_tokens=pending.prepared.total_tokens,
                    host_prepare_ms=round(pending.prepared.host_prepare_ms, 3),
                    host_scratch_wait_ms=round(pending.host_scratch_wait_ms, 3),
                    host_dispatch_ms=round(pending.host_dispatch_ms, 3),
                    host_submit_ms=round(pending.host_submit_ms, 3),
                    device_wait_ms=round((t_wait_done - t_wait0) * 1000.0, 3),
                    device_exec_wall_ms=round(max(0.0, wait_done_ts_ms - pending.submit_ts_ms), 3),
                    host_dspark_ctx_ms=round(dspark_ctx_ms, 3),
                    host_reclaim_post_ms=round((t_done - t_wait_done) * 1000.0 - dspark_ctx_ms, 3),
                    submit_ts_ms=round(pending.submit_ts_ms, 3),
                    wait_done_ts_ms=round(wait_done_ts_ms, 3),
                    reclaim_done_ts_ms=round(timing.now_ms(), 3),
                )
            return PrefillResult(last_hidden=None, logits=logits, sampled_token_ids=sampled_ids)

    def run_prefill_in_slot(
        self, batch: PrefillBatch, *, buffer_slot: int = 0, prepared: PreparedPrefillSlot | None = None
    ) -> PrefillResult:
        if prepared is None:
            prepared = self.prepare_prefill(batch, buffer_slot=buffer_slot)
        return self.reclaim_prepared_prefill(self.dispatch_prepared_prefill(batch, prepared))

    # --- Decode 2-slot async pipeline ---

    @staticmethod
    def _supports_device_dspark_sampling_param(sp) -> bool:
        if sp is None:
            return True
        if float(getattr(sp, "repetition_penalty", 1.0)) != 1.0:
            return False
        if bool(getattr(sp, "forbidden_token_ids", ())):
            return False
        return True

    def _decode_index_views(self, bufs, groups):
        """Narrow only dynamic index dimensions, using the owned slot's contiguous storage."""
        if (self.c1a_table_pages, self.c2a_table_pages) != (8192, 4096):
            return ()
        # Preserve the 1M scoring and tie-breaking branches. The C1A selector
        # changes at 512K. Six C2A verify rows must exceed the 128.25 MiB
        # expanded-key limit. Non-speculative single rows retain full width.
        def view(name, minimum):
            table = bufs[name + "_index_block_table"]
            used = max((len(row[3][name]) for group in groups.values() for row in group), default=0)
            pages = max(minimum, (used + 127) // 128 * 128)
            shape = (*table.shape[:-1], pages)
            return table.view(-1)[:math.prod(shape)].view(shape)

        return view("c1a", 4224), view("c2a", 768)

    def _prepare_fused_dspark_decode(
        self, batch: DecodeBatch, *, buffer_slot: int, t_prep0: float
    ) -> PreparedFusedDSparkSlot | PreparedFallbackSpeculativeSlot:
        """Stage compact block tables and slot IDs for 2-slot async fused DSpark decode."""
        if not batch.request_ids:
            return PreparedFusedDSparkSlot(
                buffer_slot=buffer_slot,
                row_map=(),
                requires_host_token=False,
                host_prepare_ms=(time.perf_counter() - t_prep0) * 1000.0,
            )
        if (
            not bool(batch.allow_device_greedy_sampling)
            or bool(batch.stop_token_masks)
            or bool(batch.constraint_states)
            or any(not self._supports_device_dspark_sampling_param(sp) for sp in batch.sampling_params)
        ):
            return PreparedFallbackSpeculativeSlot(
                buffer_slot=buffer_slot,
                requires_host_token=True,
                host_prepare_ms=(time.perf_counter() - t_prep0) * 1000.0,
            )

        partitions = batch.cache_partitions or [None] * len(batch.request_ids)
        seq_lens = batch.seq_lens.tolist()
        handoffs = {rid: tok for rid, tok in getattr(batch, "prefill_first_tokens", ())}
        dp_groups: dict[int, list[tuple[int, str, RequestState, dict[str, tuple[int, ...]]]]] = {
            dp: [] for dp in range(self.dp_size)
        }
        all_seeded = True
        assumed_seeded: set[str] = set()
        pending_handoffs: frozenset[str] = frozenset()
        if self.extension is not None:
            ext_pending = getattr(self.extension, "pending", None)
            if ext_pending is not None:
                state_lock = getattr(self.extension, "_state_lock", None)
                with state_lock if state_lock is not None else nullcontext():
                    pending_handoffs = frozenset(ext_pending)
        with self._lock:
            for row_idx, (rid, raw_tables, dp) in enumerate(
                zip(batch.request_ids, batch.block_ids_by_group, partitions, strict=True)
            ):
                state = self._requests.get(rid)
                if state is None:
                    return PreparedFallbackSpeculativeSlot(
                        buffer_slot=buffer_slot,
                        requires_host_token=True,
                        host_prepare_ms=(time.perf_counter() - t_prep0) * 1000.0,
                    )
                if dp is None:
                    dp = state.dp
                # prefill_first_tokens can persist across decode steps on PD Decode; only treat a
                # handoff as self-seeding while extension.restore() still has it pending (or already
                # staged pending_device_seed).
                will_handoff_seed = (
                    rid in handoffs and (state.pending_device_seed is not None or rid in pending_handoffs)
                )
                if not will_handoff_seed:
                    if state.device_seeded:
                        assumed_seeded.add(rid)
                    else:
                        all_seeded = False
                tables = {k: tuple(v) for k, v in raw_tables.items()}
                dp_groups[dp].append((row_idx, rid, state, tables))
                if len(dp_groups[dp]) > self.fused_dspark_max_reqs:
                    return PreparedFallbackSpeculativeSlot(
                        buffer_slot=buffer_slot,
                        requires_host_token=True,
                        host_prepare_ms=(time.perf_counter() - t_prep0) * 1000.0,
                    )

        bufs = self._fused_dspark_host_slots[buffer_slot]
        views = self._decode_index_views(bufs, dp_groups)
        if views and views[1].size(-1) < self.c2a_table_pages:
            for group in dp_groups.values():
                if len(group) != 1:
                    continue
                idx, _, state, tables = group[0]
                pos = max(state.committed, state.optimistic_committed, int(seq_lens[idx]) - 1)
                if not self._can_speculate(pos, tables):
                    views = ()
                    break
        if views:
            bufs = dict(bufs, c1a_index_block_table=views[0], c2a_index_block_table=views[1])
        row_map: list[tuple[int, str, int, int, bool]] = []
        max_reqs = self.fused_dspark_max_reqs
        for dp in range(self.dp_size):
            group = dp_groups[dp]
            if not group:
                bufs["slot_ids"][dp].fill_(-1)
                bufs["generations"][dp].zero_()
                bufs["can_speculate"][dp].zero_()
                bufs["window_ring_lens"][dp].zero_()
                bufs["propose_num_tokens"][dp] = 0
                bufs["moe_num_tokens"][dp] = 0
                bufs["attention_num_tokens"][dp] = 0
                continue

            bufs["slot_ids"][dp].fill_(-1)
            bufs["generations"][dp].zero_()
            bufs["can_speculate"][dp].zero_()
            bufs["window_ring_lens"][dp].zero_()
            bufs["window_table"][dp].fill_(-1)
            bufs["c2a_index_block_table"][dp].fill_(-1)
            bufs["c1a_index_block_table"][dp].fill_(-1)

            last_spec_idx = -1
            for req_idx, (row_idx, rid, state, tables) in enumerate(group):
                bufs["slot_ids"][dp, req_idx] = state.state_slot
                bufs["generations"][dp, req_idx] = state.generation
                # Optimistically validate block coverage at upper-bound committed position
                # (including seq_len - 1 so PD handoff requests validate before restore()).
                est_pos = max(state.committed, state.optimistic_committed, max(0, int(seq_lens[row_idx]) - 1))
                spec_ok = self._can_speculate(est_pos, tables)
                bufs["can_speculate"][dp, req_idx] = 1 if spec_ok else 0
                if spec_ok:
                    last_spec_idx = req_idx
                win_t = tables["window"]
                c2a_t = tables["c2a"]
                c1a_t = tables["c1a"]
                bufs["window_ring_lens"][dp, req_idx] = len(win_t)
                if win_t:
                    bufs["window_table"][dp, req_idx, : len(win_t)] = torch.tensor(win_t, dtype=torch.int32)
                if c2a_t:
                    bufs["c2a_index_block_table"][dp, req_idx, : len(c2a_t)] = torch.tensor(c2a_t, dtype=torch.int32)
                if c1a_t:
                    bufs["c1a_index_block_table"][dp, req_idx, : len(c1a_t)] = torch.tensor(c1a_t, dtype=torch.int32)
                row_map.append((row_idx, rid, dp, req_idx, spec_ok))

            bufs["propose_num_tokens"][dp] = (last_spec_idx + 1) * DSPARK_SPEC_TOKENS if last_spec_idx >= 0 else 0
            # Verify rows use fixed stride VERIFY_ROWS (6) per request slot.
            if len(group) == 1 and last_spec_idx < 0:
                verify_rows = 1
            else:
                verify_rows = len(group) * DSPARK_VERIFY_ROWS
            bufs["moe_num_tokens"][dp] = verify_rows
            bufs["attention_num_tokens"][dp] = verify_rows

        return PreparedFusedDSparkSlot(
            buffer_slot=buffer_slot,
            row_map=tuple(row_map),
            requires_host_token=not all_seeded,
            assumed_seeded_rids=frozenset(assumed_seeded),
            index_views=views,
            host_prepare_ms=(time.perf_counter() - t_prep0) * 1000.0,
        )

    def prepare_decode(
        self, batch: DecodeBatch, *, buffer_slot: int
    ) -> PreparedDecodeSlot | PreparedFusedDSparkSlot | PreparedFallbackSpeculativeSlot:
        """Stage decode block tables, window indices, and counts into host slot off-lane."""
        t_prep0 = time.perf_counter()
        with profile_span("a3.prepare_decode", args={"slot": buffer_slot}):
            if getattr(self, "fused_dspark", False):
                return self._prepare_fused_dspark_decode(batch, buffer_slot=buffer_slot, t_prep0=t_prep0)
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
                host_prepare_ms=(time.perf_counter() - t_prep0) * 1000.0,
            )

    def _dispatch_fused_dspark_decode(
        self, batch: DecodeBatch, prepared: PreparedFusedDSparkSlot
    ) -> PendingFusedDSpark:
        """Submit one non-blocking fused DSpark K=5 decode step in the 2-slot pipeline."""
        if (
            batch.request_ids
            and (
                not bool(batch.allow_device_greedy_sampling)
                or bool(batch.stop_token_masks)
                or bool(batch.constraint_states)
                or any(not self._supports_device_dspark_sampling_param(sp) for sp in batch.sampling_params)
            )
        ):
            raise StaleDecodeMetadata(
                f"Fused DSpark decode slot {prepared.buffer_slot} cannot serve late-bound "
                "constrained, stop-masked, or host-only sampling batch; re-prepare via fallback path."
            )
        with profile_span("a3.dispatch_fused_dspark", args={"slot": prepared.buffer_slot}):
            t_wait0 = time.perf_counter()
            with self._lock:
                prior = self._in_flight_decode.pop(prepared.buffer_slot, None)
            if prior is not None and prior.handle is not None:
                _wait_ordered_handles(prior.handle, prior.producer_handle)
            t_disp0 = time.perf_counter()
            prev_slot_wait_ms = (t_disp0 - t_wait0) * 1000.0

            if self.extension is not None:
                self.extension.restore(batch)

            # Stage any in-graph slot seeding and partial-page trailing resets into this slot's host buffer.
            bufs = self._fused_dspark_host_slots[prepared.buffer_slot]
            seed_buf = bufs.get("seed_payload")
            has_host_tokens = (
                bool(batch.request_ids)
                and batch.token_ids is not None
                and batch.token_ids.numel() == len(batch.request_ids)
                and not bool(getattr(batch, "token_ids_from_predecessor", False))
            )
            tokens_by_rid = (
                {
                    rid: int(tok)
                    for rid, tok in zip(batch.request_ids, batch.token_ids.view(-1).tolist(), strict=True)
                }
                if has_host_tokens
                else None
            )
            # Validate all rows before mutating any state or seed buffer so StaleDecodeMetadata
            # retries cleanly via ServingWorker's re-bind + re-prepare path.
            seeds_to_stage: list[tuple[int, int, RequestState, tuple[int, int, tuple[int, ...]]]] = []
            with self._lock:
                for _row_idx, rid, dp, req_idx, _spec in prepared.row_map:
                    state = self._requests[rid]
                    state.assert_fused_dispatch_invariants()
                    seed_info = state.pending_device_seed
                    if seed_info is None and not state.device_seeded:
                        if tokens_by_rid is None or rid in prepared.assumed_seeded_rids:
                            raise StaleDecodeMetadata(
                                f"Fused DSpark decode slot {prepared.buffer_slot} prepared stale "
                                f"device_seeded state for request {rid!r}; re-prepare with host token."
                            )
                        seed_info = (tokens_by_rid[rid], state.committed, state.engram_tail)
                    if seed_info is not None:
                        seeds_to_stage.append((dp, req_idx, state, seed_info))

            if seed_buf is not None:
                seed_buf.zero_()
            in_graph_seeded: list[tuple[RequestState, int, tuple[int, ...]]] = []
            for dp, req_idx, state, seed_info in seeds_to_stage:
                anchor_tok, anchor_pos, engram_tail = seed_info
                if seed_buf is not None:
                    row = seed_buf[dp, req_idx]
                    row[0] = 1
                    row[1] = int(anchor_tok)
                    row[2] = int(state.generation)
                    row[3] = int(anchor_pos)
                    row[4] = int(self.context_capacity)
                    for idx in range(3):
                        row[5 + idx] = int(engram_tail[idx]) if idx < len(engram_tail) else -1
                    row[8] = -1
                    row[9] = BLOCK_SIZE
                    row[10] = -1
                    row[11] = BLOCK_SIZE
                    row[12] = -1
                    row[13] = BLOCK_SIZE
                    partial = state.pending_partial_reset
                    if partial is not None:
                        p_len, tail_blocks = partial
                        win_tail = p_len % BLOCK_SIZE
                        if win_tail and "window" in tail_blocks:
                            row[8] = int(tail_blocks["window"])
                            row[9] = int(win_tail)
                        c2a_tail = p_len % C2A_BLOCK_TOKENS
                        if c2a_tail and "c2a" in tail_blocks:
                            row[10] = int(tail_blocks["c2a"])
                            row[11] = int(c2a_tail // 2)
                        c1a_tail = p_len % BLOCK_SIZE
                        if c1a_tail and "c1a" in tail_blocks:
                            row[12] = int(tail_blocks["c1a"])
                            row[13] = int(c1a_tail)
                    in_graph_seeded.append((state, int(anchor_tok), tuple(int(t) for t in engram_tail[:3])))
                else:
                    self._seed_device_slot(state, anchor_tok, anchor_pos, engram_tail)

            _reset_sampling_buffers(bufs)
            params_by_rid = _sampling_params_by_request(batch)
            if params_by_rid:
                for _row_idx, rid, dp, req_idx, _spec in prepared.row_map:
                    _stage_sampling_row(
                        bufs,
                        dp,
                        req_idx,
                        request_id=rid,
                        params=params_by_rid.get(rid),
                        position=0,
                        vocab_size=getattr(self, "vocab_size", V41_A3_DEFAULTS.vocab_size),
                    )

            t_sub0 = time.perf_counter()
            host_dispatch_ms = (t_sub0 - t_disp0) * 1000.0
            timing = getattr(self, "_timing", None)
            submit_ts_ms = timing.now_ms() if timing is not None else 0.0
            args = self._fused_dspark_bound_args[prepared.buffer_slot]
            if prepared.index_views:
                names = self.programs["decode_dspark"].param_names
                dynamic = list(args)
                for name, view in zip(("c1a", "c2a"), prepared.index_views, strict=True):
                    dynamic[names.index(name + "_index_block_table")] = view
                args = tuple(dynamic)
            io_lock = getattr(self, "_device_io_lock", None)
            with io_lock if io_lock is not None else nullcontext():
                handle = self.worker.submit(self.programs["decode_dspark"].compiled, *args, config=self.run_config)
                host_submit_ms = (time.perf_counter() - t_sub0) * 1000.0
                pending = PendingFusedDSpark(
                    buffer_slot=prepared.buffer_slot,
                    handle=handle,
                    batch=batch,
                    prepared=prepared,
                    host_prev_slot_wait_ms=prev_slot_wait_ms,
                    host_dispatch_ms=host_dispatch_ms,
                    host_submit_ms=host_submit_ms,
                    submit_ts_ms=submit_ts_ms,
                )
                # Commit in-graph seed consumption and optimistic advance only after submit succeeds.
                with self._lock:
                    for state, anchor_tok, tail_tuple in in_graph_seeded:
                        state.mark_seeded(anchor_tok, tail_tuple)
                    for _row_idx, rid, _dp, _req_idx, spec_requested in prepared.row_map:
                        state = self._requests[rid]
                        advance = DSPARK_VERIFY_ROWS if spec_requested else 1
                        state.record_in_flight(advance)
                    self._in_flight_decode[prepared.buffer_slot] = pending
            return pending

    def dispatch_prepared_decode(
        self,
        batch: DecodeBatch,
        prepared: PreparedDecodeSlot | PreparedFusedDSparkSlot | PreparedFallbackSpeculativeSlot,
    ) -> PendingDecode | PendingFusedDSpark | PendingFallbackSpeculative:
        """Bind late-arriving tokens (or fused slot state) and submit non-blocking."""
        if isinstance(prepared, PreparedFusedDSparkSlot):
            return self._dispatch_fused_dspark_decode(batch, prepared)
        if isinstance(prepared, PreparedFallbackSpeculativeSlot):
            self._drain_in_flight_decode()
            if self.extension is not None:
                for rid in batch.request_ids:
                    state = self._requests.get(rid)
                    if state is not None and state.pending_partial_reset is not None:
                        p_len, tail_blocks = state.pending_partial_reset
                        self.extension.reset_partial_pages(state.dp, p_len, tail_blocks)
                        state.pending_partial_reset = None
            result = self.run_speculative_decode(batch)
            # Invalidate device-seeded flag for requests stepped through the host fallback path.
            with self._lock:
                for rid in batch.request_ids:
                    state = self._requests.get(rid)
                    if state is not None:
                        state.invalidate_device_seed()
            return PendingFallbackSpeculative(buffer_slot=prepared.buffer_slot, batch=batch, result=result)

        with profile_span("a3.dispatch_decode", args={"slot": prepared.buffer_slot}):
            t_wait0 = time.perf_counter()
            with self._lock:
                prior = self._in_flight_decode.pop(prepared.buffer_slot, None)
            if prior is not None and prior.handle is not None:
                _wait_ordered_handles(prior.handle, prior.producer_handle)
            t_disp0 = time.perf_counter()
            prev_slot_wait_ms = (t_disp0 - t_wait0) * 1000.0
            if self.extension is not None:
                self.extension.restore(batch)

            bufs = self._decode_host_slots[prepared.buffer_slot]
            use_device_embed = bool(getattr(self, "_decode_device_embed", False))
            engram_ids = None
            engram_active_counts = None
            engram_previous_counts = None
            if getattr(self, "device_engram_forward", False):
                engram_ids = bufs["engram_ids"].view(
                    self.ep_size,
                    2,
                    self.decode_capacity,
                    (V41_A3_DEFAULTS.engram_max_ngram_size - 1) * V41_A3_DEFAULTS.engram_n_heads,
                )
                engram_active_counts = bufs["engram_active_counts"]
                engram_previous_counts = bufs["engram_previous_counts"]
            tokens_by_rid = {
                rid: int(tok)
                for rid, tok in zip(batch.request_ids, batch.token_ids.view(-1).tolist(), strict=True)
            }
            active_groups = [
                (dp, entries) for dp, entries in prepared.dp_token_positions.items() if entries
            ]
            group_metadata: list[tuple[int, list[tuple[str, int, int]], torch.Tensor]] = []
            wave_tokens: list[int] = []
            wave_engram_tokens: list[tuple[int, ...]] = []
            wave_engram_starts: list[int] = []
            wave_engram_requests: list[str] = []
            for dp, entries in active_groups:
                state_bt = torch.full((self.request_slots, 1), -1, dtype=torch.int32)
                for req_idx, (rid, _local_row, pos) in enumerate(entries):
                    state = self._requests[rid]
                    if state.committed != pos or state.dp != dp:
                        raise ValueError(
                            f"A3 Decode position or partition differs for {rid!r}: "
                            f"committed={state.committed} pos={pos} dp={state.dp} expected_dp={dp}"
                        )
                    state_bt[req_idx, 0] = state.state_slot
                    wave_tokens.append(tokens_by_rid[rid])
                    wave_engram_tokens.append((tokens_by_rid[rid],))
                    wave_engram_starts.append(pos)
                    wave_engram_requests.append(rid)
                group_metadata.append((dp, entries, state_bt))

            wave_embedding = (
                self.weights.lookup_rows(torch.tensor(wave_tokens, dtype=torch.int64)).float()
                if (wave_tokens and not use_device_embed)
                else None
            )
            wave_engram = None
            if wave_tokens:
                if getattr(self, "device_engram_forward", False):
                    wave_engram = self._hash_engram_wave(
                        wave_engram_tokens,
                        wave_engram_starts,
                        wave_engram_requests,
                    ).to(torch.int32)
                else:
                    wave_engram = self._lookup_engram_wave(
                        wave_engram_tokens,
                        wave_engram_starts,
                        wave_engram_requests,
                    )

            wave_offset = 0
            for dp, entries, state_bt in group_metadata:
                owner = dp * self.tp_size
                peers = range(owner, owner + self.tp_size)
                count = len(entries)
                group_tokens = wave_tokens[wave_offset : wave_offset + count]
                group_engram = wave_engram[:, wave_offset : wave_offset + count]
                if getattr(self, "device_engram_forward", False):
                    assert engram_ids is not None and engram_active_counts is not None
                    assert engram_previous_counts is not None
                    peer_slice = slice(owner, owner + self.tp_size)
                    engram_previous_counts[peer_slice].copy_(engram_active_counts[peer_slice])
                    engram_ids[peer_slice, :, :count].copy_(group_engram)
                    engram_active_counts[peer_slice] = count
                else:
                    engram_cat = group_engram
                for rank in peers:
                    bufs["state_block_table"][rank].copy_(state_bt)
                    if use_device_embed:
                        bufs["token_ids"][rank, :count].copy_(torch.tensor(group_tokens, dtype=torch.int64))
                        if count < self.decode_capacity:
                            bufs["token_ids"][rank, count:].zero_()
                    else:
                        assert wave_embedding is not None
                        group_embedding = wave_embedding[wave_offset : wave_offset + count]
                        bufs["x_hc"][rank, :count].copy_(
                            group_embedding.unsqueeze(1).expand(-1, V41_A3_DEFAULTS.hc_mult, -1)
                        )
                        if count < self.decode_capacity:
                            bufs["x_hc"][rank, count:].zero_()
                        bufs["pre_mix"][rank].zero_()
                        bufs["pre_mix"][rank, :, 0] = 1.0
                    if not getattr(self, "device_engram_forward", False):
                        bufs["engram_lookup"][rank, :, :count].copy_(engram_cat)
                        if count < self.decode_capacity:
                            bufs["engram_lookup"][rank, :, count:].zero_()
                wave_offset += count

            for dp, entries in prepared.dp_token_positions.items():
                if entries:
                    continue
                if use_device_embed:
                    owner = dp * self.tp_size
                    for rank in range(owner, owner + self.tp_size):
                        bufs["token_ids"][rank].zero_()
                if getattr(self, "device_engram_forward", False):
                    assert engram_active_counts is not None and engram_previous_counts is not None
                    owner = dp * self.tp_size
                    peer_slice = slice(owner, owner + self.tp_size)
                    engram_previous_counts[peer_slice].copy_(engram_active_counts[peer_slice])
                    engram_active_counts[peer_slice] = 0

            _reset_sampling_buffers(bufs)
            allow_device_sampled = bool(batch.allow_device_greedy_sampling)
            if allow_device_sampled:
                params_by_rid = _sampling_params_by_request(batch)
                if params_by_rid:
                    for rid, _dp, pos, owner, slot_idx in prepared.rows:
                        _stage_sampling_row(
                            bufs,
                            owner,
                            slot_idx,
                            request_id=rid,
                            params=params_by_rid.get(rid),
                            position=pos,
                            vocab_size=getattr(self, "vocab_size", V41_A3_DEFAULTS.vocab_size),
                        )

            t_sub0 = time.perf_counter()
            host_dispatch_ms = (t_sub0 - t_disp0) * 1000.0
            timing = getattr(self, "_timing", None)
            submit_ts_ms = timing.now_ms() if timing is not None else 0.0
            io_lock = getattr(self, "_device_io_lock", None)
            with io_lock if io_lock is not None else nullcontext():
                embed_handle = None
                producer_handle = None
                try:
                    if use_device_embed:
                        embed_args = self._input_pack_bound_args[prepared.buffer_slot]
                        embed_handle = self.worker.submit(
                            self.programs["input_pack"].compiled, *embed_args, config=self.run_config
                        )
                    producer_handle = self._run_device_engram("decode", prepared.buffer_slot)
                    dev_args = getattr(self, "_decode_device_logits_bound_args", None)
                    if allow_device_sampled and dev_args and prepared.buffer_slot < len(dev_args):
                        args = dev_args[prepared.buffer_slot]
                    else:
                        args = self._decode_bound_args[prepared.buffer_slot]
                    handle = self.worker.submit(self.programs["decode"].compiled, *args, config=self.run_config)
                except BaseException:
                    try:
                        _wait_ordered_handles(producer_handle, embed_handle)
                    except BaseException:
                        pass
                    raise
                host_submit_ms = (time.perf_counter() - t_sub0) * 1000.0
                for rid, _dp, pos, _owner, _slot_idx in prepared.rows:
                    self.mark_committed(rid, pos + 1)
                pending = PendingDecode(
                    buffer_slot=prepared.buffer_slot,
                    handle=handle,
                    batch=batch,
                    prepared=prepared,
                    allow_device_greedy=bool(batch.allow_device_greedy_sampling),
                    producer_handle=producer_handle,
                    embed_handle=embed_handle,
                    host_prev_slot_wait_ms=prev_slot_wait_ms,
                    host_dispatch_ms=host_dispatch_ms,
                    host_submit_ms=host_submit_ms,
                    submit_ts_ms=submit_ts_ms,
                )
                with self._lock:
                    self._in_flight_decode[prepared.buffer_slot] = pending
            return pending

    def _commit_decoded_engram_state(
        self,
        state: RequestState,
        committed_inputs: list[int],
        start_pos: int,
        *,
        next_anchor_token: int | None = None,
    ) -> None:
        """Commit host Engram history and keep device re-seed tail/anchor synchronized."""
        if committed_inputs:
            tail_update = tuple(reversed(tuple(int(t) for t in committed_inputs[-3:])))
            state.engram_tail = (tail_update + state.engram_tail)[:3]
            self._commit_engram_history(committed_inputs, start_pos, state.request_id)
        if next_anchor_token is not None:
            state.last_anchor_token = int(next_anchor_token)

    def _reclaim_fused_dspark_decode(self, pending: PendingFusedDSpark) -> DecodeResult:
        """Wait for fused DSpark step completion and extract accepted token prefixes."""
        with profile_span("a3.reclaim_fused_dspark", args={"slot": pending.buffer_slot}):
            timing = getattr(self, "_timing", None)
            t_wait0 = time.perf_counter()
            with profile_span("a3.decode_fused.device_wait", args={"slot": pending.buffer_slot}):
                pending.handle.result()
            t_wait_done = time.perf_counter()
            wait_done_ts_ms = timing.now_ms() if timing is not None else 0.0
            with self._lock:
                if self._in_flight_decode.get(pending.buffer_slot) is pending:
                    self._in_flight_decode.pop(pending.buffer_slot, None)

            bufs = self._fused_dspark_host_slots[pending.buffer_slot]
            n_reqs = len(pending.batch.request_ids)
            accepted_by_row: list[list[int]] = [[] for _ in range(n_reqs)]
            draft_counts_by_row: list[int] = [0] * n_reqs
            total_accepted = 0
            total_drafts = 0

            for row_idx, rid, dp, req_idx, spec_requested in pending.prepared.row_map:
                acc_count = int(bufs["accepted_counts"][dp, req_idx].item())
                width = int(bufs["active_widths"][dp, req_idx].item())
                emitted = [int(bufs["accepted_ids"][dp, req_idx, i].item()) for i in range(acc_count)]
                draft_cnt = max(0, width - 1)
                accepted_by_row[row_idx] = emitted
                draft_counts_by_row[row_idx] = draft_cnt
                total_accepted += acc_count
                total_drafts += draft_cnt

                with self._lock:
                    state = self._requests.get(rid)
                    if state is not None and acc_count > 0:
                        prev_anchor = state.last_anchor_token
                        advance = DSPARK_VERIFY_ROWS if spec_requested else 1
                        old_committed = state.complete_in_flight(acc_count, advance)
                        committed_inputs = [prev_anchor, *emitted[:-1]] if prev_anchor is not None else []
                        self._commit_decoded_engram_state(
                            state,
                            committed_inputs,
                            old_committed,
                            next_anchor_token=emitted[-1],
                        )

            self._flush_quarantined_slots(drain_if_needed=False, raise_on_error=False)
            t_done = time.perf_counter()
            if timing is not None:
                timing.record(
                    "decode_fused",
                    slot=pending.buffer_slot,
                    batch_size=n_reqs,
                    draft_tokens_proposed=total_drafts,
                    accepted_tokens=total_accepted,
                    host_prepare_ms=round(pending.prepared.host_prepare_ms, 3),
                    host_prev_slot_wait_ms=round(pending.host_prev_slot_wait_ms, 3),
                    host_dispatch_ms=round(pending.host_dispatch_ms, 3),
                    host_submit_ms=round(pending.host_submit_ms, 3),
                    device_wait_ms=round((t_wait_done - t_wait0) * 1000.0, 3),
                    device_exec_wall_ms=round(max(0.0, wait_done_ts_ms - pending.submit_ts_ms), 3),
                    host_reclaim_post_ms=round((t_done - t_wait_done) * 1000.0, 3),
                    submit_ts_ms=round(pending.submit_ts_ms, 3),
                    wait_done_ts_ms=round(wait_done_ts_ms, 3),
                    reclaim_done_ts_ms=round(timing.now_ms(), 3),
                )
            return DecodeResult(
                hidden_states=None,
                logits=None,
                accepted_token_ids=accepted_by_row,
                num_draft_tokens=draft_counts_by_row,
            )

    def reclaim_prepared_decode(
        self, pending: PendingDecode | PendingFusedDSpark | PendingFallbackSpeculative
    ) -> DecodeResult:
        """Wait for decode completion on output thread and extract tokens or FP32 logits."""
        if isinstance(pending, PendingFusedDSpark):
            return self._reclaim_fused_dspark_decode(pending)
        if isinstance(pending, PendingFallbackSpeculative):
            return pending.result

        with profile_span("a3.reclaim_decode", args={"slot": pending.buffer_slot}):
            timing = getattr(self, "_timing", None)
            t_wait0 = time.perf_counter()
            with profile_span("a3.decode.device_wait", args={"slot": pending.buffer_slot}):
                _wait_ordered_handles(pending.handle, pending.producer_handle, pending.embed_handle)
            t_wait_done = time.perf_counter()
            wait_done_ts_ms = timing.now_ms() if timing is not None else 0.0
            with self._lock:
                if self._in_flight_decode.get(pending.buffer_slot) is pending:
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
            self._flush_quarantined_slots(drain_if_needed=False, raise_on_error=False)
            t_done = time.perf_counter()
            if timing is not None:
                timing.record(
                    "decode_target",
                    slot=pending.buffer_slot,
                    batch_size=len(pending.batch.request_ids),
                    accepted_tokens=len(pending.batch.request_ids),
                    host_prepare_ms=round(pending.prepared.host_prepare_ms, 3),
                    host_prev_slot_wait_ms=round(pending.host_prev_slot_wait_ms, 3),
                    host_dispatch_ms=round(pending.host_dispatch_ms, 3),
                    host_submit_ms=round(pending.host_submit_ms, 3),
                    device_wait_ms=round((t_wait_done - t_wait0) * 1000.0, 3),
                    device_exec_wall_ms=round(max(0.0, wait_done_ts_ms - pending.submit_ts_ms), 3),
                    host_reclaim_post_ms=round((t_done - t_wait_done) * 1000.0, 3),
                    submit_ts_ms=round(pending.submit_ts_ms, 3),
                    wait_done_ts_ms=round(wait_done_ts_ms, 3),
                    reclaim_done_ts_ms=round(timing.now_ms(), 3),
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
                anchor_pos_hint = int(end_len) - 1
                if state.dp != dp:
                    raise ValueError(
                        f"A3 speculative Decode position or partition differs for {rid!r}: "
                        f"committed={state.committed} pos={anchor_pos_hint} dp={state.dp} expected_dp={dp}"
                    )
                # Under async speculative scheduling, batch.seq_lens may carry the
                # scheduler's optimistic upper-bound position from the prior in-flight
                # speculative step; after draining prior steps, state.committed is the
                # exact device position.
                if (
                    getattr(self, "fused_dspark", False)
                    and state.committed <= anchor_pos_hint <= state.committed + 2 * DSPARK_VERIFY_ROWS
                ):
                    anchor_pos = state.committed
                elif state.committed != anchor_pos_hint:
                    raise ValueError(
                        f"A3 speculative Decode position or partition differs for {rid!r}: "
                        f"committed={state.committed} pos={anchor_pos_hint} dp={state.dp} expected_dp={dp}"
                    )
                else:
                    anchor_pos = anchor_pos_hint
                tables = {k: tuple(v) for k, v in raw_tables.items()}
                sp = batch.sampling_params[row_idx] if row_idx < len(batch.sampling_params) else None
                stop_mask = batch.stop_token_masks.get(rid)
                constraint = batch.constraint_states.get(rid)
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
                    "constraint": constraint,
                    "grammar_masks": None,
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

            # Plan grammar masks against proposed drafts and truncate to the valid prefix.
            for items in dp_entries.values():
                for item in items:
                    constraint = item["constraint"]
                    if constraint is None:
                        continue
                    proposed_drafts = list(item["drafts"])
                    valid, rows = constraint.plan_draft_rows(proposed_drafts)
                    if not 0 <= valid <= len(proposed_drafts):
                        raise ValueError("constraint provider returned an invalid draft prefix length")
                    if rows.ndim != 2 or rows.shape[0] != valid + 1:
                        raise ValueError(f"constraint provider returned invalid row masks {rows.shape}")
                    item["drafts"] = proposed_drafts[:valid]
                    item["grammar_masks"] = rows.copy()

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
            engram_ids = None
            engram_active_counts = None
            engram_previous_counts = None
            if getattr(self, "device_engram_forward", False):
                engram_ids = bufs["engram_ids"].view(
                    self.ep_size,
                    2,
                    self.decode_capacity,
                    (V41_A3_DEFAULTS.engram_max_ngram_size - 1) * V41_A3_DEFAULTS.engram_n_heads,
                )
                engram_active_counts = bufs["engram_active_counts"]
                engram_previous_counts = bufs["engram_previous_counts"]
            max_verify_waves = max((len(sw) for sw in dp_subwaves.values()), default=0)

            for wave_idx in range(max_verify_waves):
                wave_layout: list[tuple[int, int, int, int, dict[str, object]]] = []
                staged_groups: list[dict[str, object]] = []
                wave_all_tokens: list[int] = []
                wave_engram_tokens: list[tuple[int, ...]] = []
                wave_engram_starts: list[int] = []
                wave_engram_requests: list[str] = []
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
                        if getattr(self, "device_engram_forward", False):
                            assert engram_active_counts is not None and engram_previous_counts is not None
                            peer_slice = slice(owner, owner + self.tp_size)
                            engram_previous_counts[peer_slice].copy_(engram_active_counts[peer_slice])
                            engram_active_counts[peer_slice] = 0
                        continue

                    all_tokens: list[int] = []
                    positions: list[int] = []
                    owners: list[int] = []
                    query_ends: list[int] = []
                    window_tables: list[tuple[int, ...]] = []
                    c2a_tables: list[tuple[int, ...]] = []
                    c1a_tables: list[tuple[int, ...]] = []
                    engram_tokens: list[tuple[int, ...]] = []
                    engram_starts: list[int] = []
                    engram_requests: list[str] = []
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
                        engram_tokens.append(tuple(verify_tokens))
                        engram_starts.append(anchor_pos)
                        engram_requests.append(rid)
                        tap_base = local_req * DSPARK_DECODE_CONTEXT_ROWS
                        tap_rows[tap_base : tap_base + n_rows] = torch.arange(
                            token_offset, token_offset + n_rows, dtype=torch.int32
                        )
                        wave_layout.append((dp, local_req, token_offset, n_rows, item))

                    engram_offset = len(wave_all_tokens)
                    wave_all_tokens.extend(all_tokens)
                    wave_engram_tokens.extend(engram_tokens)
                    wave_engram_starts.extend(engram_starts)
                    wave_engram_requests.extend(engram_requests)
                    staged_groups.append({
                        "dp": dp,
                        "owner": owner,
                        "peers": peers,
                        "group": group,
                        "all_tokens": all_tokens,
                        "positions": positions,
                        "owners": owners,
                        "query_ends": query_ends,
                        "window_tables": window_tables,
                        "c2a_tables": c2a_tables,
                        "c1a_tables": c1a_tables,
                        "state_bt": state_bt,
                        "c2a_bt": c2a_bt,
                        "c1a_bt": c1a_bt,
                        "tap_rows": tap_rows,
                        "engram_offset": engram_offset,
                    })

                use_device_embed = bool(getattr(self, "_decode_device_embed", False))
                wave_embedding = (
                    self.weights.lookup_rows(torch.tensor(wave_all_tokens, dtype=torch.int64)).float()
                    if (wave_all_tokens and not use_device_embed)
                    else None
                )
                wave_engram = None
                if wave_all_tokens:
                    if getattr(self, "device_engram_forward", False):
                        wave_engram = self._hash_engram_wave(
                            wave_engram_tokens,
                            wave_engram_starts,
                            wave_engram_requests,
                            commit=False,
                        ).to(torch.int32)
                    else:
                        wave_engram = self._lookup_engram_wave(
                            wave_engram_tokens,
                            wave_engram_starts,
                            wave_engram_requests,
                            commit=False,
                        )

                for staged in staged_groups:
                    dp = staged["dp"]
                    owner = staged["owner"]
                    peers = staged["peers"]
                    group = staged["group"]
                    all_tokens = staged["all_tokens"]
                    positions = staged["positions"]
                    owners = staged["owners"]
                    query_ends = staged["query_ends"]
                    window_tables = staged["window_tables"]
                    c2a_tables = staged["c2a_tables"]
                    c1a_tables = staged["c1a_tables"]
                    state_bt = staged["state_bt"]
                    c2a_bt = staged["c2a_bt"]
                    c1a_bt = staged["c1a_bt"]
                    tap_rows = staged["tap_rows"]
                    count = len(all_tokens)
                    engram_offset = staged["engram_offset"]
                    engram_cat = wave_engram[:, engram_offset : engram_offset + count]
                    if getattr(self, "device_engram_forward", False):
                        assert engram_ids is not None and engram_active_counts is not None
                        assert engram_previous_counts is not None
                        peer_slice = slice(owner, owner + self.tp_size)
                        engram_previous_counts[peer_slice].copy_(engram_active_counts[peer_slice])
                        engram_ids[peer_slice, :, :count].copy_(engram_cat)
                        engram_active_counts[peer_slice] = count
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
                        if use_device_embed:
                            bufs["token_ids"][rank, :count].copy_(torch.tensor(all_tokens, dtype=torch.int64))
                            if count < self.decode_capacity:
                                bufs["token_ids"][rank, count:].zero_()
                        else:
                            assert wave_embedding is not None
                            emb = wave_embedding[engram_offset : engram_offset + count]
                            bufs["x_hc"][rank, :count].copy_(
                                emb.unsqueeze(1).expand(-1, V41_A3_DEFAULTS.hc_mult, -1)
                            )
                            if count < self.decode_capacity:
                                bufs["x_hc"][rank, count:].zero_()
                            bufs["pre_mix"][rank].zero_()
                            bufs["pre_mix"][rank, :, 0] = 1.0
                        if not getattr(self, "device_engram_forward", False):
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

                _reset_sampling_buffers(bufs)
                embed_handle = None
                producer_handle = None
                try:
                    if use_device_embed:
                        embed_handle = self.worker.submit(
                            self.programs["input_pack"].compiled,
                            *self._input_pack_bound_args[0],
                            config=self.run_config,
                        )
                    producer_handle = self._run_device_engram("decode", 0)
                    # Execute target verify forward for this sub-wave.
                    args = self._decode_bound_args[0]
                    target_handle = self.worker.submit(
                        self.programs["decode"].compiled, *args, config=self.run_config
                    )
                except BaseException:
                    try:
                        _wait_ordered_handles(producer_handle, embed_handle)
                    except BaseException:
                        pass
                    raise
                _wait_ordered_handles(target_handle, producer_handle, embed_handle)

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
                        grammar_masks=item["grammar_masks"],
                        anchor_pos=anchor_pos,
                    )
                    row_idx = int(item["row_idx"])
                    accepted_by_row[row_idx] = list(acc.emitted_ids)
                    draft_counts_by_row[row_idx] = len(drafts)

                    committed_tokens = [anchor_id, *drafts[: acc.matched_drafts]]
                    next_anchor = int(acc.emitted_ids[-1]) if acc.emitted_ids else None
                    with self._lock:
                        self._commit_decoded_engram_state(
                            state,
                            committed_tokens,
                            anchor_pos,
                            next_anchor_token=next_anchor,
                        )
                    ctx_by_dp.setdefault(dp, []).append(
                        (
                            state.state_slot,
                            local_req * DSPARK_DECODE_CONTEXT_ROWS,
                            list(range(anchor_pos, anchor_pos + acc.committed_rows)),
                        )
                    )
                    self.mark_committed(rid, anchor_pos + acc.committed_rows)
                    with self._lock:
                        state.optimistic_committed = state.committed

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
        first_error: BaseException | None = None

        def _run_cleanup(fn) -> None:
            nonlocal first_error
            try:
                fn()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc

        _run_cleanup(lambda: self._drain_in_flight(release_prefill=True))
        _run_cleanup(lambda: self._flush_quarantined_slots(drain_if_needed=False))
        timing = getattr(self, "_timing", None)
        if timing is not None:
            _run_cleanup(timing.close)
        if getattr(self, "extension", None) is not None:
            _run_cleanup(self.extension.transfer.close)
        engram_domain = getattr(self, "_engram_domain", None)
        if engram_domain is not None:
            try:
                _run_cleanup(engram_domain.release)
            finally:
                self._engram_domain = None
        worker = getattr(self, "worker", None)
        if worker is not None:
            _run_cleanup(worker.close)
        if first_error is not None:
            raise first_error
