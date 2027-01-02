# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-side DSpark state and workspace contracts for DeepSeek V4.1.

The lib owns the device programs and their stage order.  This module owns only
the bounded serving resources needed to call those programs.  It intentionally
does not load or invent draft weights: a production provider must supply a
verified payload builder for the selected lib revision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import torch

from .dspark_runtime import (
    DSPARK_ROWS_PER_REQUEST,
    DSPARK_SPECULATIVE_TOKENS,
    SUPPORTED_DRAFT_WIDTHS,
    DSparkDecodeDispatch,
    DSparkLoweredInputs,
    draft_width,
)
from .topology import MAX_SUPPORTED_REQUESTS_PER_DP, SAMPLING_EPS


DSPARK_MAX_BATCH_PER_DP = 16
DSPARK_MAIN_HIDDEN_SIZE = 15360
DSPARK_HIDDEN_SIZE = 5120
DSPARK_HC_MULT = 4
DSPARK_WINDOW = 128
# The drafter's RoPE ABI is qk_rope_head_dim // 2 (64 // 2), not the
# compressed-attention RoPE width used by the target backbone.
DSPARK_ROPE_HALF = 32
DSPARK_DRAFT_LAYERS = 3
DSPARK_DRAFT_PAGES_PER_SLOT = 3
DSPARK_DRAFT_WINDOW = "draft_window_cache"
DSPARK_SAMPLED_STRIDE = 8
DSPARK_ENGRAM_HISTORY = 3
DSPARK_COMPACT_TOPK = 1024
DSPARK_COMPACT_POOL_SLOTS = 65

# Public K=3 compatibility defaults. Active graph dimensions live on DSparkResourceLayout.
DSPARK_PADDED_ROWS = 64
DSPARK_TARGET_ROWS = DSPARK_MAX_BATCH_PER_DP * DSPARK_ROWS_PER_REQUEST
DSPARK_COMPACT_POOL_ROWS = DSPARK_COMPACT_POOL_SLOTS * DSPARK_SPECULATIVE_TOKENS

_REJECTION_STATE_META_WIDTH = 16

_STATE_VALID = 0
_STATE_GENERATION = 1
_STATE_ANCHOR = 2
_STATE_COMMITTED = 3
_STATE_DRAFT_COUNT = 4
_STATE_LIMIT = 5
_STATE_ENGRAM_HISTORY_START = 6
_STATE_ENGRAM_HISTORY_WIDTH = DSPARK_ENGRAM_HISTORY
_STATE_HEADER_WIDTH = _STATE_ENGRAM_HISTORY_START + _STATE_ENGRAM_HISTORY_WIDTH
_DECODE_PIPELINE_SLOTS = 2
_DSPARK_PER_STEP_WORKSPACE_KEYS = (
    "active_widths",
    "accepted_ids",
    "accepted_counts",
    "last_sampled",
    "state_block_table",
    "attention_num_tokens",
    "moe_num_tokens",
    "sampling_temperatures",
    "sampling_top_ps",
    "sampling_seeds",
    "sampling_positions",
    "engram_history",
)

# Non-workspace arguments consumed by the proposal-first DSpark decode entry.
_DRAFT_MODEL_KEYS = frozenset({
    "embedding_weight", "main_proj_weight", "main_proj_scale", "main_norm_weight",
    "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight",
    "wqkv", "wkv", "wkv_scale", "kv_norm_weight", "attn_sink", "wo_a", "wo_a_scale",
    "wo_b", "wo_b_scale", "window_cache",
    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm_weight",
    "gate_weight", "correction_bias", "routed_w1", "routed_w1_scale",
    "routed_w2", "routed_w2_scale", "routed_w3", "routed_w3_scale",
    "shared_w1", "shared_w1_scale", "shared_w2",
    "shared_w2_scale", "shared_w3", "shared_w3_scale",
})
_MARKOV_MODEL_KEYS = frozenset({
    "final_norm_weight", "lm_head_weight", "markov_w1", "markov_w2", "confidence_weight",
})
_CACHE_TABLE_KEYS = frozenset({"target_window", "target_c2a", "target_c1a", "draft"})
_ROPE_TABLE_KEYS = frozenset({"draft_rope_table"})
_TARGET_DYNAMIC_KEYS = frozenset({
    "embedding_weight", "x_hc", "pre_mix", "dspark_target_hidden", "position_ids",
    "token_to_req_indices", "window_slots", "window_indices", "c2a_compressed_slots",
    "c1a_compressed_slots", "query_start_loc", "engram_ids",
})
# Fields that _dspark_decode_arguments always reads from lowered.target_model.
_TARGET_REQUIRED_KEYS = frozenset({
    "embedding_weight", "attention_num_tokens", "moe_num_tokens",
})


def _missing(message: str) -> NotImplementedError:
    """Construct the runner's public missing-composite exception lazily."""
    # Importing npu_runner at module import time would create a cycle: the
    # runner imports this module when production bindings are assembled.
    from .npu_runner import MissingCompositeInterface

    return MissingCompositeInterface(message)


@dataclass(frozen=True)
class DSparkResourceLayout:
    """Fixed dimensions shared by the V4.1 DSpark proposal-first host ABI."""

    dp_size: int
    max_seq_len: int
    hidden_size: int = DSPARK_HIDDEN_SIZE
    main_hidden_size: int = DSPARK_MAIN_HIDDEN_SIZE
    vocab_size: int = 0
    engram_history: int = DSPARK_ENGRAM_HISTORY
    draft_tokens: int = field(default_factory=draft_width)
    max_batch_per_dp: int = DSPARK_MAX_BATCH_PER_DP
    max_state_slots: int | None = None

    def __post_init__(self) -> None:
        if type(self.draft_tokens) is not int or self.draft_tokens not in SUPPORTED_DRAFT_WIDTHS:
            raise ValueError("DSpark draft_tokens must be an integer from 1 to 7")
        if self.dp_size not in (4, 8):
            raise ValueError("V4.1 DSpark resources require DP/EP size 4 or 8")
        if type(self.max_seq_len) is not int or self.max_seq_len <= 0:
            raise ValueError("DSpark max_seq_len must be a positive integer")
        if self.hidden_size != DSPARK_HIDDEN_SIZE:
            raise ValueError("V4.1 DSpark drafter hidden size must be 5120")
        if self.main_hidden_size != DSPARK_MAIN_HIDDEN_SIZE:
            raise ValueError("V4.1 DSpark target hidden size must be 15360")
        if type(self.vocab_size) is not int or self.vocab_size <= 0:
            raise ValueError("DSpark vocab_size must be a positive integer")
        if type(self.engram_history) is not int or self.engram_history != DSPARK_ENGRAM_HISTORY:
            raise ValueError(f"DSpark engram_history must be {DSPARK_ENGRAM_HISTORY}")
        if (type(self.max_batch_per_dp) is not int
                or not 1 <= self.max_batch_per_dp <= MAX_SUPPORTED_REQUESTS_PER_DP):
            raise ValueError(
                f"DSpark max_batch_per_dp must be in [1, {MAX_SUPPORTED_REQUESTS_PER_DP}], "
                f"got {self.max_batch_per_dp}"
            )
        if self.max_state_slots is not None and (
            type(self.max_state_slots) is not int
            or not self.max_batch_per_dp <= self.max_state_slots <= MAX_SUPPORTED_REQUESTS_PER_DP
        ):
            raise ValueError(
                "DSpark max_state_slots must be in "
                f"[{self.max_batch_per_dp}, {MAX_SUPPORTED_REQUESTS_PER_DP}], "
                f"got {self.max_state_slots}"
            )

    @property
    def state_slots(self) -> int:
        return self.max_batch_per_dp if self.max_state_slots is None else self.max_state_slots

    @property
    def target_rows(self) -> int:
        return self.max_batch_per_dp * (self.draft_tokens + 1)

    @property
    def padded_rows(self) -> int:
        return (self.target_rows + 15) // 16 * 16

    @property
    def compact_pool_slots(self) -> int:
        return max(DSPARK_COMPACT_POOL_SLOTS, self.max_batch_per_dp + 1)

    @property
    def compact_pool_rows(self) -> int:
        return self.compact_pool_slots * self.draft_tokens

    @property
    def state_shapes(self) -> Mapping[str, tuple[int, ...]]:
        batch = self.max_batch_per_dp
        slots = self.state_slots
        pool_rows = self.compact_pool_rows
        return {
            "slot_ids": (self.dp_size, batch),
            "generations": (self.dp_size, batch),
            "state_tokens": (self.dp_size, slots, self.draft_tokens + 1),
            "state_meta": (self.dp_size, slots, self.state_meta_width),
            "mtp_token_ids_pool": (self.dp_size, pool_rows),
            "mtp_confidence_pool": (self.dp_size, pool_rows),
            "mtp_logprobs_index_pool": (self.dp_size, pool_rows, DSPARK_COMPACT_TOPK),
            "mtp_logprobs_pool": (self.dp_size, pool_rows, DSPARK_COMPACT_TOPK),
        }

    @property
    def state_meta_width(self) -> int:
        """Width of the compact rejection state header."""
        return _REJECTION_STATE_META_WIDTH

    @property
    def state_dtypes(self) -> Mapping[str, torch.dtype]:
        return {
            "slot_ids": torch.int32,
            "generations": torch.int32,
            "state_tokens": torch.int64,
            "state_meta": torch.int32,
            "mtp_token_ids_pool": torch.int32,
            "mtp_confidence_pool": torch.float32,
            "mtp_logprobs_index_pool": torch.int32,
            "mtp_logprobs_pool": torch.float32,
        }

    @property
    def decode_shapes(self) -> Mapping[str, tuple[int, ...]]:
        world = self.dp_size
        batch = self.max_batch_per_dp
        rows = self.draft_tokens + 1
        target_rows = self.target_rows
        padded_rows = self.padded_rows
        return {
            "active_widths": (world, batch),
            "x_hc": (world, padded_rows, DSPARK_HC_MULT, self.hidden_size),
            "pre_mix": (world, padded_rows, DSPARK_HC_MULT),
            "position_ids": (world, padded_rows),
            "request_ids": (world, padded_rows),
            "window_slots": (world, padded_rows),
            "window_indices": (world, padded_rows, DSPARK_WINDOW),
            "c2a_slots": (world, padded_rows),
            "c1a_slots": (world, padded_rows),
            "query_starts": (world, batch + 1),
            "engram_history": (world, batch, self.engram_history),
            "state_block_table": (world, batch, 1),
            "attention_num_tokens": (world,),
            "moe_num_tokens": (world,),
            "sampling_temperatures": (world, batch),
            "sampling_top_ps": (world, batch),
            "sampling_seeds": (world, batch),
            "sampling_positions": (world, target_rows),
            "target_hidden_padded": (world, padded_rows, self.main_hidden_size),
            "target_sampled_ids": (world, target_rows, DSPARK_SAMPLED_STRIDE),
            "accepted_ids": (world, batch, rows),
            "accepted_counts": (world, batch),
            "num_sampled": (world, batch),
            "last_sampled": (world, batch),
            "anchor_ids": (world, batch),
            "first_query_positions": (world, batch),
            "context_slots": (world, DSPARK_DRAFT_LAYERS, target_rows),
            "context_rope_cos": (world, target_rows, DSPARK_ROPE_HALF),
            "context_rope_sin": (world, target_rows, DSPARK_ROPE_HALF),
            "query_rope_cos": (world, batch * self.draft_tokens, DSPARK_ROPE_HALF),
            "query_rope_sin": (world, batch * self.draft_tokens, DSPARK_ROPE_HALF),
            "draft_head_hidden": (world, batch, self.draft_tokens, self.hidden_size),
            "draft_ids": (world, batch, self.draft_tokens),
            "confidences": (world, batch, self.draft_tokens),
            "committed": (world, batch),
        }

    @property
    def decode_dtypes(self) -> Mapping[str, torch.dtype]:
        result = {name: torch.int32 for name in (
            "active_widths", "position_ids", "request_ids",
            "window_indices", "query_starts", "engram_history", "accepted_ids", "accepted_counts",
            "num_sampled", "first_query_positions",
            "draft_ids", "committed", "target_sampled_ids", "state_block_table",
            "attention_num_tokens", "moe_num_tokens",
            "sampling_positions",
        )}
        result.update({name: torch.int64 for name in (
            "window_slots", "c2a_slots", "c1a_slots", "context_slots",
            "last_sampled", "anchor_ids", "sampling_seeds",
        )})
        result.update({name: torch.float32 for name in (
            "pre_mix", "context_rope_cos", "context_rope_sin",
            "query_rope_cos", "query_rope_sin", "confidences",
            "sampling_temperatures", "sampling_top_ps",
        )})
        result.update({name: torch.bfloat16 for name in ("x_hc", "target_hidden_padded", "draft_head_hidden")})
        expected = set(self.decode_shapes)
        if set(result) != expected:
            raise AssertionError(f"internal DSpark dtype table mismatch: {sorted(expected ^ set(result))}")
        return result


@dataclass
class DSparkDecodeSlotBuffers:
    """One ping-pong Host I/O buffer slot for async DSpark decode pipelining."""

    slot_ids: torch.Tensor
    generations: torch.Tensor
    workspace: dict[str, torch.Tensor]
    cache_tables: dict[str, torch.Tensor]
    init_slot_mask: torch.Tensor
    init_state_tokens: torch.Tensor
    init_state_meta: torch.Tensor

    def host_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.slot_ids,
            self.generations,
            self.init_slot_mask,
            self.init_state_tokens,
            self.init_state_meta,
            *self.workspace.values(),
            *self.cache_tables.values(),
        )


@dataclass
class DSparkHostResources:
    """Shared host tensors retained until the worker and provider are closed."""

    layout: DSparkResourceLayout
    state: "DSparkHostState"
    decode_workspace: dict[str, torch.Tensor]
    cache_tables: dict[str, torch.Tensor]
    rope_tables: dict[str, torch.Tensor]
    decode_slots: tuple[DSparkDecodeSlotBuffers, ...] = ()

    def __post_init__(self) -> None:
        if not self.decode_slots:
            slot_workspace = dict(self.decode_workspace)
            for name in _DSPARK_PER_STEP_WORKSPACE_KEYS:
                if name in slot_workspace:
                    slot_workspace[name] = slot_workspace[name].clone().share_memory_()
            slot0 = DSparkDecodeSlotBuffers(
                slot_ids=self.state.slot_ids.clone().share_memory_(),
                generations=self.state.generations.clone().share_memory_(),
                workspace=slot_workspace,
                cache_tables={
                    key: value.clone().share_memory_()
                    for key, value in self.cache_tables.items()
                },
                init_slot_mask=_shared(
                    (self.layout.dp_size, self.layout.state_slots), self.layout.state_dtypes["slot_ids"],
                ),
                init_state_tokens=_shared(
                    self.layout.state_shapes["state_tokens"], self.layout.state_dtypes["state_tokens"],
                ),
                init_state_meta=_shared(
                    self.layout.state_shapes["state_meta"], self.layout.state_dtypes["state_meta"],
                ),
            )
            self.decode_slots = (slot0,)

    @property
    def workspace(self) -> Mapping[str, torch.Tensor]:
        return self.decode_workspace

    def decode_slot(self, buffer_slot: int = 0) -> DSparkDecodeSlotBuffers:
        if type(buffer_slot) is not int or not 0 <= buffer_slot < len(self.decode_slots):
            raise ValueError(
                f"DSpark decode buffer_slot {buffer_slot!r} is outside [0, {len(self.decode_slots)})"
            )
        return self.decode_slots[buffer_slot]

    def inherited_host_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return all unique shared Host tensors that must be inherited before fork."""
        seen: set[int] = set()
        tensors: list[torch.Tensor] = []
        for tensor in (
            *self.state.values(),
            *self.decode_workspace.values(),
            *self.cache_tables.values(),
            *self.rope_tables.values(),
            *(t for slot in self.decode_slots for t in slot.host_tensors()),
        ):
            tid = id(tensor)
            if tid not in seen:
                seen.add(tid)
                tensors.append(tensor)
        return tuple(tensors)

    def for_phase(self, phase: str) -> dict[str, torch.Tensor]:
        if phase == "decode":
            return self.decode_workspace
        raise ValueError("DSpark proposal-first resources only support 'decode'")


@dataclass
class DSparkHostState:
    """Host-backed object with the attribute ABI used by lib DSparkState."""

    slot_ids: torch.Tensor
    generations: torch.Tensor
    tokens: torch.Tensor
    meta: torch.Tensor
    mtp_token_ids_pool: torch.Tensor
    mtp_confidence_pool: torch.Tensor
    mtp_logprobs_index_pool: torch.Tensor
    mtp_logprobs_pool: torch.Tensor

    def __getitem__(self, name: str) -> torch.Tensor:
        name = {"state_tokens": "tokens", "state_meta": "meta"}.get(name, name)
        try:
            return getattr(self, name)
        except AttributeError as exc:
            raise KeyError(name) from exc

    def values(self):
        return (
            self.slot_ids, self.generations, self.tokens, self.meta,
            self.mtp_token_ids_pool, self.mtp_confidence_pool,
            self.mtp_logprobs_index_pool, self.mtp_logprobs_pool,
        )

    def bind_request(self, rank: int, row: int, *, slot: int, generation: int) -> None:
        """Bind one batch row to its persistent local state slot."""
        if any(type(value) is not int for value in (rank, row, slot, generation)):
            raise TypeError("DSpark state indices and generation must be integers")
        if not 0 <= rank < self.slot_ids.shape[0]:
            raise ValueError("DSpark state rank is outside the EP topology")
        if not 0 <= row < self.slot_ids.shape[1]:
            raise ValueError("DSpark state request row is outside the batch capacity")
        if not 0 <= slot < self.meta.shape[1] or generation < 0:
            raise ValueError("DSpark state slot or generation is invalid")
        self.slot_ids[rank, row] = slot
        self.generations[rank, row] = generation

    def reset_slot(self, rank: int, slot: int, *, generation: int) -> None:
        """Invalidate a persistent slot and publish its next generation."""
        if any(type(value) is not int for value in (rank, slot, generation)):
            raise TypeError("DSpark state reset values must be integers")
        if not 0 <= rank < self.meta.shape[0]:
            raise ValueError("DSpark state rank is outside the EP topology")
        if not 0 <= slot < self.meta.shape[1] or generation < 0:
            raise ValueError("DSpark state slot or generation is invalid")
        self.tokens[rank, slot].zero_()
        self.meta[rank, slot, :_STATE_HEADER_WIDTH].zero_()
        self.meta[
            rank, slot,
            _STATE_ENGRAM_HISTORY_START : _STATE_ENGRAM_HISTORY_START + _STATE_ENGRAM_HISTORY_WIDTH,
        ].fill_(-1)
        self.meta[rank, slot, _STATE_GENERATION] = generation

    def initialize_slot(
        self,
        rank: int,
        slot: int,
        *,
        generation: int,
        prompt_length: int,
        anchor_token: int,
        position_limit: int,
        engram_history: tuple[int, ...] | list[int] | None = None,
    ) -> None:
        """Publish a completed prefill anchor directly for proposal-first decode."""
        if any(type(value) is not int for value in (
            rank, slot, generation, prompt_length, anchor_token, position_limit,
        )):
            raise TypeError("DSpark state initialization values must be integers")
        if not 0 <= rank < self.meta.shape[0]:
            raise ValueError("DSpark state rank is outside the EP topology")
        if not 0 <= slot < self.meta.shape[1] or generation < 0:
            raise ValueError("DSpark state slot or generation is invalid")
        if prompt_length <= 0 or prompt_length > position_limit or anchor_token < 0:
            raise ValueError("DSpark prefill anchor or position limit is invalid")
        if int(self.meta[rank, slot, _STATE_VALID]) != 0:
            raise ValueError("DSpark prefill state slot is already active")
        if engram_history is None:
            history = (-1,) * _STATE_ENGRAM_HISTORY_WIDTH
        else:
            history = tuple(int(value) for value in engram_history)
            if len(history) != _STATE_ENGRAM_HISTORY_WIDTH:
                raise ValueError(
                    f"DSpark engram_history must contain {_STATE_ENGRAM_HISTORY_WIDTH} entries"
                )
        self.tokens[rank, slot].zero_()
        self.tokens[rank, slot, 0] = anchor_token
        self.meta[rank, slot, :_STATE_HEADER_WIDTH].zero_()
        self.meta[rank, slot, _STATE_VALID] = 1
        self.meta[rank, slot, _STATE_GENERATION] = generation
        self.meta[rank, slot, _STATE_ANCHOR] = prompt_length
        self.meta[rank, slot, _STATE_COMMITTED] = prompt_length
        self.meta[rank, slot, _STATE_DRAFT_COUNT] = 0
        self.meta[rank, slot, _STATE_LIMIT] = position_limit
        for offset, token in enumerate(history):
            self.meta[rank, slot, _STATE_ENGRAM_HISTORY_START + offset] = token


def _shared(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    value = torch.empty(shape, dtype=dtype).share_memory_()
    value.zero_()
    return value


def allocate_dspark_host_resources(
    layout: DSparkResourceLayout,
    *,
    pipeline_slots: int = _DECODE_PIPELINE_SLOTS,
) -> DSparkHostResources:
    """Allocate only bounded, zeroed host state/workspace buffers.

    Weight tensors, device handles and cache page contents deliberately do not
    belong here.  A provider must bind those from a verified checkpoint/runtime
    contract before returning a dispatch.
    """
    if type(pipeline_slots) is not int or pipeline_slots < 1:
        raise ValueError("DSpark pipeline_slots must be a positive integer")
    mtp_token_ids_pool = _shared(
        layout.state_shapes["mtp_token_ids_pool"], layout.state_dtypes["mtp_token_ids_pool"],
    )
    mtp_token_ids_pool.fill_(layout.vocab_size - 1)
    mtp_confidence_pool = _shared(
        layout.state_shapes["mtp_confidence_pool"], layout.state_dtypes["mtp_confidence_pool"],
    )
    mtp_confidence_pool.fill_(1.0)
    mtp_logprobs_index_pool = _shared(
        layout.state_shapes["mtp_logprobs_index_pool"],
        layout.state_dtypes["mtp_logprobs_index_pool"],
    )
    mtp_logprobs_index_pool.copy_(
        torch.arange(DSPARK_COMPACT_TOPK, dtype=torch.int32).view(1, 1, -1).expand_as(
            mtp_logprobs_index_pool
        )
    )
    mtp_logprobs_index_pool[:, :, 0] = layout.vocab_size - 1
    mtp_logprobs_pool = _shared(
        layout.state_shapes["mtp_logprobs_pool"], layout.state_dtypes["mtp_logprobs_pool"],
    )
    mtp_logprobs_pool.fill_(float("-inf"))
    mtp_logprobs_pool[:, :, 0] = 0.0
    state = DSparkHostState(
        slot_ids=_shared(layout.state_shapes["slot_ids"], layout.state_dtypes["slot_ids"]),
        generations=_shared(layout.state_shapes["generations"], layout.state_dtypes["generations"]),
        tokens=_shared(layout.state_shapes["state_tokens"], layout.state_dtypes["state_tokens"]),
        meta=_shared(layout.state_shapes["state_meta"], layout.state_dtypes["state_meta"]),
        mtp_token_ids_pool=mtp_token_ids_pool,
        mtp_confidence_pool=mtp_confidence_pool,
        mtp_logprobs_index_pool=mtp_logprobs_index_pool,
        mtp_logprobs_pool=mtp_logprobs_pool,
    )
    state.slot_ids.fill_(-1)
    state.meta.zero_()
    state.meta[
        :, :,
        _STATE_ENGRAM_HISTORY_START : _STATE_ENGRAM_HISTORY_START + _STATE_ENGRAM_HISTORY_WIDTH,
    ].fill_(-1)
    state.tokens.zero_()
    decode = {name: _shared(shape, layout.decode_dtypes[name]) for name, shape in layout.decode_shapes.items()}
    for name in ("position_ids", "request_ids", "window_slots", "window_indices",
                 "c2a_slots", "c1a_slots", "engram_history"):
        decode[name].fill_(-1)
    decode["sampling_temperatures"].fill_(SAMPLING_EPS)
    decode["sampling_top_ps"].fill_(1.0)
    table_pages = (layout.max_seq_len + DSPARK_WINDOW - 1) // DSPARK_WINDOW

    def _alloc_cache_tables() -> dict[str, torch.Tensor]:
        batch = layout.max_batch_per_dp
        tables = {
            "target_window": _shared(
                (layout.dp_size, batch, min(3, table_pages)), torch.int32),
            "target_c2a": _shared(
                (layout.dp_size, batch, table_pages), torch.int32),
            "target_c1a": _shared(
                (layout.dp_size, batch, table_pages), torch.int32),
            "draft": _shared(
                (layout.dp_size, DSPARK_DRAFT_LAYERS, batch, DSPARK_DRAFT_PAGES_PER_SLOT),
                torch.int32),
        }
        for value in tables.values():
            value.fill_(-1)
        return tables

    cache_tables = _alloc_cache_tables()
    decode_slots: list[DSparkDecodeSlotBuffers] = []
    for _slot_index in range(pipeline_slots):
        slot_ids = _shared(layout.state_shapes["slot_ids"], layout.state_dtypes["slot_ids"])
        slot_ids.fill_(-1)
        generations = _shared(layout.state_shapes["generations"], layout.state_dtypes["generations"])
        slot_workspace = dict(decode)
        for name in _DSPARK_PER_STEP_WORKSPACE_KEYS:
            if name in layout.decode_shapes:
                tensor = _shared(layout.decode_shapes[name], layout.decode_dtypes[name])
                if name in ("state_block_table", "engram_history"):
                    tensor.fill_(-1)
                elif name == "sampling_temperatures":
                    tensor.fill_(SAMPLING_EPS)
                elif name == "sampling_top_ps":
                    tensor.fill_(1.0)
                slot_workspace[name] = tensor
        decode_slots.append(DSparkDecodeSlotBuffers(
            slot_ids=slot_ids,
            generations=generations,
            workspace=slot_workspace,
            cache_tables=_alloc_cache_tables(),
            init_slot_mask=_shared(
                (layout.dp_size, layout.state_slots), layout.state_dtypes["slot_ids"],
            ),
            init_state_tokens=_shared(
                layout.state_shapes["state_tokens"], layout.state_dtypes["state_tokens"],
            ),
            init_state_meta=_shared(
                layout.state_shapes["state_meta"], layout.state_dtypes["state_meta"],
            ),
        ))
    # Geometry uses the same full precision RoPE convention as the target
    # metadata resources.  The provider fills this from decode_host's table.
    rope_tables = {
        "draft_rope_table": _shared(
            (layout.dp_size, layout.max_seq_len, 2 * DSPARK_ROPE_HALF), torch.float32),
    }
    return DSparkHostResources(
        layout, state, decode, cache_tables, rope_tables,
        decode_slots=tuple(decode_slots),
    )


def validate_resource_mapping(resources: DSparkHostResources, phase: str = "decode") -> None:
    """Check shape/dtype/shared-memory invariants before any lib dispatch."""
    if phase != "decode":
        raise ValueError("DSpark proposal-first resources only support 'decode'")
    layout = resources.layout
    for group, shapes, dtypes in (
        ("state", layout.state_shapes, layout.state_dtypes),
        ("workspace", layout.decode_shapes, layout.decode_dtypes),
    ):
        values = ({
            "slot_ids": resources.state.slot_ids,
            "generations": resources.state.generations,
            "state_tokens": resources.state.tokens,
            "state_meta": resources.state.meta,
            "mtp_token_ids_pool": resources.state.mtp_token_ids_pool,
            "mtp_confidence_pool": resources.state.mtp_confidence_pool,
            "mtp_logprobs_index_pool": resources.state.mtp_logprobs_index_pool,
            "mtp_logprobs_pool": resources.state.mtp_logprobs_pool,
        } if group == "state" else resources.decode_workspace)
        for name, shape in shapes.items():
            value = values.get(name)
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != dtypes[name] or value.device.type != "cpu"
                    or not value.is_shared() or not value.is_contiguous()):
                raise ValueError(f"DSpark {group} tensor {name!r} violates ABI shape/dtype/shared contract")


def _owns_state(state: DSparkHostState, resources: DSparkHostResources) -> bool:
    if state is resources.state:
        return True
    base = resources.state
    if (state.tokens is not base.tokens
            or state.meta is not base.meta
            or state.mtp_token_ids_pool is not base.mtp_token_ids_pool
            or state.mtp_confidence_pool is not base.mtp_confidence_pool
            or state.mtp_logprobs_index_pool is not base.mtp_logprobs_index_pool
            or state.mtp_logprobs_pool is not base.mtp_logprobs_pool):
        return False
    return any(
        state.slot_ids is slot.slot_ids and state.generations is slot.generations
        for slot in resources.decode_slots
    )


def _owns_workspace(workspace: Mapping[str, torch.Tensor], resources: DSparkHostResources) -> bool:
    if workspace is resources.decode_workspace:
        return True
    return any(workspace is slot.workspace for slot in resources.decode_slots)


def _validate_complete_lowered(lowered: DSparkLoweredInputs, resources: DSparkHostResources) -> None:
    lowered.validate(phase="decode")
    if not _owns_state(lowered.state, resources):
        raise ValueError("DSpark lowered state must be owned by the resident resource allocator")
    if not _owns_workspace(lowered.workspace, resources):
        raise ValueError("DSpark lowered workspace must be owned by the resident resource allocator")
    required = ("target_model", "draft_model", "markov_model", "cache_tables", "rope_tables")
    missing = [name for name in required if not getattr(lowered, name)]
    if missing:
        raise _missing("V4.1 DSpark payload is missing: " + ", ".join(missing))
    for name, keys, mapping in (
        ("draft_model", _DRAFT_MODEL_KEYS, lowered.draft_model),
        ("markov_model", _MARKOV_MODEL_KEYS, lowered.markov_model),
        ("cache_tables", _CACHE_TABLE_KEYS, lowered.cache_tables),
        ("rope_tables", _ROPE_TABLE_KEYS, lowered.rope_tables),
    ):
        absent = sorted(keys - set(mapping))
        if absent:
            raise _missing(f"V4.1 DSpark {name} is missing ABI fields: {', '.join(absent)}")
    absent = sorted({"embedding_weight", "final_norm_weight", "lm_head_weight"}
                    - set(lowered.target_model))
    if absent:
        raise _missing("V4.1 DSpark target_model is missing ABI fields: " + ", ".join(absent))


class V41DSparkLoweringProvider:
    """Validate complete decode payloads supplied by a real serving binder.

    ``payload_builder`` is intentionally mandatory for production use.  It is
    where checkpoint-backed draft/Markov weights, cache page tables and the
    device-side Engram hash tables are bound.  This class owns the resource
    lifetime and rejects a partial or synthetic payload before the lib
    orchestrator runs.
    """

    def __init__(
        self,
        resources: DSparkHostResources,
        *,
        payload_builder: Callable[..., DSparkLoweredInputs] | None = None,
        state_resolver: Callable[[str], tuple[int, int]] | None = None,
        target_param_names: Sequence[str] = (),
        decode_param_names: Sequence[str] = (),
    ) -> None:
        if not isinstance(resources, DSparkHostResources):
            raise TypeError("DSpark provider requires DSparkHostResources")
        validate_resource_mapping(resources, "decode")
        self.resources = resources
        self.payload_builder = payload_builder
        self.state_resolver = state_resolver
        self._target_param_names = frozenset(target_param_names)
        self._decode_param_names = frozenset(decode_param_names)

    def _build(self, *, model: Any, batch: Any, **extra: Any) -> DSparkLoweredInputs:
        if self.payload_builder is None:
            raise _missing(
                "V4.1 DSpark decode lowering requires a checkpoint-backed payload builder; "
                "draft/Markov weights and cache bindings are not available"
            )
        value = self.payload_builder(
            model=model, batch=batch, phase="decode", resources=self.resources, **extra,
        )
        if not isinstance(value, DSparkLoweredInputs):
            raise TypeError("DSpark payload builder must return DSparkLoweredInputs")
        _validate_complete_lowered(value, self.resources)
        self._validate_compiled_abis(value)
        return value

    def _validate_compiled_abis(self, lowered: DSparkLoweredInputs) -> None:
        """Cross-check payload mappings against the compiled lib parameter lists."""
        required_target = (self._target_param_names - _TARGET_DYNAMIC_KEYS) | _TARGET_REQUIRED_KEYS
        absent_target = sorted(required_target - set(lowered.target_model))
        if absent_target:
            raise _missing(
                f"V4.1 DSpark target_model is missing compiled ABI fields: {', '.join(absent_target)}"
            )
        if not self._decode_param_names:
            return
        supplied = (
            set(lowered.workspace)
            | set(lowered.target_model)
            | {"slot_ids", "generations", "state_tokens", "state_meta",
               "init_slot_mask", "init_state_tokens", "init_state_meta",
               "mtp_token_ids_pool", "mtp_confidence_pool",
               "mtp_logprobs_index_pool", "mtp_logprobs_pool",
               "target_embedding_weight", "target_window_table",
               "target_c2a_table", "target_c1a_table",
               "c2a_index_block_table", "c1a_index_block_table",
               "draft_table", "draft_rope_table"}
            | {"draft_" + name for name in lowered.draft_model}
            | {"markov_" + name for name in lowered.markov_model}
        )
        absent_decode = sorted(self._decode_param_names - supplied)
        if absent_decode:
            raise _missing(
                f"V4.1 DSpark decode payload is missing compiled ABI fields: {', '.join(absent_decode)}"
            )

    def _resolve_state(self, request_id: str, rank_hint: int) -> tuple[int, int, int]:
        """Resolve ``(rank, slot, generation)`` with a legacy two-field hook."""
        if self.state_resolver is None:
            raise _missing("V4.1 DSpark lowering requires a request state resolver")
        value = tuple(self.state_resolver(request_id))
        if len(value) == 2:
            slot, generation = value
            rank = rank_hint
        elif len(value) == 3:
            rank, slot, generation = value
            if int(rank) != rank_hint:
                raise ValueError("DSpark state resolver rank disagrees with the cache partition")
        else:
            raise ValueError("DSpark state resolver must return (slot, generation) or (rank, slot, generation)")
        rank, slot, generation = int(rank), int(slot), int(generation)
        if not 0 <= rank < self.resources.layout.dp_size:
            raise ValueError("DSpark state rank is outside the selected DP topology")
        if not 0 <= slot < self.resources.layout.max_batch_per_dp or generation < 0:
            raise ValueError("DSpark state slot or generation is invalid")
        return rank, slot, generation

    def lower_decode(self, *, model: Any, batch: Any) -> DSparkDecodeDispatch:
        request_ids = tuple(getattr(batch, "request_ids", ()))
        if not request_ids:
            raise ValueError("DSpark decode batch must contain request IDs")
        partitions = tuple(getattr(batch, "cache_partitions", ()))
        if len(partitions) != len(request_ids):
            raise ValueError("DSpark decode cache partitions must match request order")
        self.resources.state.slot_ids.fill_(-1)
        self.resources.state.generations.zero_()
        request_ranks = []
        next_rows: dict[int, int] = {}
        for request_id, partition in zip(request_ids, partitions, strict=True):
            rank_hint = 0 if partition is None else int(partition)
            rank, slot, generation = self._resolve_state(request_id, rank_hint)
            row = next_rows.get(rank, 0)
            next_rows[rank] = row + 1
            self.resources.state.bind_request(rank, row, slot=slot, generation=generation)
            request_ranks.append(rank)
        lowered = self._build(model=model, batch=batch)
        ranks = lowered.request_ranks
        if ranks is None:
            ranks = tuple(request_ranks)
        if len(ranks) != len(request_ids):
            raise ValueError("DSpark request ranks must match decode request order")
        return DSparkDecodeDispatch(
            request_ids=request_ids, lowered=replace(lowered, request_ranks=tuple(ranks)),
        )


__all__ = [
    "DSPARK_COMPACT_POOL_ROWS",
    "DSPARK_COMPACT_POOL_SLOTS",
    "DSPARK_COMPACT_TOPK",
    "DSPARK_ENGRAM_HISTORY",
    "DSparkHostState",
    "DSparkHostResources",
    "DSparkResourceLayout",
    "V41DSparkLoweringProvider",
    "allocate_dspark_host_resources",
    "validate_resource_mapping",
]
