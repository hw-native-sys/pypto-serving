# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Runner for the DSpark DeepSeek-V4-Flash target kernels.

Serves the Lib target/K7 programs with model-local attention/cache groups
and an independent vocabulary-head TP. A cache partition is replicated over
its attention group. Each owner has 16 decode request slots; the Lib's group
batch is configured from that owner capacity and the local attention TP.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from enum import IntEnum, IntFlag
from functools import partial
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pypto_serving.model.common.runner.task_args import TaskArgs
    from pypto_serving.model.deepseek_dspark.prefill_activation import PrefillActivationUploads
    from pypto_serving.pd.adapter import _PreparedBootstrapRow

import numpy as np
import torch
from pypto.runtime import DeviceTensor, StackedDeviceTensor

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    EplbConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    ModelConfig,
    ModelRecord,
    PrefillBatch,
    PrefillResult,
    RuntimeConfig,
    RuntimeModel,
    SamplingParams,
    StopTokenMask,
)
from pypto_serving.model.common.compiler.l3_callable import align_positional_args, callable_param_names
from pypto_serving.model.common.runner.buffer_set import (
    StaticDeviceTensor,
    alloc_device_buffer,
    copy_shared,
    resolve_l3_arg,
    shared_empty,
)
from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin, PendingL3Dispatch
from pypto_serving.model.common.runner.model_runner import ModelRunner
from pypto_serving.model.deepseek_dspark.cache_capacity import cache_pool_bytes, plan_cache_pages
from pypto_serving.serving.server.decode_group_versions import CheckedDecodeBlocks
from pypto_serving.model.deepseek_dspark.cache_tables import DecodeTableRows, DrafterTableRows
from pypto_serving.model.deepseek_dspark.prefill_staging import PrefillEmbeddingSlot
from pypto_serving.model.common.eplb.state import Placement as EplbPlacement
from pypto_serving.model.deepseek_dspark.weight_loader import (
    DSparkStackedLayerWeights,
    DSparkWeightStore,
)
from pypto_serving.serving.sampling.stop_rules import blocked_token_ids
from pypto_serving.tools.profile import profile_span

logger = logging.getLogger(__name__)


# ---- topology ----
DSPARK_RANKS = 16
DSPARK_TP_SIZE = 4
DSPARK_CACHE_PARTITIONS = DSPARK_RANKS // DSPARK_TP_SIZE

# ---- model dims (DeepSeek-V4-Flash) ----
DSPARK_HIDDEN_SIZE = 4096
# The target forwards tap layers 40/41/42 through one hc_head projection each
# and concatenate the three rows: dspark_target_hidden is [rows, 3*D] BF16.
DSPARK_MAIN_HIDDEN_DIM = 3 * DSPARK_HIDDEN_SIZE
DSPARK_HC_MULT = 4
DSPARK_VOCAB_SIZE = 129280
DSPARK_GRAMMAR_SEGMENT_TOKENS = 808
DSPARK_GRAMMAR_SEGMENTS = DSPARK_VOCAB_SIZE // DSPARK_GRAMMAR_SEGMENT_TOKENS
DSPARK_GRAMMAR_SEGMENT_WORDS = 64
DSPARK_HEAD_DIM = 512
DSPARK_ROPE_HEAD_DIM = 64
DSPARK_IDX_HEAD_DIM = 128
DSPARK_HCA_MAIN_OUT_DIM = 512
DSPARK_CSA_MAIN_OUT_DIM = 1024
DSPARK_CSA_INNER_OUT_DIM = 256
DSPARK_HCA_STATE_DIM = 2 * DSPARK_HCA_MAIN_OUT_DIM
DSPARK_CSA_STATE_DIM = 2 * DSPARK_CSA_MAIN_OUT_DIM
DSPARK_CSA_INNER_STATE_DIM = 2 * DSPARK_CSA_INNER_OUT_DIM
DSPARK_FWD_NUM_LAYERS = 43
DSPARK_CSA_NUM_LAYERS = 21
DSPARK_HCA_NUM_LAYERS = 20
DSPARK_LM_HEAD_TP_SIZE = 4
DSPARK_NOISE_TOKEN_ID = 128799

DSPARK_DRAFT_TOKENS = 7


class DSparkStateMetaColumn(IntEnum):
    """Columns in one persistent metadata-state row."""

    VALID = 0
    GENERATION = 1
    ANCHOR_POSITION = 2
    COMMITTED_COUNT = 3
    DRAFT_COUNT = 4
    POSITION_LIMIT = 5


DSPARK_STATE_TOKEN_WIDTH = 1 + DSPARK_DRAFT_TOKENS
DSPARK_STATE_META_WIDTH = len(DSparkStateMetaColumn)


class DSparkDescriptorColumn(IntEnum):
    """INT32 columns transferred for one descriptor-driven prefill row."""

    REQUEST_SLOT = 0
    GENERATION = 1
    CACHE_PARTITION = 2
    CHUNK_START = 3
    CHUNK_LEN = 4
    PROMPT_LEN = 5
    PACKED_OFFSET = 6
    SCHEDULED_TOKENS = 7
    TOKEN_SOURCE_OFFSET = 8
    BLOCK_TABLE_ROW = 9
    FLAGS = 10


class DSparkDescriptorFlag(IntFlag):
    """Independent predicates carried by a step descriptor."""

    NONE = 0
    SAMPLING_ENABLED = 1 << 0
    BOOTSTRAP_ENABLED = 1 << 1


DSPARK_DESCRIPTOR_WIDTH = len(DSparkDescriptorColumn)


@dataclass(frozen=True)
class DSparkStepDescriptor:
    """Compact control-plane row for one scheduled prefill chunk."""

    request_slot: int
    generation: int
    cache_partition: int
    chunk_start: int
    chunk_len: int
    prompt_len: int
    packed_offset: int
    scheduled_tokens: int
    token_source_offset: int
    block_table_row: int
    sampling_enabled: bool = True
    bootstrap_enabled: bool = True

    def __post_init__(self) -> None:
        nonnegative = {
            "request_slot": self.request_slot,
            "generation": self.generation,
            "cache_partition": self.cache_partition,
            "chunk_start": self.chunk_start,
            "chunk_len": self.chunk_len,
            "prompt_len": self.prompt_len,
            "packed_offset": self.packed_offset,
            "scheduled_tokens": self.scheduled_tokens,
            "token_source_offset": self.token_source_offset,
            "block_table_row": self.block_table_row,
        }
        invalid = [name for name, value in nonnegative.items() if value < 0]
        if invalid:
            raise ValueError("DSpark step descriptor fields must be nonnegative: " + ", ".join(invalid))
        if self.chunk_len == 0:
            raise ValueError("DSpark step descriptor chunk_len must be positive")
        if self.scheduled_tokens < self.chunk_len:
            raise ValueError("scheduled_tokens must cover chunk_len")
        if self.chunk_end > self.prompt_len and self.chunk_start < self.prompt_len:
            raise ValueError("prefill chunk extends past prompt_len")

    @property
    def chunk_end(self) -> int:
        return self.chunk_start + self.chunk_len

    @property
    def sample_valid(self) -> bool:
        return self.sampling_enabled and self.chunk_end >= self.prompt_len

    @property
    def bootstrap_valid(self) -> bool:
        return self.bootstrap_enabled and self.sample_valid

    @property
    def sample_row(self) -> int | None:
        if not self.sample_valid:
            return None
        return self.packed_offset + self.chunk_len - 1

    @property
    def flags(self) -> DSparkDescriptorFlag:
        flags = DSparkDescriptorFlag.NONE
        if self.sampling_enabled:
            flags |= DSparkDescriptorFlag.SAMPLING_ENABLED
        if self.bootstrap_enabled:
            flags |= DSparkDescriptorFlag.BOOTSTRAP_ENABLED
        return flags

    def to_row(self) -> tuple[int, ...]:
        """Encode the descriptor as the fixed-width INT32 device ABI row."""
        return (
            self.request_slot,
            self.generation,
            self.cache_partition,
            self.chunk_start,
            self.chunk_len,
            self.prompt_len,
            self.packed_offset,
            self.scheduled_tokens,
            self.token_source_offset,
            self.block_table_row,
            int(self.flags),
        )

    @classmethod
    def from_row(cls, row: Sequence[int]) -> "DSparkStepDescriptor":
        """Decode and validate one fixed-width device ABI row."""
        if len(row) != DSPARK_DESCRIPTOR_WIDTH:
            raise ValueError(
                f"DSpark descriptor row width must be {DSPARK_DESCRIPTOR_WIDTH}, got {len(row)}"
            )
        raw_flags = int(row[DSparkDescriptorColumn.FLAGS])
        known_flags = DSparkDescriptorFlag.SAMPLING_ENABLED | DSparkDescriptorFlag.BOOTSTRAP_ENABLED
        if raw_flags & ~int(known_flags):
            raise ValueError(f"DSpark descriptor row has unknown flags: {raw_flags}")
        flags = DSparkDescriptorFlag(raw_flags)
        return cls(
            request_slot=int(row[DSparkDescriptorColumn.REQUEST_SLOT]),
            generation=int(row[DSparkDescriptorColumn.GENERATION]),
            cache_partition=int(row[DSparkDescriptorColumn.CACHE_PARTITION]),
            chunk_start=int(row[DSparkDescriptorColumn.CHUNK_START]),
            chunk_len=int(row[DSparkDescriptorColumn.CHUNK_LEN]),
            prompt_len=int(row[DSparkDescriptorColumn.PROMPT_LEN]),
            packed_offset=int(row[DSparkDescriptorColumn.PACKED_OFFSET]),
            scheduled_tokens=int(row[DSparkDescriptorColumn.SCHEDULED_TOKENS]),
            token_source_offset=int(row[DSparkDescriptorColumn.TOKEN_SOURCE_OFFSET]),
            block_table_row=int(row[DSparkDescriptorColumn.BLOCK_TABLE_ROW]),
            sampling_enabled=bool(flags & DSparkDescriptorFlag.SAMPLING_ENABLED),
            bootstrap_enabled=bool(flags & DSparkDescriptorFlag.BOOTSTRAP_ENABLED),
        )

# ---- per-dispatch ring heaps ----
def _parse_decode_ring_heap(value: str | None) -> tuple[int, ...]:
    """Parse per-depth byte counts; RunConfig validates the ring sizes."""
    if value is None:
        return (1 << 30, 1 << 30, 1 << 30, 4 << 30)
    sizes = tuple(int(part) for part in value.split(","))
    return sizes * 4 if len(sizes) == 1 else sizes


# Conservative split-decode defaults, not a measured minimum. The current
# Lib partial-O is [t_dim * H, HEAD_DIM] FP32 (16 MiB at 128/64/512);
# heap requirements depend on all simultaneously live allocations.
DSPARK_DECODE_RING_HEAP = _parse_decode_ring_heap(os.environ.get("PYPTO_DSPARK_DECODE_RING_HEAP"))
DSPARK_MARKOV_RING_HEAP = 1 << 30
DSPARK_PREFILL_RING_HEAP = (
    2 * 1024 * 1024 * 1024,
    2 * 1024 * 1024 * 1024,
    4 * 1024 * 1024 * 1024,
    8 * 1024 * 1024 * 1024,
)
# dspark_drafter.py pins (4 GiB,)*4 for its own scope depths.  EP8 doubles
# each rank's routed experts, and the 16 GiB pooled arena no longer fits next
# to the weights, so smaller worlds can shrink it (the profile is a generous
# bring-up default, not a kernel-validated minimum).
DSPARK_DRAFTER_RING_HEAP = tuple(
    int(value)
    for value in os.environ.get(
        "PYPTO_DSPARK_DRAFTER_RING_HEAP",
        "4294967296,4294967296,4294967296,4294967296",
    ).split(",")
)

# ---- speculative drafter (milestone 2) ----
# Kernel-fixed speculation constants (dspark_drafter.py / dspark_markov.py):
# K is DSPARK_QUERY_WIDTH, the per-rank drafter batch must be one of the
# supported paddings, and the decode tile already equals 1 + K rows.
DSPARK_SPECULATIVE_TOKENS = 7
DSPARK_DRAFTER_QUERY_WIDTH = 7
DSPARK_DRAFTER_ROPE_CANDIDATE_ROWS = 16
DSPARK_DRAFTER_BATCHES = (4, 8, 12, 16)
DSPARK_DRAFTER_MAX_BATCH = 16
DSPARK_DRAFT_LAYERS = 3
# Per-lease ring: a 128-deep sliding window plus the seven query rows fits in
# ceil((31 + 128 + 7) / 32) = 6 blocks for any window alignment.
DSPARK_DRAFTER_RING_BLOCKS = 6
# The fixed 512-block Lib pool reserves filler after the largest TP4 group.
# Live lease capacity follows layout.decode_batch, including smaller TP groups.
DSPARK_DRAFTER_FILLER_BLOCK_BASE = (
    DSPARK_DRAFTER_MAX_BATCH * DSPARK_TP_SIZE * DSPARK_DRAFTER_RING_BLOCKS
)
# Block tables are [ranks, layers, batch, ORI_MAX_BLOCKS] with ORI_MAX_BLOCKS
# covering the 1M-position ceiling at 32-token pages.
DSPARK_DRAFTER_TABLE_BLOCKS = 32768
# Drafter-private SWA pools: KV_ORI_BLOCK_NUM = 512 blocks of 32 tokens per
# draft layer per rank (each rank holds a full group replica).
DSPARK_DRAFTER_KV_BLOCKS = 512
# Max per-rank context rows the drafter accepts: max(decode 16*8, prefill
# 512/4) -- both land on the same 128-row extent.
DSPARK_DRAFTER_CONTEXT_ROWS = DSPARK_DRAFTER_MAX_BATCH * (1 + DSPARK_DRAFTER_QUERY_WIDTH)
# The group-context tensors and block tables stage through one shared buffer
# per extent (their dynamic axis is not a per-rank storage prefix, so a view
# cannot cross the L3 wire).  Decode lands on batch*8 naturally; prefill
# seeding rounds its tail up to the next bucket.
DSPARK_DRAFTER_CONTEXT_BUCKETS = tuple(
    batch * (1 + DSPARK_DRAFTER_QUERY_WIDTH) for batch in DSPARK_DRAFTER_BATCHES
)

# ---- paging ----
DSPARK_BLOCK_SIZE = 32
DSPARK_COMPRESSED_BLOCK_TOKENS = 128
DSPARK_HCA_CMP_STORAGE_BLOCK_SIZE = DSPARK_COMPRESSED_BLOCK_TOKENS // 128
DSPARK_SLIDING_WINDOW = 128
DSPARK_C128_STATE_PAGE_TOKENS = 8
DSPARK_C4_STATE_PAGE_TOKENS = 2

# ---- decode tile (one fixed-capacity slab per owner) ----
DSPARK_DECODE_SEQ = 1 + DSPARK_DRAFTER_QUERY_WIDTH
DSPARK_DECODE_LOCAL_BATCH = DSPARK_DRAFTER_MAX_BATCH
DSPARK_DECODE_BATCH = DSPARK_DECODE_LOCAL_BATCH * DSPARK_TP_SIZE
DSPARK_DECODE_TOKENS = DSPARK_DECODE_BATCH * DSPARK_DECODE_SEQ
DSPARK_DECODE_LOCAL_TOKENS = DSPARK_DECODE_LOCAL_BATCH * DSPARK_DECODE_SEQ
DSPARK_MOE_TOKENS = DSPARK_DECODE_LOCAL_TOKENS
# The LM-head / greedy-sampling windows cover one owner's rows per rank
# (pypto-lib#1182 right-sized them from the whole step's DECODE_TOKENS to
# MOE_TOKENS): decode packs at most local_batch * decode_seq = 128 logit
# rows per rank, prefill selects each request's last row, and markov at most 16 * 7.
DSPARK_MAX_LOGIT_ROWS = DSPARK_MOE_TOKENS

_FUSED_STATE_NAMES = (
    "state_slot_ids", "state_generations", "state_tokens", "state_meta", "accepted_token_ids",
    "accepted_counts",
)
_FUSED_PREPARE_NAMES = (
    "group_state_slot_ids", "group_state_generations", "group_ori_block_table",
    "group_hca_cmp_block_table", "group_csa_cmp_block_table", "group_idx_block_table",
    "group_hca_state_block_table", "group_csa_state_block_table", "group_csa_inner_state_block_table",
    "swa_rope_cos_table", "swa_rope_sin_table", "ratio4_rope_cos_table", "ratio4_rope_sin_table",
    "ratio128_rope_cos_table", "ratio128_rope_sin_table",
)
_FUSED_DRAFTER_NAMES = (
    "initial_hidden", "intermediate_hidden", "main_proj_weight", "main_norm_weight", "embedding_weight",
    "block_tables", "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_w", "wq_a", "wq_b",
    "wq_b_scale", "wkv", "gamma_cq", "gamma_ckv", "kv_caches", "attn_sink", "wo_a", "wo_b", "wo_b_scale",
    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm_w", "gate_w", "gate_bias", "tid2eid",
    "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale", "routed_w2", "routed_w2_scale",
    "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale", "shared_w2", "shared_w2_scale",
    "hc_head_fn", "hc_head_scale", "hc_head_base", "head_hidden",
)
_FUSED_MARKOV_NAMES = (
    "final_norm_weight", "lm_head_weight", "markov_w1", "markov_w2", "confidence_head_weight",
    "draft_token_ids", "confidence_probs",
)

# The fused one-L2 kernel derives these values from persistent device state and
# allocates their storage inside the invocation, matching fused MTP.  They stay
# in the generic decode TaskArgs for the non-fused path, but must not be bound
# into the DSpark fused L3 ABI.
_DSPARK_FUSED_INTERNAL_PREPARE_NAMES = frozenset(
    {
        "freqs_cos",
        "freqs_sin",
        "compressed_freqs_cos",
        "compressed_freqs_sin",
        "swa_slot_mapping",
        "swa_indices",
        "swa_lens",
        "position_ids_local",
        "position_ids",
        "csa_cmp_freqs_cos",
        "csa_cmp_freqs_sin",
        "csa_compress_state_block_table",
        "csa_inner_compress_state_block_table",
        "csa_ori_slot_mapping",
        "csa_window_swa_indices",
        "csa_window_swa_lens",
        "csa_cmp_slot_mapping",
        "csa_idx_slot_mapping",
        "csa_state_slot_mapping",
        "csa_inner_state_slot_mapping",
        "csa_kv_seq_lens",
        "hca_cmp_freqs_cos",
        "hca_cmp_freqs_sin",
        "hca_compress_state_block_table",
        "hca_ori_slot_mapping",
        "hca_window_swa_indices",
        "hca_window_swa_lens",
        "hca_cmp_slot_mapping",
        "hca_state_slot_mapping",
        "hca_kv_seq_lens",
        "input_ids",
        "logit_row_indices",
    }
)
DSPARK_SAMPLED_IDS_PAD = 8
DSPARK_MAX_SEQ_LEN = 1_048_576

# ---- decode metadata table depths (kernel-frozen) ----
# The decode kernels' table types freeze their depths at the 1M-context
# constants (decode_indexer.IDX_MAX_BLOCKS, decode_compressor_ratio4
# .CMP_MAX_BLOCKS, decode_hca.COMPRESS_STATE_MAX_BLOCKS) and the generated
# orchestration reshapes the tables with those depths baked in.  Staging a
# shallower table asserts on device (valid_reshape in simpler's tensormap
# tensor.h) and surfaces as an opaque AICore 507901 lane poison -- so the
# decode depths must match prefill's exactly.  Unused entries are -1, and only
# the leading per-request span is ever read.
DSPARK_DECODE_ORI_TABLE_BLOCKS = 32768
DSPARK_DECODE_CMP_C4_TABLE_BLOCKS = 8192
DSPARK_DECODE_IDX_TABLE_BLOCKS = 8192
# HCA stores one compressed row per 128-source-token page, matching MTP.
# The table depth is dynamic (CMP_TABLE_BLOCKS_DYN).
DSPARK_DECODE_HCA_CMP_TABLE_BLOCKS = DSPARK_MAX_SEQ_LEN // DSPARK_COMPRESSED_BLOCK_TOKENS
DSPARK_DECODE_HCA_STATE_TABLE_BLOCKS = 131072
DSPARK_DECODE_CSA_STATE_TABLE_BLOCKS = 8

# ---- prefill geometry ----
DSPARK_PREFILL_MAX_TOKENS = 8192
DSPARK_CHECKPOINT_TILE_TOKENS = 512
DSPARK_CHECKPOINTS_PER_TILE = 6
# Maximum backing allocation; dispatches bind a compact TP-aligned prefix.
DSPARK_PREFILL_DISPATCH_TOKENS = DSPARK_PREFILL_MAX_TOKENS
DSPARK_PREFILL_LOCAL_TOKENS = DSPARK_PREFILL_DISPATCH_TOKENS // DSPARK_TP_SIZE
DSPARK_PREFILL_MAX_BATCH = DSPARK_CACHE_PARTITIONS * DSPARK_DECODE_BATCH
DSPARK_PREFILL_MAX_CONTEXT_TOKENS = 1_048_576
DSPARK_PREFILL_ORI_TABLE_BLOCKS = 32768
DSPARK_PREFILL_HCA_CMP_TABLE_BLOCKS = 8192
DSPARK_PREFILL_CSA_CMP_TABLE_BLOCKS = 8192
DSPARK_PREFILL_IDX_TABLE_BLOCKS = 8192
DSPARK_PREFILL_HCA_STATE_TABLE_BLOCKS = 131072
# The kernel freezes the CSA state tables deeper than the HCA one
# (prefill_csa.CSA_STATE_MAX_BLOCKS / INNER_STATE_MAX_BLOCKS = 524288 vs
# prefill_hca.HCA_STATE_MAX_BLOCKS = 131072); the generated orchestration
# walks the frozen depth regardless of the staged extent.
DSPARK_PREFILL_CSA_STATE_TABLE_BLOCKS = 524288
DSPARK_PREFILL_CSA_INNER_STATE_TABLE_BLOCKS = 524288
# Packed-prefill request axis (pypto-lib#1095): the kernel takes per-request
# block tables plus a monotonic query_start_loc over the packed extent.
# Keep admission within the subsequent decode and drafter lease capacity.
DSPARK_PREFILL_MAX_REQUESTS = DSPARK_DECODE_BATCH

_PREFILL_PAGE_TABLE_SPECS = {
    "ori_block_table": ("ori", DSPARK_PREFILL_ORI_TABLE_BLOCKS, True),
    "hca_cmp_block_table": ("cmp_c128", DSPARK_PREFILL_HCA_CMP_TABLE_BLOCKS, False),
    "csa_cmp_block_table": ("cmp_c4", DSPARK_PREFILL_CSA_CMP_TABLE_BLOCKS, False),
    "idx_block_table": ("idx", DSPARK_PREFILL_IDX_TABLE_BLOCKS, False),
    "hca_compress_state_block_table": ("hca_state", DSPARK_PREFILL_HCA_STATE_TABLE_BLOCKS, True),
    "csa_compress_state_block_table": ("csa_state", DSPARK_PREFILL_CSA_STATE_TABLE_BLOCKS, True),
    "csa_inner_compress_state_block_table": ("csa_inner_state", DSPARK_PREFILL_CSA_INNER_STATE_TABLE_BLOCKS, True),
}

_PREFILL_REQUEST_DYNAMIC_NAMES = frozenset(
    {
        "state_checkpoint_ends",
        "ori_block_table", "hca_cmp_block_table", "csa_cmp_block_table", "idx_block_table",
        "hca_compress_state_block_table", "csa_compress_state_block_table",
        "csa_inner_compress_state_block_table",
    }
)

# Dynamic packed-prefill axes from pypto-lib's l3_prefill_fwd ABI. The slots
# retain their maximum backing allocation, but each dispatch binds only the
# TP-aligned prefix described by query_start_loc.
_PREFILL_GROUP_DYNAMIC_NAMES = frozenset(
    {
        "embedding",
        "x_hc",
        "swa_freqs_cos",
        "swa_freqs_sin",
        "compressed_freqs_cos",
        "compressed_freqs_sin",
        "hca_cmp_freqs_cos",
        "hca_cmp_freqs_sin",
        "csa_cmp_freqs_cos",
        "csa_cmp_freqs_sin",
        "ori_slot_mapping_full",
        "position_ids_full",
        "hca_cmp_slot_mapping_full",
        "hca_state_slot_mapping_full",
        "csa_cmp_slot_mapping_full",
        "csa_idx_slot_mapping_full",
        "csa_state_slot_mapping_full",
        "csa_inner_state_slot_mapping_full",
        "attn_stage",
        "x_mixed",
        "post_ffn",
        "comb_ffn",
        "x_out",
    }
)
# dspark_target_hidden shares the kernel's FWD_TOKENS_DYN axis with
# position_ids_local/input_ids/ffn_out: it holds each rank's OWNED prompt rows
# (pypto-lib#1084), not the gathered group stream that x_out carries.
_PREFILL_LOCAL_DYNAMIC_NAMES = frozenset(
    {"position_ids_local", "input_ids", "ffn_out", "dspark_target_hidden"}
)

# ---- per-request ring sizes (scheduler-visible blocks per sequence) ----
# Decode keeps its eight-row mathematical CSA window and the eager S=8 writes
# in separate halves of a 16-row transaction ring.
DSPARK_CSA_DECODE_STATE_RING_TOKENS = (
    DSPARK_DECODE_CSA_STATE_TABLE_BLOCKS * DSPARK_C4_STATE_PAGE_TOKENS
)
DSPARK_CACHE_GROUP_NAMES = (
    "ori",
    "cmp_c128",
    "cmp_c4",
    "idx",
    "hca_state",
    "csa_state",
    "csa_inner_state",
)


def build_dspark_cache_group_specs(
    num_hidden_layers: int,
    compress_ratios: Sequence[int] | None = None,
    *,
    max_seq_len: int = DSPARK_MAX_SEQ_LEN,
    max_prefill_tokens: int = DSPARK_PREFILL_MAX_TOKENS,
    partitions: int = DSPARK_CACHE_PARTITIONS,
    max_requests_per_partition: int | None = None,
    decode_only: bool = False,
    prefill_only: bool = False,
    num_speculative_tokens: int = DSPARK_SPECULATIVE_TOKENS,
) -> tuple[KVCacheGroupSpec, ...]:
    """Describe the seven DSpark cache families as scheduler-visible groups.

    ``partitions`` is the TP-group count (one per scheduler cache partition),
    not the rank count: the four ranks of one group hold identical replicated
    pools, so a block allocated in partition g exists -- with the same id -- on
    every rank of group g.

    Dedicated deployments bound recurrent state independently of the chunk:
    Decode retains continuation state; Prefill uses two 512-token state tiles.
    """
    for name, value in (("max_seq_len", max_seq_len), ("max_prefill_tokens", max_prefill_tokens)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be a non-boolean integer")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if max_seq_len > DSPARK_MAX_SEQ_LEN:
        raise ValueError(
            f"DSpark decode cache tables support at most max_seq_len={DSPARK_MAX_SEQ_LEN}, "
            f"got {max_seq_len}"
        )
    if not 0 < max_prefill_tokens <= DSPARK_PREFILL_MAX_TOKENS:
        raise ValueError(f"max_prefill_tokens must be in [1, {DSPARK_PREFILL_MAX_TOKENS}]")
    if decode_only and prefill_only:
        raise ValueError("A cache deployment cannot be both Prefill-only and Decode-only")
    # Prefill publishes its entire chunk before reading the historical window.
    # Keep both resident, including a boundary page for unaligned chunks.
    decode_seq = (num_speculative_tokens or DSPARK_SPECULATIVE_TOKENS) + 1
    in_flight_tokens = max(min(max_prefill_tokens, max_seq_len), decode_seq)

    def ring_blocks(history: int, page_tokens: int, *, state: bool = False) -> int:
        # Two in-flight steps plus the common checkpoint alignment span.
        writes = min(max_seq_len, DSPARK_COMPRESSED_BLOCK_TOKENS + 2 * decode_seq)
        writes = max(decode_seq, writes) if state and decode_only else in_flight_tokens
        if state and prefill_only:
            writes = min(in_flight_tokens, 1024)
        return math.ceil((history - 1 + writes) / page_tokens) + 1

    all_layers = tuple(range(int(num_hidden_layers)))
    ratios = tuple(int(ratio) for ratio in (compress_ratios or ()))[:num_hidden_layers]
    csa_layers = tuple(index for index, ratio in enumerate(ratios) if ratio == 4) or all_layers
    hca_layers = tuple(index for index, ratio in enumerate(ratios) if ratio == 128) or all_layers

    def group(
        name: str,
        layers: tuple[int, ...],
        *,
        block_size: int,
        element_bytes: int,
        row_width: int,
        max_blocks_per_seq: int,
        compress_ratio: int = 1,
        extra_row_bytes: int = 0,
        sliding_window: int | None = None,
        is_checkpoint_state: bool = False,
    ) -> KVCacheGroupSpec:
        storage_rows = block_size // compress_ratio
        return KVCacheGroupSpec(
            name=name,
            layer_indices=layers,
            spec=KVCacheSpec(
                block_size=block_size,
                page_size_bytes=(
                    len(layers) * storage_rows * (row_width * element_bytes + extra_row_bytes)
                ),
                compress_ratio=compress_ratio,
            ),
            max_blocks_per_seq=int(max_blocks_per_seq),
            num_partitions=partitions,
            max_requests_per_partition=max_requests_per_partition,
            sliding_window=sliding_window,
            is_checkpoint_state=is_checkpoint_state,
            preserve_prefill_history=is_checkpoint_state and prefill_only,
        )

    c128_blocks_per_seq = math.ceil(max_seq_len / DSPARK_COMPRESSED_BLOCK_TOKENS)
    c4_blocks_per_seq = math.ceil(max_seq_len / (4 * DSPARK_BLOCK_SIZE))

    return (
        group(
            "ori",
            all_layers,
            block_size=DSPARK_BLOCK_SIZE,
            element_bytes=2,
            row_width=DSPARK_HEAD_DIM,
            max_blocks_per_seq=ring_blocks(DSPARK_SLIDING_WINDOW, DSPARK_BLOCK_SIZE),
            sliding_window=DSPARK_SLIDING_WINDOW,
        ),
        group(
            "cmp_c128",
            hca_layers,
            block_size=DSPARK_COMPRESSED_BLOCK_TOKENS,
            element_bytes=2,
            row_width=DSPARK_HEAD_DIM,
            max_blocks_per_seq=c128_blocks_per_seq,
            compress_ratio=128,
        ),
        group(
            "cmp_c4",
            csa_layers,
            block_size=4 * DSPARK_BLOCK_SIZE,
            element_bytes=2,
            row_width=DSPARK_HEAD_DIM,
            max_blocks_per_seq=c4_blocks_per_seq,
            compress_ratio=4,
        ),
        group(
            "idx",
            csa_layers,
            block_size=4 * DSPARK_BLOCK_SIZE,
            element_bytes=1,
            row_width=DSPARK_IDX_HEAD_DIM,
            max_blocks_per_seq=c4_blocks_per_seq,
            compress_ratio=4,
            extra_row_bytes=4,
        ),
        group(
            "hca_state",
            hca_layers,
            block_size=DSPARK_C128_STATE_PAGE_TOKENS,
            element_bytes=4,
            row_width=DSPARK_HCA_STATE_DIM,
            max_blocks_per_seq=ring_blocks(DSPARK_SLIDING_WINDOW, DSPARK_C128_STATE_PAGE_TOKENS, state=True),
            sliding_window=DSPARK_SLIDING_WINDOW,
            is_checkpoint_state=True,
        ),
        group(
            "csa_state",
            csa_layers,
            block_size=DSPARK_C4_STATE_PAGE_TOKENS,
            element_bytes=4,
            row_width=DSPARK_CSA_STATE_DIM,
            max_blocks_per_seq=ring_blocks(8, DSPARK_C4_STATE_PAGE_TOKENS, state=True),
            sliding_window=8,
            is_checkpoint_state=True,
        ),
        group(
            "csa_inner_state",
            csa_layers,
            block_size=DSPARK_C4_STATE_PAGE_TOKENS,
            element_bytes=4,
            row_width=DSPARK_CSA_INNER_STATE_DIM,
            max_blocks_per_seq=ring_blocks(8, DSPARK_C4_STATE_PAGE_TOKENS, state=True),
            sliding_window=8,
            is_checkpoint_state=True,
        ),
    )


@dataclass(frozen=True)
class DSparkCacheLayout:
    """Kernel-fixed execution dimensions and metadata table depths."""

    ranks: int = DSPARK_RANKS
    tp_size: int = DSPARK_TP_SIZE
    lm_head_tp_size: int = DSPARK_LM_HEAD_TP_SIZE
    partitions: int = DSPARK_CACHE_PARTITIONS
    hc_mult: int = DSPARK_HC_MULT
    hidden_size: int = DSPARK_HIDDEN_SIZE
    block_size: int = DSPARK_BLOCK_SIZE
    sliding_window: int = DSPARK_SLIDING_WINDOW
    decode_batch: int = DSPARK_DECODE_BATCH
    decode_local_batch: int = DSPARK_DECODE_LOCAL_BATCH
    decode_seq: int = DSPARK_DECODE_SEQ
    decode_tokens: int = DSPARK_DECODE_TOKENS
    decode_local_tokens: int = DSPARK_DECODE_LOCAL_TOKENS
    moe_tokens: int = DSPARK_MOE_TOKENS
    max_logit_rows: int = DSPARK_MAX_LOGIT_ROWS
    prefill_tokens: int = DSPARK_PREFILL_DISPATCH_TOKENS
    prefill_local_tokens: int = DSPARK_PREFILL_LOCAL_TOKENS
    prefill_batch: int = DSPARK_PREFILL_MAX_BATCH
    prefill_requests: int = DSPARK_PREFILL_MAX_REQUESTS
    max_seq_len: int = DSPARK_MAX_SEQ_LEN

    @classmethod
    def for_ranks(
        cls, ranks: int, *, tp_size: int = DSPARK_TP_SIZE,
        lm_head_tp_size: int = DSPARK_LM_HEAD_TP_SIZE,
        num_speculative_tokens: int = DSPARK_SPECULATIVE_TOKENS,
    ) -> "DSparkCacheLayout":
        """Derive the Lib group batch while preserving the per-owner decode slab."""
        if (isinstance(num_speculative_tokens, bool) or not isinstance(num_speculative_tokens, int)
                or not 0 <= num_speculative_tokens < DSPARK_DRAFTER_ROPE_CANDIDATE_ROWS // 2):
            raise ValueError("DSpark draft count must fit the fixed RoPE candidate slab")
        # Target-only P retains the target ABI; its internal K0 is not an S1 model.
        seq = (num_speculative_tokens or DSPARK_SPECULATIVE_TOKENS) + 1
        local_tokens = DSPARK_DECODE_LOCAL_BATCH * seq
        ranks = int(ranks)
        if ranks not in (8, 16) or tp_size not in (1, 2, 4) or ranks % tp_size:
            raise ValueError("DSpark requires 8 or 16 ranks and attention TP 1, 2 or 4")
        if (lm_head_tp_size not in (2, 4, 8, 16) or ranks % lm_head_tp_size
                or DSPARK_VOCAB_SIZE % lm_head_tp_size):
            raise ValueError("DSpark NZ LM-head TP must divide the world and vocabulary (2, 4, 8 or 16)")
        partitions = ranks // tp_size
        group_batch = DSPARK_DECODE_LOCAL_BATCH * tp_size
        return cls(
            ranks=ranks,
            tp_size=tp_size,
            lm_head_tp_size=lm_head_tp_size,
            partitions=partitions,
            decode_batch=group_batch,
            decode_seq=seq,
            decode_tokens=group_batch * seq,
            decode_local_tokens=local_tokens,
            moe_tokens=local_tokens,
            max_logit_rows=local_tokens,
            prefill_local_tokens=DSPARK_PREFILL_DISPATCH_TOKENS // tp_size,
            prefill_batch=partitions * group_batch,
            prefill_requests=group_batch,
        )

    @property
    def draft_tokens(self) -> int:
        return self.decode_seq - 1

    @property
    def hca_cmp_table_blocks(self) -> int:
        """Cover the configured context with whole tiles of compressed pages."""
        pages_per_tile = 32
        return pages_per_tile * math.ceil(self.max_seq_len / (pages_per_tile * DSPARK_COMPRESSED_BLOCK_TOKENS))

    @property
    def csa_state_table_blocks(self) -> int:
        return math.ceil((8 + self.decode_seq) / DSPARK_C4_STATE_PAGE_TOKENS)

    @property
    def csa_state_ring_tokens(self) -> int:
        return self.csa_state_table_blocks * DSPARK_C4_STATE_PAGE_TOKENS

    @property
    def drafter_context_rows(self) -> int:
        return max(self.decode_local_tokens, self.sliding_window)

    @property
    def drafter_context_buckets(self) -> tuple[int, ...]:
        # Bootstrap may need the complete history even when Decode's slab shrinks.
        return tuple(sorted({batch * self.decode_seq for batch in DSPARK_DRAFTER_BATCHES}
                            | {self.drafter_context_rows}))

    @property
    def decode_capacity(self) -> int:
        """Usable requests, distinct from the kernel's padded group axis."""
        return self.decode_local_batch * self.tp_size

    def validate_serving_limits(self, runtime: RuntimeConfig) -> None:
        """Check the CLI and worker capacities against the selected DSpark layout."""
        if runtime.page_size != self.block_size:
            raise ValueError(
                f"DSpark kernels require --block-size {self.block_size}, got {runtime.page_size}"
            )
        if runtime.max_seq_len > DSPARK_MAX_SEQ_LEN:
            raise ValueError(
                "DSpark decode cache tables support at most "
                f"--max-model-len {DSPARK_MAX_SEQ_LEN}, got {runtime.max_seq_len}"
            )
        global_decode_capacity = self.partitions * self.decode_capacity
        if runtime.max_batch_size > global_decode_capacity:
            raise ValueError(
                f"DSpark decode supports at most {global_decode_capacity} global requests "
                f"({self.decode_capacity} per TP group), got --max-num-seqs {runtime.max_batch_size}"
            )

    def validate_runtime(
        self, config: ModelConfig, runtime: RuntimeConfig, device_ids: Sequence[int]
    ) -> None:
        """Validate serving options against the kernel-fixed dimensions."""
        if len(device_ids) != self.ranks:
            raise ValueError(f"DSpark requires exactly {self.ranks} devices, got {len(device_ids)}")
        self.validate_serving_limits(runtime)
        if runtime.max_seq_len > config.max_position_embeddings:
            raise ValueError("DSpark max_seq_len exceeds checkpoint max_position_embeddings")
        expected = {
            "hidden_size": DSPARK_HIDDEN_SIZE,
            "num_hidden_layers": DSPARK_FWD_NUM_LAYERS,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": DSPARK_HEAD_DIM,
            "vocab_size": DSPARK_VOCAB_SIZE,
        }
        actual = {
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "vocab_size": config.vocab_size,
        }
        if actual != expected:
            mismatch = ", ".join(
                f"{name}={actual[name]} expected {value}" for name, value in expected.items()
            )
            raise ValueError("DSpark W8A8 kernels require Flash shape: " + mismatch)


@dataclass(frozen=True)
class DSparkLayerPlan:
    """Per-layer execution metadata (shared with the DeepSeek V4 variant)."""

    layer_id: int
    compress_ratio: int
    attention_kind: str
    include_tid2eid: bool
    include_gate_bias: bool


def build_dspark_layer_plan(
    *,
    compress_ratios: Sequence[int],
    num_hidden_layers: int,
    num_hash_layers: int,
) -> tuple[DSparkLayerPlan, ...]:
    """Build the per-layer plan from config metadata."""
    from pypto_serving.model.deepseek.npu_runner import (  # noqa: PLC0415
        deepseek_v4_attention_kind,
    )

    if len(compress_ratios) < num_hidden_layers:
        raise ValueError("compress_ratios must include at least one entry per hidden layer")
    return tuple(
        DSparkLayerPlan(
            layer_id=layer_id,
            compress_ratio=int(compress_ratios[layer_id]),
            attention_kind=deepseek_v4_attention_kind(int(compress_ratios[layer_id])),
            include_tid2eid=layer_id < num_hash_layers,
            include_gate_bias=layer_id >= num_hash_layers,
        )
        for layer_id in range(num_hidden_layers)
    )


class DSparkCacheMetadataBuilder:
    """Vectorized host lowering from scheduler block IDs to kernel metadata.

    Mirrors the pypto-lib ``utils`` helpers (the per-kernel fixtures lower the
    same contract with Python loops). Batched decode builders write through
    NumPy views so the full fixed tile lands directly in shared staging.
    """

    def __init__(self, layout: DSparkCacheLayout = DSparkCacheLayout()) -> None:
        self.layout = layout

    @staticmethod
    def checkpoint_tiles(boundaries, *, start, length, tiles):
        """Bound each projection tile to four periodic and two preferred points."""
        if tuple(sorted(set(boundaries))) != tuple(boundaries):
            raise ValueError("Invalid sparse checkpoint boundaries")
        rows = [[] for _ in range(tiles)]
        for boundary in boundaries:
            if not start < boundary <= start + length:
                raise ValueError("Checkpoint boundary is outside the Prefill chunk")
            rows[(boundary - start - 1) // DSPARK_CHECKPOINT_TILE_TOKENS].append(boundary)
        result = torch.zeros((tiles, DSPARK_CHECKPOINTS_PER_TILE), dtype=torch.int32)
        for tile, values in enumerate(rows):
            if len(values) > DSPARK_CHECKPOINTS_PER_TILE:
                raise ValueError("Too many checkpoint boundaries in one projection tile")
            result[tile, :len(values)] = torch.tensor(values, dtype=torch.int32)
        return result

    @staticmethod
    def apply_checkpoint_pages(mapping, positions, pages, *, page_tokens, num_blocks):
        """Gather publication destinations once instead of scanning tokens per page."""
        if not pages:
            return
        positions = positions.reshape(-1)
        first, last = int(positions[0]) // page_tokens, int(positions[-1]) // page_tokens
        lookup = torch.full((last - first + 1,), -1, dtype=torch.int64)
        for logical, block in pages.items():
            if not 0 <= block < num_blocks:
                raise ValueError("Checkpoint write is outside the state pool")
            if first <= logical <= last:
                lookup[logical - first] = block
        physical = lookup[positions // page_tokens - first]
        selected = physical >= 0
        mapping[selected.reshape(mapping.shape)] = physical[selected] * page_tokens + positions[selected] % page_tokens

    @staticmethod
    def ring_table(
        block_ids: Sequence[int],
        *,
        depth: int,
        dtype: torch.dtype = torch.int32,
    ) -> torch.Tensor:
        """Expand one request's ring pages to a fixed-depth logical table."""
        ids = torch.tensor([int(block_id) for block_id in block_ids], dtype=torch.long)
        if ids.numel() == 0:
            raise ValueError("ring table rows need at least one allocated block")
        if bool((ids < 0).any()):
            raise ValueError("ring table block IDs must not be negative")
        index = torch.arange(depth) % ids.numel()
        return ids.index_select(0, index).to(dtype)

    @staticmethod
    def ring_tables(
        block_ids_by_row: Sequence[Sequence[int]],
        *,
        depth: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expand multiple compact rings directly into an int32 output table."""
        table = DSparkCacheMetadataBuilder._table_output(
            out,
            rows=len(block_ids_by_row),
            depth=depth,
        )
        table_array = table.numpy()
        buckets: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
        for row, block_ids in enumerate(block_ids_by_row):
            ids = tuple(int(block_id) for block_id in block_ids)
            if not ids:
                raise ValueError(f"ring table row {row} needs at least one allocated block")
            if any(block_id < 0 for block_id in ids):
                raise ValueError("ring table block IDs must not be negative")
            buckets.setdefault(len(ids), []).append((row, ids))
        for width, rows in buckets.items():
            repeats, tail = divmod(depth, width)
            repeated_depth = repeats * width
            for row, ids in rows:
                values = np.asarray(ids, dtype=np.int32)
                if repeats:
                    table_array[row, :repeated_depth].reshape(repeats, width)[:] = values
                if tail:
                    table_array[row, repeated_depth:] = values[:tail]
        return table

    @staticmethod
    def trailing_ring_table(
        block_ids: Sequence[int],
        *,
        position: int,
        page_tokens: int,
        depth: int,
        dtype: torch.dtype = torch.int32,
    ) -> torch.Tensor:
        """Map a compact decode ring to the latest pages in a larger state ring."""
        ids = torch.tensor([int(block_id) for block_id in block_ids], dtype=torch.long)
        if ids.numel() == 0:
            raise ValueError("trailing ring table rows need at least one allocated block")
        if bool((ids < 0).any()):
            raise ValueError("trailing ring table block IDs must not be negative")
        if page_tokens <= 0 or depth <= 0:
            raise ValueError("page_tokens and depth must be positive")

        last_page = max(int(position), 0) // int(page_tokens)
        first_page = max(last_page - depth + 1, 0)
        logical_pages = torch.arange(first_page, last_page + 1, dtype=torch.long)
        table = torch.full((depth,), -1, dtype=dtype)
        table[logical_pages % depth] = ids[logical_pages % ids.numel()].to(dtype)
        return table

    @staticmethod
    def absolute_table(
        block_ids: Sequence[int],
        *,
        depth: int,
        dtype: torch.dtype = torch.int32,
    ) -> torch.Tensor:
        """Place one request's full-history pages at their logical indices."""
        ids = torch.tensor([int(block_id) for block_id in block_ids], dtype=torch.long)
        if bool((ids < 0).any()):
            raise ValueError("absolute table block IDs must not be negative")
        if ids.numel() > depth:
            raise ValueError(f"request owns {ids.numel()} pages, table depth is {depth}")
        table = torch.full((depth,), -1, dtype=dtype)
        table[: ids.numel()] = ids.to(dtype)
        return table

    @staticmethod
    def absolute_tables(
        block_ids_by_row: Sequence[Sequence[int]],
        *,
        depth: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write multiple absolute block tables directly into an int32 output."""
        table = DSparkCacheMetadataBuilder._table_output(
            out,
            rows=len(block_ids_by_row),
            depth=depth,
        )
        table_array = table.numpy()
        table_array.fill(-1)
        buckets: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
        for row, block_ids in enumerate(block_ids_by_row):
            ids = tuple(int(block_id) for block_id in block_ids)
            if len(ids) > depth:
                raise ValueError(f"row {row} owns {len(ids)} pages, table depth is {depth}")
            if any(block_id < 0 for block_id in ids):
                raise ValueError("absolute table block IDs must not be negative")
            if ids:
                buckets.setdefault(len(ids), []).append((row, ids))
        for width, rows in buckets.items():
            row_indices = np.fromiter(
                (row for row, _ids in rows),
                dtype=np.intp,
                count=len(rows),
            )
            values = np.asarray([ids for _row, ids in rows], dtype=np.int32)
            table_array[row_indices[:, None], np.arange(width)] = values
        return table

    @staticmethod
    def _table_output(
        out: torch.Tensor | None,
        *,
        rows: int,
        depth: int,
    ) -> torch.Tensor:
        expected = (rows, depth)
        if out is None:
            return torch.empty(expected, dtype=torch.int32)
        if (
            out.device.type != "cpu"
            or out.dtype != torch.int32
            or tuple(out.shape) != expected
            or not out.is_contiguous()
        ):
            raise ValueError(
                "block-table output must be a contiguous CPU int32 tensor with "
                f"shape {expected}, got shape={tuple(out.shape)} dtype={out.dtype} "
                f"device={out.device} contiguous={out.is_contiguous()}"
            )
        return out

    @staticmethod
    def _gather_table(table: torch.Tensor, logical: torch.Tensor) -> torch.Tensor:
        """Gather table rows with out-of-range logical indices clamped."""
        depth = table.shape[-1]
        clamped = logical.clamp(0, depth - 1)
        if table.ndim == 1:
            return table.index_select(0, clamped.reshape(-1)).reshape(logical.shape)
        rows = (
            torch.arange(table.shape[0], device=logical.device)
            .reshape((table.shape[0],) + (1,) * (logical.ndim - 1))
            .expand_as(logical)
            .reshape(-1)
        )
        return table.reshape(-1, depth)[rows, clamped.reshape(-1)].reshape(logical.shape)

    def paged_slot_mapping(
        self,
        positions: torch.Tensor,
        table: torch.Tensor,
        *,
        block_size: int,
    ) -> torch.Tensor:
        """Map absolute positions through paged tables; -1 where unmapped."""
        positions_i64 = positions.to(torch.int64)
        logical = positions_i64 // block_size
        depth = table.shape[-1]
        gathered = self._gather_table(table, logical)
        valid = (logical < depth) & (gathered >= 0)
        slot = gathered * block_size + positions_i64 % block_size
        return torch.where(valid, slot, torch.full_like(slot, -1))

    @staticmethod
    def ring_slot_mapping(
        positions: torch.Tensor,
        block_ids_by_row: Sequence[Sequence[int]],
        *,
        block_size: int,
    ) -> torch.Tensor:
        """Map absolute positions through compact per-request ring page lists."""
        rows = []
        for row_positions, block_ids in zip(positions, block_ids_by_row, strict=True):
            ids = torch.tensor(
                [int(block_id) for block_id in block_ids],
                dtype=torch.long,
                device=positions.device,
            )
            positions_i64 = row_positions.to(torch.int64)
            logical = positions_i64 // int(block_size)
            pages = ids.index_select(0, (logical % ids.numel()).reshape(-1)).reshape(
                logical.shape
            )
            rows.append(pages * int(block_size) + positions_i64 % int(block_size))
        return torch.stack(rows)

    def compressed_slot_mapping(
        self,
        positions: torch.Tensor,
        table: torch.Tensor,
        *,
        compress_ratio: int,
        commit_tokens: int | None = None,
    ) -> torch.Tensor:
        """Map compression-boundary positions into the compressed caches.

        With ``commit_tokens`` set, boundary writes past the committed prefix of
        each request's row window are masked to -1 so uncommitted (noise) rows
        cannot publish compressed-cache entries.  ``commit_tokens`` may be a
        per-request tensor over the batch axis.
        """
        positions_i64 = positions.to(torch.int64)
        boundary = (positions_i64 + 1) % compress_ratio == 0
        if commit_tokens is not None:
            columns = torch.arange(positions.shape[-1], device=positions.device).unsqueeze(0)
            if isinstance(commit_tokens, torch.Tensor):
                boundary = boundary & (columns < commit_tokens.reshape(-1, 1))
            else:
                boundary = boundary & (columns < int(commit_tokens))
        cache_col = positions_i64 // compress_ratio
        storage_block_size = DSPARK_COMPRESSED_BLOCK_TOKENS // compress_ratio
        logical = cache_col // storage_block_size
        depth = table.shape[-1]
        gathered = self._gather_table(table, logical)
        valid = boundary & (logical < depth) & (gathered >= 0)
        slot = gathered * storage_block_size + cache_col % storage_block_size
        return torch.where(valid, slot, torch.full_like(slot, -1))

    def state_slot_mapping(
        self,
        positions: torch.Tensor,
        table: torch.Tensor,
        *,
        state_page_tokens: int,
    ) -> torch.Tensor:
        """Map absolute positions into ringed compressor-state pages."""
        return self.paged_slot_mapping(positions, table, block_size=state_page_tokens)

    def ring_swa_window_indices_and_lens(
        self,
        positions: torch.Tensor,
        block_ids_by_row: Sequence[Sequence[int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lower SWA windows directly from compact raw-KV ring page lists."""
        window = self.layout.sliding_window
        positions_i64 = positions.to(torch.int64)
        batch, seq = positions_i64.shape
        start = (positions_i64 - window + 1).clamp(min=0)
        offsets = torch.arange(window, device=positions.device)
        visible = start.unsqueeze(-1) + offsets.unsqueeze(0).unsqueeze(0)
        valid = offsets.unsqueeze(0).unsqueeze(0) <= (positions_i64 - start).unsqueeze(-1)
        indices = self.ring_slot_mapping(
            visible,
            block_ids_by_row,
            block_size=self.layout.block_size,
        )
        indices = torch.where(valid, indices, torch.full_like(indices, -1)).to(torch.int32)
        lens = (positions_i64 - start + 1).clamp(min=0).to(torch.int32)
        return indices.reshape(batch * seq, window).contiguous(), lens.reshape(batch * seq)


@dataclass(frozen=True)
class DSparkRopeTables:
    """Position-indexed base RoPE tables for the four DSpark rope profiles."""

    max_position: int
    # Ratio-0 (uncompressed) profile, full rope width, BF16.
    swa_cos: torch.Tensor
    swa_sin: torch.Tensor
    # Ratio-4 YaRN profile, full rope width, BF16.
    ratio4_cos: torch.Tensor
    ratio4_sin: torch.Tensor
    # Ratio-128 YaRN profile, full rope width, BF16 (prefill "compressed").
    ratio128_cos: torch.Tensor
    ratio128_sin: torch.Tensor
    # Ratio-128 YaRN profile, half rope width, FP32 (HCA compressor).
    ratio128_half_cos: torch.Tensor
    ratio128_half_sin: torch.Tensor

    def gather(self, table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Collect rope rows for clamped absolute positions."""
        index = positions.to(torch.long).clamp(0, self.max_position - 1).reshape(-1)
        return table.index_select(0, index).reshape(*positions.shape, table.shape[-1])


@dataclass(frozen=True)
class DSparkPreparedPrefillInputs:
    """Packed request plan and optional Host metadata oracle.

    Device prepare leaves token-level Host tensors empty and consumes only
    descriptors, packed request boundaries, and page tables from this plan.
    """

    request_ids: tuple[str, ...]
    groups: tuple[int, ...]
    actual_tokens: tuple[int, ...]
    physical_tokens: int
    chunk_starts: tuple[int, ...]
    packed_offsets: tuple[int, ...]
    descriptors: tuple[DSparkStepDescriptor, ...]
    group_lengths: tuple[int, ...]
    # Original embedding views; conversion and broadcast happen at the destination.
    embeddings: tuple[torch.Tensor, ...]
    input_ids: torch.Tensor
    position_ids_local: torch.Tensor
    position_ids_full: torch.Tensor
    # Packed request boundaries per rank; repeated terminal entries pad groups
    # with fewer requests to the dispatch's common request-axis extent.
    query_start_loc: torch.Tensor
    state_checkpoint_ends: torch.Tensor
    rope_tables: dict[str, torch.Tensor]
    slot_mappings: dict[str, torch.Tensor]
    block_tables: dict[str, torch.Tensor]
    logit_row_indices: torch.Tensor
    sampled_slots: tuple[tuple[int, int], ...]
    # Only a standalone source knows whether this batch will read the shared hidden tap.
    source_tail_capture: bool | None = None
    # Large Host-only tables can have one row per TP group until staging.
    group_metadata: bool = False


@dataclass(frozen=True)
class DSparkPreparedDecodeInputs:
    """Host tensors for one full-tile decode dispatch."""

    request_ids: tuple[str, ...]
    groups: tuple[int, ...]
    group_ordinals: tuple[int, ...]
    anchor_positions: tuple[int, ...]
    input_ids: torch.Tensor | None
    position_ids_local: torch.Tensor | None
    position_ids: torch.Tensor | None
    logit_row_indices: torch.Tensor | None
    # (rank, packed sampled row) per batch row, reading sampled_ids[rank,
    # row, 0]; the speculative readback extends to row+7.
    sampled_slots: tuple[tuple[int, int], ...]
    # Per batch row: whether the eight-row verify window carried drafts (the
    # readback then covers all eight rows and acceptance runs on-device greedy
    # samples; fallback rows keep the single-anchor milestone-1 contract).
    speculative_flags: tuple[bool, ...] = ()
    # Per batch row: the decode hidden-row base (local_index * decode_seq)
    # where this request's tap rows live in the backbone mirror.
    verify_hidden_rows: tuple[int, ...] = ()
    owner_ranks: tuple[int, ...] = ()
    owner_rows: tuple[int, ...] = ()
    buffer_slot: int = 0
    # Fully bound one-L2 arguments.  Keeping this tuple on the prepared slot
    # removes Python binding and all mutable Host staging from the device lane.
    dispatch_args: tuple[Any, ...] | None = None


@dataclass(frozen=True)
class _DSparkDecodeGroupPlan:
    """Position-independent Host metadata for one TP group's decode tile."""

    request_indices: tuple[int | None, ...]
    anchor_flags: torch.Tensor
    ori_tables: torch.Tensor
    hca_cmp_tables: torch.Tensor
    csa_cmp_tables: torch.Tensor
    idx_tables: torch.Tensor
    # The split-L3 fallback still consumes Host-lowered transaction tables.
    # The one-L2 path derives all three on device from the physical rings.
    hca_state_tables: torch.Tensor | None
    csa_state_tables: torch.Tensor | None
    csa_inner_state_tables: torch.Tensor | None


@dataclass(frozen=True)
class DSparkPreparedDecodePlan:
    """Early Host plan whose mutable token/position state is bound at execution."""

    request_ids: tuple[str, ...]
    groups: tuple[int, ...]
    group_ordinals: tuple[int, ...]
    assignment: "_DSparkGroupAssignment"
    request_blocks: tuple[dict[str, tuple[int, ...]], ...]
    group_plans: tuple[_DSparkDecodeGroupPlan, ...]
    state_slot_ids: torch.Tensor
    state_generations: torch.Tensor
    group_state_slot_ids: torch.Tensor
    group_state_generations: torch.Tensor
    group_ori_block_tables: torch.Tensor
    group_hca_cmp_block_tables: torch.Tensor
    group_csa_cmp_block_tables: torch.Tensor
    group_idx_block_tables: torch.Tensor
    group_hca_state_block_tables: torch.Tensor
    group_csa_state_block_tables: torch.Tensor
    group_csa_inner_state_block_tables: torch.Tensor
    sampled_row_offsets: torch.Tensor
    hidden_row_offsets: torch.Tensor
    owner_ranks: tuple[int, ...]
    owner_rows: tuple[int, ...]
    buffer_slot: int
    bootstrap_rows: tuple[_PreparedBootstrapRow, ...] = ()
    dispatch_inputs: DSparkPreparedDecodeInputs | None = None


@dataclass(frozen=True)
class _DSparkPendingDecode:
    """Submitted one-L2 decode whose compact Host outputs await reclaim."""

    dispatch: PendingL3Dispatch
    inputs: DSparkPreparedDecodeInputs
    sampled_ids: torch.Tensor
    draft_count_limits: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _DSparkDeviceStateBuffers:
    """Ping-ponged Host descriptors and compact outputs for device-state programs."""

    state_slot_ids: torch.Tensor
    state_generations: torch.Tensor
    # Standalone state-accept scratch.  The one-L2 path keeps these values
    # invocation-local and therefore leaves the Host fields unallocated.
    sampled_row_offsets: torch.Tensor | None
    hidden_row_offsets: torch.Tensor | None
    accepted_token_ids: torch.Tensor
    accepted_counts: torch.Tensor
    context_positions: torch.Tensor | None
    context_valid: torch.Tensor | None
    last_sampled: torch.Tensor | None
    anchor_positions: torch.Tensor | None
    drafter_row_offsets: torch.Tensor | None
    draft_token_ids: torch.Tensor | None
    group_state_slot_ids: torch.Tensor | None = None
    group_state_generations: torch.Tensor | None = None
    group_ori_block_tables: torch.Tensor | None = None
    group_hca_cmp_block_tables: torch.Tensor | None = None
    group_csa_cmp_block_tables: torch.Tensor | None = None
    group_idx_block_tables: torch.Tensor | None = None
    group_hca_state_block_tables: torch.Tensor | None = None
    group_csa_state_block_tables: torch.Tensor | None = None
    group_csa_inner_state_block_tables: torch.Tensor | None = None


@dataclass(frozen=True)
class _DSparkPrefillPrepareBuffers:
    """Host-shared descriptors for tail capture and bootstrap."""

    descriptors: torch.Tensor
    tail_selectors: torch.Tensor
    bootstrap_descriptors: torch.Tensor


@dataclass(frozen=True)
class DSparkPreparedPrefillPlan:
    """Host-prepared chunk bound to one output slot until its result is reclaimed."""

    buffer_slot: int
    inputs: DSparkPreparedPrefillInputs
    request_ids: tuple[str, ...]
    chunk_starts: tuple[int, ...]
    chunk_lens: tuple[int, ...]
    prompt_lens: tuple[int, ...]
    token_ids: torch.Tensor
    groups: tuple[int, ...]
    blocks: tuple[dict[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class _PrefillDispatchPreflight:
    plan: DSparkPreparedPrefillPlan
    batch: PrefillBatch
    generation: tuple[int, int]
    fields: tuple[list, ...]
    token_stamp: tuple[object, ...]
    clone_stamp: tuple[object, ...]
    task_args: TaskArgs
    views: dict[str, tuple[torch.Tensor, tuple[object, ...], int, torch.Tensor]]


@dataclass(frozen=True)
class _StagedPrefillEmbedding:
    slot: PrefillEmbeddingSlot
    revision: int
    weight: torch.Tensor
    request_ids: tuple[str, ...]
    starts: tuple[int, ...]
    lengths: tuple[int, ...]
    groups: tuple[int, ...]
    offsets: tuple[int, ...]
    source_offsets: tuple[int, ...]
    group_lengths: tuple[int, ...]
    rows: int
    token_ids: torch.Tensor
    embeddings: torch.Tensor

    def matches(self, batch: PrefillBatch, inputs: DSparkPreparedPrefillInputs) -> bool:
        return (self.request_ids == inputs.request_ids
                and self.starts == inputs.chunk_starts
                and self.lengths == inputs.actual_tokens
                and self.groups == inputs.groups
                and self.offsets == inputs.packed_offsets
                and self.source_offsets == tuple(batch.chunk_offsets)
                and self.group_lengths == inputs.group_lengths
                and self.rows == inputs.physical_tokens
                and batch.token_ids.device.type == "cpu"
                and torch.equal(self.token_ids, batch.token_ids))


@dataclass(frozen=True)
class _MixedPrefillDescriptors:
    buffer_slot: int
    batch: PrefillBatch
    inputs: DSparkPreparedPrefillInputs


@dataclass(frozen=True)
class _DSparkPendingPrefill:
    dispatch: PendingL3Dispatch
    plan: DSparkPreparedPrefillPlan
    batch: PrefillBatch
    capture_done: Future[None] | None = None

    @property
    def wait_for_scratch(self) -> Callable[[], None] | None:
        """Expose the final reader of shared hidden scratch on a dedicated P."""
        if self.capture_done is not None:
            return self.capture_done.result
        if self.plan.inputs.source_tail_capture is False:
            return self.dispatch.wait
        return None


@dataclass(frozen=True)
class _DSparkGroupAssignment:
    """Per-group placement of one decode batch's requests."""

    groups: tuple[int, ...]
    ordinals: tuple[int, ...]
    # group -> ((batch index, group stream slot) per active request).  The
    # stream slot is the rank-major request index every group-row tensor and
    # the rank-local tables slice through.
    active_by_group: tuple[tuple[tuple[int, int], ...], ...]


@dataclass(frozen=True)
class DSparkDrafterRequestRow:
    """One dense drafter batch row, decoupled from persistent leases.

    ``hidden_row`` is the row offset in the rank-local backbone tap mirror
    where this request's ``valid_count`` context rows start; ``token_source``
    is the query row-0 token (the committed token in decode mode, the next
    prompt token when seeding).
    """

    request_id: str
    group: int
    lease: int
    anchor: int
    valid_count: int
    token_source: int
    hidden_row: int
    decode_mode: bool = True


@dataclass
class _DSparkDraftRequestState:
    """Per-request speculative state, keyed by a stable group-local lease."""

    group: int
    lease: int
    generation: int = 0
    device_state_initialized: bool = False
    prefill_generation_initialized: bool = False
    current_token_id: int | None = None
    prompt_len: int = 0
    committed_count: int = 0
    # The seven proposals staged for the next target verify (empty between
    # prefill completion and the first drafter dispatch).
    pending_draft_tokens: list[int] = field(default_factory=list)
    device_draft_count: int | None = None
    prefill_descriptor: DSparkStepDescriptor | None = None
    pending_confidence: list[float] = field(default_factory=list)
    # Rolling prompt-tail capture for prefill seeding: rows are the rank-owned
    # backbone tap rows with their absolute positions and owning ranks.
    prefill_tail_rows: torch.Tensor | None = None
    prefill_tail_positions: torch.Tensor | None = None
    prefill_tail_start: int | None = None
    prefill_tail_end: int | None = None
    prefill_tail_ranks: torch.Tensor | None = None
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    verify_steps: int = 0
    matched_drafts: int = 0
    fallback_steps: int = 0


@dataclass
class DSparkCompiledKernels:
    """Compiled L3 programs and immutable DSpark runtime metadata."""

    layout: DSparkCacheLayout
    model_dir: str
    weight_map: dict[str, str]
    weight_store: DSparkWeightStore
    compress_ratios: tuple[int, ...]
    layer_plan: tuple[DSparkLayerPlan, ...]
    kernel_dir: str
    runtime_model: RuntimeModel | None = None
    eplb_config: EplbConfig = field(default_factory=EplbConfig)
    eplb_placement: EplbPlacement | None = None
    eplb_transfer: Any | None = None
    execution_role: str = "mixed"
    prefill: Any | None = None
    prefill_async: bool = False
    bootstrap_one_l2_enabled: bool = False
    prefill_capture: Any | None = None
    prefill_extract: Any | None = None
    prefill_extract_batched: Any | None = None
    prefill_publish: Any | None = None
    bootstrap_tokens: Any | None = None
    bootstrap_metadata: Any | None = None
    bootstrap_one_l2: Any | None = None
    decode: Any | None = None
    drafter: Any | None = None
    markov: Any | None = None
    state_prepare: Any | None = None
    state_accept: Any | None = None
    state_commit: Any | None = None
    decode_device_state_fused: bool = False
    draft_device_state_fused: bool = False
    decode_full_fused: bool = False
    # K of the speculative chain: 0 keeps the milestone-1 target-only path
    # (no drafter weights, programs, or state are materialized), 7 enables it.
    num_speculative_tokens: int = 0
    rope: DSparkRopeTables | None = None
    platform: str = "a2a3"
    device_id: int = 0
    device_ids: tuple[int, ...] = ()
    n_routed_experts: int = 256
    num_hash_layers: int = 3
    embedding_weight: torch.Tensor | None = None

    def l3_callables(self) -> tuple[Any, ...]:
        """Return every compiled L3 program the shared worker may run."""
        return tuple(
            program
            for program in (
                self.prefill,
                self.prefill_capture,
                self.prefill_extract,
                self.prefill_extract_batched,
                self.prefill_publish,
                self.bootstrap_tokens,
                self.bootstrap_metadata,
                self.bootstrap_one_l2,
                self.decode,
                self.drafter,
                self.markov,
                self.state_prepare,
                self.state_accept,
                self.state_commit,
                self.eplb_transfer,
            )
            if program is not None
        )


def _accept_dspark_tokens(
    main: Sequence[int], draft: Sequence[int]
) -> tuple[list[int], int]:
    """Linear-chain acceptance: longest matching prefix plus the bonus token.

    ``main`` holds the target's greedy prediction for each verify row
    (``main[i]`` is the token following row ``i``); ``draft`` holds the K
    proposals staged into rows 1..K.  Acceptance stops at the first
    mismatch and always appends the target's own prediction at that point,
    so the result carries ``matched + 1`` tokens (1..K+1).
    """
    matched = 0
    for token in draft:
        if matched >= len(main):
            break
        if int(main[matched]) == int(token):
            matched += 1
        else:
            break
    if matched >= len(main):
        raise ValueError(
            "DSpark acceptance ran past the verify window: every row matched "
            "but a bonus prediction must remain"
        )
    return [int(token) for token in main[: matched + 1]], matched


class DSparkModelRunner(L3DispatchMixin, ModelRunner):
    """Runner boundary for the DSpark target kernels."""

    def __init__(self, *, compiled: DSparkCompiledKernels, extension_factory=None,
                 execution_role: str = "mixed") -> None:
        super().__init__()
        self._compiled = compiled
        self._execution_role = execution_role
        self.cache_metadata = DSparkCacheMetadataBuilder(layout=compiled.layout)
        self._init_l3_dispatch(stacked=True)
        self._decode_run_config: Any = None
        self._cache_group_specs: tuple[KVCacheGroupSpec, ...] = ()
        self._cache_group_num_blocks: dict[str, int] = {}
        self._decode_device_cache: dict[str, StackedDeviceTensor] | None = None
        self._global_weights: Any | None = None
        self._static_final_norm_weight: torch.Tensor | None = None
        self._static_lm_head_weight: torch.Tensor | None = None
        self._static_lm_head_device_weight: StackedDeviceTensor | None = None
        self._hc_head_buffers: dict[str, torch.Tensor] | None = None
        self._stacked_host_weights: dict[str, torch.Tensor] | None = None
        self._stacked_prefill_host_weights: dict[str, torch.Tensor] | None = None
        self._stacked_device_weights: dict[str, StackedDeviceTensor] | None = None
        self._stacked_prefill_device_weights: dict[str, StackedDeviceTensor] | None = None
        self._drafter_host_weights: dict[str, torch.Tensor] | None = None
        self._drafter_device_weights: dict[str, StackedDeviceTensor] | None = None
        self._embedding_device_weight: StackedDeviceTensor | None = None
        self._device_scratch: dict[tuple[str, str], StackedDeviceTensor] = {}
        self._prefill_task_args: TaskArgs | None = None
        self._prefill_task_arg_slots: list[TaskArgs] = []
        self._prefill_embedding_slots: dict[torch.Tensor, PrefillEmbeddingSlot] = {}
        self._prefill_hc_workspace: StackedDeviceTensor | None = None
        self._prefill_activation: PrefillActivationUploads | None = None
        self._prefill_prepare_buffers: _DSparkPrefillPrepareBuffers | None = None
        self._prefill_descriptor_slots: list[torch.Tensor] = []
        self._prefill_prepared_device: dict[str, StackedDeviceTensor] = {}
        self._decode_task_args: list[TaskArgs] = []
        self._decode_table_rows: list[dict[tuple[int, str], DecodeTableRows]] = []
        self._default_grammar_args: dict[str, StaticDeviceTensor] = {}
        self._prefill_grammar_rows: list[set[tuple[int, int]]] = [set(), set()]
        self._decode_grammar_rows: list[set[tuple[int, int]]] = [set(), set()]
        # Speculative drafter state (milestone 2): per-request leases, the
        # drafter/markov TaskArgs, their RunConfigs, and the D2H mirror for
        # the decode backbone tap.
        self._drafter_states: dict[str, _DSparkDraftRequestState] = {}
        self._drafter_free_leases: dict[int, list[int]] = {
            group: list(range(compiled.layout.decode_batch))
            for group in range(compiled.layout.partitions)
        }
        self._drafter_lease_generations: list[list[int]] = [
            [0] * compiled.layout.decode_batch
            for _ in range(compiled.layout.partitions)
        ]
        self._dspark_device_state_tokens: StackedDeviceTensor | None = None
        self._dspark_device_state_meta: StackedDeviceTensor | None = None
        self._dspark_rope_device_tables: dict[str, StackedDeviceTensor] | None = None
        self._dspark_state_buffers: list[_DSparkDeviceStateBuffers] = []
        # A drafter lease names persistent KV rows, not just Host bookkeeping.
        # Once returned to the free list it must be scrubbed before another
        # request can inherit it; otherwise a short PD-adopted prompt can see
        # history left by an earlier long request in the same TP group.
        self._drafter_dirty_leases: set[tuple[int, int]] = set()
        self._drafter_lease_zero: torch.Tensor | None = None
        self._drafter_task_args: TaskArgs | None = None
        self._markov_task_args: TaskArgs | None = None
        self._bootstrap_one_l2_args: tuple[Any, ...] = ()
        self._fused_drafter_task_args: list[TaskArgs] = []
        self._fused_markov_task_args: list[TaskArgs] = []
        self._drafter_context_staging: dict[int, dict[str, torch.Tensor]] = {}
        self._drafter_block_table_staging: dict[int, torch.Tensor] = {}
        logical = np.arange(DSPARK_DRAFTER_TABLE_BLOCKS, dtype=np.int32)
        self._drafter_layer_patterns = np.stack([
            (logical + 7 * layer) % DSPARK_DRAFTER_RING_BLOCKS
            for layer in range(DSPARK_DRAFT_LAYERS)
        ])
        self._drafter_table_rows: dict[int, DrafterTableRows] = {}
        self._drafter_rope_candidates: dict[str, torch.Tensor] = {}
        self._fused_drafter_batch: int | None = None
        self._fused_drafter_batches: list[int | None] = [None, None]
        self._fused_drafter_block_tables: list[dict[int, torch.Tensor]] = []
        self._fused_drafter_rope_candidates: list[dict[str, torch.Tensor]] = []
        self._drafter_run_config: Any = None
        self._markov_run_config: Any = None
        self._drafter_hidden_mirror: torch.Tensor | None = None
        self._active_drafter_target_hidden: StackedDeviceTensor | None = None
        self._acceptance_log_steps = 0
        self._pending_decode_dispatch_lock = threading.Lock()
        self._pending_decode_dispatches: dict[int, PendingL3Dispatch] = {}
        self._pending_prefill_dispatch_lock = threading.Lock()
        self._pending_prefill_dispatches: dict[int, PendingL3Dispatch] = {}
        self._l3_shared_buffers_ready = False
        self._eplb = None
        self._eplb_pending: dict[int, Any] = {}
        self._eplb_pending_lock = threading.Lock()
        if compiled.eplb_placement is not None:
            from pypto_serving.model.common.eplb.runtime import EplbRuntime

            self._eplb = EplbRuntime(compiled.eplb_placement, compiled.eplb_config,
                                     execution_role=compiled.execution_role)
        self.runtime_extension = None
        self._needs_source_tail_capture = None
        self._plan_builder = self._prepare_decode_plan
        self._ready_dispatch = self._dispatch_ready_decode
        if extension_factory is not None:
            self.runtime_extension = extension_factory(runner=self)
            self._plan_builder = self.runtime_extension.wrap_prepare(self._plan_builder)
            self._ready_dispatch = self.runtime_extension.wrap_dispatch(self._ready_dispatch)
            self._capture_prefill_tails = self.runtime_extension.wrap_capture(self._capture_prefill_tails)
            if execution_role == "prefill" and not self.speculative and compiled.prefill_capture is not None:
                self._needs_source_tail_capture = getattr(self.runtime_extension, "needs_source_tail_capture", None)

    # ------------------------------------------------------------------
    # cache topology
    # ------------------------------------------------------------------
    def init_kv_cache(self, model_id: str, config: ModelConfig, runtime: RuntimeConfig) -> int:
        """Allocate the replicated group pools from the post-weight budget."""
        self._cache_group_specs = self._resolve_cache_group_specs(config, runtime)
        self._configure_l3_rings(runtime)
        from pypto.runtime import RunConfig  # noqa: PLC0415

        # An explicit runtime heap applies to every profile before worker
        # prewarm. Otherwise retain the model's per-program defaults.
        heap = runtime.ring_heap
        decode_ring_heap = heap if heap is not None else (
            DSPARK_DRAFTER_RING_HEAP if self._compiled.decode_full_fused else DSPARK_DECODE_RING_HEAP
        )
        # Keep expensive on-device DFX opt-in.  Device STRACE perturbs this
        # 16-rank workload enough to make prefill fail, while dependency
        # generation is useful for diagnosing the fused decode graph itself.
        decode_dep_gen = os.environ.get("PYPTO_DSPARK_ENABLE_DEP_GEN", "0") == "1"
        decode_chip_swimlane = int(os.environ.get("PYPTO_DSPARK_CHIP_SWIMLANE", "0"))
        base_config = self._l3_run_config or RunConfig()
        self._decode_run_config = replace(
            base_config, ring_heap=decode_ring_heap,
            enable_dep_gen=decode_dep_gen,
            enable_chip_swimlane=decode_chip_swimlane,
        )
        if self.speculative:
            # Markov does not allocate the target's HCA attention partials.
            self._drafter_run_config = replace(
                base_config, ring_heap=heap if heap is not None else DSPARK_DRAFTER_RING_HEAP
            )
            self._markov_run_config = replace(
                base_config, ring_heap=heap if heap is not None else DSPARK_MARKOV_RING_HEAP
            )
        record = self._compiled.runtime_model
        if record is None or not self._compiled.l3_callables():
            self._cache_group_num_blocks = {group.name: group.max_blocks_per_seq
                                           for group in self._cache_group_specs}
            return self._cache_group_num_blocks["ori"]

        logger.info("[init_kv_cache] preparing DSpark worker and resident weights ...")
        self._ensure_l3_shared_buffers(record)
        if self._compiled.prefill is not None and self._prefill_task_args is not None:
            from pypto_serving.model.deepseek_dspark.task_args import materialize_prefill_scratch

            with profile_span("DSparkModelRunner.prepare.prefill_scratch", cat="executor"):
                materialize_prefill_scratch(self, self._prefill_task_args)
        self._cache_group_num_blocks = self._compute_kv_cache_pages(runtime)
        self._initialize_decode_table_rows()
        try:
            self._materialize_decode_device_cache()
            self._check_memory_target(runtime)
        except Exception:
            self._free_device_caches()
            raise
        logger.info(
            "[init_kv_cache] allocated DSpark pages per partition: %s; max_seq_len=%d",
            self._cache_group_num_blocks, runtime.max_seq_len,
        )
        return self._cache_group_num_blocks["ori"]

    def _resolve_cache_group_specs(
        self, config: ModelConfig, runtime: RuntimeConfig
    ) -> tuple[KVCacheGroupSpec, ...]:
        specs = runtime.kv_cache_groups or build_dspark_cache_group_specs(
            config.num_hidden_layers,
            self._compiled.compress_ratios,
            max_seq_len=runtime.max_seq_len,
            max_prefill_tokens=min(
                runtime.max_prefill_tokens_per_request or DSPARK_PREFILL_MAX_TOKENS,
                runtime.max_num_batched_tokens_per_partition or runtime.max_num_batched_tokens,
            ),
            partitions=self._compiled.layout.partitions,
            max_requests_per_partition=math.ceil(runtime.max_batch_size / self._compiled.layout.partitions),
            decode_only=self._execution_role == "decode",
            prefill_only=self._execution_role == "prefill",
            num_speculative_tokens=self._compiled.num_speculative_tokens,
        )
        names = tuple(spec.name for spec in specs)
        if names != DSPARK_CACHE_GROUP_NAMES:
            raise ValueError(
                "DSpark KV cache groups must be ordered as "
                + ", ".join(DSPARK_CACHE_GROUP_NAMES)
                + f"; got {names}"
            )
        if any(spec.num_partitions != self._compiled.layout.partitions for spec in specs):
            raise ValueError(
                f"DSpark KV cache groups must use "
                f"{self._compiled.layout.partitions} partitions"
            )
        return tuple(specs)

    def _decode_state_table_depth(self, group_name: str) -> int:
        """Use the scheduler's physical ring period for device-side modulo."""
        specs = self._cache_group_specs or build_dspark_cache_group_specs(
            DSPARK_FWD_NUM_LAYERS, self._compiled.compress_ratios,
            num_speculative_tokens=self._compiled.num_speculative_tokens,
        )
        return next(spec.max_blocks_per_seq for spec in specs if spec.name == group_name)

    @staticmethod
    def _cache_budget_bytes(free_bytes: int, total_bytes: int, utilization: float,
                            reserve_bytes: int = 0) -> int:
        """Per-rank KV budget: utilization target minus current use and EPLB reserve."""
        return int(total_bytes * utilization) - (total_bytes - free_bytes) - reserve_bytes

    def _compute_kv_cache_pages(self, runtime: RuntimeConfig) -> dict[str, int]:
        """Plan independent pools from the tightest post-resident rank budget."""
        if runtime.total_kv_pages is not None:
            raise ValueError("DSpark uses npu_memory_utilization, not a primary-pool total_kv_pages override")
        layout = self._compiled.layout
        worker = self._shared_l3_worker()
        utilization = runtime.npu_memory_utilization
        reserve_bytes = 0 if self._eplb is None else self._eplb.workspace_reserve_bytes
        budgets = []
        for worker_id in range(layout.ranks):
            free_bytes, total_bytes = worker.device_memory_info(worker_id)
            budgets.append(self._cache_budget_bytes(free_bytes, total_bytes, utilization, reserve_bytes))
        if reserve_bytes and min(budgets) <= 0:
            raise RuntimeError(
                f"EPLB maintenance reserve {reserve_bytes} bytes leaves no KV budget on rank "
                f"{budgets.index(min(budgets))} at npu_memory_utilization={utilization} "
                f"(remaining={min(budgets)} bytes)")
        step = layout.decode_seq
        if self._compiled.prefill is not None:
            step = max(
                step,
                min(
                    runtime.max_prefill_tokens_per_request or DSPARK_PREFILL_MAX_TOKENS,
                    runtime.max_num_batched_tokens_per_partition or runtime.max_num_batched_tokens,
                ),
            )
        counts = plan_cache_pages(
            self._cache_group_specs, min(budgets),
            active_requests=math.ceil(runtime.max_batch_size / layout.partitions),
            step_tokens=step, filler_pages=layout.decode_batch,
            retention_interval=runtime.prefix_cache_retention_interval if self._compiled.prefill is not None else 0,
        )
        logger.info("DSpark cache budget=%d bytes, eplb_reserve=%d bytes, planned=%d bytes including filler/alignment",
                    min(budgets), reserve_bytes, cache_pool_bytes(self._cache_group_specs, counts,
                                                                  filler_pages=layout.decode_batch))
        return counts

    def _check_memory_target(self, runtime: RuntimeConfig) -> None:
        """Recheck resident allocations; this is not a runtime peak measurement."""
        worker = self._shared_l3_worker()
        for rank in range(self._compiled.layout.ranks):
            free, total = worker.device_memory_info(rank)
            if total - free > int(total * runtime.npu_memory_utilization):
                raise RuntimeError(f"DSpark rank {rank} exceeds npu_memory_utilization after preflight: "
                                   f"used={total - free}, target={int(total * runtime.npu_memory_utilization)}")

    def _physical_cache_num_blocks(self, group_name: str) -> int:
        try:
            return self._cache_group_num_blocks[group_name] + self._compiled.layout.decode_batch
        except KeyError as exc:
            raise RuntimeError("DSpark KV cache capacity is not initialized") from exc

    def _alloc_kv_cache_tensor(self, shape: tuple[int, ...], dtype: torch.dtype):
        raise NotImplementedError("DSpark uses model-specific cache pools, not generic KV tensors")

    def _free_kv_cache_tensor(self, tensor) -> None:
        return None

    def _track_pending_decode_dispatch(
        self,
        buffer_slot: int,
        dispatch: PendingL3Dispatch,
    ) -> None:
        """Prevent a ping-pong slot from being rebound before reclaim."""
        with self._pending_decode_dispatch_lock:
            if buffer_slot in self._pending_decode_dispatches:
                raise RuntimeError(
                    f"DSpark decode buffer slot {buffer_slot} was reused before completion"
                )
            self._pending_decode_dispatches[buffer_slot] = dispatch

    def _forget_pending_decode_dispatch(
        self,
        buffer_slot: int,
        dispatch: PendingL3Dispatch,
    ) -> None:
        """Drop a completed slot owner without removing a newer dispatch."""
        with self._pending_decode_dispatch_lock:
            if self._pending_decode_dispatches.get(buffer_slot) is dispatch:
                del self._pending_decode_dispatches[buffer_slot]

    def _wait_for_pending_decode_dispatches(self) -> None:
        """Fence shared prefill state behind earlier one-L2 decode work."""
        with self._pending_decode_dispatch_lock:
            pending = tuple(sorted(self._pending_decode_dispatches.items()))
        first_error: BaseException | None = None
        for buffer_slot, dispatch in pending:
            try:
                dispatch.wait()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
            finally:
                self._forget_pending_decode_dispatch(buffer_slot, dispatch)
        if first_error is not None:
            raise first_error

    def _wait_for_pending_prefill_dispatches(self) -> None:
        """Complete prior KV writes before another chunk reuses prefill scratch."""
        with self._pending_prefill_dispatch_lock:
            pending = tuple(self._pending_prefill_dispatches.values())
        for dispatch in pending:
            dispatch.wait()

    def _stage_prefill_capture_descriptors(
        self, inputs: DSparkPreparedPrefillInputs, *, buffer_slot: int,
    ) -> None:
        """Bind this chunk's lease generations to its owned capture descriptor."""
        if not self._prefill_descriptor_slots:
            raise RuntimeError("DSpark prefill capture descriptors are unavailable")
        rows = self._packed_host_prefix(
            self._prefill_descriptor_slots[buffer_slot], inputs.query_start_loc.shape[1] - 1,
        )
        rows.fill_(-1)
        for descriptor in inputs.descriptors:
            group_start = descriptor.cache_partition * self._compiled.layout.tp_size
            rows[group_start:group_start + self._compiled.layout.tp_size,
                 descriptor.block_table_row] = torch.tensor(descriptor.to_row(), dtype=torch.int32)

    def _forget_pending_prefill_dispatch(self, slot: int, dispatch: PendingL3Dispatch) -> None:
        with self._pending_prefill_dispatch_lock:
            if self._pending_prefill_dispatches.get(slot) is dispatch:
                del self._pending_prefill_dispatches[slot]

    def preflight(self, record: ModelRecord) -> None:
        """Stage host buffers and allocate the resident cache before readiness."""
        self._ensure_l3_shared_buffers(record.runtime_model)
        self._materialize_decode_device_cache()
        if record.runtime_model is not None:
            self._check_memory_target(record.runtime)

    # ------------------------------------------------------------------
    # weights
    # ------------------------------------------------------------------
    def load_packed_global_weights(self):
        """Load global tensors and shard the LM head across its TP ranks."""
        if self._global_weights is None:
            loaded = self._compiled.weight_store.load_packed_global_weights(
                ranks=self._compiled.layout.lm_head_tp_size
            )
            embed_weight = loaded.embed_weight.to(
                device="cpu", dtype=torch.bfloat16
            ).contiguous()
            exact_weight = loaded.lm_head_weight[
                :, : loaded.lm_head_layout.vocab_per_rank, :
            ].contiguous()
            self._global_weights = replace(
                loaded,
                embed_weight=embed_weight,
                lm_head_weight=exact_weight,
            )
            self._compiled.embedding_weight = embed_weight
        return self._global_weights

    def load_stacked_layer_weights(self) -> DSparkStackedLayerWeights:
        """Load and stack all hidden-layer weights for both dispatch classes."""
        compress_ratios = tuple(int(layer.compress_ratio) for layer in self._compiled.layer_plan)
        return self._compiled.weight_store.load_stacked_layer_weights(
            ranks=self._compiled.layout.ranks,
            tp_size=self._compiled.layout.tp_size,
            n_routed_experts=self._compiled.n_routed_experts,
            compress_ratios=compress_ratios,
            num_hash_layers=self._compiled.num_hash_layers,
            expert_placement=self._compiled.eplb_placement,
            prepacked_path=os.environ.get("PYPTO_DSPARK_PREPACKED_WEIGHTS", "").strip() or None,
            shared_expert_weights=os.environ.get("PYPTO_DSPARK_SHARED_EXPERT_WEIGHTS") == "1",
        )

    @property
    def speculative(self) -> bool:
        """Whether the speculative drafter chain is enabled for this runner."""
        return self._compiled.num_speculative_tokens > 0

    @property
    def supports_async_decode_reclaim(self) -> bool:
        """The one-L2 path owns recurrent state and ping-ponged Host outputs."""
        return bool(self._compiled.decode_full_fused)

    @property
    def supports_async_prefill_reclaim(self) -> bool:
        return self._compiled.prefill_async

    @property
    def prefill_tail_requires_reclaim_before_dispatch(self) -> bool:
        return self._compiled.prefill_async and self._compiled.prefill_capture is not None

    @staticmethod
    def prepared_decode_requires_token(prepared: object) -> bool:
        """A fully staged one-L2 snapshot reads its next token from device state."""
        return not (
            isinstance(prepared, DSparkPreparedDecodePlan)
            and prepared.dispatch_inputs is not None
            and prepared.dispatch_inputs.dispatch_args is not None
        )

    def load_drafter_weights(self):
        """Load and pack the mtp.0/1/2 drafter banks (speculation only)."""
        return self._compiled.weight_store.load_drafter_weights(
            ranks=self._compiled.layout.ranks,
            tp_size=self._compiled.layout.tp_size,
            n_routed_experts=self._compiled.n_routed_experts,
        )

    def _require_drafter_weights(self):
        tensors = self._drafter_device_weights or self._drafter_host_weights
        if tensors is None:
            raise RuntimeError(
                "DSpark drafter weights are not available (speculation requires "
                "num_speculative_tokens > 0)"
            )
        return tensors

    def _retain_stacked_host_weights(self, weights: DSparkStackedLayerWeights) -> None:
        self._ensure_shared_host_allocation_before_worker("stacked layer weights")
        self._stacked_host_weights = dict(weights.tensors)
        # Decode bootstrap uses the drafter and shared heads, not these five
        # target-Prefill layouts. Drop their Host refs before the worker forks.
        self._stacked_prefill_host_weights = (
            dict(weights.prefill_tensors) if self._compiled.prefill is not None else None
        )

    def _require_stacked_weights(self, *, prefill: bool = False):
        tensors = (
            (self._stacked_prefill_device_weights or self._stacked_prefill_host_weights)
            if prefill
            else (self._stacked_device_weights or self._stacked_host_weights)
        )
        if tensors is None:
            raise RuntimeError("DSpark stacked weights are not available")
        return tensors

    def lookup_embedding_rows(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Prefill embedding lookup from the lazily loaded table."""
        embed = self._compiled.embedding_weight
        if embed is None:
            embed = self._compiled.weight_store.load_tensor("embed.weight").contiguous().cpu()
            self._compiled.embedding_weight = embed
        return embed.index_select(0, token_ids.detach().cpu().to(torch.long).reshape(-1))

    # ------------------------------------------------------------------
    # shared buffers
    # ------------------------------------------------------------------
    def _ensure_l3_shared_buffers(self, model: RuntimeModel) -> None:
        """Allocate every CPU tensor visible to the L3 worker before it forks."""
        if self._l3_shared_buffers_ready:
            return
        # Weight preparation can allocate these buffers before init_kv_cache.
        # Both phases must use the same configured physical ring periods.
        if not self._cache_group_specs:
            self._cache_group_specs = self._resolve_cache_group_specs(model.config, model.runtime)
        with profile_span("DSparkModelRunner.prepare.load_global_weights", cat="executor"):
            self.load_packed_global_weights()
        with profile_span("DSparkModelRunner.prepare.load_stacked_weights", cat="executor"):
            stacked = self.load_stacked_layer_weights()
            self._retain_stacked_host_weights(stacked)
            del stacked
        if self.speculative:
            # The drafter banks must be resident before the KV-capacity
            # snapshot below, so speculation's extra weights shrink the
            # measured free budget instead of silently overcommitting HBM.
            with profile_span("DSparkModelRunner.prepare.load_drafter_weights", cat="executor"):
                drafter = self.load_drafter_weights()
                self._ensure_shared_host_allocation_before_worker("drafter weights")
                self._drafter_host_weights = dict(drafter.tensors)
                del drafter
        with profile_span("DSparkModelRunner.prepare.final_norm", cat="executor"):
            self._static_final_norm_weight_tensor()
        with profile_span("DSparkModelRunner.prepare.lm_head", cat="executor"):
            self._static_lm_head_weight_tensor()
        with profile_span("DSparkModelRunner.prepare.hc_head", cat="executor"):
            self._hc_head_tensors()
        with profile_span("DSparkModelRunner.prepare.prefill_task_args", cat="executor"):
            from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
                prefill_task_args,
            )

            self._prefill_task_arg_slots = []
            self._prefill_embedding_slots.clear()
            if (self._compiled.prefill is not None and self._compiled.prefill_async
                    and self._compiled.platform == "a2a3"):
                from pypto_serving.model.deepseek_dspark.prefill_activation import (  # noqa: PLC0415
                    PrefillActivationUploads,
                )

                layout = self._compiled.layout
                self._prefill_activation = PrefillActivationUploads(
                    (layout.ranks, layout.prefill_tokens, layout.hidden_size)
                )
            activation = self._prefill_activation
            for slot in range(2 if self._compiled.prefill_async else 1):
                embedding = partial(activation.device_tensor, slot) if activation is not None else None
                task_args = prefill_task_args(self, embedding=embedding)
                task_args.allocate_host_shared(None)
                if activation is None:
                    backing = task_args.tensors["embedding"]
                    backing.zero_()
                    self._prefill_embedding_slots[backing] = PrefillEmbeddingSlot()
                task_args.tensors["grammar_mask"].fill_(-1)
                self._prefill_task_arg_slots.append(task_args)
            self._prefill_task_args = self._prefill_task_arg_slots[0]
            if self._compiled.prefill_capture is not None or self._compiled.prefill_publish is not None:
                from pypto_serving.model.common.runner.buffer_set import (  # noqa: PLC0415
                    shared_empty,
                )

                layout = self._compiled.layout
                self._prefill_prepare_buffers = _DSparkPrefillPrepareBuffers(
                    descriptors=shared_empty(
                        (layout.ranks, layout.prefill_requests, DSPARK_DESCRIPTOR_WIDTH),
                        torch.int32,
                        name="dspark_prefill_prepare_descriptors",
                    ),
                    tail_selectors=shared_empty(
                        (layout.ranks, 4), torch.int32, name="dspark_prefill_tail_selectors"
                    ),
                    bootstrap_descriptors=shared_empty(
                        (layout.ranks, DSPARK_DRAFTER_MAX_BATCH, DSPARK_DESCRIPTOR_WIDTH), torch.int32,
                        name="dspark_bootstrap_descriptors",
                    ),
                )
                self._prefill_descriptor_slots = [self._prefill_prepare_buffers.descriptors]
                if self._compiled.prefill_async and self._compiled.prefill_capture is not None:
                    self._prefill_descriptor_slots.append(shared_empty(
                        tuple(self._prefill_prepare_buffers.descriptors.shape), torch.int32,
                        name="dspark_prefill_prepare_descriptors_s1",
                    ))
        with profile_span("DSparkModelRunner.prepare.decode_task_args", cat="executor"):
            from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
                decode_task_args,
            )

            self._decode_task_args = []
            for _slot in (0, 1):
                task_args = decode_task_args(self)
                task_args.allocate_host_shared(None)
                task_args.tensors["grammar_mask"].fill_(-1)
                if self._compiled.decode_full_fused:
                    task_args.tensors["valid_draft_counts"].fill_(self._compiled.layout.draft_tokens)
                self._decode_task_args.append(task_args)
        self._prepare_default_grammar_args()
        if self.speculative:
            from pypto_serving.model.common.runner.buffer_set import (  # noqa: PLC0415
                shared_empty,
            )
            from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
                drafter_task_args,
                markov_task_args,
            )

            with profile_span("DSparkModelRunner.prepare.drafter_task_args", cat="executor"):
                fused_slots = 2 if self._compiled.decode_full_fused else 1
                self._fused_drafter_task_args = []
                self._fused_markov_task_args = []
                for _slot in range(fused_slots):
                    drafter_args = drafter_task_args(self)
                    drafter_args.allocate_host_shared(None)
                    markov_args = markov_task_args(self)
                    markov_args.allocate_host_shared(None)
                    self._fused_drafter_task_args.append(drafter_args)
                    self._fused_markov_task_args.append(markov_args)
                # Standalone prefill seeding and split-L3 fallback keep using
                # slot zero.  The one-L2 decode path indexes the two lists so
                # a prepared slot remains immutable until output reclaim.
                self._drafter_task_args = self._fused_drafter_task_args[0]
                self._markov_task_args = self._fused_markov_task_args[0]
                # The mirror and staging buffers below must exist before the
                # L3 worker forks: _shared_l3_worker() creates it lazily at
                # the first device-side call, and host-shared tensors
                # allocated after that point never map into the children.
                self._ensure_shared_host_allocation_before_worker("drafter staging buffers")
                if not self._compiled.decode_full_fused:
                    self._drafter_hidden_mirror = shared_empty(
                        (
                            self._compiled.layout.ranks,
                            self._compiled.layout.drafter_context_rows,
                            DSPARK_MAIN_HIDDEN_DIM,
                        ),
                        torch.bfloat16,
                        name="dspark_target_hidden_mirror",
                    )
                ranks = self._compiled.layout.ranks
                local_batch = self._compiled.layout.decode_local_batch
                local_tokens = local_batch * self._compiled.layout.decode_seq
                legacy_accept_scratch = not self._compiled.decode_full_fused
                self._dspark_state_buffers = [
                    _DSparkDeviceStateBuffers(
                        state_slot_ids=shared_empty(
                            (ranks, local_batch), torch.int32, name="dspark_state_slot_ids"
                        ),
                        state_generations=shared_empty(
                            (ranks, local_batch), torch.int32, name="dspark_state_generations"
                        ),
                        sampled_row_offsets=(
                            shared_empty(
                                (ranks, local_batch),
                                torch.int32,
                                name="dspark_sampled_rows",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        hidden_row_offsets=(
                            shared_empty(
                                (ranks, local_batch),
                                torch.int32,
                                name="dspark_hidden_rows",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        accepted_token_ids=shared_empty(
                            (ranks, local_batch, self._compiled.layout.decode_seq),
                            torch.int32,
                            name="dspark_accepted_token_ids",
                        ),
                        accepted_counts=shared_empty(
                            (ranks, local_batch), torch.int32, name="dspark_accepted_counts"
                        ),
                        context_positions=(
                            shared_empty(
                                (ranks, local_tokens),
                                torch.int32,
                                name="dspark_context_positions",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        context_valid=(
                            shared_empty(
                                (ranks, local_tokens),
                                torch.int32,
                                name="dspark_context_valid",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        last_sampled=(
                            shared_empty(
                                (ranks, local_batch),
                                torch.long,
                                name="dspark_last_sampled",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        anchor_positions=(
                            shared_empty(
                                (ranks, local_batch),
                                torch.int32,
                                name="dspark_anchor_positions",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        drafter_row_offsets=(
                            shared_empty(
                                (ranks, local_batch),
                                torch.int32,
                                name="dspark_drafter_rows",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        draft_token_ids=(
                            shared_empty(
                                (ranks, local_batch, self._compiled.layout.draft_tokens),
                                torch.int32,
                                name="dspark_state_draft_token_ids",
                            )
                            if legacy_accept_scratch
                            else None
                        ),
                        group_state_slot_ids=shared_empty(
                            (ranks, self._compiled.layout.decode_batch),
                            torch.int32,
                            name="dspark_group_state_slot_ids",
                        ),
                        group_state_generations=shared_empty(
                            (ranks, self._compiled.layout.decode_batch),
                            torch.int32,
                            name="dspark_group_state_generations",
                        ),
                        group_ori_block_tables=shared_empty(
                            (
                                ranks,
                                self._compiled.layout.decode_batch,
                                DSPARK_DECODE_ORI_TABLE_BLOCKS,
                            ),
                            torch.int32,
                            name="dspark_group_ori_block_tables",
                        ),
                        group_hca_cmp_block_tables=shared_empty(
                            (
                                ranks,
                                self._compiled.layout.decode_batch,
                                self._compiled.layout.hca_cmp_table_blocks,
                            ),
                            torch.int32,
                            name="dspark_group_hca_cmp_block_tables",
                        ),
                        group_csa_cmp_block_tables=shared_empty(
                            (
                                ranks,
                                self._compiled.layout.decode_batch,
                                DSPARK_DECODE_CMP_C4_TABLE_BLOCKS,
                            ),
                            torch.int32,
                            name="dspark_group_csa_cmp_block_tables",
                        ),
                        group_idx_block_tables=shared_empty(
                            (
                                ranks,
                                self._compiled.layout.decode_batch,
                                DSPARK_DECODE_IDX_TABLE_BLOCKS,
                            ),
                            torch.int32,
                            name="dspark_group_idx_block_tables",
                        ),
                        group_hca_state_block_tables=shared_empty(
                            (
                                ranks,
                                self._compiled.layout.decode_batch,
                                self._decode_state_table_depth("hca_state"),
                            ),
                            torch.int32,
                            name="dspark_group_hca_state_block_tables",
                        ),
                        group_csa_state_block_tables=shared_empty(
                            (
                                ranks,
                                self._compiled.layout.decode_batch,
                                self._decode_state_table_depth("csa_state"),
                            ),
                            torch.int32,
                            name="dspark_group_csa_state_block_tables",
                        ),
                        group_csa_inner_state_block_tables=shared_empty(
                            (
                                ranks,
                                self._compiled.layout.decode_batch,
                                self._decode_state_table_depth("csa_state"),
                            ),
                            torch.int32,
                            name="dspark_group_csa_inner_state_block_tables",
                        ),
                    )
                    for _slot in (0, 1)
                ]
                # Allocate/prefault before the owner forks. Final isolated filler
                # IDs are bound after the post-resident cache budget is known.
                for buffers in self._dspark_state_buffers:
                    for name in DSPARK_CACHE_GROUP_NAMES:
                        field_name = {"cmp_c128": "hca_cmp", "cmp_c4": "csa_cmp"}.get(name, name)
                        getattr(buffers, f"group_{field_name}_block_tables").zero_()
                for args in self._decode_task_args:
                    for name in ("hca_cmp_block_table", "csa_cmp_block_table", "csa_idx_block_table"):
                        args.tensors[name].zero_()
                # One shared buffer per dynamic extent, allocated before the
                # worker fork like every other host-shared tensor.
                for extent in self._compiled.layout.drafter_context_buckets:
                    group_extent = self._compiled.layout.tp_size * extent
                    self._drafter_context_staging[extent] = {
                        "context_group_position_ids": shared_empty(
                            (ranks, group_extent),
                            torch.int32,
                            name=f"dspark_ctx_positions_{extent}",
                        ),
                        "context_group_slot_mapping": shared_empty(
                            (ranks, DSPARK_DRAFT_LAYERS, group_extent),
                            torch.int64,
                            name=f"dspark_ctx_slots_{extent}",
                        ),
                        "context_group_freqs_cos": shared_empty(
                            (ranks, group_extent, DSPARK_ROPE_HEAD_DIM),
                            torch.bfloat16,
                            name=f"dspark_ctx_cos_{extent}",
                        ),
                        "context_group_freqs_sin": shared_empty(
                            (ranks, group_extent, DSPARK_ROPE_HEAD_DIM),
                            torch.bfloat16,
                            name=f"dspark_ctx_sin_{extent}",
                        ),
                    }
                self._fused_drafter_block_tables = []
                self._fused_drafter_rope_candidates = []
                for slot in range(fused_slots):
                    block_tables = {
                        padded_batch: shared_empty(
                            (
                                ranks,
                                DSPARK_DRAFT_LAYERS,
                                padded_batch,
                                DSPARK_DRAFTER_TABLE_BLOCKS,
                            ),
                            torch.int32,
                            name=f"dspark_block_tables_s{slot}_{padded_batch}",
                        )
                        for padded_batch in DSPARK_DRAFTER_BATCHES
                    }
                    rope_candidates = (
                        {}
                        if self._compiled.decode_full_fused
                        else {
                            name: shared_empty(
                                (
                                    ranks,
                                    self._compiled.layout.decode_local_batch,
                                    DSPARK_DRAFTER_ROPE_CANDIDATE_ROWS,
                                    DSPARK_ROPE_HEAD_DIM,
                                ),
                                torch.bfloat16,
                                name=f"dspark_s{slot}_{name}",
                            )
                            for name in (
                                "rope_cos_candidates",
                                "rope_sin_candidates",
                            )
                        }
                    )
                    self._fused_drafter_block_tables.append(block_tables)
                    for table in block_tables.values():
                        self._drafter_table_rows[id(table)] = DrafterTableRows(
                            table, self._drafter_layer_patterns, DSPARK_DRAFTER_FILLER_BLOCK_BASE,
                        )
                    self._fused_drafter_rope_candidates.append(rope_candidates)
                self._drafter_block_table_staging = self._fused_drafter_block_tables[0]
                self._drafter_rope_candidates = self._fused_drafter_rope_candidates[0]
        with profile_span("DSparkModelRunner.upload_resident_weights", cat="executor"):
            logger.info("DSpark initializing device worker for resident weight upload")
            self._materialize_resident_weights()
        if self._prefill_activation is not None:
            self._prefill_activation.start(
                self._shared_l3_worker(), self._alloc_empty_stacked_tensor, platform=self._compiled.platform,
            )
        logger.info("DSpark resident weights uploaded; allocating decode workspaces")
        if self._eplb is not None:
            self._eplb.prepare(
                self._shared_l3_worker(), self._stacked_device_weights,
                self._compiled.eplb_transfer,
            )
        # Decode preparation runs on the Host lane while the preceding mixed
        # prefill/decode step may still be executing.  Materialize every
        # decode workspace before the server becomes ready: TaskArgs binding
        # in the steady pipeline must only look up resident tensors, never
        # issue unordered device-control allocations beside an in-flight run.
        with profile_span("DSparkModelRunner.prepare.decode_scratch", cat="executor"):
            self._materialize_decode_scratch()
        if self.speculative:
            # Materialize the persistent drafter device buffers before the
            # KV-capacity free-memory snapshot: they are resident for the
            # worker's whole lifetime, so lazy first-draft allocation would
            # OOM outside the cache-allocation retry path.  This must run
            # after every host-shared allocation above: the first device
            # access creates and forks the L3 worker, and a staging buffer
            # allocated past that point is shm-backed yet unmapped in the
            # children -- the first drafter dispatch then SMMU-faults
            # reading it.
            from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
                drafter_scratch_specs,
            )

            with profile_span("DSparkModelRunner.prepare.drafter_scratch", cat="executor"):
                for name, (shape, dtype) in drafter_scratch_specs(
                    self._compiled.layout
                ).items():
                    self._alloc_zeroed_stacked_tensor(name, shape, dtype, scope="drafter")
                self._materialize_dspark_device_state_tokens()
                self._materialize_dspark_device_state_meta()
                self._alloc_zeroed_stacked_tensor(
                    "device_state_target_hidden",
                    (
                        self._compiled.layout.ranks,
                        self._compiled.layout.drafter_context_rows,
                        DSPARK_MAIN_HIDDEN_DIM,
                    ),
                    torch.bfloat16,
                    scope="drafter",
                )
        if self._compiled.bootstrap_one_l2 is not None:
            self._bootstrap_one_l2_args = self._bind_one_l2_bootstrap_args()
        self._l3_shared_buffers_ready = True

    def _ensure_shared_host_allocation_before_worker(self, name: str) -> None:
        if self._l3_worker is not None:
            raise RuntimeError(
                f"DSpark shared host buffer '{name}' must be allocated before the L3 worker starts"
            )

    def _hc_head_tensors(self) -> dict[str, torch.Tensor]:
        """Rank-replicated hc_head weights for the output collapse."""
        if self._hc_head_buffers is not None:
            return self._hc_head_buffers
        self._ensure_shared_host_allocation_before_worker("hc_head weights")
        global_weights = self.load_packed_global_weights()
        ranks = self._compiled.layout.ranks

        def rank_stack(tensor: torch.Tensor) -> torch.Tensor:
            return (
                tensor.unsqueeze(0)
                .expand(ranks, *tensor.shape)
                .contiguous()
            )

        buffers = {
            "hc_head_fn": self._static_device_tensor(
                rank_stack(global_weights.hc_head_fn.to(torch.float32).contiguous().cpu())
            ),
            "hc_head_scale": self._static_device_tensor(
                rank_stack(global_weights.hc_head_scale.to(torch.float32).contiguous().cpu())
            ),
            "hc_head_base": self._static_device_tensor(
                rank_stack(global_weights.hc_head_base.to(torch.float32).contiguous().cpu())
            ),
        }
        self._hc_head_buffers = buffers
        return buffers

    def _static_weight(self, name: str) -> torch.Tensor:
        """Return one upload-once static weight shared by both dispatch classes."""
        if name == "hc_head_fn":
            return self._hc_head_tensors()[name]
        if name in ("hc_head_scale", "hc_head_base"):
            return self._hc_head_tensors()[name]
        if name == "final_norm_w":
            return self._static_final_norm_weight_tensor()
        if name == "lm_head_weight":
            return self._static_lm_head_weight_tensor()
        raise KeyError(name)

    def _static_final_norm_weight_tensor(self) -> torch.Tensor:
        if self._static_final_norm_weight is None:
            global_weights = self.load_packed_global_weights()
            self._ensure_shared_host_allocation_before_worker("final_norm_w")
            final_norm_w = global_weights.final_norm_weight.to(torch.bfloat16).contiguous().cpu()
            self._static_final_norm_weight = self._static_device_tensor(
                self._rank_stack(final_norm_w)
            )
        return self._static_final_norm_weight

    def _static_lm_head_weight_tensor(self) -> torch.Tensor | StackedDeviceTensor:
        """One TP vocab shard per rank: rank r consumes shard ``r % tp``."""
        if self._static_lm_head_device_weight is not None:
            return self._static_lm_head_device_weight
        if self._static_lm_head_weight is None:
            global_weights = self.load_packed_global_weights()
            self._ensure_shared_host_allocation_before_worker("lm_head_weight")
            from pypto_serving.model.common.weights.nz import pack_nz  # noqa: PLC0415

            # NZ-block the whole [tp, vocab_per_rank, hidden] tensor once: the exact-vocab
            # slice it already went through cuts into the row axis NZ packs (so that slice
            # had to come first), while everything below only indexes the leading axis,
            # which NZ blocking commutes with -- each TP shard blocks as an independent
            # unit either way, and one pass avoids a packed copy per rank.
            packed = pack_nz(global_weights.lm_head_weight.to(torch.bfloat16).contiguous().cpu())
            tp_size = packed.shape[0]
            ranks = self._compiled.layout.ranks
            rank_shards = [packed[rank % tp_size] for rank in range(ranks)]
            self._static_lm_head_weight = self._static_device_tensor(
                torch.stack(rank_shards, dim=0).contiguous()
            )
        return self._static_lm_head_weight

    def _materialize_lm_head_device_weight(self, worker: Any) -> StackedDeviceTensor:
        """Upload the shared TP LM-head shards once for target and drafter use."""
        stacked = self._static_lm_head_device_weight
        if stacked is not None:
            return stacked
        host = self._static_lm_head_weight
        if host is None:
            raise RuntimeError("DSpark LM-head Host shards are not staged")
        with profile_span("DSparkModelRunner.upload_lm_head", cat="executor"):
            stacked = worker.alloc_stacked_tensor(host)
        self._static_lm_head_device_weight = stacked
        self._static_lm_head_weight = None
        return stacked

    @staticmethod
    def _static_device_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cpu":
            raise ValueError("worker-resident tensor must be on CPU")
        if not tensor.is_contiguous():
            raise ValueError("worker-resident tensor must be contiguous")
        if not tensor.is_shared():
            tensor = tensor.share_memory_()
        return tensor

    def _rank_stack(self, tensor: torch.Tensor) -> torch.Tensor:
        ranks = self._compiled.layout.ranks
        return tensor.unsqueeze(0).expand(ranks, *tensor.shape).contiguous()

    def _materialize_resident_weights(self) -> None:
        """Upload inherited weights once and release parent host references."""
        worker = self._shared_l3_worker()
        if self._stacked_device_weights is None:
            host_weights = self._stacked_host_weights
            if not host_weights:
                raise RuntimeError("DSpark stacked Host weights are not retained")
            with profile_span("DSparkModelRunner.upload_resident_weights", cat="executor"):
                logger.info("DSpark uploading target weights")
                self._stacked_device_weights = self._upload_weight_group(worker, host_weights)
            self._stacked_host_weights = None
        if self._compiled.prefill is not None and self._stacked_prefill_device_weights is None:
            host_weights = self._stacked_prefill_host_weights
            if not host_weights:
                raise RuntimeError("DSpark prefill HC Host weights are not retained")
            with profile_span("DSparkModelRunner.upload_prefill_hc", cat="executor"):
                logger.info("DSpark uploading prefill HC weights")
                self._stacked_prefill_device_weights = self._upload_weight_group(
                    worker, host_weights
                )
            self._stacked_prefill_host_weights = None
        if self.speculative and self._drafter_device_weights is None:
            host_weights = self._drafter_host_weights
            if not host_weights:
                raise RuntimeError("DSpark drafter host weights are not retained")
            with profile_span("DSparkModelRunner.upload_drafter_weights", cat="executor"):
                logger.info("DSpark uploading drafter weights")
                self._drafter_device_weights = self._upload_weight_group(worker, host_weights)
            self._drafter_host_weights = None
        self._materialize_embedding_device_weight()
        self._materialize_lm_head_device_weight(worker)
        if self._compiled.decode_full_fused:
            self._materialize_dspark_rope_tables()
        for task_args in (*self._prefill_task_arg_slots, *self._decode_task_args):
            if task_args is not None:
                task_args.allocate_device(worker, None)
        if self._compiled.prefill is not None and self._prefill_hc_workspace is None:
            # Prefill dispatches fence earlier device work before reusing scratch.
            # Tail capture consumes the separate dspark_target_hidden output.
            layout = self._compiled.layout
            self._prefill_hc_workspace = alloc_device_buffer(
                worker, (layout.ranks, layout.prefill_tokens, DSPARK_HC_MULT, layout.hidden_size),
                torch.float32, stacked=True,
            )
        for marker in self._default_grammar_args.values():
            resolve_l3_arg(worker, marker, self._l3_static_tensors)
        if self._compiled.prefill_publish is not None:
            tensor = self._prefill_task_args.tensors["sampled_ids"]
            self._prefill_prepared_device["sampled_ids"] = self._alloc_zeroed_stacked_tensor(
                "sampled_ids", tuple(tensor.shape), tensor.dtype, scope="prefill_prepare"
            )
        if self._compiled.prefill_capture is not None:
            ranks = self._compiled.layout.ranks
            for name, shape, dtype in (
                ("hidden", (ranks, self._compiled.layout.decode_batch, DSPARK_SLIDING_WINDOW,
                            DSPARK_MAIN_HIDDEN_DIM), torch.bfloat16),
                ("positions", (ranks, self._compiled.layout.decode_batch, DSPARK_SLIDING_WINDOW), torch.int32),
                ("context", (ranks, max(self._compiled.layout.drafter_context_rows,
                                       DSPARK_DRAFTER_BATCHES[0] * DSPARK_SLIDING_WINDOW
                                       // self._compiled.layout.tp_size),
                             DSPARK_MAIN_HIDDEN_DIM), torch.bfloat16),
            ):
                if name != "context" or self.speculative:
                    self._alloc_zeroed_stacked_tensor(name, shape, dtype, scope="prefill_state")
        if self._compiled.prefill_publish is not None:
            ranks = self._compiled.layout.ranks
            for name, shape, dtype in (
                ("next_prefill_tokens", (ranks, DSPARK_DRAFTER_MAX_BATCH), torch.int64),
                ("draft_token_ids", (ranks, DSPARK_DRAFTER_MAX_BATCH, self._compiled.layout.draft_tokens), torch.int32),
                ("confidence_probs", (ranks, DSPARK_DRAFTER_MAX_BATCH, self._compiled.layout.draft_tokens), torch.float32),
            ):
                self._alloc_zeroed_stacked_tensor(name, shape, dtype, scope="bootstrap")
        if self._compiled.bootstrap_metadata is not None:
            from pypto_serving.model.deepseek_dspark.task_args import bootstrap_metadata_specs

            for name, (shape, dtype) in bootstrap_metadata_specs(self._compiled.layout).items():
                self._alloc_zeroed_stacked_tensor(name, shape, dtype, scope="bootstrap_meta")
        worker.release_inherited_host_tensor_refs()

    @staticmethod
    def _upload_weight_group(
        worker: Any,
        host_weights: dict[str, torch.Tensor],
    ) -> dict[str, StackedDeviceTensor]:
        device_weights: dict[str, StackedDeviceTensor] = {}
        try:
            for name, tensor in host_weights.items():
                if tensor.nbytes >= 1 << 30:
                    logger.info("DSpark uploading %s (%.2f GiB across ranks)", name, tensor.nbytes / (1 << 30))
                device_weights[name] = worker.alloc_stacked_tensor(tensor)
        except Exception:
            for tensor in device_weights.values():
                worker.free_stacked_tensor(tensor)
            raise
        return device_weights

    def _inherited_host_weights(self) -> list[torch.Tensor]:
        """Return host weights that must be visible at worker fork."""
        tensors: list[torch.Tensor] = []
        if self._eplb is not None:
            tensors.extend(self._eplb.inherited_tensors())
        if self._stacked_host_weights:
            tensors.extend(self._stacked_host_weights.values())
        if self._stacked_prefill_host_weights:
            tensors.extend(self._stacked_prefill_host_weights.values())
        if self._drafter_host_weights:
            tensors.extend(self._drafter_host_weights.values())
        global_weights = getattr(self, "_global_weights", None)
        if global_weights is not None:
            tensors.append(global_weights.embed_weight)
        return tensors

    def _materialize_embedding_device_weight(self) -> StackedDeviceTensor:
        """Upload one full embedding table to every rank."""
        stacked = self._embedding_device_weight
        if stacked is not None:
            return stacked
        source = self.load_packed_global_weights().embed_weight
        if (
            source.device.type != "cpu"
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(
                "DSpark embedding weight must be contiguous BF16 CPU storage before worker fork"
            )
        worker = self._shared_l3_worker()
        worker_ids = tuple(range(self._compiled.layout.ranks))
        shards = []
        try:
            for worker_id in worker_ids:
                shards.append(
                    worker.alloc_tensor(
                        source.shape, source.dtype, init=source, worker_id=worker_id
                    )
                )
        except Exception:
            for shard, worker_id in zip(shards, worker_ids, strict=False):
                worker.free_tensor(shard, worker_id=worker_id)
            raise
        stacked = StackedDeviceTensor(
            shards,
            (self._compiled.layout.ranks, *source.shape),
            worker_ids,
        )
        self._embedding_device_weight = stacked
        return stacked

    def _materialize_dspark_rope_tables(self) -> dict[str, StackedDeviceTensor]:
        """Upload the three full RoPE profiles consumed by device-side prepare."""
        tables = self._dspark_rope_device_tables
        if tables is not None:
            return tables
        rope = self._require_rope_tables()
        sources = {
            "swa_rope_cos_table": rope.swa_cos,
            "swa_rope_sin_table": rope.swa_sin,
            "ratio4_rope_cos_table": rope.ratio4_cos,
            "ratio4_rope_sin_table": rope.ratio4_sin,
            "ratio128_rope_cos_table": rope.ratio128_cos,
            "ratio128_rope_sin_table": rope.ratio128_sin,
        }
        worker = self._shared_l3_worker()
        worker_ids = tuple(range(self._compiled.layout.ranks))
        materialized: dict[str, StackedDeviceTensor] = {}
        allocated: list[tuple[Any, int]] = []
        try:
            for name, source in sources.items():
                source = source.to(device="cpu", dtype=torch.bfloat16).contiguous()
                shards = []
                for worker_id in worker_ids:
                    shard = worker.alloc_tensor(
                        source.shape,
                        source.dtype,
                        init=source,
                        worker_id=worker_id,
                    )
                    shards.append(shard)
                    allocated.append((shard, worker_id))
                materialized[name] = StackedDeviceTensor(
                    shards,
                    (self._compiled.layout.ranks, *source.shape),
                    worker_ids,
                )
        except Exception:
            for shard, worker_id in allocated:
                worker.free_tensor(shard, worker_id=worker_id)
            raise
        self._dspark_rope_device_tables = materialized
        return materialized

    def _alloc_zeroed_stacked_tensor(
        self,
        name: str,
        full_shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        scope: str = "",
        init_value: int = 0,
    ) -> StackedDeviceTensor:
        """Allocate scratch on every rank, zeroed unless given a fixed fill.

        ``scope`` separates the two dispatch classes: the generated host
        orchestration sub-slices these tensors at their bound dynamic extents
        (whole-shard only on a ``StackedDeviceTensor``), so a name shared by
        prefill and decode must not resolve to one buffer when their extents
        differ (8192-token prefill staging vs the 128-row decode tile).
        """
        key = (scope, name)
        stacked = self._device_scratch.get(key)
        if stacked is not None:
            if tuple(stacked.full_shape) != tuple(int(dim) for dim in full_shape):
                raise ValueError(
                    f"DSpark scratch buffer {name!r} in scope {scope!r} already allocated as "
                    f"{tuple(stacked.full_shape)}, requested {tuple(full_shape)}"
                )
            return stacked
        worker = self._shared_l3_worker()
        worker_ids = tuple(range(self._compiled.layout.ranks))
        shards = []
        allocation_options = (self.runtime_extension.allocation_options(scope, name)
                              if self.runtime_extension is not None else {})
        initial_shard = torch.full(full_shape[1:], init_value, dtype=dtype)
        try:
            for worker_id in worker_ids:
                shards.append(
                    worker.alloc_tensor(
                        full_shape[1:], dtype, init=initial_shard,
                        worker_id=worker_id, **allocation_options,
                    )
                )
        except Exception:
            for shard, worker_id in zip(shards, worker_ids, strict=False):
                worker.free_tensor(shard, worker_id=worker_id)
            raise
        stacked = StackedDeviceTensor(shards, full_shape, worker_ids)
        self._device_scratch[key] = stacked
        return stacked

    def _materialize_decode_scratch(self) -> None:
        """Allocate every decode workspace before asynchronous serving starts."""
        from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
            decode_scratch_specs,
        )

        for name, (shape, dtype) in decode_scratch_specs(
            self._compiled.layout
        ).items():
            self._alloc_zeroed_stacked_tensor(name, shape, dtype, scope="decode")

    def _alloc_empty_stacked_tensor(
        self,
        full_shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        exportable: bool = False,
    ) -> StackedDeviceTensor:
        """Allocate an uninitialized shard directly on every chip worker."""
        worker = self._shared_l3_worker()
        worker_ids = tuple(range(self._compiled.layout.ranks))
        shards: list[Any] = []
        try:
            for worker_id in worker_ids:
                options = {"exportable": True} if exportable else {}
                shards.append(worker.alloc_tensor(full_shape[1:], dtype, worker_id=worker_id, **options))
        except Exception:
            for shard, worker_id in zip(shards, worker_ids, strict=False):
                worker.free_tensor(shard, worker_id=worker_id)
            raise
        return StackedDeviceTensor(shards, full_shape, worker_ids)

    def _device_cache_values(self) -> dict[str, StackedDeviceTensor]:
        """Return the worker-resident cache pools by kernel argument name.

        Both dispatch classes share the same physical pools under their own
        ABI names (prefill ``kv_cache``/``idx_kv_*`` vs decode
        ``raw_kv_pool``/``csa_idx_kv_*``), so the aliases all resolve here.
        """
        cache = self._materialize_decode_device_cache()
        return {
            "kv_cache": cache["kv_cache"],
            "raw_kv_pool": cache["kv_cache"],
            "hca_cmp_kv": cache["hca_cmp_kv"],
            "csa_cmp_kv": cache["csa_cmp_kv"],
            "idx_kv_cache": cache["idx_kv_cache"],
            "idx_kv_scale": cache["idx_kv_scale"],
            "csa_idx_kv_cache": cache["idx_kv_cache"],
            "csa_idx_kv_scale": cache["idx_kv_scale"],
            "hca_compress_state": cache["hca_compress_state"],
            "csa_compress_state": cache["csa_compress_state"],
            "csa_inner_compress_state": cache["csa_inner_compress_state"],
        }

    def _materialize_decode_device_cache(self) -> dict[str, StackedDeviceTensor]:
        """Allocate the replicated per-group cache shards on each NPU."""
        cache = self._decode_device_cache
        if cache is not None:
            return cache
        layout = self._compiled.layout

        def packed(name: str, layers: int, rows: int, tail: tuple[int, ...], dtype):
            return (
                layout.ranks,
                layers * self._physical_cache_num_blocks(name),
                rows,
                *tail,
            ), dtype

        shapes = {
            "kv_cache": packed(
                "ori", DSPARK_FWD_NUM_LAYERS, layout.block_size, (1, DSPARK_HEAD_DIM),
                torch.bfloat16,
            ),
            "hca_cmp_kv": packed(
                "cmp_c128", DSPARK_HCA_NUM_LAYERS, DSPARK_HCA_CMP_STORAGE_BLOCK_SIZE,
                (1, DSPARK_HEAD_DIM),
                torch.bfloat16,
            ),
            "csa_cmp_kv": packed(
                "cmp_c4", DSPARK_CSA_NUM_LAYERS, layout.block_size, (1, DSPARK_HEAD_DIM),
                torch.bfloat16,
            ),
            "idx_kv_cache": packed(
                "idx", DSPARK_CSA_NUM_LAYERS, layout.block_size, (1, DSPARK_IDX_HEAD_DIM),
                torch.int8,
            ),
            "idx_kv_scale": packed(
                "idx", DSPARK_CSA_NUM_LAYERS, layout.block_size, (1, 1), torch.float32
            ),
            "hca_compress_state": packed(
                "hca_state",
                DSPARK_HCA_NUM_LAYERS,
                DSPARK_C128_STATE_PAGE_TOKENS,
                (DSPARK_HCA_STATE_DIM,),
                torch.float32,
            ),
            "csa_compress_state": packed(
                "csa_state",
                DSPARK_CSA_NUM_LAYERS,
                DSPARK_C4_STATE_PAGE_TOKENS,
                (DSPARK_CSA_STATE_DIM,),
                torch.float32,
            ),
            "csa_inner_compress_state": packed(
                "csa_inner_state",
                DSPARK_CSA_NUM_LAYERS,
                DSPARK_C4_STATE_PAGE_TOKENS,
                (DSPARK_CSA_INNER_STATE_DIM,),
                torch.float32,
            ),
        }
        cache = {}
        allocation_options = (self.runtime_extension.allocation_options("cache")
                              if self.runtime_extension is not None else {})
        try:
            for name, (shape, dtype) in shapes.items():
                cache[name] = self._alloc_empty_stacked_tensor(shape, dtype, **allocation_options)
        except Exception:
            for tensor in cache.values():
                self._l3_worker.free_stacked_tensor(tensor)
            raise
        self._decode_device_cache = cache
        return cache

    def _free_device_caches(self) -> None:
        worker = self._l3_worker
        if worker is None:
            self._decode_device_cache = None
            return
        if self._decode_device_cache is not None:
            for tensor in self._decode_device_cache.values():
                worker.free_stacked_tensor(tensor)
        self._decode_device_cache = None

    def _shared_l3_worker(self) -> Any:
        worker = self._l3_worker
        if worker is None:
            compiled_callables = self._compiled.l3_callables()
            if not compiled_callables:
                raise RuntimeError("DSpark L3 callables are not compiled")
            from pypto.runtime import DistributedWorker  # noqa: PLC0415

            compiled = [callable_spec.compiled for callable_spec in compiled_callables]
            with profile_span(
                "DSparkModelRunner.create_persistent_l3_worker",
                cat="executor",
                args={"callable_count": len(compiled)},
            ):
                worker_kwargs: dict[str, Any] = {
                    "persistent": True,
                    "inherited_host_tensors": self._inherited_host_weights(),
                }
                run_config = getattr(self, "_l3_run_config", None)
                profiles = [run_config, getattr(self, "_decode_run_config", None),
                            getattr(self, "_drafter_run_config", None), getattr(self, "_markov_run_config", None)]
                if self._eplb is not None:
                    profiles.append(self._eplb.run_config)
                heaps = []
                for profile in profiles:
                    heap = getattr(profile, "ring_heap", None)
                    if heap is not None:
                        heaps.append([heap] * 4 if isinstance(heap, int) else list(heap))
                if heaps:
                    from pypto.runtime import RunConfig  # noqa: PLC0415

                    # Prewarm a covering arena before reading free HBM, rather
                    # than leaving a larger Decode profile for first dispatch.
                    covering_heap = [max(values) for values in zip(*heaps, strict=True)]
                    run_config = replace(run_config or RunConfig(), ring_heap=covering_heap)
                    for attr in ("_decode_run_config", "_drafter_run_config", "_markov_run_config"):
                        profile = getattr(self, attr, None)
                        if profile is not None and getattr(profile, "ring_heap", None) != covering_heap:
                            setattr(self, attr, replace(profile, ring_heap=covering_heap))
                if run_config is not None:
                    worker_kwargs["config"] = run_config
                worker = DistributedWorker(compiled, **worker_kwargs)
            self._l3_worker = worker
            if self.runtime_extension is not None:
                self.runtime_extension.worker_ready()
        return worker

    def _submit_l3(self, callable_spec, *args, config=None):
        guard = getattr(self.runtime_extension, "before_compute", None)
        if callable(guard):
            guard()
        context = None
        if self._eplb is not None:
            self._eplb.check_healthy()
            if callable_spec is self._compiled.prefill or callable_spec is self._compiled.decode:
                phase = "prefill" if callable_spec is self._compiled.prefill else "decode"
                run_config = config if config is not None else self._l3_run_config
                record = not bool(getattr(run_config, "enable_chip_swimlane", 0))
                param_names = callable_param_names(callable_spec)
                if param_names:
                    load_index = param_names.index("eplb_load")
                    control_index = param_names.index("eplb_control")
                else:
                    load_index, control_index = len(args) - 2, len(args) - 1
                context = self._eplb.begin(phase, args[load_index], args[control_index], record=record)
                if not context.record_enabled:
                    args = (*args[:load_index], self._eplb.unrecorded_output, *args[load_index + 1:])
        try:
            dispatch = super()._submit_l3(callable_spec, *args, config=config)
        except BaseException:
            if context is not None:
                self._eplb.complete(context, success=False)
            raise
        if context is not None:
            with self._eplb_pending_lock:
                self._eplb_pending[id(dispatch)] = context
        return dispatch

    def _consume_eplb_dispatch(self, dispatch, *, success=True):
        if self._eplb is None:
            return
        with self._eplb_pending_lock:
            context = self._eplb_pending.pop(id(dispatch), None)
        if context is not None:
            self._eplb.complete(context, success=success)

    def _run_l3(self, callable_spec, *args, config=None):
        guard = getattr(self.runtime_extension, "before_compute", None)
        if callable(guard):
            guard()
        if self._eplb is None:
            return super()._run_l3(callable_spec, *args, config=config)
        dispatch = self._submit_l3(callable_spec, *args, config=config)
        try:
            dispatch.wait()
        except BaseException:
            self._consume_eplb_dispatch(dispatch, success=False)
            raise
        self._consume_eplb_dispatch(dispatch)

    def take_ready_eplb_plan(self):
        return None if self._eplb is None else self._eplb.take_ready_plan()

    def validate_eplb_plan(self, plan):
        if self._eplb is None:
            raise RuntimeError("EPLB is not enabled")
        self._eplb.validate(plan)

    def apply_eplb_plan(self, plan):
        self.validate_eplb_plan(plan)
        with self._eplb_pending_lock:
            if self._eplb_pending:
                raise RuntimeError("EPLB maintenance requires all target outputs to be reclaimed")
        with self._pending_prefill_dispatch_lock, self._pending_decode_dispatch_lock:
            if self._pending_prefill_dispatches or self._pending_decode_dispatches:
                raise RuntimeError("EPLB maintenance encountered outstanding model dispatches")
        with profile_span("DSparkModelRunner.eplb.maintenance", cat="eplb",
                          args={"generation": plan.target.generation, "payload_bytes": plan.payload_bytes}):
            self._eplb.apply(self._shared_l3_worker(), self._stacked_device_weights,
                             self._compiled.eplb_transfer, plan)

    # ------------------------------------------------------------------
    # prefill
    # ------------------------------------------------------------------
    def execute_step(
        self,
        model: RuntimeModel,
        batch: PrefillBatch | DecodeBatch,
        *,
        prepared: object | None = None,
        asynchronous: bool = False,
    ) -> PrefillResult | DecodeResult | object:
        """Dispatch both phases against the same request-state ownership boundary."""
        if isinstance(batch, PrefillBatch):
            if prepared is not None or asynchronous:
                raise ValueError("Prefill steps cannot consume a prepared decode plan")
            return self._execute_prefill_step(model, batch)
        if not isinstance(batch, DecodeBatch):
            raise TypeError("DSpark execute_step requires a PrefillBatch or DecodeBatch")
        if asynchronous:
            if prepared is None:
                raise ValueError("Asynchronous decode requires a prepared plan")
            return self._dispatch_prepared_decode_step(model, batch, prepared)
        if prepared is not None:
            return self._execute_prepared_decode_step(model, batch, prepared)
        return self._execute_decode_step(model, batch)

    def run_prefill(self, model: RuntimeModel, batch: PrefillBatch) -> PrefillResult:
        if self._compiled.prefill_async:
            self._wait_for_pending_prefill_dispatches()
        return self._execute_prefill_step(model, batch)

    def run_prefill_in_slot(
        self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int,
        prepared: DSparkPreparedPrefillPlan | None = None,
        staged_embedding: _StagedPrefillEmbedding | None = None,
        mixed_descriptors: _MixedPrefillDescriptors | None = None,
    ) -> PrefillResult:
        if not self._compiled.prefill_async or buffer_slot not in (0, 1):
            raise ValueError("DSpark synchronous fallback needs an owned async prefill slot")
        return self._execute_prefill_step(
            model, batch, buffer_slot=buffer_slot, prepared=prepared,
            staged_embedding=staged_embedding, mixed_descriptors=mixed_descriptors,
        )

    def supports_mixed_prefill_descriptors(self, model: RuntimeModel) -> bool:
        return (self._compiled.prefill is not None and self._compiled.prefill_async
                and self.speculative and self._needs_source_tail_capture is None
                and torch.device(model.runtime.device).type == "cpu")

    @torch.inference_mode()
    def lower_mixed_prefill_descriptors(
        self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int,
    ) -> _MixedPrefillDescriptors:
        """Lower private tensors without gathering embeddings or binding leases."""
        inputs = self._lower_prefill_inputs(model, batch, defer_state=True, defer_embeddings=True)
        return _MixedPrefillDescriptors(buffer_slot, batch, inputs)

    @torch.inference_mode()
    def stage_prefill_embedding_in_slot(
        self, model: RuntimeModel, scheduled: Sequence, *, buffer_slot: int,
    ) -> _StagedPrefillEmbedding | None:
        """Pack and, on A2/A3, upload the leased embedding slot."""
        weight = self._compiled.embedding_weight
        if (not self._compiled.prefill_async or not self._l3_shared_buffers_ready
                or self._l3_worker is None or self.runtime_extension is not None
                or weight is None or weight.device.type != "cpu" or weight.dtype != torch.bfloat16
                or weight.ndim != 2 or weight.shape[1] != model.config.hidden_size
                or torch.device(model.runtime.device).type != "cpu"):
            return None
        activation = self._prefill_activation
        if activation is not None:
            backing = activation.host
            slot = activation.embeddings[buffer_slot]
        else:
            backing = self._prefill_task_arg_slots[buffer_slot].tensors["embedding"]
            slot = self._prefill_embedding_slots.get(backing)
        if slot is None or not slot.can_stage_early:
            return None
        layout = self._compiled.layout
        groups = tuple(item.cache_partition for item in scheduled)
        if not groups or any(group is None or not 0 <= group < layout.partitions for group in groups):
            return None
        lengths = tuple(len(item.chunk_tokens) for item in scheduled)
        if any(length <= 0 for length in lengths):
            return None
        group_lengths = [0] * layout.partitions
        offsets = []
        source_offsets = []
        source = 0
        for group, length in zip(groups, lengths, strict=True):
            offsets.append(group_lengths[group])
            group_lengths[group] += length
            source_offsets.append(source)
            source += length
        rows = self._prefill_kernel_tokens(max(group_lengths))
        view = (activation.staging_view(buffer_slot, rows) if activation is not None
                else self._packed_host_prefix(backing, rows))
        token_ids = torch.tensor([token for item in scheduled for token in item.chunk_tokens], dtype=torch.long,
                                 device="cpu")
        embeddings = weight.index_select(0, token_ids)
        padding, packed_offsets = tuple(group_lengths), tuple(offsets)
        with profile_span("DSparkModelRunner.prefill.stage_embeddings_ingress", cat="executor"):
            slot.stage(view, padding, groups, packed_offsets, embeddings.split(lengths))
            if activation is not None:
                activation.upload(buffer_slot, rows)
        return _StagedPrefillEmbedding(
            slot, slot.revision, weight, tuple(item.request_id for item in scheduled),
            tuple(item.num_computed_tokens for item in scheduled), lengths, groups, packed_offsets,
            tuple(source_offsets), padding, rows, token_ids, embeddings,
        )

    def prepare_prefill(
        self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int,
    ) -> DSparkPreparedPrefillPlan:
        """Lower Host metadata into one owned slot without reading device state."""
        if not self._compiled.prefill_async or buffer_slot not in (0, 1):
            raise RuntimeError("Async DSpark prefill requires one of two prepared slots")
        with self._pending_prefill_dispatch_lock:
            if buffer_slot in self._pending_prefill_dispatches:
                raise RuntimeError(f"Cannot prepare prefill buffer {buffer_slot} while its dispatch is pending")
        with profile_span("DSparkModelRunner.prefill.prepare_early", cat="executor"):
            inputs = self._lower_prefill_inputs(model, batch, defer_state=True)
            self._stage_prefill_inputs(inputs, task_args=self._prefill_task_arg_slots[buffer_slot])
        return DSparkPreparedPrefillPlan(
            buffer_slot=buffer_slot, inputs=inputs, request_ids=tuple(batch.request_ids),
            chunk_starts=tuple(batch.chunk_starts), chunk_lens=tuple(batch.chunk_lens),
            prompt_lens=tuple(batch.prompt_lens),
            token_ids=batch.token_ids.clone(),
            groups=tuple(batch.cache_partitions),
            blocks=tuple(self._normalize_group_block_ids(batch.block_ids_by_group,
                                                           actual_batch=len(batch.request_ids))),
        )

    @staticmethod
    def _owned_prefill_fields(batch: PrefillBatch) -> tuple[list, ...]:
        return (batch.request_ids, batch.chunk_starts, batch.chunk_lens,
                batch.prompt_lens, batch.cache_partitions)

    @staticmethod
    def _prefill_host_stamp(tensor: torch.Tensor) -> tuple[object, ...]:
        return (tensor.untyped_storage()._cdata, tensor.data_ptr(), tensor.dtype,
                tensor.shape, tensor.stride(), tensor.storage_offset())

    @classmethod
    def _prefill_token_stamp(cls, tensor: torch.Tensor) -> tuple[object, ...]:
        if (type(tensor) is not torch.Tensor or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or tensor.is_shared()):
            raise ValueError("Unsupported owned prefill token backing")
        return (id(tensor), tensor._version, *cls._prefill_host_stamp(tensor))

    @staticmethod
    def _prefill_identity_matches(batch: PrefillBatch, prepared: DSparkPreparedPrefillPlan) -> bool:
        return (tuple(batch.request_ids) == prepared.request_ids
                and tuple(batch.chunk_starts) == prepared.chunk_starts
                and tuple(batch.chunk_lens) == prepared.chunk_lens
                and tuple(batch.prompt_lens) == prepared.prompt_lens
                and torch.equal(batch.token_ids, prepared.token_ids)
                and tuple(batch.cache_partitions) == prepared.groups)

    def try_prefill_dispatch_preflight(self, batch, prepared, generation):
        """Read only the ingress-owned batch and registered tensors of its leased slot."""
        if (self.runtime_extension is not None or not self._compiled.prefill_async
                or type(batch) is not PrefillBatch
                or type(prepared) is not DSparkPreparedPrefillPlan
                or prepared.buffer_slot != generation[1]):
            return None
        fields = self._owned_prefill_fields(batch)
        if any(type(value) is not list for value in fields):
            return None
        token_stamp = self._prefill_token_stamp(batch.token_ids)
        clone_stamp = self._prefill_token_stamp(prepared.token_ids)
        if not self._prefill_identity_matches(batch, prepared):
            return None
        task_args = self._prefill_task_arg_slots[prepared.buffer_slot]
        registered = {slot.name for slot in task_args._slots}
        views = {}
        physical = prepared.inputs.physical_tokens
        local = physical // self._compiled.layout.tp_size
        for name, rows in (("embedding", physical), ("position_ids_local", local), ("input_ids", local),
                           ("query_start_loc", prepared.inputs.query_start_loc.shape[1])):
            if name == "embedding" and self._prefill_activation is not None:
                continue
            if name in self._prefill_prepared_device or name not in registered:
                return None
            source = task_args.tensors.get(name)
            if (type(source) is not torch.Tensor or source.device.type != "cpu"
                    or source.layout != torch.strided or not source.is_contiguous()
                    or not source.is_shared() or source.storage_offset() != 0):
                return None
            stamp = self._prefill_host_stamp(source)
            view = self._packed_host_prefix(source, rows)
            if view.data_ptr() != source.data_ptr() or not view.is_contiguous():
                return None
            views[name] = (source, stamp, rows, view)
        return _PrefillDispatchPreflight(prepared, batch, generation, fields,
                                         token_stamp, clone_stamp, task_args, views)

    def _prefill_preflight_is_current(self, batch, prepared, preflight, generation) -> bool:
        if (preflight is None or preflight.batch is not batch or preflight.plan is not prepared
                or preflight.generation != generation
                or preflight.task_args is not self._prefill_task_arg_slots[prepared.buffer_slot]):
            return False
        try:
            return (all(value is saved for value, saved in zip(
                        self._owned_prefill_fields(batch), preflight.fields, strict=True))
                    and preflight.token_stamp == self._prefill_token_stamp(batch.token_ids)
                    and preflight.clone_stamp == self._prefill_token_stamp(prepared.token_ids))
        except Exception:
            return False

    def _bind_prepared_prefill(
        self, batch: PrefillBatch, prepared: DSparkPreparedPrefillPlan, buffer_slot: int,
        *, preflight: _PrefillDispatchPreflight | None = None,
    ) -> DSparkPreparedPrefillInputs:
        """Validate the owned snapshot and bind live leases on the ordered device lane."""
        if (not self._compiled.prefill_async or not isinstance(prepared, DSparkPreparedPrefillPlan)
                or prepared.buffer_slot != buffer_slot):
            raise ValueError("DSpark prepared prefill requires its original slot")
        if ((preflight is None and not self._prefill_identity_matches(batch, prepared))
                or tuple(self._normalize_group_block_ids(batch.block_ids_by_group,
                                                         actual_batch=len(batch.request_ids))) != prepared.blocks):
            raise ValueError("DSpark prepared prefill snapshot changed before dispatch")
        return self._bind_prefill_leases(batch, prepared.inputs)

    def _bind_prefill_leases(
        self, batch: PrefillBatch, inputs: DSparkPreparedPrefillInputs,
    ) -> DSparkPreparedPrefillInputs:
        # The async intermediate path also retains a lease for Host tail
        # capture when the device capture kernel is disabled.
        if not self.speculative and self._compiled.prefill_capture is None and batch.has_terminal_chunk:
            return inputs
        descriptors = []
        for request, descriptor in zip(inputs.request_ids, inputs.descriptors, strict=True):
            state = self._drafter_states.get(request)
            if state is None:
                state = self._reserve_drafter_state(request, group=descriptor.cache_partition,
                                                    prompt_len=descriptor.prompt_len)
            elif state.group != descriptor.cache_partition:
                raise RuntimeError(f"DSpark prefill partition changed for {request!r}")
            bound = replace(descriptor, request_slot=state.lease, generation=state.generation)
            state.prefill_descriptor = bound
            descriptors.append(bound)
        return replace(inputs, descriptors=tuple(descriptors))

    def dispatch_prepared_prefill(
        self, model: RuntimeModel, batch: PrefillBatch, prepared: DSparkPreparedPrefillPlan,
        *, preflight: _PrefillDispatchPreflight | None = None, generation: tuple[int, int] | None = None,
    ) -> _DSparkPendingPrefill:
        if not isinstance(prepared, DSparkPreparedPrefillPlan):
            raise TypeError("DSpark async prefill needs an owned Host-prepared plan")
        if batch.has_terminal_chunk:
            raise ValueError("Terminal prefill must complete bootstrap before delivery")
        if self._has_token_masks(batch):
            raise ValueError("Async DSpark prefill cannot stage constraints before the terminal chunk")
        self._wait_for_pending_prefill_dispatches()
        self._wait_for_pending_decode_dispatches()
        self._ensure_l3_shared_buffers(model)
        # Dispatch proceeds with the original validation if any speculative
        # result no longer describes this exact FIFO command and leased slot.
        if preflight is not None and not self._prefill_preflight_is_current(batch, prepared, preflight, generation):
            preflight = None
        inputs = self._bind_prepared_prefill(batch, prepared, prepared.buffer_slot, preflight=preflight)
        prepared = replace(prepared, inputs=inputs)
        if self._compiled.prefill_capture is not None:
            self._grant_prefill_generations(inputs.request_ids)
            self._stage_prefill_capture_descriptors(inputs, buffer_slot=prepared.buffer_slot)
        args = self._prefill_task_arg_slots[prepared.buffer_slot]
        args.clear_outputs()
        dispatch_args = self._prefill_dispatch_args(
            prepared.inputs.physical_tokens, prepared.inputs.query_start_loc.shape[1] - 1,
            task_args=args, preflight=preflight,
        )
        dispatch_args = self._grammar_dispatch_args(dispatch_args, args.names, constrained=False)
        dispatch_args = align_positional_args(self._compiled.prefill, args.names, dispatch_args)
        self._trace_prefill_chunk(prepared.inputs, status="started")
        with profile_span("DSparkModelRunner.prefill.l3_dispatch", cat="executor",
                          args={"actual_tokens": max(prepared.inputs.actual_tokens), "async": True}):
            dispatch = self._submit_l3(self._compiled.prefill, *dispatch_args)
        with self._pending_prefill_dispatch_lock:
            if prepared.buffer_slot in self._pending_prefill_dispatches:
                dispatch.wait()
                raise RuntimeError(f"DSpark prefill buffer {prepared.buffer_slot} was reused before reclaim")
            self._pending_prefill_dispatches[prepared.buffer_slot] = dispatch
        return _DSparkPendingPrefill(
            dispatch=dispatch, plan=prepared, batch=batch,
            capture_done=Future() if inputs.source_tail_capture else None,
        )

    def reclaim_prepared_prefill(self, pending: _DSparkPendingPrefill) -> PrefillResult:
        if not isinstance(pending, _DSparkPendingPrefill):
            raise TypeError("DSpark async prefill received an unexpected ticket")
        completed = False
        try:
            pending.dispatch.wait()
            completed = True
            if self._compiled.prefill_capture is not None:
                self._capture_prefill_tails(
                    pending.batch, pending.plan.inputs, descriptor_slot=pending.plan.buffer_slot,
                )
            else:
                self._capture_prefill_tails(
                    pending.batch, pending.plan.inputs,
                    host_hidden=self._prefill_task_arg_slots[pending.plan.buffer_slot].tensors["dspark_target_hidden"],
                )
        except BaseException as exc:
            if pending.capture_done is not None:
                pending.capture_done.set_exception(exc)
            raise
        else:
            if pending.capture_done is not None:
                pending.capture_done.set_result(None)
        finally:
            self._consume_eplb_dispatch(pending.dispatch, success=completed)
            self._forget_pending_prefill_dispatch(pending.plan.buffer_slot, pending.dispatch)
        sampled = self._prefill_task_arg_slots[pending.plan.buffer_slot].tensors["sampled_ids"]
        tokens = [int(sampled[rank, row, 0]) for rank, row in pending.plan.inputs.sampled_slots]
        self._trace_prefill_chunk(pending.plan.inputs, status="completed")
        return PrefillResult(
            last_hidden=None, logits=torch.zeros((len(tokens), 0)),
            sampled_token_ids=torch.tensor(tokens, dtype=torch.long),
        )

    def _execute_prefill_step(
        self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int = 0,
        prepared: DSparkPreparedPrefillPlan | None = None,
        staged_embedding: _StagedPrefillEmbedding | None = None,
        mixed_descriptors: _MixedPrefillDescriptors | None = None,
    ) -> PrefillResult:
        """Run packed prefill chunks per TP group at their common TP-aligned extent."""
        if self._compiled.prefill is None:
            raise RuntimeError("DSpark kernels were not compiled for this runner")
        if self._compiled.prefill_async:
            self._wait_for_pending_prefill_dispatches()
        self._wait_for_pending_decode_dispatches()
        if batch.has_terminal_chunk and not batch.allow_device_greedy_sampling:
            raise RuntimeError(
                "DSpark serving currently supports greedy generation only "
                "(the kernels expose device greedy sampling; no temperature ABI yet)"
            )
        with profile_span("DSparkModelRunner.prefill", cat="executor"):
            self._ensure_l3_shared_buffers(model)
            task_args = (self._prefill_task_arg_slots[buffer_slot]
                         if self._compiled.prefill_async else self._prefill_task_args)
            if prepared is not None:
                inputs = self._bind_prepared_prefill(batch, prepared, buffer_slot)
            else:
                embeddings = batch.input_embeddings
                if (mixed_descriptors is not None and mixed_descriptors.batch is batch
                        and mixed_descriptors.buffer_slot == buffer_slot
                        and embeddings is not None and embeddings.ndim > 0
                        and embeddings.shape[0] >= batch.token_ids.shape[0]):
                    lowered = mixed_descriptors.inputs
                    inputs = self._bind_prefill_leases(batch, replace(lowered, embeddings=tuple(
                        embeddings[offset:offset + length].detach().cpu()
                        for offset, length in zip(batch.chunk_offsets, lowered.actual_tokens, strict=True)
                    )))
                else:
                    inputs = self._lower_prefill_inputs(model, batch)
                skip_embeddings = False
                if staged_embedding is not None:
                    slot = (self._prefill_activation.embeddings[buffer_slot]
                            if self._prefill_activation is not None
                            else self._prefill_embedding_slots.get(task_args.tensors["embedding"]))
                    skip_embeddings = (staged_embedding.slot is slot
                                       and staged_embedding.weight is self._compiled.embedding_weight
                                       and slot is not None and slot.can_stage_early
                                       and staged_embedding.revision == slot.revision
                                       and staged_embedding.matches(batch, inputs))
                self._stage_prefill_inputs(inputs, task_args=task_args, skip_embeddings=skip_embeddings)
            if self._compiled.prefill_capture is not None:
                self._grant_prefill_generations(inputs.request_ids)
                self._stage_prefill_capture_descriptors(inputs, buffer_slot=buffer_slot)
            with profile_span(
                "DSparkModelRunner.prefill.stage_constraints",
                cat="constraints",
                args={"constrained_requests": len(batch.constraint_states) + len(batch.stop_token_masks)},
            ):
                self._stage_prefill_grammar(batch, inputs, buffer_slot=buffer_slot)
            task_args.clear_outputs()
            args = self._prefill_dispatch_args(
                inputs.physical_tokens, inputs.query_start_loc.shape[1] - 1,
                **({"task_args": task_args} if self._compiled.prefill_async else {}),
            )
            args = self._grammar_dispatch_args(
                args, task_args.names, constrained=self._has_token_masks(batch)
            )
            args = align_positional_args(self._compiled.prefill, task_args.names, args)
            self._trace_prefill_chunk(inputs, status="started")
            try:
                with profile_span(
                    "DSparkModelRunner.prefill.l3_dispatch",
                    cat="executor",
                    args={
                        "actual_tokens": int(inputs.query_start_loc[:, -1].max()),
                        "requests_per_group": [
                            inputs.groups.count(group) for group in range(self._compiled.layout.partitions)
                        ],
                    },
                ):
                    self._run_l3(self._compiled.prefill, *args)
            except RuntimeError as exc:
                raise RuntimeError(
                    "DSpark packed prefill dispatch failed "
                    f"(tokens={inputs.actual_tokens}, groups={inputs.groups})"
                ) from exc
            if self.speculative or self._compiled.prefill_capture is not None:
                if self._compiled.prefill_async:
                    if self._compiled.prefill_capture is not None:
                        self._capture_prefill_tails(batch, inputs, descriptor_slot=buffer_slot)
                    else:
                        self._capture_prefill_tails(
                            batch, inputs, host_hidden=task_args.tensors["dspark_target_hidden"],
                        )
                else:
                    self._capture_prefill_tails(batch, inputs)
            if self._compiled.prefill_publish is not None:
                terminal = [
                    request_id for request_id, descriptor in zip(inputs.request_ids, inputs.descriptors, strict=True)
                    if descriptor.sample_valid
                ]
                if os.environ.get("PYPTO_DSPARK_TRACE_PREFILL") == "1":
                    logger.info("DSpark bootstrap scheduling: terminal=%d intermediate_skipped=%d",
                                len(terminal), len(inputs.request_ids) - len(terminal))
                self._bootstrap_prefill_requests(terminal, [0] * len(terminal))
            sampled = task_args.tensors["sampled_ids"]
            if self._compiled.prefill_publish is not None:
                device_sampled = self._prefill_prepared_device["sampled_ids"]
                worker = self._shared_l3_worker()
                last_row_by_rank: dict[int, int] = {}
                for (rank, row), descriptor in zip(inputs.sampled_slots, inputs.descriptors, strict=True):
                    if not descriptor.sample_valid:
                        continue
                    last_row_by_rank[rank] = max(row, last_row_by_rank.get(rank, -1))
                with profile_span("DSparkModelRunner.prefill.deliver_samples", cat="executor",
                                  args={"leader_ranks": len(last_row_by_rank)}):
                    for rank, last_row in sorted(last_row_by_rank.items()):
                        worker.copy_from(
                            sampled[rank].data_ptr(),
                            device_sampled.shards[rank].data_ptr,
                            (last_row + 1) * DSPARK_SAMPLED_IDS_PAD * sampled.element_size(),
                            src_offset=0, worker_id=device_sampled.worker_ids[rank],
                        )
                for (rank, row), descriptor in zip(inputs.sampled_slots, inputs.descriptors, strict=True):
                    if not descriptor.sample_valid:
                        sampled[rank, row, 0] = -1
            tokens = [
                int(sampled[rank, row, 0].item()) for rank, row in inputs.sampled_slots
            ]
            if self._compiled.prefill_publish is not None:
                for request_id, token, descriptor in zip(inputs.request_ids, tokens, inputs.descriptors, strict=True):
                    if descriptor.sample_valid:
                        self._drafter_state(request_id).current_token_id = token
            if os.environ.get("PYPTO_DSPARK_TRACE_PREFILL") == "1":
                logger.info(
                    "DSpark prefill sampled tokens: %s",
                    json.dumps(dict(zip(inputs.request_ids, tokens, strict=True)), sort_keys=True),
                )
            self._trace_prefill_chunk(inputs, status="completed")
            return PrefillResult(
                last_hidden=None,
                logits=torch.zeros((len(tokens), 0)),
                sampled_token_ids=torch.tensor(tokens, dtype=torch.long),
            )

    def _trace_prefill_chunk(self, inputs: DSparkPreparedPrefillInputs, *, status: str) -> None:
        if os.environ.get("PYPTO_DSPARK_TRACE_PREFILL") != "1":
            return
        # Completion is emitted only after synchronous L3 execution and output readback.
        for request_id, group, start, actual in zip(
            inputs.request_ids, inputs.groups, inputs.chunk_starts, inputs.actual_tokens, strict=True
        ):
            logger.info("DSpark prefill chunk: %s", json.dumps({
                "request_id": request_id,
                "group": group,
                "start": start,
                "logical_tokens": actual,
                "physical_tokens": inputs.physical_tokens,
                "status": status,
            }, sort_keys=True))

    def _prefill_kernel_tokens(self, actual_tokens: int) -> int:
        """Return the TP-aligned packed extent, independent of individual context lengths."""
        if actual_tokens <= 0 or actual_tokens > self._compiled.layout.prefill_tokens:
            raise ValueError(
                "DSpark prefill chunks must be in "
                f"[1, {self._compiled.layout.prefill_tokens}] tokens, got {actual_tokens}"
            )
        alignment = self._compiled.layout.tp_size
        physical_tokens = (actual_tokens + alignment - 1) // alignment * alignment
        return physical_tokens

    @staticmethod
    def _packed_host_prefix(tensor: torch.Tensor, rows: int) -> torch.Tensor:
        """Expose ``rows`` contiguous rows per rank from a max-sized shared slot."""
        if tensor.ndim < 2:
            raise ValueError(f"packed prefill tensor must have a rank and row axis, got {tensor.shape}")
        if rows <= 0 or rows > tensor.shape[1]:
            raise ValueError(f"packed prefill rows must be in [1, {tensor.shape[1]}], got {rows}")
        shape = (tensor.shape[0], rows, *tensor.shape[2:])
        numel = math.prod(shape)
        return tensor.reshape(-1)[:numel].view(shape)

    @staticmethod
    def _stacked_device_prefix(
        tensor: StackedDeviceTensor, rows: int
    ) -> StackedDeviceTensor:
        """Bind a compact logical row extent over existing per-rank device buffers."""
        tail = tensor.full_shape[1:]
        if len(tail) < 1 or rows <= 0 or rows > tail[0]:
            raise ValueError(
                f"device prefill rows must be in [1, {tail[0] if tail else 0}], got {rows}"
            )
        shard_shape = (rows, *tail[1:])
        shards = tuple(
            DeviceTensor(
                shard.data_ptr,
                shard_shape,
                shard.dtype,
                buffer=shard.buffer,
            )
            for shard in tensor.shards
        )
        return StackedDeviceTensor(
            shards,
            (tensor.full_shape[0], *shard_shape),
            tensor.worker_ids,
        )

    def _require_prefill_hc_workspace(self) -> StackedDeviceTensor:
        if self._prefill_hc_workspace is None:
            raise RuntimeError("DSpark prefill HC workspace is unavailable")
        return self._prefill_hc_workspace

    def _prefill_dispatch_args(
        self, physical_tokens: int, request_rows: int,
        *, task_args: TaskArgs | None = None, preflight: _PrefillDispatchPreflight | None = None,
    ) -> tuple[Any, ...]:
        """Build prefill args with the kernel's exact dynamic P/L descriptors."""
        task_args = self._prefill_task_args if task_args is None else task_args
        if task_args is None:
            raise RuntimeError("DSpark prefill TaskArgs are not staged")
        local_tokens = physical_tokens // self._compiled.layout.tp_size
        bounded: list[Any] = []
        for name, arg in zip(task_args.names, task_args.build(), strict=True):
            arg = self._prefill_prepared_device.get(name, arg)
            rows = None
            if name in _PREFILL_GROUP_DYNAMIC_NAMES:
                rows = physical_tokens
            elif name in _PREFILL_LOCAL_DYNAMIC_NAMES:
                rows = local_tokens
            elif name in _PREFILL_REQUEST_DYNAMIC_NAMES:
                rows = request_rows
            elif name == "query_start_loc":
                rows = request_rows + 1
            if rows is None:
                bounded.append(arg)
            elif isinstance(arg, torch.Tensor):
                view = None
                if (preflight is not None and preflight.task_args is task_args
                        and name not in self._prefill_prepared_device):
                    cached = preflight.views.get(name)
                    if cached is not None:
                        source, stamp, expected_rows, early_view = cached
                        if arg is source and rows == expected_rows:
                            try:
                                if stamp == self._prefill_host_stamp(arg):
                                    view = early_view
                            except Exception:
                                pass
                bounded.append(self._packed_host_prefix(arg, rows) if view is None else view)
            elif isinstance(arg, StackedDeviceTensor):
                bounded.append(self._stacked_device_prefix(arg, rows))
            else:
                raise TypeError(
                    f"DSpark dynamic prefill arg {name!r} has unsupported type "
                    f"{type(arg).__name__}"
                )
        return tuple(bounded)

    def prepare_prefill_inputs(
        self, model: RuntimeModel, batch: PrefillBatch, *, defer_state: bool = False,
    ) -> DSparkPreparedPrefillInputs:
        """Return the public rank-indexed prefill descriptors."""
        return self._lower_prefill_inputs(model, batch, defer_state=defer_state, compact=False)

    def _lower_prefill_inputs(
        self, model: RuntimeModel, batch: PrefillBatch, *, defer_state: bool = False,
        defer_embeddings: bool = False, compact: bool = True,
    ) -> DSparkPreparedPrefillInputs:
        """Build TP-aligned host tensors for one packed prefill dispatch."""
        if defer_embeddings and (not defer_state or batch.input_embeddings is not None
                                 or not self.supports_mixed_prefill_descriptors(model)):
            raise ValueError("Deferred prefill embeddings require private DSpark descriptor lowering")
        layout = self._compiled.layout
        group_metadata = compact and layout.tp_size > 1
        metadata_rows = layout.partitions if group_metadata else layout.ranks
        request_count = len(batch.request_ids)
        if request_count <= 0 or request_count > layout.prefill_batch:
            raise ValueError(
                f"DSpark prefill supports at most {layout.prefill_batch} requests per dispatch, "
                f"got {request_count}"
            )
        if len(batch.cache_partitions) != request_count:
            raise ValueError("DSpark prefill requires one cache partition per request")
        if batch.read_block_ids_by_group and len(batch.read_block_ids_by_group) != request_count:
            raise ValueError("DSpark prefill requires one entry read view per request")
        if any(values and len(values) != request_count for values in (
            batch.checkpoint_ends, batch.state_write_block_ids_by_group, batch.checkpoint_block_ids_by_group,
        )):
            raise ValueError("DSpark prefill requires one checkpoint publication view per request")
        groups = tuple(int(group) for group in batch.cache_partitions)
        if min(groups) < 0 or max(groups) >= layout.partitions:
            raise ValueError(
                f"DSpark prefill cache partitions must be in [0, {layout.partitions - 1}]"
            )
        if batch.input_embeddings is None and not defer_embeddings:
            raise ValueError("DSpark prefill requires host input embeddings")
        if any(len(values) != request_count for values in (
            batch.chunk_lens, batch.chunk_starts, batch.chunk_offsets, batch.prompt_lens,
        )):
            raise ValueError(
                "DSpark prefill requires one chunk length, start, offset and prompt length "
                "per request"
            )

        counts = [0] * layout.partitions
        group_lengths = [0] * layout.partitions
        group_max_end = [0] * layout.partitions
        packed_offsets = []
        request_ordinals = []
        for index, group in enumerate(groups):
            length = int(batch.chunk_lens[index])
            start = int(batch.chunk_starts[index])
            offset = int(batch.chunk_offsets[index])
            if length <= 0:
                raise ValueError("DSpark prefill chunk lengths must be positive")
            if start < 0 or start + length > model.runtime.max_seq_len:
                raise ValueError(
                    f"prefill chunk positions [{start}, {start + length}) "
                    f"exceed max_seq_len={model.runtime.max_seq_len}"
                )
            source_tokens = batch.token_ids.shape[0]
            if batch.input_embeddings is not None:
                source_tokens = min(source_tokens, batch.input_embeddings.shape[0])
            if offset < 0 or offset + length > source_tokens:
                raise ValueError("DSpark prefill chunk exceeds its token or embedding buffer")
            packed_offsets.append(group_lengths[group])
            request_ordinals.append(counts[group])
            counts[group] += 1
            group_lengths[group] += length
            group_max_end[group] = max(group_max_end[group], start + length)
        request_rows = max(counts)
        if request_rows > min(layout.prefill_requests, layout.max_logit_rows):
            raise ValueError(
                f"DSpark prefill requests per TP group exceed capacity {layout.prefill_requests}"
            )

        builder = self.cache_metadata
        rope = self._require_rope_tables()
        tokens = self._prefill_kernel_tokens(max(group_lengths))
        local_tokens = tokens // layout.tp_size
        max_position = rope.max_position
        if max(group_max_end) > max_position:
            raise ValueError("DSpark prefill chunk exceeds the RoPE position table")

        input_ids = torch.zeros((layout.ranks, local_tokens), dtype=torch.int64)
        position_ids_local = torch.zeros((layout.ranks, local_tokens), dtype=torch.int32)
        position_ids_full = torch.zeros((metadata_rows, tokens), dtype=torch.int32)
        group_input_ids = torch.zeros((layout.partitions, tokens), dtype=torch.int64)
        # Packed-prefill boundaries (pypto-lib#1095): monotonic per-rank starts
        # ending at the group's logical length; [0, 0] leaves a group idle.
        query_start_loc = torch.zeros(
            (layout.ranks, request_rows + 1), dtype=torch.int32
        )
        checkpoint_tiles = math.ceil(layout.prefill_tokens / DSPARK_CHECKPOINT_TILE_TOKENS)
        state_checkpoint_ends = torch.zeros(
            (metadata_rows, request_rows, checkpoint_tiles, DSPARK_CHECKPOINTS_PER_TILE), dtype=torch.int32
        )
        slot_mappings = {
            name: torch.full((metadata_rows, tokens), -1, dtype=torch.int64)
            for name in (
                "ori_slot_mapping_full",
                "hca_cmp_slot_mapping_full",
                "hca_state_slot_mapping_full",
                "csa_cmp_slot_mapping_full",
                "csa_idx_slot_mapping_full",
                "csa_state_slot_mapping_full",
                "csa_inner_state_slot_mapping_full",
            )
        }
        group_rows = self._normalize_group_block_ids(
            batch.block_ids_by_group, actual_batch=request_count
        )
        block_tables = {
            name: torch.full((metadata_rows, request_rows, depth), -1, dtype=torch.int32)
            for name, (_, depth, _) in _PREFILL_PAGE_TABLE_SPECS.items()
        }
        logit_row_indices = torch.full(
            (layout.ranks, layout.max_logit_rows), -1, dtype=torch.int32
        )
        actual_tokens_by_request: list[int] = []
        chunk_starts: list[int] = []
        embeddings_by_request: list[torch.Tensor] = []
        descriptors: list[DSparkStepDescriptor] = []
        # Rotary phases differ across TP groups; stage one copy per rank only
        # at the ABI boundary when the private input plan uses group rows.
        rope_tables = {
            name: torch.zeros(
                (metadata_rows, tokens, DSPARK_ROPE_HEAD_DIM), dtype=torch.bfloat16
            )
            for name in (
                "swa_freqs_cos",
                "swa_freqs_sin",
                "compressed_freqs_cos",
                "compressed_freqs_sin",
                "csa_cmp_freqs_cos",
                "csa_cmp_freqs_sin",
                "hca_cmp_freqs_cos",
                "hca_cmp_freqs_sin",
            )
        }

        for index, group in enumerate(groups):
            actual_tokens = int(batch.chunk_lens[index])
            chunk_start = int(batch.chunk_starts[index])
            chunk_offset = int(batch.chunk_offsets[index])
            packed_start = packed_offsets[index]
            packed_end = packed_start + actual_tokens
            ordinal = request_ordinals[index]
            prompt_len = int(batch.prompt_lens[index])
            if prompt_len <= 0 or chunk_start + actual_tokens > prompt_len:
                raise ValueError(
                    f"DSpark prefill chunk [{chunk_start}, {chunk_start + actual_tokens}) "
                    f"exceeds prompt_len={prompt_len}"
                )
            state = None if defer_state else self._drafter_states.get(batch.request_ids[index])
            if (self.speculative or self._compiled.prefill_capture is not None) and (
                state is None and not defer_state
            ):
                state = self._reserve_drafter_state(
                    batch.request_ids[index], group=group, prompt_len=prompt_len
                )
            request_slot = state.lease if state is not None else ordinal
            generation = state.generation if state is not None else 0
            descriptors.append(
                DSparkStepDescriptor(
                    request_slot=request_slot,
                    generation=generation,
                    cache_partition=group,
                    chunk_start=chunk_start,
                    chunk_len=actual_tokens,
                    prompt_len=prompt_len,
                    packed_offset=packed_start,
                    scheduled_tokens=actual_tokens,
                    token_source_offset=chunk_offset,
                    block_table_row=ordinal,
                    sampling_enabled=True,
                    bootstrap_enabled=(
                        self.speculative
                        and prompt_len + self._compiled.layout.draft_tokens - 1 < max_position
                    ),
                )
            )
            actual_tokens_by_request.append(actual_tokens)
            if state is not None:
                state.prefill_descriptor = descriptors[-1]
            chunk_starts.append(chunk_start)
            rank_lo = group * layout.tp_size
            rank_hi = rank_lo + layout.tp_size
            rows = slice(group, group + 1) if group_metadata else slice(rank_lo, rank_hi)
            positions = torch.arange(chunk_start, chunk_start + actual_tokens, dtype=torch.int64)
            positions_c = positions.clamp(max=max_position - 1)
            group_rope_rows = {
                "swa_freqs_cos": rope.gather(rope.swa_cos, positions_c).to(torch.bfloat16),
                "swa_freqs_sin": rope.gather(rope.swa_sin, positions_c).to(torch.bfloat16),
                "compressed_freqs_cos": rope.gather(
                    rope.ratio128_cos, positions_c
                ).to(torch.bfloat16),
                "compressed_freqs_sin": rope.gather(
                    rope.ratio128_sin, positions_c
                ).to(torch.bfloat16),
            }
            cmp_positions = torch.where(
                (positions_c + 1) % 4 == 0,
                positions_c - 3,
                torch.zeros_like(positions_c),
            )
            group_rope_rows["csa_cmp_freqs_cos"] = rope.gather(
                rope.ratio4_cos, cmp_positions
            ).to(torch.bfloat16)
            group_rope_rows["csa_cmp_freqs_sin"] = rope.gather(
                rope.ratio4_sin, cmp_positions
            ).to(torch.bfloat16)
            hca_boundary = positions_c - positions_c % 128
            group_rope_rows["hca_cmp_freqs_cos"] = rope.gather(
                rope.ratio128_cos, hca_boundary
            ).to(torch.bfloat16)
            group_rope_rows["hca_cmp_freqs_sin"] = rope.gather(
                rope.ratio128_sin, hca_boundary
            ).to(torch.bfloat16)
            for name, rope_rows in group_rope_rows.items():
                rope_tables[name][rows, packed_start:packed_end] = rope_rows
            token_ids = (
                batch.token_ids[chunk_offset : chunk_offset + actual_tokens]
                .detach()
                .cpu()
                .to(torch.long)
            )
            if not defer_embeddings:
                embeddings_by_request.append(
                    batch.input_embeddings[chunk_offset:chunk_offset + actual_tokens].detach().cpu()
                )
            group_input_ids[group, packed_start:packed_end] = token_ids
            position_ids_full[rows, packed_start:packed_end] = positions_c
            if self._compiled.prefill_publish is None or descriptors[-1].sample_valid:
                logit_row_indices[group * layout.tp_size, ordinal] = packed_end - 1

            blocks = group_rows[index]
            read_blocks = batch.read_block_ids_by_group[index] if batch.read_block_ids_by_group else {}
            write_blocks = (batch.state_write_block_ids_by_group[index]
                            if batch.state_write_block_ids_by_group else {})
            publications = (batch.checkpoint_block_ids_by_group[index]
                            if batch.checkpoint_block_ids_by_group else {})
            tables = {}
            for name, (group_name, max_depth, ring) in _PREFILL_PAGE_TABLE_SPECS.items():
                ids = blocks[group_name]
                if any(page < 0 for page in ids) or len(ids) > max_depth or (ring and not ids):
                    raise ValueError(f"Invalid DSpark page list for {group_name}")
                lower = builder.ring_table if ring else builder.absolute_table
                if read_blocks and group_name.endswith("state"):
                    page = DSPARK_C128_STATE_PAGE_TOKENS if group_name == "hca_state" else DSPARK_C4_STATE_PAGE_TOKENS
                    history = DSPARK_SLIDING_WINDOW if group_name == "hca_state" else 8
                    pages = read_blocks.get(group_name, {})
                    expected = set(range(max(0, chunk_start - history) // page,
                                         (chunk_start + page - 1) // page))
                    if (set(pages) != expected or len(set(pages.values())) != len(pages)
                            or any(q < 0 or q >= max_depth or not 0 <= value < self._cache_group_num_blocks[group_name]
                                   for q, value in pages.items())):
                        raise ValueError(f"Invalid DSpark entry history for {group_name}")
                    table = torch.full((max_depth,), -1, dtype=torch.int32)
                    if pages:
                        table[list(pages)] = torch.tensor(list(pages.values()), dtype=torch.int32)
                else:
                    table = lower(ids, depth=max_depth)
                tables[name] = table
            logical_positions_c = positions_c[:actual_tokens].reshape(1, -1)
            mappings = {
                "ori_slot_mapping_full": builder.paged_slot_mapping(
                    logical_positions_c, tables["ori_block_table"].unsqueeze(0),
                    block_size=layout.block_size,
                ),
                "hca_cmp_slot_mapping_full": builder.compressed_slot_mapping(
                    logical_positions_c,
                    tables["hca_cmp_block_table"].unsqueeze(0),
                    compress_ratio=128,
                ),
                "hca_state_slot_mapping_full": builder.ring_slot_mapping(
                    logical_positions_c,
                    [write_blocks.get("hca_state", blocks["hca_state"])],
                    block_size=DSPARK_C128_STATE_PAGE_TOKENS,
                ),
                "csa_cmp_slot_mapping_full": builder.compressed_slot_mapping(
                    logical_positions_c,
                    tables["csa_cmp_block_table"].unsqueeze(0),
                    compress_ratio=4,
                ),
                "csa_idx_slot_mapping_full": builder.compressed_slot_mapping(
                    logical_positions_c,
                    tables["idx_block_table"].unsqueeze(0),
                    compress_ratio=4,
                ),
                "csa_state_slot_mapping_full": builder.ring_slot_mapping(
                    logical_positions_c,
                    [write_blocks.get("csa_state", blocks["csa_state"])],
                    block_size=DSPARK_C4_STATE_PAGE_TOKENS,
                ),
                "csa_inner_state_slot_mapping_full": builder.ring_slot_mapping(
                    logical_positions_c,
                    [write_blocks.get("csa_inner_state", blocks["csa_inner_state"])],
                    block_size=DSPARK_C4_STATE_PAGE_TOKENS,
                ),
            }
            for group_name, page in (("hca_state", DSPARK_C128_STATE_PAGE_TOKENS),
                                     ("csa_state", DSPARK_C4_STATE_PAGE_TOKENS),
                                     ("csa_inner_state", DSPARK_C4_STATE_PAGE_TOKENS)):
                builder.apply_checkpoint_pages(
                    mappings[group_name + "_slot_mapping_full"], logical_positions_c,
                    publications.get(group_name, {}), page_tokens=page,
                    num_blocks=self._cache_group_num_blocks[group_name],
                )
            ends = batch.checkpoint_ends[index] if batch.checkpoint_ends else ()
            checkpoint_rows = builder.checkpoint_tiles(
                ends, start=chunk_start, length=actual_tokens, tiles=checkpoint_tiles,
            )
            if group_metadata:
                query_start_loc[rank_lo:rank_hi, ordinal + 1:] = packed_end
                if ends:
                    state_checkpoint_ends[group, ordinal] = checkpoint_rows
                for name, table in tables.items():
                    block_tables[name][group, ordinal] = table
                for name, mapping in mappings.items():
                    slot_mappings[name][group, packed_start:packed_end] = mapping.reshape(-1)
            else:
                for rank in range(rank_lo, rank_hi):
                    query_start_loc[rank, ordinal + 1:] = packed_end
                    if ends:
                        state_checkpoint_ends[rank, ordinal] = checkpoint_rows
                    for name, table in tables.items():
                        block_tables[name][rank, ordinal] = table
                    for name, mapping in mappings.items():
                        slot_mappings[name][rank, packed_start:packed_end] = mapping.reshape(-1)

        for group, length in enumerate(group_lengths):
            rank_lo = group * layout.tp_size
            rank_hi = rank_lo + layout.tp_size
            rows = slice(group, group + 1) if group_metadata else slice(rank_lo, rank_hi)
            if 0 < length < tokens:
                # Padding positions follow the highest live position, including
                # groups packing requests with different chunk starts.
                start = group_max_end[group]
                position_ids_full[rows, length:] = torch.arange(
                    start, start + tokens - length, dtype=torch.int32
                )
            input_ids[rank_lo:rank_hi] = group_input_ids[group].view(layout.tp_size, local_tokens)
            # Full positions are identical within a TP group.
            first_row = group if group_metadata else rank_lo
            position_ids_local[rank_lo:rank_hi] = position_ids_full[first_row].view(layout.tp_size, local_tokens)

        return DSparkPreparedPrefillInputs(
            request_ids=tuple(batch.request_ids),
            groups=groups,
            actual_tokens=tuple(actual_tokens_by_request),
            physical_tokens=tokens,
            chunk_starts=tuple(chunk_starts),
            packed_offsets=tuple(packed_offsets),
            descriptors=tuple(descriptors),
            group_lengths=tuple(group_lengths),
            embeddings=tuple(embeddings_by_request),
            input_ids=input_ids,
            position_ids_local=position_ids_local,
            position_ids_full=position_ids_full,
            query_start_loc=query_start_loc,
            state_checkpoint_ends=state_checkpoint_ends,
            rope_tables=rope_tables,
            slot_mappings=slot_mappings,
            block_tables=block_tables,
            logit_row_indices=logit_row_indices,
            sampled_slots=tuple(
                (group * layout.tp_size, ordinal)
                for group, ordinal in zip(groups, request_ordinals, strict=True)
            ),
            group_metadata=group_metadata,
            source_tail_capture=(
                self._needs_source_tail_capture(descriptors) if self._needs_source_tail_capture is not None else None
            ),
        )

    def _stage_prefill_inputs(
        self, inputs: DSparkPreparedPrefillInputs,
        task_args: TaskArgs | None = None, *, skip_embeddings: bool = False,
    ) -> None:
        """Pack one dispatch into compact views over max-sized shared buffers."""
        task_args = self._prefill_task_args if task_args is None else task_args
        if task_args is None:
            raise RuntimeError("DSpark prefill TaskArgs are not staged")
        tensors = task_args.tensors
        values: dict[str, torch.Tensor] = {
            "input_ids": inputs.input_ids,
            "position_ids_local": inputs.position_ids_local,
            "position_ids_full": inputs.position_ids_full,
            "query_start_loc": inputs.query_start_loc,
            "state_checkpoint_ends": inputs.state_checkpoint_ends,
            "logit_row_indices": inputs.logit_row_indices,
        }
        values.update(inputs.rope_tables)
        values.update(inputs.slot_mappings)
        values.update(inputs.block_tables)
        # The inherited slot keeps its maximum allocation, while the dispatch
        # view packs P rows per rank contiguously at the front of that storage.
        # Repacking is required because a simple [:, :P] view retains the max-P
        # rank stride and cannot cross the address-free tensor wire ABI.
        layout = self._compiled.layout
        if not skip_embeddings and self._prefill_activation is not None:
            with profile_span("DSparkModelRunner.prefill.stage_embeddings", cat="executor"):
                slot = self._prefill_task_arg_slots.index(task_args)
                self._prefill_activation.stage(slot, inputs)
        elif not skip_embeddings:
            backing = tensors["embedding"]
            embedding = self._packed_host_prefix(backing, inputs.physical_tokens)
            slot = self._prefill_embedding_slots.get(backing)
            if slot is None:
                # A supplied buffer may not have gone through preflight.
                slot = PrefillEmbeddingSlot(dirty_rows=backing.shape[0] * backing.shape[1])
                self._prefill_embedding_slots[backing] = slot
            with profile_span("DSparkModelRunner.prefill.stage_embeddings", cat="executor"):
                slot.stage(embedding, inputs.group_lengths, inputs.groups, inputs.packed_offsets, inputs.embeddings)
        for name, value in values.items():
            if name in self._prefill_prepared_device:
                continue
            destination = tensors[name]
            if name in _PREFILL_GROUP_DYNAMIC_NAMES:
                destination = self._packed_host_prefix(destination, inputs.physical_tokens)
            elif name in _PREFILL_LOCAL_DYNAMIC_NAMES:
                destination = self._packed_host_prefix(
                    destination, inputs.physical_tokens // layout.tp_size
                )
            elif name in _PREFILL_REQUEST_DYNAMIC_NAMES or name == "query_start_loc":
                destination = self._packed_host_prefix(destination, value.shape[1])
            if inputs.group_metadata and name not in (
                "input_ids", "position_ids_local", "query_start_loc", "logit_row_indices",
            ):
                expanded_shape = (layout.ranks, *value.shape[1:])
                if (value.shape[0] != layout.partitions or destination.shape != expanded_shape
                        or destination.dtype != value.dtype):
                    raise ValueError(f"dspark_prefill_{name} group metadata shape/dtype mismatch")
                destination.view(layout.partitions, layout.tp_size, *value.shape[1:]).copy_(
                    value.unsqueeze(1)
                )
            else:
                copy_shared(destination, value, name=f"dspark_prefill_{name}")

        # Idle TP groups keep their zero-initialized staging (query_start_loc
        # terminal 0, -1 logit rows and cache mappings): the kernel skips their
        # attention and sampling tails natively while staying in the EP MoE
        # waves (pypto-lib#1161), so no mirror replay is staged.

    @staticmethod
    def _copy_grammar_mask_row(destination: torch.Tensor, mask: np.ndarray) -> None:
        DSparkModelRunner._copy_grammar_mask_rows(destination.unsqueeze(0), np.asarray(mask)[None, :])

    @staticmethod
    def _copy_grammar_mask_rows(destination: torch.Tensor, masks: np.ndarray) -> None:
        if sys.byteorder != "little":
            raise RuntimeError("DSpark packed grammar mask requires a little-endian host")
        words = np.asarray(masks, dtype=np.int32)
        if words.ndim != 2 or words.shape != (destination.shape[0], DSPARK_VOCAB_SIZE // 32):
            raise ValueError(f"invalid grammar mask shape {words.shape}")
        if not np.all(np.any(words, axis=1)):
            raise ValueError("grammar has no allowed token for an active sample row")
        # Every 808-bit segment is exactly 101 bytes. Copy packed bytes directly
        # into the shared destination; no vocabulary-sized bit expansion or
        # temporary repacking tensor is needed, including at odd byte boundaries.
        segment_bytes = DSPARK_GRAMMAR_SEGMENT_TOKENS // 8
        packed = destination.numpy().view(np.uint8)
        packed[:, :, :segment_bytes] = np.ascontiguousarray(words).view(np.uint8).reshape(
            len(words), DSPARK_GRAMMAR_SEGMENTS, segment_bytes
        )
        packed[:, :, segment_bytes:] = 255
        # Reserve one unused padding word as the device sampler's row-mode header.
        packed[:, 0, -2:] = 0

    def _prepare_default_grammar_args(self) -> None:
        """Allocate immutable defaults before the chip workers inherit Host storage."""
        if self._default_grammar_args:
            return
        self._ensure_shared_host_allocation_before_worker("default grammar buffers")
        ranks = self._compiled.layout.ranks
        mask = shared_empty(
            (ranks, self._compiled.layout.max_logit_rows, DSPARK_GRAMMAR_SEGMENTS, DSPARK_GRAMMAR_SEGMENT_WORDS),
            torch.int16,
            name="dspark_default_grammar_mask",
        )
        mask.fill_(-1)
        counts = shared_empty((ranks, self._compiled.layout.decode_batch), torch.int32,
                              name="dspark_default_draft_counts")
        counts.fill_(self._compiled.layout.draft_tokens)
        self._default_grammar_args = {
            "grammar_mask": StaticDeviceTensor(mask),
            "valid_draft_counts": StaticDeviceTensor(counts),
        }

    def _grammar_dispatch_args(
        self, args: tuple[Any, ...], names: tuple[str, ...], *, constrained: bool
    ) -> tuple[Any, ...]:
        """Keep ordinary batches off the mutable per-step mask upload path."""
        if constrained:
            return args
        if not self._default_grammar_args:
            raise RuntimeError("DSpark default grammar buffers were not allocated before worker startup")
        resolved = list(args)
        for name, marker in self._default_grammar_args.items():
            if name in names:
                resolved[names.index(name)] = marker
        return tuple(resolved)

    @staticmethod
    def _has_token_masks(batch: PrefillBatch | DecodeBatch) -> bool:
        return bool(batch.constraint_states or getattr(batch, "stop_token_masks", {}))

    @staticmethod
    def _apply_stop_token_mask(
        rows: np.ndarray, mask: StopTokenMask, *, preserve_nonempty: bool = False
    ) -> None:
        bits = rows.view(np.uint32)
        for offset in range(len(rows)):
            allowed_stop_bits = []
            for token_id in blocked_token_ids(mask.stop_token_ids, mask.remaining_tokens, offset):
                word, bit = divmod(token_id, 32)
                if preserve_nonempty and bits[offset, word] & np.uint32(1 << bit):
                    allowed_stop_bits.append((word, bit))
                bits[offset, word] &= np.uint32(0xFFFFFFFF ^ (1 << bit))
            if allowed_stop_bits and not np.any(bits[offset]):
                for word, bit in allowed_stop_bits:
                    bits[offset, word] |= np.uint32(1 << bit)

    def _stage_prefill_grammar(
        self, batch: PrefillBatch, inputs: DSparkPreparedPrefillInputs, *, buffer_slot: int = 0,
    ) -> None:
        if not self._has_token_masks(batch):
            return
        task_args = self._prefill_task_arg_slots[buffer_slot]
        if task_args is None:
            raise RuntimeError("DSpark prefill TaskArgs are not staged")
        masks = task_args.tensors["grammar_mask"]
        previous = self._prefill_grammar_rows[buffer_slot]
        self._prefill_grammar_rows[buffer_slot] = set()
        active: set[tuple[int, int]] = set()
        try:
            for request_id, (rank, row) in zip(inputs.request_ids, inputs.sampled_slots, strict=True):
                state = batch.constraint_states.get(request_id)
                mask = getattr(batch, "stop_token_masks", {}).get(request_id)
                if state is None and mask is None:
                    continue
                active.add((rank, row))
                if state is None:
                    valid = 0
                    rows = np.full((1, DSPARK_VOCAB_SIZE // 32), -1, dtype=np.int32)
                else:
                    valid, rows = state.plan_draft_rows(())
                if valid != 0 or rows.shape != (1, DSPARK_VOCAB_SIZE // 32):
                    raise ValueError("constraint provider returned invalid prefill row masks")
                if mask is not None:
                    rows = rows.copy()
                    self._apply_stop_token_mask(rows, mask, preserve_nonempty=state is not None)
                self._copy_grammar_mask_row(masks[rank, row], rows[0])
        except Exception:
            for rank, row in previous | active:
                masks[rank, row].fill_(-1)
            raise
        for rank, row in previous - active:
            masks[rank, row].fill_(-1)
        self._prefill_grammar_rows[buffer_slot] = active

    def _stage_decode_grammar(
        self, batch: DecodeBatch, inputs: DSparkPreparedDecodeInputs
    ) -> tuple[int, ...] | None:
        if not self._has_token_masks(batch):
            return None
        slot = inputs.buffer_slot
        task_args = self._decode_task_args[slot]
        masks = task_args.tensors["grammar_mask"]
        speculative_tokens = getattr(self._compiled, "num_speculative_tokens", DSPARK_DRAFTER_QUERY_WIDTH)
        counts = task_args.tensors["valid_draft_counts"] if speculative_tokens > 0 else None
        previous = self._decode_grammar_rows[slot]
        self._decode_grammar_rows[slot] = set()
        if counts is not None:
            counts.fill_(self._compiled.layout.draft_tokens)
        active: set[tuple[int, int]] = set()
        limits = [self._compiled.layout.draft_tokens] * len(inputs.request_ids)
        layout = self._compiled.layout
        try:
            for index, (request_id, group, ordinal, (rank, row)) in enumerate(zip(
                inputs.request_ids, inputs.groups, inputs.group_ordinals,
                inputs.sampled_slots, strict=True,
            )):
                constraint = batch.constraint_states.get(request_id)
                mask = getattr(batch, "stop_token_masks", {}).get(request_id)
                if mask is not None and mask.remaining_tokens <= 0:
                    mask = None
                if constraint is None and mask is None:
                    continue
                if constraint is None:
                    valid = min(
                        getattr(self._compiled, "num_speculative_tokens", self._compiled.layout.draft_tokens),
                        self._compiled.layout.draft_tokens,
                    )
                    # Unprotected rows already use the immutable all-allowed mask.
                    row_count = min(valid + 1, mask.remaining_tokens)
                    rows = np.full((row_count, DSPARK_VOCAB_SIZE // 32), -1, dtype=np.int32)
                else:
                    drafts = (
                        self._drafter_state(request_id).pending_draft_tokens
                        if getattr(self._compiled, "num_speculative_tokens", self._compiled.layout.draft_tokens) > 0
                        else []
                    )
                    valid, rows = constraint.plan_draft_rows(drafts)
                    if not 0 <= valid <= min(len(drafts), self._compiled.layout.draft_tokens):
                        raise ValueError("constraint provider returned an invalid draft prefix length")
                    row_count = valid + 1
                if rows.shape != (row_count, DSPARK_VOCAB_SIZE // 32):
                    raise ValueError(f"constraint provider returned invalid row masks {rows.shape}")
                if mask is not None:
                    rows = rows.copy()
                    self._apply_stop_token_mask(rows, mask, preserve_nonempty=constraint is not None)
                if counts is not None:
                    counts[group * layout.tp_size : (group + 1) * layout.tp_size, ordinal] = valid
                limits[index] = valid
                active.update((rank, row + offset) for offset in range(row_count))
                self._copy_grammar_mask_rows(masks[rank, row:row + row_count], rows)
        except Exception:
            for rank, row in previous | active:
                masks[rank, row].fill_(-1)
            if counts is not None:
                counts.fill_(self._compiled.layout.draft_tokens)
            raise
        # Rows overwritten by the new plan need no intermediate all-allowed fill.
        for rank, row in previous - active:
            masks[rank, row].fill_(-1)
        self._decode_grammar_rows[slot] = active
        return tuple(limits)

    # ------------------------------------------------------------------
    # decode
    # ------------------------------------------------------------------
    def run_decode(self, model: RuntimeModel, batch: DecodeBatch) -> DecodeResult:
        return self.execute_step(model, batch)

    def _execute_decode_step(self, model: RuntimeModel, batch: DecodeBatch) -> DecodeResult:
        """Run one full-tile decode step and accept each anchor row."""
        if self._compiled.decode is None:
            raise RuntimeError("DSpark kernels were not compiled for this runner")
        if not batch.allow_device_greedy_sampling:
            raise RuntimeError(
                "DSpark serving currently supports greedy decoding only "
                "(the kernels expose device greedy sampling; no temperature ABI yet)"
            )
        with profile_span("DSparkModelRunner.decode", cat="executor"):
            self._ensure_l3_shared_buffers(model)
            buffer_slot = int(getattr(batch, "buffer_slot", 0)) or 0
            if self._compiled.decode_full_fused:
                plan = self.prepare_decode(model, batch, buffer_slot=buffer_slot)
                return self.run_prepared_decode(model, batch, plan)
            inputs = self.prepare_decode_inputs(model, batch, buffer_slot=buffer_slot)
            return self._execute_decode(batch, inputs)

    def prepare_mixed_decode(
        self, model: RuntimeModel, batch: DecodeBatch, *, buffer_slot: int,
    ) -> DSparkPreparedDecodePlan | None:
        """Stage an established one-L2 turn during disjoint, nonterminal prefill."""
        if (not self.speculative or not self._compiled.decode_full_fused
                or not self._compiled.prefill_async or not self._l3_shared_buffers_ready
                or self._dspark_device_state_tokens is None or self._dspark_device_state_meta is None
                or self._dspark_rope_device_tables is None or torch.device(model.runtime.device).type != "cpu"
                or buffer_slot not in (0, 1)
                or not (len(self._decode_table_rows) == len(self._fused_drafter_block_tables)
                        == len(self._fused_drafter_task_args) == len(self._fused_markov_task_args) == 2)):
            return None
        for request_id in batch.request_ids:
            state = self._drafter_states.get(request_id)
            if state is None or not state.device_state_initialized:
                return None
        try:
            plan = self.prepare_decode(model, batch, buffer_slot=buffer_slot)
        except BaseException:
            for rows in self._decode_table_rows[buffer_slot].values():
                rows.invalidate()
            for backing in self._fused_drafter_block_tables[buffer_slot].values():
                self._drafter_table_rows[id(backing)].invalidate()
            raise
        return None if self.prepared_decode_requires_token(plan) else plan

    def prepare_decode(
        self,
        model: RuntimeModel,
        batch: DecodeBatch,
        *,
        buffer_slot: int,
    ) -> DSparkPreparedDecodePlan:
        """Build position-independent Host metadata while the prior step runs."""
        del model
        if self._compiled.decode is None:
            raise RuntimeError("DSpark kernels were not compiled for this runner")
        if not batch.allow_device_greedy_sampling:
            raise RuntimeError(
                "DSpark serving currently supports greedy decoding only "
                "(the kernels expose device greedy sampling; no temperature ABI yet)"
            )
        with profile_span("DSparkModelRunner.decode.prepare_early", cat="executor"):
            plan = self._plan_builder(batch, buffer_slot=buffer_slot)
            if self._compiled.decode_full_fused:
                inputs = self._stage_device_prepared_decode(plan)
                plan = replace(plan, dispatch_inputs=inputs)
            return plan

    def run_prepared_decode(
        self, model: RuntimeModel, batch: DecodeBatch, prepared: object
    ) -> DecodeResult:
        return self.execute_step(model, batch, prepared=prepared)

    def _execute_prepared_decode_step(
        self,
        model: RuntimeModel,
        batch: DecodeBatch,
        prepared: object,
    ) -> DecodeResult:
        """Late-bind mutable Host state and execute an early-prepared decode plan."""
        if not isinstance(prepared, DSparkPreparedDecodePlan):
            raise TypeError("DSpark prepared decode has an unexpected type")
        if tuple(batch.request_ids) != prepared.request_ids:
            raise ValueError("prepared DSpark decode request order changed before execution")
        if tuple(int(group) for group in batch.cache_partitions) != prepared.groups:
            raise ValueError("prepared DSpark decode cache partitions changed before execution")
        with profile_span("DSparkModelRunner.decode", cat="executor"):
            self._ensure_l3_shared_buffers(model)
            if self._compiled.decode_full_fused:
                return self.reclaim_prepared_decode(
                    self.dispatch_prepared_decode(model, batch, prepared)
                )
            with profile_span("DSparkModelRunner.decode.prepare_late", cat="executor"):
                inputs = self.prepare_decode_inputs(
                    model,
                    batch,
                    buffer_slot=prepared.buffer_slot,
                    plan=prepared,
                )
            return self._execute_decode(batch, inputs)

    def dispatch_prepared_decode(
        self, model: RuntimeModel, batch: DecodeBatch, prepared: object
    ) -> object:
        return self.execute_step(model, batch, prepared=prepared, asynchronous=True)

    def _dispatch_prepared_decode_step(
        self,
        model: RuntimeModel,
        batch: DecodeBatch,
        prepared: object,
    ) -> object:
        """Submit a completely bound one-L2 snapshot without waiting for outputs."""
        if not self._compiled.decode_full_fused:
            raise RuntimeError("split DSpark decode reclaim requires the one-L2 path")
        if not isinstance(prepared, DSparkPreparedDecodePlan):
            raise TypeError("DSpark prepared decode has an unexpected type")
        if tuple(batch.request_ids) != prepared.request_ids:
            raise ValueError("prepared DSpark decode request order changed before execution")
        if tuple(int(group) for group in batch.cache_partitions) != prepared.groups:
            raise ValueError("prepared DSpark decode cache partitions changed before execution")
        inputs = prepared.dispatch_inputs
        if inputs is None or inputs.dispatch_args is None:
            raise RuntimeError("DSpark fused decode was not fully bound during prepare")
        self._ensure_l3_shared_buffers(model)
        return self._ready_dispatch(batch, prepared)

    def _dispatch_ready_decode(self, batch, prepared):
        inputs = prepared.dispatch_inputs
        for request_id in inputs.request_ids:
            if not self._drafter_state(request_id).device_state_initialized:
                raise RuntimeError(
                    f"DSpark device state was not finalized during prefill for {request_id!r}"
                )
        with profile_span(
            "DSparkModelRunner.decode.stage_constraints",
            cat="constraints",
            args={"constrained_requests": len(batch.constraint_states) + len(batch.stop_token_masks)},
        ):
            draft_count_limits = self._stage_decode_grammar(batch, inputs)
        return self._launch_fused_decode(batch, inputs, draft_count_limits)

    def reclaim_prepared_decode(self, pending: object) -> DecodeResult:
        """Wait for one-L2 completion and materialize only compact Host outputs."""
        if not isinstance(pending, _DSparkPendingDecode):
            raise TypeError("DSpark pending decode has an unexpected type")
        return self._reclaim_fused_decode(pending)

    def _execute_decode(
        self,
        batch: DecodeBatch,
        inputs: DSparkPreparedDecodeInputs,
    ) -> DecodeResult:
        """Execute target, device acceptance, drafter, and Markov in FIFO order."""
        if self._compiled.decode_full_fused:
            with profile_span(
                "DSparkModelRunner.decode.stage_constraints",
                cat="constraints",
                args={"constrained_requests": len(batch.constraint_states) + len(batch.stop_token_masks)},
            ):
                draft_count_limits = self._stage_decode_grammar(batch, inputs)
            return self._reclaim_fused_decode(
                self._launch_fused_decode(batch, inputs, draft_count_limits)
            )
        with profile_span("DSparkModelRunner.decode.execute", cat="executor"):
            task_args = self._decode_task_args[inputs.buffer_slot]
            draft_count_limits = self._stage_decode_grammar(batch, inputs)
            fused_device_state = self._compiled.decode_device_state_fused
            if (
                self.speculative
                and not fused_device_state
                and self._compiled.state_prepare is not None
            ):
                self._prepare_target_inputs_on_device(inputs.buffer_slot, task_args)
            args = task_args.build()
            args = self._grammar_dispatch_args(
                args, task_args.names, constrained=self._has_token_masks(batch)
            )
            names = task_args.names
            if fused_device_state:
                names = (*names, *_FUSED_STATE_NAMES)
                args = (*args, *self._fused_decode_device_state_args(inputs.buffer_slot))
            args = align_positional_args(self._compiled.decode, names, args)
            try:
                with profile_span(
                    "DSparkModelRunner.decode.l3_dispatch",
                    cat="executor",
                    args={"actual_batch": len(batch.request_ids)},
                ):
                    self._run_l3(
                        self._compiled.decode, *args, config=self._decode_run_config
                    )
            except RuntimeError as exc:
                raise RuntimeError(
                    "DSpark packed decode dispatch failed "
                    f"(actual_batch={len(batch.request_ids)})"
                ) from exc
            sampled = task_args.tensors["sampled_ids"]
            num_draft_tokens = self._verified_draft_counts(inputs, draft_count_limits)
            if fused_device_state:
                accepted, rows_by_rank = self._accept_decode_outputs_on_device(
                    inputs, sampled, dispatch=False
                )
            elif self.speculative and self._compiled.state_accept is not None:
                accepted, rows_by_rank = self._accept_decode_outputs_on_device(
                    inputs, sampled
                )
            else:
                accepted, rows_by_rank = self._accept_decode_outputs_on_host(inputs, sampled)
            if any(rows_by_rank):
                self._run_decode_drafter(rows_by_rank, buffer_slot=inputs.buffer_slot)
            return DecodeResult(
                hidden_states=None,
                logits=None,
                accepted_token_ids=accepted,
                num_draft_tokens=num_draft_tokens,
            )

    def _verified_draft_counts(
        self, inputs: DSparkPreparedDecodeInputs, draft_count_limits: tuple[int, ...] | None = None
    ) -> list[int] | None:
        """Count consumed drafts before acceptance or redrafting mutates Host state."""
        if not self.speculative:
            return None
        max_position = self._require_rope_tables().max_position
        counts: list[int] = []
        limits = draft_count_limits or (self._compiled.layout.draft_tokens,) * len(inputs.request_ids)
        for request_id, speculative, limit in zip(
            inputs.request_ids, inputs.speculative_flags, limits, strict=True
        ):
            state = self._drafter_state(request_id)
            count = state.device_draft_count if state.device_draft_count is not None else len(state.pending_draft_tokens)
            count = min(count, limit)
            # Fused prepare runs ahead of acceptance and marks every row as
            # speculative. FIFO reclaim provides the previous step's Host
            # mirror; committed_count is the current device anchor. Apply the
            # same position limit as device acceptance without a device read.
            if not speculative or state.committed_count + count >= max_position:
                count = 0
            counts.append(count)
        return counts

    def _bind_fused_decode_args(
        self,
        inputs: DSparkPreparedDecodeInputs,
    ) -> tuple[Any, ...]:
        """Bind every one-L2 argument while the prepared slot is Host-owned."""
        task_args = self._decode_task_args[inputs.buffer_slot]
        bound_args = task_args.build()
        target_args = tuple(
            self._device_scratch.get((f"decode_pages_{inputs.buffer_slot}", name), value)
            for name, value in zip(
                task_args.names,
                bound_args,
                strict=True,
            )
            if name not in _DSPARK_FUSED_INTERNAL_PREPARE_NAMES and not name.startswith("eplb_")
        )
        return (
            *target_args,
            *self._fused_decode_device_state_args(inputs.buffer_slot),
            *self._fused_decode_prepare_args(inputs.buffer_slot),
            *self._fused_decode_drafter_args(inputs.buffer_slot),
            *(value for name, value in zip(task_args.names, bound_args, strict=True)
              if name.startswith("eplb_")),
        )

    def _launch_fused_decode(
        self,
        batch: DecodeBatch,
        inputs: DSparkPreparedDecodeInputs,
        draft_count_limits: tuple[int, ...] | None = None,
    ) -> _DSparkPendingDecode:
        """Submit one command-lane-complete one-L2 decode snapshot."""
        args = inputs.dispatch_args
        if args is None:
            # Direct synchronous callers may bypass ``prepare_decode``; keep
            # that compatibility path outside the steady serving pipeline.
            args = self._bind_fused_decode_args(inputs)
        task_names = self._decode_task_args[inputs.buffer_slot].names
        names = (
            *(name for name in task_names
              if name not in _DSPARK_FUSED_INTERNAL_PREPARE_NAMES and not name.startswith("eplb_")),
            *_FUSED_STATE_NAMES, *_FUSED_PREPARE_NAMES,
            *(f"draft_{name}" for name in (*_FUSED_DRAFTER_NAMES, *_FUSED_MARKOV_NAMES)),
            *(name for name in task_names if name.startswith("eplb_")),
        )
        args = self._grammar_dispatch_args(args, names, constrained=self._has_token_masks(batch))
        args = align_positional_args(self._compiled.decode, names, args)
        try:
            with profile_span(
                "DSparkModelRunner.decode.l3_dispatch",
                cat="executor",
                args={"actual_batch": len(batch.request_ids), "one_l2": True},
            ):
                dispatch = self._submit_l3(
                    self._compiled.decode,
                    *args,
                    config=self._decode_run_config,
                )
        except RuntimeError as exc:
            raise RuntimeError(
                "DSpark packed one-L2 decode dispatch failed "
                f"(actual_batch={len(batch.request_ids)})"
            ) from exc
        self._track_pending_decode_dispatch(inputs.buffer_slot, dispatch)
        return _DSparkPendingDecode(
            dispatch=dispatch,
            inputs=inputs,
            sampled_ids=self._decode_task_args[inputs.buffer_slot].tensors["sampled_ids"],
            draft_count_limits=draft_count_limits,
        )

    def _reclaim_fused_decode(self, pending: _DSparkPendingDecode) -> DecodeResult:
        """Read ping-ponged acceptance and diagnostic draft outputs."""
        completed = False
        try:
            pending.dispatch.wait()
            completed = True
        finally:
            self._consume_eplb_dispatch(pending.dispatch, success=completed)
            self._forget_pending_decode_dispatch(
                pending.inputs.buffer_slot,
                pending.dispatch,
            )
        with profile_span("DSparkModelRunner.decode.reclaim", cat="executor"):
            num_draft_tokens = self._verified_draft_counts(
                pending.inputs, pending.draft_count_limits
            )
            accepted, rows_by_rank = self._accept_decode_outputs_on_device(
                pending.inputs,
                pending.sampled_ids,
                dispatch=False,
            )
            self._collect_fused_decode_drafts(
                rows_by_rank,
                buffer_slot=pending.inputs.buffer_slot,
            )
        return DecodeResult(
            hidden_states=None,
            logits=None,
            accepted_token_ids=accepted,
            num_draft_tokens=num_draft_tokens,
        )

    def _fused_decode_device_state_args(self, buffer_slot: int) -> tuple[Any, ...]:
        """Append the persistent-state ABI consumed by the fused target L3."""
        state_buffers = self._dspark_state_buffers[buffer_slot]
        return (
            state_buffers.state_slot_ids,
            state_buffers.state_generations,
            self._materialize_dspark_device_state_tokens(),
            self._materialize_dspark_device_state_meta(),
            state_buffers.accepted_token_ids,
            state_buffers.accepted_counts,
        )

    def _fused_decode_drafter_args(self, buffer_slot: int) -> tuple[Any, ...]:
        """Append the drafter/Markov ABI consumed inside the one-L2 decode."""
        if self._fused_drafter_task_args and self._fused_markov_task_args:
            drafter_task_args = self._fused_drafter_task_args[buffer_slot]
            markov_task_args = self._fused_markov_task_args[buffer_slot]
            batch = self._fused_drafter_batches[buffer_slot]
            block_tables = self._fused_drafter_block_tables[buffer_slot]
        else:
            drafter_task_args = self._drafter_task_args
            markov_task_args = self._markov_task_args
            batch = self._fused_drafter_batch
            block_tables = self._drafter_block_table_staging
        if drafter_task_args is None or markov_task_args is None:
            raise RuntimeError("DSpark fused decode TaskArgs are not staged")
        if batch is None:
            raise RuntimeError("DSpark fused drafter batch was not staged")
        context_rows = batch * self._compiled.layout.decode_seq
        drafter_args = self._drafter_dispatch_args(
            batch,
            context_rows,
            task_args=drafter_task_args,
            block_table_staging=block_tables,
        )
        drafter = dict(
            zip(drafter_task_args.names, drafter_args, strict=True)
        )
        markov_args = self._markov_dispatch_args(batch, task_args=markov_task_args)
        markov = dict(zip(markov_task_args.names, markov_args, strict=True))

        return (
            *(drafter[name] for name in _FUSED_DRAFTER_NAMES),
            *(markov[name] for name in _FUSED_MARKOV_NAMES),
        )

    def _fused_decode_prepare_args(self, buffer_slot: int) -> tuple[Any, ...]:
        """Append group descriptors and resident RoPE tables for device prepare."""
        state_buffers = self._dspark_state_buffers[buffer_slot]
        if (
            state_buffers.group_state_slot_ids is None
            or state_buffers.group_state_generations is None
            or state_buffers.group_ori_block_tables is None
            or state_buffers.group_hca_cmp_block_tables is None
            or state_buffers.group_csa_cmp_block_tables is None
            or state_buffers.group_idx_block_tables is None
            or state_buffers.group_hca_state_block_tables is None
            or state_buffers.group_csa_state_block_tables is None
            or state_buffers.group_csa_inner_state_block_tables is None
        ):
            raise RuntimeError("DSpark group device-prepare buffers are unavailable")
        rope = self._materialize_dspark_rope_tables()
        args = (
            state_buffers.group_state_slot_ids,
            state_buffers.group_state_generations,
            state_buffers.group_ori_block_tables,
            state_buffers.group_hca_cmp_block_tables,
            state_buffers.group_csa_cmp_block_tables,
            state_buffers.group_idx_block_tables,
            state_buffers.group_hca_state_block_tables,
            state_buffers.group_csa_state_block_tables,
            state_buffers.group_csa_inner_state_block_tables,
            rope["swa_rope_cos_table"],
            rope["swa_rope_sin_table"],
            rope["ratio4_rope_cos_table"],
            rope["ratio4_rope_sin_table"],
            rope["ratio128_rope_cos_table"],
            rope["ratio128_rope_sin_table"],
        )
        return args

    def _collect_fused_decode_drafts(
        self,
        rows_by_rank: list[list[DSparkDrafterRequestRow]],
        *,
        buffer_slot: int,
    ) -> None:
        """Mirror the one-L2 Markov outputs into request scheduling state."""
        markov_task_args = (
            self._fused_markov_task_args[buffer_slot]
            if self._fused_markov_task_args
            else self._markov_task_args
        )
        if markov_task_args is None:
            raise RuntimeError("DSpark fused Markov outputs are not staged")
        batch = (
            self._fused_drafter_batches[buffer_slot]
            if self._fused_markov_task_args
            else self._fused_drafter_batch
        )
        if batch is None:
            raise RuntimeError("DSpark fused drafter batch was not staged")
        drafts = self._packed_host_prefix(
            markov_task_args.tensors["draft_token_ids"], batch
        )
        confidence = self._packed_host_prefix(
            markov_task_args.tensors["confidence_probs"], batch
        )
        for rank, rows in enumerate(rows_by_rank):
            for index, row in enumerate(rows):
                state = self._drafter_state(row.request_id)
                state.pending_draft_tokens = [int(value) for value in drafts[rank, index]]
                state.device_draft_count = None
                state.pending_confidence = [
                    float(value) for value in confidence[rank, index]
                ]
                if os.environ.get("PYPTO_DSPARK_DEBUG_ACCEPT") == "1" and state.verify_steps <= 3:
                    logger.info(
                        "DSpark redraft debug: path=one_l2 request=%s verify=%d rank=%d "
                        "row=%d anchor=%d accepted=%d last=%d drafts=%s confidence=%s",
                        row.request_id,
                        state.verify_steps,
                        rank,
                        index,
                        row.anchor,
                        row.valid_count,
                        row.token_source,
                        state.pending_draft_tokens,
                        [round(value, 6) for value in state.pending_confidence],
                    )
        self._active_drafter_target_hidden = None

    def _prepare_target_inputs_on_device(
        self,
        buffer_slot: int,
        task_args: TaskArgs,
    ) -> None:
        """Late-bind recurrent target inputs from persistent device state."""
        program = self._compiled.state_prepare
        if program is None or not self._dspark_state_buffers:
            raise RuntimeError("DSpark device-state prepare program is not available")
        state_buffers = self._dspark_state_buffers[buffer_slot]
        tensors = task_args.tensors
        with profile_span("DSparkModelRunner.decode.prepare_device", cat="executor"):
            self._run_l3(
                program,
                state_buffers.state_slot_ids,
                state_buffers.state_generations,
                self._materialize_dspark_device_state_tokens(),
                self._materialize_dspark_device_state_meta(),
                tensors["input_ids"],
                tensors["position_ids_local"],
                tensors["csa_kv_seq_lens"],
                tensors["hca_kv_seq_lens"],
                state_buffers.accepted_counts,
                config=self._decode_run_config,
            )

    def _accept_decode_outputs_on_device(
        self,
        inputs: DSparkPreparedDecodeInputs,
        sampled: torch.Tensor,
        *,
        dispatch: bool = True,
    ) -> tuple[list[list[int]], list[list[DSparkDrafterRequestRow]]]:
        """Run draft-prefix acceptance and recurrent-state advance on device."""
        program = self._compiled.state_accept
        if (dispatch and program is None) or not self._dspark_state_buffers:
            raise RuntimeError("DSpark device-state acceptance program is not available")
        layout = self._compiled.layout
        state_buffers = self._dspark_state_buffers[inputs.buffer_slot]
        drafter_hidden = None
        if dispatch:
            if any(
                value is None
                for value in (
                    state_buffers.sampled_row_offsets,
                    state_buffers.hidden_row_offsets,
                    state_buffers.context_positions,
                    state_buffers.context_valid,
                    state_buffers.last_sampled,
                    state_buffers.anchor_positions,
                    state_buffers.drafter_row_offsets,
                )
            ):
                raise RuntimeError("DSpark standalone accept scratch is unavailable")
            target_hidden = self._alloc_zeroed_stacked_tensor(
                "dspark_target_hidden",
                (layout.ranks, self._compiled.layout.decode_local_tokens, DSPARK_MAIN_HIDDEN_DIM),
                torch.bfloat16,
                scope="decode",
            )
            drafter_hidden = self._alloc_zeroed_stacked_tensor(
                "device_state_target_hidden",
                (layout.ranks, self._compiled.layout.drafter_context_rows, DSPARK_MAIN_HIDDEN_DIM),
                torch.bfloat16,
                scope="drafter",
            )
            with profile_span("DSparkModelRunner.decode.accept_device", cat="executor"):
                self._run_l3(
                    program,
                    state_buffers.state_slot_ids,
                    state_buffers.state_generations,
                    state_buffers.sampled_row_offsets,
                    state_buffers.hidden_row_offsets,
                    self._materialize_dspark_device_state_tokens(),
                    self._materialize_dspark_device_state_meta(),
                    sampled,
                    target_hidden,
                    state_buffers.accepted_token_ids,
                    state_buffers.accepted_counts,
                    drafter_hidden,
                    state_buffers.context_positions,
                    state_buffers.context_valid,
                    state_buffers.last_sampled,
                    state_buffers.anchor_positions,
                    state_buffers.drafter_row_offsets,
                    config=self._drafter_run_config,
                )

        accepted: list[list[int]] = []
        rows_by_rank: list[list[DSparkDrafterRequestRow]] = [
            [] for _ in range(layout.ranks)
        ]
        for request_id, rank, local_row in zip(
            inputs.request_ids, inputs.owner_ranks, inputs.owner_rows, strict=True
        ):
            state = self._drafter_state(request_id)
            count = int(state_buffers.accepted_counts[rank, local_row].item())
            if count < 1 or count > layout.decode_seq:
                raise RuntimeError(
                    f"DSpark device state returned invalid accepted count {count} "
                    f"for request {request_id!r}"
                )
            tokens = [
                int(token)
                for token in state_buffers.accepted_token_ids[rank, local_row, :count]
            ]
            accepted.append(tokens)
            state.verify_steps += 1
            state.proposed_tokens += self._compiled.layout.draft_tokens
            state.matched_drafts += count - 1
            state.accepted_tokens += count
            state.committed_count += count
            state.current_token_id = tokens[-1]
            # The standalone accept L3 publishes its compacted drafter row and
            # anchor through Host-visible scratch.  In the one-L2 path those
            # values are deliberately invocation-local: dense owner rows map
            # directly to the dense drafter batch, and the committed count is
            # the authoritative next anchor.  Reading the legacy scratch here
            # would reintroduce a stale cross-invocation dependency.
            drafter_row = (
                int(state_buffers.drafter_row_offsets[rank, local_row].item())
                if dispatch
                else local_row
            )
            if drafter_row >= 0:
                anchor = (
                    int(state_buffers.anchor_positions[rank, local_row].item())
                    if dispatch
                    else state.committed_count - 1
                )
                rows_by_rank[rank].append(
                    DSparkDrafterRequestRow(
                        request_id=request_id,
                        group=state.group,
                        lease=state.lease,
                        anchor=anchor,
                        valid_count=count,
                        token_source=tokens[-1],
                        hidden_row=drafter_row,
                        decode_mode=True,
                    )
                )
            else:
                state.pending_draft_tokens = []
                state.pending_confidence = []
        if drafter_hidden is not None:
            self._debug_dump_accepted_drafter_hidden(drafter_hidden, rows_by_rank)
        self._active_drafter_target_hidden = drafter_hidden
        self._maybe_log_acceptance()
        return accepted, rows_by_rank

    def _accept_decode_outputs_on_host(
        self,
        inputs: DSparkPreparedDecodeInputs,
        sampled: torch.Tensor,
    ) -> tuple[list[list[int]], list[list[DSparkDrafterRequestRow]]]:
        """Accept target samples and advance authoritative speculative Host state."""
        with profile_span("DSparkModelRunner.decode.accept_host", cat="executor"):
            accepted: list[list[int]] = []
            rows_by_rank: list[list[DSparkDrafterRequestRow]] = [
                [] for _ in range(self._compiled.layout.ranks)
            ]
            for index, (rank, row) in enumerate(inputs.sampled_slots):
                request_id = inputs.request_ids[index]
                state = self._drafter_states.get(request_id) if self.speculative else None
                if state is not None and inputs.speculative_flags[index]:
                    main = [
                        int(sampled[rank, row + offset, 0].item())
                        for offset in range(self._compiled.layout.decode_seq)
                    ]
                    tokens, matched = _accept_dspark_tokens(main, state.pending_draft_tokens)
                    state.verify_steps += 1
                    state.proposed_tokens += self._compiled.layout.draft_tokens
                    state.matched_drafts += matched
                    state.accepted_tokens += len(tokens)
                    state.committed_count += len(tokens)
                    accepted.append(tokens)
                    # The committed inputs span positions p..p+m (m+1 tokens),
                    # so the drafter's next anchor -- the last committed input
                    # position and the end of its context window -- is p+m,
                    # one before the next verify's anchor.
                    anchor = inputs.anchor_positions[index]
                    rows_by_rank[rank].append(
                        DSparkDrafterRequestRow(
                            request_id=request_id,
                            group=state.group,
                            lease=state.lease,
                            anchor=anchor + len(tokens) - 1,
                            valid_count=len(tokens),
                            token_source=tokens[-1],
                            hidden_row=inputs.verify_hidden_rows[index],
                            decode_mode=True,
                        )
                    )
                else:
                    token = int(sampled[rank, row, 0].item())
                    accepted.append([token])
                    if state is not None:
                        state.verify_steps += 1
                        state.accepted_tokens += 1
                        state.committed_count += 1
                        # A D-side adopted request intentionally has no
                        # Prefill-local drafter cache.  Its first target Decode
                        # is the correctness anchor; use that verified hidden
                        # row to bootstrap proposals for the next K7 step.
                        anchor = inputs.anchor_positions[index]
                        rows_by_rank[rank].append(
                            DSparkDrafterRequestRow(
                                request_id=request_id,
                                group=state.group,
                                lease=state.lease,
                                anchor=anchor,
                                valid_count=1,
                                token_source=token,
                                hidden_row=inputs.verify_hidden_rows[index],
                                decode_mode=True,
                            )
                        )
            self._maybe_log_acceptance()
            return accepted, rows_by_rank

    def _run_decode_drafter(
        self,
        rows_by_rank: list[list[DSparkDrafterRequestRow]],
        *,
        buffer_slot: int,
    ) -> None:
        """Redraft from the just-committed rows of every speculative request."""
        layout = self._compiled.layout
        # A request whose seven query positions would cross the position
        # ceiling simply gets no next draft: its state empties and the next
        # verify falls back to the single-anchor path instead of raising.
        max_position = self._require_rope_tables().max_position
        kept: list[list[DSparkDrafterRequestRow]] = [[] for _ in rows_by_rank]
        for rank, rows in enumerate(rows_by_rank):
            for row in rows:
                if row.anchor + self._compiled.layout.draft_tokens < max_position:
                    kept[rank].append(row)
                else:
                    state = self._drafter_state(row.request_id)
                    state.pending_draft_tokens = []
                    state.pending_confidence = []
        if not any(kept):
            return
        rows_by_rank = kept
        batch = next(
            size
            for size in DSPARK_DRAFTER_BATCHES
            if max(len(rows) for rows in rows_by_rank) <= size
        )
        context_rows = batch * layout.decode_seq
        # Device acceptance already packs each committed target-hidden span
        # into the dense drafter context layout.  No target-hidden D2H bounce
        # is needed in the steady-state loop.
        device_hidden = self._active_drafter_target_hidden
        host_hidden = None
        if device_hidden is None:
            mirror = self._read_drafter_hidden(self._drafter_hidden_mirror, rows=layout.decode_local_tokens)
            host_hidden = torch.zeros(
                (layout.ranks, context_rows, DSPARK_MAIN_HIDDEN_DIM), dtype=torch.bfloat16
            )
            for rank, rows in enumerate(rows_by_rank):
                for index, row in enumerate(rows):
                    source = mirror[rank, row.hidden_row : row.hidden_row + row.valid_count]
                    host_hidden[
                        rank,
                        index * layout.decode_seq : index * layout.decode_seq + row.valid_count,
                    ] = source
        self._prepare_drafter_inputs(
            rows_by_rank, hidden=host_hidden, context_rows=context_rows
        )
        self._run_drafter_and_markov(
            batch,
            context_rows,
            target_hidden=device_hidden,
            buffer_slot=buffer_slot,
            rows_by_rank=rows_by_rank,
        )
        drafts = self._packed_host_prefix(
            self._markov_task_args.tensors["draft_token_ids"], batch
        )
        confidence = self._packed_host_prefix(
            self._markov_task_args.tensors["confidence_probs"], batch
        )
        for rank, rows in enumerate(rows_by_rank):
            for index, row in enumerate(rows):
                state = self._drafter_state(row.request_id)
                state.pending_draft_tokens = [int(v) for v in drafts[rank, index]]
                state.pending_confidence = [float(v) for v in confidence[rank, index]]
                if os.environ.get("PYPTO_DSPARK_DEBUG_ACCEPT") == "1" and state.verify_steps <= 3:
                    logger.info(
                        "DSpark redraft debug: path=split_l3 request=%s verify=%d rank=%d "
                        "row=%d anchor=%d accepted=%d last=%d drafts=%s confidence=%s",
                        row.request_id,
                        state.verify_steps,
                        rank,
                        index,
                        row.anchor,
                        row.valid_count,
                        row.token_source,
                        state.pending_draft_tokens,
                        [round(value, 6) for value in state.pending_confidence],
                    )
        if (
            not self._compiled.draft_device_state_fused
            and self._compiled.state_commit is not None
        ):
            self._commit_dspark_drafts(
                buffer_slot=buffer_slot,
                batch=batch,
                rows_by_rank=rows_by_rank,
            )
        self._active_drafter_target_hidden = None

    def _maybe_log_acceptance(self) -> None:
        """Periodically report acceptance progress across live requests."""
        states = list(self._drafter_states.values())
        if not states:
            return
        self._acceptance_log_steps += 1
        # The first line is unconditional: a completion-time summary races
        # the worker shutdown after the last response, but every speculative
        # run emits this line at its first verify step.
        if self._acceptance_log_steps > 1 and self._acceptance_log_steps % 10:
            return
        proposed = sum(state.proposed_tokens for state in states)
        matched = sum(state.matched_drafts for state in states)
        accepted = sum(state.accepted_tokens for state in states)
        verifies = sum(state.verify_steps for state in states)
        fallbacks = sum(state.fallback_steps for state in states)
        logger.info(
            "DSpark speculation progress: requests=%d verifies=%d matched=%d "
            "proposed=%d accepted=%d mean_len=%.2f fallbacks=%d",
            len(states),
            verifies,
            matched,
            proposed,
            accepted,
            (accepted / verifies) if verifies else 0.0,
            fallbacks,
        )

    def dspark_speculation_summary(self) -> dict[str, float]:
        """Aggregate speculation counters before scheduler truncation."""
        states = list(self._drafter_states.values())
        verifies = sum(state.verify_steps for state in states)
        return {
            "requests": float(len(states)),
            "verify_steps": float(verifies),
            "proposed_drafts": float(sum(state.proposed_tokens for state in states)),
            "matched_drafts": float(sum(state.matched_drafts for state in states)),
            "accepted_tokens": float(sum(state.accepted_tokens for state in states)),
            "fallback_steps": float(sum(state.fallback_steps for state in states)),
            "mean_accepted_length": (
                sum(state.accepted_tokens for state in states) / verifies
            )
            if verifies
            else 0.0,
        }

    def _correct_dspark_seq_lens(self, batch: DecodeBatch) -> torch.Tensor:
        """Return request lengths corrected from the committed token stream.

        Async scheduling reserves the full speculative width when it queues
        the next decode command, before acceptance is known: after a verify
        at anchor 64 accepts one token, the queued command's ``seq_lens``
        already counts all seven reserved rows (73) instead of 65.  Once a
        request is seeded, the runner's committed count -- prompt plus every
        accepted token -- is the authoritative length, mirroring the MTP
        runner's ``_correct_mtp_seq_lens``.
        """
        actual_batch = len(batch.request_ids)
        corrected = batch.seq_lens[:actual_batch].detach().cpu().to(torch.int64).clone()
        if not self.speculative:
            return corrected
        for index, request_id in enumerate(batch.request_ids):
            state = self._drafter_states.get(request_id)
            if state is not None and state.prompt_len > 0:
                corrected[index] = state.committed_count + 1
        return corrected

    def _decode_assignment(self, batch: DecodeBatch) -> _DSparkGroupAssignment:
        """Assign batch rows to TP groups and rank-local request slots."""
        layout = self._compiled.layout
        actual_batch = len(batch.request_ids)
        if actual_batch <= 0:
            raise ValueError("DSpark decode batch must not be empty")
        if len(batch.cache_partitions) != actual_batch:
            raise ValueError("DSpark decode requires one cache partition per request")
        groups = tuple(int(group) for group in batch.cache_partitions)
        if min(groups) < 0 or max(groups) >= layout.partitions:
            raise ValueError(
                f"DSpark decode cache partitions must be in [0, {layout.partitions - 1}]"
            )
        requests_by_group: list[list[int]] = [[] for _ in range(layout.partitions)]
        for request_index, group in enumerate(groups):
            ordinal = len(requests_by_group[group])
            if ordinal >= layout.decode_capacity:
                raise ValueError(
                    f"DSpark TP group {group} decode batch exceeds local capacity "
                    f"{layout.decode_capacity}"
                )
            requests_by_group[group].append(request_index)
        # The fused decode graph is validated at its fixed physical tile. In
        # particular, qkv_proj_rope's KV tail path faults below its 8-row
        # vector tile and several downstream kernels assume the full aligned
        # T/KV_T extents. Keep inactive rows benign instead of exposing a
        # smaller dynamic shape to the device ABI.
        local_batch = layout.decode_local_batch
        active_by_group: list[list[tuple[int, int]]] = [[] for _ in range(layout.partitions)]
        ordinals = [0] * actual_batch
        for group, request_indices in enumerate(requests_by_group):
            owner_counts = [0] * layout.tp_size
            for ordinal, request_index in enumerate(request_indices):
                # The group stream is rank-major: slot ``s`` lives on TP rank
                # ``s // local_batch`` at its local row ``s % local_batch``.
                # Persistent state keeps its lease-selected owner across batch
                # compaction; other paths spread ordinals round-robin. Both
                # assignments keep every rank's active local rows dense.
                if self.speculative and (
                    self._compiled.state_accept is not None
                    or self._compiled.decode_full_fused
                ):
                    request_id = batch.request_ids[request_index]
                    state = self._drafter_states.get(request_id)
                    if state is None:
                        raise RuntimeError(
                            f"DSpark speculation is active but request {request_id!r} has "
                            "no drafter state (seeded before its first decode?)"
                        )
                    if state.group != group:
                        raise RuntimeError(
                            f"DSpark state group changed for {request_id!r}: "
                            f"state={state.group}, scheduled={group}"
                        )
                    owner = state.lease % layout.tp_size
                    local_row = owner_counts[owner]
                    owner_counts[owner] += 1
                    if local_row >= local_batch:
                        raise ValueError(
                            f"DSpark TP owner rank {owner} exceeds local capacity {local_batch}"
                        )
                    stream_slot = owner * local_batch + local_row
                else:
                    stream_slot = (
                        (ordinal % layout.tp_size) * local_batch
                        + ordinal // layout.tp_size
                    )
                active_by_group[group].append((request_index, stream_slot))
                ordinals[request_index] = ordinal
        return _DSparkGroupAssignment(
            groups=tuple(groups),
            ordinals=tuple(ordinals),
            active_by_group=tuple(tuple(rows) for rows in active_by_group),
        )

    def _initialize_decode_table_rows(self) -> None:
        """Bind final filler IDs once, before any model dispatch can use the pools."""
        if not self._compiled.decode_full_fused or not self._dspark_state_buffers:
            return
        layout = self._compiled.layout
        scratch = self._scratch_blocks()
        fields = {"cmp_c128": "hca_cmp", "cmp_c4": "csa_cmp"}
        owner_fields = {"cmp_c128": "hca_cmp_block_table", "cmp_c4": "csa_cmp_block_table",
                        "idx": "csa_idx_block_table"}
        self._decode_table_rows = []
        for slot, buffers in enumerate(self._dspark_state_buffers):
            tables = {}
            for group in range(layout.partitions):
                begin = group * layout.tp_size
                end = begin + layout.tp_size
                for name in DSPARK_CACHE_GROUP_NAMES:
                    target = getattr(buffers, f"group_{fields.get(name, name)}_block_tables")
                    owner = self._decode_task_args[slot].tensors[owner_fields[name]] if name in owner_fields else None
                    tables[group, name] = DecodeTableRows(
                        target[begin], ring=name not in ("cmp_c128", "cmp_c4", "idx"),
                        fillers=scratch[name], replicas=tuple(target[rank] for rank in range(begin + 1, end)),
                        owner=owner[begin:end].view(-1, target.shape[-1]) if owner is not None else None,
                    )
            self._decode_table_rows.append(tables)

    def _prepare_decode_plan(
        self,
        batch: DecodeBatch,
        *,
        buffer_slot: int,
    ) -> DSparkPreparedDecodePlan:
        """Build position-independent metadata in the selected ping-pong slot."""
        with self._pending_decode_dispatch_lock:
            if buffer_slot in self._pending_decode_dispatches:
                raise RuntimeError(f"Cannot prepare decode buffer {buffer_slot} while its dispatch is pending")
        if buffer_slot < 0 or buffer_slot >= len(self._decode_task_args):
            raise ValueError(
                f"DSpark decode buffer_slot must be in [0, {len(self._decode_task_args)}), "
                f"got {buffer_slot}"
            )
        layout = self._compiled.layout
        if self.speculative:
            missing = [
                request_id
                for request_id in batch.request_ids
                if request_id not in self._drafter_states
            ]
            if missing:
                raise RuntimeError(
                    "DSpark speculation is active but request "
                    f"{missing[0]!r} has no drafter state "
                    "(seeded before its first decode?)"
                )
        assignment = self._decode_assignment(batch)
        actual_batch = len(batch.request_ids)
        group_batch = layout.decode_batch
        builder = self.cache_metadata
        scratch = self._scratch_blocks()
        request_blocks = tuple(
            self._normalize_group_block_ids(
                batch.block_ids_by_group,
                actual_batch=actual_batch,
            )
        )
        if (batch.decode_group_definitions and self._compiled.decode_full_fused
                and self.runtime_extension is None):
            owner = self._cache_group_num_blocks
            batch.validated_decode_groups = {
                (request_id, name): CheckedDecodeBlocks(blocks[name], owner, owner[name])
                for request_id, raw, blocks in zip(
                    batch.request_ids, batch.block_ids_by_group, request_blocks, strict=True,
                )
                for name in batch.decode_group_definitions.get(request_id, {})
                if isinstance(raw.get(name), (list, tuple))
            }

        def batch_tables(name, ids, *, depth: int, ring: bool, out: torch.Tensor | None = None):
            if direct_shared:
                cached = self._decode_table_rows[buffer_slot][group, name]
                for row, blocks in enumerate(ids):
                    cached.update(row, identities[row], blocks)
                return cached.table
            lower = builder.ring_tables if ring else builder.absolute_tables
            return lower(ids, depth=depth, out=out)

        group_plans: list[_DSparkDecodeGroupPlan] = []
        owner_ranks = [-1] * actual_batch
        owner_rows = [-1] * actual_batch
        direct_shared = bool(
            self._compiled.decode_full_fused and self._dspark_state_buffers
        )
        state_buffers = self._dspark_state_buffers[buffer_slot] if direct_shared else None
        if state_buffers is not None:
            required_group_buffers = (
                state_buffers.group_state_slot_ids,
                state_buffers.group_state_generations,
                state_buffers.group_ori_block_tables,
                state_buffers.group_hca_cmp_block_tables,
                state_buffers.group_csa_cmp_block_tables,
                state_buffers.group_idx_block_tables,
                state_buffers.group_hca_state_block_tables,
                state_buffers.group_csa_state_block_tables,
                state_buffers.group_csa_inner_state_block_tables,
            )
            if any(value is None for value in required_group_buffers):
                raise RuntimeError("DSpark group device-state descriptors are unavailable")
            state_slot_ids = state_buffers.state_slot_ids
            state_generations = state_buffers.state_generations
            group_state_slot_ids = state_buffers.group_state_slot_ids
            group_state_generations = state_buffers.group_state_generations
            group_ori_block_tables = state_buffers.group_ori_block_tables
            group_hca_cmp_block_tables = state_buffers.group_hca_cmp_block_tables
            group_csa_cmp_block_tables = state_buffers.group_csa_cmp_block_tables
            group_idx_block_tables = state_buffers.group_idx_block_tables
            group_hca_state_block_tables = state_buffers.group_hca_state_block_tables
            group_csa_state_block_tables = state_buffers.group_csa_state_block_tables
            group_csa_inner_state_block_tables = (
                state_buffers.group_csa_inner_state_block_tables
            )
            state_slot_ids.fill_(-1)
            state_generations.fill_(-1)
            group_state_slot_ids.fill_(-1)
            group_state_generations.fill_(-1)
        else:
            state_slot_ids = torch.full(
                (layout.ranks, layout.decode_local_batch), -1, dtype=torch.int32
            )
            state_generations = torch.full_like(state_slot_ids, -1)
            group_state_slot_ids = torch.full(
                (layout.ranks, layout.decode_batch), -1, dtype=torch.int32
            )
            group_state_generations = torch.full_like(group_state_slot_ids, -1)
            group_ori_block_tables = torch.empty(
                (layout.ranks, layout.decode_batch, DSPARK_DECODE_ORI_TABLE_BLOCKS),
                dtype=torch.int32,
            )
            group_hca_cmp_block_tables = torch.empty(
                (layout.ranks, layout.decode_batch, layout.hca_cmp_table_blocks),
                dtype=torch.int32,
            )
            group_csa_cmp_block_tables = torch.empty(
                (layout.ranks, layout.decode_batch, DSPARK_DECODE_CMP_C4_TABLE_BLOCKS),
                dtype=torch.int32,
            )
            group_idx_block_tables = torch.empty(
                (layout.ranks, layout.decode_batch, DSPARK_DECODE_IDX_TABLE_BLOCKS),
                dtype=torch.int32,
            )
            group_hca_state_block_tables = torch.empty(
                (
                    layout.ranks,
                    layout.decode_batch,
                    self._decode_state_table_depth("hca_state"),
                ),
                dtype=torch.int32,
            )
            group_csa_state_block_tables = torch.empty(
                (
                    layout.ranks,
                    layout.decode_batch,
                    self._decode_state_table_depth("csa_state"),
                ),
                dtype=torch.int32,
            )
            group_csa_inner_state_block_tables = torch.empty_like(
                group_csa_state_block_tables
            )
        sampled_row_offsets = torch.full_like(state_slot_ids, -1)
        hidden_row_offsets = torch.full_like(state_slot_ids, -1)
        for group in range(layout.partitions):
            request_indices: list[int | None] = [None] * group_batch
            for request_index, stream_slot in assignment.active_by_group[group]:
                request_indices[stream_slot] = request_index
                if self.speculative:
                    request_id = batch.request_ids[request_index]
                    state = self._drafter_state(request_id)
                    if state.group != group:
                        raise RuntimeError(
                            f"DSpark state group changed for {request_id!r}: "
                            f"state={state.group}, scheduled={group}"
                        )
                    rank = group * layout.tp_size + stream_slot // layout.decode_local_batch
                    local_row = stream_slot % layout.decode_local_batch
                    owner_ranks[request_index] = rank
                    owner_rows[request_index] = local_row
                    state_slot_ids[rank, local_row] = state.lease
                    state_generations[rank, local_row] = state.generation
                    group_rank_begin = group * layout.tp_size
                    group_rank_end = group_rank_begin + layout.tp_size
                    group_state_slot_ids[
                        group_rank_begin:group_rank_end, stream_slot
                    ] = state.lease
                    group_state_generations[
                        group_rank_begin:group_rank_end, stream_slot
                    ] = state.generation
                    sampled_row_offsets[rank, local_row] = local_row * layout.decode_seq
                    hidden_row_offsets[rank, local_row] = local_row * layout.decode_seq
            anchor_flags = torch.tensor(
                [request_index is not None for request_index in request_indices],
                dtype=torch.bool,
            )

            def blocks(row: int, name: str) -> tuple[int, ...]:
                request_index = request_indices[row]
                if request_index is None:
                    return (scratch[name][row],)
                return request_blocks[request_index][name]

            blocks_by_name = {
                name: tuple(blocks(row, name) for row in range(group_batch))
                for name in DSPARK_CACHE_GROUP_NAMES
            }
            identities = tuple(
                (batch.request_ids[index], self._drafter_state(batch.request_ids[index]).generation)
                if index is not None and self.speculative
                else ((batch.request_ids[index], 0) if index is not None else None)
                for index in request_indices
            )
            host_state_tables = not self._compiled.decode_full_fused
            group_rank_begin = group * layout.tp_size
            group_rank_end = group_rank_begin + layout.tp_size
            group_plan = _DSparkDecodeGroupPlan(
                request_indices=tuple(request_indices),
                anchor_flags=anchor_flags,
                ori_tables=batch_tables(
                    "ori",
                    blocks_by_name["ori"],
                    depth=DSPARK_DECODE_ORI_TABLE_BLOCKS,
                    ring=True,
                    out=(
                        group_ori_block_tables[group_rank_begin]
                        if direct_shared
                        else None
                    ),
                ),
                hca_cmp_tables=batch_tables(
                    "cmp_c128",
                    blocks_by_name["cmp_c128"],
                    depth=layout.hca_cmp_table_blocks,
                    ring=False,
                    out=(
                        group_hca_cmp_block_tables[group_rank_begin]
                        if direct_shared
                        else None
                    ),
                ),
                csa_cmp_tables=batch_tables(
                    "cmp_c4",
                    blocks_by_name["cmp_c4"],
                    depth=DSPARK_DECODE_CMP_C4_TABLE_BLOCKS,
                    ring=False,
                    out=(
                        group_csa_cmp_block_tables[group_rank_begin]
                        if direct_shared
                        else None
                    ),
                ),
                idx_tables=batch_tables(
                    "idx",
                    blocks_by_name["idx"],
                    depth=DSPARK_DECODE_IDX_TABLE_BLOCKS,
                    ring=False,
                    out=(
                        group_idx_block_tables[group_rank_begin]
                        if direct_shared
                        else None
                    ),
                ),
                hca_state_tables=(
                    batch_tables(
                        "hca_state",
                        blocks_by_name["hca_state"],
                        depth=DSPARK_DECODE_HCA_STATE_TABLE_BLOCKS,
                        ring=True,
                    )
                    if host_state_tables
                    else None
                ),
                csa_state_tables=(
                    batch_tables(
                        "csa_state",
                        blocks_by_name["csa_state"],
                        depth=self._compiled.layout.csa_state_table_blocks,
                        ring=True,
                    )
                    if host_state_tables
                    else None
                ),
                csa_inner_state_tables=(
                    batch_tables(
                        "csa_inner_state",
                        blocks_by_name["csa_inner_state"],
                        depth=self._compiled.layout.csa_state_table_blocks,
                        ring=True,
                    )
                    if host_state_tables
                    else None
                ),
            )
            group_plans.append(group_plan)
            for target, values in (
                (group_ori_block_tables, group_plan.ori_tables),
                (group_hca_cmp_block_tables, group_plan.hca_cmp_tables),
                (group_csa_cmp_block_tables, group_plan.csa_cmp_tables),
                (group_idx_block_tables, group_plan.idx_tables),
            ):
                source = target[group_rank_begin]
                if not direct_shared:
                    source.copy_(values)
                    for rank in range(group_rank_begin + 1, group_rank_end):
                        target[rank].copy_(source)
            group_hca_state_tables = batch_tables(
                "hca_state",
                blocks_by_name["hca_state"],
                depth=self._decode_state_table_depth("hca_state"),
                ring=True,
                out=(
                    group_hca_state_block_tables[group_rank_begin]
                    if direct_shared
                    else None
                ),
            )
            group_csa_state_tables = batch_tables(
                "csa_state",
                blocks_by_name["csa_state"],
                depth=self._decode_state_table_depth("csa_state"),
                ring=True,
                out=(
                    group_csa_state_block_tables[group_rank_begin]
                    if direct_shared
                    else None
                ),
            )
            group_csa_inner_state_tables = batch_tables(
                "csa_inner_state",
                blocks_by_name["csa_inner_state"],
                depth=self._decode_state_table_depth("csa_state"),
                ring=True,
                out=(
                    group_csa_inner_state_block_tables[group_rank_begin]
                    if direct_shared
                    else None
                ),
            )
            for target, values in (
                (group_hca_state_block_tables, group_hca_state_tables),
                (group_csa_state_block_tables, group_csa_state_tables),
                (group_csa_inner_state_block_tables, group_csa_inner_state_tables),
            ):
                source = target[group_rank_begin]
                if not direct_shared:
                    source.copy_(values)
                    for rank in range(group_rank_begin + 1, group_rank_end):
                        target[rank].copy_(source)
        prepared = DSparkPreparedDecodePlan(
            request_ids=tuple(batch.request_ids),
            groups=assignment.groups,
            group_ordinals=assignment.ordinals,
            assignment=assignment,
            request_blocks=request_blocks,
            group_plans=tuple(group_plans),
            state_slot_ids=state_slot_ids,
            state_generations=state_generations,
            group_state_slot_ids=group_state_slot_ids,
            group_state_generations=group_state_generations,
            group_ori_block_tables=group_ori_block_tables,
            group_hca_cmp_block_tables=group_hca_cmp_block_tables,
            group_csa_cmp_block_tables=group_csa_cmp_block_tables,
            group_idx_block_tables=group_idx_block_tables,
            group_hca_state_block_tables=group_hca_state_block_tables,
            group_csa_state_block_tables=group_csa_state_block_tables,
            group_csa_inner_state_block_tables=group_csa_inner_state_block_tables,
            sampled_row_offsets=sampled_row_offsets,
            hidden_row_offsets=hidden_row_offsets,
            owner_ranks=tuple(owner_ranks),
            owner_rows=tuple(owner_rows),
            buffer_slot=buffer_slot,
        )
        if self.speculative and self._dspark_state_buffers and not direct_shared:
            state_buffers = self._dspark_state_buffers[buffer_slot]
            copy_shared(
                state_buffers.state_slot_ids,
                prepared.state_slot_ids,
                name="dspark_state_slot_ids",
            )
            copy_shared(
                state_buffers.state_generations,
                prepared.state_generations,
                name="dspark_state_generations",
            )
            if (
                state_buffers.group_state_slot_ids is None
                or state_buffers.group_state_generations is None
                or state_buffers.group_ori_block_tables is None
                or state_buffers.group_hca_cmp_block_tables is None
                or state_buffers.group_csa_cmp_block_tables is None
                or state_buffers.group_idx_block_tables is None
                or state_buffers.group_hca_state_block_tables is None
                or state_buffers.group_csa_state_block_tables is None
                or state_buffers.group_csa_inner_state_block_tables is None
            ):
                raise RuntimeError("DSpark group device-state descriptors are unavailable")
            copy_shared(
                state_buffers.group_state_slot_ids,
                prepared.group_state_slot_ids,
                name="dspark_group_state_slot_ids",
            )
            copy_shared(
                state_buffers.group_state_generations,
                prepared.group_state_generations,
                name="dspark_group_state_generations",
            )
            copy_shared(
                state_buffers.group_ori_block_tables,
                prepared.group_ori_block_tables,
                name="dspark_group_ori_block_tables",
            )
            copy_shared(
                state_buffers.group_hca_cmp_block_tables,
                prepared.group_hca_cmp_block_tables,
                name="dspark_group_hca_cmp_block_tables",
            )
            copy_shared(
                state_buffers.group_csa_cmp_block_tables,
                prepared.group_csa_cmp_block_tables,
                name="dspark_group_csa_cmp_block_tables",
            )
            copy_shared(
                state_buffers.group_idx_block_tables,
                prepared.group_idx_block_tables,
                name="dspark_group_idx_block_tables",
            )
            copy_shared(
                state_buffers.group_hca_state_block_tables,
                prepared.group_hca_state_block_tables,
                name="dspark_group_hca_state_block_tables",
            )
            copy_shared(
                state_buffers.group_csa_state_block_tables,
                prepared.group_csa_state_block_tables,
                name="dspark_group_csa_state_block_tables",
            )
            copy_shared(
                state_buffers.group_csa_inner_state_block_tables,
                prepared.group_csa_inner_state_block_tables,
                name="dspark_group_csa_inner_state_block_tables",
            )
            if not self._compiled.decode_full_fused:
                if state_buffers.hidden_row_offsets is None:
                    raise RuntimeError("DSpark hidden-row scratch is unavailable")
                copy_shared(
                    state_buffers.hidden_row_offsets,
                    prepared.hidden_row_offsets,
                    name="dspark_hidden_row_offsets",
                )
        return prepared

    def _stage_device_prepared_decode(
        self, plan: DSparkPreparedDecodePlan
    ) -> DSparkPreparedDecodeInputs:
        """Stage only acceptance-independent inputs for a fused device-state step."""
        layout = self._compiled.layout
        task_args = self._decode_task_args[plan.buffer_slot]
        staged = task_args.tensors
        local_batch = layout.decode_local_batch
        staged["num_tokens_per_owner"].zero_()
        for group, group_plan in enumerate(plan.group_plans):
            ranks = range(group * layout.tp_size, (group + 1) * layout.tp_size)
            for rank in ranks:
                tp_rank = rank % layout.tp_size
                local_requests = slice(
                    tp_rank * local_batch,
                    (tp_rank + 1) * local_batch,
                )
                active_requests = int(
                    group_plan.anchor_flags[local_requests].sum().item()
                )
                staged["num_tokens_per_owner"][rank] = (
                    active_requests * layout.decode_seq
                )
                # Physical group/owner tables were updated together on the
                # prepare lane; unchanged rows need no second full-table copy.
                # State transaction tables are acceptance-dependent and are
                # rebuilt by the device preamble from the physical rings.
        self._stage_fused_decode_drafter_inputs(
            request_ids=plan.request_ids,
            anchors=(0,) * len(plan.request_ids),
            owner_ranks=plan.owner_ranks,
            owner_rows=plan.owner_rows,
            stage_rope=False,
            buffer_slot=plan.buffer_slot,
        )
        sampled_slots = tuple(
            (rank, row * layout.decode_seq)
            for rank, row in zip(plan.owner_ranks, plan.owner_rows, strict=True)
        )
        inputs = DSparkPreparedDecodeInputs(
            request_ids=plan.request_ids,
            groups=plan.groups,
            group_ordinals=plan.group_ordinals,
            anchor_positions=(0,) * len(plan.request_ids),
            input_ids=None,
            position_ids_local=None,
            position_ids=None,
            logit_row_indices=None,
            sampled_slots=sampled_slots,
            speculative_flags=(True,) * len(plan.request_ids),
            verify_hidden_rows=tuple(
                row * layout.decode_seq for row in plan.owner_rows
            ),
            owner_ranks=plan.owner_ranks,
            owner_rows=plan.owner_rows,
            buffer_slot=plan.buffer_slot,
        )
        return replace(inputs, dispatch_args=self._bind_fused_decode_args(inputs))

    def prepare_decode_inputs(
        self,
        model: RuntimeModel,
        batch: DecodeBatch,
        *,
        buffer_slot: int = 0,
        plan: DSparkPreparedDecodePlan | None = None,
    ) -> DSparkPreparedDecodeInputs:
        """Late-bind mutable Host state and stage one decode execution slot."""
        del model
        layout = self._compiled.layout
        if plan is None:
            plan = self._plan_builder(batch, buffer_slot=buffer_slot)
        elif plan.buffer_slot != buffer_slot:
            raise ValueError(
                f"prepared DSpark slot {plan.buffer_slot} does not match requested slot {buffer_slot}"
            )
        assignment = plan.assignment
        task_args = self._decode_task_args[buffer_slot]
        local_batch = layout.decode_local_batch
        staged = task_args.tensors
        group_batch = layout.decode_batch
        local_tokens = local_batch * layout.decode_seq
        builder = self.cache_metadata
        rope = self._require_rope_tables()
        max_position = rope.max_position
        actual_batch = len(batch.request_ids)

        anchors = [
            max(int(length) - 1, 0)
            for length in self._correct_dspark_seq_lens(batch).tolist()
        ]
        # Speculative rows stage pending drafts into verify rows 1..7 and
        # publish all eight.  A row falls back to the single-anchor contract
        # when its window cannot fit under the position ceiling (clamped
        # duplicate positions must never carry real publication slots) or at
        # a legitimate terminal transition without drafts.
        speculative_flags: list[bool] = []
        pending_drafts: list[list[int]] = []
        if self.speculative:
            for index in range(actual_batch):
                request_id = batch.request_ids[index]
                state = self._drafter_states.get(request_id)
                if state is None:
                    raise RuntimeError(
                        f"DSpark speculation is active but request {request_id!r} has "
                        "no drafter state (seeded before its first decode?)"
                    )
                drafts = state.pending_draft_tokens
                window_fits = anchors[index] + layout.decode_seq <= max_position
                if len(drafts) == self._compiled.layout.draft_tokens and window_fits:
                    speculative_flags.append(True)
                    pending_drafts.append(list(drafts))
                else:
                    speculative_flags.append(False)
                    pending_drafts.append([])
                    state.fallback_steps += 1
        else:
            speculative_flags = [False] * actual_batch
            pending_drafts = [[] for _ in range(actual_batch)]
        token_rows = (
            batch.token_ids[:actual_batch]
            .detach()
            .cpu()
            .to(torch.long)
            .reshape(actual_batch, -1)[:, 0]
        )

        # ---- per-group group-row and query-row positions ----
        # group_positions[g, slot, s]: the group stream row positions; filler
        # slots use a benign 0..7 window on scratch pages.
        filler_positions = torch.arange(layout.decode_seq, dtype=torch.int64)
        group_positions = filler_positions.view(1, 1, -1).expand(
            layout.partitions, group_batch, layout.decode_seq
        ).clone()
        group_tokens = torch.full(
            (layout.partitions, group_batch, layout.decode_seq),
            DSPARK_NOISE_TOKEN_ID,
            dtype=torch.int64,
        )
        for group in range(layout.partitions):
            for request_index, stream_slot in assignment.active_by_group[group]:
                anchor = anchors[request_index]
                positions = torch.arange(layout.decode_seq, dtype=torch.int64) + anchor
                positions = positions.clamp(max=max_position - 1)
                group_positions[group, stream_slot] = positions
                group_tokens[group, stream_slot, 0] = int(token_rows[request_index])
                if speculative_flags[request_index]:
                    # Verify rows 1..7 carry the pending draft chain; the
                    # target computes all eight rows and the device greedy
                    # sampler emits one sample per logit row.
                    for offset, draft in enumerate(pending_drafts[request_index]):
                        group_tokens[group, stream_slot, 1 + offset] = int(draft)

        # ---- stage per-rank tensors ----
        logit_rows = staged["logit_row_indices"]
        logit_rows.fill_(-1)
        owner_token_counts = staged["num_tokens_per_owner"]
        owner_token_counts.zero_()
        sampled_slots: list[tuple[int, int]] = [(-1, -1)] * actual_batch
        verify_hidden_rows: list[int] = [-1] * actual_batch
        scratch = self._scratch_blocks()

        for group in range(layout.partitions):
            group_plan = plan.group_plans[group]
            ranks = tuple(range(group * layout.tp_size, (group + 1) * layout.tp_size))
            positions = group_positions[group]  # [decode_batch, seq]
            positions_flat = positions.reshape(-1)
            tokens_flat = group_tokens[group].reshape(-1)
            anchor_flags = group_plan.anchor_flags
            starts = positions[:, 0]
            # Position-independent tables were built on the command/prepare lane.
            # Split decode maps raw KV through compact physical ring pages.
            # Fused device prepare still consumes the full absolute-position table.
            ori_block_ids = [
                plan.request_blocks[request_index]["ori"]
                if request_index is not None
                else (scratch["ori"][row],)
                for row, request_index in enumerate(group_plan.request_indices)
            ]
            hca_cmp_tables = group_plan.hca_cmp_tables
            csa_cmp_tables = group_plan.csa_cmp_tables
            idx_tables = group_plan.idx_tables
            hca_state_tables = group_plan.hca_state_tables
            if hca_state_tables is None:
                raise RuntimeError(
                    "DSpark split decode requires Host-lowered HCA state tables"
                )
            # The CSA state rings are addressed by absolute position modulo
            # the 16-token transaction ring, so every page this window writes
            # (anchor..anchor+7) must resolve to its own absolute page id.
            # Building the trailing table at the anchor leaves the pages past
            # anchor//2 on stale ids, so a speculative write at anchor+2 lands
            # where the next step's rebuilt table never reads it back.  Build
            # at the window's end instead: window and recent-history pages all
            # keep their absolute ids, and the anchor-only milestone-1 write
            # resolves to the same slot either way.
            csa_state_tables = torch.stack(
                [
                    builder.trailing_ring_table(
                        plan.request_blocks[group_plan.request_indices[row]]["csa_state"],
                        position=int(starts[row].item()) + layout.decode_seq - 1,
                        page_tokens=DSPARK_C4_STATE_PAGE_TOKENS,
                        depth=self._compiled.layout.csa_state_table_blocks,
                    )
                    if anchor_flags[row]
                    else builder.ring_table(
                        (scratch["csa_state"][row],),
                        depth=self._compiled.layout.csa_state_table_blocks,
                    )
                    for row in range(group_batch)
                ]
            )
            csa_inner_tables = torch.stack(
                [
                    builder.trailing_ring_table(
                        plan.request_blocks[group_plan.request_indices[row]]["csa_inner_state"],
                        position=int(starts[row].item()) + layout.decode_seq - 1,
                        page_tokens=DSPARK_C4_STATE_PAGE_TOKENS,
                        depth=self._compiled.layout.csa_state_table_blocks,
                    )
                    if anchor_flags[row]
                    else builder.ring_table(
                        (scratch["csa_inner_state"][row],),
                        depth=self._compiled.layout.csa_state_table_blocks,
                    )
                    for row in range(group_batch)
                ]
            )
            # Speculative rows eagerly publish the full eight-row window:
            # every stale position a truncated acceptance leaves behind falls
            # inside the next dispatch's window and is rewritten with correct
            # tokens before any read (reads stay bounded by kv_seq_lens).
            row_flags = [
                speculative_flags[request_index]
                if request_index is not None
                else False
                for request_index in group_plan.request_indices
            ]
            commit = torch.where(
                torch.tensor(row_flags, dtype=torch.bool),
                torch.full((group_batch,), layout.decode_seq, dtype=torch.int64),
                torch.ones((group_batch,), dtype=torch.int64),
            )
            committed_rows = anchor_flags.unsqueeze(-1) & (
                torch.arange(positions.shape[-1]).unsqueeze(0) < commit.unsqueeze(-1)
            )
            # The transaction ring holds eight history rows plus this step's
            # eager projection writes. Gate uncommitted draft rows before mapping.
            csa_state_ring_positions = positions % self._compiled.layout.csa_state_ring_tokens
            csa_state_slots = builder.paged_slot_mapping(
                csa_state_ring_positions, csa_state_tables,
                block_size=DSPARK_C4_STATE_PAGE_TOKENS,
            )
            csa_inner_state_slots = builder.paged_slot_mapping(
                csa_state_ring_positions, csa_inner_tables,
                block_size=DSPARK_C4_STATE_PAGE_TOKENS,
            )
            raw_slots = torch.where(
                committed_rows,
                builder.ring_slot_mapping(
                    positions, ori_block_ids, block_size=layout.block_size
                ),
                torch.full_like(positions, -1),
            ).reshape(-1)
            mappings = {
                "swa_slot_mapping": raw_slots,
                "hca_ori_slot_mapping": raw_slots,
                "csa_ori_slot_mapping": raw_slots,
                "hca_cmp_slot_mapping": builder.compressed_slot_mapping(
                    positions, hca_cmp_tables, compress_ratio=128,
                    commit_tokens=commit,
                ).reshape(group_batch, layout.decode_seq),
                "csa_cmp_slot_mapping": builder.compressed_slot_mapping(
                    positions, csa_cmp_tables, compress_ratio=4,
                    commit_tokens=commit,
                ).reshape(group_batch, layout.decode_seq),
                "csa_idx_slot_mapping": builder.compressed_slot_mapping(
                    positions, idx_tables, compress_ratio=4,
                    commit_tokens=commit,
                ).reshape(group_batch, layout.decode_seq),
                "hca_state_slot_mapping": torch.where(
                    committed_rows,
                    builder.state_slot_mapping(
                        positions,
                        hca_state_tables,
                        state_page_tokens=DSPARK_C128_STATE_PAGE_TOKENS,
                    ),
                    torch.full_like(positions, -1),
                ).reshape(-1),
                "csa_state_slot_mapping": torch.where(
                    committed_rows,
                    csa_state_slots,
                    torch.full_like(csa_state_slots, -1),
                ).reshape(-1),
                "csa_inner_state_slot_mapping": torch.where(
                    committed_rows,
                    csa_inner_state_slots,
                    torch.full_like(csa_inner_state_slots, -1),
                ).reshape(-1),
            }
            for name in (
                "hca_cmp_slot_mapping",
                "csa_cmp_slot_mapping",
                "csa_idx_slot_mapping",
            ):
                mappings[name] = torch.where(
                    anchor_flags.unsqueeze(-1),
                    mappings[name],
                    torch.full_like(mappings[name], -1),
                ).reshape(-1)
            kv_seq_lens = torch.where(
                anchor_flags,
                (starts + commit).to(torch.int32),
                torch.zeros_like(starts, dtype=torch.int32),
            )
            # Every attention family consumes the same raw-KV window lowering.
            swa_indices, swa_lens = builder.ring_swa_window_indices_and_lens(
                positions, ori_block_ids
            )
            boundary_positions = (starts - starts % 128).clamp(min=0)
            hca_cmp_cos = rope.gather(rope.ratio128_half_cos, boundary_positions)
            hca_cmp_sin = rope.gather(rope.ratio128_half_sin, boundary_positions)
            cmp_positions_flat = torch.where(
                (positions_flat + 1) % 4 == 0,
                positions_flat - 3,
                torch.zeros_like(positions_flat),
            )
            group_cos = rope.gather(rope.swa_cos, positions_flat).to(torch.bfloat16)
            group_sin = rope.gather(rope.swa_sin, positions_flat).to(torch.bfloat16)
            compressed_group_cos = rope.gather(
                rope.ratio128_cos, positions_flat
            ).to(torch.bfloat16)
            compressed_group_sin = rope.gather(
                rope.ratio128_sin, positions_flat
            ).to(torch.bfloat16)
            csa_cmp_cos = rope.gather(
                rope.ratio4_cos, cmp_positions_flat.clamp(min=0)
            ).to(torch.bfloat16)
            csa_cmp_sin = rope.gather(
                rope.ratio4_sin, cmp_positions_flat.clamp(min=0)
            ).to(torch.bfloat16)
            for rank in ranks:
                tp_rank = rank % layout.tp_size
                local_tokens_slice = slice(
                    tp_rank * local_tokens,
                    (tp_rank + 1) * local_tokens,
                )
                local_requests_slice = slice(
                    tp_rank * local_batch,
                    (tp_rank + 1) * local_batch,
                )
                active_requests = int(anchor_flags[local_requests_slice].sum().item())
                active_tokens = active_requests * layout.decode_seq
                owner_token_counts[rank] = active_tokens
                for name, value in mappings.items():
                    staged[name][rank] = value.to(staged[name].dtype)
                staged["position_ids"][rank] = positions_flat.to(torch.int32)
                # The RoPE tables ride the owner-token T_DYN axis since
                # pypto-lib#1182: stage the rank's own slice of the group
                # stream (the rank's query rows are its contiguous slice).
                staged["freqs_cos"][rank] = group_cos[local_tokens_slice]
                staged["freqs_sin"][rank] = group_sin[local_tokens_slice]
                staged["compressed_freqs_cos"][rank] = compressed_group_cos[
                    local_tokens_slice
                ]
                staged["compressed_freqs_sin"][rank] = compressed_group_sin[
                    local_tokens_slice
                ]
                staged["position_ids_local"][rank] = positions_flat[local_tokens_slice].to(
                    torch.int32
                )
                local_input_ids = tokens_flat[local_tokens_slice].clone()
                local_input_ids[active_tokens:] = 0
                staged["input_ids"][rank] = local_input_ids
                staged["csa_cmp_freqs_cos"][rank] = csa_cmp_cos
                staged["csa_cmp_freqs_sin"][rank] = csa_cmp_sin
                staged["hca_cmp_freqs_cos"][rank] = hca_cmp_cos
                staged["hca_cmp_freqs_sin"][rank] = hca_cmp_sin
                # Rank-local request tables and lengths.
                staged["csa_cmp_block_table"][rank] = csa_cmp_tables[local_requests_slice]
                staged["csa_idx_block_table"][rank] = idx_tables[local_requests_slice]
                staged["hca_cmp_block_table"][rank] = hca_cmp_tables[local_requests_slice]
                staged["csa_kv_seq_lens"][rank] = kv_seq_lens[local_requests_slice]
                staged["hca_kv_seq_lens"][rank] = kv_seq_lens[local_requests_slice]
                for name, value in (
                    ("swa_indices", swa_indices),
                    ("swa_lens", swa_lens),
                    ("csa_window_swa_indices", swa_indices),
                    ("csa_window_swa_lens", swa_lens),
                    ("hca_window_swa_indices", swa_indices),
                    ("hca_window_swa_lens", swa_lens),
                ):
                    local_value = value[local_tokens_slice].clone()
                    if name.endswith("indices"):
                        local_value[active_tokens:] = -1
                    else:
                        local_value[active_tokens:] = 0
                    staged[name][rank] = local_value.to(staged[name].dtype)
                # Group-replicated state tables.
                staged["hca_compress_state_block_table"][rank] = hca_state_tables
                staged["csa_compress_state_block_table"][rank] = csa_state_tables
                staged["csa_inner_compress_state_block_table"][rank] = csa_inner_tables
                # Logit rows: one anchor entry per active request on this
                # rank; speculative rows enumerate all eight window rows so
                # the device greedy sampler emits one prediction per row.
                # ``entry`` is the packed output row the sampler writes and
                # the readback consumes; ``anchor_entry`` is the hidden-row
                # base the drafter's context scatters from.
                entry = 0
                for local_index in range(local_batch):
                    stream_row = tp_rank * local_batch + local_index
                    if not bool(anchor_flags[stream_row]):
                        continue
                    request_index = group_plan.request_indices[stream_row]
                    assert request_index is not None
                    anchor_entry = local_index * layout.decode_seq
                    width = (
                        layout.decode_seq
                        if speculative_flags[request_index]
                        else 1
                    )
                    for offset in range(width):
                        logit_rows[rank, entry + offset] = anchor_entry + offset
                    sampled_slots[request_index] = (rank, entry)
                    verify_hidden_rows[request_index] = anchor_entry
                    entry += width

        if self.speculative and self._dspark_state_buffers:
            sampled_offsets = torch.full_like(plan.sampled_row_offsets, -1)
            for request_index, (rank, sampled_row) in enumerate(sampled_slots):
                if rank >= 0 and sampled_row >= 0:
                    sampled_offsets[rank, plan.owner_rows[request_index]] = sampled_row
            if not self._compiled.decode_full_fused:
                sampled_row_offsets = self._dspark_state_buffers[
                    buffer_slot
                ].sampled_row_offsets
                if sampled_row_offsets is None:
                    raise RuntimeError("DSpark sampled-row scratch is unavailable")
                copy_shared(
                    sampled_row_offsets,
                    sampled_offsets,
                    name="dspark_sampled_row_offsets",
                )
            if self._compiled.decode_full_fused:
                self._stage_fused_decode_drafter_inputs(
                    request_ids=batch.request_ids,
                    anchors=anchors,
                    owner_ranks=plan.owner_ranks,
                    owner_rows=plan.owner_rows,
                    buffer_slot=buffer_slot,
                )

        return DSparkPreparedDecodeInputs(
            request_ids=tuple(batch.request_ids),
            groups=assignment.groups,
            group_ordinals=assignment.ordinals,
            anchor_positions=tuple(anchors),
            input_ids=staged["input_ids"],
            position_ids_local=staged["position_ids_local"],
            position_ids=staged["position_ids"],
            logit_row_indices=logit_rows,
            sampled_slots=tuple(sampled_slots),
            speculative_flags=tuple(speculative_flags),
            verify_hidden_rows=tuple(verify_hidden_rows),
            owner_ranks=plan.owner_ranks,
            owner_rows=plan.owner_rows,
            buffer_slot=buffer_slot,
        )

    def _stage_fused_decode_drafter_inputs(
        self,
        *,
        request_ids: Sequence[str],
        anchors: Sequence[int],
        owner_ranks: Sequence[int],
        owner_rows: Sequence[int],
        stage_rope: bool = True,
        buffer_slot: int = 0,
    ) -> None:
        """Stage acceptance-independent inputs for the one-L2 decode step."""
        layout = self._compiled.layout
        rows_by_rank: list[list[DSparkDrafterRequestRow]] = [
            [] for _ in range(layout.ranks)
        ]
        for request_id, anchor, rank, local_row in zip(
            request_ids, anchors, owner_ranks, owner_rows, strict=True
        ):
            state = self._drafter_state(request_id)
            if local_row != len(rows_by_rank[rank]):
                raise RuntimeError(
                    "DSpark fused decode requires dense rank-local request rows"
                )
            rows_by_rank[rank].append(
                DSparkDrafterRequestRow(
                    request_id=request_id,
                    group=state.group,
                    lease=state.lease,
                    anchor=int(anchor),
                    valid_count=layout.decode_seq,
                    token_source=0,
                    hidden_row=local_row * layout.decode_seq,
                    decode_mode=True,
                )
            )
        max_rows = max(len(rows) for rows in rows_by_rank)
        batch = next(
            (size for size in DSPARK_DRAFTER_BATCHES if max_rows <= size),
            None,
        )
        if batch is None:
            raise ValueError(
                f"DSpark one-L2 drafter supports at most {DSPARK_DRAFTER_MAX_BATCH} "
                f"live rank-local rows, got {max_rows}"
            )
        self._fused_drafter_batch = batch
        if self._fused_drafter_block_tables:
            self._fused_drafter_batches[buffer_slot] = batch
            block_tables = self._fused_drafter_block_tables[buffer_slot]
            self._drafter_block_tables(rows_by_rank, batch, staging=block_tables)
        else:
            block_tables = self._drafter_block_table_staging
            self._drafter_block_tables(rows_by_rank, batch)

        if not stage_rope:
            return

        rope_candidates = (
            self._fused_drafter_rope_candidates[buffer_slot]
            if self._fused_drafter_rope_candidates
            else self._drafter_rope_candidates
        )
        if not rope_candidates:
            raise RuntimeError(
                "DSpark fused one-L2 builds drafter RoPE candidates on device"
            )

        rope = self._require_rope_tables()
        candidate_rows = DSPARK_DRAFTER_ROPE_CANDIDATE_ROWS
        positions = torch.zeros(
            (layout.ranks, batch, candidate_rows),
            dtype=torch.int64,
        )
        for anchor, rank, local_row in zip(
            anchors, owner_ranks, owner_rows, strict=True
        ):
            positions[rank, local_row] = torch.arange(
                int(anchor), int(anchor) + candidate_rows, dtype=torch.int64
            ).clamp(max=rope.max_position - 1)
        flat_positions = positions.reshape(-1)
        self._packed_host_prefix(
            rope_candidates["rope_cos_candidates"], batch
        ).copy_(
            rope.gather(rope.swa_cos, flat_positions)
            .reshape(*positions.shape, DSPARK_ROPE_HEAD_DIM)
            .to(torch.bfloat16)
        )
        self._packed_host_prefix(
            rope_candidates["rope_sin_candidates"], batch
        ).copy_(
            rope.gather(rope.swa_sin, flat_positions)
            .reshape(*positions.shape, DSPARK_ROPE_HEAD_DIM)
            .to(torch.bfloat16)
        )

    def _scratch_blocks(self) -> dict[str, tuple[int, ...]]:
        """One isolated scratch page per kernel row and cache family."""
        scratch: dict[str, tuple[int, ...]] = {}
        for name in DSPARK_CACHE_GROUP_NAMES:
            base = self._cache_group_num_blocks[name]
            scratch[name] = tuple(base + row for row in range(self._compiled.layout.decode_batch))
        return scratch

    def _normalize_group_block_ids(
        self,
        rows: Sequence[dict[str, Sequence[int]]],
        *,
        actual_batch: int,
    ) -> tuple[dict[str, tuple[int, ...]], ...]:
        """Validate and normalize grouped scheduler metadata for active rows."""
        if not rows or len(rows) != actual_batch:
            raise ValueError(
                f"grouped KV metadata has {len(rows) if rows else 0} rows, "
                f"expected batch {actual_batch}"
            )
        normalized = []
        for row_index, row in enumerate(rows):
            missing = [name for name in DSPARK_CACHE_GROUP_NAMES if not row.get(name)]
            if missing:
                raise ValueError(
                    f"row {row_index} is missing grouped KV blocks: {', '.join(missing)}"
                )
            entry = {}
            for name in DSPARK_CACHE_GROUP_NAMES:
                incoming = row[name]
                if (isinstance(incoming, CheckedDecodeBlocks)
                        and incoming.owner is self._cache_group_num_blocks
                        and incoming.upper_bound == self._cache_group_num_blocks[name]):
                    entry[name] = incoming.ids
                    continue
                blocks = tuple(int(block_id) for block_id in incoming)
                # Immutable prefix pages may be shared across requests, but
                # two logical pages of the same request must never alias.
                if len(blocks) != len(set(blocks)):
                    raise ValueError("a grouped KV row must not repeat physical blocks")
                if any(block_id < 0 or block_id >= self._cache_group_num_blocks[name] for block_id in blocks):
                    raise ValueError(
                        f"grouped KV block IDs for {name} must be in "
                        f"[0, {self._cache_group_num_blocks[name]}); "
                        f"[{self._cache_group_num_blocks[name]}, "
                        f"{self._cache_group_num_blocks[name] + self._compiled.layout.decode_batch}) "
                        "is reserved for kernel padding"
                    )
                entry[name] = blocks
            normalized.append(entry)
        return tuple(normalized)

    def _require_rope_tables(self) -> DSparkRopeTables:
        if self._compiled.rope is None:
            raise RuntimeError("DSpark RoPE tables are not initialized")
        return self._compiled.rope

    # ------------------------------------------------------------------
    # speculative drafter: leases, block rings, and staging (milestone 2)
    # ------------------------------------------------------------------
    def _reserve_drafter_state(
        self, request_id: str, *, group: int, prompt_len: int, defer_device_clear: bool = False
    ) -> _DSparkDraftRequestState:
        """Take a stable group-local lease for one newly prefilled request.

        The lease is independent of the request's current compute rank or dense
        batch row: ``_decode_assignment`` recomputes those every dispatch, so
        keying drafter storage to them would corrupt a surviving request
        whenever admission or removal reshuffles a batch.
        """
        existing = self._drafter_states.get(request_id)
        if existing is not None:
            raise RuntimeError(
                f"DSpark drafter state already exists for request {request_id!r}"
            )
        free = self._drafter_free_leases.get(group)
        if not free:
            raise RuntimeError(
                f"DSpark drafter leases exhausted for TP group {group} "
                f"({self._compiled.layout.decode_batch} live requests per group)"
            )
        lease = free[-1]
        dirty_key = (group, lease)
        if dirty_key in self._drafter_dirty_leases and not defer_device_clear:
            # Keep the lease on the free list until every rank replica has
            # been cleared.  A failed scrub therefore cannot publish a partly
            # sanitized lease to a new request.
            if self.speculative:
                self._clear_drafter_lease(group, lease)
            self._drafter_dirty_leases.remove(dirty_key)
        free.pop()
        self._drafter_lease_generations[group][lease] += 1
        state = _DSparkDraftRequestState(
            group=group,
            lease=lease,
            generation=self._drafter_lease_generations[group][lease],
            prompt_len=prompt_len,
        )
        self._drafter_states[request_id] = state
        return state

    def _clear_drafter_lease(self, group: int, lease: int) -> None:
        """Synchronously zero one reused K7 KV ring on every TP replica.

        The drafter pools live for the whole process and are addressed by a
        stable six-block lease.  PD adoption deliberately does not transfer P
        drafter state, so the first D redraft must begin from an empty private
        history rather than bytes retained by the previous lease owner.
        """
        cache = self._device_scratch.get(("drafter", "kv_caches"))
        if cache is None:
            raise RuntimeError("DSpark drafter KV pool is not materialized")
        if not 0 <= group < self._compiled.layout.partitions:
            raise ValueError("DSpark drafter group is outside the runtime topology")
        if not 0 <= lease < self._compiled.layout.decode_batch:
            raise ValueError("DSpark drafter lease is outside the private pool")

        block_nbytes = DSPARK_BLOCK_SIZE * DSPARK_HEAD_DIM * 2
        lease_nbytes = DSPARK_DRAFTER_RING_BLOCKS * block_nbytes
        zero = self._drafter_lease_zero
        if zero is None or zero.numel() != lease_nbytes:
            zero = torch.zeros(lease_nbytes, dtype=torch.uint8)
            self._drafter_lease_zero = zero

        worker = self._shared_l3_worker()
        layer_stride = DSPARK_DRAFTER_KV_BLOCKS * block_nbytes
        lease_offset = lease * DSPARK_DRAFTER_RING_BLOCKS * block_nbytes
        first_rank = group * self._compiled.layout.tp_size
        for rank in range(first_rank, first_rank + self._compiled.layout.tp_size):
            shard = cache.shards[rank]
            for layer in range(DSPARK_DRAFT_LAYERS):
                worker.copy_to(
                    shard.data_ptr,
                    zero.data_ptr(),
                    lease_nbytes,
                    dst_offset=layer * layer_stride + lease_offset,
                    worker_id=rank,
                )

    def _drafter_state(self, request_id: str) -> _DSparkDraftRequestState:
        state = self._drafter_states.get(request_id)
        if state is None:
            raise KeyError(f"DSpark drafter state is missing for request {request_id!r}")
        return state

    def _drafter_ring_rows(self, base_block: int) -> torch.Tensor:
        """Rotated ring block ids ``[DSPARK_DRAFT_LAYERS, TABLE_BLOCKS]``.

        Each logical block maps to ``base + (L + 7*layer) % RING`` so the three
        draft layers rotate over the same six-block private range and a
        128-deep window plus the seven query rows never aliases itself.
        """
        return torch.from_numpy(self._drafter_layer_patterns).to(torch.int64) + base_block

    def _drafter_block_tables(
        self,
        rows_by_rank: list[list[DSparkDrafterRequestRow]],
        batch: int,
        *,
        staging: dict[int, torch.Tensor] | None = None,
    ) -> None:
        """Stage dense lease rings into the batch's shared block-table buffer."""
        tables = (self._drafter_block_table_staging if staging is None else staging).get(batch)
        if tables is None:
            raise RuntimeError(
                f"DSpark drafter block-table staging for batch {batch} is not allocated"
            )
        cached = self._drafter_table_rows[id(tables)]
        for rank, rows in enumerate(rows_by_rank):
            for index in range(batch):
                if index < len(rows):
                    row = rows[index]
                    generation = self._drafter_lease_generations[row.group][row.lease]
                    identity = (row.request_id, row.group, row.lease, generation)
                    cached.update(rank, index, identity, row.lease * DSPARK_DRAFTER_RING_BLOCKS)
                else:
                    cached.update(rank, index, None, DSPARK_DRAFTER_FILLER_BLOCK_BASE)

    @staticmethod
    def _drafter_slots_for_positions(
        ring_rows: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Map absolute positions through one lease ring; ``-1`` where unmapped."""
        valid = positions >= 0
        safe = positions.clamp(min=0)
        logical = safe // DSPARK_BLOCK_SIZE
        index = (
            logical.clamp(max=DSPARK_DRAFTER_TABLE_BLOCKS - 1)
            .unsqueeze(0)
            .expand(ring_rows.shape[0], -1)
        )
        block = ring_rows.gather(1, index)
        slot = block * DSPARK_BLOCK_SIZE + safe % DSPARK_BLOCK_SIZE
        return torch.where(valid, slot, torch.full_like(slot, -1))

    def _prepare_drafter_inputs(
        self,
        rows_by_rank: list[list[DSparkDrafterRequestRow]],
        *,
        hidden: torch.Tensor | None,
        context_rows: int,
        seed_contexts: dict[int, tuple[int, torch.Tensor]] | None = None,
    ) -> tuple[int, int]:
        """Stage one world-wide drafter (+ markov) dispatch.

        ``rows_by_rank`` holds each rank's dense real rows; ``hidden`` is the
        already-read ``[ranks, context_rows, MAIN_HIDDEN_DIM]`` backbone tap
        (zero rows for padding and fillers); every rank's real row count must
        stay within the uniform padded batch.  Context rows end at each
        request's anchor; the group assembly replicates every group row's slot
        on all four ranks of the group (the drafter's KV-replica contract).
        Returns ``(batch, context_rows)`` for the dispatch-args slicing.
        """
        if self._drafter_task_args is None or self._markov_task_args is None:
            raise RuntimeError("DSpark drafter TaskArgs are not staged")
        layout = self._compiled.layout
        ranks = layout.ranks
        tp = layout.tp_size
        real_counts = [len(rows) for rows in rows_by_rank]
        batch = next(
            (size for size in DSPARK_DRAFTER_BATCHES if max(real_counts) <= size),
            None,
        )
        if batch is None or max(real_counts) > DSPARK_DRAFTER_MAX_BATCH:
            raise ValueError(
                f"DSpark drafter batch must be one of {DSPARK_DRAFTER_BATCHES}, "
                f"got up to {max(real_counts)} real rows"
            )
        # The group-context tensors dispatch through fixed shared extents, so
        # callers stage a bucket extent and pad padding rows with position
        # zero / -1 slots themselves.
        if context_rows not in self._compiled.layout.drafter_context_buckets:
            raise ValueError(
                f"DSpark drafter context rows {context_rows} must be one of "
                f"{self._compiled.layout.drafter_context_buckets}"
            )
        context_staging = self._drafter_context_staging[context_rows]
        group_context = tp * context_rows
        query_rows = DSPARK_DRAFTER_MAX_BATCH * self._compiled.layout.draft_tokens
        group_query = tp * query_rows
        rope = self._require_rope_tables()
        max_position = rope.max_position

        task_args = self._drafter_task_args
        tensors = task_args.tensors
        # Dim-1 dynamic names dispatch as packed prefixes (contiguous-from-
        # front), so every stage and readback must go through the same packed
        # view: writing the max-sized slot directly would land at rank stride
        # and the dispatch would read another rank's rows.
        selectors = {
            name: self._packed_host_prefix(tensors[name], batch)
            for name in (
                "num_sampled",
                "last_sampled",
                "next_prefill_tokens",
                "anchor_positions",
            )
        }
        for view in selectors.values():
            view.zero_()
        if hidden is not None:
            self._packed_host_prefix(tensors["target_hidden"], context_rows).copy_(hidden)
        self._drafter_block_tables(rows_by_rank, batch)
        tensors["query_group_position_ids"].zero_()
        tensors["query_group_slot_mapping"].fill_(-1)
        context_staging["context_group_position_ids"].zero_()
        context_staging["context_group_slot_mapping"].fill_(-1)

        # Per-rank local staging, then rank-major group assembly.  ``local``
        # arrays are indexed [rank, ...]; group arrays concatenate the four
        # CP ranks of each group so every rank carries the group's rows.
        context_positions_local = torch.zeros(
            (ranks, context_rows), dtype=torch.int64
        )
        context_valid_local = torch.zeros(
            (ranks, context_rows, DSPARK_DRAFT_LAYERS), dtype=torch.bool
        )
        context_slots_local = torch.full(
            (ranks, DSPARK_DRAFT_LAYERS, context_rows), -1, dtype=torch.int64
        )
        query_positions_local = torch.zeros((ranks, query_rows), dtype=torch.int64)
        query_valid_local = torch.zeros(
            (ranks, query_rows, DSPARK_DRAFT_LAYERS), dtype=torch.bool
        )
        # Prefill seeding stages the prompt tail as the group context: every
        # rank of the group carries its rank-major band of the tail (padded
        # with -1 positions to the uniform extent), and the seed request's
        # batch row (on its group leader) selects its token through
        # ``next_prefill_tokens`` instead of ``last_sampled``.
        if seed_contexts:
            for group, (lease, tail_positions) in seed_contexts.items():
                ring = self._drafter_ring_rows(lease * DSPARK_DRAFTER_RING_BLOCKS)
                for member in range(tp):
                    rank = group * tp + member
                    start = member * context_rows
                    positions = tail_positions[start : start + context_rows]
                    rows_here = int((positions >= 0).sum())
                    if rows_here:
                        context_positions_local[rank, :rows_here] = positions[:rows_here]
                        context_valid_local[rank, :rows_here, :] = True
                        context_slots_local[rank, :, :rows_here] = (
                            self._drafter_slots_for_positions(ring, positions[:rows_here])
                        )
        for rank, rows in enumerate(rows_by_rank):
            for index, row in enumerate(rows):
                selectors["num_sampled"][rank, index] = 1 if row.decode_mode else 0
                if row.decode_mode:
                    selectors["last_sampled"][rank, index] = row.token_source
                else:
                    selectors["next_prefill_tokens"][rank, index] = row.token_source
                selectors["anchor_positions"][rank, index] = row.anchor
                base = row.lease * DSPARK_DRAFTER_RING_BLOCKS
                ring = self._drafter_ring_rows(base)
                # Context: the request's ``valid_count`` committed rows ending
                # at the anchor, at dense row offsets index*DECODE_SEQ.
                start = index * layout.decode_seq
                for offset in range(row.valid_count):
                    position = row.anchor - row.valid_count + 1 + offset
                    if position < 0 or position >= max_position:
                        raise ValueError(
                            f"DSpark drafter context position {position} outside "
                            f"[0, {max_position}) for request {row.request_id!r}"
                        )
                    context_positions_local[rank, start + offset] = position
                    context_valid_local[rank, start + offset, :] = True
                # Query: fresh draft positions after the anchor.
                for offset in range(self._compiled.layout.draft_tokens):
                    position = row.anchor + 1 + offset
                    if position >= max_position:
                        raise ValueError(
                            f"DSpark drafter query position {position} exceeds the "
                            f"rope table for request {row.request_id!r}"
                        )
                    token = index * self._compiled.layout.draft_tokens + offset
                    query_positions_local[rank, token] = position
                    query_valid_local[rank, token, :] = True
                # Slot mappings are computed per rank from the OWNER's lease
                # ring; the group assembly below replicates them so all four
                # ranks of the group write their pool replicas.
        query_slots_local = torch.full(
            (ranks, DSPARK_DRAFT_LAYERS, query_rows), -1, dtype=torch.int64
        )
        for rank, rows in enumerate(rows_by_rank):
            for index, row in enumerate(rows):
                ring = self._drafter_ring_rows(row.lease * DSPARK_DRAFTER_RING_BLOCKS)
                start = index * layout.decode_seq
                for offset in range(row.valid_count):
                    local_row = start + offset
                    if context_valid_local[rank, local_row, 0]:
                        slots = self._drafter_slots_for_positions(
                            ring,
                            context_positions_local[rank, local_row : local_row + 1],
                        )
                        context_slots_local[rank, :, local_row] = slots.reshape(-1)
                for offset in range(self._compiled.layout.draft_tokens):
                    token = index * self._compiled.layout.draft_tokens + offset
                    if query_valid_local[rank, token, 0]:
                        slots = self._drafter_slots_for_positions(
                            ring,
                            query_positions_local[rank, token : token + 1],
                        )
                        query_slots_local[rank, :, token] = slots.reshape(-1)

        for rank in range(ranks):
            group_base = rank // tp * tp
            group_slice = slice(group_base, group_base + tp)
            group_positions = (
                context_positions_local[group_slice].reshape(-1).to(torch.int64)
            )
            group_slots = (
                context_slots_local[group_slice]
                .permute(1, 0, 2)
                .reshape(DSPARK_DRAFT_LAYERS, -1)
            )
            context_staging["context_group_position_ids"][rank, :group_context] = (
                group_positions.to(torch.int32)
            )
            tensors["query_group_position_ids"][rank] = (
                query_positions_local[group_slice].reshape(-1).to(torch.int32)
            )
            # Group slots keep the layer axis first: [layers, 4 * rows].
            context_staging["context_group_slot_mapping"][rank, :, :group_context] = (
                group_slots
            )
            tensors["query_group_slot_mapping"][rank] = (
                query_slots_local[group_slice]
                .permute(1, 0, 2)
                .reshape(DSPARK_DRAFT_LAYERS, -1)
            )
            gather_positions = torch.where(
                group_slots[0] >= 0, group_positions, torch.zeros_like(group_positions)
            )
            context_staging["context_group_freqs_cos"][rank, :group_context] = (
                rope.gather(rope.swa_cos, gather_positions).to(torch.bfloat16)
            )
            context_staging["context_group_freqs_sin"][rank, :group_context] = (
                rope.gather(rope.swa_sin, gather_positions).to(torch.bfloat16)
            )
            local_query = query_positions_local[rank]
            local_query_mask = query_valid_local[rank, :, 0]
            gather_query = torch.where(
                local_query_mask, local_query, torch.zeros_like(local_query)
            )
            tensors["query_freqs_cos"][rank] = rope.gather(
                rope.swa_cos, gather_query
            ).to(torch.bfloat16)
            tensors["query_freqs_sin"][rank] = rope.gather(
                rope.swa_sin, gather_query
            ).to(torch.bfloat16)
            group_query_positions = tensors["query_group_position_ids"][rank].to(
                torch.int64
            )
            group_query_mask = query_valid_local[group_slice][:, :, 0].reshape(-1)
            gather_group_query = torch.where(
                group_query_mask, group_query_positions, torch.zeros_like(group_query_positions)
            )
            tensors["query_group_freqs_cos"][rank] = rope.gather(
                rope.swa_cos, gather_group_query
            ).to(torch.bfloat16)
            tensors["query_group_freqs_sin"][rank] = rope.gather(
                rope.swa_sin, gather_group_query
            ).to(torch.bfloat16)

        # Markov consumes the same request-state tensors plus its own logit
        # rows: one row per (request, step) over the dense padded batch.  Its
        # selectors also dispatch packed, so stage through the packed views.
        markov_tensors = self._markov_task_args.tensors
        for name in ("num_sampled", "last_sampled", "next_prefill_tokens"):
            self._packed_host_prefix(markov_tensors[name], batch).copy_(selectors[name])
        markov_tensors["logit_row_indices"].fill_(-1)
        for rank, rows in enumerate(rows_by_rank):
            real = len(rows)
            if real:
                markov_tensors["logit_row_indices"][rank, : real * self._compiled.layout.draft_tokens] = (
                    torch.arange(real * self._compiled.layout.draft_tokens, dtype=torch.int32)
                )
        return batch, context_rows

    def _prefill_generation_row(self, generation: int) -> torch.Tensor:
        grant = torch.zeros(DSPARK_STATE_META_WIDTH, dtype=torch.int32)
        grant[DSparkStateMetaColumn.GENERATION] = generation
        grant[DSparkStateMetaColumn.POSITION_LIMIT] = self._require_rope_tables().max_position
        return grant

    def _grant_prefill_generations(
        self, request_ids: Sequence[str], *,
        prepared_rows: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        """Publish lease ownership before any descriptor-driven device preparation."""
        layout = self._compiled.layout
        worker = self._shared_l3_worker()
        meta = self._materialize_dspark_device_state_meta()
        positions = self._device_scratch[("prefill_state", "positions")]
        for request_id in request_ids:
            state = self._drafter_state(request_id)
            if state.prefill_generation_initialized:
                continue
            if prepared_rows is None:
                grant = self._prefill_generation_row(state.generation)
                ring = torch.full((DSPARK_SLIDING_WINDOW,), -1, dtype=torch.int32)
            else:
                grant, ring = prepared_rows[request_id]
            for rank in range(state.group * layout.tp_size, (state.group + 1) * layout.tp_size):
                for target, source in ((meta, grant), (positions, ring)):
                    row_bytes = source.numel() * source.element_size()
                    worker.copy_to(
                        target.shards[rank].data_ptr, source.data_ptr(), row_bytes,
                        dst_offset=state.lease * row_bytes, worker_id=target.worker_ids[rank],
                    )
            state.prefill_generation_initialized = True

    def _capture_prefill_tails_device(
        self, inputs: DSparkPreparedPrefillInputs, *, descriptor_slot: int = 0,
    ) -> None:
        """Retain backbone taps under the generation granted before prefill."""
        self._grant_prefill_generations(inputs.request_ids)
        layout = self._compiled.layout
        meta = self._materialize_dspark_device_state_meta()
        positions = self._device_scratch[("prefill_state", "positions")]
        local_hidden = self._device_scratch[("prefill", "dspark_target_hidden")]
        descriptor_slots = self._prefill_descriptor_slots or [self._prefill_prepare_buffers.descriptors]
        descriptors = self._packed_host_prefix(
            descriptor_slots[descriptor_slot], inputs.query_start_loc.shape[1] - 1
        )
        with profile_span("DSparkModelRunner.prefill.capture_device_tail", cat="executor"):
            self._run_l3(
                self._compiled.prefill_capture, descriptors, meta,
                self._stacked_device_prefix(local_hidden, inputs.physical_tokens // layout.tp_size),
                self._device_scratch[("prefill_state", "hidden")], positions,
            )
        for request_id, start, length in zip(
            inputs.request_ids, inputs.chunk_starts, inputs.actual_tokens, strict=True
        ):
            state = self._drafter_state(request_id)
            if self._compiled.bootstrap_metadata is not None:
                if state.prefill_tail_end is not None and state.prefill_tail_end != start:
                    raise RuntimeError("Device prefill tail chunks must be contiguous within a generation")
                first = start if state.prefill_tail_start is None else state.prefill_tail_start
                state.prefill_tail_end = start + length
                state.prefill_tail_start = max(first, start + length - DSPARK_SLIDING_WINDOW)
                continue
            chunk_positions = torch.arange(start, start + length, dtype=torch.int64)
            if state.prefill_tail_positions is not None:
                chunk_positions = torch.cat((state.prefill_tail_positions, chunk_positions))
            state.prefill_tail_positions = chunk_positions[-DSPARK_SLIDING_WINDOW:].contiguous()

    def _extract_prefill_device_context(
        self, seed_contexts: dict[int, tuple[int, torch.Tensor]], context_rows: int
    ) -> StackedDeviceTensor:
        """Bind chronological ring bands directly to the drafter input buffer."""
        selectors = self._prefill_prepare_buffers.tail_selectors
        selectors.fill_(-1)
        tp = self._compiled.layout.tp_size
        for group, (lease, positions) in seed_contexts.items():
            live = positions[positions >= 0]
            selectors[group * tp:(group + 1) * tp] = torch.tensor(
                [lease, self._drafter_lease_generations[group][lease], int(live[0]), live.numel()],
                dtype=torch.int32,
            )
        context = self._device_scratch[("prefill_state", "context")]
        self._run_l3(
            self._compiled.prefill_extract, selectors, self._materialize_dspark_device_state_meta(),
            self._device_scratch[("prefill_state", "hidden")],
            self._device_scratch[("prefill_state", "positions")],
            self._stacked_device_prefix(context, context_rows),
        )
        return context

    def _capture_prefill_tails(
        self, batch: PrefillBatch, inputs, *, host_hidden: torch.Tensor | None = None,
        descriptor_slot: int = 0,
    ) -> None:
        """Roll this chunk's backbone tap rows into each request's seed tail.

        Async prefill binds an owned Host output; otherwise the tap is read
        from device scratch. Only live rows join the tail, never padding.
        """
        if self._compiled.prefill_capture is not None:
            self._capture_prefill_tails_device(inputs, descriptor_slot=descriptor_slot)
            return
        layout = self._compiled.layout
        tp = layout.tp_size
        # The tap is a device scratch, not a host slot; the materializer's
        # (scope, name) cache returns the identical buffer the dispatch used.
        device = None if host_hidden is not None else self._alloc_zeroed_stacked_tensor(
            "dspark_target_hidden",
            (layout.ranks, layout.prefill_local_tokens, DSPARK_MAIN_HIDDEN_DIM),
            torch.bfloat16, scope="prefill",
        )
        worker = self._shared_l3_worker() if device is not None else None
        local_tokens = inputs.physical_tokens // tp
        row_bytes = DSPARK_MAIN_HIDDEN_DIM * 2
        group_rows = {}
        for group in set(inputs.groups):
            if host_hidden is not None:
                group_rows[group] = self._packed_host_prefix(host_hidden, local_tokens)[
                    group * tp:(group + 1) * tp
                ].clone()
                continue
            rows = torch.empty(
                (tp, local_tokens, DSPARK_MAIN_HIDDEN_DIM), dtype=torch.bfloat16
            )
            for member in range(tp):
                rank = group * tp + member
                worker.copy_from(
                    rows[member].data_ptr(),
                    device.shards[rank].data_ptr,
                    local_tokens * row_bytes,
                    worker_id=device.worker_ids[rank],
                )
            group_rows[group] = rows
        for index, (group, request_id) in enumerate(
            zip(inputs.groups, batch.request_ids, strict=True)
        ):
            state = self._drafter_states.get(request_id)
            if state is None:
                state = self._reserve_drafter_state(request_id, group=group, prompt_len=0)
            actual = int(inputs.actual_tokens[index])
            chunk_start = int(inputs.chunk_starts[index])
            # Rank-major logical order: each rank owns a contiguous band of
            # the packed group, which may contain several request boundaries.
            chunk_rows = self._prefill_chunk_bands(
                group_rows[group], local_tokens, actual, inputs.packed_offsets[index]
            )
            if chunk_rows is None:
                continue
            self._append_prefill_tail(state, chunk_rows, chunk_start)

    @staticmethod
    def _prefill_chunk_bands(
        rows: torch.Tensor, local_tokens: int, actual: int, packed_offset: int = 0
    ) -> torch.Tensor | None:
        """Extract one request's packed interval across rank bands."""
        if actual <= 0:
            return None
        packed = rows[:, :local_tokens].reshape(-1, rows.shape[-1])
        return packed[packed_offset:packed_offset + actual].clone()

    @staticmethod
    def _append_prefill_tail(
        state: _DSparkDraftRequestState, chunk_rows: torch.Tensor, chunk_start: int
    ) -> None:
        """Append one chunk's rows and keep a window-deep tail."""
        chunk_positions = torch.arange(
            chunk_start, chunk_start + int(chunk_rows.shape[0]), dtype=torch.int64
        )
        if state.prefill_tail_rows is None:
            state.prefill_tail_rows = chunk_rows
            state.prefill_tail_positions = chunk_positions
        else:
            state.prefill_tail_rows = torch.cat([state.prefill_tail_rows, chunk_rows], dim=0)
            state.prefill_tail_positions = torch.cat(
                [state.prefill_tail_positions, chunk_positions], dim=0
            )
        if state.prefill_tail_rows.shape[0] > DSPARK_SLIDING_WINDOW:
            state.prefill_tail_rows = (
                state.prefill_tail_rows[-DSPARK_SLIDING_WINDOW:].clone().contiguous()
            )
            state.prefill_tail_positions = (
                state.prefill_tail_positions[-DSPARK_SLIDING_WINDOW:]
                .clone()
                .contiguous()
            )

    def finalize_prefill(
        self,
        request_ids: Sequence[str],
        sampled_token_ids: Sequence[int],
        sampling_params: Sequence[SamplingParams] | None = None,
    ) -> None:
        """Seed the first draft chain for each terminal-prefill request.

        Called by the worker with exactly the completed subset, after the
        terminal chunk sampled its first generated token.  The prompt tail
        captured across chunks becomes the group context; the sampled token
        becomes ``next_prefill_tokens`` (the query row-0 token and the anchor
        of the first target verify).
        """
        if not self.speculative:
            return
        del sampling_params  # greedy-only serving; nothing to select
        if len(request_ids) != len(sampled_token_ids):
            raise ValueError("DSpark seeding requires one sampled token per request")
        if self._compiled.prefill_publish is not None:
            if any(not self._drafter_state(request_id).device_state_initialized for request_id in request_ids):
                raise RuntimeError("Device bootstrap must complete inside run_prefill")
            return
        self._bootstrap_prefill_requests(request_ids, sampled_token_ids)

    def _bootstrap_prefill_requests(
        self, request_ids: Sequence[str], sampled_token_ids: Sequence[int], *,
        descriptor_rows: dict[str, torch.Tensor] | None = None,
    ) -> None:
        # The drafter seed ABI has one context/lease per group. Pack independent
        # groups together, then seed further requests in that group in later waves.
        waves: list[list[tuple[str, int]]] = []
        group_counts: dict[int, int] = {}
        requests = list(zip(request_ids, sampled_token_ids, strict=True))
        if self._compiled.bootstrap_metadata is not None:
            # Keep sample-only rows from forcing additional expensive draft waves.
            requests.sort(key=lambda item: not self._drafter_state(item[0]).prefill_descriptor.bootstrap_valid)
        for request_id, token in requests:
            if self._compiled.prefill_publish is not None and self._drafter_state(request_id).device_state_initialized:
                continue
            state = self._drafter_state(request_id)
            if self._compiled.bootstrap_metadata is not None and not state.prefill_descriptor.sample_valid:
                continue
            group = state.group
            count = group_counts.get(group, 0)
            wave = count // (
                DSPARK_DRAFTER_BATCHES[0] if self._compiled.bootstrap_metadata is not None else 1
            )
            group_counts[group] = count + 1
            if wave == len(waves):
                waves.append([])
            waves[wave].append((request_id, int(token)))
        for wave in waves:
            ids = [request_id for request_id, _ in wave]
            if self._compiled.bootstrap_metadata is not None:
                self._run_device_bootstrap_wave(ids, descriptor_rows)
            else:
                self._seed_prefill_wave(ids, [token for _, token in wave])

    def _stage_bootstrap_descriptors(
        self, request_ids: Sequence[str], descriptor_rows: dict[str, torch.Tensor] | None = None,
    ) -> int:
        batch = DSPARK_DRAFTER_BATCHES[0]
        rows = self._packed_host_prefix(self._prefill_prepare_buffers.bootstrap_descriptors, batch)
        rows.fill_(-1)
        tp = self._compiled.layout.tp_size
        ordinals: dict[int, int] = {}
        for request_id in request_ids:
            state = self._drafter_state(request_id)
            if state.prefill_descriptor is None:
                raise RuntimeError("Device bootstrap requires the terminal prefill descriptor")
            ordinal = ordinals.get(state.group, 0)
            if ordinal >= batch:
                raise ValueError("Device bootstrap exceeds one TP group's padded batch")
            ordinals[state.group] = ordinal + 1
            row = (torch.tensor(state.prefill_descriptor.to_row(), dtype=torch.int32)
                   if descriptor_rows is None else descriptor_rows[request_id])
            rows[state.group * tp:(state.group + 1) * tp, ordinal] = row
        return batch

    def _prepare_device_bootstrap(self, batch: int) -> None:
        rows = self._packed_host_prefix(self._prefill_prepare_buffers.bootstrap_descriptors, batch)
        self._run_l3(
            self._compiled.bootstrap_tokens, rows, self._prefill_prepared_device["sampled_ids"],
            self._stacked_device_prefix(self._device_scratch[("bootstrap", "next_prefill_tokens")], batch),
        )

    def _publish_device_bootstrap(self, request_ids: Sequence[str], batch: int) -> None:
        self._run_l3(
            self._compiled.prefill_publish,
            self._packed_host_prefix(self._prefill_prepare_buffers.bootstrap_descriptors, batch),
            self._prefill_prepared_device["sampled_ids"],
            self._stacked_device_prefix(self._device_scratch[("bootstrap", "draft_token_ids")], batch),
            self._materialize_dspark_device_state_tokens(), self._materialize_dspark_device_state_meta(),
        )
        for request_id in request_ids:
            state = self._drafter_state(request_id)
            if not state.prefill_descriptor.sample_valid:
                continue
            state.device_state_initialized = True
            state.prompt_len = state.prefill_descriptor.prompt_len
            state.committed_count = state.prompt_len
            state.device_draft_count = self._compiled.layout.draft_tokens if state.prefill_descriptor.bootstrap_valid else 0
            state.proposed_tokens += state.device_draft_count

    def _run_device_bootstrap_wave(
        self, request_ids: Sequence[str], descriptor_rows: dict[str, torch.Tensor] | None,
    ) -> None:
        """Skip inactive draft waves while still committing sample-only anchors."""
        from pypto_serving.model.deepseek_dspark.task_args import bootstrap_metadata_specs

        for request_id in request_ids:
            state = self._drafter_state(request_id)
            descriptor = state.prefill_descriptor
            if descriptor is None:
                raise RuntimeError("Device bootstrap requires a prefill descriptor")
            if descriptor.bootstrap_valid and (
                state.prefill_tail_end != descriptor.prompt_len
                or state.prefill_tail_start != max(0, descriptor.prompt_len - DSPARK_SLIDING_WINDOW)
            ):
                raise RuntimeError("Device bootstrap requires the complete prompt tail")
        request_ids = [
            request_id for request_id in request_ids
            if self._drafter_state(request_id).prefill_descriptor.sample_valid
            and not self._drafter_state(request_id).device_state_initialized
        ]
        if not request_ids:
            return
        active_count = sum(self._drafter_state(request_id).prefill_descriptor.bootstrap_valid for request_id in request_ids)
        if os.environ.get("PYPTO_DSPARK_TRACE_PREFILL") == "1":
            logger.info("DSpark bootstrap wave: requests=%d draft_requests=%d action=%s",
                        len(request_ids), active_count, "draft" if active_count else "publish_only")
        batch = self._stage_bootstrap_descriptors(request_ids, descriptor_rows)
        if not active_count:
            self._publish_device_bootstrap(request_ids, batch)
            return
        if self._compiled.bootstrap_one_l2 is not None:
            self._run_one_l2_bootstrap_wave(request_ids)
            return
        self._prepare_device_bootstrap(batch)
        metadata = {
            name: self._device_scratch[("bootstrap_meta", name)]
            for name in bootstrap_metadata_specs(self._compiled.layout)
        }
        rope = self._materialize_dspark_rope_tables()
        self._run_l3(
            self._compiled.bootstrap_metadata,
            self._packed_host_prefix(self._prefill_prepare_buffers.bootstrap_descriptors, batch),
            self._materialize_dspark_device_state_meta(),
            rope["swa_rope_cos_table"], rope["swa_rope_sin_table"], *metadata.values(),
        )
        context_rows = DSPARK_SLIDING_WINDOW // self._compiled.layout.tp_size
        context_rows *= batch
        context = self._device_scratch[("prefill_state", "context")]
        self._run_l3(
            self._compiled.prefill_extract_batched, metadata["tail_selectors"],
            self._materialize_dspark_device_state_meta(),
            self._device_scratch[("prefill_state", "hidden")],
            self._device_scratch[("prefill_state", "positions")],
            self._stacked_device_prefix(context, context_rows),
        )
        self._run_drafter_and_markov(batch, context_rows, target_hidden=context, bootstrap=True)
        self._publish_device_bootstrap(request_ids, batch)

    def _bind_one_l2_bootstrap_args(self) -> tuple[Any, ...]:
        """Bind fixed bootstrap views after their shared buffers are materialized."""
        from pypto_serving.model.deepseek_dspark.task_args import bootstrap_metadata_specs

        batch = DSPARK_DRAFTER_BATCHES[0]
        context_rows = DSPARK_SLIDING_WINDOW // self._compiled.layout.tp_size * batch
        context = self._device_scratch[("prefill_state", "context")]
        drafter_args = dict(zip(
            self._drafter_task_args.names,
            self._drafter_dispatch_args(batch, context_rows, target_hidden=context, bootstrap=True),
            strict=True,
        ))
        markov_args = dict(zip(
            self._markov_task_args.names, self._markov_dispatch_args(batch, bootstrap=True), strict=True,
        ))
        metadata = {
            name: self._device_scratch[("bootstrap_meta", name)]
            for name in bootstrap_metadata_specs(self._compiled.layout)
        }
        rope = self._materialize_dspark_rope_tables()
        args = {
            **drafter_args, **markov_args, **metadata,
            "descriptors": self._packed_host_prefix(self._prefill_prepare_buffers.bootstrap_descriptors, batch),
            "sampled_ids": self._prefill_prepared_device["sampled_ids"],
            "state_meta": self._materialize_dspark_device_state_meta(),
            "state_tokens": self._materialize_dspark_device_state_tokens(),
            "full_cos": rope["swa_rope_cos_table"],
            "full_sin": rope["swa_rope_sin_table"],
            "tail": self._device_scratch[("prefill_state", "hidden")],
            "positions": self._device_scratch[("prefill_state", "positions")],
            "context_hidden": self._stacked_device_prefix(context, context_rows),
            "next_prefill_tokens": self._stacked_device_prefix(
                self._device_scratch[("bootstrap", "next_prefill_tokens")], batch,
            ),
            "draft_token_ids": self._stacked_device_prefix(
                self._device_scratch[("bootstrap", "draft_token_ids")], batch,
            ),
            "confidence_probs": self._stacked_device_prefix(
                self._device_scratch[("bootstrap", "confidence_probs")], batch,
            ),
        }
        for name in ("num_sampled", "last_sampled", "anchor_positions", "logit_row_indices"):
            args[name] = metadata[name]
        program = self._compiled.bootstrap_one_l2
        parameter_infos = program.compiled._get_metadata()[0]
        return tuple(args[info.name.partition("__ssa_v")[0]] for info in parameter_infos)

    def _run_one_l2_bootstrap_wave(self, request_ids: Sequence[str]) -> None:
        self._run_l3(self._compiled.bootstrap_one_l2, *self._bootstrap_one_l2_args)
        for request_id in request_ids:
            state = self._drafter_state(request_id)
            descriptor = state.prefill_descriptor
            if not descriptor.sample_valid:
                continue
            state.device_state_initialized = True
            state.prompt_len = descriptor.prompt_len
            state.committed_count = descriptor.prompt_len
            state.device_draft_count = self._compiled.layout.draft_tokens if descriptor.bootstrap_valid else 0
            state.proposed_tokens += state.device_draft_count

    def _seed_prefill_wave(
        self, request_ids: Sequence[str], sampled_token_ids: Sequence[int]
    ) -> None:
        """Seed at most one request per TP group using independent prompt tails."""
        layout = self._compiled.layout
        tp = layout.tp_size
        rows_by_rank: list[list[DSparkDrafterRequestRow]] = [[] for _ in range(layout.ranks)]
        seed_contexts: dict[int, tuple[int, torch.Tensor]] = {}
        tails: dict[int, tuple[torch.Tensor | None, torch.Tensor]] = {}
        device_tail = self._compiled.prefill_capture is not None
        device_bootstrap = self._compiled.prefill_publish is not None
        bootstrap_batch = self._stage_bootstrap_descriptors(request_ids) if device_bootstrap else None
        if bootstrap_batch is not None:
            self._prepare_device_bootstrap(bootstrap_batch)
        max_position = self._require_rope_tables().max_position
        for request_id, token in zip(request_ids, sampled_token_ids, strict=True):
            state = self._drafter_state(request_id)
            if not device_bootstrap:
                state.current_token_id = int(token)
            if state.prefill_tail_positions is None or (not device_tail and state.prefill_tail_rows is None):
                raise RuntimeError(
                    f"DSpark seeding requires a captured prompt tail for {request_id!r}"
                )
            anchor = int(state.prefill_tail_positions[-1].item())
            expected_positions = torch.arange(
                max(0, anchor + 1 - DSPARK_SLIDING_WINDOW), anchor + 1,
                dtype=torch.int64,
            )
            if not torch.equal(state.prefill_tail_positions, expected_positions):
                raise RuntimeError(
                    f"DSpark seeding requires the complete prompt tail for {request_id!r}; "
                    "prefix-cache hits must replay the drafter sliding window"
                )
            state.prompt_len = anchor + 1
            state.committed_count = state.prompt_len
            if anchor + self._compiled.layout.draft_tokens >= max_position:
                # No room for a draft chain under the ceiling: seed nothing
                # and let the first verify fall back to the anchor-only path.
                state.pending_draft_tokens = []
                state.pending_confidence = []
                continue
            rows_by_rank[state.group * tp].append(
                DSparkDrafterRequestRow(
                    request_id=request_id,
                    group=state.group,
                    lease=state.lease,
                    anchor=anchor,
                    valid_count=0,
                    token_source=0 if device_bootstrap else int(token),
                    hidden_row=0,
                    decode_mode=False,
                )
            )
            seed_contexts[state.group] = (state.lease, state.prefill_tail_positions)
            tails[state.group] = (state.prefill_tail_rows, state.prefill_tail_positions)
        if not seed_contexts:
            if device_bootstrap:
                self._publish_device_bootstrap(request_ids, bootstrap_batch)
                return
            for request_id in request_ids:
                self._initialize_dspark_device_state(self._drafter_state(request_id))
            return
        context_rows = max(
            -(-int(positions.shape[0]) // tp) for _, positions in seed_contexts.values()
        )
        # Group-context buffers dispatch at fixed extents: round the seed's
        # tail up to the next shared bucket.
        context_rows = next(
            size for size in self._compiled.layout.drafter_context_buckets if context_rows <= size
        )
        hidden = None if device_tail else torch.zeros(
            (layout.ranks, context_rows, DSPARK_MAIN_HIDDEN_DIM), dtype=torch.bfloat16
        )
        for group, (tail_rows, tail_positions) in tails.items():
            total = int(tail_positions.shape[0])
            padded = context_rows * tp
            positions = torch.full((padded,), -1, dtype=torch.int64)
            positions[:total] = tail_positions
            seed_contexts[group] = (seed_contexts[group][0], positions)
            if hidden is not None:
                row_buffer = torch.zeros(
                    (padded, DSPARK_MAIN_HIDDEN_DIM), dtype=torch.bfloat16
                )
                row_buffer[:total] = tail_rows
                for member in range(tp):
                    rank = group * tp + member
                    hidden[rank] = row_buffer[
                        member * context_rows : (member + 1) * context_rows
                    ]
        batch, _ = self._prepare_drafter_inputs(
            rows_by_rank,
            hidden=hidden,
            context_rows=context_rows,
            seed_contexts=seed_contexts,
        )
        if device_tail:
            context = self._extract_prefill_device_context(seed_contexts, context_rows)
            if device_bootstrap:
                if batch != bootstrap_batch:
                    raise RuntimeError("Device bootstrap descriptor and drafter batch extents differ")
                self._run_drafter_and_markov(batch, context_rows, target_hidden=context, bootstrap=True)
                self._publish_device_bootstrap(request_ids, batch)
                return
            self._run_drafter_and_markov(batch, context_rows, target_hidden=context)
        else:
            self._run_drafter_and_markov(batch, context_rows)
        drafts = self._packed_host_prefix(
            self._markov_task_args.tensors["draft_token_ids"], batch
        )
        confidence = self._packed_host_prefix(
            self._markov_task_args.tensors["confidence_probs"], batch
        )
        for request_id in request_ids:
            state = self._drafter_state(request_id)
            leader = state.group * tp
            row_of = next(
                (
                    i
                    for i, row in enumerate(rows_by_rank[leader])
                    if row.request_id == request_id
                ),
                None,
            )
            if row_of is None:
                continue  # capacity-skipped above; decode falls back
            state.pending_draft_tokens = [int(v) for v in drafts[leader, row_of]]
            state.pending_confidence = [float(v) for v in confidence[leader, row_of]]
            if len(state.pending_draft_tokens) != self._compiled.layout.draft_tokens:
                raise RuntimeError(
                    f"DSpark seeding produced {len(state.pending_draft_tokens)} drafts "
                    f"for {request_id!r}"
                )
            state.proposed_tokens += self._compiled.layout.draft_tokens
            self._initialize_dspark_device_state(state)
        # Requests too close to the position ceiling carry draft_count=0 but
        # still need a valid device slot for their anchor-only fallback.
        for request_id in request_ids:
            self._initialize_dspark_device_state(self._drafter_state(request_id))

    def _initialize_dspark_device_state(self, state: _DSparkDraftRequestState) -> None:
        """Seed a normal Prefill result only when device bootstrap is disabled."""
        if state.device_state_initialized:
            return
        if self._compiled.prefill_publish is not None:
            raise RuntimeError("Host decode-state seeding is forbidden with device bootstrap enabled")
        self._publish_dspark_device_state(state)

    def _publish_dspark_device_state(self, state: _DSparkDraftRequestState) -> None:
        """Publish an explicitly supplied request slot on the device lane."""
        if state.device_state_initialized:
            return
        # Initial publication is device-lane work, not asynchronous Host
        # preparation. Direct control copies must follow older run handles;
        # this fence runs once for a new lease, never in steady Decode.
        self._wait_for_pending_decode_dispatches()
        dirty_key = (state.group, state.lease)
        if dirty_key in self._drafter_dirty_leases:
            self._clear_drafter_lease(*dirty_key)
            self._drafter_dirty_leases.remove(dirty_key)
        token_row, meta_row = self._build_dspark_device_state_rows(state)
        worker = self._shared_l3_worker()
        token_state = self._materialize_dspark_device_state_tokens()
        meta_state = self._materialize_dspark_device_state_meta()
        group_base = state.group * self._compiled.layout.tp_size
        for rank in range(group_base, group_base + self._compiled.layout.tp_size):
            for device_tensor, source in ((token_state, token_row), (meta_state, meta_row)):
                row_nbytes = source.numel() * source.element_size()
                worker.copy_to(
                    device_tensor.shards[rank].data_ptr,
                    source.data_ptr(),
                    row_nbytes,
                    dst_offset=state.lease * row_nbytes,
                    worker_id=device_tensor.worker_ids[rank],
                )
        state.device_state_initialized = True

    def _build_dspark_device_state_rows(
        self,
        state: _DSparkDraftRequestState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one Host seed into the persistent device-state ABI."""
        if state.current_token_id is None or state.prompt_len <= 0:
            raise RuntimeError("DSpark device state cannot be initialized from partial state")
        token_row = torch.full(
            (self._compiled.layout.decode_seq,),
            DSPARK_NOISE_TOKEN_ID,
            dtype=torch.long,
        )
        token_row[0] = state.current_token_id
        if state.pending_draft_tokens:
            if len(state.pending_draft_tokens) != self._compiled.layout.draft_tokens:
                raise RuntimeError("DSpark device state requires either zero or the configured number of drafts")
            token_row[1:] = torch.tensor(state.pending_draft_tokens, dtype=torch.long)
        meta_row = torch.zeros((DSPARK_STATE_META_WIDTH,), dtype=torch.int32)
        meta_row[DSparkStateMetaColumn.VALID] = 1
        meta_row[DSparkStateMetaColumn.GENERATION] = state.generation
        # The terminal-prefill sampled token is the first target input after
        # the prompt, so its zero-based position equals prompt_len.
        meta_row[DSparkStateMetaColumn.ANCHOR_POSITION] = state.prompt_len
        meta_row[DSparkStateMetaColumn.COMMITTED_COUNT] = state.committed_count
        meta_row[DSparkStateMetaColumn.DRAFT_COUNT] = len(state.pending_draft_tokens)
        meta_row[DSparkStateMetaColumn.POSITION_LIMIT] = self._require_rope_tables().max_position
        return token_row, meta_row

    def _materialize_dspark_device_state_tokens(self) -> StackedDeviceTensor:
        """Allocate replicated current-token and draft state."""
        state = self._dspark_device_state_tokens
        if state is None:
            state = self._alloc_empty_stacked_tensor(
                (
                    self._compiled.layout.ranks,
                    self._compiled.layout.decode_batch,
                    self._compiled.layout.decode_seq,
                ),
                torch.long,
            )
            self._dspark_device_state_tokens = state
        return state

    def _materialize_dspark_device_state_meta(self) -> StackedDeviceTensor:
        """Allocate replicated generation, position, and accepted-length state."""
        state = self._dspark_device_state_meta
        if state is None:
            state = self._alloc_empty_stacked_tensor(
                (
                    self._compiled.layout.ranks,
                    self._compiled.layout.decode_batch,
                    DSPARK_STATE_META_WIDTH,
                ),
                torch.int32,
            )
            self._dspark_device_state_meta = state
        return state

    def _run_drafter_and_markov(
        self,
        batch: int,
        context_rows: int,
        *,
        target_hidden: StackedDeviceTensor | None = None,
        buffer_slot: int | None = None,
        rows_by_rank: list[list[DSparkDrafterRequestRow]] | None = None,
        bootstrap: bool = False,
    ) -> None:
        """Dispatch the staged drafter + markov pair under their profiles."""
        if self._compiled.drafter is None:
            raise RuntimeError("DSpark speculation requires the drafter program")
        drafter_args = self._drafter_dispatch_args(
            batch, context_rows, target_hidden=target_hidden, bootstrap=bootstrap
        )
        names = self._drafter_task_args.names
        if self._compiled.draft_device_state_fused:
            markov_args = self._markov_dispatch_args(batch, bootstrap=bootstrap)
            # head_hidden and the three request selectors are already part of
            # the drafter ABI; the fused L3 consumes the remaining Markov ABI.
            markov_tail = {
                name: arg
                for name, arg in zip(
                    self._markov_task_args.names, markov_args, strict=True
                )
                if name
                not in {
                    "head_hidden",
                    "num_sampled",
                    "last_sampled",
                    "next_prefill_tokens",
                }
            }
            state_buffer_slot = 0 if buffer_slot is None else buffer_slot
            state_buffers = self._dspark_state_buffers[state_buffer_slot]
            if rows_by_rank is None:
                # Prefill seeding publishes the real persistent state with a
                # direct Host copy after reading the first draft. Keep every
                # commit argument on private scratch so bootstrap cannot race
                # with an early-prepared decode slot's descriptors or state.
                state_slot_ids = self._alloc_zeroed_stacked_tensor(
                    "dspark_seed_state_slot_ids",
                    (
                        self._compiled.layout.ranks,
                        self._compiled.layout.decode_local_batch,
                    ),
                    torch.int32,
                    scope="drafter",
                )
                state_generations = self._alloc_zeroed_stacked_tensor(
                    "dspark_seed_state_generations",
                    (
                        self._compiled.layout.ranks,
                        self._compiled.layout.decode_local_batch,
                    ),
                    torch.int32,
                    scope="drafter",
                )
                state_tokens = self._alloc_zeroed_stacked_tensor(
                    "dspark_seed_state_tokens",
                    (
                        self._compiled.layout.ranks,
                        self._compiled.layout.decode_batch,
                        self._compiled.layout.decode_seq,
                    ),
                    torch.long,
                    scope="drafter",
                )
                state_meta = self._alloc_zeroed_stacked_tensor(
                    "dspark_seed_state_meta",
                    (
                        self._compiled.layout.ranks,
                        self._compiled.layout.decode_batch,
                        DSPARK_STATE_META_WIDTH,
                    ),
                    torch.int32,
                    scope="drafter",
                )
            else:
                self._stage_dspark_draft_commit(state_buffers, rows_by_rank)
                state_slot_ids = state_buffers.state_slot_ids
                state_generations = state_buffers.state_generations
                state_tokens = self._materialize_dspark_device_state_tokens()
                state_meta = self._materialize_dspark_device_state_meta()
            state_args = (
                state_slot_ids,
                state_generations,
                state_tokens,
                state_meta,
            )
            names = (*names, *markov_tail, *_FUSED_STATE_NAMES[:4])
            drafter_args = (*drafter_args, *markov_tail.values(), *state_args)
        elif self._compiled.markov is None:
            raise RuntimeError("DSpark speculation requires the markov program")
        drafter_args = align_positional_args(self._compiled.drafter, names, drafter_args)
        self._run_l3(self._compiled.drafter, *drafter_args, config=self._drafter_run_config)
        if self._compiled.draft_device_state_fused:
            return
        markov_args = self._markov_dispatch_args(batch, bootstrap=bootstrap)
        self._run_l3(self._compiled.markov, *markov_args, config=self._markov_run_config)

    def _stage_dspark_draft_commit(
        self,
        state_buffers: _DSparkDeviceStateBuffers,
        rows_by_rank: list[list[DSparkDrafterRequestRow]],
    ) -> None:
        """Stage dense drafter rows as persistent-state commit selectors."""
        commit_slots = torch.full_like(state_buffers.state_slot_ids, -1)
        commit_generations = torch.full_like(state_buffers.state_generations, -1)
        for rank, rows in enumerate(rows_by_rank):
            for index, row in enumerate(rows):
                state = self._drafter_state(row.request_id)
                commit_slots[rank, index] = state.lease
                commit_generations[rank, index] = state.generation
        copy_shared(
            state_buffers.state_slot_ids,
            commit_slots,
            name="dspark_commit_state_slot_ids",
        )
        copy_shared(
            state_buffers.state_generations,
            commit_generations,
            name="dspark_commit_state_generations",
        )

    def _commit_dspark_drafts(
        self,
        *,
        buffer_slot: int,
        batch: int,
        rows_by_rank: list[list[DSparkDrafterRequestRow]],
    ) -> None:
        """Commit Markov's draft output into persistent device request state."""
        program = self._compiled.state_commit
        if program is None:
            raise RuntimeError("DSpark device-state draft commit program is not available")
        state_buffers = self._dspark_state_buffers[buffer_slot]
        packed = self._packed_host_prefix(
            self._markov_task_args.tensors["draft_token_ids"], batch
        )
        self._stage_dspark_draft_commit(state_buffers, rows_by_rank)
        draft_token_ids = state_buffers.draft_token_ids
        if draft_token_ids is None:
            raise RuntimeError("DSpark standalone draft-commit scratch is unavailable")
        draft_token_ids.zero_()
        draft_token_ids[:, :batch].copy_(packed)
        with profile_span("DSparkModelRunner.decode.commit_drafts_device", cat="executor"):
            self._run_l3(
                program,
                state_buffers.state_slot_ids,
                state_buffers.state_generations,
                self._materialize_dspark_device_state_tokens(),
                self._materialize_dspark_device_state_meta(),
                draft_token_ids,
                config=self._markov_run_config,
            )

    def _drafter_dispatch_args(
        self,
        batch: int,
        context_rows: int,
        *,
        target_hidden: StackedDeviceTensor | None = None,
        task_args: TaskArgs | None = None,
        block_table_staging: dict[int, torch.Tensor] | None = None,
        bootstrap: bool = False,
    ) -> tuple[Any, ...]:
        """Bind the drafter's dynamic extents over the staged slots."""
        from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
            _DRAFTER_B_DYNAMIC_NAMES,
            _DRAFTER_T_MAIN_DYNAMIC_NAMES,
        )

        task_args = self._drafter_task_args if task_args is None else task_args
        if task_args is None:
            raise RuntimeError("DSpark drafter TaskArgs are not staged")
        block_table_staging = (
            self._drafter_block_table_staging
            if block_table_staging is None
            else block_table_staging
        )
        # Device bootstrap owns its metadata buffers, including the TP1
        # 512-row context; it must not look up an ordinary Host decode bucket.
        context_staging = ({} if bootstrap and self._compiled.bootstrap_metadata is not None
                           else self._drafter_context_staging[context_rows])
        bounded: list[Any] = []
        for name, arg in zip(task_args.names, task_args.build(), strict=True):
            if name == "next_prefill_tokens" and bootstrap:
                bounded.append(self._stacked_device_prefix(
                    self._device_scratch[("bootstrap", "next_prefill_tokens")], batch
                ))
            elif bootstrap and self._compiled.bootstrap_metadata is not None and ("bootstrap_meta", name) in self._device_scratch:
                bounded.append(self._device_scratch[("bootstrap_meta", name)])
            elif name == "target_hidden" and target_hidden is not None:
                bounded.append(self._stacked_device_prefix(target_hidden, context_rows))
            elif name == "block_tables":
                bounded.append(block_table_staging[batch])
            elif name in context_staging:
                bounded.append(context_staging[name])
            elif name in _DRAFTER_B_DYNAMIC_NAMES:
                bounded.append(
                    self._packed_host_prefix(arg, batch)
                    if isinstance(arg, torch.Tensor)
                    else self._stacked_device_prefix(arg, batch)
                )
            elif name in _DRAFTER_T_MAIN_DYNAMIC_NAMES:
                bounded.append(
                    self._packed_host_prefix(arg, context_rows)
                    if isinstance(arg, torch.Tensor)
                    else self._stacked_device_prefix(arg, context_rows)
                )
            else:
                bounded.append(arg)
        return tuple(bounded)

    def _markov_dispatch_args(
        self,
        batch: int,
        *,
        task_args: TaskArgs | None = None,
        bootstrap: bool = False,
    ) -> tuple[Any, ...]:
        """Bind the markov sampler's B_DYN extent over the staged slots."""
        task_args = self._markov_task_args if task_args is None else task_args
        if task_args is None:
            raise RuntimeError("DSpark Markov TaskArgs are not staged")
        bounded: list[Any] = []
        for name, arg in zip(task_args.names, task_args.build(), strict=True):
            if bootstrap and name in ("next_prefill_tokens", "draft_token_ids", "confidence_probs"):
                bounded.append(self._stacked_device_prefix(self._device_scratch[("bootstrap", name)], batch))
            elif bootstrap and self._compiled.bootstrap_metadata is not None and ("bootstrap_meta", name) in self._device_scratch:
                bounded.append(self._device_scratch[("bootstrap_meta", name)])
            elif name in ("num_sampled", "last_sampled", "next_prefill_tokens"):
                bounded.append(self._packed_host_prefix(arg, batch))
            elif name == "head_hidden":
                bounded.append(
                    self._stacked_device_prefix(arg, batch)
                    if not isinstance(arg, torch.Tensor)
                    else self._packed_host_prefix(arg, batch)
                )
            elif name in ("draft_token_ids", "confidence_probs"):
                bounded.append(self._packed_host_prefix(arg, batch))
            else:
                bounded.append(arg)
        return tuple(bounded)

    def _read_drafter_hidden(
        self, host_mirror: torch.Tensor, *, rows: int
    ) -> torch.Tensor:
        """D2H readback of the decode tap's first ``rows`` rows per rank."""
        device = self._alloc_zeroed_stacked_tensor(
            "dspark_target_hidden",
            (
                self._compiled.layout.ranks,
                self._compiled.layout.decode_local_tokens,
                DSPARK_MAIN_HIDDEN_DIM,
            ),
            torch.bfloat16,
            scope="decode",
        )
        worker = self._shared_l3_worker()
        row_bytes = DSPARK_MAIN_HIDDEN_DIM * 2
        for index, shard in enumerate(device.shards):
            worker.copy_from(
                host_mirror[index].data_ptr(),
                shard.data_ptr,
                rows * row_bytes,
                worker_id=device.worker_ids[index],
            )
        return host_mirror[:, :rows]

    def _debug_dump_accepted_drafter_hidden(
        self,
        device: StackedDeviceTensor,
        rows_by_rank: list[list[DSparkDrafterRequestRow]],
    ) -> None:
        """Dump the first recurrent accept hidden rows for split/fused comparison."""
        dump_dir = os.environ.get("PYPTO_DSPARK_DEBUG_DUMP_DIR")
        if not dump_dir or self._drafter_hidden_mirror is None:
            return
        debug_rows = [
            (rank, row)
            for rank, rows in enumerate(rows_by_rank)
            for row in rows
            if self._drafter_state(row.request_id).verify_steps <= 3
        ]
        if not debug_rows:
            return
        rows = DSPARK_DRAFTER_BATCHES[0] * self._compiled.layout.decode_seq
        worker = self._shared_l3_worker()
        row_bytes = DSPARK_MAIN_HIDDEN_DIM * 2
        for rank, shard in enumerate(device.shards):
            worker.copy_from(
                self._drafter_hidden_mirror[rank].data_ptr(),
                shard.data_ptr,
                rows * row_bytes,
                worker_id=device.worker_ids[rank],
            )
        os.makedirs(dump_dir, exist_ok=True)
        path_kind = "one_l2" if self._compiled.decode_full_fused else "split_l3"
        for rank, row in debug_rows:
            hidden = self._drafter_hidden_mirror[
                rank, row.hidden_row : row.hidden_row + row.valid_count
            ].clone()
            path = os.path.join(
                dump_dir,
                f"{path_kind}-{row.request_id}-verify"
                f"{self._drafter_state(row.request_id).verify_steps}.pt",
            )
            torch.save(
                {
                    "rank": rank,
                    "hidden_row": row.hidden_row,
                    "valid_count": row.valid_count,
                    "anchor": row.anchor,
                    "token_source": row.token_source,
                    "hidden": hidden,
                },
                path,
            )

    def release_finished_requests(self, request_ids: Iterable[str]) -> None:
        """Free each finished request's drafter lease and pending state.

        Idempotent and safe for requests this runner never saw: completion,
        abort, and preemption all funnel through here, and a re-admitted
        re-prefill starts a fresh state incarnation with a new lease.
        """
        for request_id in request_ids:
            state = self._drafter_states.pop(request_id, None)
            if state is not None:
                if state.verify_steps:
                    logger.info(
                        "DSpark speculation finished: request=%s verifies=%d "
                        "matched=%d proposed=%d accepted=%d mean_len=%.2f "
                        "fallbacks=%d",
                        request_id,
                        state.verify_steps,
                        state.matched_drafts,
                        state.proposed_tokens,
                        state.accepted_tokens,
                        state.accepted_tokens / state.verify_steps,
                        state.fallback_steps,
                    )
                free = self._drafter_free_leases.setdefault(state.group, [])
                free.append(state.lease)
                self._drafter_dirty_leases.add((state.group, state.lease))

    def close(self) -> None:
        if self._eplb is not None:
            self._eplb.close()
        if self._prefill_activation is not None:
            self._prefill_activation.close()
            self._prefill_activation = None
        worker = self._l3_worker
        if worker is not None and self.runtime_extension is not None:
            self.runtime_extension.close()
        # UNKNOWN/failed retirement must retain the worker and its buffers.
        if worker is not None:
            worker.close()
        self._l3_worker = None
        self._cache_group_num_blocks.clear()
        self._stacked_host_weights = None
        self._stacked_prefill_host_weights = None
        self._stacked_device_weights = None
        self._stacked_prefill_device_weights = None
        self._embedding_device_weight = None
        self._dspark_device_state_tokens = None
        self._dspark_device_state_meta = None
        self._dspark_rope_device_tables = None
        self._device_scratch.clear()
        self._prefill_prepared_device.clear()
        self._prefill_descriptor_slots.clear()
        self._prefill_prepare_buffers = None
        self._decode_device_cache = None
        self._global_weights = None
        self._static_lm_head_weight = None
        self._static_lm_head_device_weight = None
        self._hc_head_buffers = None
        self._l3_shared_buffers_ready = False
        self._l3_static_tensors.clear()
        for task_args in self._prefill_task_arg_slots:
            task_args.close()
        self._prefill_task_arg_slots.clear()
        self._prefill_embedding_slots.clear()
        self._prefill_hc_workspace = None
        self._prefill_task_args = None
        self._pending_prefill_dispatches.clear()
        for task_args in self._decode_task_args:
            task_args.close()
        self._decode_task_args = []
        self._bootstrap_one_l2_args = ()
        self._decode_table_rows.clear()
        self._default_grammar_args.clear()
        # Speculative resources: the executor retains its runners, so
        # every drafter-era reference must drop here or staging buffers,
        # weights, and per-request states outlive the model.
        self._drafter_states.clear()
        self._drafter_dirty_leases.clear()
        self._drafter_lease_zero = None
        for leases in self._drafter_free_leases.values():
            leases.clear()
        self._drafter_context_staging.clear()
        self._drafter_block_table_staging.clear()
        self._drafter_table_rows.clear()
        self._drafter_rope_candidates.clear()
        self._fused_drafter_block_tables.clear()
        self._fused_drafter_rope_candidates.clear()
        self._fused_drafter_batches = [None, None]
        self._dspark_state_buffers = []
        self._drafter_hidden_mirror = None
        self._active_drafter_target_hidden = None
        self._drafter_host_weights = None
        self._drafter_device_weights = None
        if self._fused_drafter_task_args:
            for task_args in self._fused_drafter_task_args:
                task_args.close()
        elif self._drafter_task_args is not None:
            self._drafter_task_args.close()
        self._fused_drafter_task_args = []
        self._drafter_task_args = None
        if self._fused_markov_task_args:
            for task_args in self._fused_markov_task_args:
                task_args.close()
        elif self._markov_task_args is not None:
            self._markov_task_args.close()
        self._fused_markov_task_args = []
        self._markov_task_args = None
        with self._pending_decode_dispatch_lock:
            self._pending_decode_dispatches.clear()
