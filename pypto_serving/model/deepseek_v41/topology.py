# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Parallel topology and full-graph contracts."""

from __future__ import annotations

import logging
import os
import zlib
from dataclasses import dataclass

import torch

from .dspark_runtime import draft_width, resolve_draft_width





MAX_PREFILL_TOKENS_PER_DP = 8192


class MissingCompositeInterface(NotImplementedError):
    """The selected lib revision cannot execute the requested serving segment."""


@dataclass(frozen=True)
class LayerState:
    """Opaque device state carried between composites, never converted on host."""
    residual: object
    pre_mix: object
    layout: str = "tp_replicated"


_MAX_REQUESTS_PER_DP = 16
MAX_SUPPORTED_REQUESTS_PER_DP = 64


_SUPPORTED_LM_HEAD_TP_SIZES = (1, 2, 4, 8)


def _resolve_lm_head_tp(dp_size: int, lm_head_tp: int | None = None, *, world: int | None = None) -> int:
    """Resolve and validate V4.1 LM-head TP, defaulting to DP size."""
    if lm_head_tp is None:
        env_value = os.environ.get("PYPTO_DSV41_LM_HEAD_TP")
        if env_value not in (None, ""):
            try:
                lm_head_tp = int(env_value)
            except ValueError as exc:
                raise ValueError(
                    f"PYPTO_DSV41_LM_HEAD_TP must be one of {_SUPPORTED_LM_HEAD_TP_SIZES}"
                ) from exc
        else:
            lm_head_tp = dp_size
    target_world = dp_size if world is None else world
    if (type(lm_head_tp) is not int
            or lm_head_tp not in _SUPPORTED_LM_HEAD_TP_SIZES
            or target_world % lm_head_tp):
        raise ValueError(
            f"V4.1 LM-head TP must be in {_SUPPORTED_LM_HEAD_TP_SIZES} and divide world size "
            f"{target_world}, got {lm_head_tp}"
        )
    return lm_head_tp


@dataclass(frozen=True)
class SegmentTopology:
    tp: int = 1
    dp: int = 8
    local_capacity: int = 16
    lm_head_tp: int | None = None
    decode_batch: int = _MAX_REQUESTS_PER_DP

    @classmethod
    def for_prefill(
        cls,
        *,
        dp: int,
        max_tokens: int,
        lm_head_tp: int | None = None,
        max_requests: int = _MAX_REQUESTS_PER_DP,
    ):
        """Keep prefill rows independent of the fixed decode ABI."""
        if type(max_tokens) is not int or not 0 < max_tokens <= MAX_PREFILL_TOKENS_PER_DP:
            raise ValueError(
                f"V4.1 prefill capacity must be between 1 and {MAX_PREFILL_TOKENS_PER_DP} tokens"
            )
        # Shared MoE kernels retain decode's extent even for a smaller token budget.
        return cls(
            tp=1,
            dp=dp,
            local_capacity=max(
                cls.for_decode(
                    dp=dp, lm_head_tp=lm_head_tp, max_requests=max_requests,
                ).local_capacity,
                (max_tokens + 15) // 16 * 16,
            ),
            lm_head_tp=lm_head_tp,
            decode_batch=max_requests,
        )

    @classmethod
    def for_decode(
        cls,
        *,
        tp: int = 1,
        dp: int = 8,
        lm_head_tp: int | None = None,
        max_requests: int = _MAX_REQUESTS_PER_DP,
    ):
        """Match the selected lib's per-rank DSpark decode extent."""
        if type(tp) is not int or tp not in (1, 2, 4, 8):
            raise ValueError("unsupported decode TP size")
        if type(max_requests) is not int or not 1 <= max_requests <= MAX_SUPPORTED_REQUESTS_PER_DP:
            raise ValueError(
                f"V4.1 decode batch must be between 1 and {MAX_SUPPORTED_REQUESTS_PER_DP}, got {max_requests}"
            )
        decode_tokens = max_requests * (draft_width() + 1)
        row_tile = 16
        local_rows = (decode_tokens + tp - 1) // tp
        return cls(
            tp=tp,
            dp=dp,
            local_capacity=(local_rows + row_tile - 1) // row_tile * row_tile,
            lm_head_tp=lm_head_tp,
            decode_batch=max_requests,
        )

    def validate_decode_width(self, tokens: int) -> None:
        """V4.1 serving binds one fixed TP1 decode slab per DP partition."""
        width = resolve_draft_width(tokens)
        expected = (self.decode_batch * (width + 1) + 15) // 16 * 16
        if self.tp != 1 or self.local_capacity != expected:
            raise ValueError(
                f"V4.1 decode capacity mismatch for K={width}: expected TP1 with {expected} rows, "
                f"got TP{self.tp} with {self.local_capacity} rows"
            )

    def __post_init__(self):
        if self.tp not in (1, 2, 4, 8) or type(self.tp) is not int:
            raise ValueError("unsupported TP size")
        if type(self.dp) is not int or self.dp <= 0 or self.world not in (2, 4, 8):
            raise ValueError("TP * DP must be a supported EP size")
        if type(self.local_capacity) is not int or self.local_capacity <= 0:
            raise ValueError("local capacity must be positive")
        if (type(self.decode_batch) is not int
                or not 1 <= self.decode_batch <= MAX_SUPPORTED_REQUESTS_PER_DP):
            raise ValueError(
                f"decode batch must be between 1 and {MAX_SUPPORTED_REQUESTS_PER_DP}"
            )
        resolved_lm_head_tp = self.dp if self.lm_head_tp is None else self.lm_head_tp
        if (type(resolved_lm_head_tp) is not int
                or resolved_lm_head_tp not in _SUPPORTED_LM_HEAD_TP_SIZES
                or self.world % resolved_lm_head_tp):
            raise ValueError(
                f"V4.1 LM-head TP must be in {_SUPPORTED_LM_HEAD_TP_SIZES} and divide world size "
                f"{self.world}, got {resolved_lm_head_tp}"
            )
        object.__setattr__(self, "lm_head_tp", resolved_lm_head_tp)

    @property
    def world(self):
        return self.tp * self.dp

    @property
    def capacity(self):
        return self.tp * self.local_capacity

    def counts(self, group_counts):
        """Contiguous SP slabs; padded/empty ranks still participate in collectives."""
        if len(group_counts) != self.dp or any(
            type(n) is not int or not 0 <= n <= self.capacity for n in group_counts
        ):
            raise ValueError("one bounded active-token count is required per DP group")
        attention = tuple(n for n in group_counts for _ in range(self.tp))
        local = tuple(max(0, min(self.local_capacity, n - r * self.local_capacity))
                      for n in group_counts for r in range(self.tp))
        return attention, local


SAMPLING_EPS = 1e-5

_SAMPLING_INPUTS = (
    "sampling_temperatures", "sampling_top_ks", "sampling_top_ps", "sampling_seeds", "sampling_positions",
)


def _encode_sampling_seed(request_id: str, seed: int | None) -> int:
    """Encode an unsigned 64-bit sampling seed into its signed INT64 bit pattern."""
    raw = zlib.crc32(request_id.encode()) if seed is None else int(seed)
    u64 = raw & 0xFFFFFFFFFFFFFFFF
    return u64 - (1 << 64) if u64 >= (1 << 63) else u64


def _stage_sampling(inputs, rank, rows, request_id, params, *, position, width, vocab_size,
                    include_positions: bool = True, include_top_k: bool = True):
    """Bind the same compact sampling policy and position-keyed draws for prefill and decode."""
    if include_positions:
        inputs["sampling_positions"][rank, rows] = torch.arange(position, position + width, dtype=torch.int32)
    if params.temperature < SAMPLING_EPS:
        inputs["sampling_temperatures"][rank, rows].fill_(SAMPLING_EPS)
        if include_top_k:
            inputs["sampling_top_ks"][rank, rows].fill_(-1)
        inputs["sampling_top_ps"][rank, rows].fill_(1.0)
        inputs["sampling_seeds"][rank, rows].zero_()
        return
    seed = _encode_sampling_seed(request_id, params.seed)
    inputs["sampling_temperatures"][rank, rows].fill_(params.temperature)
    if include_top_k:
        top_k = params.top_k if params.top_k is not None and params.top_k > 0 else -1
        inputs["sampling_top_ks"][rank, rows].fill_(min(top_k, vocab_size) if top_k > 0 else -1)
    inputs["sampling_top_ps"][rank, rows].fill_(params.top_p)
    inputs["sampling_seeds"][rank, rows].fill_(seed)


_LOG = logging.getLogger(__name__)
