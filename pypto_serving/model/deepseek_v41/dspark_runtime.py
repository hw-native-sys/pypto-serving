# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving-side lifecycle for the V4.1 DSpark proposal-first composite.

The lib owns the device implementation and the ordering of the proposal,
device-side Engram hashing, target verification, acceptance, and draft KV
write.  This module only owns request state, stage ordering, and the ABI
hand-off.  It is deliberately independent of PyPTO so host tests can exercise
the contract without allocating an NPU worker.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence


# Compatibility defaults for callers that do not select a graph profile.
DSPARK_SPECULATIVE_TOKENS = 3
DSPARK_ROWS_PER_REQUEST = DSPARK_SPECULATIVE_TOKENS + 1

SUPPORTED_DRAFT_WIDTHS = tuple(range(1, 8))
_WIDTH_ENV = "PYPTO_V41_DSPARK_K"
_SEQ_ENV = "PYPTO_V41_DECODE_SEQ"
_WIDTH_VALUES = {str(k): k for k in SUPPORTED_DRAFT_WIDTHS}
_SEQ_VALUES = {str(k + 1): k for k in SUPPORTED_DRAFT_WIDTHS}


def draft_width() -> int:
    """Read the worker's import-time graph profile, including in spawned workers."""
    width = os.environ.get(_WIDTH_ENV)
    seq = os.environ.get(_SEQ_ENV)
    if width and width not in _WIDTH_VALUES:
        raise ValueError(f"{_WIDTH_ENV} must be an integer from 1 to 7")
    if seq and seq not in _SEQ_VALUES:
        raise ValueError(f"{_SEQ_ENV} must be an integer from 2 to 8")
    if width and seq and _WIDTH_VALUES[width] != _SEQ_VALUES[seq]:
        raise ValueError(f"{_SEQ_ENV} must equal {_WIDTH_ENV} + 1")
    if seq:
        return _SEQ_VALUES[seq]
    return _WIDTH_VALUES[width] if width else DSPARK_SPECULATIVE_TOKENS


def resolve_draft_width(tokens: int) -> int:
    """Target-only decoding uses the legacy graph shape with speculation disabled."""
    if type(tokens) is not int or tokens not in (0, *SUPPORTED_DRAFT_WIDTHS):
        raise ValueError("V4.1 requires target-only decoding or DSpark K from 1 to 7")
    return tokens or DSPARK_SPECULATIVE_TOKENS


def select_draft_width(tokens: int) -> None:
    """Select one ABI before importing the lib model or constructing resource layouts."""
    width = resolve_draft_width(tokens)
    if (os.environ.get(_WIDTH_ENV) or os.environ.get(_SEQ_ENV)) and draft_width() != width:
        raise ValueError(
            f"DSpark environment disagrees with num_speculative_tokens={tokens} "
            f"(requires K={width}). Use a fresh worker."
        )
    os.environ[_WIDTH_ENV] = str(width)


@contextmanager
def draft_profile(tokens: int):
    """Scope the import-time graph profile to setup, including failed registrations."""
    previous = os.environ.get(_WIDTH_ENV)
    select_draft_width(tokens)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_WIDTH_ENV, None)
        else:
            os.environ[_WIDTH_ENV] = previous


DECODE_STAGE_ORDER = ("decode",)

# These names are the serving-to-lib handoff, rather than an implementation
# detail of any one runner.  Keep the contract explicit so a provider cannot
# accidentally dispatch a stage with only a subset of the verification buffers.
_STATE_KEYS = (
    "slot_ids", "generations", "tokens", "meta",
    "mtp_token_ids_pool", "mtp_confidence_pool",
    "mtp_logprobs_index_pool", "mtp_logprobs_pool",
)
_DECODE_WORKSPACE_KEYS = (
    "active_widths", "x_hc", "pre_mix", "position_ids", "request_ids",
    "window_slots", "window_indices", "c2a_slots", "c1a_slots", "query_starts",
    "engram_history", "target_hidden_padded", "target_sampled_ids",
    "accepted_ids", "accepted_counts", "num_sampled", "last_sampled",
    "anchor_ids", "sampling_temperatures", "sampling_top_ps",
    "sampling_seeds", "sampling_positions", "first_query_positions",
    "context_slots", "context_rope_cos", "context_rope_sin", "query_rope_cos",
    "query_rope_sin", "draft_head_hidden", "draft_ids", "confidences",
    "committed",
)
_DECODE_CACHE_KEYS = ("target_window", "target_c2a", "target_c1a", "draft")
_ROPE_KEYS = ("draft_rope_table",)


class DSparkLoweringProvider(Protocol):
    """Serving-owned lowering boundary for complete DSpark decode ABI payloads.

    The provider allocates and binds all state, cache, workspace, weight and
    output mappings required by the lib composite.  It must not return a
    partially populated stage list: the runner validates the returned typed
    dispatch before invoking the lib orchestrator.
    """

    def lower_decode(
        self, *, model: Any, batch: Any,
    ) -> "DSparkDecodeDispatch": ...


@dataclass(frozen=True)
class DSparkLoweredInputs:
    """Complete argument bundle for one lib-owned DSpark decode dispatch.

    Serving owns the lifetime of these tensors and the request-to-rank mapping;
    the lib owns the stage order and all model-side composition.  Keeping this
    bundle explicit prevents a partially populated batch from silently falling
    back to ordinary decode.
    """

    state: Any
    workspace: Mapping[str, Any]
    target_model: Mapping[str, Any] = field(default_factory=dict)
    draft_model: Mapping[str, Any] = field(default_factory=dict)
    markov_model: Mapping[str, Any] = field(default_factory=dict)
    cache_tables: Mapping[str, Any] = field(default_factory=dict)
    rope_tables: Mapping[str, Any] = field(default_factory=dict)
    outputs: Mapping[str, Any] = field(default_factory=dict)
    request_ranks: Sequence[int] | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DSparkLoweredInputs":
        required = ("state", "workspace")
        missing = [name for name in required if name not in value]
        if missing:
            raise ValueError("DSpark lowered input is missing: " + ", ".join(missing))
        values = {name: value[name] for name in required}
        if not isinstance(values["workspace"], Mapping):
            raise TypeError("DSpark workspace must be a mapping")
        for name in ("target_model", "draft_model", "markov_model", "cache_tables", "rope_tables"):
            mapping = value.get(name, {})
            if not isinstance(mapping, Mapping):
                raise TypeError(f"DSpark {name} must be a mapping")
            values[name] = mapping
        outputs = value.get("outputs", {})
        if not isinstance(outputs, Mapping):
            raise TypeError("DSpark outputs must be a mapping")
        values["outputs"] = outputs
        values["request_ranks"] = value.get("request_ranks")
        return cls(**values)

    def validate(self, *, phase: str = "decode") -> None:
        """Validate the complete serving/lib resource handoff before dispatch.

        This checks names and container shape only.  Tensor dtype, topology and
        device ownership remain the responsibility of the compiled lib ABI and
        the resident resource allocator.  In particular, this method never
        creates a placeholder tensor for a missing binding.
        """
        if phase != "decode":
            raise ValueError("DSpark proposal-first dispatch only supports 'decode'")

        def has_field(container, name):
            if isinstance(container, Mapping):
                return name in container
            return hasattr(container, name)

        missing_state = [name for name in _STATE_KEYS if not has_field(self.state, name)]
        if missing_state:
            raise ValueError("DSpark state is missing: " + ", ".join(missing_state))
        missing_workspace = [name for name in _DECODE_WORKSPACE_KEYS if name not in self.workspace]
        if missing_workspace:
            raise ValueError(
                "DSpark decode workspace is missing: " + ", ".join(missing_workspace)
            )
        missing_cache = [name for name in _DECODE_CACHE_KEYS if name not in self.cache_tables]
        if missing_cache:
            raise ValueError(
                "DSpark decode cache tables are missing: " + ", ".join(missing_cache)
            )
        missing_rope = [name for name in _ROPE_KEYS if name not in self.rope_tables]
        if missing_rope:
            raise ValueError("DSpark rope tables are missing: " + ", ".join(missing_rope))
        if not self.target_model:
            raise ValueError("DSpark decode target model mapping is empty")
        if not self.draft_model:
            raise ValueError("DSpark draft model mapping is empty")
        if not self.markov_model:
            raise ValueError("DSpark Markov model mapping is empty")


def coerce_dspark_lowered(value: Any) -> DSparkLoweredInputs:
    if isinstance(value, DSparkLoweredInputs):
        return value
    if isinstance(value, Mapping):
        return DSparkLoweredInputs.from_mapping(value)
    raise TypeError("DSpark lowered input must be a mapping or DSparkLoweredInputs")


@dataclass(frozen=True)
class DSparkDecodeDispatch:
    """Already-lowered arguments for one propose-first DSpark decode round."""

    request_ids: Sequence[str]
    lowered: DSparkLoweredInputs
