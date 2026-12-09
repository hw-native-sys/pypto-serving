# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unified L3-callable handle for compiled PyPTO kernels."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any


@dataclass
class L3Callable:
    """A HOST-dispatched compiled program plus its launch metadata.

    This is a field superset of the model-specific handles it replaces
    (qwen's ``_L3Callable`` and DeepSeek's ``DeepSeekV4L3Callable``); each
    model package aliases this class under its historical name, so callers and
    tests keep working unchanged. The optional fields are model-specific:

    * ``dispatch_args`` -- qwen only (static launch args threaded into the
      distributed-program dispatch).
    * ``block_dim`` -- DeepSeek only.
    """

    compiled: object
    name: str
    aicpu_thread_num: int = 4
    block_dim: int | None = None
    dispatch_args: tuple[Any, ...] = ()
    param_names: tuple[str, ...] = ()
    semantic_scope: str | None = None
    attention_kinds: tuple[str, ...] = ()
    layer_ids: tuple[int, ...] = ()


def callable_param_names(callable_spec: Any) -> tuple[str, ...]:
    """Read the HOST parameter order, normalizing names from post-SSA metadata."""
    names = getattr(callable_spec, "param_names", ())
    if isinstance(names, Iterable):
        explicit_names = tuple(names)
        if explicit_names:
            return explicit_names
    compiled = getattr(callable_spec, "compiled", None)
    metadata = getattr(compiled, "_get_metadata", None)
    if callable(metadata):
        try:
            result = metadata()
        except AttributeError as exc:
            # Partially initialized handles may have no metadata storage yet.
            if exc.obj is compiled:
                return ()
            raise
        if isinstance(result, Sequence) and result:
            return tuple(info.name.partition("__ssa_v")[0] for info in result[0])
    return ()


@lru_cache(maxsize=128)
def _param_order_permutation(
    legacy_names: tuple[str, ...], target_names: tuple[str, ...],
) -> tuple[int, ...] | None:
    positions = {name: i for i, name in enumerate(legacy_names)}
    target = set(target_names)
    if len(positions) != len(legacy_names) or len(target) != len(target_names):
        raise ValueError(f"Duplicate L3 parameter names: legacy={legacy_names}, target={target_names}")
    if legacy_names == target_names:
        return None
    if positions.keys() != target:
        raise ValueError(
            f"L3 signature mismatch: missing from arguments={sorted(target - positions.keys())}, "
            f"extra arguments={sorted(positions.keys() - target)}"
        )
    return tuple(positions[name] for name in target_names)


def align_positional_args(
    callable_spec: Any, legacy_names: Sequence[str], args: Sequence[Any],
) -> tuple[Any, ...]:
    """Put arguments assembled in serving order into the compiled HOST signature order."""
    if len(legacy_names) != len(args):
        raise ValueError(f"Expected {len(legacy_names)} named L3 arguments, got {len(args)} values")
    target_names = callable_param_names(callable_spec)
    if target_names:
        permutation = _param_order_permutation(tuple(legacy_names), target_names)
        if permutation is not None:
            return tuple(args[i] for i in permutation)
    return tuple(args)
