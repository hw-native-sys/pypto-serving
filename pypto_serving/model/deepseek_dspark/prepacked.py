# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""File contract for the rank-stacked DSpark target weights."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import SafetensorError, safe_open

from pypto_serving.model.common.weights.stacker import resolve_members
from pypto_serving.model.deepseek.weight_loader import (
    _map_shared_prepacked_tensors,
    _sample_file_page_cache_residency,
)
from pypto_serving.model.deepseek_dspark.weight_loader import (
    _PREFILL_HC_NAMES,
    _PREFILL_LAYOUTS,
    DSparkStackedLayerWeights,
)
from pypto_serving.model.deepseek_dspark.weight_spec import (
    DSPARK_HC_FN_STORAGE_ROWS,
    DSPARK_LAYER_RULES,
    DSPARK_MIX_HC,
    DSPARK_O_GROUPS,
    DSPARK_PREFILL_LAYER_RULES,
    dspark_stack_groups,
)

if TYPE_CHECKING:
    from pypto_serving.model.deepseek_dspark.weight_loader import DSparkWeightStore

logger = logging.getLogger(__name__)

# Bump when packing or rank placement changes the bytes expected by the kernels.
FORMAT = "pypto-deepseek-v4-dspark-target-v1"
PREFILL_PREFIX = "prefill."
DTYPE_CODES = {
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.int32: "I32",
    torch.int8: "I8",
}
_EXPERT_SOURCES = (
    ("routed_w1", "w1.weight"),
    ("routed_w1_scale", "w1.scale"),
    ("routed_w3", "w3.weight"),
    ("routed_w3_scale", "w3.scale"),
    ("routed_w2", "w2.weight"),
    ("routed_w2_scale", "w2.scale"),
)


def layout_fingerprint(layout: Mapping[str, tuple[str, Sequence[int]]]) -> str:
    return hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _expected_dtypes(compress_ratios: Sequence[int]) -> tuple[dict[str, str], dict[str, str]]:
    rules = {rule.name: DTYPE_CODES[rule.dtype] for rule in (*DSPARK_LAYER_RULES, *DSPARK_PREFILL_LAYER_RULES)}
    groups = resolve_members(dspark_stack_groups(compress_ratios), rules)
    names = tuple(name for group in groups if group.layer_ids for name in group.members or ())
    target = {name: rules[name] for name in names if name not in _PREFILL_LAYOUTS}
    prefill = {name: rules[name] for name in _PREFILL_HC_NAMES}
    prefill.update((name, rules[rule]) for rule, name in _PREFILL_LAYOUTS.items() if rule in names)
    return target, prefill


def _read_shapes(store: DSparkWeightStore, names: Sequence[str]) -> dict[str, tuple[int, ...]]:
    """Read raw layer-0 shapes from shard headers without reading payloads."""
    groups: dict[str, list[str]] = {}
    for name in dict.fromkeys(names):
        groups.setdefault(store.filename_for(name), []).append(name)
    shapes: dict[str, tuple[int, ...]] = {}
    for filename, shard_names in groups.items():
        path = store.model_dir / filename
        if not path.exists():
            raise FileNotFoundError(store.missing_shard_error.format(path=path))
        with store._safe_open_fn(path, store.device) as reader:
            for name in shard_names:
                shapes[name] = tuple(int(dim) for dim in reader.get_slice(name).get_shape())
    return shapes


def _expected_shapes(
    store: DSparkWeightStore,
    *,
    ranks: int,
    tp_size: int,
    n_routed_experts: int,
    num_layers: int,
) -> dict[str, tuple[int, ...]]:
    if ranks <= 0 or tp_size <= 0 or ranks % tp_size or DSPARK_O_GROUPS % tp_size:
        raise ValueError(f"invalid DSpark parallel layout: ranks={ranks}, tp_size={tp_size}")
    if n_routed_experts <= 0 or n_routed_experts % ranks:
        raise ValueError(f"invalid DSpark expert count {n_routed_experts} for ranks={ranks}")
    raw = _read_shapes(
        store,
        (
            "layers.0.attn.wo_a.weight",
            "layers.0.attn.wo_b.weight",
            *(f"layers.0.{name}" for name in _PREFILL_HC_NAMES),
            *(f"layers.0.ffn.experts.0.{src}" for _, src in _EXPERT_SOURCES),
        ),
    )
    wo_a_rows, wo_a_cols = raw["layers.0.attn.wo_a.weight"]
    wo_b_rows, wo_b_cols = raw["layers.0.attn.wo_b.weight"]
    if wo_a_rows % DSPARK_O_GROUPS or wo_b_cols % DSPARK_O_GROUPS:
        raise ValueError("invalid o-projection group dimensions in checkpoint")
    local_groups = DSPARK_O_GROUPS // tp_size
    local_experts = n_routed_experts // ranks
    wo_a_shape = (ranks, num_layers * local_groups, wo_a_rows // DSPARK_O_GROUPS, wo_a_cols)
    wo_b_shape = (ranks, num_layers * local_groups, wo_b_rows, wo_b_cols // DSPARK_O_GROUPS)
    shapes: dict[str, tuple[int, ...]] = {
        "wo_a": wo_a_shape,
        "wo_b": wo_b_shape,
        f"{PREFILL_PREFIX}wo_a": wo_a_shape,
        f"{PREFILL_PREFIX}wo_b": wo_b_shape,
    }
    for name in _PREFILL_HC_NAMES:
        hc_rows, hc_cols = raw[f"layers.0.{name}"]
        if hc_rows != DSPARK_MIX_HC:
            raise ValueError(f"invalid {name} rows in checkpoint: {hc_rows}")
        shapes[name] = (ranks, num_layers * DSPARK_HC_FN_STORAGE_ROWS, hc_cols)
        shapes[f"{PREFILL_PREFIX}{name}"] = (ranks, num_layers * DSPARK_MIX_HC, hc_cols)
    for name, src in _EXPERT_SOURCES:
        shapes[name] = (ranks, num_layers * local_experts, *raw[f"layers.0.ffn.experts.0.{src}"])
    return shapes


def load_prepacked_weights(
    path: Path,
    *,
    store: DSparkWeightStore,
    source_fingerprint: str,
    ranks: int,
    tp_size: int,
    n_routed_experts: int,
    compress_ratios: Sequence[int],
) -> DSparkStackedLayerWeights | None:
    """Validate and map one file descriptor; return None on a sidecar miss."""
    try:
        # NONBLOCK lets a non-regular entry such as a FIFO reach the type check.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as exc:
        logger.warning("DSpark prepacked weights unavailable at %s: %s", path, exc)
        return None

    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular file")
        target, prefill = _expected_dtypes(compress_ratios)
        expected = {**target, **{f"{PREFILL_PREFIX}{name}": dtype for name, dtype in prefill.items()}}
        with safe_open(f"/proc/self/fd/{fd}", framework="pt", device="cpu") as reader:
            metadata = reader.metadata() or {}
            if (
                metadata.get("format") != FORMAT
                or metadata.get("source_fingerprint") != source_fingerprint
                or metadata.get("tp_size") != str(tp_size)
            ):
                raise ValueError("checkpoint, format or parallel layout mismatch")
            if set(reader.keys()) != expected.keys():
                raise ValueError("unexpected tensor names")
            expected_shapes = _expected_shapes(
                store,
                ranks=ranks,
                tp_size=tp_size,
                n_routed_experts=n_routed_experts,
                num_layers=len(compress_ratios),
            )

            layout = {}
            for name, expected_dtype in expected.items():
                view = reader.get_slice(name)
                shape, dtype = tuple(view.get_shape()), view.get_dtype()
                expected_shape = expected_shapes.get(name)
                if (
                    len(shape) < 2
                    or shape[0] != ranks
                    or dtype != expected_dtype
                    or (expected_shape is not None and shape != expected_shape)
                ):
                    raise ValueError(f"invalid shape or dtype for {name}: {shape}/{dtype}")
                layout[name] = (dtype, shape)
            if metadata.get("layout_fingerprint") != layout_fingerprint(layout):
                raise ValueError("tensor layout fingerprint mismatch")

        tensors = _map_shared_prepacked_tensors(fd, expected)
        residency = _sample_file_page_cache_residency(fd, path)
    except (KeyError, OSError, ValueError, SafetensorError) as exc:
        logger.warning("Ignoring DSpark prepacked weights at %s: %s", path, exc)
        return None
    finally:
        os.close(fd)

    logger.info(
        "Mapped DSpark prepacked weights from %s (%.2f GiB, sampled page-cache residency %s)",
        path,
        sum(tensor.nbytes for tensor in tensors.values()) / (1 << 30),
        "unknown" if residency is None else f"{residency:.1%}",
    )
    return DSparkStackedLayerWeights(
        tensors={name: tensors[name] for name in target},
        prefill_tensors={name: tensors[f"{PREFILL_PREFIX}{name}"] for name in prefill},
    )
