# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Eco-Tech Qwen3.8-27B checkpoint names and type-local stacked weight layout.

The PyPTO kernels take row-major output-by-input matrices. Quantized weight
scales are checkpoint ``[out, 1]`` tensors and become ``[1, out]`` rows before
stacking; the runner flattens those slabs at dispatch. Convolution taps and the
paired A/B projection need two small model-specific factories. All remaining
weights use the shared declarative packer and stacker.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from pypto_serving.model.common.weights.packer import pack_layer
from pypto_serving.model.common.weights.pipeline import StagingPolicy
from pypto_serving.model.common.weights.shard import NoShard
from pypto_serving.model.common.weights.spec import (
    GlobalWeightRule,
    LayerContext,
    LayerWeightRule,
    SyntheticWeightRule,
)
from pypto_serving.model.common.weights.stacker import StackGroup, stack_layers
from pypto_serving.model.common.weights.store import LazySafetensorsStore
from pypto_serving.model.qwen3_8_27b.kernel_api import load_module, model_config


class Qwen38WeightStore(LazySafetensorsStore):
    """Read one layer's named tensors without materializing its neighbours."""

    missing_name_error = "Missing Qwen3.8 weight tensor in index: {name}"
    missing_names_error = "Qwen3.8 checkpoint is missing required tensors: {names}"
    missing_shard_error = "Missing safetensors shard for Qwen3.8 weight load: {path}"


QWEN38_COMMON_RULES = (
    LayerWeightRule("norm_in_w", "input_layernorm.weight", torch.bfloat16, flatten_to_row=True),
    LayerWeightRule("norm_post_w", "post_attention_layernorm.weight", torch.bfloat16,
                    flatten_to_row=True),
    LayerWeightRule("w_gate", "mlp.gate_proj.weight", torch.int8),
    LayerWeightRule("w_gate_scale", "mlp.gate_proj.weight_scale", torch.float32, transpose=True),
    LayerWeightRule("w_up", "mlp.up_proj.weight", torch.int8),
    LayerWeightRule("w_up_scale", "mlp.up_proj.weight_scale", torch.float32, transpose=True),
    LayerWeightRule("w_down", "mlp.down_proj.weight", torch.int8),
    LayerWeightRule("w_down_scale", "mlp.down_proj.weight_scale", torch.float32, transpose=True),
)

QWEN38_GDN_RULES = (
    LayerWeightRule("w_qkv", "linear_attn.in_proj_qkv.weight", torch.int8),
    LayerWeightRule("w_qkv_scale", "linear_attn.in_proj_qkv.weight_scale", torch.float32,
                    transpose=True),
    LayerWeightRule("w_z", "linear_attn.in_proj_z.weight", torch.int8),
    LayerWeightRule("w_z_scale", "linear_attn.in_proj_z.weight_scale", torch.float32,
                    transpose=True),
    SyntheticWeightRule("w_ab", torch.bfloat16, "paired_ab"),
    SyntheticWeightRule("conv_w", torch.float32, "conv_taps"),
    LayerWeightRule("a_log", "linear_attn.A_log", torch.bfloat16, flatten_to_row=True),
    LayerWeightRule("dt_bias", "linear_attn.dt_bias", torch.bfloat16, flatten_to_row=True),
    LayerWeightRule("norm_w", "linear_attn.norm.weight", torch.bfloat16,
                    flatten_to_row=True),
    LayerWeightRule("w_out", "linear_attn.out_proj.weight", torch.bfloat16),
)

QWEN38_ATTENTION_RULES = (
    # Decode's projection fuses Q/G, K and V; prefill reads their original
    # individual slabs. Both layouts are kept so neither kernel repacks at run time.
    SyntheticWeightRule("decode_w_qkv", torch.int8, "decode_qkv"),
    SyntheticWeightRule("decode_w_qkv_scale", torch.float32, "decode_qkv_scale"),
    LayerWeightRule("w_q", "self_attn.q_proj.weight", torch.int8),
    LayerWeightRule("w_q_scale", "self_attn.q_proj.weight_scale", torch.float32, transpose=True),
    LayerWeightRule("w_k", "self_attn.k_proj.weight", torch.int8),
    LayerWeightRule("w_k_scale", "self_attn.k_proj.weight_scale", torch.float32, transpose=True),
    LayerWeightRule("w_v", "self_attn.v_proj.weight", torch.int8),
    LayerWeightRule("w_v_scale", "self_attn.v_proj.weight_scale", torch.float32, transpose=True),
    LayerWeightRule("w_o", "self_attn.o_proj.weight", torch.int8),
    LayerWeightRule("w_o_scale", "self_attn.o_proj.weight_scale", torch.float32, transpose=True),
    LayerWeightRule("q_norm_w", "self_attn.q_norm.weight", torch.bfloat16,
                    flatten_to_row=True),
    LayerWeightRule("k_norm_w", "self_attn.k_norm.weight", torch.bfloat16,
                    flatten_to_row=True),
)

QWEN38_GLOBAL_RULES = (
    GlobalWeightRule("embed_weight", "model.language_model.embed_tokens.weight", torch.bfloat16),
    GlobalWeightRule("final_norm_w", "model.language_model.norm.weight", torch.bfloat16),
    GlobalWeightRule("lm_w", "lm_head.weight", torch.bfloat16),
)

_SYNTHETIC_SOURCES = {
    "w_ab": ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"),
    "conv_w": ("linear_attn.conv1d.weight",),
    "decode_w_qkv": ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
                     "self_attn.v_proj.weight"),
    "decode_w_qkv_scale": ("self_attn.q_proj.weight_scale", "self_attn.k_proj.weight_scale",
                           "self_attn.v_proj.weight_scale"),
}


def qwen38_layer_prefix(layer_id: int) -> str:
    """Return the checkpoint's text-layer prefix for a global layer index."""
    num_layers = model_config("qwen3_8_27b").num_hidden_layers
    if not 0 <= layer_id < num_layers:
        raise IndexError(f"Qwen3.8 layer {layer_id} outside [0, {num_layers})")
    return f"model.language_model.layers.{layer_id}"


def qwen38_layer_rules(layer_id: int):
    """Return the common and type-specific rules for one layer."""
    qwen38_layer_prefix(layer_id)
    kernel = load_module("config")
    attention = kernel.QWEN3_8_27B.layer_types[layer_id] == kernel.FULL_ATTENTION
    mixer = QWEN38_ATTENTION_RULES if attention else QWEN38_GDN_RULES
    return QWEN38_COMMON_RULES + mixer


def qwen38_layer_weight_names(layer_id: int) -> tuple[str, ...]:
    """Return every real checkpoint tensor consumed by this text layer."""
    prefix = qwen38_layer_prefix(layer_id)
    suffixes = []
    for rule in qwen38_layer_rules(layer_id):
        if isinstance(rule, SyntheticWeightRule):
            suffixes.extend(_SYNTHETIC_SOURCES[rule.name])
        else:
            suffixes.append(rule.source)
    return tuple(dict.fromkeys(f"{prefix}.{suffix}" for suffix in suffixes))


def qwen38_stack_groups() -> tuple[StackGroup, ...]:
    """Pack mixer slabs by type-local layer index, shared slabs by global index."""
    kernel = load_module("config")
    cfg = kernel.QWEN3_8_27B
    return (
        StackGroup("gdn", tuple(rule.name for rule in QWEN38_GDN_RULES),
                   cfg.layers_of_type(kernel.LINEAR_ATTENTION)),
        StackGroup("attention", tuple(rule.name for rule in QWEN38_ATTENTION_RULES),
                   cfg.layers_of_type(kernel.FULL_ATTENTION)),
        StackGroup("shared", None, tuple(range(cfg.num_hidden_layers))),
    )


def qwen38_staging_policy(workers: int) -> StagingPolicy:
    """Overlap small independent layer reads, with one torch thread per worker."""
    num_layers = model_config("qwen3_8_27b").num_hidden_layers
    return StagingPolicy(workers=max(1, min(int(workers), num_layers)),
                         pin_torch_threads=True)


def _int8_bf16_projections(layer_id: int, raw: Mapping[str, torch.Tensor]) -> tuple[str, ...]:
    """Identify GDN projections that need symmetric W8A8 dequantization."""
    kernel = load_module("config")
    if kernel.QWEN3_8_27B.layer_types[layer_id] != kernel.LINEAR_ATTENTION:
        return ()
    prefix = qwen38_layer_prefix(layer_id)
    names = (f"{prefix}.linear_attn.{proj}.weight" for proj in ("in_proj_a", "in_proj_b", "out_proj"))
    return tuple(name for name in names if name in raw and raw[name].dtype == torch.int8)


def pack_qwen38_layer(
    layer_id: int,
    raw: Mapping[str, torch.Tensor],
    *,
    destinations: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Pack one layer directly into its type-local and shared slab slices."""
    prefix = qwen38_layer_prefix(layer_id)

    # Apply each output channel's scale before pairing A/B or copying to BF16.
    projections = _int8_bf16_projections(layer_id, raw)
    if projections:
        raw = dict(raw)
        for name in projections:
            weight = raw[name]
            scale = raw[name + "_scale"]
            if scale.shape != (weight.shape[0], 1):
                raise ValueError(f"{name}_scale expected shape ({weight.shape[0]}, 1), got {scale.shape}")
            raw[name] = weight * scale.float()

    def paired_ab() -> torch.Tensor:
        return torch.cat((raw[f"{prefix}.linear_attn.in_proj_a.weight"],
                          raw[f"{prefix}.linear_attn.in_proj_b.weight"]), dim=0)

    def conv_taps() -> torch.Tensor:
        taps = raw[f"{prefix}.linear_attn.conv1d.weight"]
        return taps.reshape(taps.shape[0], -1).transpose(0, 1).contiguous()

    def decode_qkv() -> torch.Tensor:
        return torch.cat(tuple(raw[f"{prefix}.self_attn.{projection}_proj.weight"]
                               for projection in ("q", "k", "v")), dim=0)

    def decode_qkv_scale() -> torch.Tensor:
        return torch.cat(tuple(raw[f"{prefix}.self_attn.{projection}_proj.weight_scale"]
                               for projection in ("q", "k", "v")), dim=0).transpose(0, 1)

    return pack_layer(
        qwen38_layer_rules(layer_id), raw,
        LayerContext(layer_id=layer_id, prefix=prefix, ranks=1),
        policy=NoShard(), destinations=destinations,
        factories={"paired_ab": paired_ab, "conv_taps": conv_taps,
                   "decode_qkv": decode_qkv, "decode_qkv_scale": decode_qkv_scale},
        missing_source_error=Qwen38WeightStore.missing_name_error,
    )


def stage_qwen38_weights(
    store: Qwen38WeightStore,
    *,
    workers: int = 1,
    allocate: Callable[[tuple[int, ...], torch.dtype], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Stage 64 layers into the three type-local/global slab groups."""
    def read(layer_id: int) -> dict[str, torch.Tensor]:
        raw = store.load_many(qwen38_layer_weight_names(layer_id))
        scales = tuple(name + "_scale" for name in _int8_bf16_projections(layer_id, raw))
        if scales:
            raw.update(store.load_many(scales))
        return raw

    # The template is copied into layer 0, so its shared norm/MLP values must
    # come from layer 0. Layer 3 supplies only the attention-specific shapes.
    template = {**pack_qwen38_layer(3, read(3)), **pack_qwen38_layer(0, read(0))}

    def pack_into(layer_id: int, destinations: Mapping[str, torch.Tensor]) -> None:
        pack_qwen38_layer(layer_id, read(layer_id), destinations=destinations)

    num_layers = model_config("qwen3_8_27b").num_hidden_layers
    return stack_layers(
        qwen38_stack_groups(), template,
        layer_ids=range(num_layers), pack_into=pack_into,
        template_layer_id=0, stack_axis=0,
        allocate=allocate, policy=qwen38_staging_policy(workers),
    )
