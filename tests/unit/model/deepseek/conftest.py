# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# A synthetic on-disk DeepSeekV4 W8A8 checkpoint, for exercising the weight pipeline offline.
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from pypto_serving.model.deepseek.weight_loader import (
    _DEEPSEEK_V4_ATTENTION_OUT,
    _DEEPSEEK_V4_CSA_COMPRESS_RATIO,
    _DEEPSEEK_V4_CSA_INNER_OUT_DIM,
    _DEEPSEEK_V4_CSA_MAIN_OUT_DIM,
    _DEEPSEEK_V4_HADAMARD_IDX_DIM,
    _DEEPSEEK_V4_HCA_COMPRESS_RATIO,
    _DEEPSEEK_V4_HCA_MAIN_OUT_DIM,
    _DEEPSEEK_V4_HEAD_DIM,
    _DEEPSEEK_V4_HIDDEN_SIZE,
    _DEEPSEEK_V4_Q_LORA,
    DeepSeekV4WeightStore,
    deepseek_v4_layer_weight_names,
)

# Suffix -> (shape, dtype), with the shapes the real packer already accepts in
# test_model_components.py. Which of these a given layer needs is NOT decided here: it comes
# from `deepseek_v4_layer_weight_names`, so the fixture follows the checkpoint contract
# instead of duplicating it — and a contract that grows a tensor fails this fixture loudly
# rather than quietly testing the old shape.
_EXPERT_KEY = "ffn.experts.{}."
_SHAPES: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    # DSpark's decode bank pads the HC function matrices from their natural
    # MIX_HC=24 rows; smaller fixture shapes fail its row-count check.
    "hc_attn_fn": ((24, 4), torch.float32),
    "hc_attn_scale": ((3,), torch.float32),
    "hc_attn_base": ((1,), torch.float32),
    "attn_norm.weight": ((4,), torch.bfloat16),
    # NZ-packed (pack_nz=True): sized so the post-transform/post-reshape trailing [rows, cols]
    # spans at least two C0 column blocks (bf16 = 32 cols, int8 = 64 cols) as well as the
    # 16-row fractal -- at one block NZ blocking is an identity, and a test could not tell
    # a packed slab from an ND one. Shapes are pre-transpose: e.g. wq_a (32, 16) packs as
    # its transpose [16, 32].
    "attn.wq_a.weight": ((32, 16), torch.bfloat16),
    "attn.wq_b.weight": ((64, 32), torch.int8),
    "attn.wq_b.scale": ((64,), torch.float32),
    "attn.wkv.weight": ((32, 16), torch.bfloat16),
    "attn.q_norm.weight": ((2,), torch.bfloat16),
    "attn.kv_norm.weight": ((3,), torch.bfloat16),
    "attn.attn_sink": ((2,), torch.float32),
    "attn.wo_a.weight": ((128, 32), torch.bfloat16),
    # column_reshape_groups=8 splits the trailing dim into 8 groups, so each group's trailing
    # [16, 64] spans two int8 C0 blocks.
    "attn.wo_b.weight": ((16, 512), torch.int8),
    "attn.wo_b.scale": ((16,), torch.float32),
    "hc_ffn_fn": ((24, 4), torch.float32),
    "hc_ffn_scale": ((3,), torch.float32),
    "hc_ffn_base": ((1,), torch.float32),
    "ffn_norm.weight": ((4,), torch.bfloat16),
    # Vocabulary-sized and replicated per rank: the one tensor here that is genuinely
    # large, so the fixture keeps num_hash_layers at 1 by default.
    "ffn.gate.tid2eid": ((129280, 6), torch.int32),
    "ffn.shared_experts.w1.weight": ((16, 64), torch.int8),
    "ffn.shared_experts.w1.scale": ((16,), torch.float32),
    "ffn.shared_experts.w2.weight": ((16, 64), torch.int8),
    "ffn.shared_experts.w2.scale": ((16,), torch.float32),
    "ffn.shared_experts.w3.weight": ((16, 64), torch.int8),
    "ffn.shared_experts.w3.scale": ((16,), torch.float32),
    "attn.compressor.wkv.weight": ((2, 4), torch.bfloat16),
    "attn.compressor.wgate.weight": ((2, 4), torch.bfloat16),
    "attn.compressor.ape": ((4, 2), torch.float32),
    "attn.compressor.norm.weight": ((3,), torch.bfloat16),
    # NZ-packed (transpose=True) in the fallback (ratio-0) case; the ratio-4 (CSA) case
    # below always overrides these with the production-sized _KIND_SHAPES entries.
    "attn.indexer.wq_b.weight": ((64, 32), torch.int8),
    "attn.indexer.wq_b.scale": ((64,), torch.float32),
    "attn.indexer.weights_proj.weight": ((32, 16), torch.bfloat16),
    "attn.indexer.compressor.wkv.weight": ((2, 4), torch.bfloat16),
    "attn.indexer.compressor.wgate.weight": ((2, 4), torch.bfloat16),
    "attn.indexer.compressor.ape": ((4, 2), torch.float32),
    "attn.indexer.compressor.norm.weight": ((2,), torch.bfloat16),
    f"{_EXPERT_KEY}w1.weight": ((16, 64), torch.int8),
    f"{_EXPERT_KEY}w1.scale": ((16,), torch.float32),
    f"{_EXPERT_KEY}w2.weight": ((16, 64), torch.int8),
    f"{_EXPERT_KEY}w2.scale": ((16,), torch.float32),
    f"{_EXPERT_KEY}w3.weight": ((16, 64), torch.int8),
    f"{_EXPERT_KEY}w3.scale": ((16,), torch.float32),
    # MTP-only extras: the draft layer carries its own norms, the two projections that fold the
    # embedding and hidden states together, and its own head constants.
    "enorm.weight": ((4,), torch.bfloat16),
    "hnorm.weight": ((4,), torch.bfloat16),
    "e_proj.weight": ((16, 64), torch.int8),
    "e_proj.scale": ((16,), torch.float32),
    "h_proj.weight": ((16, 64), torch.int8),
    "h_proj.scale": ((16,), torch.float32),
    "hc_head_fn": ((1, 4), torch.float32),
    "hc_head_scale": ((3,), torch.float32),
    "hc_head_base": ((1,), torch.float32),
    "norm.weight": ((4,), torch.bfloat16),
}
_EXPERT_ID = re.compile(r"ffn\.experts\.\d+\.")

# The compressor/indexer tensors are the exception to "tiny is fine": the packer validates
# the active branch against fixed model dimensions, and fills the inactive branch with a
# zero tensor of those same dimensions. Since every slab is allocated from layer 0's
# template, a synthetic checkpoint whose CSA/HCA tensors are toy-sized cannot match the
# template's placeholder and the stack fails on a shape mismatch. So these follow the
# production constants — imported, not copied, so a dimension change here is a rename away
# rather than a silent divergence. The two entries the packer transposes are stored in
# their pre-transpose orientation.
_KIND_SHAPES: dict[int, dict[str, tuple[tuple[int, ...], torch.dtype]]] = {
    _DEEPSEEK_V4_HCA_COMPRESS_RATIO: {
        "attn.compressor.wkv.weight": (
            (_DEEPSEEK_V4_HCA_MAIN_OUT_DIM, _DEEPSEEK_V4_HIDDEN_SIZE),
            torch.bfloat16,
        ),
        "attn.compressor.wgate.weight": (
            (_DEEPSEEK_V4_HCA_MAIN_OUT_DIM, _DEEPSEEK_V4_HIDDEN_SIZE),
            torch.bfloat16,
        ),
        "attn.compressor.ape": (
            (_DEEPSEEK_V4_HCA_COMPRESS_RATIO, _DEEPSEEK_V4_HCA_MAIN_OUT_DIM),
            torch.float32,
        ),
        "attn.compressor.norm.weight": ((_DEEPSEEK_V4_HEAD_DIM,), torch.bfloat16),
    },
    _DEEPSEEK_V4_CSA_COMPRESS_RATIO: {
        "attn.compressor.wkv.weight": (
            (_DEEPSEEK_V4_CSA_MAIN_OUT_DIM, _DEEPSEEK_V4_HIDDEN_SIZE),
            torch.bfloat16,
        ),
        "attn.compressor.wgate.weight": (
            (_DEEPSEEK_V4_CSA_MAIN_OUT_DIM, _DEEPSEEK_V4_HIDDEN_SIZE),
            torch.bfloat16,
        ),
        "attn.compressor.ape": (
            (_DEEPSEEK_V4_CSA_COMPRESS_RATIO, _DEEPSEEK_V4_CSA_MAIN_OUT_DIM),
            torch.float32,
        ),
        "attn.compressor.norm.weight": ((_DEEPSEEK_V4_HEAD_DIM,), torch.bfloat16),
        # transposed by the packer, hence (out, in) here
        "attn.indexer.wq_b.weight": ((_DEEPSEEK_V4_ATTENTION_OUT // 4, _DEEPSEEK_V4_Q_LORA), torch.int8),
        "attn.indexer.wq_b.scale": ((_DEEPSEEK_V4_ATTENTION_OUT // 4,), torch.float32),
        # transposed by the packer too
        "attn.indexer.weights_proj.weight": ((64, _DEEPSEEK_V4_HIDDEN_SIZE), torch.bfloat16),
        "attn.indexer.compressor.wkv.weight": (
            (_DEEPSEEK_V4_CSA_INNER_OUT_DIM, _DEEPSEEK_V4_HIDDEN_SIZE),
            torch.bfloat16,
        ),
        "attn.indexer.compressor.wgate.weight": (
            (_DEEPSEEK_V4_CSA_INNER_OUT_DIM, _DEEPSEEK_V4_HIDDEN_SIZE),
            torch.bfloat16,
        ),
        "attn.indexer.compressor.ape": (
            (_DEEPSEEK_V4_CSA_COMPRESS_RATIO, _DEEPSEEK_V4_CSA_INNER_OUT_DIM),
            torch.float32,
        ),
        "attn.indexer.compressor.norm.weight": ((_DEEPSEEK_V4_HADAMARD_IDX_DIM,), torch.bfloat16),
    },
}


def _shape_for(suffix: str, compress_ratio: int, n_routed_experts: int) -> tuple[tuple[int, ...], torch.dtype]:
    """Look up a suffix, collapsing the expert index so one entry covers every expert."""
    if suffix == "ffn.gate.weight":
        return (n_routed_experts, 4), torch.bfloat16
    if suffix == "ffn.gate.bias":
        return (n_routed_experts,), torch.float32
    kind = _KIND_SHAPES.get(int(compress_ratio), {})
    if suffix in kind:
        return kind[suffix]
    key = _EXPERT_ID.sub(_EXPERT_KEY, suffix)
    try:
        return _SHAPES[key]
    except KeyError as exc:  # pragma: no cover - fires only when the contract grows
        raise KeyError(
            f"synthetic DeepSeekV4 checkpoint has no shape for {suffix!r}; the checkpoint "
            "contract gained a tensor and this fixture must gain it too"
        ) from exc


def _filled(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    """Deterministic values that differ per layer and per tensor.

    int8 wraps at 127, so the seed is folded into a small offset instead of truncated: two
    layers colliding by accident would make the order-sensitivity test pass while proving
    nothing.
    """
    count = 1
    for dim in shape:
        count *= dim
    if dtype == torch.int8:
        values = (torch.arange(count, dtype=torch.int16) + (seed % 61)) % 127 - 63
        return values.to(torch.int8).reshape(shape)
    if dtype == torch.int32:
        return ((torch.arange(count, dtype=torch.int32) + seed) % 4).reshape(shape)
    return (torch.arange(count, dtype=torch.float32) + float(seed)).to(dtype).reshape(shape)


@dataclass(frozen=True)
class DeepSeekCheckpoint:
    """A synthetic checkpoint on disk plus the knobs its loader needs."""

    model_dir: Path
    weight_map: dict[str, str]
    compress_ratios: tuple[int, ...]
    n_routed_experts: int
    num_hash_layers: int
    ranks: int

    def store(self) -> DeepSeekV4WeightStore:
        """Open a lazy store over this checkpoint."""
        return DeepSeekV4WeightStore(model_dir=self.model_dir, weight_map=self.weight_map)

    def load_stacked(self):
        """Run the real load -> pack -> stack path, bypassing any prepacked sidecar."""
        return self.store().load_stacked_layer_weights(
            ranks=self.ranks,
            n_routed_experts=self.n_routed_experts,
            compress_ratios=self.compress_ratios,
            num_hash_layers=self.num_hash_layers,
            use_prepacked=False,
        )


@pytest.fixture
def dspark_drafter_checkpoint(tmp_path):
    """Small three-layer DSpark checkpoint with distinct TP slices and expert rows."""
    from safetensors.torch import save_file

    from pypto_serving.model.deepseek_dspark.weight_spec import dspark_drafter_required_weight_names

    experts, hidden, vocab = 8, 32, 16
    bf16, fp32 = torch.bfloat16, torch.float32
    heads = {
        "main_proj.weight": ((hidden, 3 * hidden), bf16),
        "main_norm.weight": ((hidden,), bf16),
        "norm.weight": ((hidden,), bf16),
        "markov_head.markov_w1.weight": ((vocab, 4), bf16),
        "markov_head.markov_w2.weight": ((vocab, 4), bf16),
        "confidence_head.proj.weight": ((1, hidden + 4), bf16),
    }
    shapes = {
        "attn.wq_a.weight": (32, hidden), "attn.wq_b.weight": (128, 32), "attn.wq_b.scale": (128,),
        "attn.wkv.weight": (32, hidden), "attn.q_norm.weight": (32,), "attn.kv_norm.weight": (32,),
        "attn.attn_sink": (4,), "attn.wo_b.weight": (hidden, 128), "attn.wo_b.scale": (hidden,),
        "attn_norm.weight": (hidden,), "ffn_norm.weight": (hidden,), "ffn.gate.weight": (experts, hidden),
        "ffn.gate.tid2eid": (vocab, 6), "hc_attn_base": (24,), "hc_ffn_base": (24,),
    }
    tensors = {}
    for seed, name in enumerate(dspark_drafter_required_weight_names(experts)):
        suffix = name.split(".", 2)[2]
        if suffix in heads:
            shape, dtype = heads[suffix]
        else:
            shape, dtype = _shape_for(suffix, 0, experts)
            if ".experts." in suffix or ".shared_experts." in suffix:
                shape = (32, 32) if suffix.endswith(".weight") else (32,)
            else:
                shape = shapes.get(suffix, shape)
        tensors[name] = _filled(shape, dtype, seed)
    save_file(tensors, str(tmp_path / "drafter.safetensors"))
    return tmp_path, dict.fromkeys(tensors, "drafter.safetensors")


@pytest.fixture
def deepseek_checkpoint(tmp_path):
    """Write a synthetic DeepSeekV4 checkpoint and return a handle to it.

    One shard per layer, which also makes the store's per-shard grouping observable. The
    default mixes all three attention kinds — ``(0, 4, 128, 4)`` — because the stacked
    layout sends FWD, CSA and HCA weights to three different slabs, and a fixture with a
    single kind could not tell a group-placement regression from a no-op.
    """

    builds = itertools.count()

    def _build(
        *,
        compress_ratios: tuple[int, ...] = (0, 4, 128, 4),
        n_routed_experts: int = 4,
        num_hash_layers: int = 1,
        ranks: int = 2,
        layer_seeds: dict[int, int] | None = None,
        include_mtp: bool = False,
    ) -> DeepSeekCheckpoint:
        from safetensors.torch import save_file

        # Each build gets its own directory: a test that compares two checkpoints would
        # otherwise have the second overwrite the first's shards and compare a checkpoint
        # with itself — passing while proving nothing.
        model_dir = tmp_path / f"checkpoint-{next(builds)}"
        model_dir.mkdir()
        seeds = dict(layer_seeds or {})
        weight_map: dict[str, str] = {}
        for layer_id, ratio in enumerate(compress_ratios):
            seed = seeds.get(layer_id, layer_id)
            prefix = f"layers.{layer_id}."
            names = deepseek_v4_layer_weight_names(
                layer_id,
                n_routed_experts=n_routed_experts,
                compress_ratio=int(ratio),
                include_tid2eid=layer_id < num_hash_layers,
                include_gate_bias=layer_id >= num_hash_layers,
            )
            tensors: dict[str, torch.Tensor] = {}
            for index, name in enumerate(names):
                assert name.startswith(prefix), f"unexpected layer tensor name {name!r}"
                shape, dtype = _shape_for(name[len(prefix) :], int(ratio), n_routed_experts)
                tensors[name] = _filled(shape, dtype, seed * 1000 + index)
            filename = f"layer-{layer_id:05d}.safetensors"
            save_file(tensors, str(model_dir / filename))
            weight_map.update({name: filename for name in tensors})

        if include_mtp:
            # The draft layer is a full layer under a different prefix, plus ten extras. Its
            # names come from the same contract helper with `layers.0` rewritten, exactly as
            # `load_mtp_weights` derives them, so the fixture cannot drift from the loader.
            mtp: dict[str, torch.Tensor] = {}
            layer_names = [
                name.replace("layers.0", "mtp.0", 1)
                for name in deepseek_v4_layer_weight_names(
                    0,
                    n_routed_experts=n_routed_experts,
                    compress_ratio=0,
                    include_gate_bias=True,
                )
            ]
            extras = (
                "enorm.weight",
                "hnorm.weight",
                "e_proj.weight",
                "e_proj.scale",
                "h_proj.weight",
                "h_proj.scale",
                "hc_head_fn",
                "hc_head_scale",
                "hc_head_base",
                "norm.weight",
            )
            for index, name in enumerate(layer_names):
                shape, dtype = _shape_for(name[len("mtp.0.") :], 0, n_routed_experts)
                mtp[name] = _filled(shape, dtype, 90_000 + index)
            for index, suffix in enumerate(extras):
                shape, dtype = _shape_for(suffix, 0, n_routed_experts)
                mtp[f"mtp.0.{suffix}"] = _filled(shape, dtype, 95_000 + index)
            save_file(mtp, str(model_dir / "mtp.safetensors"))
            weight_map.update({name: "mtp.safetensors" for name in mtp})

        return DeepSeekCheckpoint(
            model_dir=model_dir,
            weight_map=weight_map,
            compress_ratios=tuple(compress_ratios),
            n_routed_experts=n_routed_experts,
            num_hash_layers=num_hash_layers,
            ranks=ranks,
        )

    return _build
