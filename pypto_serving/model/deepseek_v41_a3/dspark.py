# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native DSpark K=5 speculative engine, weights, and rejection sampling for DeepSeek V4.1 A3."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from pypto_serving.serving.sampling.stop_rules import blocked_token_ids

from .device_views import bind_program_args, slice_device_tensor, stack_shards
from .weights import (
    AttentionFormat,
    Checkpoint,
    V41_A3_DEFAULTS,
    V41A3ModelDims,
    bf16_nz_shape,
    pack_bf16_nz,
    pack_projection_int8_nz,
    pack_shared_gate_up,
    projection_int8_nz_shape,
    unpack_int4_rows,
)

DSPARK_SPEC_TOKENS = 5
DSPARK_VERIFY_ROWS = DSPARK_SPEC_TOKENS + 1
DSPARK_DRAFT_LAYERS = 3
DSPARK_NOISE_TOKEN_ID = 128799
DSPARK_CONTEXT_ROWS = 128
DSPARK_DECODE_CONTEXT_ROWS = 8
DSPARK_CONTEXT_PAGES = 3
DSPARK_CACHE_ROWS = DSPARK_CONTEXT_PAGES * 128
DSPARK_ATTENTION_INDICES = 192
DSPARK_MARKOV_RANK = 256
DSPARK_TAP_WIDTH = 3 * V41_A3_DEFAULTS.hidden_size
DSPARK_EXPERTS = 128
DSPARK_LOCAL_EXPERTS = 8
DSPARK_TOP_K = 3
DSPARK_DRAFTER_CAPACITY = 16
DSPARK_MAX_LOGIT_ROWS = 16
DSPARK_SAMPLED_IDS_PAD = 8


def dspark_context_weight_layouts(
    dims: V41A3ModelDims = V41_A3_DEFAULTS,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return per-rank device shapes and dtypes for DSpark context projection."""
    d = dims.hidden_size
    k = dims.head_dim
    layers = DSPARK_DRAFT_LAYERS
    return {
        "main_proj": (bf16_nz_shape(1, DSPARK_TAP_WIDTH, d), torch.bfloat16),
        "main_norm": ((d,), torch.bfloat16),
        "wkv": (bf16_nz_shape(layers, d, k), torch.bfloat16),
        "kv_norm_weight": ((layers * k,), torch.bfloat16),
    }


def dspark_drafter_weight_layouts(
    *,
    tp_size: int = 4,
    ep_size: int = 16,
    attention_format: AttentionFormat | None = None,
    dims: V41A3ModelDims = V41_A3_DEFAULTS,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return per-rank device shapes and dtypes matching l3_drafter."""
    if tp_size not in (1, 2, 4) or ep_size != 16:
        raise ValueError("DSpark A3 drafter requires EP16 with TP in (1, 2, 4)")
    fmt = attention_format or AttentionFormat()
    d = dims.hidden_size
    k = dims.head_dim
    ql = dims.q_lora_rank
    ol = dims.o_lora_rank
    local_h = dims.num_attention_heads // tp_size
    local_o_groups = dims.o_groups // tp_size
    local_o_width = local_o_groups * ol
    o_group_in = dims.num_attention_heads * k // dims.o_groups
    moe_inter = dims.moe_intermediate_size
    vocab_per_tp = dims.vocab_size // tp_size
    layers = DSPARK_DRAFT_LAYERS
    local_experts = DSPARK_EXPERTS // ep_size

    if fmt.input_dtype == "BF16":
        wq_a_spec = (bf16_nz_shape(layers, d, ql), torch.bfloat16)
        wkv_spec = (bf16_nz_shape(layers, d, k), torch.bfloat16)
    else:
        wq_a_spec = (projection_int8_nz_shape(layers, d, ql), torch.int8)
        wkv_spec = (projection_int8_nz_shape(layers, d, k), torch.int8)

    return {
        "hc_attn_fn": ((layers * dims.mix_hc, dims.hc_dim), torch.float32),
        "hc_attn_scale": ((layers * 3,), torch.float32),
        "hc_attn_base": ((layers * dims.mix_hc,), torch.float32),
        "attn_norm_weight": ((layers * d,), torch.bfloat16),
        "wq_a": wq_a_spec,
        "wq_a_scale": ((layers, ql), torch.float32),
        "q_norm_weight": ((layers * ql,), torch.bfloat16),
        "wq_b": (projection_int8_nz_shape(layers, ql, local_h * k), torch.int8),
        "wq_b_scale": ((layers, local_h * k), torch.float32),
        "wkv": wkv_spec,
        "wkv_scale": ((layers, k), torch.float32),
        "kv_norm_weight": ((layers * k,), torch.bfloat16),
        "attn_sink": ((layers * local_h,), torch.float32),
        "wo_a": (bf16_nz_shape(layers * local_o_groups, o_group_in, ol), torch.bfloat16),
        "wo_b": (bf16_nz_shape(layers, local_o_width, d), torch.bfloat16),
        "hc_ffn_fn": ((layers * dims.mix_hc, dims.hc_dim), torch.float32),
        "hc_ffn_scale": ((layers * 3,), torch.float32),
        "hc_ffn_base": ((layers * dims.mix_hc,), torch.float32),
        "ffn_norm_weight": ((layers * d,), torch.bfloat16),
        "gate_weight": ((layers * DSPARK_EXPERTS, d), torch.float32),
        "correction_bias": ((layers * DSPARK_EXPERTS,), torch.float32),
        "routed_w1": ((layers * local_experts, moe_inter, d), torch.int8),
        "routed_w1_scale": ((layers * local_experts, moe_inter), torch.float32),
        "routed_w2": ((layers * local_experts, d, moe_inter), torch.int8),
        "routed_w2_scale": ((layers * local_experts, d), torch.float32),
        "routed_w3": ((layers * local_experts, moe_inter, d), torch.int8),
        "routed_w3_scale": ((layers * local_experts, moe_inter), torch.float32),
        "shared_w13": (projection_int8_nz_shape(layers, d, 2 * moe_inter), torch.int8),
        "shared_w1_scale": ((layers, moe_inter), torch.float32),
        "shared_w2": (projection_int8_nz_shape(layers, moe_inter, d), torch.int8),
        "shared_w2_scale": ((layers, d), torch.float32),
        "shared_w3_scale": ((layers, moe_inter), torch.float32),
        "final_norm_weight": ((d,), torch.bfloat16),
        "lm_head_weight": ((vocab_per_tp, d), torch.bfloat16),
    }


def dspark_markov_weight_layouts(
    dims: V41A3ModelDims = V41_A3_DEFAULTS,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return per-rank device shapes and dtypes matching l3_markov_ep16."""
    d = dims.hidden_size
    v = dims.vocab_size
    r = DSPARK_MARKOV_RANK
    return {
        "embedding": ((v, r), torch.bfloat16),
        "head": (bf16_nz_shape(1, r, v), torch.bfloat16),
        "confidence_weight": ((1, d + r), torch.float32),
    }


def _quantize_symmetric_int8_rows(weight_out_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fallback per-output-channel symmetric INT8 quantization when an I8 graph loads BF16 MTP weights."""
    fp = weight_out_in.float()
    max_abs = fp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = max_abs / 127.0
    quantized = torch.round(fp / scale).clamp(-127, 127).to(torch.int8)
    return quantized, scale.squeeze(-1).contiguous()


def _load_drafter_int8_projection(
    cp: Checkpoint,
    stem: str,
    *,
    raw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load an INT8, packed W4A8 INT4, or BF16/FP32 MTP projection as (int8 [N, K], fp32 [N])."""
    if raw is None:
        raw = cp.tensor(f"{stem}.weight")
    if raw.ndim != 2:
        raise ValueError(f"expected a 2D projection matrix: {stem}")
    if raw.dtype == torch.int8:
        scale_raw = cp.tensor(f"{stem}.weight_scale")
        if scale_raw.dtype != torch.float32 or scale_raw.ndim not in (1, 2) or (
            scale_raw.ndim == 2 and scale_raw.shape[1] != 1
        ):
            raise ValueError(
                f"expected per-output-channel FP32 scales for {stem}: "
                f"weight={tuple(raw.shape)}, scale={tuple(scale_raw.shape)} dtype={scale_raw.dtype}"
            )
        known_tensors = getattr(cp, "weight_map", getattr(cp, "tensors", None))
        offset_key = f"{stem}.weight_offset"
        if known_tensors is None or offset_key in known_tensors:
            offset = cp.tensor(offset_key)
            if offset.shape != scale_raw.shape or bool(torch.count_nonzero(offset)):
                raise ValueError(f"only symmetric zero-offset W8A8/W4A8 is supported: {stem}")
        scale = scale_raw.reshape(-1)
        quant_desc = getattr(cp, "quant_description", {})
        quant_type = quant_desc.get(f"{stem}.weight")
        if quant_type == "W4A8_DYNAMIC" and scale.numel() == raw.shape[0] * 2:
            raw = unpack_int4_rows(raw)
        elif quant_type == "W4A8_DYNAMIC" and scale.numel() == raw.shape[0]:
            if int(raw.min().item()) < -8 or int(raw.max().item()) > 7:
                raise ValueError(f"unpacked W4A8 matrix values out of [-8, 7]: {stem}")
        if scale.numel() != raw.shape[0]:
            raise ValueError(
                f"expected per-output-channel FP32 scales for {stem}: "
                f"weight={tuple(raw.shape)}, scale={tuple(scale_raw.shape)}"
            )
        if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError(f"invalid quantization scales: {stem}")
        return raw.contiguous(), scale.contiguous()
    return _quantize_symmetric_int8_rows(raw)


class DSparkA3Weights:
    """Load, shard, and upload 1017 MTP/DSpark weights from a W8A8 checkpoint."""

    def __init__(
        self,
        checkpoint: Checkpoint,
        *,
        tp_size: int = 4,
        ep_size: int = 16,
        include_drafter: bool = True,
    ):
        self.checkpoint = checkpoint
        self.dims = checkpoint.dims
        self.attention_format = checkpoint.attention_format
        self.tp_size = tp_size
        self.ep_size = ep_size
        self.include_drafter = include_drafter

        self.context_layouts = dspark_context_weight_layouts(self.dims)
        self.drafter_layouts = (
            dspark_drafter_weight_layouts(
                tp_size=tp_size,
                ep_size=ep_size,
                attention_format=self.attention_format,
                dims=self.dims,
            )
            if include_drafter
            else {}
        )
        self.markov_layouts = dspark_markov_weight_layouts(self.dims) if include_drafter else {}

    def lookup_drafter_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Read selected BF16 rows from mtp.0.embed.weight on CPU."""
        return self.checkpoint.tensor_rows("mtp.0.embed.weight", token_ids).bfloat16().contiguous()

    def build_context_tensors(self) -> dict[str, torch.Tensor]:
        """Build replicated context-projection weights shared across all ranks."""
        cp = self.checkpoint
        dims = self.dims
        main_proj = cp.tensor("mtp.0.main_proj.weight").bfloat16().t().contiguous()
        main_proj_nz = pack_bf16_nz(main_proj).reshape(
            bf16_nz_shape(1, DSPARK_TAP_WIDTH, dims.hidden_size)
        ).contiguous()
        main_norm = cp.tensor("mtp.0.main_norm.weight").bfloat16().contiguous()
        wkv_list = []
        kv_norm_list = []
        for layer in range(DSPARK_DRAFT_LAYERS):
            wkv_stem = f"mtp.{layer}.attn.wkv"
            raw_wkv = cp.tensor(f"{wkv_stem}.weight")
            if raw_wkv.dtype == torch.int8:
                wkv_i8, wkv_scale = _load_drafter_int8_projection(cp, wkv_stem, raw=raw_wkv)
                raw_wkv = (wkv_i8.float() * wkv_scale[:, None]).bfloat16()
            else:
                raw_wkv = raw_wkv.bfloat16()
            wkv_list.append(
                pack_bf16_nz(raw_wkv.t().contiguous()).reshape(
                    bf16_nz_shape(1, dims.hidden_size, dims.head_dim)[1:]
                )
            )
            kv_norm_list.append(cp.tensor(f"mtp.{layer}.attn.kv_norm.weight").bfloat16())
        return {
            "main_proj": main_proj_nz,
            "main_norm": main_norm,
            "wkv": torch.stack(wkv_list, dim=0).contiguous(),
            "kv_norm_weight": torch.cat(kv_norm_list, dim=0).contiguous(),
        }

    def build_markov_tensors(self) -> dict[str, torch.Tensor]:
        """Build replicated Markov-head and confidence-head tensors."""
        cp = self.checkpoint
        dims = self.dims
        embedding = cp.tensor("mtp.2.markov_head.embed.weight").bfloat16().contiguous()
        head_raw = cp.tensor("mtp.2.markov_head.head.weight").bfloat16().t().contiguous()
        head_nz = pack_bf16_nz(head_raw).reshape(
            bf16_nz_shape(1, DSPARK_MARKOV_RANK, dims.vocab_size)
        ).contiguous()
        conf = cp.tensor("mtp.2.confidence_head.proj.weight").float().contiguous()
        return {
            "embedding": embedding,
            "head": head_nz,
            "confidence_weight": conf,
        }

    def build_drafter_lane_tensors(self, tp_rank: int) -> dict[str, torch.Tensor]:
        """Build TP-lane drafter weights shared across all DP ranks in one TP lane."""
        cp = self.checkpoint
        dims = self.dims
        local_h = dims.num_attention_heads // self.tp_size
        local_o_groups = dims.o_groups // self.tp_size
        local_o_width = local_o_groups * dims.o_lora_rank
        o_group_in = dims.num_attention_heads * dims.head_dim // dims.o_groups
        vocab_per_tp = dims.vocab_size // self.tp_size
        bf16_qa = self.attention_format.input_dtype == "BF16"

        hc_attn_fn, hc_attn_scale, hc_attn_base = [], [], []
        attn_norm, q_norm, kv_norm, attn_sink = [], [], [], []
        wq_a_list, wq_a_scale_list = [], []
        wq_b_list, wq_b_scale_list = [], []
        wkv_list, wkv_scale_list = [], []
        wo_a_list, wo_b_list = [], []
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base = [], [], []
        ffn_norm, gate_w, gate_b = [], [], []
        shared_w13_list, shared_w1_s, shared_w3_s = [], [], []
        shared_w2_list, shared_w2_s = [], []

        for layer in range(DSPARK_DRAFT_LAYERS):
            p = f"mtp.{layer}"
            hc_attn_fn.append(cp.tensor(f"{p}.hc_attn_fn").float())
            hc_attn_scale.append(cp.tensor(f"{p}.hc_attn_scale").float())
            hc_attn_base.append(cp.tensor(f"{p}.hc_attn_base").float())
            attn_norm.append(cp.tensor(f"{p}.attn_norm.weight").bfloat16())
            q_norm.append(cp.tensor(f"{p}.attn.q_norm.weight").bfloat16())
            kv_norm.append(cp.tensor(f"{p}.attn.kv_norm.weight").bfloat16())

            sink = cp.tensor(f"{p}.attn.attn_sink").float()
            attn_sink.append(sink[tp_rank * local_h : (tp_rank + 1) * local_h].contiguous())

            # wq_a and wkv follow QA_KV_DTYPE.
            for proj_name, out_list, scale_list, width in (
                ("wq_a", wq_a_list, wq_a_scale_list, dims.q_lora_rank),
                ("wkv", wkv_list, wkv_scale_list, dims.head_dim),
            ):
                proj_stem = f"{p}.attn.{proj_name}"
                raw = cp.tensor(f"{proj_stem}.weight")
                if bf16_qa:
                    if raw.dtype == torch.int8:
                        w_i8, sc_vec = _load_drafter_int8_projection(cp, proj_stem, raw=raw)
                        raw = (w_i8.float() * sc_vec[:, None]).bfloat16()
                    else:
                        raw = raw.bfloat16()
                    out_list.append(
                        pack_bf16_nz(raw.t().contiguous()).reshape(
                            bf16_nz_shape(1, dims.hidden_size, width)[1:]
                        )
                    )
                    scale_list.append(torch.ones((1, width), dtype=torch.float32))
                else:
                    w_i8, sc_vec = _load_drafter_int8_projection(cp, proj_stem, raw=raw)
                    out_list.append(pack_projection_int8_nz(w_i8.t().contiguous()))
                    scale_list.append(sc_vec.reshape(1, width).contiguous())

            # wq_b is always INT8 NZ TP-sharded across heads.
            wq_b_stem = f"{p}.attn.wq_b"
            wq_b_raw = cp.tensor(f"{wq_b_stem}.weight")
            h_begin = tp_rank * local_h * dims.head_dim
            h_end = (tp_rank + 1) * local_h * dims.head_dim
            if wq_b_raw.dtype == torch.int8:
                wq_b_full, wq_b_s_full = _load_drafter_int8_projection(cp, wq_b_stem, raw=wq_b_raw)
                wq_b_slice = wq_b_full[h_begin:h_end]
                wq_b_s = wq_b_s_full[h_begin:h_end]
            else:
                wq_b_slice, wq_b_s = _quantize_symmetric_int8_rows(wq_b_raw[h_begin:h_end])
            wq_b_list.append(pack_projection_int8_nz(wq_b_slice.t().contiguous()))
            wq_b_scale_list.append(wq_b_s.reshape(1, local_h * dims.head_dim).contiguous())

            # wo_a and wo_b are BF16 NZ TP-sharded across o_groups.
            wo_a_raw = cp.tensor(f"{p}.attn.wo_a.weight").bfloat16()
            wo_a_groups = wo_a_raw.view(dims.o_groups, dims.o_lora_rank, o_group_in)
            wo_a_local = wo_a_groups[tp_rank * local_o_groups : (tp_rank + 1) * local_o_groups]
            for g in range(local_o_groups):
                wo_a_list.append(
                    pack_bf16_nz(wo_a_local[g].t().contiguous()).reshape(
                        bf16_nz_shape(1, o_group_in, dims.o_lora_rank)[1:]
                    )
                )

            wo_b_raw = cp.tensor(f"{p}.attn.wo_b.weight").bfloat16()
            w_begin = tp_rank * local_o_width
            wo_b_local = wo_b_raw[:, w_begin : w_begin + local_o_width].t().contiguous()
            wo_b_list.append(
                pack_bf16_nz(wo_b_local).reshape(
                    bf16_nz_shape(1, local_o_width, dims.hidden_size)[1:]
                )
            )

            # FFN hyper-connections, norm, router.
            hc_ffn_fn.append(cp.tensor(f"{p}.hc_ffn_fn").float())
            hc_ffn_scale.append(cp.tensor(f"{p}.hc_ffn_scale").float())
            hc_ffn_base.append(cp.tensor(f"{p}.hc_ffn_base").float())
            ffn_norm.append(cp.tensor(f"{p}.ffn_norm.weight").bfloat16())
            gate_w.append(cp.tensor(f"{p}.ffn.gate.weight").float())
            gate_b.append(cp.tensor(f"{p}.ffn.gate.bias").float())

            # Shared expert (optional in MTP checkpoints; exact zeros when absent as in 1017).
            sh_prefix = f"{p}.ffn.shared_experts"
            if f"{sh_prefix}.w1.weight" in cp.weight_map:
                w1, w1_s = _load_drafter_int8_projection(cp, f"{sh_prefix}.w1")
                w3, w3_s = _load_drafter_int8_projection(cp, f"{sh_prefix}.w3")
                w2, w2_s = _load_drafter_int8_projection(cp, f"{sh_prefix}.w2")
                shared_w13_list.append(pack_shared_gate_up(w1, w3, dims))
                shared_w1_s.append(w1_s.reshape(1, -1))
                shared_w3_s.append(w3_s.reshape(1, -1))
                shared_w2_list.append(pack_projection_int8_nz(w2.t().contiguous()))
                shared_w2_s.append(w2_s.reshape(1, -1))
            else:
                shared_w13_list.append(
                    torch.zeros(
                        projection_int8_nz_shape(1, dims.hidden_size, 2 * dims.moe_intermediate_size)[1:],
                        dtype=torch.int8,
                    )
                )
                shared_w1_s.append(torch.zeros((1, dims.moe_intermediate_size), dtype=torch.float32))
                shared_w3_s.append(torch.zeros((1, dims.moe_intermediate_size), dtype=torch.float32))
                shared_w2_list.append(
                    torch.zeros(
                        projection_int8_nz_shape(1, dims.moe_intermediate_size, dims.hidden_size)[1:],
                        dtype=torch.int8,
                    )
                )
                shared_w2_s.append(torch.zeros((1, dims.hidden_size), dtype=torch.float32))

        final_norm = cp.tensor("mtp.2.norm.weight").bfloat16().contiguous()
        head_raw = cp.tensor("mtp.2.head.weight")
        v_begin = tp_rank * vocab_per_tp
        lm_head = head_raw[v_begin : v_begin + vocab_per_tp].bfloat16().contiguous()

        return {
            "hc_attn_fn": torch.cat(hc_attn_fn, dim=0).contiguous(),
            "hc_attn_scale": torch.cat(hc_attn_scale, dim=0).contiguous(),
            "hc_attn_base": torch.cat(hc_attn_base, dim=0).contiguous(),
            "attn_norm_weight": torch.cat(attn_norm, dim=0).contiguous(),
            "wq_a": torch.stack(wq_a_list, dim=0).contiguous(),
            "wq_a_scale": torch.cat(wq_a_scale_list, dim=0).contiguous(),
            "q_norm_weight": torch.cat(q_norm, dim=0).contiguous(),
            "wq_b": torch.stack(wq_b_list, dim=0).contiguous(),
            "wq_b_scale": torch.cat(wq_b_scale_list, dim=0).contiguous(),
            "wkv": torch.stack(wkv_list, dim=0).contiguous(),
            "wkv_scale": torch.cat(wkv_scale_list, dim=0).contiguous(),
            "kv_norm_weight": torch.cat(kv_norm, dim=0).contiguous(),
            "attn_sink": torch.cat(attn_sink, dim=0).contiguous(),
            "wo_a": torch.stack(wo_a_list, dim=0).contiguous(),
            "wo_b": torch.stack(wo_b_list, dim=0).contiguous(),
            "hc_ffn_fn": torch.cat(hc_ffn_fn, dim=0).contiguous(),
            "hc_ffn_scale": torch.cat(hc_ffn_scale, dim=0).contiguous(),
            "hc_ffn_base": torch.cat(hc_ffn_base, dim=0).contiguous(),
            "ffn_norm_weight": torch.cat(ffn_norm, dim=0).contiguous(),
            "gate_weight": torch.cat(gate_w, dim=0).contiguous(),
            "correction_bias": torch.cat(gate_b, dim=0).contiguous(),
            "shared_w13": torch.stack(shared_w13_list, dim=0).contiguous(),
            "shared_w1_scale": torch.cat(shared_w1_s, dim=0).contiguous(),
            "shared_w2": torch.stack(shared_w2_list, dim=0).contiguous(),
            "shared_w2_scale": torch.cat(shared_w2_s, dim=0).contiguous(),
            "shared_w3_scale": torch.cat(shared_w3_s, dim=0).contiguous(),
            "final_norm_weight": final_norm,
            "lm_head_weight": lm_head,
        }

    def build_drafter_routed_tensors(self, rank: int) -> dict[str, torch.Tensor]:
        """Build EP-sharded drafter routed expert weights for one rank."""
        cp = self.checkpoint
        local_experts = DSPARK_EXPERTS // self.ep_size
        expert_begin = rank * local_experts
        routed_w1, routed_w1_s = [], []
        routed_w2, routed_w2_s = [], []
        routed_w3, routed_w3_s = [], []
        for layer in range(DSPARK_DRAFT_LAYERS):
            p = f"mtp.{layer}"
            for e in range(expert_begin, expert_begin + local_experts):
                ep = f"{p}.ffn.experts.{e}"
                w1, w1_s = _load_drafter_int8_projection(cp, f"{ep}.w1")
                w2, w2_s = _load_drafter_int8_projection(cp, f"{ep}.w2")
                w3, w3_s = _load_drafter_int8_projection(cp, f"{ep}.w3")
                routed_w1.append(w1)
                routed_w1_s.append(w1_s)
                routed_w2.append(w2)
                routed_w2_s.append(w2_s)
                routed_w3.append(w3)
                routed_w3_s.append(w3_s)
        return {
            "routed_w1": torch.stack(routed_w1, dim=0).contiguous(),
            "routed_w1_scale": torch.stack(routed_w1_s, dim=0).contiguous(),
            "routed_w2": torch.stack(routed_w2, dim=0).contiguous(),
            "routed_w2_scale": torch.stack(routed_w2_s, dim=0).contiguous(),
            "routed_w3": torch.stack(routed_w3, dim=0).contiguous(),
            "routed_w3_scale": torch.stack(routed_w3_s, dim=0).contiguous(),
        }

    def build_drafter_rank_tensors(self, rank: int) -> dict[str, torch.Tensor]:
        """Build TP/EP-sharded drafter weights for one rank."""
        tensors = self.build_drafter_lane_tensors(rank % self.tp_size)
        tensors.update(self.build_drafter_routed_tensors(rank))
        return tensors


def build_l3_context_tp(dspark_context_mod, tp_size: int):
    """Build an L3 host wrapper around context_stage executing active ranks in parallel."""
    import pypto.language as pl

    context_stage = dspark_context_mod.context_stage
    rows = dspark_context_mod.ROWS
    tap_width = dspark_context_mod.TAP_WIDTH
    d = dspark_context_mod.D
    layers = dspark_context_mod.LAYERS
    k = dspark_context_mod.K
    rope = dspark_context_mod.ROPE
    cache_rows = dspark_context_mod.CACHE_ROWS

    @pl.jit.host
    def l3_context_tp(
        taps: pl.Array[16, pl.Tensor[[rows, tap_width], pl.BF16]],
        main_proj: pl.Array[16, pl.Tensor[[tap_width, d], pl.BF16, pl.NZ]],
        main_norm: pl.Array[16, pl.Tensor[[d], pl.BF16]],
        wkv: pl.Array[16, pl.Tensor[[layers, d, k], pl.BF16, pl.NZ]],
        kv_norm_weight: pl.Array[16, pl.Tensor[[layers * k], pl.BF16]],
        rope_cos: pl.Tensor[[16, rows, rope], pl.FP32],
        rope_sin: pl.Tensor[[16, rows, rope], pl.FP32],
        slots: pl.Tensor[[16, rows], pl.INT64],
        count: pl.Tensor[[16, 1], pl.INT32],
        cache: pl.InOut[pl.Array[16, pl.Tensor[[layers, cache_rows, k], pl.BF16]]],
        active_mask: pl.Scalar[pl.INT32] = 1,
    ):
        for rank in pl.range(16):
            bits = pl.cast(active_mask, pl.INDEX)
            for _ in pl.range(rank):
                bits = bits // 2
            if bits % 2 != 0:
                context_stage(
                    taps[rank],
                    main_proj[rank],
                    main_norm[rank],
                    wkv[rank],
                    kv_norm_weight[rank],
                    rope_cos[rank],
                    rope_sin[rank],
                    slots[rank],
                    count[rank],
                    cache[rank],
                    device=rank,
                )

    return l3_context_tp


def build_l3_markov_ep16(dspark_markov_mod):
    """Build an EP16-stacked L3 wrapper around markov_stage executing all active owner ranks in parallel."""
    import pypto.language as pl

    markov_stage = dspark_markov_mod.markov_stage
    cap = dspark_markov_mod.CAPACITY
    d = dspark_markov_mod.D
    v = dspark_markov_mod.V
    r = dspark_markov_mod.R
    steps = dspark_markov_mod.STEPS

    @pl.jit.host
    def l3_markov_ep16(
        hidden: pl.Array[16, pl.Tensor[[cap, d], pl.BF16]],
        base_logits: pl.Array[16, pl.Tensor[[cap, v], pl.FP32]],
        embedding: pl.Array[16, pl.Tensor[[v, r], pl.BF16]],
        head: pl.Array[16, pl.Tensor[[r, v], pl.BF16, pl.NZ]],
        confidence_weight: pl.Array[16, pl.Tensor[[1, d + r], pl.FP32]],
        anchor: pl.Tensor[[16, 8], pl.INT32],
        draft_ids: pl.Out[pl.Tensor[[16, steps, 8], pl.INT32]],
        confidence: pl.Out[pl.Tensor[[16, steps, 8], pl.FP32]],
        active_mask: pl.Scalar[pl.INT32] = 1,
    ):
        for rank in pl.range(16):
            bits = pl.cast(active_mask, pl.INDEX)
            for _ in pl.range(rank):
                bits = bits // 2
            if bits % 2 != 0:
                markov_stage(
                    hidden[rank],
                    base_logits[rank],
                    embedding[rank],
                    head[rank],
                    confidence_weight[rank],
                    anchor[rank],
                    draft_ids[rank],
                    confidence[rank],
                    device=rank,
                )
        return draft_ids, confidence

    return l3_markov_ep16


def _row_forbidden_ids(stop_mask, offset: int) -> tuple[int, ...]:
    if stop_mask is None:
        return ()
    legacy = getattr(stop_mask, "forbidden_ids", None)
    if legacy:
        return tuple(int(tid) for tid in legacy)
    stop_ids = getattr(stop_mask, "stop_token_ids", None)
    if stop_ids:
        remaining = int(getattr(stop_mask, "remaining_tokens", 0))
        return blocked_token_ids(tuple(stop_ids), remaining, offset)
    return ()


def _apply_grammar_and_stop_masks(
    scores: torch.Tensor,
    grammar_mask_row: np.ndarray | None,
    row_forbidden: tuple[int, ...],
) -> torch.Tensor:
    """Apply packed int32 grammar bitmask and optional stop-token mask in place on cloned scores."""
    allowed_mask: torch.Tensor | None = None
    if grammar_mask_row is not None:
        vocab_size = scores.numel()
        expected_words = (vocab_size + 31) // 32
        words = np.ascontiguousarray(grammar_mask_row, dtype=np.int32).reshape(-1)
        if words.size < expected_words:
            raise ValueError(
                f"grammar bitmask has {words.size} words, expected at least {expected_words}"
            )
        if not bool((words[:expected_words] == -1).all()):
            packed = words[:expected_words].view("<u4").view(np.uint8)
            bits = np.unpackbits(packed, bitorder="little")[:vocab_size]
            allowed_mask = torch.from_numpy(bits.astype(np.bool_, copy=False)).to(device=scores.device)
            if not bool(allowed_mask.any()):
                raise ValueError("grammar bitmask allows no tokens")
            scores[~allowed_mask] = float("-inf")
    if row_forbidden:
        forbidden = [tid for tid in row_forbidden if 0 <= tid < scores.numel()]
        if forbidden:
            if allowed_mask is not None:
                remaining = allowed_mask.clone()
                remaining[forbidden] = False
                if bool(remaining.any()):
                    scores[forbidden] = float("-inf")
            else:
                scores[forbidden] = float("-inf")
    return scores


def _filtered_target_probs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int | None = None,
    top_p: float = 1.0,
    stop_mask=None,
    grammar_mask_row: np.ndarray | None = None,
    offset: int = 0,
) -> torch.Tensor:
    """Compute filtered target probabilities on CPU FP32 for stochastic rejection sampling."""
    scores = logits.float().clone()
    row_forbidden = _row_forbidden_ids(stop_mask, offset)
    scores = _apply_grammar_and_stop_masks(scores, grammar_mask_row, row_forbidden)
    masked_logits = scores
    if temperature <= 0.0:
        probs = torch.zeros_like(scores)
        probs[int(scores.argmax().item())] = 1.0
        return probs
    scores = scores / float(temperature)
    if top_k is not None and 0 < top_k < scores.numel():
        cutoff = torch.topk(scores, top_k).values[-1]
        scores = scores.masked_fill(scores < cutoff, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_scores, sorted_idx = torch.sort(scores, descending=True)
        sorted_probs = torch.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative - sorted_probs > top_p
        remove[0] = False
        scores = scores.scatter(0, sorted_idx, sorted_scores.masked_fill(remove, float("-inf")))
    probs = torch.softmax(scores, dim=-1)
    total = float(probs.sum().item())
    if total <= 0.0 or not torch.isfinite(probs).all():
        probs = torch.zeros_like(scores)
        fallback = masked_logits if grammar_mask_row is not None else logits.float()
        probs[int(fallback.argmax().item())] = 1.0
    return probs


@dataclass(frozen=True)
class VerifiedAcceptance:
    """Result of verifying zero or up to five drafts for one request."""

    matched_drafts: int
    emitted_ids: tuple[int, ...]
    committed_rows: int


def accept_verified_tokens(
    drafts: list[int] | tuple[int, ...],
    target_sampled_ids: list[int] | tuple[int, ...],
    target_logits: torch.Tensor | None = None,
    *,
    sampling_params=None,
    stop_mask=None,
    grammar_masks: np.ndarray | None = None,
    anchor_pos: int = 0,
) -> VerifiedAcceptance:
    """Accept matching drafts plus one bonus token (greedy fast-path or lossless stochastic rejection)."""
    if not 0 <= len(drafts) <= DSPARK_SPEC_TOKENS:
        raise ValueError(
            f"DSpark verification expects 0..{DSPARK_SPEC_TOKENS} drafts, got {len(drafts)}"
        )
    if len(target_sampled_ids) != len(drafts) + 1:
        raise ValueError("target_sampled_ids must cover the anchor row plus each draft row")
    if grammar_masks is not None and len(grammar_masks) != len(drafts) + 1:
        raise ValueError("grammar_masks must cover the anchor row plus each draft row")

    temperature = float(getattr(sampling_params, "temperature", 0.0) or 0.0)
    top_k = getattr(sampling_params, "top_k", None)
    top_p = float(getattr(sampling_params, "top_p", 1.0) or 1.0)
    seed = getattr(sampling_params, "seed", None)
    has_stop_mask = stop_mask is not None and (
        bool(getattr(stop_mask, "forbidden_ids", None))
        or (
            bool(getattr(stop_mask, "stop_token_ids", None))
            and int(getattr(stop_mask, "remaining_tokens", 0)) > 0
        )
    )
    has_grammar_mask = grammar_masks is not None

    # Fast greedy path: exact match against device-sampled greedy target IDs.
    if temperature <= 0.0 and not has_stop_mask and not has_grammar_mask:
        matched = 0
        while matched < len(drafts) and int(drafts[matched]) == int(target_sampled_ids[matched]):
            matched += 1
        emitted = tuple(int(t) for t in drafts[:matched]) + (int(target_sampled_ids[matched]),)
        return VerifiedAcceptance(matched_drafts=matched, emitted_ids=emitted, committed_rows=len(emitted))

    if target_logits is None:
        raise ValueError(
            "Stochastic, stop-masked, or constrained DSpark verification requires host FP32 target logits"
        )

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed((int(seed) * 1000003 + int(anchor_pos) * 9176) & 0x7FFFFFFF)

    def _draw_uniform() -> float:
        return float(torch.rand((), generator=generator).item())

    def _sample_from(probs: torch.Tensor) -> int:
        total = float(probs.sum().item())
        if total <= 0.0:
            return int(probs.argmax().item()) if has_grammar_mask else int(target_sampled_ids[0])
        return int(torch.multinomial(probs / total, 1, generator=generator).item())

    matched = 0
    for idx, draft_token in enumerate(drafts):
        p = _filtered_target_probs(
            target_logits[idx],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_mask=stop_mask,
            grammar_mask_row=grammar_masks[idx] if grammar_masks is not None else None,
            offset=idx,
        )
        p_draft = float(p[draft_token].item())
        if _draw_uniform() < p_draft:
            matched += 1
            continue
        # Lossless residual sampling for deterministic (greedy) Markov draft q(x) = 1_{x == draft_token}.
        residual = p.clone()
        residual[draft_token] = 0.0
        bonus = _sample_from(residual) if float(residual.sum().item()) > 0.0 else int(draft_token)
        emitted = tuple(int(t) for t in drafts[:matched]) + (bonus,)
        return VerifiedAcceptance(matched_drafts=matched, emitted_ids=emitted, committed_rows=len(emitted))

    p_bonus = _filtered_target_probs(
        target_logits[len(drafts)],
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop_mask=stop_mask,
        grammar_mask_row=grammar_masks[len(drafts)] if grammar_masks is not None else None,
        offset=len(drafts),
    )
    bonus = _sample_from(p_bonus)
    emitted = tuple(int(t) for t in drafts) + (bonus,)
    return VerifiedAcceptance(matched_drafts=len(drafts), emitted_ids=emitted, committed_rows=len(emitted))


class A3DSparkEngine:
    """Own DSpark K=5 host buffers, resident weights, and device dispatches on an A3 runner."""

    def __init__(
        self,
        *,
        checkpoint: Checkpoint,
        modules: dict[str, Any],
        programs: dict[str, Any],
        tp_size: int,
        dp_size: int,
        ep_size: int,
        include_drafter: bool,
        run_config,
    ):
        self.checkpoint = checkpoint
        self.modules = modules
        self.programs = programs
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.ep_size = ep_size
        self.include_drafter = include_drafter
        self.run_config = run_config
        self.weights = DSparkA3Weights(
            checkpoint,
            tp_size=tp_size,
            ep_size=ep_size,
            include_drafter=include_drafter,
        )
        self.context_hosts: dict[int, dict[str, torch.Tensor]] = {
            DSPARK_CONTEXT_ROWS: self._alloc_context_host(DSPARK_CONTEXT_ROWS),
            DSPARK_DECODE_CONTEXT_ROWS: self._alloc_context_host(DSPARK_DECODE_CONTEXT_ROWS),
        }
        self.drafter_host = self._alloc_drafter_host() if include_drafter else {}
        self.markov_host = self._alloc_markov_host() if include_drafter else {}

        self.worker = None
        self.cache_pools = None
        self._rope_cos_cpu: torch.Tensor | None = None
        self._rope_sin_cpu: torch.Tensor | None = None
        self._context_resident: dict[str, object] = {}
        self._drafter_resident: dict[str, object] = {}
        self._markov_resident: dict[str, object] = {}
        self._drafter_device_outputs: dict[str, object] = {}

    def inherited_host_tensors(self) -> list[torch.Tensor]:
        tensors: list[torch.Tensor] = []
        for host in self.context_hosts.values():
            tensors.extend(host.values())
        if self.include_drafter:
            tensors.extend(self.drafter_host.values())
            tensors.extend(self.markov_host.values())
        return tensors

    def _alloc_context_host(self, rows: int) -> dict[str, torch.Tensor]:
        ranks = self.ep_size
        rope_dim = self.checkpoint.dims.qk_rope_head_dim // 2
        return {
            "rope_cos": torch.zeros((ranks, rows, rope_dim), dtype=torch.float32).share_memory_(),
            "rope_sin": torch.zeros((ranks, rows, rope_dim), dtype=torch.float32).share_memory_(),
            "slots": torch.full((ranks, rows), -1, dtype=torch.int64).share_memory_(),
            "count": torch.zeros((ranks, 1), dtype=torch.int32).share_memory_(),
        }

    def _alloc_drafter_host(self) -> dict[str, torch.Tensor]:
        ranks = self.ep_size
        cap = DSPARK_DRAFTER_CAPACITY
        d = self.checkpoint.dims.hidden_size
        hc_mult = self.checkpoint.dims.hc_mult
        rope_dim = self.checkpoint.dims.qk_rope_head_dim // 2
        pre_mix = torch.zeros((ranks, cap, hc_mult), dtype=torch.float32).share_memory_()
        pre_mix[:, :, 0] = 1.0
        return {
            "x_hc": torch.zeros((ranks, cap, hc_mult, d), dtype=torch.float32).share_memory_(),
            "pre_mix": pre_mix,
            "token_rope_cos": torch.zeros((ranks, cap, rope_dim), dtype=torch.float32).share_memory_(),
            "token_rope_sin": torch.zeros((ranks, cap, rope_dim), dtype=torch.float32).share_memory_(),
            "window_slots": torch.full((ranks, cap), -1, dtype=torch.int64).share_memory_(),
            "window_indices": torch.full(
                (ranks, cap, DSPARK_ATTENTION_INDICES), -1, dtype=torch.int32
            ).share_memory_(),
            "moe_num_tokens": torch.zeros((ranks,), dtype=torch.int32).share_memory_(),
            "attention_num_tokens": torch.zeros((ranks,), dtype=torch.int32).share_memory_(),
            "logit_row_indices": torch.full((ranks, DSPARK_MAX_LOGIT_ROWS), -1, dtype=torch.int32).share_memory_(),
            "sampled_ids": torch.zeros(
                (ranks, DSPARK_MAX_LOGIT_ROWS, DSPARK_SAMPLED_IDS_PAD), dtype=torch.int32
            ).share_memory_(),
        }

    def _alloc_markov_host(self) -> dict[str, torch.Tensor]:
        ranks = self.ep_size
        return {
            "anchor": torch.zeros((ranks, 8), dtype=torch.int32).share_memory_(),
            "draft_ids": torch.zeros((ranks, DSPARK_SPEC_TOKENS, 8), dtype=torch.int32).share_memory_(),
            "confidence": torch.zeros((ranks, DSPARK_SPEC_TOKENS, 8), dtype=torch.float32).share_memory_(),
        }

    def attach(
        self,
        worker,
        *,
        rope_cos_cpu: torch.Tensor,
        rope_sin_cpu: torch.Tensor,
    ) -> None:
        """Allocate and upload DSpark device weights and scratch buffers after worker startup."""
        from pypto.runtime import StackedDeviceTensor

        self.worker = worker
        self._rope_cos_cpu = rope_cos_cpu[0]  # base RoPE profile [max_seq_len, 32]
        self._rope_sin_cpu = rope_sin_cpu[0]
        worker_ids = list(range(self.ep_size))

        # Upload context weights (replicated across all 16 ranks in parallel).
        ctx_tensors = self.weights.build_context_tensors()
        with ThreadPoolExecutor(
            max_workers=min(self.ep_size, 16), thread_name_prefix="a3-dspark-bcast"
        ) as bcast_pool:
            for name, host_tensor in ctx_tensors.items():
                shards = [worker.alloc_tensor(host_tensor.shape, host_tensor.dtype, worker_id=rank) for rank in range(self.ep_size)]
                futs = [
                    bcast_pool.submit(
                        worker.copy_to, shards[rank].data_ptr, host_tensor.data_ptr(), host_tensor.nbytes, worker_id=rank
                    )
                    for rank in range(self.ep_size)
                ]
                for fut in futs:
                    fut.result()
                self._context_resident[name] = stack_shards(shards)

            if not self.include_drafter:
                return

            # Upload drafter weights: read & NZ-pack shared TP-lane weights once per lane,
            # then upload EP-sharded routed experts in parallel across ranks.
            per_rank_shards: list[dict[str, Any]] = [{} for _ in range(self.ep_size)]
            for name, (shape, dtype) in self.weights.drafter_layouts.items():
                shards = [worker.alloc_tensor(shape, dtype, worker_id=rank) for rank in range(self.ep_size)]
                for rank, shard in enumerate(shards):
                    per_rank_shards[rank][name] = shard
                self._drafter_resident[name] = stack_shards(shards)

            for lane in range(self.tp_size):
                lane_ranks = [r for r in range(self.ep_size) if r % self.tp_size == lane]
                lane_tensors = self.weights.build_drafter_lane_tensors(lane)
                for name, host_t in lane_tensors.items():
                    for rank in lane_ranks:
                        dst = per_rank_shards[rank][name]
                        if host_t.nbytes != dst.nbytes:
                            raise ValueError(
                                f"DSpark drafter weight {name!r} byte mismatch: host={host_t.nbytes} dev={dst.nbytes}"
                            )
                    futs = [
                        bcast_pool.submit(
                            worker.copy_to,
                            per_rank_shards[rank][name].data_ptr,
                            host_t.data_ptr(),
                            host_t.nbytes,
                            worker_id=rank,
                        )
                        for rank in lane_ranks
                    ]
                    for fut in futs:
                        fut.result()

            def _upload_drafter_routed(rank: int) -> None:
                tensors = self.weights.build_drafter_routed_tensors(rank)
                for name, host_t in tensors.items():
                    dst = per_rank_shards[rank][name]
                    if host_t.nbytes != dst.nbytes:
                        raise ValueError(
                            f"DSpark drafter weight {name!r} byte mismatch: host={host_t.nbytes} dev={dst.nbytes}"
                        )
                    worker.copy_to(dst.data_ptr, host_t.data_ptr(), host_t.nbytes, worker_id=rank)

            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="a3-dspark-routed") as pool:
                for fut in [pool.submit(_upload_drafter_routed, r) for r in range(self.ep_size)]:
                    fut.result()

            # Device-resident drafter outputs consumed directly by l3_markov_ep16 without host round-trip.
            d = self.checkpoint.dims.hidden_size
            v = self.checkpoint.dims.vocab_size
            logits_shards = [
                worker.alloc_tensor((DSPARK_MAX_LOGIT_ROWS, v), torch.float32, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            hidden_shards = [
                worker.alloc_tensor((DSPARK_DRAFTER_CAPACITY, d), torch.bfloat16, worker_id=rank)
                for rank in range(self.ep_size)
            ]
            self._drafter_device_outputs["logits"] = StackedDeviceTensor(
                logits_shards, (self.ep_size, DSPARK_MAX_LOGIT_ROWS, v), worker_ids
            )
            self._drafter_device_outputs["draft_hidden"] = StackedDeviceTensor(
                hidden_shards, (self.ep_size, DSPARK_DRAFTER_CAPACITY, d), worker_ids
            )

            # Upload Markov weights (replicated across ranks in parallel).
            markov_tensors = self.weights.build_markov_tensors()
            for name, host_tensor in markov_tensors.items():
                shards = [worker.alloc_tensor(host_tensor.shape, host_tensor.dtype, worker_id=rank) for rank in range(self.ep_size)]
                futs = [
                    bcast_pool.submit(
                        worker.copy_to, shards[rank].data_ptr, host_tensor.data_ptr(), host_tensor.nbytes, worker_id=rank
                    )
                    for rank in range(self.ep_size)
                ]
                for fut in futs:
                    fut.result()
                self._markov_resident[name] = stack_shards(shards)

    def fused_weights(self) -> dict[str, object]:
        """Reuse the same rank arrays in standalone and fused DSpark graphs."""
        return {
            **{f"draft_{name}": value for name, value in self._drafter_resident.items()},
            **{f"markov_{name}": value for name, value in self._markov_resident.items()},
            **{f"ctx_{name}": value for name, value in self._context_resident.items()},
        }

    def publish_context(
        self,
        dp: int,
        state_slot: int,
        target_hidden_shards: list[Any],
        tap_row_offset: int,
        positions: list[int],
        *,
        window_rows: int = DSPARK_CONTEXT_ROWS,
    ) -> None:
        """Zero-copy project target taps for one DP partition into draft_cache."""
        if not positions:
            return
        self.publish_context_wave(
            {dp: (state_slot, tap_row_offset, positions)},
            target_hidden_shards,
            window_rows=window_rows,
        )

    def publish_context_wave(
        self,
        dp_entries: dict[int, tuple[int, int, list[int]]],
        target_hidden_shards: list[Any],
        *,
        window_rows: int = DSPARK_CONTEXT_ROWS,
    ) -> None:
        """Zero-copy project target taps in parallel across up to one request per DP partition.

        ``dp_entries`` maps ``dp -> (state_slot, tap_row_offset, positions)``.
        """
        from pypto.runtime import StackedDeviceTensor

        if not dp_entries:
            return
        if window_rows not in self.context_hosts:
            raise ValueError(f"Unsupported DSpark context window_rows={window_rows}")

        ctx_host = self.context_hosts[window_rows]
        row_bytes = DSPARK_TAP_WIDTH * 2  # BF16
        worker_ids = list(range(self.ep_size))
        taps_shards: list[Any] = [None] * self.ep_size
        cache_shards: list[Any] = [None] * self.ep_size
        active_mask = 0

        for dp in range(self.dp_size):
            owner = dp * self.tp_size
            peers = range(owner, owner + self.tp_size)
            entry = dp_entries.get(dp)
            if entry is None or not entry[2]:
                for rank in peers:
                    ctx_host["count"][rank, 0] = 0
                    ctx_host["slots"][rank].fill_(-1)
                    taps_shards[rank] = slice_device_tensor(
                        target_hidden_shards[rank],
                        shape=(window_rows, DSPARK_TAP_WIDTH),
                        dtype=torch.bfloat16,
                        byte_offset=0,
                    )
                    cache_shards[rank] = self.cache_pools.draft_cache_slot_shard(rank, 0)
                continue

            state_slot, tap_row_offset, positions = entry
            active = len(positions)
            if active > window_rows:
                raise ValueError(f"publish_context_wave received {active} rows exceeding window_rows={window_rows}")
            pos_tensor = torch.tensor(positions, dtype=torch.int64)
            slots = self.modules["utils"].context_slots(pos_tensor)
            cos = self._rope_cos_cpu[pos_tensor]
            sin = self._rope_sin_cpu[pos_tensor]
            src_byte_offset = tap_row_offset * row_bytes

            for rank in peers:
                active_mask |= 1 << rank
                ctx_host["rope_cos"][rank, :active].copy_(cos)
                ctx_host["rope_sin"][rank, :active].copy_(sin)
                ctx_host["slots"][rank, :active].copy_(slots)
                if active < window_rows:
                    ctx_host["slots"][rank, active:].fill_(-1)
                ctx_host["count"][rank, 0] = active
                taps_shards[rank] = slice_device_tensor(
                    target_hidden_shards[rank],
                    shape=(window_rows, DSPARK_TAP_WIDTH),
                    dtype=torch.bfloat16,
                    byte_offset=src_byte_offset,
                )
                cache_shards[rank] = self.cache_pools.draft_cache_slot_shard(rank, state_slot)

        if active_mask == 0:
            return

        taps_stacked = StackedDeviceTensor(
            taps_shards, (self.ep_size, window_rows, DSPARK_TAP_WIDTH), worker_ids
        )
        cache_stacked = StackedDeviceTensor(
            cache_shards,
            (self.ep_size, DSPARK_DRAFT_LAYERS, DSPARK_CACHE_ROWS, self.checkpoint.dims.head_dim),
            worker_ids,
        )
        bindings = {
            **self._context_resident,
            **ctx_host,
            "taps": taps_stacked,
            "cache": cache_stacked,
            "active_mask": int(active_mask),
        }
        spec = self.programs["dspark_context"]
        args = bind_program_args(spec, bindings)
        self.worker.submit(spec.compiled, *args, config=self.run_config).result()

    def propose_wave(
        self,
        dp_requests: dict[int, tuple[str, int, int, int]],
    ) -> dict[str, list[int]]:
        """Propose 5 chained drafts in parallel for up to one request per DP partition.

        ``dp_requests`` maps ``dp -> (request_id, state_slot, anchor_id, anchor_pos)``.
        """
        from pypto.runtime import StackedDeviceTensor

        if not dp_requests:
            return {}

        host = self.drafter_host
        hc_mult = self.checkpoint.dims.hc_mult
        worker_ids = list(range(self.ep_size))
        cache_shards: list[Any] = []
        active_dps: list[tuple[int, str, int]] = []
        active_entries: list[tuple[int, str, int, int, int]] = []

        for dp in range(self.dp_size):
            owner = dp * self.tp_size
            peers = range(owner, owner + self.tp_size)
            entry = dp_requests.get(dp)
            if entry is None:
                for rank in peers:
                    host["attention_num_tokens"][rank] = 0
                    host["moe_num_tokens"][rank] = 0
                    host["logit_row_indices"][rank].fill_(-1)
                    host["window_slots"][rank].fill_(-1)
                    host["window_indices"][rank].fill_(-1)
                    cache_shards.append(self.cache_pools.draft_cache_slot_shard(rank, 0))
                continue

            rid, state_slot, anchor_id, anchor_pos = entry
            active_dps.append((dp, rid, anchor_id))
            active_entries.append((dp, rid, state_slot, anchor_id, anchor_pos))
            for rank in peers:
                cache_shards.append(self.cache_pools.draft_cache_slot_shard(rank, state_slot))

        # TP1/DP16 Decode commonly has one active request per partition.  Read
        # all five-token embedding rows in one checkpoint gather, then fan out
        # the small slices to each rank's shared host staging buffer.
        query_tokens = torch.tensor(
            [token for _dp, _rid, _slot, anchor_id, _pos in active_entries
             for token in (anchor_id, *([DSPARK_NOISE_TOKEN_ID] * (DSPARK_SPEC_TOKENS - 1)))],
            dtype=torch.int64,
        )
        embeddings = self.weights.lookup_drafter_embed(query_tokens).float().view(
            len(active_entries), DSPARK_SPEC_TOKENS, -1
        )
        for entry_index, (dp, _rid, state_slot, _anchor_id, anchor_pos) in enumerate(active_entries):
            owner = dp * self.tp_size
            peers = range(owner, owner + self.tp_size)
            emb = embeddings[entry_index]
            query_positions, win_slots, win_indices = self.modules["utils"].draft_metadata(anchor_pos)
            cos = self._rope_cos_cpu[query_positions.long()]
            sin = self._rope_sin_cpu[query_positions.long()]
            for rank in peers:
                host["x_hc"][rank, :DSPARK_SPEC_TOKENS].copy_(emb.unsqueeze(1).expand(-1, hc_mult, -1))
                host["x_hc"][rank, DSPARK_SPEC_TOKENS:].zero_()
                host["pre_mix"][rank].zero_()
                host["pre_mix"][rank, :, 0] = 1.0
                host["token_rope_cos"][rank, :DSPARK_SPEC_TOKENS].copy_(cos)
                host["token_rope_sin"][rank, :DSPARK_SPEC_TOKENS].copy_(sin)
                host["window_slots"][rank, :DSPARK_SPEC_TOKENS].copy_(win_slots)
                host["window_slots"][rank, DSPARK_SPEC_TOKENS:].fill_(-1)
                host["window_indices"][rank, :DSPARK_SPEC_TOKENS].copy_(win_indices)
                host["window_indices"][rank, DSPARK_SPEC_TOKENS:].fill_(-1)
                host["attention_num_tokens"][rank] = DSPARK_SPEC_TOKENS
                host["moe_num_tokens"][rank] = DSPARK_SPEC_TOKENS
                if rank == owner:
                    host["logit_row_indices"][rank].fill_(-1)
                    host["logit_row_indices"][rank, :DSPARK_SPEC_TOKENS] = torch.arange(
                        DSPARK_SPEC_TOKENS, dtype=torch.int32
                    )
                else:
                    host["logit_row_indices"][rank].fill_(-1)

        draft_cache_stacked = StackedDeviceTensor(
            cache_shards,
            (self.ep_size, DSPARK_DRAFT_LAYERS, DSPARK_CACHE_ROWS, self.checkpoint.dims.head_dim),
            worker_ids,
        )
        drafter_bindings = {
            **self._drafter_resident,
            **host,
            **self._drafter_device_outputs,
            "draft_cache": draft_cache_stacked,
            "execute_layers": 1,
        }
        drafter_spec = self.programs["dspark_drafter"]
        drafter_args = bind_program_args(drafter_spec, drafter_bindings)
        self.worker.submit(drafter_spec.compiled, *drafter_args, config=self.run_config).result()

        # Run Markov chaining across all active DP owner ranks in one parallel EP16 dispatch.
        markov_spec = self.programs["dspark_markov"]
        active_mask = 0
        for dp, _rid, anchor_id in active_dps:
            owner = dp * self.tp_size
            active_mask |= 1 << owner
            self.markov_host["anchor"][owner].fill_(int(anchor_id))
        markov_bindings = {
            **self._markov_resident,
            **self.markov_host,
            "hidden": self._drafter_device_outputs["draft_hidden"],
            "base_logits": self._drafter_device_outputs["logits"],
            "active_mask": int(active_mask),
        }
        markov_args = bind_program_args(markov_spec, markov_bindings)
        self.worker.submit(markov_spec.compiled, *markov_args, config=self.run_config).result()

        drafts_by_rid: dict[str, list[int]] = {}
        for dp, rid, _anchor_id in active_dps:
            owner = dp * self.tp_size
            drafts_by_rid[rid] = [int(x) for x in self.markov_host["draft_ids"][owner, :, 0].tolist()]
        return drafts_by_rid
