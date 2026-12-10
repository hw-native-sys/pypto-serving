# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for DeepSeek V4.1 A3 w8a8 serving config, cache pools, weights, Engram, and runner."""

from __future__ import annotations

import pytest
import torch

from pypto_serving.config.types import RuntimeConfig
from pypto_serving.model.deepseek_v41_a3.cache_pools import A3CacheLayout, STATE_CAPACITY
from pypto_serving.model.deepseek_v41_a3.engram import HostEngram
from pypto_serving.model.deepseek_v41_a3.lib_loader import resolve_w8a8_dir
from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor
from pypto_serving.model.deepseek_v41_a3.npu_runner import (
    _compressed_slots,
    _select_decode_capacity,
    _window_slots_and_indices,
)
from pypto_serving.model.deepseek_v41_a3.serving_config import configure
from pypto_serving.model.deepseek_v41_a3.weights import (
    AttentionFormat,
    V41_A3_DEFAULTS,
    bf16_nz_shape,
    forward_weight_layouts,
    pack_bf16_nz,
    pack_projection_int8_nz,
    projection_int8_nz_shape,
)
from pypto_serving.model.serving_config import ServingOptions, select_model


def _v41_checkpoint_meta() -> dict:
    return {
        "text_config": {
            "num_hidden_layers": 40,
            "kv_source_layer_ids": list(V41_A3_DEFAULTS.kv_source_layer_ids),
            "compress_ratios": list(V41_A3_DEFAULTS.compress_ratios),
        }
    }


def _options(
    *,
    pd_role: str | None = None,
    tp: int = 4,
    dp: int = 4,
    max_seq_len: int = 4096,
    max_num_batched_tokens: int = 4096,
    long_prefill_token_threshold: int = 4096,
    max_batch_size: int = 16,
    enable_prefix_caching: bool = False,
) -> ServingOptions:
    return ServingOptions(
        model_dir="/tmp/fake-v41",
        checkpoint=_v41_checkpoint_meta(),
        runtime=RuntimeConfig(
            page_size=128,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        platform="a2a3",
        devices=tuple(range(16)),
        dp_size=dp,
        tp_size=tp,
        ep_size=16,
        data_parallel_routing="least_pending_tokens",
        lm_head_tp=None,
        pd_role=pd_role,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=long_prefill_token_threshold,
        enable_prefix_caching=enable_prefix_caching,
        eplb=None,
        max_requests_explicit=True,
    )


def test_select_model_a3_raises_default_token_budget():
    selected = select_model("deepseek_v41", None, None, platform="a2a3")
    assert selected.default_token_budget == 4096
    assert selected.default_max_requests == 16


@pytest.mark.parametrize("pd_role", [None, "prefill", "decode"])
def test_serving_config_enables_async_and_8192_prefill_and_256_c2a(pd_role):
    cfg = configure(
        _options(
            pd_role=pd_role,
            max_seq_len=16384,
            max_num_batched_tokens=8192,
            long_prefill_token_threshold=8192,
        )
    )
    assert cfg.executor_cls == "PyptoDeepSeekV41A3Executor"
    assert cfg.supports_async_scheduling is True
    assert cfg.runtime.max_num_batched_tokens == 8192
    assert cfg.runtime.max_prefill_tokens_per_request == 8192

    groups = {g.name: g for g in cfg.runtime.kv_cache_groups}
    assert groups["window"].spec.block_size == 128
    assert groups["window"].sliding_window == 128
    assert groups["c2a"].spec.block_size == 256
    assert groups["c2a"].spec.compress_ratio == 2
    assert groups["c2a"].spec.storage_block_size == 128
    assert groups["c1a"].spec.block_size == 128
    assert groups["c1a"].spec.storage_block_size == 128

    layout = A3CacheLayout.from_groups(groups, request_slots=4)
    assert layout.state_blocks == 4
    geom = {g.name: g for g in layout.pd_geometry()}
    assert geom["c2a_payload"].rows == 128
    assert geom["c1a_payload"].rows == 128
    assert geom["c2a_payload"].blocks == geom["c1a_payload"].blocks == layout.history_pages
    assert geom["state"].rows == STATE_CAPACITY == 8


@pytest.mark.parametrize(("tp", "dp"), [(1, 16), (2, 8), (4, 4)])
def test_serving_config_and_weights_support_all_w8a8_topologies(tp, dp):
    cfg = configure(_options(tp=tp, dp=dp, max_batch_size=dp))
    assert cfg.executor_kwargs["tp_size"] == tp
    assert cfg.executor_kwargs["dp_size"] == dp

    nd_layouts = forward_weight_layouts(tp_size=tp, packed_routed_weights=False)
    nz_layouts = forward_weight_layouts(tp_size=tp, packed_routed_weights=True)
    assert nd_layouts["routed_w1"][0] == (40 * 24, 2304, 5120)
    assert nz_layouts["routed_w1"][0] == projection_int8_nz_shape(40 * 24, 5120, 2304)
    assert nz_layouts["routed_w2"][0] == projection_int8_nz_shape(40 * 24, 2304, 5120)
    assert nd_layouts["lm_head_weight"][0] == (129280 // tp, 5120)


def test_attention_format_detects_i8_and_bf16():
    base_cfg = {
        "quantization_config": {"quant_method": "ascend", "model_quant_type": "W8A8_DYNAMIC"},
        "text_config": {"num_hidden_layers": 2, "rms_norm_eps": 1e-5},
    }
    i8_fmt = AttentionFormat.from_metadata(base_cfg, {"model_quant_type": "W8A8_DYNAMIC"})
    assert i8_fmt == AttentionFormat("I8", 1e-6)

    bf16_desc = {
        "model_quant_type": "W8A8_DYNAMIC",
        **{f"layers.{i}.attn.{name}.weight": "FLOAT" for i in range(2) for name in ("wq_a", "wkv")},
    }
    bf16_fmt = AttentionFormat.from_metadata(base_cfg, bf16_desc)
    assert bf16_fmt == AttentionFormat("BF16", 1e-5)

    layouts = forward_weight_layouts(attention_format=bf16_fmt)
    assert layouts["wq_a"] == (bf16_nz_shape(40, 5120, 1280), torch.bfloat16)
    assert layouts["wkv"] == (bf16_nz_shape(40, 5120, 512), torch.bfloat16)


def test_nz_packers_preserve_shapes():
    w_bf16 = torch.randn((32, 64), dtype=torch.bfloat16)
    assert pack_bf16_nz(w_bf16).shape == (32, 64)
    w_i8 = torch.randint(-8, 8, (32, 64), dtype=torch.int8)
    assert pack_projection_int8_nz(w_i8).shape == (2, 2, 16, 32)


def test_window_and_compressed_slots_handle_cyclic_rings_and_c2a_pairs():
    # Cyclic ring of 3 window blocks covering positions across wrap-around (pos 383 -> 385).
    window_tables = [(10, 20, 30)]
    slots, indices = _window_slots_and_indices([383, 384, 385], [0, 0, 0], window_tables, window_size=4)
    # 383 // 128 = 2 -> block 30, offset 127; 384 // 128 = 3 % 3 = 0 -> block 10, offset 0
    assert slots.tolist() == [30 * 128 + 127, 10 * 128 + 0, 10 * 128 + 1]
    assert indices[1].tolist() == [30 * 128 + 125, 30 * 128 + 126, 30 * 128 + 127, 10 * 128 + 0]

    # C2A: 256 original tokens per physical page (128 compressed rows/page).
    c2a_slots = _compressed_slots(
        [0, 1, 254, 255, 256, 257],
        [0, 0, 0, 0, 0, 0],
        [(5, 9)],
        ratio=2,
        publish_only_complete=True,
    )
    assert c2a_slots.tolist() == [-1, 5 * 128 + 0, -1, 5 * 128 + 127, -1, 9 * 128 + 0]


def test_host_engram_prepare_wave_compact_and_idle():
    engram = object.__new__(HostEngram)
    engram.config = V41_A3_DEFAULTS
    engram._engram_ops = None
    engram.primes = torch.ones((2, 24), dtype=torch.int64)
    engram.read_dequantized_rows = lambda layer, rows: torch.full((rows.numel(), 256), float(layer), dtype=torch.bfloat16)

    idle = engram.prepare_wave(torch.empty((2, 0, 24), dtype=torch.int64), capacity=16)
    assert idle["engram_inverse"].tolist() == [1]

    hashes = torch.tensor([[[1, 2] * 12, [1, 2] * 12], [[3, 4] * 12, [3, 4] * 12]], dtype=torch.int64)
    wave = engram.prepare_wave(hashes, capacity=16)
    assert "engram_unique" in wave
    assert wave["engram_unique"].shape == (4, 256)
    assert int(wave["engram_inverse"][0]) == 3  # active_count + 1 = 2 + 1


def test_executor_async_and_device_sampling_capabilities():
    mixed = DeepSeekV41A3PyptoExecutor(execution_role="mixed")
    assert mixed.supports_device_embedding is True
    assert mixed.supports_device_sampling is True
    assert mixed.supports_async_prefill_reclaim is True
    assert mixed.supports_async_decode_prepare is True
    assert mixed.supports_async_decode_reclaim is True

    prefill = DeepSeekV41A3PyptoExecutor(execution_role="prefill")
    assert prefill.supports_async_prefill_reclaim is True
    assert prefill.supports_async_decode_prepare is False

    decode = DeepSeekV41A3PyptoExecutor(execution_role="decode")
    assert decode.supports_async_prefill_reclaim is False
    assert decode.supports_async_decode_prepare is True
    assert _select_decode_capacity(12) == 16
    assert _select_decode_capacity(24) == 32
    assert _select_decode_capacity(32) == 32


def test_resolve_w8a8_dir_uses_repo_submodule(monkeypatch):
    monkeypatch.delenv("PYPTO_LIB_ROOT", raising=False)
    path = resolve_w8a8_dir()
    assert path.name == "deepseek_v4_1_flash_w8a8"
    assert (path / "config.py").is_file()


def test_w8a8_l3_param_contract_matches_runner_bindings(monkeypatch):
    import inspect
    from pypto_serving.model.deepseek_v41_a3.cache_pools import DECODE_CACHE_NAMES
    from pypto_serving.model.deepseek_v41_a3.lib_loader import load_w8a8_modules
    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner

    monkeypatch.delenv("PYPTO_LIB_ROOT", raising=False)
    mods = load_w8a8_modules(
        attention_format=AttentionFormat(),
        tp_size=4,
        dp_size=4,
        ep_size=16,
        request_slots=4,
        decode_capacity=16,
    )
    prefill_params = [
        name
        for name, param in inspect.signature(mods["prefill_fwd"].l3_prefill_fwd._func).parameters.items()
        if param.default is inspect._empty
    ]
    decode_params = [
        name
        for name, param in inspect.signature(mods["decode_fwd"].l3_decode_fwd._func).parameters.items()
        if param.default is inspect._empty
    ]
    runner = object.__new__(A3ModelRunner)
    runner.ep_size = 16
    runner.dp_size = 4
    runner.tp_size = 4
    runner.request_slots = 4
    runner.decode_capacity = 16
    runner.prefill_capacity = 8192
    runner.c2a_table_pages = 16
    runner.c1a_table_pages = 32
    runner.vocab_size = 129280

    weights = set(forward_weight_layouts().keys())
    static = {"freqs_cos", "freqs_sin", "target_hidden"}
    prefill_caches = set(DECODE_CACHE_NAMES.keys())
    decode_caches = set(DECODE_CACHE_NAMES.values())
    prefill_scratch = {
        "layer_range", "engram_lookup", "topk_indices", "pool_block_ids", "pool_block_counts",
        "moe_statistics", "moe_gate_inputs", "moe_route_indices", "moe_route_weights",
        "x_hc_out", "attn_hc_out", "pre_mix_out",
    }
    p_have = weights | static | prefill_caches | prefill_scratch | set(runner._alloc_prefill_host_slot().keys())
    d_have = weights | static | decode_caches | set(runner._alloc_decode_host_slot().keys())

    assert [n for n in prefill_params if n not in p_have] == []
    assert [n for n in decode_params if n not in d_have] == []
