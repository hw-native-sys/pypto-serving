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
    assert cfg.runtime.max_num_batched_tokens == 8192 * 4
    assert cfg.runtime.max_num_batched_tokens_per_partition == 8192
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


def test_select_model_and_configure_support_a3_dspark_k5_and_prefix_cache():
    from pypto_serving.model.deepseek_v41_a3.dspark import DSPARK_SPEC_TOKENS
    from pypto_serving.model.deepseek_v41_a3.serving_config import resolve_draft_tokens
    from pypto_serving.serving.sampling.capabilities import sampling_capabilities

    assert resolve_draft_tokens(None, None) == 0
    assert resolve_draft_tokens({"method": "dspark"}, None) == DSPARK_SPEC_TOKENS
    assert resolve_draft_tokens({"method": "dspark", "num_speculative_tokens": 5}, None) == 5
    with pytest.raises(ValueError, match="method='dspark'"):
        resolve_draft_tokens({"method": "mtp", "num_speculative_tokens": 5}, None)
    with pytest.raises(ValueError, match="num_speculative_tokens=5"):
        resolve_draft_tokens({"method": "dspark", "num_speculative_tokens": 0}, None)
    with pytest.raises(ValueError, match="num_speculative_tokens in \\(0, 5\\)"):
        bad_opts = _options()
        bad_opts = ServingOptions(
            **{
                **bad_opts.__dict__,
                "runtime": RuntimeConfig(page_size=128, max_batch_size=16, max_seq_len=4096, num_speculative_tokens=3),
            }
        )
        configure(bad_opts)
    with pytest.raises(ValueError, match="method='dspark'"):
        resolve_draft_tokens(None, 5)

    selected = select_model("deepseek_v41", {"method": "dspark", "num_speculative_tokens": 5}, None, platform="a2a3")
    assert selected.num_speculative_tokens == 5

    caps = sampling_capabilities("PyptoDeepSeekV41A3Executor", 5)
    assert caps.supports_stochastic_speculation is True
    assert caps.honor_min_tokens is False

    # Mixed and Decode DSpark disable async decode; Prefill stays async and enables prefix alignment.
    for pd_role, expected_async in [(None, False), ("decode", False), ("prefill", True)]:
        opts = _options(
            pd_role=pd_role,
            tp=1 if pd_role == "decode" else 4,
            dp=16 if pd_role == "decode" else 4,
            max_seq_len=16384,
            max_num_batched_tokens=8192,
            long_prefill_token_threshold=8192,
            enable_prefix_caching=True,
        )
        opts = ServingOptions(
            **{
                **opts.__dict__,
                "runtime": RuntimeConfig(
                    page_size=128,
                    max_batch_size=16,
                    max_seq_len=16384,
                    max_num_batched_tokens=8192,
                    num_speculative_tokens=5,
                ),
            }
        )
        cfg = configure(opts)
        assert cfg.runtime.num_speculative_tokens == 5
        assert cfg.supports_async_scheduling is expected_async
        assert cfg.supports_prefix_cache is True
        assert cfg.runtime.prefill_chunk_alignment == 256
        assert cfg.runtime.speculative_prefix_cache_replay_tokens == 256
        assert cfg.runtime.prefix_cache_replay_before_hit is True


def test_dspark_k5_l3_param_contracts_and_draft_cache_layout(monkeypatch):
    import inspect
    from pypto_serving.model.deepseek_v41_a3.dspark import (
        DSPARK_CACHE_ROWS,
        DSPARK_DRAFT_LAYERS,
        dspark_context_weight_layouts,
        dspark_drafter_weight_layouts,
        dspark_markov_weight_layouts,
        build_l3_context_tp,
        build_l3_markov_ep16,
    )
    from pypto_serving.model.deepseek_v41_a3.lib_loader import load_w8a8_modules

    monkeypatch.delenv("PYPTO_LIB_ROOT", raising=False)
    mods = load_w8a8_modules(
        attention_format=AttentionFormat(),
        tp_size=4,
        dp_size=4,
        ep_size=16,
        request_slots=4,
        decode_capacity=16,
        include_dspark_context=True,
        include_dspark_drafter=True,
    )
    drafter_params = [
        name
        for name, param in inspect.signature(mods["dspark_drafter"].l3_drafter._func).parameters.items()
        if param.default is inspect._empty
    ]
    drafter_have = (
        set(dspark_drafter_weight_layouts(tp_size=4).keys())
        | {
            "x_hc", "pre_mix", "token_rope_cos", "token_rope_sin",
            "window_slots", "window_indices", "moe_num_tokens", "attention_num_tokens",
            "draft_cache", "logit_row_indices", "logits", "sampled_ids", "draft_hidden",
        }
    )
    assert [n for n in drafter_params if n not in drafter_have] == []

    ctx_fn = build_l3_context_tp(mods["dspark_context"], tp_size=1)
    ctx_params = [
        name
        for name, param in inspect.signature(ctx_fn._func).parameters.items()
        if param.default is inspect._empty
    ]
    ctx_have = set(dspark_context_weight_layouts().keys()) | {
        "taps", "rope_cos", "rope_sin", "slots", "count", "cache"
    }
    assert [n for n in ctx_params if n not in ctx_have] == []

    markov_fn = build_l3_markov_ep16(mods["dspark_markov"])
    markov_params = [
        name
        for name, param in inspect.signature(markov_fn._func).parameters.items()
        if param.default is inspect._empty
    ]
    markov_have = set(dspark_markov_weight_layouts().keys()) | {
        "hidden", "base_logits", "anchor", "draft_ids", "confidence"
    }
    assert [n for n in markov_params if n not in markov_have] == []

    # Cache layout with include_draft_cache adds 12th PD geometry entry "draft_kv".
    cfg = configure(_options(max_seq_len=4096))
    groups = {g.name: g for g in cfg.runtime.kv_cache_groups}
    layout = A3CacheLayout.from_groups(groups, request_slots=4, include_draft_cache=True)
    geom = {g.name: g for g in layout.pd_geometry()}
    assert "draft_kv" in geom
    assert geom["draft_kv"].layers == (0,)
    assert geom["draft_kv"].blocks == 4
    assert geom["draft_kv"].rows == DSPARK_DRAFT_LAYERS * DSPARK_CACHE_ROWS == 1152
    assert geom["draft_kv"].row_bytes == 512 * 2


def test_accept_verified_tokens_greedy_and_stochastic_and_engram_non_polluting():
    from types import SimpleNamespace
    from pypto_serving.model.deepseek_v41_a3.dspark import accept_verified_tokens

    # Greedy: 0 matches, partial 2 matches, full 5 matches.
    r0 = accept_verified_tokens([10, 20, 30, 40, 50], [99, 20, 30, 40, 50, 60])
    assert (r0.matched_drafts, r0.emitted_ids, r0.committed_rows) == (0, (99,), 1)
    r2 = accept_verified_tokens([10, 20, 30, 40, 50], [10, 20, 77, 40, 50, 60])
    assert (r2.matched_drafts, r2.emitted_ids, r2.committed_rows) == (2, (10, 20, 77), 3)
    r5 = accept_verified_tokens([10, 20, 30, 40, 50], [10, 20, 30, 40, 50, 60])
    assert (r5.matched_drafts, r5.emitted_ids, r5.committed_rows) == (5, (10, 20, 30, 40, 50, 60), 6)

    # Stochastic rejection sampling: peaked logits on drafts[0], zero mass on drafts[1] forces rejection at idx 1.
    logits = torch.full((6, 8), -100.0)
    logits[0, 3] = 20.0  # accepts draft 3 with prob ~1.0
    logits[1, 6] = 20.0  # rejects draft 4 (prob ~0.0), emits bonus 6
    sp = SimpleNamespace(temperature=1.0, top_k=None, top_p=1.0, seed=42)
    rs = accept_verified_tokens([3, 4, 5, 6, 7], [3, 6, 0, 0, 0, 0], logits, sampling_params=sp, anchor_pos=12)
    assert rs.matched_drafts == 1
    assert rs.emitted_ids == (3, 6)
    assert rs.committed_rows == 2

    # Stop mask suppresses greedy token 3 and forces fallback token 5.
    stop = SimpleNamespace(forbidden_ids={3})
    logits_mask = torch.tensor([[0.0, 0.0, 0.0, 10.0, 0.0, 9.0, 0.0, 0.0]])
    rm = accept_verified_tokens([], [3], logits_mask, sampling_params=SimpleNamespace(temperature=0.0), stop_mask=stop)
    assert rm.emitted_ids == (5,)

    # Non-polluting HostEngram.lookup(commit=False) leaves request history untouched.
    engram = object.__new__(HostEngram)
    engram.config = V41_A3_DEFAULTS
    engram._engram_ops = None
    engram.token_map = torch.arange(32, dtype=torch.int64)
    engram.pad_id = 0
    engram.history = {}
    engram.primes = torch.full((2, 24), 17, dtype=torch.int64)
    engram.offsets = engram.primes.cumsum(-1) - engram.primes
    engram.multipliers = torch.ones((2, 4), dtype=torch.int64)
    engram.read_dequantized_rows = lambda layer, rows: torch.zeros((rows.numel(), 256), dtype=torch.bfloat16)

    engram.hash_ids([1, 2, 3], start_pos=0, request_id="req1")
    assert engram.history["req1"].tolist() == [1, 2, 3]
    engram.lookup([4, 5, 6, 7, 8, 9], 6, start_pos=3, request_id="req1", commit=False)
    assert engram.history["req1"].tolist() == [1, 2, 3]
    engram.hash_ids([4, 5], start_pos=3, request_id="req1")
    assert engram.history["req1"].tolist() == [1, 2, 3, 4, 5]


def test_run_speculative_decode_subwaves_and_multichunk_prefill_over_8192():
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pypto_serving.config.types import DecodeBatch, PrefillBatch
    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner, RequestState

    # 1) Verify speculative decode with 3 requests on DP 0 splits into 2 verify subwaves (2+1) and updates Engram/draft_cache.
    runner = object.__new__(A3ModelRunner)
    runner.dp_size = 4
    runner.tp_size = 4
    runner.ep_size = 16
    runner.request_slots = 4
    runner.context_capacity = 2048
    runner.decode_capacity = 80
    runner.prefill_capacity = 8192
    runner.c2a_table_pages = 8
    runner.c1a_table_pages = 16
    runner.vocab_size = 16
    runner.speculative = True
    runner.has_draft_cache = True
    runner._prefill_tap_rows = 4 * 128
    runner._decode_tap_slots = 4
    runner._decode_tap_rows = 4 * 8
    runner._lock = threading.RLock()
    runner._requests = {
        "r0": RequestState("r0", dp=0, state_slot=0, prompt_len=64, committed=64),
        "r1": RequestState("r1", dp=0, state_slot=1, prompt_len=64, committed=64),
        "r2": RequestState("r2", dp=0, state_slot=2, prompt_len=64, committed=64),
    }
    runner._free_slots = [[3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]
    runner._in_flight_prefill = None
    runner._in_flight_decode = {}
    runner.extension = None
    runner.run_config = None
    runner.programs = {"decode": SimpleNamespace(compiled="decode_prog"), "prefill": SimpleNamespace(compiled="prefill_prog")}
    runner._decode_host_slots = [runner._alloc_decode_host_slot()]
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(3)]
    runner._prefill_replay_slot = 2
    runner._decode_bound_args = [(0,)]
    runner._prefill_bound_args = [(0,), (1,), (2,)]
    runner._decode_target_hidden_shards = ["dec_tap"] * 16
    runner._prefill_target_hidden_shards = ["pre_tap"] * 16
    runner.weights = SimpleNamespace(lookup_rows=lambda ids: torch.ones((ids.numel(), 5120), dtype=torch.bfloat16))

    engram_commits = []
    runner.engram = SimpleNamespace(
        lookup=lambda toks, cap, start_pos=0, request_id=0, commit=True: torch.zeros((2, cap, 6144), dtype=torch.bfloat16),
        hash_ids=lambda toks, start_pos=0, request_id=0: (engram_commits.append((request_id, start_pos, list(toks))), torch.zeros((2, len(toks), 24), dtype=torch.int64))[1],
        prepare_wave=lambda hashes, cap: {"engram_inverse": torch.ones(1, dtype=torch.int32)},
        release=Mock(),
    )

    published_ctx = []
    propose_waves = []

    def fake_propose(wave_map):
        propose_waves.append(dict(wave_map))
        return {rid: [1, 2, 3, 4, 5] for _dp, (rid, _s, _a, _p) in wave_map.items()}

    def fake_publish_wave(wave_map, shards, window_rows=128):
        for dp, (slot, offset, positions) in wave_map.items():
            published_ctx.append((dp, slot, offset, list(positions), window_rows))

    runner.dspark = SimpleNamespace(
        propose_wave=fake_propose,
        publish_context=lambda dp, slot, shards, offset, positions, window_rows=128: published_ctx.append(
            (dp, slot, offset, list(positions), window_rows)
        ),
        publish_context_wave=fake_publish_wave,
    )

    verify_calls = []

    class FakeHandle:
        def result(self):
            return None

    def fake_submit(prog, slot_id, *, config):
        if prog == "decode_prog":
            verify_calls.append(int(runner._decode_host_slots[0]["attention_num_tokens"][0].item()))
            # Subwave 0 (12 rows: r0 matches 2 drafts -> [1,2,9], r1 matches 0 -> [8]); Subwave 1 (6 rows: r2 matches all 5 -> [1,2,3,4,5,7]).
            if len(verify_calls) == 1:
                runner._decode_host_slots[0]["sampled_ids"][0, 0:6, 0] = torch.tensor([1, 2, 9, 4, 5, 6], dtype=torch.int32)
                runner._decode_host_slots[0]["sampled_ids"][0, 6:12, 0] = torch.tensor([8, 2, 3, 4, 5, 6], dtype=torch.int32)
            else:
                runner._decode_host_slots[0]["sampled_ids"][0, 0:6, 0] = torch.tensor([1, 2, 3, 4, 5, 7], dtype=torch.int32)
        return FakeHandle()

    runner.worker = SimpleNamespace(submit=fake_submit)
    tables = {"window": (0, 1, 2), "c2a": (0, 1), "c1a": (0, 1, 2)}
    batch = DecodeBatch(
        request_ids=["r0", "r1", "r2"],
        token_ids=torch.tensor([[10], [11], [12]]),
        hidden_states=None,
        seq_lens=torch.tensor([65, 65, 65]),
        block_ids_by_group=[tables, tables, tables],
        cache_partitions=[0, 0, 0],
    )
    res = runner.run_speculative_decode(batch)
    assert len(propose_waves) == 3
    assert verify_calls == [12, 6]
    assert res.accepted_token_ids == [[1, 2, 9], [8], [1, 2, 3, 4, 5, 7]]
    assert res.num_draft_tokens == [5, 5, 5]
    assert runner._requests["r0"].committed == 67
    assert runner._requests["r1"].committed == 65
    assert runner._requests["r2"].committed == 70
    assert engram_commits == [
        ("r0", 64, [10, 1, 2]),
        ("r1", 64, [11]),
        ("r2", 64, [12, 1, 2, 3, 4, 5]),
    ]
    assert published_ctx == [
        (0, 0, 0, [64, 65, 66], 8),
        (0, 1, 8, [64], 8),
        (0, 2, 0, [64, 65, 66, 67, 68, 69], 8),
    ]

    # 2) Verify >8192 multi-chunk prefill (e.g. 9000 tokens across 2 chunks) and tail tap publication.
    published_ctx.clear()
    runner.c1a_table_pages = 80
    runner.c2a_table_pages = 40
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(3)]
    runner._prefill_replay_slot = 2
    long_tables = {
        "window": tuple(range(66)),
        "c2a": tuple(range(40)),
        "c1a": tuple(range(80)),
    }
    chunk1 = PrefillBatch(
        request_ids=["long_req"],
        token_ids=torch.ones(8192, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[8192],
        chunk_starts=[0],
        chunk_lens=[8192],
        chunk_offsets=[0],
        prompt_lens=[9000],
        block_ids=[],
        block_ids_by_group=[long_tables],
        cache_partitions=[1],
    )
    chunk2 = PrefillBatch(
        request_ids=["long_req"],
        token_ids=torch.ones(808, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[9000],
        chunk_starts=[8192],
        chunk_lens=[808],
        chunk_offsets=[0],
        prompt_lens=[9000],
        block_ids=[],
        block_ids_by_group=[long_tables],
        cache_partitions=[1],
        allow_device_greedy_sampling=True,
    )
    r_c1 = runner.run_prefill_in_slot(chunk1, buffer_slot=0)
    assert r_c1.sampled_token_ids is None
    assert runner._requests["long_req"].committed == 8192
    r_c2 = runner.run_prefill_in_slot(chunk2, buffer_slot=1)
    assert r_c2.sampled_token_ids.tolist() == [0]
    assert runner._requests["long_req"].committed == 9000
    # Chunk 1 published tail [8064..8191] (128 rows); chunk 2 published tail [8872..8999] (128 rows).
    assert published_ctx[0] == (1, 0, 0, list(range(8064, 8192)), 128)
    assert published_ctx[1] == (1, 0, 0, list(range(8872, 9000)), 128)

    # 3) Verify standalone prefix hit replay (>8192 prefix = 8448 tokens) reconstructs draft_cache & commits suffix.
    published_ctx.clear()
    suffix_batch = PrefillBatch(
        request_ids=["prefix_req"],
        token_ids=torch.ones(100, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[8548],
        chunk_starts=[8448],
        chunk_lens=[100],
        chunk_offsets=[0],
        prompt_lens=[8548],
        block_ids=[],
        block_ids_by_group=[long_tables],
        cache_partitions=[2],
        prefix_token_ids={"prefix_req": [5] * 8448},
        allow_device_greedy_sampling=True,
    )
    r_pref = runner.run_prefill_in_slot(suffix_batch, buffer_slot=0)
    assert r_pref.sampled_token_ids.tolist() == [0]
    assert runner._requests["prefix_req"].committed == 8548
    # Two replayed prefix chunks (0..8191, 8192..8447) + suffix chunk (8448..8547) all published tail taps.
    assert [entry[3][0] for entry in published_ctx] == [8064, 8320, 8448]
    assert [len(entry[3]) for entry in published_ctx] == [128, 128, 100]


def _make_lightweight_prefill_runner(*, has_draft_cache: bool = True, prefill_capacity: int = 256):
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        A3ModelRunner,
        PREFILL_HOST_SLOTS,
        PREFILL_REPLAY_SLOT,
    )

    runner = object.__new__(A3ModelRunner)
    runner.dp_size = 2
    runner.tp_size = 2
    runner.ep_size = 4
    runner.request_slots = 4
    runner.context_capacity = 2048
    runner.decode_capacity = 16
    runner.prefill_capacity = prefill_capacity
    runner.c2a_table_pages = 8
    runner.c1a_table_pages = 16
    runner.vocab_size = 16
    runner.speculative = False
    runner.has_draft_cache = has_draft_cache
    runner._prefill_tap_rows = 4 * 128
    runner._lock = threading.RLock()
    runner._requests = {}
    runner._free_slots = [list(range(4)) for _ in range(2)]
    runner._in_flight_prefill = None
    runner._in_flight_decode = {}
    runner.extension = None
    runner.run_config = None
    runner.programs = {"prefill": SimpleNamespace(compiled="prefill_prog")}
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(PREFILL_HOST_SLOTS)]
    runner._prefill_replay_slot = PREFILL_REPLAY_SLOT
    runner._prefill_bound_args = [(slot,) for slot in range(PREFILL_HOST_SLOTS)]
    runner._prefill_target_hidden_shards = ["pre_tap"] * 4
    runner.weights = SimpleNamespace(
        lookup_rows=lambda ids: ids.to(torch.bfloat16).unsqueeze(-1).expand(-1, 5120).contiguous()
    )
    runner.engram = SimpleNamespace(
        hash_ids=lambda toks, start_pos=0, request_id=0: torch.zeros((2, len(toks), 24), dtype=torch.int64),
        prepare_wave=lambda hashes, cap: {"engram_inverse": torch.ones(1, dtype=torch.int32)},
        release=Mock(),
    )
    return runner


def test_async_two_chunk_prefill_waits_for_reclaim_commit_and_dspark_tap():
    import threading
    from types import SimpleNamespace
    import pytest
    from pypto_serving.config.types import PrefillBatch

    runner = _make_lightweight_prefill_runner(has_draft_cache=True, prefill_capacity=256)
    events: list[str] = []
    shared_hidden = {"owner": None}
    handle_done_event = threading.Event()
    tap_entered = threading.Event()
    allow_tap_finish = threading.Event()
    chunk1_submitted = threading.Event()
    dispatch_errors: list[BaseException] = []
    pending_holder: dict[str, object] = {}

    class ImmediateHandle:
        def __init__(self, tag: str):
            self.tag = tag

        def result(self):
            events.append(f"{self.tag}_handle_done")
            if self.tag == "chunk0":
                handle_done_event.set()
            return None

    submit_idx = {"n": 0}

    def fake_submit(prog, slot_id, *, config):
        idx = submit_idx["n"]
        submit_idx["n"] += 1
        tag = f"chunk{idx}"
        events.append(f"{tag}_submit_slot{slot_id}")
        shared_hidden["owner"] = tag
        if tag == "chunk1":
            chunk1_submitted.set()
        return ImmediateHandle(tag)

    def delayed_publish_wave(wave_map, shards, window_rows=128):
        if shared_hidden["owner"] == "chunk0":
            tap_entered.set()
            assert allow_tap_finish.wait(timeout=5.0)
        assert shared_hidden["owner"] in ("chunk0", "chunk1")
        events.append(f"{shared_hidden['owner']}_tap_read")

    runner.worker = SimpleNamespace(submit=fake_submit)
    runner.dspark = SimpleNamespace(publish_context_wave=delayed_publish_wave)
    runner.extension = SimpleNamespace(
        restore_prefix=lambda *a, **kw: False,
        publish=lambda batch: events.append(f"ext_publish_{batch.chunk_starts[0]}"),
    )

    tables = {"window": tuple(range(8)), "c2a": tuple(range(8)), "c1a": tuple(range(16))}
    chunk0 = PrefillBatch(
        request_ids=["long_req"],
        token_ids=torch.full((256,), 3, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[256],
        chunk_starts=[0],
        chunk_lens=[256],
        chunk_offsets=[0],
        prompt_lens=[320],
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[0],
    )
    chunk1 = PrefillBatch(
        request_ids=["long_req"],
        token_ids=torch.full((64,), 4, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[320],
        chunk_starts=[256],
        chunk_lens=[64],
        chunk_offsets=[0],
        prompt_lens=[320],
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )

    prep0 = runner.prepare_prefill(chunk0, buffer_slot=0)
    pending0 = runner.dispatch_prepared_prefill(chunk0, prep0)
    prep1 = runner.prepare_prefill(chunk1, buffer_slot=1)

    reclaim_thread = threading.Thread(target=runner.reclaim_prepared_prefill, args=(pending0,))
    reclaim_thread.start()

    # Wait until chunk0 forward handle already finished, while reclaim is still paused inside DSpark tap read.
    assert handle_done_event.wait(timeout=5.0)
    assert tap_entered.wait(timeout=5.0)
    assert runner._requests["long_req"].committed == 0

    def dispatch_chunk1():
        try:
            pending_holder["p1"] = runner.dispatch_prepared_prefill(chunk1, prep1)
        except BaseException as exc:  # pragma: no cover - surfaced in assertion below
            dispatch_errors.append(exc)

    dispatch_thread = threading.Thread(target=dispatch_chunk1)
    dispatch_thread.start()

    # Chunk 1 must remain blocked until chunk 0 finishes reading shared taps, committing position, and publishing.
    assert not chunk1_submitted.wait(timeout=0.05)

    allow_tap_finish.set()
    reclaim_thread.join(timeout=5.0)
    dispatch_thread.join(timeout=5.0)
    assert not reclaim_thread.is_alive()
    assert not dispatch_thread.is_alive()
    assert not dispatch_errors

    assert events == [
        "chunk0_submit_slot0",
        "chunk0_handle_done",
        "chunk0_tap_read",
        "ext_publish_0",
        "chunk1_submit_slot1",
    ]
    res1 = runner.reclaim_prepared_prefill(pending_holder["p1"])
    assert res1.sampled_token_ids.tolist() == [0]
    assert runner._requests["long_req"].committed == 320

    # Verify reclaim errors never deadlock waiting dispatchers and are propagated cleanly.
    def failing_publish_wave(wave_map, shards, window_rows=128):
        raise RuntimeError("dspark tap failure")

    runner.dspark = SimpleNamespace(publish_context_wave=failing_publish_wave)
    err_batch = PrefillBatch(
        request_ids=["err_req"],
        token_ids=torch.full((16,), 5, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[16],
        chunk_starts=[0],
        chunk_lens=[16],
        chunk_offsets=[0],
        prompt_lens=[32],
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[1],
    )
    err_prep = runner.prepare_prefill(err_batch, buffer_slot=0)
    err_pending = runner.dispatch_prepared_prefill(err_batch, err_prep)

    def reclaim_expect_fail():
        with pytest.raises(RuntimeError, match="dspark tap failure"):
            runner.reclaim_prepared_prefill(err_pending)

    t_err = threading.Thread(target=reclaim_expect_fail)
    t_err.start()
    with pytest.raises(RuntimeError, match="dspark tap failure"):
        err_pending.wait_for_scratch()
    t_err.join(timeout=5.0)
    assert not t_err.is_alive()


def test_prefix_replay_uses_dedicated_slot_without_clobbering_prepared_peer_slot():
    from types import SimpleNamespace
    import pytest
    from pypto_serving.config.types import PrefillBatch
    from pypto_serving.model.deepseek_v41_a3.npu_runner import PREFILL_REPLAY_SLOT

    runner = _make_lightweight_prefill_runner(has_draft_cache=True, prefill_capacity=128)
    submitted_slots: list[int] = []
    published_ctx: list[tuple[int, int, int, list[int], int]] = []

    class ImmediateHandle:
        def result(self):
            return None

    def fake_submit(prog, slot_id, *, config):
        submitted_slots.append(slot_id)
        return ImmediateHandle()

    def fake_publish_wave(wave_map, shards, window_rows=128):
        for dp, (slot, offset, positions) in wave_map.items():
            published_ctx.append((dp, slot, offset, list(positions), window_rows))

    runner.worker = SimpleNamespace(submit=fake_submit)
    runner.dspark = SimpleNamespace(publish_context_wave=fake_publish_wave)
    runner.extension = SimpleNamespace(
        restore_prefix=lambda *a, **kw: False,
        publish=lambda batch: None,
    )

    tables_a = {"window": (0, 1, 2, 3), "c2a": (0, 1), "c1a": (0, 1, 2, 3)}
    tables_b = {"window": (4, 5, 6, 7), "c2a": (4, 5), "c1a": (8, 9, 10, 11)}
    batch_a = PrefillBatch(
        request_ids=["req_a"],
        token_ids=torch.full((16,), 11, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[144],
        chunk_starts=[128],
        chunk_lens=[16],
        chunk_offsets=[0],
        prompt_lens=[144],
        block_ids=[],
        block_ids_by_group=[tables_a],
        cache_partitions=[0],
        prefix_token_ids={"req_a": [7] * 128},
        allow_device_greedy_sampling=True,
    )
    batch_b = PrefillBatch(
        request_ids=["req_b"],
        token_ids=torch.arange(20, 44, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[24],
        chunk_starts=[0],
        chunk_lens=[24],
        chunk_offsets=[0],
        prompt_lens=[24],
        block_ids=[],
        block_ids_by_group=[tables_b],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )

    # Simulate 2-slot async pipeline: prepare batch_a into slot 0 and batch_b into peer slot 1
    # BEFORE batch_a is dispatched and triggers prefix replay.
    prep_a = runner.prepare_prefill(batch_a, buffer_slot=0)
    prep_b = runner.prepare_prefill(batch_b, buffer_slot=1)

    tracked_keys = (
        "embedding",
        "position_ids",
        "window_slots",
        "window_indices",
        "c2a_compressed_slots",
        "c1a_compressed_slots",
        "c2a_index_block_table",
        "c1a_index_block_table",
        "counts",
    )
    slot1_snapshot = {k: runner._prefill_host_slots[1][k].clone() for k in tracked_keys}

    pending_a = runner.dispatch_prepared_prefill(batch_a, prep_a)
    assert submitted_slots == [PREFILL_REPLAY_SLOT, 0]

    # Peer slot 1 prepared for batch_b must remain completely untouched after replay.
    for key in tracked_keys:
        assert torch.equal(runner._prefill_host_slots[1][key], slot1_snapshot[key]), (
            f"Replay clobbered prepared peer slot 1 tensor {key!r}"
        )

    res_a = runner.reclaim_prepared_prefill(pending_a)
    assert res_a.sampled_token_ids.tolist() == [0]
    assert runner._requests["req_a"].committed == 144

    pending_b = runner.dispatch_prepared_prefill(batch_b, prep_b)
    res_b = runner.reclaim_prepared_prefill(pending_b)
    assert submitted_slots == [PREFILL_REPLAY_SLOT, 0, 1]
    assert res_b.sampled_token_ids.tolist() == [0]
    assert runner._requests["req_b"].committed == 24

    # Guard against accidentally targeting either ping-pong slot for replay.
    with pytest.raises(ValueError, match="dedicated host slot"):
        runner._replay_prefix_chunks("req_a", 0, (7,) * 16, tables_a, replay_slot=1)

