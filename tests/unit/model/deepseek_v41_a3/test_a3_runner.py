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
from pypto_serving.model.deepseek_v41_a3.engram import HostEngram, _EngramShardStream
from pypto_serving.model.deepseek_v41_a3.lib_loader import resolve_w8a8_dir
from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor
from pypto_serving.model.deepseek_v41_a3.npu_runner import (
    _compressed_slots,
    _prefill_window_indices,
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
    max_batch_size: int = 4,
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


@pytest.mark.parametrize("capacity", [32, 64])
def test_pd_prefill_options_require_aligned_k5(caplog, capacity):
    from dataclasses import replace
    from pypto_serving.model.deepseek_v41_a3.cache_offload import history_regions
    from pypto_serving.pd.adapter import select_adapter
    from pypto_serving.serving.engine.async_engine import EngineConfig

    options = _options(pd_role="prefill", max_batch_size=capacity // 4, max_num_batched_tokens=8192,
                       long_prefill_token_threshold=8192, enable_prefix_caching=True)
    options = replace(options, runtime=replace(options.runtime, num_speculative_tokens=5))
    cfg = configure(options)
    assert cfg.runtime.max_batch_size == capacity
    engine = EngineConfig(runtime_config=cfg.runtime, executor_kwargs=cfg.executor_kwargs,
                          max_num_running_reqs=capacity)
    settings = select_adapter(cfg.executor_cls).prefill_options
    with caplog.at_level("INFO"):
        assert settings(engine) == (dict(binding_limit=16, prefer_hbm=True, short_turns=True), {})
    assert "binding_limit=16 prefer_hbm=True short_turns=True" in caplog.text
    groups = {g.name: g for g in cfg.runtime.kv_cache_groups}
    assert groups["window"].max_blocks_per_seq == 5
    assert groups["window"].max_requests_per_partition == capacity // 4
    layout = A3CacheLayout.from_groups(groups, request_slots=capacity // 4, compact_history=True)
    regions = history_regions(layout)
    assert {name: len(spans) for name, spans in regions.items()} == {"c2a": 4, "c1a": 4}
    for c2a, c1a in zip(regions["c2a"], regions["c1a"], strict=True):
        assert c1a == (c2a[0], 1, layout.c1a_pages, c2a[3], 3 * layout.history_pages * c2a[3])
    floor = groups["c2a"].max_blocks_per_seq
    fitted = layout.fit_history(layout.allocation_bytes() - 1, floor)
    assert fitted.c2a_usable_blocks == layout.c2a_usable_blocks - 1
    assert fitted.c1a_usable_blocks == 2 * fitted.c2a_usable_blocks
    with pytest.raises(RuntimeError, match="maximum-length"):
        layout.fit_history(0, floor)
    assert not settings(replace(engine, max_num_running_reqs=8))[0]
    assert not settings(replace(engine, runtime_config=replace(cfg.runtime, max_prefill_tokens_per_request=4096)))[0]
    ddr = configure(replace(options, runtime=replace(options.runtime, kv_offload_bytes=1 << 30)))
    assert ddr.runtime.kv_cache_groups == cfg.runtime.kv_cache_groups
    enabled = replace(engine, runtime_config=ddr.runtime)
    policy, worker = settings(enabled)
    assert "binding_limit" not in policy and policy["short_turns"] and callable(policy["tiered_score"])
    assert not worker
    for opt in (replace(engine, enable_dplb=True), replace(engine, enable_prefix_cache=False),
                replace(enabled, enable_dplb=True),
                replace(enabled, executor_kwargs=dict(cfg.executor_kwargs, tp_size=2)),
                replace(engine, runtime_config=replace(cfg.runtime, num_speculative_tokens=0)),
                replace(engine, runtime_config=replace(cfg.runtime, speculative_prefix_cache_replay_tokens=0))):
        assert settings(opt) == ({}, {})


@pytest.mark.parametrize("tp, slots, width", [(1, 32, 5), (2, 64, 12)])
def test_pd_decode_residency_and_rotation(tp, slots, width):
    from dataclasses import replace
    from pypto_serving.serving.engine.async_engine import EngineConfig, ReplicaEngineCore
    from pypto_serving.pd.adapter import select_adapter

    opt = _options(pd_role="decode", tp=tp, dp=16 // tp, max_batch_size=slots, max_num_batched_tokens=256 * tp,
                   max_seq_len=16384, enable_prefix_caching=True)
    opt = replace(opt, engram_storage="device", runtime=replace(opt.runtime, num_speculative_tokens=5))
    cfg = configure(opt)
    assert cfg.runtime.max_batch_size == 512
    assert cfg.runtime.max_num_batched_tokens == 4096
    assert configure(replace(opt, max_requests_explicit=False)).runtime.max_batch_size == 256 // tp
    for invalid in (replace(opt, engram_storage="host"), replace(opt, pd_role=None),
                    replace(opt, runtime=replace(opt.runtime, max_batch_size=slots + 1))):
        with pytest.raises(ValueError, match="--max-num-seqs.*per DP partition"):
            configure(invalid)
    engine = EngineConfig(runtime_config=cfg.runtime, executor_cls=cfg.executor_cls, executor_kwargs=cfg.executor_kwargs,
                          max_num_running_reqs=512, max_num_scheduled_tokens=4096, async_scheduling=True)
    core = ReplicaEngineCore(engine, tokenizer=None)
    cache, sched = core.kv_cache_manager, core.scheduler
    cache.init_groups(cfg.runtime.kv_cache_groups, max_batch_size=512)
    assert select_adapter(cfg.executor_cls).decode_score(cache, {}, engine) is not None
    assert sched.config.max_decode_requests_per_partition == width
    assert cfg.supports_async_scheduling
    window, c2a, c1a = cfg.runtime.kv_cache_groups
    assert window.num_blocks == 3 * slots
    assert c1a.num_blocks == 2 * c2a.num_blocks == 2 * tp * (16384 // 128)
    for i in range(slots + 1):
        rid = str(i)
        cache.reserve_group_cache(rid, rid, 512, prompt_token_count=128, partition=i // slots)
        cache.authorize_group_cache_write(rid)
        cache.commit_group_cache(rid)
        sched.admit_prefilled(reservation_id=rid, request_id=rid, prompt_token_ids=[i] * 128,
                              first_token=1, max_new_tokens=256)
    pending = []
    for step in range(slots):
        out = sched.schedule()
        assert not out.rejected_requests and not out.preempted_requests
        ids = [int(s.request.request_id) for s in out.scheduled_requests]
        assert [i for i in ids if i < slots] == [(step * width + j) % slots for j in range(width)]
        assert ids.count(slots) == 1
        sched.advance_after_schedule(out)
        pending.append(out)
        if len(pending) == 2:
            old = pending.pop(0)
            sched.update_from_output(old, {s.request.request_id: [2, 3] for s in old.scheduled_requests})
    sched.update_from_output(out, {s.request.request_id: [2, 3] for s in out.scheduled_requests})
    assert all(len(sched.requests[str(i)].output_token_ids) == 1 + 2 * width for i in range(slots))
    sched.hold_request("0")
    sched.abort_request("1")
    next_batch = sched.schedule()
    assert {s.request.request_id for s in next_batch.scheduled_requests} == {str(i) for i in range(2, width + 2)} | {str(slots)}
    sched.advance_after_schedule(next_batch)
    sched.update_from_output(next_batch, {s.request.request_id: [4] for s in next_batch.scheduled_requests})
    for i in range(slots + 1):
        sched.abort_request(str(i))
        cache.retire_group_cache_reservation(str(i))
    assert not sched.has_work()
    assert all(b.ref_cnt == 0 for pool in cache._group_pools.values() for b in pool.blocks)


@pytest.mark.parametrize("length,pages", [(128, 1), (129, 2), (8192, 3), (1048576, 3)])
def test_tp2_decode_window_is_independent_of_batch_budget(length, pages):
    from dataclasses import replace

    for budget in (512, 4096, 8192):
        opt = _options(pd_role="decode", tp=2, dp=8, max_batch_size=64, max_seq_len=length,
                       max_num_batched_tokens=budget, long_prefill_token_threshold=budget)
        runtime = replace(opt.runtime, num_speculative_tokens=5)
        cfg = configure(replace(opt, engram_storage="device", runtime=runtime))
        window, c2a, c1a = cfg.runtime.kv_cache_groups
        assert window.max_blocks_per_seq == pages
        assert window.num_blocks == 64 * pages
        assert c2a.num_blocks == 4 * c2a.max_blocks_per_seq
        assert c1a.num_blocks == 4 * c1a.max_blocks_per_seq


def test_select_model_a3_raises_default_token_budget():
    selected = select_model("deepseek_v41", None, None, platform="a2a3")
    assert selected.default_token_budget == 4096
    assert selected.default_max_requests == 16


@pytest.mark.parametrize("pd_role", [None, "prefill"])
@pytest.mark.parametrize(("dp", "placeholder"), [(4, 4), (8, 4), (16, 1)])
def test_default_request_slots_ignore_runtime_placeholder(pd_role, dp, placeholder):
    from dataclasses import replace

    opts = _options(pd_role=pd_role, tp=16 // dp, dp=dp, max_batch_size=placeholder)
    runtime = configure(replace(opts, max_requests_explicit=False)).runtime
    assert runtime.max_batch_size == 16
    assert {g.max_requests_per_partition for g in runtime.kv_cache_groups} == {16 // dp}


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
    assert groups["window"].max_blocks_per_seq == (3 if pd_role == "decode" else 66)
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
    cfg = configure(_options(tp=tp, dp=dp, max_batch_size=1))
    assert cfg.runtime.max_batch_size == dp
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


@pytest.mark.parametrize("tail", [1, 257, 8192])
def test_shared_window_preserves_causal_reads_across_chunks(tail):
    from pypto_serving.model.deepseek_v41_a3.npu_runner import RequestState, _bind_window_edges, _chunk_window

    ring = (12, 5, 10, 1, 7)
    state = RequestState("r", 0, 2, 16384 + tail)
    previous = None
    for start, count in ((0, 8192), (8192, 8192), (16384, tail)):
        table = _chunk_window(ring, start, count, state.prompt_len, 56)
        writes, reads = _prefill_window_indices(range(start, start + count), [count], [table])
        bufs = {"window_slots": writes[None, None], "window_indices": reads[None, None]}
        _bind_window_edges(bufs, slice(None), 0, state, start, count, 40)
        assert writes.unique().numel() == count
        if previous is not None:
            assert not torch.isin(writes, previous).any()
            assert torch.equal(reads, torch.cat([previous[-127:], writes]).unfold(0, 128, 1))
        previous = writes[-128:]
    page, offset = divmod(state.prompt_len - 1, 128)
    assert state.window_tail is None and writes[-1] == ring[page % len(ring)] * 128 + offset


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


def test_device_engram_window_stream_shards_rows_and_zero_pads(tmp_path):
    path = tmp_path / "engram.bin"
    path.write_bytes(bytes(range(32)))
    stream = _EngramShardStream(
        (
            (path, 0, (5, 2), torch.int8),
            (path, 10, (5, 2), torch.int8),
        ),
        rank=1,
        shard_rows=3,
        row_bytes=2,
    )
    try:
        assert stream.read() == bytes((6, 7, 8, 9, 0, 0, 16, 17, 18, 19, 0, 0))
        assert stream.tell() == 12
    finally:
        stream.close()

    scale_path = tmp_path / "engram.scale"
    scale_path.write_bytes(bytes(range(96)))
    scale_stream = _EngramShardStream(
        (
            (scale_path, 0, (5, 2), torch.float32),
            (scale_path, 40, (5, 2), torch.float32),
        ),
        rank=1,
        shard_rows=3,
        row_bytes=8,
    )
    try:
        assert scale_stream.read() == (
            bytes(range(24, 40)) + bytes(8) + bytes(range(64, 80)) + bytes(8)
        )
    finally:
        scale_stream.close()


def test_device_engram_window_sources_keep_scale_element_shape_and_byte_stride(tmp_path):
    from pypto_serving.model.deepseek_v41_a3.engram import EngramWindowSources
    from pypto_serving.model.deepseek_v41_a3.weights import ENGRAM_SHARD_ROWS

    class E8M0Checkpoint:
        def tensor_span(self, name):
            rows = 384016682 if ".14." in name else 384006168
            if name.endswith(".weight"):
                return tmp_path / "weight", 0, (rows, 256), torch.int8
            return tmp_path / "scale", 0, (rows, 8), torch.uint8

    sources = EngramWindowSources(
        E8M0Checkpoint(), ranks=16, compiled_rows=ENGRAM_SHARD_ROWS * 16,
    )
    assert sources._bindings["engram_payload"][1] == 256
    assert sources._bindings["engram_scales"][1] == 8
    assert sources.domain_buffer_specs()[0].shape == (2 * ENGRAM_SHARD_ROWS, 8)

    class Float32ScaleCheckpoint:
        def tensor_span(self, name):
            rows = 384016682 if ".14." in name else 384006168
            if name.endswith(".weight"):
                return tmp_path / "weight", 0, (rows, 256), torch.int8
            return tmp_path / "scale", 0, (rows, 8), torch.float32

    with pytest.raises(ValueError, match="unsupported A3 Engram checkpoint layout"):
        EngramWindowSources(
            Float32ScaleCheckpoint(), ranks=16, compiled_rows=ENGRAM_SHARD_ROWS * 16,
        )


def test_host_engram_hash_batch_single_token_fast_path_matches_compute_hashes():
    from array import array

    engram = object.__new__(HostEngram)
    engram.config = V41_A3_DEFAULTS
    engram._engram_ops = None
    engram.token_map = torch.arange(64, dtype=torch.int64)
    engram.pad_id = 0
    engram._history_storage = {
        "req_a": array("q", [10, 20, 30]),
        "req_b": array("q", [5]),
    }
    engram.history = {}
    engram.primes = torch.arange(101, 101 + 48, dtype=torch.int64).reshape(2, 24)
    engram.offsets = engram.primes.cumsum(-1) - engram.primes
    engram.multipliers = torch.tensor([[3, 5, 7, 11], [13, 17, 19, 23]], dtype=torch.int64)

    expected_a = engram._compute_hashes([40], start_pos=3, request_id="req_a", commit=False)
    expected_b = engram._compute_hashes([41], start_pos=1, request_id="req_b", commit=False)
    batched = engram.hash_batch([(40,), (41,)], [3, 1], ["req_a", "req_b"], commit=False)
    torch.testing.assert_close(batched[:, 0:1, :], expected_a)
    torch.testing.assert_close(batched[:, 1:2, :], expected_b)


def test_host_engram_lookup_batch_reads_each_layer_once_and_matches_single_rows():
    engram = object.__new__(HostEngram)
    engram.config = V41_A3_DEFAULTS
    engram._engram_ops = None
    engram.token_map = torch.arange(64, dtype=torch.int64)
    engram.pad_id = 0
    engram.history = {"a": torch.arange(8, dtype=torch.int64)}
    engram.primes = torch.full((2, 24), 97, dtype=torch.int64)
    engram.offsets = engram.primes.cumsum(-1) - engram.primes
    engram.multipliers = torch.ones((2, 4), dtype=torch.int64)
    reads = []

    def read_rows(layer, row_ids):
        reads.append((layer, row_ids.clone()))
        return (row_ids[:, None] + layer * 100).expand(-1, 256).to(torch.bfloat16)

    engram.read_dequantized_rows = read_rows
    batched = engram.lookup_batch(
        ((9, 10), (11,)),
        (2, 0),
        ("a", "b"),
    )
    assert [layer for layer, _rows in reads] == [1, 14]
    reads.clear()
    engram.history["c"] = torch.arange(2, dtype=torch.int64)
    expected = torch.cat((
        engram.lookup((9, 10), 2, start_pos=2, request_id="c"),
        engram.lookup((11,), 1, start_pos=0, request_id="d"),
    ), dim=1)
    assert batched.shape == (2, 3, 24 * 256)
    torch.testing.assert_close(batched, expected)
    assert [layer for layer, _rows in reads] == [1, 14, 1, 14]
    assert engram.history["a"].tolist() == [0, 1, 9, 10]
    assert engram.history["b"].tolist() == [11]


def test_host_engram_short_history_window_matches_full_prefix_hashing():
    def make_engram():
        engram = object.__new__(HostEngram)
        engram.config = V41_A3_DEFAULTS
        engram._engram_ops = None
        engram.token_map = torch.arange(512, dtype=torch.int64)
        engram.pad_id = 0
        engram.primes = torch.full((2, 24), 97, dtype=torch.int64)
        engram.offsets = engram.primes.cumsum(-1) - engram.primes
        engram.multipliers = torch.ones((2, 4), dtype=torch.int64)
        return engram

    fast = make_engram()
    fast._history_storage = {"req": list(range(256))}
    fast.history = {}
    reference = make_engram()
    reference.history = {"req": torch.arange(256, dtype=torch.int64)}

    for start, tokens in ((256, (9,)), (257, (10,)), (258, (11, 12, 13))):
        fast_hash = fast._compute_hashes(tokens, start, request_id="req")
        reference_hash = reference._compute_hashes(tokens, start, request_id="req")
        torch.testing.assert_close(fast_hash, reference_hash)
    assert fast._history_storage["req"][-4:] == [9, 10, 11, 12, 13][-4:]


def test_host_engram_lookup_batch_deduplicates_repeated_rows():
    engram = object.__new__(HostEngram)
    engram.config = V41_A3_DEFAULTS
    engram._engram_ops = None
    engram.token_map = torch.arange(64, dtype=torch.int64)
    engram.pad_id = 0
    engram.history = {}
    engram.primes = torch.full((2, 24), 97, dtype=torch.int64)
    engram.offsets = engram.primes.cumsum(-1) - engram.primes
    engram.multipliers = torch.ones((2, 4), dtype=torch.int64)
    reads = []

    def read_rows(layer, row_ids):
        reads.append(row_ids.numel())
        return torch.zeros((row_ids.numel(), 256), dtype=torch.bfloat16)

    engram.read_dequantized_rows = read_rows
    result = engram.lookup_batch(((9,), (9,)), (0, 0), ("a", "b"))
    assert result.shape == (2, 2, 24 * 256)
    assert reads == [24, 24]


def test_host_engram_commit_tokens_does_not_rehash_accepted_tokens():
    engram = object.__new__(HostEngram)
    engram.config = V41_A3_DEFAULTS
    engram.token_map = torch.arange(64, dtype=torch.int64)
    engram._history_storage = {"req": [1, 2, 3]}
    engram.history = {}

    def fail_rehash(*_args, **_kwargs):
        raise AssertionError("rehash")

    engram._compute_hashes = fail_rehash
    engram.commit_tokens((4, 5), start_pos=3, request_id="req")
    assert list(engram._history_storage["req"]) == [1, 2, 3, 4, 5]


def test_host_engram_long_prompt_is_private_validated_and_rewindable():
    engram = object.__new__(HostEngram)
    engram.token_map = torch.arange(257, dtype=torch.int64) % 17
    engram._history_storage = {}
    prompt = tuple(range(257))
    engram.commit_tokens(prompt, request_id="a")
    engram.commit_tokens(prompt, request_id="b")
    for bad in (-1, 257, 2.5):
        with pytest.raises(ValueError):
            engram.commit_tokens((*prompt[:-1], bad), request_id="a")
    assert list(engram._history_storage["a"]) == engram.token_map.tolist()
    engram.commit_tokens([33, 34], start_pos=127, request_id="a")
    assert list(engram._history_storage["a"]) == engram.token_map[:127].tolist() + [16, 0]
    assert list(engram._history_storage["b"]) == engram.token_map.tolist()


def test_a3_vectorized_page_metadata_matches_ring_contract():
    tables = [(10, 11, 12), (20, 21)]
    positions = [0, 127, 128, 255, 256, 383]
    owners = [0, 0, 0, 1, 1, 1]
    slots, indices = _window_slots_and_indices(positions, owners, tables)
    assert slots.tolist() == [1280, 1407, 1408, 2815, 2560, 2687]
    assert indices.shape == (len(positions), 128)
    assert indices[0, 0].item() == 1280
    assert indices[0, 1:].eq(-1).all()
    assert indices[2, 0].item() == 1281
    assert indices[2, -1].item() == 1408

    ratio2 = _compressed_slots(
        positions, owners, [(30, 31, 32), (40, 41)], ratio=2, publish_only_complete=True
    )
    assert ratio2.tolist() == [-1, 30 * 128 + 63, -1, 40 * 128 + 127, -1, 41 * 128 + 63]


def test_executor_async_and_device_sampling_capabilities():
    mixed = DeepSeekV41A3PyptoExecutor(execution_role="mixed")
    assert mixed.supports_device_embedding is True
    assert mixed.supports_device_sampling is True
    assert mixed.supports_async_prefill_reclaim is True
    assert mixed.supports_async_decode_prepare is True
    assert mixed.supports_async_decode_reclaim is True
    assert mixed.supports_async_finished_release is True

    prefill = DeepSeekV41A3PyptoExecutor(execution_role="prefill")
    assert prefill.supports_async_prefill_reclaim is True
    assert prefill.supports_async_decode_prepare is False
    assert prefill.supports_async_finished_release is False

    decode = DeepSeekV41A3PyptoExecutor(execution_role="decode")
    assert decode.supports_async_prefill_reclaim is False
    assert decode.supports_async_decode_prepare is True
    assert decode.supports_async_finished_release is True

    dspark_device = DeepSeekV41A3PyptoExecutor(
        execution_role="decode",
        num_speculative_tokens=5,
        tp_size=1,
        dp_size=16,
        engram_storage="device",
    )
    assert dspark_device.supports_async_decode_reclaim is True
    assert dspark_device.supports_async_finished_release is True

    dspark_host = DeepSeekV41A3PyptoExecutor(
        execution_role="decode",
        num_speculative_tokens=5,
        tp_size=1,
        dp_size=16,
        engram_storage="host",
    )
    assert dspark_host.supports_async_decode_reclaim is False
    assert dspark_host.supports_async_finished_release is False
    assert _select_decode_capacity(12) == 16
    assert _select_decode_capacity(24) == 32
    assert _select_decode_capacity(32) == 32


def test_resolve_w8a8_dir_uses_repo_submodule(monkeypatch):
    monkeypatch.delenv("PYPTO_LIB_ROOT", raising=False)
    path = resolve_w8a8_dir()
    assert path.name == "deepseek_v4_1_flash_w8a8"
    assert (path / "config.py").is_file()


@pytest.mark.parametrize("pages, widths", [(1, (4224, 768)), (4225, (4352, 2176)), (8192, (8192, 4096))])
def test_decode_index_views_keep_slot_storage(pages, widths):
    runner = _make_stub_a3_runner(c1a_table_pages=8192, c2a_table_pages=4096)
    tables = {k + "_index_block_table": torch.empty(2, 4, n, dtype=torch.int32)
              for k, n in (("c1a", 8192), ("c2a", 4096))}
    groups = {1: [(0, "r", None, {"c1a": range(pages), "c2a": range((pages + 1) // 2)})]}
    views = runner._decode_index_views(tables, groups)
    for view, base, width in zip(views, tables.values(), widths, strict=True):
        assert view.shape == (2, 4, width) and view.is_contiguous() and view.data_ptr() == base.data_ptr()


def test_w8a8_l3_param_contract_matches_runner_bindings(monkeypatch, caplog):
    import inspect
    from pypto_serving.model.deepseek_v41_a3.cache_pools import DECODE_CACHE_NAMES
    from pypto_serving.model.deepseek_v41_a3.lib_loader import load_w8a8_modules
    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner

    monkeypatch.delenv("PYPTO_LIB_ROOT", raising=False)
    monkeypatch.setenv("PYPTO_V41_A3_FUSED_MOE", "1")
    mods = load_w8a8_modules(
        attention_format=AttentionFormat(),
        tp_size=4,
        dp_size=4,
        ep_size=16,
        request_slots=4,
        decode_capacity=16,
    )
    assert not mods["config"].FUSED_MOE
    assert "Ignoring PYPTO_V41_A3_FUSED_MOE=1" in caplog.text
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


def test_device_engram_aux_param_contract(monkeypatch):
    import importlib
    import inspect

    monkeypatch.syspath_prepend(str(resolve_w8a8_dir()))
    module = importlib.import_module("engram_device")
    params = [
        name
        for name, param in inspect.signature(module.l3_device_lookup._func).parameters.items()
        if param.default is inspect._empty
    ]
    assert params == ["ids", "table", "scales", "active_counts", "previous_counts", "output"]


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
                "runtime": RuntimeConfig(page_size=128, max_batch_size=4, max_seq_len=4096, num_speculative_tokens=3),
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
                    max_batch_size=16 // opts.dp_size,
                    max_seq_len=16384,
                    max_num_batched_tokens=8192,
                    num_speculative_tokens=5,
                ),
            }
        )
        cfg = configure(opts)
        assert cfg.runtime.num_speculative_tokens == 5
        assert cfg.executor_kwargs["num_speculative_tokens"] == 5
        assert cfg.supports_async_scheduling is expected_async
        assert cfg.supports_prefix_cache is True
        assert cfg.runtime.prefill_chunk_alignment == 256
        assert cfg.runtime.speculative_prefix_cache_replay_tokens == 128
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

    engram.commit_tokens([1, 2, 3], start_pos=0, request_id="req1")
    assert engram.history["req1"].tolist() == [1, 2, 3]
    engram.lookup([4, 5, 6, 7, 8, 9], 6, start_pos=3, request_id="req1", commit=False)
    assert engram.history["req1"].tolist() == [1, 2, 3]
    engram.commit_tokens([4, 5], start_pos=3, request_id="req1")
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
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(2)]
    runner._decode_bound_args = [(0,)]
    runner._prefill_bound_args = [(0,), (1,)]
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
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(2)]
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
    # Only the second chunk intersects the final draft context.
    assert published_ctx == [(1, 0, 0, list(range(8872, 9000)), 128)]

    # A long prefix needs one scheduled replay plus the actual suffix.
    published_ctx.clear()
    runner.runtime_config = configure(_options(enable_prefix_caching=True)).runtime
    hit = 8448
    start = hit - runner.runtime_config.speculative_prefix_cache_replay_tokens
    suffix_batch = PrefillBatch(
        request_ids=["prefix_req"],
        token_ids=torch.ones(9000 - start, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[9000],
        chunk_starts=[start],
        chunk_lens=[9000 - start],
        chunk_offsets=[0],
        prompt_lens=[9000],
        block_ids=[],
        block_ids_by_group=[long_tables],
        cache_partitions=[2],
        prefix_token_ids={"prefix_req": (5,) * start},
        prefix_cache_hit_tokens=[hit],
        allow_device_greedy_sampling=True,
    )
    r_pref = runner.run_prefill_in_slot(suffix_batch, buffer_slot=0)
    assert r_pref.sampled_token_ids.tolist() == [0]
    assert runner._requests["prefix_req"].committed == 9000
    assert [entry[3] for entry in published_ctx] == [list(range(8872, 9000))]


def test_decode_dispatch_batches_embedding_and_engram_across_dp_partitions():
    """A TP1/DP16-style wave must not repeat host gathers once per partition."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pypto_serving.config.types import DecodeBatch
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        A3ModelRunner,
        PreparedDecodeSlot,
        RequestState,
    )

    runner = object.__new__(A3ModelRunner)
    runner.dp_size = 2
    runner.tp_size = 1
    runner.ep_size = 2
    runner.request_slots = 2
    runner.decode_capacity = 16
    runner.c2a_table_pages = 2
    runner.c1a_table_pages = 2
    runner.vocab_size = 8
    runner.device_engram_forward = False
    runner.extension = None
    runner._lock = threading.RLock()
    runner._in_flight_decode = {}
    runner.run_config = None
    runner._requests = {
        "r0": RequestState("r0", dp=0, state_slot=0, prompt_len=8, committed=4),
        "r1": RequestState("r1", dp=1, state_slot=0, prompt_len=8, committed=6),
    }
    runner._decode_host_slots = [runner._alloc_decode_host_slot()]
    runner._decode_bound_args = [(0,)]
    runner.programs = {"decode": SimpleNamespace(compiled="decode")}
    runner.worker = SimpleNamespace(submit=lambda *_args, **_kwargs: SimpleNamespace(result=lambda: None))

    embedding_reads = Mock(side_effect=lambda ids: torch.ones((ids.numel(), 5120), dtype=torch.float32))
    engram_reads = Mock(
        side_effect=lambda ids, starts, request_ids: torch.zeros(
            (2, sum(len(value) for value in ids), 6144), dtype=torch.bfloat16
        )
    )
    runner.weights = SimpleNamespace(lookup_rows=embedding_reads)
    runner.engram = SimpleNamespace(lookup_batch=engram_reads)

    batch = DecodeBatch(
        request_ids=["r0", "r1"],
        token_ids=torch.tensor([[10], [11]]),
        hidden_states=None,
        seq_lens=torch.tensor([5, 7]),
        block_ids_by_group=[
            {"window": [0], "c2a": [0], "c1a": [0]},
            {"window": [0], "c2a": [0], "c1a": [0]},
        ],
        cache_partitions=[0, 1],
    )
    prepared = PreparedDecodeSlot(
        buffer_slot=0,
        rows=(
            ("r0", 0, 4, 0, 0),
            ("r1", 1, 6, 1, 0),
        ),
        dp_token_positions={
            0: [("r0", 0, 4)],
            1: [("r1", 0, 6)],
        },
    )

    runner.dispatch_prepared_decode(batch, prepared)
    assert embedding_reads.call_count == 1
    assert embedding_reads.call_args.args[0].tolist() == [10, 11]
    assert engram_reads.call_count == 1
    assert engram_reads.call_args.args[2] == ["r0", "r1"]


def _make_lightweight_prefill_runner(*, has_draft_cache: bool = True, prefill_capacity: int = 256):
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        A3ModelRunner,
        PIPELINE_SLOTS,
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
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(PIPELINE_SLOTS)]
    runner._prefill_bound_args = [(slot,) for slot in range(PIPELINE_SLOTS)]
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


def _replay_batch(rows):
    from pypto_serving.config.types import PrefillBatch

    tables = [
        dict(window=tuple(range(4 * i, 4 * i + 4)), c1a=tuple(range(8)), c2a=tuple(range(4)))
        for i in range(len(rows))
    ]
    starts, lengths, prompts = zip(*rows, strict=True)
    return PrefillBatch(
        request_ids=[f"r{i}" for i in range(len(rows))],
        token_ids=torch.arange(sum(lengths)), input_embeddings=None,
        seq_lens=[s + n for s, n, _ in rows], chunk_starts=list(starts), chunk_lens=list(lengths),
        chunk_offsets=[sum(lengths[:i]) for i in range(len(rows))], prompt_lens=list(prompts),
        block_ids=[], block_ids_by_group=tables, cache_partitions=[0] * len(rows),
    )


@pytest.mark.parametrize("bounded", [True, False])
def test_a3_decoder_replay_crosses_chunks_and_retains_encoder_publication(bounded):
    runner = _make_lightweight_prefill_runner()
    runner.runtime_config = RuntimeConfig(bounded_decoder_replay=bounded)
    buf = runner._prefill_host_slots[0]
    for start, length, kept in [(0, 256, 0), (256, 256, 120), (512, 8, 8)]:
        plan = runner.prepare_prefill(_replay_batch([(start, length, 520)]), buffer_slot=0)
        n = kept if bounded else length
        assert buf["counts"].tolist() == [[length, n], [length, n], [0, 0], [0, 0]]
        for rank in (0, 1):
            assert buf["replay_rows"][rank, :n].tolist() == list(range(length - n, length))
            assert buf["replay_rows"][rank, n:].eq(-1).all()
            assert buf["position_ids"][rank, 1, :n].tolist() == list(range(start + length - n, start + length))
            assert buf["window_indices"][rank, 1, n:].eq(-1).all()
            assert buf["c1a_compressed_slots"][rank, :length].ge(0).all()
        assert bool(plan.tap_plans) == bool(kept)
        if not kept:
            assert buf["tap_row_indices"].eq(-1).all()
        if bounded and n:
            assert plan.tap_plans[0][-1] == tuple(range(start + length - n, start + length))
            assert buf["tap_row_indices"][0, :n].tolist() == list(range(n))
            first = buf["window_indices"][0, 1, 0]
            assert first[first >= 0].tolist() == [p % 512 for p in range(392, start + length - n + 1)]
    assert buf["logit_rows"][0, 0] == 7
    assert buf["logit_rows"][1].eq(-1).all()


def test_a3_decoder_replay_mixed_requests_keep_owner_and_packed_offsets():
    runner = _make_lightweight_prefill_runner()
    runner.runtime_config = RuntimeConfig(bounded_decoder_replay=True)
    batch = _replay_batch([(0, 32, 600), (0, 150, 150), (0, 4, 4)])
    plan = runner.prepare_prefill(batch, buffer_slot=0)
    buf = runner._prefill_host_slots[0]
    assert buf["query_start_loc"][0, 1].tolist() == [0, 0, 128, 132, 132]
    assert buf["replay_rows"][0, :132].tolist() == list(range(54, 186))
    assert buf["token_to_req_indices"][0, 1, :132].tolist() == [1] * 128 + [2] * 4
    assert buf["logit_rows"][0, :2].tolist() == [127, 131]
    assert buf["tap_row_indices"][0, :128].eq(-1).all()
    assert buf["tap_row_indices"][0, 128:260].tolist() == list(range(132))
    assert plan.row_to_selection == [None, (0, 0), (0, 1)]


def test_a3_prefill_window_indices_survive_slot_reuse_and_idle_ranks():
    runner = _make_lightweight_prefill_runner()
    runner.runtime_config = RuntimeConfig(bounded_decoder_replay=True)
    buf = runner._prefill_host_slots[0]["window_indices"]
    runner.prepare_prefill(_replay_batch([(0, 256, 256)]), buffer_slot=0)
    assert buf[:2, 1, 127].ge(0).any()
    runner.prepare_prefill(_replay_batch([(0, 64, 512)]), buffer_slot=0)
    assert buf[:2, 0, 64:].eq(-1).all()
    assert buf[:2, 1].eq(-1).all()
    other = _replay_batch([(0, 128, 128)])
    other.cache_partitions = [1]
    runner.prepare_prefill(other, buffer_slot=0)
    runner.prepare_prefill(_replay_batch([(0, 8, 8)]), buffer_slot=0)
    assert buf[:2, :, 8:].eq(-1).all()
    assert buf[:2, :, :8, 0].ge(0).all()


def test_a3_prefix_hit_rejects_inconsistent_replay_metadata():
    runner = _make_lightweight_prefill_runner()
    batch = _replay_batch([(0, 256, 512)])
    runner.runtime_config = RuntimeConfig(prefix_cache_replay_before_hit=True)
    with pytest.raises(ValueError, match="speculative_prefix_cache_replay_tokens"):
        runner.prepare_prefill(batch, buffer_slot=0)
    runner.runtime_config = configure(_options(enable_prefix_caching=True)).runtime
    batch.prefix_cache_hit_tokens = [256, 256]
    with pytest.raises(ValueError, match="prefix_cache_hit_tokens"):
        runner.prepare_prefill(batch, buffer_slot=0)


def test_a3_prefix_hit_seeds_engram_and_preserves_shared_pages():
    from unittest.mock import Mock

    runner = _make_lightweight_prefill_runner(prefill_capacity=512)
    runner.runtime_config = configure(_options(enable_prefix_caching=True)).runtime
    assert runner.runtime_config.prefix_cache_replay_before_hit
    assert runner.runtime_config.speculative_prefix_cache_replay_tokens == 128
    runner.engram.commit_tokens = Mock()
    runner.worker = Mock()
    batch = _replay_batch([(384, 384, 768)])
    batch.prefix_cache_hit_tokens = [512]
    batch.prefix_token_ids = {"r0": tuple(range(384))}
    plan = runner.prepare_prefill(batch, buffer_slot=0)
    buf = runner._prefill_host_slots[0]
    assert buf["counts"][0].tolist() == [384, 128]
    for key in ("c1a_compressed_slots", "c2a_compressed_slots"):
        assert buf[key][:2, :128].eq(-1).all()
        assert buf[key][:2, 129:384:2].ge(0).all()
    assert buf["c2a_compressed_slots"][0, 129] == 256
    assert buf["c1a_compressed_slots"][0, 128] == 512
    assert buf["window_indices"][0, 0, 0, 0] == 384
    assert buf["window_indices"][0, 0, 0, 1:].eq(-1).all()
    pending = runner.dispatch_prepared_prefill(batch, plan)
    runner.engram.commit_tokens.assert_called_once_with(tuple(range(384)), start_pos=0, request_id="r0")
    runner.reclaim_prepared_prefill(pending)
    assert runner.request_state("r0").committed == 768


def test_a3_prefix_hit_continuation_prepared_before_reclaim():
    from unittest.mock import Mock

    runner = _make_lightweight_prefill_runner(has_draft_cache=False)
    options = _options(enable_prefix_caching=True, long_prefill_token_threshold=256)
    runner.runtime_config = configure(options).runtime
    runner.worker = Mock()
    runner.engram.commit_tokens = Mock()
    first = _replay_batch([(128, 128, 512)])
    first.prefix_token_ids = {"r0": tuple(range(128))}
    second = _replay_batch([(256, 256, 512)])
    first.prefix_cache_hit_tokens = second.prefix_cache_hit_tokens = [256]
    second.prefix_token_ids = {"r0": tuple(range(256))}

    pending = runner.dispatch_prepared_prefill(first, runner.prepare_prefill(first, buffer_slot=0))
    assert runner.request_state("r0").committed == 128
    plan = runner.prepare_prefill(second, buffer_slot=1)
    runner.reclaim_prepared_prefill(pending)
    runner.reclaim_prepared_prefill(runner.dispatch_prepared_prefill(second, plan))
    runner.engram.commit_tokens.assert_called_once_with(tuple(range(128)), start_pos=0, request_id="r0")
    assert runner.request_state("r0").committed == 512


@pytest.mark.parametrize("bounded", [False, True])
def test_shared_replay_clips_the_first_window_and_preserves_packed_decoder_rows(bounded):
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import Mock

    runner = _make_lightweight_prefill_runner(prefill_capacity=768)
    runner.shared_window = True
    runner.cache_layout = SimpleNamespace(window_usable_blocks=40)
    runner.runtime_config = replace(configure(_options(enable_prefix_caching=True)).runtime,
                                    bounded_decoder_replay=bounded)
    runner.worker = Mock()
    previous = None
    for index, (start, count) in enumerate(((128, 384), (512, 768), (1280, 1))):
        batch = _replay_batch([(start, count, 1281)])
        batch.block_ids_by_group = [dict(window=(4, 2, 3, 0, 1), c1a=tuple(range(11)), c2a=tuple(range(6)))]
        batch.prefix_cache_hit_tokens = [256]
        if not index:
            batch.prefix_token_ids = {"r0": tuple(range(start))}
        slot = index % 2
        plan = runner.prepare_prefill(batch, buffer_slot=slot)
        buf = runner._prefill_host_slots[slot]
        decoder = buf["window_indices"][0, 1].clone()
        pending = runner.dispatch_prepared_prefill(batch, plan)
        if bounded:
            assert torch.equal(buf["window_indices"][0, 1], decoder)
            assert buf["counts"][0, 1] == (0, 127, 1)[index]
        else:
            assert torch.equal(buf["window_indices"][0, 1], buf["window_indices"][0, 0])
        reads, writes = buf["window_indices"][0, 0], buf["window_slots"][0, 0, :count]
        if previous is None:
            assert reads[0, 0] == writes[0] and reads[0, 1:].eq(-1).all()
        else:
            assert torch.equal(reads[:count], torch.cat([previous[-127:], writes]).unfold(0, 128, 1))
        previous = writes.clone()
        runner.reclaim_prepared_prefill(pending)
    assert runner.worker.submit.call_count == 3
    assert runner.request_state("r0").committed == 1281


def test_a3_prefix_hit_requires_the_scheduled_replay_page():
    runner = _make_lightweight_prefill_runner()
    runner.runtime_config = configure(_options(enable_prefix_caching=True)).runtime
    batch = _replay_batch([(512, 256, 768)])
    batch.prefix_cache_hit_tokens = [512]
    batch.prefix_token_ids = {"r0": tuple(range(512))}
    plan = runner.prepare_prefill(batch, buffer_slot=0)
    with pytest.raises(ValueError, match="Prefill chunk start mismatch"):
        runner.dispatch_prepared_prefill(batch, plan)


def test_contiguous_prefill_indexing_preserves_causal_rows_across_owners():
    positions = list(range(129)) + list(range(384, 640))
    tables = [(7, 1), (4, 11, 2)]
    expected = _window_slots_and_indices(positions, [0] * 129 + [1] * 256, tables)
    actual = _prefill_window_indices(positions, [129, len(positions)], tables)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    with pytest.raises(ValueError, match="allocation"):
        _prefill_window_indices([128], [1], [(-1, 3)])


@pytest.mark.parametrize("tail", [1, 127, 128, 129])
def test_pd_prefill_projects_all_and_only_chunks_intersecting_draft_tail(tail):
    from types import SimpleNamespace
    from pypto_serving.config.types import PrefillBatch

    runner = _make_lightweight_prefill_runner()
    runner.extension = SimpleNamespace()
    length = 512 + tail
    tables = dict(window=(2, 0, 1), c1a=tuple(range(6)), c2a=(1, 2, 3))
    projected = set()
    for index, (start, count) in enumerate(((0, 256), (256, 256), (512, tail))):
        batch = PrefillBatch(request_ids=["r"], token_ids=torch.arange(count), input_embeddings=None,
                             seq_lens=[start + count], chunk_starts=[start], chunk_lens=[count],
                             chunk_offsets=[0], prompt_lens=[length], block_ids=[],
                             block_ids_by_group=[tables], cache_partitions=[0])
        prepared = runner.prepare_prefill(batch, buffer_slot=index % 2)
        assert bool(prepared.tap_plans) == (start + count > length - 128)
        if prepared.tap_plans:
            projected.update(prepared.tap_plans[0][-1])
        else:
            assert runner._prefill_host_slots[index % 2]["tap_row_indices"].eq(-1).all()
    assert set(range(length - 128, length)) <= projected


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


def test_phase_array_binding_preserves_rank_order_and_host_slot_storage(monkeypatch):
    from types import SimpleNamespace

    runtime = pytest.importorskip("pypto.runtime.distributed_runner")
    from pypto.runtime import DeviceTensor
    from pypto_serving.model.deepseek_v41_a3.device_views import stack_shards

    monkeypatch.setattr(runtime, "bind_host_tensors", lambda worker, tensors: tensors)
    params = [SimpleNamespace(array_extent=extent) for extent in (2, None, 2)]
    spec = SimpleNamespace(
        param_names=("engram_wkv", "counts", "logits"),
        compiled=SimpleNamespace(_get_metadata=lambda: (params, (), ())),
    )
    runner = _make_stub_a3_runner(programs={"prefill": spec}, worker=SimpleNamespace(_w=object()))
    weights = torch.zeros(2, 2, 1, 1, 16, 16, dtype=torch.bfloat16)
    bank = stack_shards([DeviceTensor(t.data_ptr(), t.shape, t.dtype) for t in weights])
    counts = torch.ones(2, 2, dtype=torch.int32)
    slots = [torch.zeros(2, 3).share_memory_() for _ in range(2)]
    for i, logits in enumerate(slots):
        args = runner._bind_phase_args("prefill", dict(logits=logits, counts=counts, engram_wkv=bank))
        assert args[0] is bank and args[1] is counts
        assert bank.shards[i].data_ptr == weights[i].data_ptr()
        args[2][i].fill_(i + 1)
    assert slots[0].tolist() == [[1] * 3, [0] * 3]
    assert slots[1].tolist() == [[0] * 3, [2] * 3]


def test_prefill_dispatch_copies_state_block_table_and_tracks_shared_device_engram_counts():
    from types import SimpleNamespace
    from pypto_serving.config.types import PrefillBatch

    # Verify host mode prefill does not allocate a multi-GiB host engram_lookup tensor.
    host_runner = _make_lightweight_prefill_runner(has_draft_cache=False, prefill_capacity=64)
    assert "engram_lookup" not in host_runner._prefill_host_slots[0]

    # Verify device mode prefill writes state_block_table AND carries previous_counts across
    # alternating host slots sharing one device engram_lookup buffer.
    runner = _make_lightweight_prefill_runner(has_draft_cache=False, prefill_capacity=64)
    runner.device_engram_forward = True
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(2)]
    runner._engram_device_bound_args = {"prefill": [(0,), (1,)], "decode": []}
    runner.programs["engram_device"] = SimpleNamespace(compiled="engram_prog")

    class ImmediateHandle:
        def result(self):
            return None

    recorded_counts: list[tuple[int, list[int], list[int], list[int]]] = []

    def fake_submit(prog, slot_id, *, config):
        if prog == "engram_prog":
            bufs = runner._prefill_host_slots[slot_id]
            recorded_counts.append((
                slot_id,
                bufs["engram_previous_counts"][:4].tolist(),
                bufs["engram_active_counts"][:4].tolist(),
                bufs["state_block_table"][0, :, 0].tolist(),
            ))
        return ImmediateHandle()

    runner.worker = SimpleNamespace(submit=fake_submit)
    tables = {"window": (0, 1), "c2a": (0,), "c1a": (0, 1)}

    # Step 1 on slot 0: DP 0 runs 12 tokens -> state slot 0, prev=0, active=12.
    b1 = PrefillBatch(
        request_ids=["r1"],
        token_ids=torch.arange(12, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[12],
        chunk_starts=[0],
        chunk_lens=[12],
        chunk_offsets=[0],
        prompt_lens=[12],
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )
    p1 = runner.dispatch_prepared_prefill(b1, runner.prepare_prefill(b1, buffer_slot=0))
    runner.reclaim_prepared_prefill(p1)

    # Step 2 on slot 1: DP 0 runs 4 tokens -> must see previous_counts=12 from slot 0!
    b2 = PrefillBatch(
        request_ids=["r2"],
        token_ids=torch.arange(4, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[4],
        chunk_starts=[0],
        chunk_lens=[4],
        chunk_offsets=[0],
        prompt_lens=[4],
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )
    p2 = runner.dispatch_prepared_prefill(b2, runner.prepare_prefill(b2, buffer_slot=1))
    runner.reclaim_prepared_prefill(p2)

    # Step 3 on slot 0: DP 1 runs 6 tokens (DP 0 idle) -> DP 0 must see previous_counts=4, active=0!
    b3 = PrefillBatch(
        request_ids=["r3"],
        token_ids=torch.arange(6, dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[6],
        chunk_starts=[0],
        chunk_lens=[6],
        chunk_offsets=[0],
        prompt_lens=[6],
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[1],
        allow_device_greedy_sampling=True,
    )
    p3 = runner.dispatch_prepared_prefill(b3, runner.prepare_prefill(b3, buffer_slot=0))
    runner.reclaim_prepared_prefill(p3)

    assert recorded_counts[0] == (0, [0, 0, 0, 0], [12, 12, 0, 0], [0, -1, -1, -1])
    assert recorded_counts[1] == (1, [12, 12, 0, 0], [4, 4, 0, 0], [1, -1, -1, -1])
    assert recorded_counts[2] == (0, [4, 4, 0, 0], [0, 0, 6, 6], [-1, -1, -1, -1])


def test_serving_config_async_gating_for_dspark_host_vs_device():
    from dataclasses import replace

    base_dev = _options(pd_role="decode", tp=1, dp=16, max_batch_size=2)
    opts_dev = replace(
        base_dev,
        runtime=replace(base_dev.runtime, num_speculative_tokens=5),
        engram_storage="device",
    )
    cfg_dev = configure(opts_dev)
    assert cfg_dev.supports_async_scheduling is True
    assert cfg_dev.executor_kwargs["engram_storage"] == "device"
    assert cfg_dev.runtime.num_speculative_tokens == 5

    opts_host = replace(opts_dev, engram_storage="host")
    cfg_host = configure(opts_host)
    assert cfg_host.supports_async_scheduling is False

    base_tp4 = _options(pd_role="decode", tp=4, dp=4, max_batch_size=4)
    opts_tp4 = replace(
        base_tp4,
        runtime=replace(base_tp4.runtime, num_speculative_tokens=5),
        engram_storage="device",
    )
    cfg_tp4 = configure(opts_tp4)
    assert cfg_tp4.supports_async_scheduling is False


def test_prefill_device_embedding_writes_raw_token_ids_and_skips_host_slab():
    from pypto_serving.config.types import PrefillBatch

    runner = _make_lightweight_prefill_runner(has_draft_cache=False, prefill_capacity=64)
    runner.device_embedding = True
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot() for _ in range(2)]
    assert "embedding" not in runner._prefill_host_slots[0]

    def fail_lookup(_ids):
        raise AssertionError("weights.lookup_rows must not be called when device_embedding=True")

    runner.weights.lookup_rows = fail_lookup

    tables = {"window": (0, 1), "c2a": (0,), "c1a": (0, 1)}
    batch = PrefillBatch(
        request_ids=["req_dev_emb"],
        token_ids=torch.tensor([101, 202, 303, 404], dtype=torch.int64),
        input_embeddings=None,
        seq_lens=[4],
        chunk_starts=[0],
        chunk_lens=[4],
        chunk_offsets=[0],
        prompt_lens=[4],
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )
    runner.prepare_prefill(batch, buffer_slot=0)
    assert runner._prefill_host_slots[0]["embedding_ids"][0, :4].tolist() == [101, 202, 303, 404]
    assert runner._prefill_host_slots[0]["embedding_ids"][1, :4].tolist() == [101, 202, 303, 404]


def test_fused_dspark_2slot_async_pipeline_handoff_fallback_quarantine_and_timing(tmp_path):
    import json
    import threading
    from types import SimpleNamespace
    from pypto_serving.config.types import DecodeBatch, DecodeResult, SamplingParams
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        A3ModelRunner,
        PreparedFallbackSpeculativeSlot,
        PreparedFusedDSparkSlot,
    )
    from pypto_serving.model.deepseek_v41_a3.timing import A3StepTimingTracker

    runner = object.__new__(A3ModelRunner)
    runner.tp_size = 1
    runner.dp_size = 2
    runner.ep_size = 2
    runner.vocab_size = 64
    runner.request_slots = 4
    runner.decode_capacity = 32
    runner.fused_dspark = True
    runner.fused_dspark_max_reqs = 4
    runner.speculative = True
    runner.has_draft_cache = True
    runner.device_engram_forward = True
    runner.device_embedding = True
    runner.context_capacity = 1024
    runner.window_table_pages = 4
    runner.c2a_table_pages = 4
    runner.c1a_table_pages = 4
    runner._lock = threading.RLock()
    runner._requests = {}
    runner._free_slots = [list(range(4)) for _ in range(2)]
    runner._slot_generations = [[1] * 4 for _ in range(2)]
    runner._quarantined_slots = []
    runner._in_flight_prefill = None
    runner._in_flight_decode = {}
    runner.run_config = None
    runner.extension = None
    runner.dspark = SimpleNamespace()
    runner.programs = {"decode_dspark": SimpleNamespace(compiled="fused_prog")}
    runner._fused_dspark_host_slots = [runner._alloc_fused_dspark_host_slot() for _ in range(2)]
    runner._fused_dspark_bound_args = [(0,), (1,)]

    copies: list[tuple[int, int, int, int]] = []
    state_resets: list[tuple[int, int]] = []
    draft_resets: list[tuple[int, int]] = []
    committed_engram: list[tuple[tuple[int, ...], int, str]] = []
    submitted_slots: list[int] = []
    waited_handles: list[int] = []

    class FakeHandle:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id

        def result(self):
            waited_handles.append(self.slot_id)

    def fake_copy_to(dst_ptr, _src_ptr, nbytes, *, worker_id, dst_offset):
        copies.append((worker_id, dst_ptr, dst_offset, nbytes))

    def fake_submit(prog, slot_id, *, config):
        assert prog == "fused_prog"
        submitted_slots.append(slot_id)
        return FakeHandle(slot_id)

    runner.worker = SimpleNamespace(copy_to=fake_copy_to, submit=fake_submit)
    runner._state_tokens_shards = [SimpleNamespace(data_ptr=1000 + r) for r in range(2)]
    runner._state_meta_shards = [SimpleNamespace(data_ptr=2000 + r) for r in range(2)]
    runner.cache_pools = SimpleNamespace(
        reset_state_slot=lambda dp, slot, tp_size: state_resets.append((dp, slot)),
        reset_draft_slot=lambda dp, slot, tp_size: draft_resets.append((dp, slot)),
    )
    runner.engram = SimpleNamespace(
        commit_tokens=lambda toks, start_pos, request_id: committed_engram.append(
            (tuple(toks), start_pos, request_id)
        ),
        hash_ids=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hash_ids must not be called on handoff")),
        release=lambda rid: None,
    )

    timing_file = tmp_path / "timing.jsonl"
    runner._timing = A3StepTimingTracker(role="decode", log_path=str(timing_file))

    executor = object.__new__(DeepSeekV41A3PyptoExecutor)
    executor.runner = runner
    executor._supports_async_decode = True

    # 1. PD handoff seeds device state without CPU re-hashing.
    st_a = runner.reserve_request("req_a", dp=0, prompt_len=4)
    st_b = runner.reserve_request("req_b", dp=1, prompt_len=4)
    assert st_a is not None and st_b is not None
    runner.seed_handoff_request("req_a", [10, 11, 12, 13], first_token=20)
    runner.seed_handoff_request("req_b", [30, 31, 32, 33], first_token=40)
    assert st_a.device_seeded is True
    assert st_a.engram_tail == (13, 12, 11)
    assert len(copies) == 0  # In-graph dspark_apply_seeds avoids out-of-band worker.copy_to
    assert committed_engram == [((10, 11, 12, 13), 0, "req_a"), ((30, 31, 32, 33), 0, "req_b")]

    tables = {"window": (0, 1), "c2a": (0,), "c1a": (0, 1)}
    batch0 = DecodeBatch(
        request_ids=["req_a", "req_b"],
        token_ids=torch.tensor([20, 40], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([5, 5], dtype=torch.int64),
        block_ids=[],
        block_ids_by_group=[tables, tables],
        cache_partitions=[0, 1],
        allow_device_greedy_sampling=True,
    )
    batch1 = DecodeBatch(
        request_ids=["req_b"],
        token_ids=torch.tensor([0], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([7], dtype=torch.int64),
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[1],
        allow_device_greedy_sampling=True,
    )

    # 2. Prepare & dispatch 2 slots simultaneously (true async 2-slot overlap).
    prep0 = runner.prepare_decode(batch0, buffer_slot=0)
    assert isinstance(prep0, PreparedFusedDSparkSlot)
    assert executor.prepared_decode_requires_token(prep0) is False
    pend0 = runner.dispatch_prepared_decode(batch0, prep0)
    assert runner._fused_dspark_host_slots[0]["seed_payload"][0, 0, :8].tolist() == [
        1, 20, 1, 4, 1024, 13, 12, 11
    ]
    assert runner._fused_dspark_host_slots[0]["seed_payload"][1, 0, :8].tolist() == [
        1, 40, 1, 4, 1024, 33, 32, 31
    ]

    prep1 = runner.prepare_decode(batch1, buffer_slot=1)
    assert isinstance(prep1, PreparedFusedDSparkSlot)
    assert executor.prepared_decode_requires_token(prep1) is False
    pend1 = runner.dispatch_prepared_decode(batch1, prep1)
    assert int(runner._fused_dspark_host_slots[1]["seed_payload"][1, 0, 0]) == 0

    assert submitted_slots == [0, 1]
    assert waited_handles == []
    assert set(runner._in_flight_decode.keys()) == {0, 1}

    # 3. Populate fake device outputs for slot 0 and reclaim.
    buf0 = runner._fused_dspark_host_slots[0]
    buf0["active_widths"][0, 0] = 6
    buf0["accepted_counts"][0, 0] = 3
    buf0["accepted_ids"][0, 0, :3] = torch.tensor([21, 22, 23], dtype=torch.int32)
    buf0["active_widths"][1, 0] = 6
    buf0["accepted_counts"][1, 0] = 2
    buf0["accepted_ids"][1, 0, :2] = torch.tensor([41, 42], dtype=torch.int32)

    res0 = runner.reclaim_prepared_decode(pend0)
    assert res0.accepted_token_ids == [[21, 22, 23], [41, 42]]
    assert res0.num_draft_tokens == [5, 5]
    assert st_a.committed == 7
    assert st_a.last_anchor_token == 23
    assert st_a.engram_tail == (22, 21, 20)

    # 4. Release req_a while req_b (slot 1) is still in flight -> quarantined without waiting on slot 1!
    waited_before = list(waited_handles)
    runner.release(["req_a"])
    assert waited_handles == waited_before  # Did NOT stall on slot 1!
    assert runner._quarantined_slots == [(0, 0)]
    assert runner._slot_generations[0][0] == 2
    assert 0 not in runner._free_slots[0]

    # Finish slot 1 -> quarantine flushes automatically and returns slot 0 to free pool.
    buf1 = runner._fused_dspark_host_slots[1]
    buf1["active_widths"][1, 0] = 6
    buf1["accepted_counts"][1, 0] = 1
    buf1["accepted_ids"][1, 0, 0] = 43
    res1 = runner.reclaim_prepared_decode(pend1)
    assert res1.accepted_token_ids == [[43]]
    assert runner._quarantined_slots == []
    assert 0 in runner._free_slots[0]
    assert state_resets == [(0, 0)]
    assert draft_resets == [(0, 0)]

    # 5. Stochastic batch falls back cleanly and invalidates device_seeded.
    fallback_called: list[str] = []
    runner.run_speculative_decode = lambda b: (
        fallback_called.extend(b.request_ids)
        or DecodeResult(hidden_states=None, logits=None, accepted_token_ids=[[44]], num_draft_tokens=[5])
    )
    stoch_batch = DecodeBatch(
        request_ids=["req_b"],
        token_ids=torch.tensor([43], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([8], dtype=torch.int64),
        block_ids=[],
        block_ids_by_group=[tables],
        cache_partitions=[1],
        sampling_params=[SamplingParams(temperature=0.6, top_p=0.9)],
        allow_device_greedy_sampling=False,
    )
    prep_stoch = runner.prepare_decode(stoch_batch, buffer_slot=0)
    assert isinstance(prep_stoch, PreparedFallbackSpeculativeSlot)
    assert executor.prepared_decode_requires_token(prep_stoch) is True
    res_stoch = runner.reclaim_prepared_decode(runner.dispatch_prepared_decode(stoch_batch, prep_stoch))
    assert fallback_called == ["req_b"]
    assert res_stoch.accepted_token_ids == [[44]]
    assert st_b.device_seeded is False

    # 6. Verify timing JSONL captured structured Host vs Device metrics.
    log_path = runner._timing.path
    runner._timing.close()
    assert log_path is not None and log_path.exists()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 2
    assert records[0]["phase"] == "decode_fused"
    assert records[0]["accepted_tokens"] == 5
    assert records[0]["draft_tokens_proposed"] == 10
    assert "host_prepare_ms" in records[0] and "device_wait_ms" in records[0] and "host_reclaim_post_ms" in records[0]


def test_device_control_drains_in_flight_decode_before_copy_to():
    """Out-of-band PD reserve_state / slot-seed copy_to must drain active async runs first."""
    import threading
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner, RequestState

    events: list[str] = []

    class FakeHandle:
        def __init__(self, tag: str):
            self.tag = tag

        def result(self):
            events.append(f"drain:{self.tag}")

    runner = object.__new__(A3ModelRunner)
    runner._lock = threading.RLock()
    runner._device_io_lock = threading.RLock()
    runner._in_flight_prefill = None
    runner._in_flight_decode = {
        0: SimpleNamespace(handle=FakeHandle("slot0"), producer_handle=None, embed_handle=None, batch=SimpleNamespace(request_ids=["r0"])),
        1: SimpleNamespace(handle=FakeHandle("slot1"), producer_handle=None, embed_handle=None, batch=SimpleNamespace(request_ids=["r0"])),
    }
    runner.fused_dspark = True
    runner.tp_size = 1
    runner.context_capacity = 2048
    runner._state_tokens_shards = [SimpleNamespace(data_ptr=0x1000)]
    runner._state_meta_shards = [SimpleNamespace(data_ptr=0x2000)]

    def fake_copy_to(dst, src, nbytes, *, worker_id, dst_offset=0):
        assert not runner._in_flight_decode, "worker.copy_to called while decode runs still in flight"
        events.append(f"copy_to:{dst:#x}")

    runner.worker = SimpleNamespace(copy_to=fake_copy_to)
    state = RequestState(request_id="r1", dp=0, state_slot=0, prompt_len=10, committed=10, generation=1)
    runner._seed_device_slot(state, 99, 10, (7, 8, 9))
    assert events == ["drain:slot0", "drain:slot1", "copy_to:0x1000", "copy_to:0x2000"]
    assert runner._in_flight_decode == {}


def test_stochastic_fallback_accepts_optimistic_async_seq_lens():
    """Fused async scheduler's optimistic seq_lens must not break stochastic run_speculative_decode."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pypto_serving.config.types import DecodeBatch, SamplingParams
    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner, RequestState

    runner = object.__new__(A3ModelRunner)
    runner.dp_size = 2
    runner.tp_size = 1
    runner.ep_size = 2
    runner.request_slots = 4
    runner.decode_capacity = 16
    runner.c2a_table_pages = 4
    runner.c1a_table_pages = 4
    runner.vocab_size = 16
    runner.device_engram_forward = False
    runner._decode_device_embed = False
    runner.fused_dspark = True
    runner.has_draft_cache = True
    runner.speculative = True
    runner.context_capacity = 2048
    runner.run_config = None
    runner.extension = None
    runner._lock = threading.RLock()
    runner._device_io_lock = threading.RLock()
    runner._in_flight_prefill = None
    runner._in_flight_decode = {}
    runner._quarantined_slots = []
    runner._timing = None
    runner._decode_tap_rows = 16
    runner._decode_tap_slots = 2
    runner._decode_target_hidden_shards = [SimpleNamespace(data_ptr=0x100), SimpleNamespace(data_ptr=0x200)]
    runner._decode_host_slots = [
        {
            "x_hc": torch.zeros((2, 16, 4, 5120), dtype=torch.float32),
            "pre_mix": torch.zeros((2, 16, 4), dtype=torch.float32),
            "engram_lookup": torch.zeros((2, 2, 16, 6144), dtype=torch.bfloat16),
            "window_slots": torch.full((2, 16), -1, dtype=torch.int64),
            "window_indices": torch.full((2, 16, 128), -1, dtype=torch.int32),
            "c2a_compressed_slots": torch.full((2, 16), -1, dtype=torch.int64),
            "c1a_compressed_slots": torch.full((2, 16), -1, dtype=torch.int64),
            "token_to_req_indices": torch.full((2, 16), -1, dtype=torch.int32),
            "position_ids": torch.full((2, 16), -1, dtype=torch.int32),
            "query_start_loc": torch.zeros((2, 5), dtype=torch.int32),
            "c2a_index_block_table": torch.full((2, 4, 4), -1, dtype=torch.int32),
            "c1a_index_block_table": torch.full((2, 4, 4), -1, dtype=torch.int32),
            "state_block_table": torch.full((2, 4, 1), -1, dtype=torch.int32),
            "moe_num_tokens": torch.zeros((2,), dtype=torch.int32),
            "attention_num_tokens": torch.zeros((2,), dtype=torch.int32),
            "logit_row_indices": torch.full((2, 16), -1, dtype=torch.int32),
            "tap_row_indices": torch.full((2, 16), -1, dtype=torch.int32),
            "logits": torch.zeros((2, 16, 16), dtype=torch.float32),
            "sampled_ids": torch.zeros((2, 16, 8), dtype=torch.int32),
        }
    ]
    runner._decode_bound_args = [(0,)]
    runner.programs = {"decode": SimpleNamespace(compiled="decode_prog")}
    runner._requests = {
        "req_stoch": RequestState(
            request_id="req_stoch", dp=1, state_slot=0, prompt_len=12, committed=15, optimistic_committed=21
        )
    }
    runner.weights = SimpleNamespace(lookup_rows=lambda ids: torch.ones((ids.numel(), 5120), dtype=torch.bfloat16))
    runner.engram = SimpleNamespace(
        lookup=lambda toks, cap, start_pos=0, request_id=0, commit=True: torch.zeros((2, cap, 6144), dtype=torch.bfloat16),
        hash_ids=lambda toks, start_pos=0, request_id=0: torch.zeros((2, len(toks), 24), dtype=torch.int64),
        release=Mock(),
    )
    runner.dspark = SimpleNamespace(
        propose_wave=lambda wave: {rid: [1, 2, 3, 4, 5] for _dp, (rid, _s, _a, _p) in wave.items()},
        publish_context_wave=lambda wave, shards, window_rows=8: None,
    )

    class FakeHandle:
        def result(self):
            return None

    def fake_submit(prog, slot_id, *, config):
        # Make logits peak strongly on token 3 at row 0 so stochastic sample picks 3.
        runner._decode_host_slots[0]["logits"][1, :, :] = -20.0
        runner._decode_host_slots[0]["logits"][1, 0, 3] = 20.0
        runner._decode_host_slots[0]["logits"][1, 1, 4] = 20.0
        return FakeHandle()

    runner.worker = SimpleNamespace(submit=fake_submit)
    tables = {"window": (0, 1, 2), "c2a": (0, 1), "c1a": (0, 1, 2)}
    # Scheduler sent optimistic seq_len=21 (pos_hint=20) while real committed=15.
    batch = DecodeBatch(
        request_ids=["req_stoch"],
        token_ids=torch.tensor([[7]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([21], dtype=torch.int64),
        block_ids_by_group=[tables],
        cache_partitions=[1],
        sampling_params=[SamplingParams(temperature=0.6, top_p=0.9, seed=42)],
        allow_device_greedy_sampling=False,
    )
    res = runner.run_speculative_decode(batch)
    assert len(res.accepted_token_ids) == 1 and len(res.accepted_token_ids[0]) >= 1
    assert runner._requests["req_stoch"].committed == 15 + len(res.accepted_token_ids[0])
    assert runner._requests["req_stoch"].optimistic_committed == runner._requests["req_stoch"].committed

    # Truly out-of-range seq_len (behind committed) must still raise ValueError.
    bad_batch = DecodeBatch(
        request_ids=["req_stoch"],
        token_ids=torch.tensor([[7]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([5], dtype=torch.int64),
        block_ids_by_group=[tables],
        cache_partitions=[1],
        sampling_params=[SamplingParams(temperature=0.6, top_p=0.9, seed=42)],
        allow_device_greedy_sampling=False,
    )
    with pytest.raises(ValueError, match="position or partition differs"):
        runner.run_speculative_decode(bad_batch)


def test_resident_weights_upload_all_broadcasts_shared_once():
    """upload_all must read/pack shared TP-lane weights once per lane while copying to all DP ranks."""
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41_a3.weights import AttentionFormat, ResidentWeights, V41_A3_DEFAULTS

    read_counts: dict[str, int] = {}

    class FakeCheckpoint:
        dims = V41_A3_DEFAULTS
        attention_format = AttentionFormat(input_dtype="I8")
        weight_map = {}

        def rotation_blocks(self):
            read_counts["engram_rotation"] = read_counts.get("engram_rotation", 0) + 1
            return torch.zeros((160, 32, 32), dtype=torch.float32)

        def tensor(self, name: str):
            read_counts[name] = read_counts.get(name, 0) + 1
            if name == "norm.weight":
                return torch.ones((5120,), dtype=torch.bfloat16)
            if name.endswith("wkv.weight"):
                return torch.zeros((512, 5120), dtype=torch.bfloat16)
            if name.endswith("wgate.weight"):
                return torch.zeros((512, 5120), dtype=torch.bfloat16)
            if name.endswith("compressor.norm.weight"):
                return torch.ones((512,), dtype=torch.bfloat16)
            if name.endswith("indexer.wq_b.weight"):
                return torch.zeros((2048, 512), dtype=torch.int8)
            if name.endswith("indexer.wq_b.weight_scale"):
                return torch.ones((2048, 1), dtype=torch.float32)
            if name.endswith("indexer.wq_b.weight_offset"):
                return torch.zeros((2048, 1), dtype=torch.float32)
            if name.endswith("indexer.wk.weight"):
                return torch.zeros((64, 512), dtype=torch.bfloat16)
            if name.endswith("indexer.k_norm.weight"):
                return torch.ones((64,), dtype=torch.bfloat16)
            if name.endswith("indexer.weights_proj.weight"):
                return torch.zeros((32, 5120), dtype=torch.bfloat16)
            if name.endswith("engram.wkv.weight"):
                return torch.zeros((1024, 6144), dtype=torch.bfloat16)
            if name.endswith("engram.q_weight") or name.endswith("engram.k_weight"):
                return torch.ones((4, 5120), dtype=torch.float32)
            raise KeyError(name)

        def tensor_rows(self, name: str, rows: torch.Tensor):
            read_counts[name] = read_counts.get(name, 0) + 1
            return torch.zeros((int(rows.numel()), 5120), dtype=torch.bfloat16)

    weights = ResidentWeights(FakeCheckpoint(), tp_size=1, ep_size=16, packed_routed_weights=True)
    copied: list[tuple[int, int]] = []

    class FakeRuntime:
        def copy_to(self, dst_ptr, src_ptr, nbytes, *, worker_id, dst_offset=0):
            copied.append((worker_id, dst_ptr))

    per_rank_handles = [
        {"engram_rotation": SimpleNamespace(data_ptr=100 + r), "final_norm_weight": SimpleNamespace(data_ptr=200 + r)}
        for r in range(16)
    ]
    weights.upload_all(FakeRuntime(), per_rank_handles, layers=[])
    # Shared weights read ONCE even across all 16 DP ranks, yet copied to all 16 ranks!
    assert read_counts["engram_rotation"] == 1
    assert read_counts["norm.weight"] == 1
    assert read_counts["head.weight"] == 1
    assert sorted(w for w, ptr in copied if ptr < 200) == list(range(16))
    assert sorted(w for w, ptr in copied if ptr >= 200) == list(range(16))


def test_fallback_syncs_engram_tail_and_async_stale_seed_raises_for_reprepare():
    """Fallback decode updates engram_tail/anchor and async stale device_seeded triggers StaleDecodeMetadata."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pypto_serving.config.types import DecodeBatch, SamplingParams, StaleDecodeMetadata
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        A3ModelRunner,
        PreparedFallbackSpeculativeSlot,
        PreparedFusedDSparkSlot,
        RequestState,
    )

    runner = object.__new__(A3ModelRunner)
    runner.dp_size = 2
    runner.tp_size = 1
    runner.ep_size = 2
    runner.request_slots = 4
    runner.decode_capacity = 16
    runner.fused_dspark_max_reqs = 2
    runner.c2a_table_pages = 4
    runner.c1a_table_pages = 4
    runner.vocab_size = 32
    runner.device_engram_forward = False
    runner._decode_device_embed = False
    runner.fused_dspark = True
    runner.has_draft_cache = True
    runner.speculative = True
    runner.context_capacity = 2048
    runner.run_config = None
    runner.extension = None
    runner._lock = threading.RLock()
    runner._device_io_lock = threading.RLock()
    runner._in_flight_prefill = None
    runner._in_flight_decode = {}
    runner._quarantined_slots = []
    runner._timing = None
    runner._decode_tap_rows = 16
    runner._decode_tap_slots = 2
    runner._decode_target_hidden_shards = [SimpleNamespace(data_ptr=0x100), SimpleNamespace(data_ptr=0x200)]
    runner._decode_host_slots = [
        {
            "x_hc": torch.zeros((2, 16, 4, 5120), dtype=torch.float32),
            "pre_mix": torch.zeros((2, 16, 4), dtype=torch.float32),
            "engram_lookup": torch.zeros((2, 2, 16, 6144), dtype=torch.bfloat16),
            "window_slots": torch.full((2, 16), -1, dtype=torch.int64),
            "window_indices": torch.full((2, 16, 128), -1, dtype=torch.int32),
            "c2a_compressed_slots": torch.full((2, 16), -1, dtype=torch.int64),
            "c1a_compressed_slots": torch.full((2, 16), -1, dtype=torch.int64),
            "token_to_req_indices": torch.full((2, 16), -1, dtype=torch.int32),
            "position_ids": torch.full((2, 16), -1, dtype=torch.int32),
            "query_start_loc": torch.zeros((2, 5), dtype=torch.int32),
            "c2a_index_block_table": torch.full((2, 4, 4), -1, dtype=torch.int32),
            "c1a_index_block_table": torch.full((2, 4, 4), -1, dtype=torch.int32),
            "state_block_table": torch.full((2, 4, 1), -1, dtype=torch.int32),
            "moe_num_tokens": torch.zeros((2,), dtype=torch.int32),
            "attention_num_tokens": torch.zeros((2,), dtype=torch.int32),
            "logit_row_indices": torch.full((2, 16), -1, dtype=torch.int32),
            "tap_row_indices": torch.full((2, 16), -1, dtype=torch.int32),
            "logits": torch.zeros((2, 16, 32), dtype=torch.float32),
            "sampled_ids": torch.zeros((2, 16, 8), dtype=torch.int32),
        }
    ]
    runner._fused_dspark_host_slots = [
        {
            "slot_ids": torch.full((2, 2), -1, dtype=torch.int32),
            "generations": torch.zeros((2, 2), dtype=torch.int32),
            "can_speculate": torch.zeros((2, 2), dtype=torch.int32),
            "window_ring_lens": torch.zeros((2, 2), dtype=torch.int32),
            "window_table": torch.full((2, 2, 16), -1, dtype=torch.int32),
            "c2a_index_block_table": torch.full((2, 2, 4), -1, dtype=torch.int32),
            "c1a_index_block_table": torch.full((2, 2, 4), -1, dtype=torch.int32),
            "propose_num_tokens": torch.zeros((2,), dtype=torch.int32),
            "moe_num_tokens": torch.zeros((2,), dtype=torch.int32),
            "attention_num_tokens": torch.zeros((2,), dtype=torch.int32),
            "seed_payload": torch.zeros((2, 2, 16), dtype=torch.int64),
            "accepted_ids": torch.full((2, 2, 6), -1, dtype=torch.int32),
            "accepted_counts": torch.zeros((2, 2), dtype=torch.int32),
            "active_widths": torch.zeros((2, 2), dtype=torch.int32),
        }
        for _ in range(2)
    ]
    runner._decode_bound_args = [(0,)]
    runner._fused_dspark_bound_args = [(0,), (1,)]
    runner.programs = {
        "decode": SimpleNamespace(compiled="decode_prog"),
        "decode_dspark": SimpleNamespace(compiled="fused_prog"),
    }
    runner._requests = {
        "req_greedy": RequestState(
            request_id="req_greedy",
            dp=0,
            state_slot=0,
            prompt_len=12,
            committed=15,
            optimistic_committed=15,
            device_seeded=True,
            engram_tail=(13, 12, 11),
            last_anchor_token=7,
        ),
        "req_stoch": RequestState(
            request_id="req_stoch",
            dp=1,
            state_slot=0,
            prompt_len=12,
            committed=15,
            optimistic_committed=15,
            device_seeded=False,
            engram_tail=(23, 22, 21),
            last_anchor_token=17,
        ),
    }
    runner.weights = SimpleNamespace(lookup_rows=lambda ids: torch.ones((ids.numel(), 5120), dtype=torch.bfloat16))
    committed_engram: list[tuple[str, int, list[int]]] = []
    runner.engram = SimpleNamespace(
        lookup=lambda toks, cap, start_pos=0, request_id=0, commit=True: torch.zeros((2, cap, 6144), dtype=torch.bfloat16),
        hash_ids=lambda toks, start_pos=0, request_id=0: (
            committed_engram.append((request_id, start_pos, list(toks))),
            torch.zeros((2, len(toks), 24), dtype=torch.int64),
        )[1],
        release=Mock(),
    )
    runner.dspark = SimpleNamespace(
        propose_wave=lambda wave: {rid: [1, 2, 3, 4, 5] for _dp, (rid, _s, _a, _p) in wave.items()},
        publish_context_wave=lambda wave, shards, window_rows=8: None,
    )

    class FakeHandle:
        def result(self):
            return None

    fused_submits: list[int] = []

    def fake_submit(prog, slot_id, *, config):
        if prog == "decode_prog":
            # req_greedy (dp=0): diverges immediately -> samples 9, consuming anchor 7 only.
            runner._decode_host_slots[0]["sampled_ids"][0, 0:6, 0] = torch.tensor([9, 2, 3, 4, 5, 6], dtype=torch.int32)
            # req_stoch (dp=1): logits peak on draft 1, draft 2, then bonus 14 -> consumes [17, 1, 2].
            runner._decode_host_slots[0]["logits"][1, :, :] = -20.0
            runner._decode_host_slots[0]["logits"][1, 0, 1] = 20.0
            runner._decode_host_slots[0]["logits"][1, 1, 2] = 20.0
            runner._decode_host_slots[0]["logits"][1, 2, 14] = 20.0
        elif prog == "fused_prog":
            fused_submits.append(slot_id)
        return FakeHandle()

    runner.worker = SimpleNamespace(submit=fake_submit)
    tables = {"window": (0, 1, 2), "c2a": (0, 1), "c1a": (0, 1, 2)}

    # Step N: mixed greedy + stochastic batch -> routed to fallback slot 0.
    step_n_batch = DecodeBatch(
        request_ids=["req_greedy", "req_stoch"],
        token_ids=torch.tensor([[7], [17]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([16, 16], dtype=torch.int64),
        block_ids_by_group=[tables, tables],
        cache_partitions=[0, 1],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0), SamplingParams(temperature=0.6, top_p=0.9, seed=7)],
        allow_device_greedy_sampling=False,
    )
    prep_n = runner.prepare_decode(step_n_batch, buffer_slot=0)
    assert isinstance(prep_n, PreparedFallbackSpeculativeSlot)

    # Step N+1 (pure greedy) prepares EARLY in slot 1 BEFORE Step N dispatches fallback -> sees device_seeded=True.
    # Include prefill_first_tokens (persisted on PD Decode after initial restore) with empty extension.pending
    # to verify re-prepare still requires a fresh host token after fallback clears device_seeded.
    runner.extension = SimpleNamespace(
        pending={},
        restore=lambda _batch: None,
        reset_partial_pages=lambda *_args, **_kwargs: None,
    )
    step_n1_early = DecodeBatch(
        request_ids=["req_greedy"],
        token_ids=torch.zeros((1, 1), dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([17], dtype=torch.int64),
        block_ids_by_group=[tables],
        cache_partitions=[0],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        allow_device_greedy_sampling=True,
        token_ids_from_predecessor=True,
        prefill_first_tokens=(("req_greedy", 7),),
    )
    prep_n1 = runner.prepare_decode(step_n1_early, buffer_slot=1)
    assert isinstance(prep_n1, PreparedFusedDSparkSlot)
    assert prep_n1.requires_host_token is False
    assert "req_greedy" in prep_n1.assumed_seeded_rids

    # Step N now runs fallback: updates engram_tail/last_anchor_token and clears device_seeded=False.
    pending_n = runner.dispatch_prepared_decode(step_n_batch, prep_n)
    res_n = runner.reclaim_prepared_decode(pending_n)
    assert res_n.accepted_token_ids[0] == [9]
    assert runner._requests["req_greedy"].device_seeded is False
    assert runner._requests["req_greedy"].committed == 16
    assert runner._requests["req_greedy"].engram_tail == (7, 13, 12)
    assert runner._requests["req_greedy"].last_anchor_token == 9
    assert runner._requests["req_stoch"].engram_tail == (2, 1, 17)
    assert runner._requests["req_stoch"].last_anchor_token == 14

    # Step N+1 dispatches with stale prepare metadata -> must raise StaleDecodeMetadata, never submit stale state.
    with pytest.raises(StaleDecodeMetadata, match="device_seeded"):
        runner.dispatch_prepared_decode(step_n1_early, prep_n1)
    assert fused_submits == []
    assert runner._requests["req_greedy"].device_seeded is False

    # ServingWorker retry path: bind host token [9], re-prepare slot 1, and re-dispatch -> seeds with (7, 13, 12)!
    step_n1_rebound = DecodeBatch(
        request_ids=["req_greedy"],
        token_ids=torch.tensor([[9]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([17], dtype=torch.int64),
        block_ids_by_group=[tables],
        cache_partitions=[0],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        allow_device_greedy_sampling=True,
        token_ids_from_predecessor=False,
        prefill_first_tokens=(("req_greedy", 7),),
    )
    prep_n1_fresh = runner.prepare_decode(step_n1_rebound, buffer_slot=1)
    assert isinstance(prep_n1_fresh, PreparedFusedDSparkSlot)
    assert prep_n1_fresh.requires_host_token is True
    assert "req_greedy" not in prep_n1_fresh.assumed_seeded_rids

    runner.dispatch_prepared_decode(step_n1_rebound, prep_n1_fresh)
    assert fused_submits == [1]
    seed_row = runner._fused_dspark_host_slots[1]["seed_payload"][0, 0]
    assert int(seed_row[0].item()) == 1
    assert int(seed_row[1].item()) == 9
    assert int(seed_row[3].item()) == 16
    assert seed_row[5:8].tolist() == [7, 13, 12]
    assert runner._requests["req_greedy"].device_seeded is True

    # Mixed-batch stale check: req_greedy was assumed seeded at prepare time while req_new was unseeded
    # (so requires_host_token=True), then req_greedy flips to device_seeded=False before dispatch ->
    # must STILL raise StaleDecodeMetadata without mutating req_new.
    runner._requests["req_new"] = RequestState(
        request_id="req_new",
        dp=1,
        state_slot=1,
        prompt_len=8,
        committed=8,
        optimistic_committed=8,
        device_seeded=False,
        engram_tail=(31, 30, 29),
    )
    mixed_batch = DecodeBatch(
        request_ids=["req_new", "req_greedy"],
        token_ids=torch.tensor([[4], [9]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([9, 17], dtype=torch.int64),
        block_ids_by_group=[tables, tables],
        cache_partitions=[1, 0],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0), SamplingParams(temperature=0.0, top_p=1.0)],
        allow_device_greedy_sampling=True,
        token_ids_from_predecessor=False,
    )
    prep_mixed = runner.prepare_decode(mixed_batch, buffer_slot=0)
    assert prep_mixed.requires_host_token is True
    assert prep_mixed.assumed_seeded_rids == frozenset({"req_greedy"})
    runner._requests["req_greedy"].device_seeded = False
    with pytest.raises(StaleDecodeMetadata, match="req_greedy"):
        runner.dispatch_prepared_decode(mixed_batch, prep_mixed)
    assert runner._requests["req_new"].device_seeded is False
    assert fused_submits == [1]


def test_a3_runner_hardening_lock_order_slot_retention_submit_failure_timing_and_cleanup(tmp_path, monkeypatch):
    """Cover lock-order deadlock avoidance, reset retention, submit failure rollback, timing OSError, and cleanup."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pypto_serving.config.types import DecodeBatch, ExecutorFatalError, SamplingParams
    from pypto_serving.model.deepseek_v41_a3 import engram as engram_mod
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        A3ModelRunner,
        RequestState,
        _wait_ordered_handles,
    )
    from pypto_serving.model.deepseek_v41_a3.device_views import await_all_results
    from pypto_serving.model.deepseek_v41_a3.timing import A3StepTimingTracker

    # 1. reserve_request must not hold _lock while calling _flush_quarantined_slots -> device_control().
    runner = object.__new__(A3ModelRunner)
    runner.dp_size = 1
    runner.tp_size = 1
    runner.ep_size = 1
    runner.request_slots = 1
    runner.fused_dspark = True
    runner.fused_dspark_max_reqs = 2
    runner.speculative = True
    runner.dspark = SimpleNamespace()
    runner.has_draft_cache = False
    runner.context_capacity = 2048
    runner.run_config = None
    runner.extension = None
    runner._lock = threading.RLock()
    runner._device_io_lock = threading.RLock()
    runner._requests = {}
    runner._free_slots = [[]]
    runner._slot_generations = [[1]]
    runner._quarantined_slots = [(0, 0)]
    runner._in_flight_prefill = None
    runner._in_flight_decode = {}
    runner._state_meta_shards = []
    runner.cache_pools = SimpleNamespace(reset_state_slot=Mock())

    io_acquired = threading.Event()
    allow_io_release = threading.Event()
    reserve_result: list[RequestState | None] = []

    def holder():
        with runner.device_control():
            io_acquired.set()
            # Acquire _lock while holding _device_io_lock: would deadlock if reserve_request held _lock!
            allow_io_release.wait(timeout=2.0)
            with runner._lock:
                pass

    t_holder = threading.Thread(target=holder)
    t_holder.start()
    assert io_acquired.wait(timeout=2.0)

    def reserver():
        reserve_result.append(runner.reserve_request("req_after_q", 0, 16))

    t_res = threading.Thread(target=reserver)
    t_res.start()
    allow_io_release.set()
    t_holder.join(timeout=2.0)
    t_res.join(timeout=2.0)
    assert not t_holder.is_alive() and not t_res.is_alive()
    assert reserve_result and reserve_result[0] is not None and reserve_result[0].state_slot == 0

    # 2. Failed quarantine reset retains failed + remaining slots for retry instead of dropping them.
    runner._free_slots = [[]]
    runner._quarantined_slots = [(0, 0), (0, 1)]
    calls = {"n": 0}

    def flaky_reset(dp, slot, *, tp_size):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient reset error")

    runner.cache_pools = SimpleNamespace(reset_state_slot=Mock(side_effect=ExecutorFatalError("fatal")))
    with pytest.raises(ExecutorFatalError):
        runner._flush_quarantined_slots(raise_on_error=False)
    assert runner._quarantined_slots == [(0, 0), (0, 1)]
    runner.cache_pools = SimpleNamespace(reset_state_slot=flaky_reset)
    with pytest.raises(RuntimeError, match="transient reset error"):
        runner._flush_quarantined_slots(drain_if_needed=False)
    assert runner._quarantined_slots == [(0, 0), (0, 1)]
    assert runner._free_slots == [[]]
    runner._flush_quarantined_slots(drain_if_needed=False)
    assert runner._quarantined_slots == []
    assert runner._free_slots == [[0, 1]]

    # 3. Fused worker.submit() failure preserves pending_device_seed, pending_partial_reset, and in_flight_steps.
    runner.c2a_table_pages = 4
    runner.c1a_table_pages = 4
    runner._timing = None
    runner._fused_dspark_host_slots = [
        {
            "slot_ids": torch.full((1, 2), -1, dtype=torch.int32),
            "generations": torch.zeros((1, 2), dtype=torch.int32),
            "can_speculate": torch.zeros((1, 2), dtype=torch.int32),
            "window_ring_lens": torch.zeros((1, 2), dtype=torch.int32),
            "window_table": torch.full((1, 2, 16), -1, dtype=torch.int32),
            "c2a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
            "c1a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
            "propose_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "moe_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "attention_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "seed_payload": torch.zeros((1, 2, 16), dtype=torch.int64),
        }
    ]
    runner._fused_dspark_bound_args = [(0,)]
    runner.programs = {"decode_dspark": SimpleNamespace(compiled="fused")}
    runner._requests = {
        "r_fail": RequestState(
            request_id="r_fail",
            dp=0,
            state_slot=0,
            prompt_len=8,
            committed=8,
            optimistic_committed=8,
            device_seeded=False,
            pending_device_seed=(42, 8, (3, 2, 1)),
            pending_partial_reset=(8, {"window": 0}),
        )
    }
    runner.worker = SimpleNamespace(submit=Mock(side_effect=RuntimeError("submit boom")))
    tables = {"window": (0, 1, 2), "c2a": (0, 1), "c1a": (0, 1, 2)}
    batch = DecodeBatch(
        request_ids=["r_fail"],
        token_ids=torch.tensor([[42]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([9], dtype=torch.int64),
        block_ids_by_group=[tables],
        cache_partitions=[0],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        allow_device_greedy_sampling=True,
    )
    prep = runner.prepare_decode(batch, buffer_slot=0)
    with pytest.raises(RuntimeError, match="submit boom"):
        runner.dispatch_prepared_decode(batch, prep)
    st = runner._requests["r_fail"]
    assert st.device_seeded is False
    assert st.pending_device_seed == (42, 8, (3, 2, 1))
    assert st.pending_partial_reset == (8, {"window": 0})
    assert st.in_flight_steps == 0

    # 4. _wait_ordered_handles awaits all handles even when primary fails, preserving primary error.
    awaited: list[str] = []
    h_primary = SimpleNamespace(result=lambda: (awaited.append("primary"), (_ for _ in ()).throw(RuntimeError("p")))[1])
    h_prod = SimpleNamespace(result=lambda: awaited.append("prod"))
    h_embed = SimpleNamespace(result=lambda: (awaited.append("embed"), (_ for _ in ()).throw(RuntimeError("e")))[1])
    with pytest.raises(RuntimeError, match="^p$"):
        _wait_ordered_handles(h_primary, h_prod, h_embed)
    assert awaited == ["primary", "prod", "embed"]

    # 5. close() still releases _engram_domain and closes worker even if _drain_in_flight fails.
    released = []
    runner._drain_in_flight = Mock(side_effect=RuntimeError("drain boom"))
    runner._engram_domain = SimpleNamespace(release=lambda: released.append("domain"))
    runner.worker = SimpleNamespace(close=lambda: released.append("worker"))
    with pytest.raises(RuntimeError, match="drain boom"):
        runner.close()
    assert released == ["domain", "worker"]
    assert runner._engram_domain is None

    # 6. A3StepTimingTracker catches OSError in record() and close() without failing inference.
    tracker = A3StepTimingTracker(role="decode", log_path=tmp_path / "timing.jsonl")
    broken_file = SimpleNamespace(
        write=Mock(side_effect=OSError("disk full")),
        flush=Mock(),
        close=Mock(side_effect=OSError("close boom")),
    )
    tracker._file.close()
    tracker._file = broken_file
    tracker.record("decode_fused", batch_size=1)
    assert tracker._file is None
    tracker._file = broken_file
    tracker.close()
    assert tracker._file is None

    # 7. await_all_results drains every future before surfacing the first failure.
    done_flags = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_fail = pool.submit(lambda: (_ for _ in ()).throw(RuntimeError("rank0 fail")))
        f_ok = pool.submit(lambda: done_flags.append("rank1_done"))
        with pytest.raises(RuntimeError, match="rank0 fail"):
            await_all_results([f_fail, f_ok])
    assert done_flags == ["rank1_done"]

    # 8. Engram checks tolerate missing torch.float8_e8m0fnu (PyTorch 2.6 compatibility)
    #    and reject mismatched compiled_rows from the kernel module.
    monkeypatch.delattr(engram_mod.torch, "float8_e8m0fnu", raising=False)
    fake_ckpt = SimpleNamespace(
        tensor_span=lambda name: (
            "shard.safetensors",
            0,
            (engram_mod.V41_A3_DEFAULTS.engram_num_embeddings[0 if "layers.1." in name else 1],
             engram_mod.V41_A3_DEFAULTS.engram_head_dim if name.endswith(".weight")
             else engram_mod.V41_A3_DEFAULTS.engram_head_dim // 32),
            torch.int8 if name.endswith(".weight") else torch.uint8,
        )
    )
    ws = engram_mod.EngramWindowSources(fake_ckpt, ranks=16, compiled_rows=engram_mod.ENGRAM_SHARD_ROWS * 16)
    assert "engram_scales" in ws._bindings
    with pytest.raises(ValueError, match="must match the forward compilation"):
        engram_mod.EngramWindowSources(fake_ckpt, ranks=16, compiled_rows=engram_mod.ENGRAM_SHARD_ROWS * 8)


def _make_stub_a3_runner(**overrides):
    """Build a complete stub A3ModelRunner covering every attribute assigned in __init__."""
    from pathlib import Path
    import threading
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner, PREFILL_CAPACITY

    runner = object.__new__(A3ModelRunner)
    defaults = {
        "model_dir": Path("."),
        "model_path": Path("."),
        "device_ids": (0,),
        "runtime": None,
        "runtime_config": None,
        "vocab_size": 32,
        "execution_role": "decode",
        "tp_size": 1,
        "dp_size": 1,
        "ep_size": 1,
        "engram_storage": "device",
        "device_engram_forward": True,
        "device_embedding": True,
        "phases": ("decode",),
        "num_speculative_tokens": 5,
        "speculative": True,
        "has_draft_cache": True,
        "fused_dspark": True,
        "fused_dspark_max_reqs": 2,
        "capture_decode_taps": True,
        "capture_prefill_tail": False,
        "prefill_capacity": PREFILL_CAPACITY,
        "decode_capacity": 16,
        "request_slots": 2,
        "packed_routed_weights": False,
        "_decode_device_embed": False,
        "context_capacity": 2048,
        "checkpoint": None,
        "attention_format": None,
        "groups": {},
        "_modules": {},
        "programs": {},
        "run_config": None,
        "weights": None,
        "engram": SimpleNamespace(
            commit_tokens=lambda *a, **kw: None,
            hash_ids=lambda *a, **kw: torch.zeros((2, 1, 24), dtype=torch.int64),
            release=lambda *a, **kw: None,
        ),
        "engram_window_sources": None,
        "cache_layout": None,
        "window_table_pages": 4,
        "shared_window": False,
        "c2a_table_pages": 4,
        "c1a_table_pages": 4,
        "_prefill_tap_rows": 128,
        "_decode_tap_rows": 16,
        "_decode_tap_slots": 2,
        "_prefill_engram_last_counts": torch.zeros((1,), dtype=torch.int32),
        "_prefill_host_slots": [],
        "_decode_host_slots": [],
        "_fused_dspark_host_slots": [],
        "dspark": SimpleNamespace(),
        "_engram_domain": None,
        "_engram_payload": None,
        "_engram_scales": None,
        "worker": None,
        "cache_pools": None,
        "_resident_args": {},
        "_prefill_scratch_args": {},
        "_decode_scratch_args": {},
        "_prefill_target_hidden_shards": [],
        "_decode_target_hidden_shards": [],
        "_prefill_engram_device_shards": [],
        "_decode_engram_device_shards": [],
        "_decode_engram_device_slots": [],
        "_target_embedding_shards": [],
        "_target_embedding_arg": None,
        "_draft_embedding_shards": [],
        "_draft_embedding_arg": None,
        "_decode_x_hc_device_slots": [],
        "_decode_pre_mix_device_slots": [],
        "_prefill_device_logits": None,
        "_decode_device_logits_slots": [],
        "_state_tokens_shards": [],
        "_state_meta_shards": [],
        "_fused_device_args": {},
        "_prefill_bound_args": [],
        "_prefill_device_logits_bound_args": [],
        "_decode_bound_args": [],
        "_decode_device_logits_bound_args": [],
        "_input_pack_bound_args": [],
        "_fused_dspark_bound_args": [],
        "_engram_device_bound_args": {"prefill": [], "decode": []},
        "_lock": threading.RLock(),
        "_device_io_lock": threading.RLock(),
        "_requests": {},
        "_free_slots": [[0, 1]],
        "_slot_generations": [[1, 1]],
        "_quarantined_slots": [],
        "_in_flight_prefill": None,
        "_in_flight_decode": {},
        "_timing": None,
        "extension": None,
        "cache_offload": None,
    }
    defaults.update(overrides)
    for key, val in defaults.items():
        setattr(runner, key, val)
    return runner


def test_fused_dspark_fifth_row_and_resident_slot_are_independent():
    from pypto_serving.config.types import DecodeBatch
    from pypto_serving.model.deepseek_v41_a3.lib_loader import fused_dspark_max_reqs, select_fused_dspark_capacity
    from pypto_serving.model.deepseek_v41_a3.npu_runner import PreparedFusedDSparkSlot, RequestState

    capacity = select_fused_dspark_capacity(32, tp_size=1)
    runner = _make_stub_a3_runner(request_slots=32, decode_capacity=capacity,
                                  fused_dspark_max_reqs=fused_dspark_max_reqs(capacity, tp_size=1))
    runner._fused_dspark_host_slots = [runner._alloc_fused_dspark_host_slot()]
    ids = [str(i) for i in (2, 7, 13, 21, 31)]
    runner._requests = {i: RequestState(i, 0, int(i), 4, committed=4, device_seeded=True) for i in ids}
    for count in (5, 1):
        batch = DecodeBatch(request_ids=ids[:count], token_ids=torch.ones(count, dtype=torch.int64),
                            hidden_states=None, seq_lens=torch.full((count,), 5), block_ids=[],
                            block_ids_by_group=[{"window": (0, 1), "c2a": (0,), "c1a": (0,)}] * count,
                            cache_partitions=[0] * count, allow_device_greedy_sampling=True)
        assert isinstance(runner.prepare_decode(batch, buffer_slot=0), PreparedFusedDSparkSlot)
        buf = runner._fused_dspark_host_slots[0]
        assert buf["slot_ids"][0].tolist() == list(map(int, ids[:count])) + [-1] * (5 - count)
        assert buf["attention_num_tokens"][0] == 6 * count
        assert buf["propose_num_tokens"][0] == 5 * count


@pytest.mark.parametrize("slots,rows,width", [(2, 16, 2), (4, 32, 4), (64, 80, 12)])
def test_tp2_fused_decode_stages_both_peers_and_commits_once(slots, rows, width):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pypto_serving.config.types import DecodeBatch, SamplingParams
    from pypto_serving.model.deepseek_v41_a3.lib_loader import fused_dspark_max_reqs, select_fused_dspark_capacity

    assert select_fused_dspark_capacity(slots, tp_size=2) == rows
    assert fused_dspark_max_reqs(rows, tp_size=2) == width
    runner = _make_stub_a3_runner(
        tp_size=2, dp_size=8, ep_size=16, request_slots=slots, decode_capacity=rows,
        fused_dspark_max_reqs=width, vocab_size=129280, worker=Mock(), cache_pools=Mock(),
        _free_slots=[list(reversed(range(slots))) for _ in range(8)], _slot_generations=[[2] * slots for _ in range(8)],
        programs={"decode_dspark": SimpleNamespace(compiled="fused")}, _fused_dspark_bound_args=[("slot0",)],
    )
    buf = runner._alloc_fused_dspark_host_slot()
    runner._fused_dspark_host_slots = [buf]
    ids = [str(i) for i in range(width)]
    for rid in ids:
        runner.reserve_request(rid, 7, 130)
        runner.seed_handoff_request(rid, list(range(130)), first_token=40)
    runner._requests["0"].pending_partial_reset = (130, {"window": 7, "c2a": 5, "c1a": 9})
    batch = DecodeBatch(
        request_ids=ids, token_ids=torch.full((width,), 40), hidden_states=None,
        seq_lens=torch.full((width,), 131), block_ids=[], cache_partitions=[7] * width,
        block_ids_by_group=[{"window": [6, 7], "c2a": [5], "c1a": [8, 9]}] * width,
        sampling_params=[SamplingParams(temperature=1.0, top_p=1.0, seed=i) for i in range(width)],
        allow_device_greedy_sampling=True,
    )
    pending = runner.dispatch_prepared_decode(batch, runner.prepare_decode(batch, buffer_slot=0))
    for key in ("slot_ids", "generations", "seed_payload", "sampling_seeds", "window_table",
                "c1a_index_block_table", "c2a_index_block_table", "attention_num_tokens", "propose_num_tokens"):
        assert torch.equal(buf[key][14], buf[key][15]), key
    assert buf["slot_ids"][15, 0] == slots - 1
    assert buf["slot_ids"][:14].eq(-1).all()
    assert buf["seed_payload"][15, 0, 8:14].tolist() == [7, 2, 5, 65, 9, 2]
    assert buf["attention_num_tokens"][15] == width * 6
    assert buf["propose_num_tokens"][15] == width * 5
    buf["active_widths"][14].fill_(6)
    buf["accepted_counts"][14].fill_(2)
    buf["accepted_ids"][14, :, :2] = torch.tensor([41, 42])
    result = runner.reclaim_prepared_decode(pending)
    assert result.accepted_token_ids == [[41, 42]] * width
    assert all(runner._requests[rid].committed == 132 for rid in ids)
    runner._state_meta_shards = [SimpleNamespace(data_ptr=1) for _ in range(16)]
    runner._state_tokens_shards = runner._state_meta_shards
    runner._seed_device_slot(runner._requests["0"], 42, 132, (41, 40, 129))
    runner._reset_slot_hardware(7, slots - 1, torch.zeros(16, dtype=torch.int32))
    writes = runner.worker.copy_to.call_args_list
    assert sorted(c.kwargs["worker_id"] for c in writes) == [14, 14, 14, 15, 15, 15]
    assert all(c.kwargs["dst_offset"] == (slots - 1) * c.args[2] for c in writes)


def test_stub_a3_runner_covers_init_attributes():
    """Guard against drift between A3ModelRunner.__init__ attributes and unit-test stubs."""
    import ast
    import inspect
    import textwrap

    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner

    tree = ast.parse(textwrap.dedent(inspect.getsource(A3ModelRunner.__init__)))
    init_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    init_attrs.add(target.attr)
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                init_attrs.add(target.attr)

    stub = _make_stub_a3_runner()
    missing = sorted(attr for attr in init_attrs if not hasattr(stub, attr))
    assert missing == [], f"Stub A3ModelRunner is missing __init__ attributes: {missing}"


def test_pd_decode_direct_recycled_slot_requires_seed_before_reuse():
    """Directly recycled PD decode slots must bump generation and block unseeded fused reuse."""
    from types import SimpleNamespace

    from pypto_serving.config.types import DecodeBatch, SamplingParams, StaleDecodeMetadata

    runner = _make_stub_a3_runner(
        phases=("decode",),
        extension=SimpleNamespace(
            pending={},
            restore=lambda _batch: None,
            release_request=lambda _rid: None,
        ),
        programs={"decode_dspark": SimpleNamespace(compiled="fused")},
        _fused_dspark_bound_args=[(0,)],
        _fused_dspark_host_slots=[
            {
                "slot_ids": torch.full((1, 2), -1, dtype=torch.int32),
                "generations": torch.zeros((1, 2), dtype=torch.int32),
                "can_speculate": torch.zeros((1, 2), dtype=torch.int32),
                "window_ring_lens": torch.zeros((1, 2), dtype=torch.int32),
                "window_table": torch.full((1, 2, 16), -1, dtype=torch.int32),
                "c2a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
                "c1a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
                "propose_num_tokens": torch.zeros((1,), dtype=torch.int32),
                "moe_num_tokens": torch.zeros((1,), dtype=torch.int32),
                "attention_num_tokens": torch.zeros((1,), dtype=torch.int32),
                "seed_payload": torch.zeros((1, 2, 16), dtype=torch.int64),
            }
        ],
        worker=SimpleNamespace(submit=lambda *_a, **_kw: SimpleNamespace(result=lambda: None)),
    )
    # Reserve slot 0 for req1, mark it seeded, then release via PD direct-recycle path.
    st1 = runner.reserve_request("req1", 0, 16)
    assert st1 is not None and st1.state_slot == 0 and st1.generation == 1
    st1.mark_seeded(5, (3, 2, 1))
    runner.release(("req1",))
    assert runner._free_slots == [[0, 1]]
    assert runner._slot_generations == [[2, 1]]

    # Reuse slot 0 for req2 without calling seed_handoff_request() or providing a host token:
    # fused dispatch MUST reject it via StaleDecodeMetadata rather than running stale hardware state.
    st2 = runner.reserve_request("req2", 0, 16)
    assert st2 is not None and st2.state_slot == 0 and st2.generation == 2
    assert st2.device_seeded is False
    tables = {"window": (0, 1, 2), "c2a": (0, 1), "c1a": (0, 1, 2)}
    unseeded_batch = DecodeBatch(
        request_ids=["req2"],
        token_ids=torch.zeros((1, 1), dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([17], dtype=torch.int64),
        block_ids_by_group=[tables],
        cache_partitions=[0],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        allow_device_greedy_sampling=True,
        token_ids_from_predecessor=True,
    )
    prep_unseeded = runner.prepare_decode(unseeded_batch, buffer_slot=0)
    assert prep_unseeded.requires_host_token is True
    with pytest.raises(StaleDecodeMetadata, match="req2"):
        runner.dispatch_prepared_decode(unseeded_batch, prep_unseeded)

    # Once seeded via seed_handoff_request(), dispatch writes seed_payload with bumped generation=2.
    runner.seed_handoff_request("req2", [10, 11, 12], first_token=13)
    runner.dispatch_prepared_decode(unseeded_batch, prep_unseeded)
    seed_row = runner._fused_dspark_host_slots[0]["seed_payload"][0, 0]
    assert int(seed_row[0].item()) == 1
    assert int(seed_row[1].item()) == 13
    assert int(seed_row[2].item()) == 2
    assert int(seed_row[3].item()) == 3
    assert seed_row[5:8].tolist() == [12, 11, 10]


def test_a3_can_defer_finished_release_guards():
    """Verify executor and runner guard conditions for async finished-request release."""
    from pypto_serving.config.types import DecodeBatch
    from pypto_serving.model.deepseek_v41_a3.npu_runner import RequestState

    runner = _make_stub_a3_runner(phases=("decode",))
    st_a = runner.reserve_request("req_a", 0, 8)
    st_b = runner.reserve_request("req_b", 0, 8)
    assert st_a is not None and st_b is not None

    executor = DeepSeekV41A3PyptoExecutor(
        execution_role="decode",
        num_speculative_tokens=5,
        tp_size=1,
        dp_size=16,
        engram_storage="device",
    )
    executor._runners["m"] = runner

    batch_b = DecodeBatch(
        request_ids=["req_b"],
        token_ids=torch.tensor([[1]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([9], dtype=torch.int64),
        block_ids=[],
        block_ids_by_group=[{"window": (0,), "c2a": (0,), "c1a": (0,)}],
        cache_partitions=[0],
    )
    assert executor.can_defer_finished_release(["req_a"], batch_b) is True
    # Overlapping request ID is rejected.
    assert executor.can_defer_finished_release(["req_b"], batch_b) is False
    # Overlapping (dp, state_slot) ownership is rejected defensively.
    runner._requests["req_dup"] = RequestState(
        "req_dup", dp=st_b.dp, state_slot=st_b.state_slot, prompt_len=8
    )
    assert executor.can_defer_finished_release(["req_dup"], batch_b) is False
    # Missing quarantine state without PD decode direct recycle falls back to sync release.
    del runner._quarantined_slots
    assert executor.can_defer_finished_release(["req_a"], batch_b) is False


@pytest.mark.parametrize("pd_decode,joining", [(True, True), (True, False), (False, False)])
def test_worker_defers_a3_finished_release_without_breaking_two_slot_overlap(pd_decode, joining):
    """Finished requests on A3 split decode release on the FIFO output lane without stalling step N+1."""
    from queue import Queue
    import threading
    from types import SimpleNamespace

    from pypto_serving.config.types import ModelConfig, RuntimeConfig, RuntimeModel
    from pypto_serving.model.deepseek_v41_a3.npu_runner import PreparedFusedDSparkSlot
    from pypto_serving.serving.server.ipc import (
        DecodeRequest,
        NewRequestData,
        ReleaseResult,
        ShutdownCommand,
        StepCommand,
        StepResult,
        decode_result,
        encode_command,
    )
    from pypto_serving.serving.server.serving_worker import WorkerProcess

    def _slot_bufs():
        return {
            "slot_ids": torch.full((1, 2), -1, dtype=torch.int32),
            "generations": torch.zeros((1, 2), dtype=torch.int32),
            "can_speculate": torch.zeros((1, 2), dtype=torch.int32),
            "window_ring_lens": torch.zeros((1, 2), dtype=torch.int32),
            "window_table": torch.full((1, 2, 16), -1, dtype=torch.int32),
            "c2a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
            "c1a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
            "propose_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "moe_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "attention_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "seed_payload": torch.zeros((1, 2, 16), dtype=torch.int64),
            "accepted_counts": torch.zeros((1, 2), dtype=torch.int32),
            "active_widths": torch.zeros((1, 2), dtype=torch.int32),
            "accepted_ids": torch.zeros((1, 2, 6), dtype=torch.int32),
        }

    step1_dispatched = threading.Event()
    step2_dispatched = threading.Event()
    finish_step1 = threading.Event()
    finish_step2 = threading.Event()
    dispatched_slots: list[int] = []
    ext_released: list[str] = []
    state_resets: list[tuple[int, int]] = []

    class FakeHandle:
        def __init__(self, gate: threading.Event):
            self._gate = gate

        def result(self):
            assert self._gate.wait(timeout=5)

    host_slots = [_slot_bufs(), _slot_bufs()]

    def submit(_prog, slot_id, *, config=None):
        dispatched_slots.append(slot_id)
        buf = host_slots[slot_id]
        if len(dispatched_slots) == 1:
            buf["active_widths"][0, 0] = 6
            buf["accepted_counts"][0, 0] = 1
            buf["accepted_ids"][0, 0, 0] = 101
            buf["active_widths"][0, 1] = 6
            buf["accepted_counts"][0, 1] = 1
            buf["accepted_ids"][0, 1, 0] = 201
            step1_dispatched.set()
            return FakeHandle(finish_step1)
        buf["active_widths"][0, 0] = 6
        buf["accepted_counts"][0, 0] = 1
        buf["accepted_ids"][0, 0, 0] = 202
        step2_dispatched.set()
        return FakeHandle(finish_step2)

    extension = (
        SimpleNamespace(
            _state_lock=threading.Lock(),
            pending={},
            restore=lambda _batch: None,
            release_request=lambda rid: ext_released.append(rid),
        )
        if pd_decode
        else None
    )
    runner = _make_stub_a3_runner(
        phases=("decode",) if pd_decode else ("prefill", "decode"),
        extension=extension,
        has_draft_cache=False,
        programs={"decode_dspark": SimpleNamespace(compiled="fused")},
        _fused_dspark_bound_args=[(0,), (1,)],
        _fused_dspark_host_slots=host_slots,
        _state_meta_shards=[],
        cache_pools=SimpleNamespace(
            reset_state_slot=lambda dp, slot, tp_size: state_resets.append((dp, slot)),
        ),
        worker=SimpleNamespace(submit=submit, close=lambda: None),
    )
    st_a = runner.reserve_request("req_a", 0, 4)
    st_b = runner.reserve_request("req_b", 0, 4)
    assert st_a is not None and st_b is not None
    runner.seed_handoff_request("req_a", [1, 2, 3, 4], first_token=10)
    runner.seed_handoff_request("req_b", [5, 6, 7, 8], first_token=20)
    st_a.mark_seeded(10, (4, 3, 2))
    st_b.mark_seeded(20, (8, 7, 6))

    executor = DeepSeekV41A3PyptoExecutor(
        execution_role="decode" if pd_decode else "mixed",
        num_speculative_tokens=5,
        tp_size=1,
        dp_size=16,
        engram_storage="device",
    )
    executor._runners["m"] = runner
    assert executor.supports_async_finished_release is True

    cfg = ModelConfig(
        model_id="m",
        architecture="DeepseekV41ForCausalLM",
        vocab_size=1024,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        torch_dtype="bfloat16",
    )
    runtime_model = RuntimeModel(
        config=cfg,
        runtime=RuntimeConfig(max_batch_size=2, max_seq_len=1024, page_size=128),
        embed_tokens=torch.empty((0, 16)),
        final_norm_weight=torch.empty(0),
        lm_head=torch.empty((0, 16)),
    )

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._decode_metrics = None
    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue = Queue()
    worker.output_queue = Queue()
    worker.profile_output_queue = None
    worker.executor = executor
    worker.sampler = SimpleNamespace(release_requests=lambda _ids: None)
    worker.model_record = SimpleNamespace(runtime_model=runtime_model, tokenizer=None, config=cfg)
    worker._req_cache = {
        "req_a": NewRequestData("req_a", [1, 2, 3, 4], 0.0, 1.0, None),
        "req_b": NewRequestData("req_b", [5, 6, 7, 8], 0.0, 1.0, None),
    }
    worker._last_tokens = {"req_a": [10], "req_b": [20]}
    worker._page_tables = {}
    worker._accepted_output_lengths = {"req_a": 1, "req_b": 1}
    registrations = []
    if joining:
        from pypto_serving.pd.worker import Services

        reg = worker._req_cache.pop("req_b")
        reg.initialize_from_cache = True
        reg.initial_output_tokens, reg.initial_output_token_ids = 1, (20,)
        registrations.append(reg)
        worker._last_tokens.pop("req_b")
        worker._accepted_output_lengths.pop("req_b")
        worker._batch_builder = Services.wrap_batch(
            SimpleNamespace(lookup=worker._req_cache.__getitem__), worker._batch_builder)
        st_b.stage_handoff_seed(20, 4, (8, 7, 6))

    tables = {"window": [0, 1], "c2a": [0], "c1a": [0, 1]}
    thread = threading.Thread(target=worker.busy_loop, daemon=True)
    thread.start()
    try:
        worker.input_queue.put(
            encode_command(
                StepCommand(
                    new_requests=[],
                    prefill_requests=[],
                    decode_requests=[
                        DecodeRequest("req_a", -1, 5, [], block_ids_by_group=tables, cache_partition=0),
                        DecodeRequest("req_b", -1, 5, [], block_ids_by_group=tables, cache_partition=0),
                    ][:1 if joining else 2],
                    finished_request_ids=[],
                    step_id=1,
                )
            )
        )
        assert step1_dispatched.wait(timeout=5)

        item = NewRequestData("new", [1], 0, 1, None, initialize_from_cache=True, initial_output_token_ids=(42,))
        join = SimpleNamespace(new_requests=[item], finished_request_ids=[])
        batch = SimpleNamespace(request_ids=["new"], prefill_first_tokens=[("new", 42)],
                                constraint_states={}, stop_token_masks={})
        work = SimpleNamespace(prepared=PreparedFusedDSparkSlot(0, ()), batch=batch)
        assert worker._can_overlap_decode_join(join, work) is pd_decode
        batch.prefill_first_tokens = []
        assert not worker._can_overlap_decode_join(join, work)

        # The handoff must initialize req_b even when req_a is still being reclaimed.
        worker.input_queue.put(
            encode_command(
                StepCommand(
                    new_requests=registrations,
                    prefill_requests=[],
                    decode_requests=[
                        DecodeRequest("req_b", 20 if joining else -1, 5 if joining else 11, [],
                                      block_ids_by_group=tables, cache_partition=0),
                    ],
                    finished_request_ids=["req_a"],
                    step_id=2,
                )
            )
        )
        assert step2_dispatched.wait(timeout=5), (
            "Step 2 stalled waiting for Step 1 reclaim instead of deferring req_a release"
        )
        assert dispatched_slots == [1, 0]
        if joining:
            assert worker._accepted_output_lengths["req_b"] == 1
        assert "req_a" in runner._requests  # Deferred until Step 1 completes on output lane.

        finish_step1.set()
        res1 = decode_result(worker.output_queue.get(timeout=5))
        assert isinstance(res1, StepResult) and res1.step_id == 1 and res1.error is None
        assert res1.new_tokens == ({"req_a": [101]} if joining else {"req_a": [101], "req_b": [201]})

        rel = decode_result(worker.output_queue.get(timeout=5))
        assert isinstance(rel, ReleaseResult) and rel.step_id == 2
        assert list(rel.request_ids) == ["req_a"]
        assert "req_a" not in runner._requests
        if pd_decode:
            assert ext_released == ["req_a"]
            assert st_a.state_slot in runner._free_slots[0]
            assert state_resets == []
        else:
            assert runner._quarantined_slots == [(0, st_a.state_slot)]
            assert state_resets == []  # Did not drain Step 2 to reset hardware.

        finish_step2.set()
        res2 = decode_result(worker.output_queue.get(timeout=5))
        assert isinstance(res2, StepResult) and res2.step_id == 2 and res2.error is None
        assert res2.new_tokens == {"req_b": [202]}
        if joining:
            assert worker._accepted_output_lengths["req_b"] == 2
        if not pd_decode:
            assert runner._quarantined_slots == []
            assert state_resets == [(0, st_a.state_slot)]
            assert st_a.state_slot in runner._free_slots[0]
    finally:
        finish_step1.set()
        finish_step2.set()
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_non_fused_async_decode_release_quarantines_while_unrelated_in_flight():
    """Non-speculative 2-slot async decode also quarantines released slots without stalling in-flight decode."""
    import threading
    from types import SimpleNamespace

    from pypto_serving.config.types import DecodeBatch

    state_resets: list[tuple[int, int]] = []
    finish_b = threading.Event()

    class FakeHandle:
        def result(self):
            assert finish_b.wait(timeout=5)

    runner = _make_stub_a3_runner(
        fused_dspark=False,
        speculative=False,
        phases=("prefill", "decode"),
        dp_size=1,
        tp_size=1,
        ep_size=1,
        request_slots=2,
        decode_capacity=4,
        vocab_size=4,
        extension=None,
        has_draft_cache=False,
        programs={"decode": SimpleNamespace(compiled="decode_prog")},
        _decode_bound_args=[(0,), (1,)],
        _decode_device_embed=False,
        device_engram_forward=False,
        weights=SimpleNamespace(lookup_rows=lambda ids: torch.ones((ids.numel(), 5120), dtype=torch.bfloat16)),
        engram=SimpleNamespace(
            lookup=lambda toks, cap, start_pos=0, request_id=0: torch.zeros((2, cap, 6144), dtype=torch.bfloat16),
            release=lambda _rid: None,
        ),
        cache_pools=SimpleNamespace(
            reset_state_slot=lambda dp, slot, tp_size: state_resets.append((dp, slot)),
        ),
    )
    runner._decode_host_slots = [runner._alloc_decode_host_slot(), runner._alloc_decode_host_slot()]

    def submit(_prog, slot_id, *, config=None):
        runner._decode_host_slots[slot_id]["sampled_ids"][0, 0, 0] = 2
        return FakeHandle()

    runner.worker = SimpleNamespace(submit=submit, close=lambda: None)
    st_a = runner.reserve_request("req_a", 0, 4)
    st_b = runner.reserve_request("req_b", 0, 4)
    assert st_a is not None and st_b is not None
    st_b.committed = 4

    batch_b = DecodeBatch(
        request_ids=["req_b"],
        token_ids=torch.tensor([[3]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([5], dtype=torch.int64),
        block_ids=[],
        block_ids_by_group=[{"window": (0,), "c2a": (0,), "c1a": (0,)}],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )
    prep = runner.prepare_decode(batch_b, buffer_slot=0)
    pending = runner.dispatch_prepared_decode(batch_b, prep)

    # Releasing disjoint req_a while req_b is in flight must NOT block on finish_b.
    runner.release(["req_a"])
    assert runner._quarantined_slots == [(0, st_a.state_slot)]
    assert state_resets == []

    finish_b.set()
    res = runner.reclaim_prepared_decode(pending)
    assert res.sampled_token_ids.tolist() == [2]
    assert runner._quarantined_slots == []
    assert state_resets == [(0, st_a.state_slot)]
    assert st_a.state_slot in runner._free_slots[0]


def test_reclaim_preserves_decode_output_when_quarantine_reset_fails():
    """Recoverable reset errors for retired slots must not discard an intact decode output."""
    from types import SimpleNamespace

    from pypto_serving.config.types import DecodeBatch

    def failing_reset(_dp, _slot, *, tp_size):
        raise RuntimeError("transient control reset failure")

    # 1. Non-fused reclaim path
    runner = _make_stub_a3_runner(
        fused_dspark=False,
        speculative=False,
        phases=("prefill", "decode"),
        dp_size=1,
        tp_size=1,
        ep_size=1,
        request_slots=2,
        decode_capacity=4,
        vocab_size=4,
        extension=None,
        has_draft_cache=False,
        programs={"decode": SimpleNamespace(compiled="decode_prog")},
        _decode_bound_args=[(0,), (1,)],
        _decode_device_embed=False,
        device_engram_forward=False,
        weights=SimpleNamespace(lookup_rows=lambda ids: torch.ones((ids.numel(), 5120), dtype=torch.bfloat16)),
        engram=SimpleNamespace(
            lookup=lambda toks, cap, start_pos=0, request_id=0: torch.zeros((2, cap, 6144), dtype=torch.bfloat16),
            release=lambda _rid: None,
        ),
        cache_pools=SimpleNamespace(reset_state_slot=failing_reset),
    )
    runner._decode_host_slots = [runner._alloc_decode_host_slot(), runner._alloc_decode_host_slot()]

    def submit(_prog, slot_id, *, config=None):
        runner._decode_host_slots[slot_id]["sampled_ids"][0, 0, 0] = 3
        return SimpleNamespace(result=lambda: None)

    runner.worker = SimpleNamespace(submit=submit, close=lambda: None)
    st_a = runner.reserve_request("req_a", 0, 4)
    st_b = runner.reserve_request("req_b", 0, 4)
    assert st_a is not None and st_b is not None
    st_b.committed = 4

    batch_b = DecodeBatch(
        request_ids=["req_b"],
        token_ids=torch.tensor([[1]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([5], dtype=torch.int64),
        block_ids=[],
        block_ids_by_group=[{"window": (0,), "c2a": (0,), "c1a": (0,)}],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )
    prep = runner.prepare_decode(batch_b, buffer_slot=0)
    pending = runner.dispatch_prepared_decode(batch_b, prep)
    runner.release(["req_a"])
    assert runner._quarantined_slots == [(0, st_a.state_slot)]

    res = runner.reclaim_prepared_decode(pending)
    assert res.sampled_token_ids.tolist() == [3]
    assert runner._quarantined_slots == [(0, st_a.state_slot)]
    assert st_a.state_slot not in runner._free_slots[0]

    # 2. Fused DSpark reclaim path
    fused_buf = {
        "slot_ids": torch.full((1, 2), -1, dtype=torch.int32),
        "generations": torch.zeros((1, 2), dtype=torch.int32),
        "can_speculate": torch.zeros((1, 2), dtype=torch.int32),
        "window_ring_lens": torch.zeros((1, 2), dtype=torch.int32),
        "window_table": torch.full((1, 2, 16), -1, dtype=torch.int32),
        "c2a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
        "c1a_index_block_table": torch.full((1, 2, 4), -1, dtype=torch.int32),
        "propose_num_tokens": torch.zeros((1,), dtype=torch.int32),
        "moe_num_tokens": torch.zeros((1,), dtype=torch.int32),
        "attention_num_tokens": torch.zeros((1,), dtype=torch.int32),
        "seed_payload": torch.zeros((1, 2, 16), dtype=torch.int64),
        "accepted_counts": torch.zeros((1, 2), dtype=torch.int32),
        "active_widths": torch.zeros((1, 2), dtype=torch.int32),
        "accepted_ids": torch.zeros((1, 2, 6), dtype=torch.int32),
    }
    fused_buf["active_widths"][0, 0] = 6
    fused_buf["accepted_counts"][0, 0] = 2
    fused_buf["accepted_ids"][0, 0, :2] = torch.tensor([11, 12], dtype=torch.int32)
    fused_runner = _make_stub_a3_runner(
        phases=("prefill", "decode"),
        extension=None,
        has_draft_cache=False,
        programs={"decode_dspark": SimpleNamespace(compiled="fused")},
        _fused_dspark_bound_args=[(0,)],
        _fused_dspark_host_slots=[fused_buf],
        _state_meta_shards=[],
        cache_pools=SimpleNamespace(reset_state_slot=failing_reset),
        worker=SimpleNamespace(submit=lambda *_a, **_kw: SimpleNamespace(result=lambda: None)),
    )
    f_a = fused_runner.reserve_request("req_a", 0, 4)
    f_b = fused_runner.reserve_request("req_b", 0, 4)
    assert f_a is not None and f_b is not None
    fused_runner.seed_handoff_request("req_b", [1, 2, 3, 4], first_token=10)
    f_b.mark_seeded(10, (4, 3, 2))
    fused_prep = fused_runner.prepare_decode(batch_b, buffer_slot=0)
    fused_pending = fused_runner.dispatch_prepared_decode(batch_b, fused_prep)
    fused_runner.release(["req_a"])
    fused_res = fused_runner.reclaim_prepared_decode(fused_pending)
    assert fused_res.accepted_token_ids == [[11, 12]]
    assert fused_runner._quarantined_slots == [(0, f_a.state_slot)]
    assert f_a.state_slot not in fused_runner._free_slots[0]


def test_nonblocking_quarantine_flush_does_not_drain_newly_submitted_decode():
    """drain_if_needed=False must not wait on a decode submitted right before acquiring _device_io_lock."""
    from types import SimpleNamespace

    resets: list[tuple[int, int]] = []
    drained: list[str] = []

    class RacingIOLock:
        def __enter__(self):
            # Simulate a disjoint decode C submitting between the pre-check and acquiring _device_io_lock.
            runner._in_flight_decode[1] = SimpleNamespace(
                batch=SimpleNamespace(request_ids=["req_c"]),
                handle=SimpleNamespace(
                    result=lambda: (_ for _ in ()).throw(AssertionError("must not drain new decode"))
                ),
                producer_handle=None,
                embed_handle=None,
            )
            return self

        def __exit__(self, *_exc):
            return False

    runner = _make_stub_a3_runner(
        phases=("prefill", "decode"),
        extension=None,
        _device_io_lock=RacingIOLock(),
        _quarantined_slots=[(0, 0)],
        _free_slots=[[1]],
        cache_pools=SimpleNamespace(reset_state_slot=lambda dp, slot, tp_size: resets.append((dp, slot))),
    )
    runner._drain_in_flight = lambda **_kw: drained.append("drained")

    runner._flush_quarantined_slots(drain_if_needed=False)
    assert drained == []
    assert resets == []
    assert runner._quarantined_slots == [(0, 0)]
    assert runner._free_slots == [[1]]


def test_pd_extension_restore_is_atomic_on_validation_and_seed_failure():
    """A3Extension.restore() must preserve unseeded pending entries on validation or seed errors."""
    import threading
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41_a3.pd_adapter import A3Extension

    ext = object.__new__(A3Extension)
    ext._state_lock = threading.Lock()
    ext.pending = {"req_1": (1, 2), "req_2": (3, 4), "req_3": (5, 6)}
    seeded: list[tuple[str, tuple[int, ...], int]] = []
    fail_once = {"req_2": True}

    def seed_handoff_request(rid, tokens, *, first_token=None):
        if fail_once.get(rid):
            fail_once[rid] = False
            raise RuntimeError("transient seed error")
        seeded.append((rid, tokens, first_token))

    ext.runner = SimpleNamespace(seed_handoff_request=seed_handoff_request)

    # 1. Missing handoff token for req_2 must not pop req_1.
    bad_batch = SimpleNamespace(
        request_ids=["req_1", "req_2"],
        prefill_first_tokens=(("req_1", 10),),
    )
    with pytest.raises(ValueError, match="committed initial handoff"):
        ext.restore(bad_batch)
    assert ext.pending == {"req_1": (1, 2), "req_2": (3, 4), "req_3": (5, 6)}
    assert seeded == []

    # 2. Mid-batch seed failure keeps failed and subsequent entries in pending for retry.
    good_batch = SimpleNamespace(
        request_ids=["req_1", "req_2", "req_3"],
        prefill_first_tokens=(("req_1", 10), ("req_2", 20), ("req_3", 30)),
    )
    with pytest.raises(RuntimeError, match="transient seed error"):
        ext.restore(good_batch)
    assert seeded == [("req_1", (1, 2), 10)]
    assert ext.pending == {"req_2": (3, 4), "req_3": (5, 6)}

    # 3. Retry completes remaining entries without double-seeding req_1.
    ext.restore(good_batch)
    assert seeded == [("req_1", (1, 2), 10), ("req_2", (3, 4), 20), ("req_3", (5, 6), 30)]
    assert ext.pending == {}


def test_pd_reserve_state_rejects_stale_state_released_or_replaced_before_pending():
    """reserve_state must not publish stale pending prompts or release a newer reservation."""
    import threading

    from pypto_serving.model.deepseek_v41_a3.pd_adapter import A3Extension

    def _make_ext(runner):
        ext = object.__new__(A3Extension)
        ext.runner = runner
        ext._state_lock = threading.Lock()
        ext.ready_states = {}
        ext.pending = {}
        runner.extension = ext
        return ext

    # 1. Concurrent release before pending publication: must raise and leave pending empty.
    runner1 = _make_stub_a3_runner(phases=("decode",), fused_dspark=False)
    ext1 = _make_ext(runner1)
    ext1.reset_partial_pages = lambda *_a, **_kw: runner1.release(("req_a",))
    with pytest.raises(RuntimeError, match="released before handoff registration"):
        ext1.handle(
            "reserve_state",
            {"request": "req_a", "tokens": [1, 2, 3], "prompt_len": 3, "partition": 0, "tail_blocks": {}},
        )
    assert ext1.pending == {}
    assert "req_a" not in runner1._requests
    assert runner1._free_slots == [[0, 1]]

    # 2. Concurrent release + re-reservation with newer state/generation: must not overwrite or roll back.
    runner2 = _make_stub_a3_runner(phases=("decode",), fused_dspark=False)
    ext2 = _make_ext(runner2)
    replacement: list[object] = []

    def release_and_reregister(*_a, **_kw):
        runner2.release(("req_a",))
        new_state = runner2.reserve_request("req_a", 0, 5)
        assert new_state is not None
        replacement.append(new_state)
        ext2.pending["req_a"] = (9, 8, 7, 6, 5)

    ext2.reset_partial_pages = release_and_reregister
    with pytest.raises(RuntimeError, match="released before handoff registration"):
        ext2.handle(
            "reserve_state",
            {"request": "req_a", "tokens": [1, 2, 3], "prompt_len": 3, "partition": 0, "tail_blocks": {}},
        )
    assert runner2._requests["req_a"] is replacement[0]
    assert runner2._requests["req_a"].generation == 2
    assert ext2.pending == {"req_a": (9, 8, 7, 6, 5)}

    # 3. Partial-page reset failure while still owning the reservation rolls back cleanly.
    runner3 = _make_stub_a3_runner(phases=("decode",), fused_dspark=False)
    ext3 = _make_ext(runner3)
    ext3.reset_partial_pages = lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad partial page"))
    with pytest.raises(ValueError, match="bad partial page"):
        ext3.handle(
            "reserve_state",
            {"request": "req_a", "tokens": [1, 2, 3], "prompt_len": 3, "partition": 0, "tail_blocks": {}},
        )
    assert "req_a" not in runner3._requests
    assert ext3.pending == {}
    assert runner3._free_slots == [[0, 1]]


def test_a3_device_sampling_capabilities_align_with_a5():
    from pypto_serving.serving.sampling.capabilities import sampling_capabilities

    for spec in (0, 5):
        a3_caps = sampling_capabilities("PyptoDeepSeekV41A3Executor", spec)
        a5_caps = sampling_capabilities("PyptoDeepSeekV41Executor", spec)
        assert a3_caps.top_p_on_device is True
        assert a3_caps.top_p_on_device == a5_caps.top_p_on_device
        assert a3_caps.supports_stochastic_speculation == a5_caps.supports_stochastic_speculation
        assert a3_caps.honor_min_tokens == a5_caps.honor_min_tokens
        assert a3_caps.constraint_mode == "host"


def test_a3_device_sampling_prefill_decode_staging_and_device_logits_routing():
    from types import SimpleNamespace

    from pypto_serving.config.types import DecodeBatch, PrefillBatch, SamplingParams
    from pypto_serving.model.deepseek_v41.topology import _encode_sampling_seed
    from pypto_serving.model.deepseek_v41_a3.npu_runner import RequestState

    submitted: list[tuple[object, ...]] = []

    class _FakeWorker:
        def submit(self, _compiled, *args, config=None):
            submitted.append(args)
            return SimpleNamespace(result=lambda: None)

    runner = _make_stub_a3_runner(
        phases=("prefill", "decode"),
        fused_dspark=False,
        speculative=False,
        has_draft_cache=False,
        device_engram_forward=False,
        device_embedding=True,
        vocab_size=129280,
        worker=_FakeWorker(),
        programs={
            "prefill": SimpleNamespace(compiled="prefill_prog"),
            "decode": SimpleNamespace(compiled="decode_prog"),
        },
        _prefill_bound_args=[("prefill_host_logits",)],
        _prefill_device_logits_bound_args=[("prefill_device_logits",)],
        _decode_bound_args=[("decode_host_logits",)],
        _decode_device_logits_bound_args=[("decode_device_logits",)],
    )
    runner._prefill_host_slots = [runner._alloc_prefill_host_slot()]
    runner._decode_host_slots = [runner._alloc_decode_host_slot()]
    runner._hash_engram_wave = lambda tokens, starts, reqs: torch.zeros((2, sum(len(t) for t in tokens), 24), dtype=torch.int64)
    runner._lookup_engram_wave = lambda tokens, starts, reqs: torch.zeros((2, len(tokens), 6144), dtype=torch.bfloat16)
    runner.engram = SimpleNamespace(
        prepare_wave=lambda hashes, cap: {
            "engram_inverse": torch.zeros(hashes.shape[1], dtype=torch.int32),
            "engram_unique": torch.zeros((1, 256), dtype=torch.bfloat16),
        },
        commit_tokens=lambda *a, **kw: None,
        release=lambda *a, **kw: None,
    )
    runner.weights = SimpleNamespace(lookup_rows=lambda ids: torch.zeros((ids.numel(), 5120), dtype=torch.bfloat16))

    # 1. Terminal Prefill with stochastic sampling routes to device logits and stages all 5 sampling tensors.
    prefill_batch = PrefillBatch(
        request_ids=["req_s"],
        token_ids=torch.tensor([10, 20, 30], dtype=torch.long),
        input_embeddings=None,
        seq_lens=[3],
        chunk_lens=[3],
        chunk_offsets=[0],
        chunk_starts=[0],
        prompt_lens=[3],
        block_ids=[[0]],
        block_ids_by_group=[{"window": [0], "c2a": [0], "c1a": [0]}],
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
        sampling_params={"req_s": SamplingParams(temperature=0.7, top_p=0.95, top_k=50, seed=42)},
    )
    prepared_p = runner.prepare_prefill(prefill_batch, buffer_slot=0)
    runner._prefill_host_slots[0]["sampled_ids"][0, 0, 0] = 777
    pending_p = runner.dispatch_prepared_prefill(prefill_batch, prepared_p)
    assert submitted[-1] == ("prefill_device_logits",)
    pbuf = runner._prefill_host_slots[0]
    assert pytest.approx(float(pbuf["sampling_temperatures"][0, 0])) == 0.7
    assert int(pbuf["sampling_top_ks"][0, 0]) == 50
    assert pytest.approx(float(pbuf["sampling_top_ps"][0, 0])) == 0.95
    assert int(pbuf["sampling_seeds"][0, 0]) == _encode_sampling_seed("req_s", 42)
    assert int(pbuf["sampling_positions"][0, 0]) == 2
    res_p = runner.reclaim_prepared_prefill(pending_p)
    assert res_p.logits is None
    assert res_p.sampled_token_ids is not None and res_p.sampled_token_ids.tolist() == [777]

    # 2. Decode with stochastic sampling routes to device logits; host-constrained decode falls back to host logits.
    runner._requests["req_s"] = RequestState(request_id="req_s", dp=0, state_slot=0, prompt_len=3, committed=3)
    decode_batch = DecodeBatch(
        request_ids=["req_s"],
        token_ids=torch.tensor([[777]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        allow_device_greedy_sampling=True,
        sampling_params=[SamplingParams(temperature=0.6, top_p=0.9, top_k=200000, seed=99)],
        block_ids=[[0]],
        block_ids_by_group=[{"window": [0], "c2a": [0], "c1a": [0]}],
        cache_partitions=[0],
    )
    prepared_d = runner.prepare_decode(decode_batch, buffer_slot=0)
    runner._decode_host_slots[0]["sampled_ids"][0, 0, 0] = 888
    pending_d = runner.dispatch_prepared_decode(decode_batch, prepared_d)
    assert submitted[-1] == ("decode_device_logits",)
    dbuf = runner._decode_host_slots[0]
    assert pytest.approx(float(dbuf["sampling_temperatures"][0, 0])) == 0.6
    assert int(dbuf["sampling_top_ks"][0, 0]) == 129280
    assert pytest.approx(float(dbuf["sampling_top_ps"][0, 0])) == 0.9
    assert int(dbuf["sampling_seeds"][0, 0]) == _encode_sampling_seed("req_s", 99)
    assert int(dbuf["sampling_positions"][0, 0]) == 3
    res_d = runner.reclaim_prepared_decode(pending_d)
    assert res_d.logits is None
    assert res_d.sampled_token_ids is not None and res_d.sampled_token_ids.tolist() == [888]

    # Host fallback (allow_device_greedy_sampling=False) binds host logits and resets sampling_temperatures to 0.
    host_decode_batch = DecodeBatch(
        request_ids=["req_s"],
        token_ids=torch.tensor([[888]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([5], dtype=torch.int32),
        allow_device_greedy_sampling=False,
        sampling_params=[SamplingParams(temperature=0.6, top_p=0.9, top_k=32, seed=99)],
        block_ids=[[0]],
        block_ids_by_group=[{"window": [0], "c2a": [0], "c1a": [0]}],
        cache_partitions=[0],
    )
    prepared_dh = runner.prepare_decode(host_decode_batch, buffer_slot=0)
    pending_dh = runner.dispatch_prepared_decode(host_decode_batch, prepared_dh)
    assert submitted[-1] == ("decode_host_logits",)
    assert float(dbuf["sampling_temperatures"][0, 0]) == 0.0
    res_dh = runner.reclaim_prepared_decode(pending_dh)
    assert res_dh.sampled_token_ids is None
    assert res_dh.logits is not None and res_dh.logits.shape == (1, 129280)


def test_a3_fused_dspark_supports_stochastic_device_sampling_and_rejects_unsupported():
    from types import SimpleNamespace

    from pypto_serving.config.types import DecodeBatch, SamplingParams
    from pypto_serving.model.deepseek_v41.topology import _encode_sampling_seed
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        PreparedFallbackSpeculativeSlot,
        PreparedFusedDSparkSlot,
        RequestState,
    )

    submitted = []

    class _FakeWorker:
        def submit(self, _compiled, *args, config=None):
            submitted.append(args)
            return SimpleNamespace(result=lambda: None)

    runner = _make_stub_a3_runner(
        phases=("decode",),
        fused_dspark=True,
        speculative=True,
        vocab_size=129280,
        worker=_FakeWorker(),
        programs={"decode_dspark": SimpleNamespace(compiled="fused_prog")},
        _fused_dspark_bound_args=[("fused_args",)],
    )
    runner._fused_dspark_host_slots = [runner._alloc_fused_dspark_host_slot()]
    st = RequestState(
        request_id="req_stoch", dp=0, state_slot=0, prompt_len=8, committed=8, optimistic_committed=8
    )
    st.mark_seeded(123, (1, 2, 3))
    runner._requests["req_stoch"] = st

    # 1. Stochastic temperature/top_p/top_k stays on fused device path and stages sampling tensors.
    stoch_batch = DecodeBatch(
        request_ids=["req_stoch"],
        token_ids=torch.tensor([[123]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([9], dtype=torch.int32),
        allow_device_greedy_sampling=True,
        sampling_params=[SamplingParams(temperature=0.8, top_p=0.92, top_k=64, seed=7)],
        block_ids=[[0]],
        block_ids_by_group=[{"window": [0], "c2a": [0], "c1a": [0]}],
        cache_partitions=[0],
    )
    prepared = runner.prepare_decode(stoch_batch, buffer_slot=0)
    assert isinstance(prepared, PreparedFusedDSparkSlot)
    runner.dispatch_prepared_decode(stoch_batch, prepared)
    assert submitted == [("fused_args",)]
    fbuf = runner._fused_dspark_host_slots[0]
    assert pytest.approx(float(fbuf["sampling_temperatures"][0, 0])) == 0.8
    assert int(fbuf["sampling_top_ks"][0, 0]) == 64
    assert pytest.approx(float(fbuf["sampling_top_ps"][0, 0])) == 0.92
    assert int(fbuf["sampling_seeds"][0, 0]) == _encode_sampling_seed("req_stoch", 7)

    # 2. Unsupported repetition_penalty still routes to host fallback cleanly.
    rep_param = SimpleNamespace(temperature=0.8, top_p=0.95, top_k=32, repetition_penalty=1.1)
    rep_batch = DecodeBatch(
        request_ids=["req_stoch"],
        token_ids=torch.tensor([[123]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([9], dtype=torch.int32),
        allow_device_greedy_sampling=True,
        sampling_params=[rep_param],
        block_ids=[[0]],
        block_ids_by_group=[{"window": [0], "c2a": [0], "c1a": [0]}],
        cache_partitions=[0],
    )
    prepared_rep = runner.prepare_decode(rep_batch, buffer_slot=0)
    assert isinstance(prepared_rep, PreparedFallbackSpeculativeSlot)


def test_w8a8_fused_dspark_l3_param_contract_includes_sampling(monkeypatch):
    import ast
    from pypto_serving.model.deepseek_v41_a3.lib_loader import resolve_w8a8_dir

    monkeypatch.delenv("PYPTO_LIB_ROOT", raising=False)
    src = (resolve_w8a8_dir() / "decode_fwd_dspark.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fused_fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "l3_decode_fwd_dspark"
    )
    fused_params = {arg.arg for arg in fused_fn.args.args}
    runner = _make_stub_a3_runner(fused_dspark=True, fused_dspark_max_reqs=2)
    host_keys = set(runner._alloc_fused_dspark_host_slot().keys())
    for required in ("sampling_temperatures", "sampling_top_ks", "sampling_top_ps", "sampling_seeds"):
        assert required in fused_params
        assert required in host_keys


def test_serving_worker_routes_a3_stochastic_sampling_to_device():
    from types import SimpleNamespace

    from pypto_serving.serving.sampling.capabilities import sampling_capabilities
    from pypto_serving.serving.server.ipc import DecodeRequest, NewRequestData, PrefillRequest
    from pypto_serving.serving.server.serving_worker import WorkerProcess

    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = SimpleNamespace(supports_device_sampling=True, device_topk_sampling_k=0)
    worker._sampling_capabilities = sampling_capabilities("PyptoDeepSeekV41A3Executor", 0)
    worker._constraint_states = {}
    worker._accepted_output_lengths = {"r1": 0}
    worker._req_cache = {
        "r1": NewRequestData(
            request_id="r1",
            prompt_token_ids=[1, 2],
            temperature=0.7,
            top_p=0.95,
            top_k=50,
            seed=42,
        )
    }
    prefill_req = PrefillRequest(request_id="r1", chunk_tokens=[1, 2], num_computed_tokens=0, block_ids=[0])
    decode_req = DecodeRequest(request_id="r1", last_token=5, seq_len=3, block_ids=[0])
    assert worker._allow_device_sampled_ids([prefill_req], phase="prefill") is True
    assert worker._allow_device_sampled_ids([decode_req], phase="decode") is True

    # Grammar constraint must still fall back to host sampling on A3.
    worker._constraint_states["r1"] = object()
    assert worker._allow_device_sampled_ids([prefill_req], phase="prefill") is False
    assert worker._allow_device_sampled_ids([decode_req], phase="decode") is False


def test_a3_decode_tp2_dp8_configure_executor_and_fused_dspark_capacity(monkeypatch):
    from dataclasses import replace

    from pypto_serving.model.deepseek_v41_a3 import precompile as precompile_mod
    from pypto_serving.model.deepseek_v41_a3.lib_loader import (
        _resolve_fused_moe,
        compile_a3_programs,
        fused_dspark_max_reqs,
        select_fused_dspark_capacity,
        supports_fused_dspark,
    )

    base_opts = _options(
        pd_role="decode",
        tp=2,
        dp=8,
        max_seq_len=1048576,
        max_batch_size=8,
        enable_prefix_caching=True,
    )
    opts_tp2 = replace(
        base_opts,
        engram_storage="device",
        runtime=replace(base_opts.runtime, num_speculative_tokens=5),
    )
    res_tp2 = configure(opts_tp2)
    assert res_tp2.supports_async_scheduling is True
    assert res_tp2.runtime.num_speculative_tokens == 5
    groups_tp2 = {g.name: g for g in res_tp2.runtime.kv_cache_groups}
    # TP=2 / DP=8 scales per-DP history budget to min(slots=8, 4) = 4 full max_seq_len equivalents
    # so 8 DP partitions hold the same 32M total cluster history tokens as TP=1 / DP=16 (16 * 2).
    assert groups_tp2["c2a"].num_blocks == 4 * (1048576 // 256)
    assert groups_tp2["c1a"].num_blocks == 4 * (1048576 // 128)

    # TP=4 / DP=4 Decode must retain min(slots, 2) = 2 full max_seq_len equivalents per DP group
    # rather than unintentionally doubling HBM history usage.
    opts_tp4_decode = _options(
        pd_role="decode",
        tp=4,
        dp=4,
        max_seq_len=1048576,
        max_batch_size=8,
        enable_prefix_caching=True,
    )
    res_tp4_decode = configure(opts_tp4_decode)
    groups_tp4 = {g.name: g for g in res_tp4_decode.runtime.kv_cache_groups}
    assert groups_tp4["c2a"].num_blocks == 2 * (1048576 // 256)
    assert groups_tp4["c1a"].num_blocks == 2 * (1048576 // 128)

    # Shared fused-DSpark eligibility helper and capacity validation.
    assert supports_fused_dspark(speculative=True, tp_size=2, engram_storage="device") is True
    assert supports_fused_dspark(speculative=True, tp_size=4, engram_storage="device") is False
    assert supports_fused_dspark(speculative=True, tp_size=2, engram_storage="host") is False
    assert supports_fused_dspark(speculative=True, has_decode=False, tp_size=2, engram_storage="device") is False
    assert select_fused_dspark_capacity(2, tp_size=2) == 16
    assert select_fused_dspark_capacity(4, tp_size=2) == 32
    assert select_fused_dspark_capacity(8, tp_size=2) == 80
    assert select_fused_dspark_capacity(12, tp_size=2) == 80
    assert select_fused_dspark_capacity(8, tp_size=1) == 32
    with pytest.raises(ValueError, match="tp_size in \\(1, 2\\)"):
        select_fused_dspark_capacity(8, tp_size=4)
    with pytest.raises(ValueError, match="positive"):
        select_fused_dspark_capacity(0, tp_size=2)
    assert fused_dspark_max_reqs(16) == 2
    assert fused_dspark_max_reqs(32, tp_size=1) == 5
    assert fused_dspark_max_reqs(32, tp_size=2) == 4
    assert fused_dspark_max_reqs(80) == 12
    with pytest.raises(ValueError, match="decode_capacity"):
        fused_dspark_max_reqs(64)

    executor_tp2 = DeepSeekV41A3PyptoExecutor(
        execution_role="decode",
        tp_size=2,
        dp_size=8,
        ep_size=16,
        num_speculative_tokens=5,
        engram_storage="device",
    )
    assert executor_tp2.supports_async_decode_prepare is True
    assert executor_tp2.supports_async_decode_reclaim is True
    assert executor_tp2.supports_async_finished_release is True

    # Explicit fused_moe=True without --phase decode must raise ValueError instead of silently falling back.
    with pytest.raises(ValueError, match="decode-only"):
        _resolve_fused_moe(("prefill", "decode"), fused_moe=True)
    with pytest.raises(ValueError, match="decode-only"):
        _resolve_fused_moe(("prefill",), fused_moe=True)
    assert _resolve_fused_moe(("decode",), fused_moe=True) is True
    assert _resolve_fused_moe(("prefill", "decode"), fused_moe=False) is False

    monkeypatch.setenv("PYPTO_V41_A3_FUSED_MOE", "invalid")
    with pytest.raises(ValueError, match="PYPTO_V41_A3_FUSED_MOE"):
        _resolve_fused_moe(("decode",))
    monkeypatch.setenv("PYPTO_V41_A3_FUSED_MOE", "0")

    # Verify precompile rejects --fused-moe under default --phase all, and wires TP=2 cap=80 under --phase decode.
    with pytest.raises(ValueError, match="decode-only"):
        precompile_mod.main(["--tp", "2", "--dp", "8", "--ep", "16", "--fused-moe"])

    captured: dict[str, object] = {}

    def fake_load_modules(**kwargs):
        captured["load"] = kwargs
        return {"fake": True}

    def fake_compile_programs(modules, **kwargs):
        captured["compile"] = kwargs
        return {"decode_dspark": object()}

    monkeypatch.setattr(precompile_mod, "load_w8a8_modules", fake_load_modules)
    monkeypatch.setattr(precompile_mod, "build_a3_run_config", lambda **kw: kw)
    monkeypatch.setattr(precompile_mod, "compile_a3_programs", fake_compile_programs)

    precompile_mod.main([
        "--tp", "2",
        "--dp", "8",
        "--ep", "16",
        "--request-slots", "8",
        "--phase", "decode",
        "--dspark",
        "--engram-storage", "device",
        "--fused-moe",
    ])
    assert captured["load"]["include_fused_dspark"] is True
    assert captured["load"]["decode_capacity"] == 80
    assert captured["load"]["fused_moe"] is True
    assert captured["compile"]["include_fused_dspark"] is True
    assert captured["compile"]["tp_size"] == 2

    # Direct check on compile_a3_programs artifact names for TP=1 vs TP=2.
    from types import SimpleNamespace
    from pypto_serving.model.deepseek_v41_a3 import lib_loader as loader_mod

    compiled_names: list[str] = []

    class _FakeCompiler:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def compile(self, name: str, fn: object) -> tuple[str, object]:
            compiled_names.append(name)
            return (name, fn)

    monkeypatch.setattr(loader_mod, "KernelCompiler", _FakeCompiler)
    fake_mods_tp1 = {
        "config": SimpleNamespace(DECODE_CAPACITY=32, ENGRAM_STORAGE="device"),
        "decode_fwd": SimpleNamespace(l3_decode_fwd="fn_decode_tp1"),
        "input_pack": SimpleNamespace(l3_input_pack="fn_pack"),
        "engram_device": SimpleNamespace(l3_device_lookup="fn_engram"),
        "decode_fwd_dspark": SimpleNamespace(l3_decode_fwd_dspark="fn_dspark_tp1"),
    }
    compile_a3_programs(
        fake_mods_tp1,
        run_config="rc",
        phases=("decode",),
        tp_size=1,
        include_fused_dspark=True,
    )
    assert "v41_a3_decode_fwd_cap32" in compiled_names
    assert "v41_a3_decode_fwd_dspark_cap32" in compiled_names

    compiled_names.clear()
    fake_mods_tp2 = {
        "config": SimpleNamespace(DECODE_CAPACITY=80, ENGRAM_STORAGE="device"),
        "decode_fwd": SimpleNamespace(l3_decode_fwd="fn_decode_tp2"),
        "decode_fwd_dspark": SimpleNamespace(l3_decode_fwd_dspark="fn_dspark_tp2"),
    }
    compile_a3_programs(
        fake_mods_tp2,
        run_config="rc",
        phases=("decode",),
        tp_size=2,
        include_fused_dspark=True,
    )
    assert compiled_names == ["v41_a3_decode_fwd_tp2_cap80", "v41_a3_decode_fwd_dspark_tp2_cap80"]


def test_a3_tp2_dp8_fused_dspark_peer_staging_and_c64_eight_reqs_per_dp():
    import ctypes
    from types import SimpleNamespace

    from pypto_serving.config.types import DecodeBatch, SamplingParams
    from pypto_serving.model.deepseek_v41.topology import _encode_sampling_seed
    from pypto_serving.model.deepseek_v41_a3.npu_runner import PreparedFusedDSparkSlot

    copy_log: list[tuple[int, int, int]] = []
    reset_log: list[tuple[int, int, int]] = []
    submitted: list[tuple[object, ...]] = []

    meta_backing = [torch.full((8, 16), -99, dtype=torch.int32) for _ in range(16)]
    toks_backing = [torch.full((8, 8), -99, dtype=torch.int64) for _ in range(16)]

    class _FakeWorker:
        def copy_to(self, dst_ptr, src_ptr, nbytes, *, worker_id, dst_offset=0):
            copy_log.append((worker_id, dst_offset, nbytes))
            ctypes.memmove(dst_ptr + dst_offset, src_ptr, nbytes)

        def submit(self, _compiled, *args, config=None):
            submitted.append(args)
            slot_buf = runner._fused_dspark_host_slots[0]
            # Hardware writes accepted outputs on each DP group's TP0 owner (rank = dp * 2).
            for rank in range(16):
                if rank == 6:  # dp=3 owner (8 active requests)
                    for i in range(8):
                        slot_buf["active_widths"][rank, i] = 6
                        slot_buf["accepted_counts"][rank, i] = 2
                        slot_buf["accepted_ids"][rank, i, :2] = torch.tensor(
                            [100 + i, 200 + i], dtype=torch.int32
                        )
                elif rank == 10:  # dp=5 owner (1 active request)
                    slot_buf["active_widths"][rank, 0] = 6
                    slot_buf["accepted_counts"][rank, 0] = 3
                    slot_buf["accepted_ids"][rank, 0, :3] = torch.tensor(
                        [301, 302, 303], dtype=torch.int32
                    )
            return SimpleNamespace(result=lambda: None)

    runner = _make_stub_a3_runner(
        phases=("decode",),
        tp_size=2,
        dp_size=8,
        ep_size=16,
        request_slots=8,
        decode_capacity=80,
        fused_dspark=True,
        fused_dspark_max_reqs=12,
        speculative=True,
        vocab_size=129280,
        window_table_pages=16,
        c2a_table_pages=8,
        c1a_table_pages=8,
        _free_slots=[list(range(8)) for _ in range(8)],
        _slot_generations=[[1] * 8 for _ in range(8)],
        _state_meta_shards=[SimpleNamespace(data_ptr=t.data_ptr()) for t in meta_backing],
        _state_tokens_shards=[SimpleNamespace(data_ptr=t.data_ptr()) for t in toks_backing],
        cache_pools=SimpleNamespace(
            reset_state_slot=lambda dp, slot, *, tp_size: reset_log.append((dp, slot, tp_size)),
            reset_draft_slot=lambda dp, slot, *, tp_size: reset_log.append((dp, slot, tp_size)),
        ),
        worker=_FakeWorker(),
        programs={"decode_dspark": SimpleNamespace(compiled="fused_tp2_prog")},
        _fused_dspark_bound_args=[("slot0",)],
    )
    runner._fused_dspark_host_slots = [runner._alloc_fused_dspark_host_slot()]

    # 1. Verify out-of-band _seed_device_slot and _reset_slot_hardware copy to BOTH TP peers.
    st_oob = runner.reserve_request("req_oob", 3, 12)
    assert st_oob is not None and st_oob.state_slot == 0
    runner._seed_device_slot(st_oob, 55, 12, (12, 11, 10))
    assert torch.equal(meta_backing[6][0], meta_backing[7][0])
    assert int(meta_backing[6][0, 0]) == 1
    assert int(meta_backing[6][0, 2]) == 12
    assert int(meta_backing[7][0, 6]) == 12
    assert int(toks_backing[6][0, 0]) == 55 and int(toks_backing[7][0, 0]) == 55

    runner.release(["req_oob"])
    assert reset_log == [(3, 0, 2), (3, 0, 2)]
    assert torch.equal(meta_backing[6][0], torch.zeros(16, dtype=torch.int32))
    assert torch.equal(meta_backing[7][0], torch.zeros(16, dtype=torch.int32))

    # 2. Reserve 8 concurrent requests in DP=3 (exceeds TP1's 4-req cap!) + 1 request in DP=5.
    req_ids: list[str] = []
    partitions: list[int] = []
    for idx in range(8):
        rid = f"dp3_r{idx}"
        st = runner.reserve_request(rid, 3, 16)
        assert st is not None
        runner.seed_handoff_request(rid, list(range(10, 26)), first_token=40 + idx)
        req_ids.append(rid)
        partitions.append(3)
    # Exercise in-graph partial-page reset fields (seed_payload[8..13]) replicated across both TP peers.
    runner._requests["dp3_r0"].pending_partial_reset = (130, {"window": 7, "c2a": 5, "c1a": 9})

    st5 = runner.reserve_request("dp5_r0", 5, 20)
    assert st5 is not None
    runner.seed_handoff_request("dp5_r0", list(range(30, 50)), first_token=90)
    st5.mark_seeded(90, (49, 48, 47))
    req_ids.append("dp5_r0")
    partitions.append(5)

    tables = {"window": [0, 1], "c2a": [2], "c1a": [3, 4]}
    sampling = [
        SamplingParams(temperature=0.7, top_p=0.9, top_k=64, seed=10 + i)
        for i in range(len(req_ids))
    ]
    batch = DecodeBatch(
        request_ids=req_ids,
        token_ids=torch.tensor([[40 + i] for i in range(8)] + [[90]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([17] * 8 + [21], dtype=torch.int32),
        allow_device_greedy_sampling=True,
        sampling_params=sampling,
        block_ids=[[0]] * 9,
        block_ids_by_group=[tables] * 9,
        cache_partitions=partitions,
    )

    prepared = runner.prepare_decode(batch, buffer_slot=0)
    assert isinstance(prepared, PreparedFusedDSparkSlot), (
        "TP=2/DP=8 with 8 requests in one DP partition must stay on fused_dspark (cap=80, max_reqs=12)"
    )
    pending = runner.dispatch_prepared_decode(batch, prepared)
    assert submitted == [("slot0",)]

    buf = runner._fused_dspark_host_slots[0]
    # DP=3 -> TP peers 6 and 7 must hold identical DP-group counts (40 draft, 48 verify) and metadata.
    for key in (
        "slot_ids",
        "generations",
        "can_speculate",
        "window_ring_lens",
        "window_table",
        "c2a_index_block_table",
        "c1a_index_block_table",
        "seed_payload",
        "sampling_temperatures",
        "sampling_top_ks",
        "sampling_top_ps",
        "sampling_seeds",
    ):
        assert torch.equal(buf[key][6], buf[key][7]), f"TP peer mismatch on DP=3 for {key}"
        assert torch.equal(buf[key][10], buf[key][11]), f"TP peer mismatch on DP=5 for {key}"

    assert int(buf["propose_num_tokens"][6]) == int(buf["propose_num_tokens"][7]) == 8 * 5
    assert int(buf["moe_num_tokens"][6]) == int(buf["moe_num_tokens"][7]) == 8 * 6
    assert int(buf["attention_num_tokens"][6]) == int(buf["attention_num_tokens"][7]) == 8 * 6
    assert int(buf["propose_num_tokens"][10]) == int(buf["propose_num_tokens"][11]) == 5
    assert int(buf["moe_num_tokens"][10]) == int(buf["moe_num_tokens"][11]) == 6
    assert int(buf["sampling_seeds"][7, 0]) == _encode_sampling_seed("dp3_r0", 10)
    assert int(buf["seed_payload"][7, 0, 0]) == 1 and int(buf["seed_payload"][7, 0, 1]) == 40
    assert buf["seed_payload"][6, 0, 8:14].tolist() == [7, 2, 5, 65, 9, 2]
    assert buf["seed_payload"][7, 0, 8:14].tolist() == [7, 2, 5, 65, 9, 2]
    # Idle DP=0 -> TP peers 0 and 1 must be zeroed.
    assert int(buf["moe_num_tokens"][0]) == int(buf["moe_num_tokens"][1]) == 0
    assert buf["slot_ids"][0].eq(-1).all() and buf["slot_ids"][1].eq(-1).all()

    result = runner.reclaim_prepared_decode(pending)
    assert result.accepted_token_ids == [[100 + i, 200 + i] for i in range(8)] + [[301, 302, 303]]
    assert runner._requests["dp3_r0"].committed == 18
    assert runner._requests["dp5_r0"].committed == 23


def test_a3_tp2_dp8_w8a8_contract_and_extent_guard(monkeypatch):
    """Verify load_w8a8_modules enforces DSPARK_MAX_REQS against real pypto-lib and rejects drift."""
    import importlib
    import subprocess
    import sys
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41_a3 import lib_loader as loader_mod

    # 1. Verify load_w8a8_modules raises loudly if pypto-lib DSPARK_MAX_REQS ever drifts from serving.
    fake_cfg = SimpleNamespace(
        FUSED_MOE=True,
        PACKED_ROUTED_WEIGHTS=True,
        configure=lambda **kwargs: None,
    )
    fake_modules = {
        "config": fake_cfg,
        "engram": SimpleNamespace(),
        "utils": SimpleNamespace(),
        "engram_device": SimpleNamespace(),
        "decode_fwd": SimpleNamespace(),
        "decode_moe": SimpleNamespace(validate_fused_rows=lambda cap: None),
        "input_pack": SimpleNamespace(),
        "decode_metadata": SimpleNamespace(DSPARK_MAX_REQS=4),  # drifted from expected 12 for cap=80
        "decode_fwd_dspark": SimpleNamespace(),
    }
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_modules[name])
    with pytest.raises(ValueError, match="DSPARK_MAX_REQS=4"):
        loader_mod.load_w8a8_modules(
            attention_format=AttentionFormat(),
            tp_size=2,
            dp_size=8,
            ep_size=16,
            request_slots=12,
            decode_capacity=80,
            capture_decode_taps=True,
            phases=("decode",),
            include_fused_dspark=True,
            engram_storage="device",
            fused_moe=True,
        )

    # 2. Verify real pypto-lib TP=2 / DP=8 / cap=80 / fused_moe=True loads cleanly in a fresh interpreter
    # and agrees on DSPARK_MAX_REQS == 12 and l3_decode_fwd_dspark required parameters.
    probe = (
        "import inspect\n"
        "from pypto_serving.model.deepseek_v41_a3.lib_loader import fused_dspark_max_reqs, load_w8a8_modules\n"
        "from pypto_serving.model.deepseek_v41_a3.weights import AttentionFormat\n"
        "mods = load_w8a8_modules(\n"
        "    attention_format=AttentionFormat(),\n"
        "    tp_size=2, dp_size=8, ep_size=16,\n"
        "    request_slots=12, decode_capacity=80,\n"
        "    capture_decode_taps=True, phases=('decode',),\n"
        "    include_dspark_context=True, include_dspark_drafter=True,\n"
        "    include_fused_dspark=True, engram_storage='device', fused_moe=True,\n"
        ")\n"
        "assert mods['config'].TP_SIZE == 2 and mods['config'].DP_SIZE == 8\n"
        "assert mods['config'].DECODE_CAPACITY == 80\n"
        "assert mods['config'].FUSED_MOE is True and mods['config'].PACKED_ROUTED_WEIGHTS is True\n"
        "assert mods['decode_metadata'].DSPARK_MAX_REQS == fused_dspark_max_reqs(80) == 12\n"
        "params = list(inspect.signature(mods['decode_fwd_dspark'].l3_decode_fwd_dspark._func).parameters)\n"
        "assert {'slot_ids', 'generations', 'seed_payload', 'accepted_ids', 'accepted_counts'} <= set(params)\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_a3_tp2_dp8_c128_overflow_fallback_and_peer_reseed_recovery():
    """Verify >12 requests in one DP falls back cleanly, invalidates seeds, and re-seeds both TP2 peers."""
    from types import SimpleNamespace

    from pypto_serving.config.types import DecodeBatch, DecodeResult
    from pypto_serving.model.deepseek_v41_a3.npu_runner import (
        PendingFallbackSpeculative,
        PreparedFallbackSpeculativeSlot,
        PreparedFusedDSparkSlot,
    )

    partial_resets: list[tuple[int, int, dict[str, int]]] = []
    fallback_calls: list[list[str]] = []
    fused_submits: list[int] = []

    class _FakeWorker:
        def submit(self, _compiled, *_args, config=None):
            fused_submits.append(1)
            slot_buf = runner._fused_dspark_host_slots[0]
            # DP=2 owner is rank 4.
            for i in range(12):
                slot_buf["active_widths"][4, i] = 6
                slot_buf["accepted_counts"][4, i] = 1
                slot_buf["accepted_ids"][4, i, 0] = 500 + i
            return SimpleNamespace(result=lambda: None)

    runner = _make_stub_a3_runner(
        phases=("decode",),
        tp_size=2,
        dp_size=8,
        ep_size=16,
        request_slots=16,
        decode_capacity=80,
        fused_dspark=True,
        fused_dspark_max_reqs=12,
        speculative=True,
        vocab_size=129280,
        window_table_pages=16,
        c2a_table_pages=8,
        c1a_table_pages=8,
        _free_slots=[list(range(16)) for _ in range(8)],
        _slot_generations=[[1] * 16 for _ in range(8)],
        cache_pools=SimpleNamespace(
            reset_state_slot=lambda dp, slot, *, tp_size: None,
            reset_draft_slot=lambda dp, slot, *, tp_size: None,
        ),
        extension=SimpleNamespace(
            restore=lambda _batch: None,
            pending_handoff_request_ids=lambda: (),
            release_request=lambda _rid: None,
            reset_partial_pages=lambda dp, p_len, tail: partial_resets.append((dp, p_len, dict(tail))),
        ),
        worker=_FakeWorker(),
        programs={"decode_dspark": SimpleNamespace(compiled="fused_tp2_prog")},
        _fused_dspark_bound_args=[("slot0",)],
    )
    runner._fused_dspark_host_slots = [runner._alloc_fused_dspark_host_slot()]

    def fake_speculative_decode(b: DecodeBatch) -> DecodeResult:
        fallback_calls.append(list(b.request_ids))
        for rid in b.request_ids:
            st = runner._requests[rid]
            runner.mark_committed(rid, st.committed + 1)
            st.engram_tail = (*st.engram_tail, 77)[-3:]
        n = len(b.request_ids)
        return DecodeResult(
            logits=None,
            hidden_states=None,
            sampled_token_ids=torch.full((n,), 77, dtype=torch.long),
            accepted_token_ids=[[77] for _ in range(n)],
        )

    runner.run_speculative_decode = fake_speculative_decode  # type: ignore[method-assign]

    # Reserve 13 requests in DP=2 (ranks 4 & 5); mark the first 12 already device-seeded and the 13th joining
    # with a pending partial-page reset.
    tables = {"window": [0, 1], "c2a": [2], "c1a": [3, 4]}
    rids_13 = [f"dp2_r{i}" for i in range(13)]
    for i, rid in enumerate(rids_13):
        st = runner.reserve_request(rid, 2, 16)
        assert st is not None
        runner.seed_handoff_request(rid, list(range(10, 26)), first_token=300 + i)
        if i < 12:
            st.mark_seeded(300 + i, (25, 24, 23))
        else:
            st.pending_partial_reset = (132, {"window": 3, "c2a": 1, "c1a": 2})

    # Step 1 (overflow: 13 > 12 in DP=2): falls back, flushes partial reset, and invalidates all 13 device seeds.
    overflow_batch = DecodeBatch(
        request_ids=rids_13,
        token_ids=torch.tensor([[300 + i] for i in range(13)], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([17] * 13, dtype=torch.int32),
        allow_device_greedy_sampling=True,
        block_ids=[[0]] * 13,
        block_ids_by_group=[tables] * 13,
        cache_partitions=[2] * 13,
    )
    prep_fb = runner.prepare_decode(overflow_batch, buffer_slot=0)
    assert isinstance(prep_fb, PreparedFallbackSpeculativeSlot)
    assert prep_fb.requires_host_token is True

    pend_fb = runner.dispatch_prepared_decode(overflow_batch, prep_fb)
    assert isinstance(pend_fb, PendingFallbackSpeculative)
    assert partial_resets == [(2, 132, {"window": 3, "c2a": 1, "c1a": 2})]
    assert fallback_calls == [rids_13]
    assert all(not runner._requests[rid].device_seeded for rid in rids_13)
    assert all(runner._requests[rid].pending_device_seed is None for rid in rids_13)
    res_fb = runner.reclaim_prepared_decode(pend_fb)
    assert res_fb.accepted_token_ids == [[77] for _ in range(13)]

    # Step 2 (recovery: 1 request finishes -> 12 requests in DP=2): returns to fused DSpark with
    # requires_host_token=True and re-seeds BOTH TP2 peers (ranks 4 and 5) identically via seed_payload.
    runner.release(["dp2_r12"])
    rids_12 = rids_13[:12]
    recover_batch = DecodeBatch(
        request_ids=rids_12,
        token_ids=torch.tensor([[400 + i] for i in range(12)], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([18] * 12, dtype=torch.int32),
        allow_device_greedy_sampling=True,
        block_ids=[[0]] * 12,
        block_ids_by_group=[tables] * 12,
        cache_partitions=[2] * 12,
    )
    prep_rec = runner.prepare_decode(recover_batch, buffer_slot=0)
    assert isinstance(prep_rec, PreparedFusedDSparkSlot)
    assert prep_rec.requires_host_token is True
    assert len(prep_rec.assumed_seeded_rids) == 0

    pend_rec = runner.dispatch_prepared_decode(recover_batch, prep_rec)
    assert len(fused_submits) == 1
    seed_buf = runner._fused_dspark_host_slots[0]["seed_payload"]
    assert torch.equal(seed_buf[4], seed_buf[5])
    for i in range(12):
        assert int(seed_buf[4, i, 0]) == int(seed_buf[5, i, 0]) == 1
        assert int(seed_buf[4, i, 1]) == int(seed_buf[5, i, 1]) == 400 + i
        assert runner._requests[rids_12[i]].device_seeded is True

    res_rec = runner.reclaim_prepared_decode(pend_rec)
    assert res_rec.accepted_token_ids == [[500 + i] for i in range(12)]

    # Step 3 (steady state): all 12 requests are now device_seeded -> requires_host_token=False.
    prep_steady = runner.prepare_decode(recover_batch, buffer_slot=0)
    assert isinstance(prep_steady, PreparedFusedDSparkSlot)
    assert prep_steady.requires_host_token is False


def test_w4a8_metadata_and_unpack_int4_rows(tmp_path):
    """W4A8 checkpoints are recognized, signed INT4 row pairs unpack exactly, and invalid scales fail."""
    import json

    from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3DirectoryLoader
    from pypto_serving.model.deepseek_v41_a3.weights import (
        AttentionFormat,
        ResidentWeights,
        V41_A3_DEFAULTS,
        forward_weight_layouts,
        pack_projection_int4_zn,
        projection_int4_zn_shape,
        unpack_int4_rows,
    )

    # 1. Loader recognizes both top-level W4A8_DYNAMIC and mixed W8A8_DYNAMIC description,
    #    deriving checkpoint_format="a3-w4a8-dynamic" from resolved routed_weight_dtype="I4".
    for top_type in ("W8A8_DYNAMIC", "W4A8_DYNAMIC"):
        ckpt_dir = tmp_path / top_type
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps({
                "architectures": ["DeepseekV41ForCausalLM"],
                "model_type": "deepseek_v41",
                "quantization_config": {"quant_method": "ascend"},
                "text_config": {
                    "vocab_size": 129280,
                    "hidden_size": 5120,
                    "moe_intermediate_size": 2304,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 64,
                    "num_key_value_heads": 1,
                    "head_dim": 128,
                    "max_position_embeddings": 1048576,
                    "rms_norm_eps": 1e-20,
                    "rope_theta": 10000.0,
                    "n_routed_experts": 1,
                },
            }),
            encoding="utf-8",
        )
        (ckpt_dir / "quant_model_description.json").write_text(
            json.dumps({
                "model_quant_type": top_type,
                "layers.0.attn.wq_a.weight": "FLOAT",
                "layers.0.attn.wkv.weight": "FLOAT",
                "layers.1.attn.wq_a.weight": "FLOAT",
                "layers.1.attn.wkv.weight": "FLOAT",
                "layers.0.ffn.experts.0.w1.weight": "W4A8_DYNAMIC",
                "layers.0.ffn.experts.0.w2.weight": "W4A8_DYNAMIC",
                "layers.0.ffn.experts.0.w3.weight": "W4A8_DYNAMIC",
                "layers.1.ffn.experts.0.w1.weight": "W4A8_DYNAMIC",
                "layers.1.ffn.experts.0.w2.weight": "W4A8_DYNAMIC",
                "layers.1.ffn.experts.0.w3.weight": "W4A8_DYNAMIC",
            }),
            encoding="utf-8",
        )
        loader = DeepSeekV41A3DirectoryLoader()
        assert loader.can_load(ckpt_dir)
        assert AttentionFormat.read(ckpt_dir) == AttentionFormat("BF16", 1e-20, routed_weight_dtype="I4")
        monkeypatch_tok = pytest.MonkeyPatch()
        monkeypatch_tok.setattr(
            "pypto_serving.model.deepseek_v41_a3.npu_executor.load_tokenizer",
            lambda *_a, **_kw: object(),
        )
        try:
            from types import SimpleNamespace

            loaded_model = loader.load(
                SimpleNamespace(
                    model_dir=str(ckpt_dir),
                    model_id="test",
                    loader_options={},
                    runtime_config=None,
                )
            )
        finally:
            monkeypatch_tok.undo()
        assert loaded_model.runtime_model.extra["checkpoint_format"] == "a3-w4a8-dynamic"

    # Top-level W4A8_DYNAMIC without per-expert entries, with all-W8A8 experts, or missing layers must raise.
    with pytest.raises(ValueError, match="requires per-expert quantization entries"):
        AttentionFormat.from_metadata(
            {
                "quantization_config": {"quant_method": "ascend", "model_quant_type": "W4A8_DYNAMIC"},
                "text_config": {"num_hidden_layers": 2, "rms_norm_eps": 1e-6},
            },
            {"model_quant_type": "W4A8_DYNAMIC"},
        )
    with pytest.raises(ValueError, match="cannot declare all routed experts as W8A8_DYNAMIC"):
        AttentionFormat.from_metadata(
            {
                "quantization_config": {"quant_method": "ascend", "model_quant_type": "W4A8_DYNAMIC"},
                "text_config": {"num_hidden_layers": 1, "rms_norm_eps": 1e-6, "n_routed_experts": 1},
            },
            {
                "model_quant_type": "W4A8_DYNAMIC",
                "layers.0.ffn.experts.0.w1.weight": "W8A8_DYNAMIC",
                "layers.0.ffn.experts.0.w2.weight": "W8A8_DYNAMIC",
                "layers.0.ffn.experts.0.w3.weight": "W8A8_DYNAMIC",
            },
        )
    with pytest.raises(ValueError, match="incomplete per-layer routed expert"):
        AttentionFormat.from_metadata(
            {
                "quantization_config": {"quant_method": "ascend", "model_quant_type": "W4A8_DYNAMIC"},
                "text_config": {"num_hidden_layers": 2, "rms_norm_eps": 1e-6, "n_routed_experts": 1},
            },
            {
                "model_quant_type": "W4A8_DYNAMIC",
                "layers.0.ffn.experts.0.w1.weight": "W4A8_DYNAMIC",
                "layers.0.ffn.experts.0.w2.weight": "W4A8_DYNAMIC",
                "layers.0.ffn.experts.0.w3.weight": "W4A8_DYNAMIC",
            },
        )

    # Verify native I4 resident layouts require packed_routed_weights=True and use Zn + bias shape.
    i4_fmt = AttentionFormat("BF16", 1e-20, routed_weight_dtype="I4")
    with pytest.raises(ValueError, match="requires packed_routed_weights=True"):
        forward_weight_layouts(tp_size=2, attention_format=i4_fmt, packed_routed_weights=False)
    i4_zn = forward_weight_layouts(tp_size=2, attention_format=i4_fmt, packed_routed_weights=True)
    assert i4_zn["routed_w1"] == (projection_int4_zn_shape(40 * 24, 5120, 2304), torch.int8)
    assert i4_zn["routed_w2"] == (projection_int4_zn_shape(40 * 24, 2304, 5120), torch.int8)

    # Verify pack_projection_int4_zn on non-square multi-tile shape (128 x 192: 8 N-blocks x 3 K-blocks)
    # and guard non-aligned shapes / out-of-range values.
    w_nk = torch.randint(-8, 8, (128, 192), dtype=torch.int8)
    p_zn = pack_projection_int4_zn(w_nk)
    fractal_rows = (128 // 16) * (192 // 64) * 2
    bias_rows = 128 // 64
    assert p_zn.shape == (fractal_rows + bias_rows, 256)
    body = p_zn[:fractal_rows]
    v_zn = body.to(torch.float16).to(torch.int16)
    unpacked_zn = (((v_zn << 12) >> 12) & 255 | ((v_zn >> 4) << 8)).view(torch.int8)
    assert torch.equal(
        unpacked_zn.reshape(128 // 16, 192 // 64, 16, 64).permute(0, 2, 1, 3).reshape(128, 192),
        w_nk,
    )
    bias_f32 = p_zn[fractal_rows:].contiguous().view(torch.float32).reshape(128)
    assert torch.equal(bias_f32, (w_nk.sum(dim=1, dtype=torch.int32) * 8).to(torch.float32))
    with pytest.raises(ValueError, match="multiples of 64"):
        pack_projection_int4_zn(torch.zeros((64, 32), dtype=torch.int8))
    with pytest.raises(ValueError, match="out of signed INT4 range"):
        pack_projection_int4_zn(torch.full((64, 64), 8, dtype=torch.int8))

    # Mismatched declarations between config.json and quant_model_description.json must raise.
    with pytest.raises(ValueError, match="W8A8_DYNAMIC or W4A8_DYNAMIC"):
        AttentionFormat.from_metadata(
            {
                "quantization_config": {"quant_method": "ascend", "model_quant_type": "W8A8_DYNAMIC"},
                "text_config": {"num_hidden_layers": 1, "rms_norm_eps": 1e-6},
            },
            {"model_quant_type": "W4A8_DYNAMIC"},
        )

    # 2. Exhaustive 256-byte round-trip check for unpack_int4_rows (low=even row, high=odd row).
    all_bytes = torch.arange(-128, 128, dtype=torch.int8).reshape(16, 16)
    unpacked = unpack_int4_rows(all_bytes)
    assert unpacked.shape == (32, 16) and unpacked.dtype == torch.int8
    u = all_bytes.view(torch.uint8).to(torch.int16)
    lo = torch.where((u & 0xF) >= 8, (u & 0xF) - 16, u & 0xF).to(torch.int8)
    hi = torch.where(((u >> 4) & 0xF) >= 8, ((u >> 4) & 0xF) - 16, (u >> 4) & 0xF).to(torch.int8)
    expected = torch.stack((lo, hi), dim=1).reshape(32, 16)
    assert torch.equal(unpacked, expected)

    # 3. ResidentWeights.projection unpacks packed W4A8 routed weights and validates scales/offsets.
    evens = torch.tensor([[1, -8, 7, 0], [-1, 3, -4, 2]], dtype=torch.int8)
    odds = torch.tensor([[-7, 5, -2, 6], [4, -5, 0, -8]], dtype=torch.int8)
    packed = ((evens.view(torch.uint8) & 0xF) | ((odds.view(torch.uint8) & 0xF) << 4)).view(torch.int8)
    expected_rows = torch.stack((evens, odds), dim=1).reshape(4, 4)

    class FakeW4A8Checkpoint:
        dims = V41_A3_DEFAULTS
        attention_format = AttentionFormat("BF16", 1e-20, routed_weight_dtype="I4")
        quant_description = {
            "layers.0.ffn.experts.0.w1.weight": "W4A8_DYNAMIC",
            "layers.0.ffn.experts.0.w2.weight": "W4A8_DYNAMIC",
            "layers.0.ffn.experts.0.w3.weight": "W4A8_DYNAMIC",
        }
        tensors = {
            "layers.0.ffn.experts.0.w1.weight": packed,
            "layers.0.ffn.experts.0.w1.weight_scale": torch.tensor([[0.1], [0.2], [0.3], [0.4]]),
            "layers.0.ffn.experts.0.w1.weight_offset": torch.zeros((4, 1), dtype=torch.float32),
            "layers.0.ffn.experts.0.w2.weight": torch.full((4, 4), 9, dtype=torch.int8),
            "layers.0.ffn.experts.0.w2.weight_scale": torch.ones((4, 1), dtype=torch.float32),
            "layers.0.ffn.experts.0.w2.weight_offset": torch.zeros((4, 1), dtype=torch.float32),
            "layers.0.ffn.experts.0.w3.weight": packed,
            "layers.0.ffn.experts.0.w3.weight_scale": torch.ones((4, 2), dtype=torch.float32),
            "layers.0.ffn.experts.0.w3.weight_offset": torch.zeros((4, 2), dtype=torch.float32),
        }

        def tensor(self, name: str):
            return self.tensors[name]

    with pytest.raises(ValueError, match="requires packed_routed_weights=True"):
        ResidentWeights(FakeW4A8Checkpoint(), tp_size=2, ep_size=16, packed_routed_weights=False)
    rw = ResidentWeights(FakeW4A8Checkpoint(), tp_size=2, ep_size=16, packed_routed_weights=True)
    w_out, sc_out = rw.projection("layers.0.ffn.experts.0.w1", output_major=True)
    assert torch.equal(w_out, expected_rows)
    assert torch.allclose(sc_out, torch.tensor([[0.1, 0.2, 0.3, 0.4]]))

    w_trans, _ = rw.projection("layers.0.ffn.experts.0.w1", output_slice=slice(1, 3), output_major=False)
    assert torch.equal(w_trans, expected_rows[1:3].t())

    with pytest.raises(ValueError, match="out of \\[-8, 7\\]"):
        rw.projection("layers.0.ffn.experts.0.w2", output_major=True)
    with pytest.raises(ValueError, match="per-output-channel FP32 scales"):
        rw.projection("layers.0.ffn.experts.0.w3", output_major=True)

    # Single-source geometry contract vs pypto-lib config in a fresh interpreter (when I4 is supported).
    import subprocess
    import sys

    probe = (
        "import inspect, sys\n"
        "from pypto_serving.model.deepseek_v41_a3.lib_loader import resolve_w8a8_dir\n"
        "from pypto_serving.model.deepseek_v41_a3.weights import AttentionFormat, forward_weight_layouts\n"
        "w8a8_dir = resolve_w8a8_dir()\n"
        "sys.path[:0] = [str(w8a8_dir.parents[1]), str(w8a8_dir)]\n"
        "import config as w8a8_cfg\n"
        "if 'routed_weight_dtype' in inspect.signature(w8a8_cfg.configure).parameters:\n"
        "    w8a8_cfg.configure(input_dtype='BF16', rms_norm_eps=1e-20, routed_weight_dtype='I4')\n"
        "    i4 = forward_weight_layouts(\n"
        "        tp_size=2,\n"
        "        attention_format=AttentionFormat('BF16', 1e-20, routed_weight_dtype='I4'),\n"
        "        packed_routed_weights=True,\n"
        "    )\n"
        "    assert i4['routed_w1'][0] == (40 * 24, int(w8a8_cfg.ROUTED_UP_K), int(w8a8_cfg.ROUTED_UP_N))\n"
        "    assert i4['routed_w2'][0] == (40 * 24, int(w8a8_cfg.ROUTED_DOWN_K), int(w8a8_cfg.ROUTED_DOWN_N))\n"
        "    assert i4['routed_w3'][0] == (40 * 24, int(w8a8_cfg.ROUTED_UP_K), int(w8a8_cfg.ROUTED_UP_N))\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_dspark_weights_load_bf16_and_packed_w4a8_mtp_projections():
    """DSparkA3Weights validates scales/offsets/ranges and unpacks packed W4A8 MTP attn and FFN weights."""
    from pypto_serving.model.deepseek_v41_a3.dspark import (
        DSPARK_DRAFT_LAYERS,
        DSPARK_TAP_WIDTH,
        DSparkA3Weights,
        _load_drafter_int8_projection,
    )
    from pypto_serving.model.deepseek_v41_a3.weights import AttentionFormat, V41_A3_DEFAULTS, pack_bf16_nz

    evens = torch.tensor([[3, -4, 7, -8]], dtype=torch.int8)
    odds = torch.tensor([[-2, 5, -1, 6]], dtype=torch.int8)
    packed = ((evens.view(torch.uint8) & 0xF) | ((odds.view(torch.uint8) & 0xF) << 4)).view(torch.int8)

    class FakeMtpCheckpoint:
        quant_description = {
            "mtp.0.ffn.experts.1.w1.weight": "W4A8_DYNAMIC",
            "mtp.0.ffn.experts.2.w1.weight": "W4A8_DYNAMIC",
            "mtp.0.ffn.experts.3.w1.weight": "W4A8_DYNAMIC",
            "mtp.0.ffn.experts.4.w1.weight": "W4A8_DYNAMIC",
        }
        tensors = {
            "mtp.0.ffn.experts.0.w1.weight": torch.tensor([[1.27, -0.635], [0.0, 2.54]], dtype=torch.bfloat16),
            "mtp.0.ffn.experts.1.w1.weight": packed,
            "mtp.0.ffn.experts.1.w1.weight_scale": torch.tensor([[0.25], [0.5]], dtype=torch.float32),
            "mtp.0.ffn.experts.1.w1.weight_offset": torch.zeros((2, 1), dtype=torch.float32),
            "mtp.0.ffn.experts.2.w1.weight": torch.full((2, 4), 9, dtype=torch.int8),
            "mtp.0.ffn.experts.2.w1.weight_scale": torch.ones((2, 1), dtype=torch.float32),
            "mtp.0.ffn.experts.3.w1.weight": packed,
            "mtp.0.ffn.experts.3.w1.weight_scale": torch.tensor([[0.25], [0.5]], dtype=torch.float32),
            "mtp.0.ffn.experts.3.w1.weight_offset": torch.tensor([[1.0], [0.0]], dtype=torch.float32),
            "mtp.0.ffn.experts.4.w1.weight": packed,
            "mtp.0.ffn.experts.4.w1.weight_scale": torch.tensor([[0.0], [0.5]], dtype=torch.float32),
        }

        def tensor(self, name: str):
            return self.tensors[name]

    cp = FakeMtpCheckpoint()
    bf16_q, bf16_s = _load_drafter_int8_projection(cp, "mtp.0.ffn.experts.0.w1")
    assert bf16_q.dtype == torch.int8 and bf16_q.shape == (2, 2)
    assert bf16_s.dtype == torch.float32 and bf16_s.shape == (2,)
    assert torch.allclose(
        bf16_q.float() * bf16_s[:, None],
        cp.tensors["mtp.0.ffn.experts.0.w1.weight"].float(),
        atol=2e-2,
    )

    w4_q, w4_s = _load_drafter_int8_projection(cp, "mtp.0.ffn.experts.1.w1")
    assert torch.equal(w4_q, torch.stack((evens, odds), dim=1).reshape(2, 4))
    assert torch.allclose(w4_s, torch.tensor([0.25, 0.5]))

    with pytest.raises(ValueError, match="out of \\[-8, 7\\]"):
        _load_drafter_int8_projection(cp, "mtp.0.ffn.experts.2.w1")
    with pytest.raises(ValueError, match="zero-offset"):
        _load_drafter_int8_projection(cp, "mtp.0.ffn.experts.3.w1")
    with pytest.raises(ValueError, match="invalid quantization scales"):
        _load_drafter_int8_projection(cp, "mtp.0.ffn.experts.4.w1")

    # Verify build_context_tensors and build_drafter_lane_tensors unpack packed W4A8 mtp.{l}.attn.{wq_a,wkv,wq_b}.
    from dataclasses import replace

    small_dims = replace(
        V41_A3_DEFAULTS,
        hidden_size=32,
        q_lora_rank=32,
        head_dim=32,
        num_attention_heads=4,
        o_groups=2,
        o_lora_rank=16,
        moe_intermediate_size=32,
        shared_nz_panel=16,
        vocab_size=64,
    )

    def _pack_w4(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        full = torch.randint(-8, 8, (rows, cols), dtype=torch.int8)
        pair = full.reshape(rows // 2, 2, cols).view(torch.uint8)
        p = ((pair[:, 0] & 0xF) | ((pair[:, 1] & 0xF) << 4)).view(torch.int8).contiguous()
        sc = torch.full((rows, 1), 0.125, dtype=torch.float32)
        return full, p, sc

    full_tensors: dict[str, torch.Tensor] = {
        "mtp.0.main_proj.weight": torch.ones((small_dims.hidden_size, DSPARK_TAP_WIDTH), dtype=torch.bfloat16),
        "mtp.0.main_norm.weight": torch.ones((small_dims.hidden_size,), dtype=torch.bfloat16),
        "mtp.2.norm.weight": torch.ones((small_dims.hidden_size,), dtype=torch.bfloat16),
        "mtp.2.head.weight": torch.ones((small_dims.vocab_size, small_dims.hidden_size), dtype=torch.bfloat16),
    }
    full_qdesc: dict[str, str] = {}
    expected_wkv_l0 = None
    for layer in range(DSPARK_DRAFT_LAYERS):
        p = f"mtp.{layer}"
        full_tensors[f"{p}.hc_attn_fn"] = torch.zeros((16, small_dims.hidden_size * 4), dtype=torch.float32)
        full_tensors[f"{p}.hc_attn_scale"] = torch.ones((3,), dtype=torch.float32)
        full_tensors[f"{p}.hc_attn_base"] = torch.zeros((16,), dtype=torch.float32)
        full_tensors[f"{p}.attn_norm.weight"] = torch.ones((small_dims.hidden_size,), dtype=torch.bfloat16)
        full_tensors[f"{p}.attn.q_norm.weight"] = torch.ones((small_dims.q_lora_rank,), dtype=torch.bfloat16)
        full_tensors[f"{p}.attn.kv_norm.weight"] = torch.ones((small_dims.head_dim,), dtype=torch.bfloat16)
        full_tensors[f"{p}.attn.attn_sink"] = torch.zeros((small_dims.num_attention_heads,), dtype=torch.float32)
        for name, out_rows, in_cols in (
            ("wq_a", small_dims.q_lora_rank, small_dims.hidden_size),
            ("wkv", small_dims.head_dim, small_dims.hidden_size),
            ("wq_b", small_dims.num_attention_heads * small_dims.head_dim, small_dims.q_lora_rank),
        ):
            full_w, packed_w, sc_w = _pack_w4(out_rows, in_cols)
            if layer == 0 and name == "wkv":
                expected_wkv_l0 = (full_w.float() * sc_w).bfloat16().t().contiguous()
            full_tensors[f"{p}.attn.{name}.weight"] = packed_w
            full_tensors[f"{p}.attn.{name}.weight_scale"] = sc_w
            full_qdesc[f"{p}.attn.{name}.weight"] = "W4A8_DYNAMIC"
        o_in = small_dims.num_attention_heads * small_dims.head_dim // small_dims.o_groups
        full_tensors[f"{p}.attn.wo_a.weight"] = torch.ones(
            (small_dims.o_groups * small_dims.o_lora_rank, o_in), dtype=torch.bfloat16
        )
        full_tensors[f"{p}.attn.wo_b.weight"] = torch.ones(
            (small_dims.hidden_size, small_dims.o_groups * small_dims.o_lora_rank), dtype=torch.bfloat16
        )
        full_tensors[f"{p}.hc_ffn_fn"] = torch.zeros((16, small_dims.hidden_size * 4), dtype=torch.float32)
        full_tensors[f"{p}.hc_ffn_scale"] = torch.ones((3,), dtype=torch.float32)
        full_tensors[f"{p}.hc_ffn_base"] = torch.zeros((16,), dtype=torch.float32)
        full_tensors[f"{p}.ffn_norm.weight"] = torch.ones((small_dims.hidden_size,), dtype=torch.bfloat16)
        full_tensors[f"{p}.ffn.gate.weight"] = torch.zeros((128, small_dims.hidden_size), dtype=torch.float32)
        full_tensors[f"{p}.ffn.gate.bias"] = torch.zeros((128,), dtype=torch.float32)

    for inp_dtype in ("BF16", "I8"):
        read_counts: dict[str, int] = {}

        class FakeFullMtpCp:
            dims = small_dims
            attention_format = AttentionFormat(inp_dtype, 1e-6, routed_weight_dtype="I4")
            quant_description = full_qdesc
            tensors = full_tensors
            weight_map = {k: "mtp.safetensors" for k in full_tensors}

            def tensor(self, name: str):
                read_counts[name] = read_counts.get(name, 0) + 1
                return self.tensors[name]

        dw = DSparkA3Weights(FakeFullMtpCp(), tp_size=2, ep_size=16, include_drafter=True)
        ctx_out = dw.build_context_tensors()
        assert read_counts["mtp.0.attn.wkv.weight"] == 1
        assert torch.equal(
            ctx_out["wkv"][0],
            pack_bf16_nz(expected_wkv_l0).reshape_as(ctx_out["wkv"][0]),
        )
        read_counts.clear()
        lane_out = dw.build_drafter_lane_tensors(tp_rank=0)
        assert read_counts["mtp.0.attn.wq_a.weight"] == 1
        assert read_counts["mtp.0.attn.wkv.weight"] == 1
        assert read_counts["mtp.0.attn.wq_b.weight"] == 1
        assert lane_out["wq_a"].shape[0] == DSPARK_DRAFT_LAYERS
        assert lane_out["wkv"].shape[0] == DSPARK_DRAFT_LAYERS
        assert lane_out["wq_b"].shape[0] == DSPARK_DRAFT_LAYERS


def test_load_w8a8_modules_routed_weight_dtype_compat(monkeypatch, tmp_path):
    """load_w8a8_modules supports older pypto-lib for I8, forwards I4 when supported, and tags _i4."""
    import importlib
    import sys
    from types import ModuleType, SimpleNamespace

    from pypto_serving.model.deepseek_v41_a3 import lib_loader
    from pypto_serving.model.deepseek_v41_a3.weights import AttentionFormat

    w8a8_dir = tmp_path / "models" / "deepseek_v4_1_flash_w8a8"
    w8a8_dir.mkdir(parents=True)
    (w8a8_dir / "config.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    calls: list[dict[str, object]] = []

    fake_cfg = ModuleType("config")

    def legacy_configure(
        *,
        input_dtype="I8",
        rms_norm_eps=1e-6,
        tp=4,
        dp=4,
        ep=16,
        request_slots=8,
        decode_capacity=16,
        capture_decode_taps=False,
        engram_storage="host",
        fused_moe=False,
    ):
        calls.append({"input_dtype": input_dtype, "fused_moe": fused_moe})

    fake_cfg.configure = legacy_configure  # type: ignore[attr-defined]
    fake_modules = {
        "config": fake_cfg,
        "engram": ModuleType("engram"),
        "utils": ModuleType("utils"),
    }
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_modules[name])

    loaded = lib_loader.load_w8a8_modules(
        attention_format=AttentionFormat("BF16", 1e-20, routed_weight_dtype="I8"),
        phases=(),
        lib_root=tmp_path,
    )
    assert loaded["config"] is fake_cfg
    assert len(calls) == 1

    with pytest.raises(RuntimeError, match="routed_weight_dtype='I4' requires a pypto-lib"):
        lib_loader.load_w8a8_modules(
            attention_format=AttentionFormat("BF16", 1e-20, routed_weight_dtype="I4"),
            phases=(),
            lib_root=tmp_path,
        )

    def modern_configure(
        *,
        input_dtype="I8",
        rms_norm_eps=1e-6,
        routed_weight_dtype="I8",
        tp=4,
        dp=4,
        ep=16,
        request_slots=8,
        decode_capacity=16,
        capture_decode_taps=False,
        engram_storage="host",
        fused_moe=False,
    ):
        calls.append({
            "input_dtype": input_dtype,
            "routed_weight_dtype": routed_weight_dtype,
            "fused_moe": fused_moe,
        })

    fake_cfg.configure = modern_configure  # type: ignore[attr-defined]
    calls.clear()
    lib_loader.load_w8a8_modules(
        attention_format=AttentionFormat("BF16", 1e-20, routed_weight_dtype="I4"),
        phases=(),
        lib_root=tmp_path,
    )
    assert calls == [{"input_dtype": "BF16", "routed_weight_dtype": "I4", "fused_moe": False}]

    compiled_names: list[str] = []

    class _SpyCompiler:
        def __init__(self, **kwargs):
            pass

        def compile(self, name: str, fn: object) -> object:
            compiled_names.append(name)
            return fn

    monkeypatch.setattr(lib_loader, "KernelCompiler", _SpyCompiler)
    i4_mods = {
        "config": SimpleNamespace(ROUTED_WEIGHT_DTYPE="I4", DECODE_CAPACITY=32, ENGRAM_STORAGE="device"),
        "prefill_fwd": SimpleNamespace(l3_prefill_fwd="p_fn"),
        "decode_fwd": SimpleNamespace(l3_decode_fwd="d_fn"),
        "decode_fwd_dspark": SimpleNamespace(l3_decode_fwd_dspark="ds_fn"),
    }
    lib_loader.compile_a3_programs(
        i4_mods,
        run_config="rc",
        phases=("prefill", "decode"),
        tp_size=1,
        include_fused_dspark=True,
    )
    assert compiled_names == [
        "v41_a3_prefill_fwd_device_engram_i4",
        "v41_a3_decode_fwd_cap32_i4",
        "v41_a3_decode_fwd_dspark_cap32_i4",
    ]



