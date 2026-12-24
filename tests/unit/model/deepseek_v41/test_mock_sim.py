# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for DeepSeek V4.1 CPU-only timed mock simulator."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from pypto_serving.config.types import (
    DecodeBatch,
    KVCacheGroupSpec,
    KVCacheSpec,
    PrefillBatch,
    RuntimeConfig,
    SamplingParams,
)
from pypto_serving.model.deepseek_v41.mock_sim import (
    DeepSeekV41TimedMockExecutor,
    V41MockTimingConfig,
)


def _make_runtime(dp: int = 4, max_requests: int = 8) -> RuntimeConfig:
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=dp,
            sliding_window=256,
            max_blocks_per_seq=3,
            num_blocks=64,
            max_requests_per_partition=max_requests,
            prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            name="c2a",
            layer_indices=(1,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=dp,
            sliding_window=None,
            max_blocks_per_seq=64,
            num_blocks=256,
            max_requests_per_partition=max_requests,
            prefix_cacheable=True,
        ),
        KVCacheGroupSpec(
            name="c1a",
            layer_indices=(2,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=dp,
            sliding_window=None,
            max_blocks_per_seq=64,
            num_blocks=256,
            max_requests_per_partition=max_requests,
            prefix_cacheable=True,
        ),
    )
    return RuntimeConfig(
        page_size=128,
        max_seq_len=4096,
        max_batch_size=dp * max_requests,
        max_num_batched_tokens=dp * 4096,
        max_num_batched_tokens_per_partition=4096,
        num_speculative_tokens=3,
        kv_cache_groups=groups,
    )


def test_timed_mock_executor_async_prefill_and_dspark_decode_lifecycle(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    monkeypatch.setenv("PYPTO_V41_DECODE_BUCKETING", "all")
    monkeypatch.setenv("PYPTO_DSV41_LM_HEAD_TP", "1")

    runtime = _make_runtime(dp=4, max_requests=4)
    model_cfg = SimpleNamespace(model_id="dsv41-mock", vocab_size=1024, max_position_embeddings=4096, hidden_size=64)
    record = SimpleNamespace(config=model_cfg, runtime=runtime)
    model = SimpleNamespace(config=model_cfg, runtime=runtime)

    executor = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3))
    try:
        pages = executor.register_model("dsv41-mock", record)
        assert pages == 12
        sizes = executor.cache_group_sizes("dsv41-mock")
        assert sizes["window"] == 12
        assert sizes["c2a"] == sizes["c1a"] == 4 * 64
        assert executor.supports_async_prefill_reclaim is True
        assert executor.supports_async_terminal_prefill is True
        assert executor.supports_deferred_prefill_finalize is True
        assert executor.supports_async_decode_reclaim is True

        blocks = {"window": (0,), "c2a": (0,), "c1a": (0,)}
        # Chunk 0 (non-terminal) on slot 0
        batch0 = PrefillBatch(
            request_ids=["req1"],
            token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            input_embeddings=None,
            seq_lens=[4],
            chunk_offsets=[0],
            chunk_starts=[0],
            chunk_lens=[4],
            prompt_lens=[8],
            block_ids=[[0]],
            block_ids_by_group=[blocks],
            read_block_ids_by_group=[{}],
            cache_partitions=[0],
        )
        prep0 = executor.prepare_prefill(model, batch0, buffer_slot=0)
        assert prep0 is not None
        pend0 = executor.dispatch_prepared_prefill(model, batch0, prep0)
        assert pend0.wait_for_scratch is None

        # Chunk 1 (continuation + terminal) overlaps on slot 1 before chunk 0 reclaims
        batch1 = PrefillBatch(
            request_ids=["req1"],
            token_ids=torch.tensor([5, 6, 7, 8], dtype=torch.long),
            input_embeddings=None,
            seq_lens=[8],
            chunk_offsets=[0],
            chunk_starts=[4],
            chunk_lens=[4],
            prompt_lens=[8],
            block_ids=[[0]],
            block_ids_by_group=[blocks],
            read_block_ids_by_group=[{}],
            cache_partitions=[0],
            sampling_params={"req1": SamplingParams(temperature=0.0, top_p=1.0)},
        )
        prep1 = executor.prepare_prefill(model, batch1, buffer_slot=1)
        assert prep1 is not None
        pend1 = executor.dispatch_prepared_prefill(model, batch1, prep1)

        res0 = executor.reclaim_prepared_prefill(pend0)
        assert res0.sampled_token_ids is None
        res1 = executor.reclaim_prepared_prefill(pend1)
        assert res1.sampled_token_ids is not None
        first_tok = int(res1.sampled_token_ids[0].item())
        assert 0 <= first_tok < model_cfg.vocab_size

        executor.finalize_prefill(model, ["req1"], [first_tok], defer_device_copy=True)

        # Two overlapping decode steps
        decode_batch0 = DecodeBatch(
            request_ids=["req1"],
            token_ids=torch.tensor([[first_tok]], dtype=torch.long),
            hidden_states=None,
            seq_lens=torch.tensor([9], dtype=torch.int32),
            block_ids=[[0]],
            block_ids_by_group=[blocks],
            cache_partitions=[0],
        )
        dprep0 = executor.prepare_decode(model, decode_batch0, buffer_slot=0)
        dpend0 = executor.dispatch_prepared_decode(model, decode_batch0, dprep0)
        dres0 = executor.reclaim_prepared_decode(dpend0)
        assert dres0.accepted_token_ids is not None
        assert 1 <= len(dres0.accepted_token_ids[0]) <= 4

        executor.release_finished_requests(["req1"])
        stats = executor.stats_snapshot()["dsv41-mock"]
        assert stats["prefill_steps"] == 2
        assert stats["decode_steps"] == 1
        assert stats["max_in_flight_prefills"] == 2
    finally:
        executor.close()


def test_timed_mock_timing_model_reflects_bucketing_and_lm_head_tp(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = _make_runtime(dp=4, max_requests=8)
    model_cfg = SimpleNamespace(model_id="m", vocab_size=1024, max_position_embeddings=4096, hidden_size=64)
    record = SimpleNamespace(config=model_cfg, runtime=runtime)

    ex = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3), lm_head_tp_size=1)
    try:
        ex.register_model("m", record)
        runner = ex.runners["m"]

        from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestSlice

        unbalanced = ForwardStep(
            "decode",
            (
                RequestSlice("r0", 0, 0, 512, (1, 0, 0, 0), 512, {}),
                RequestSlice("r1", 0, 1, 512, (1, 0, 0, 0), 512, {}),
                RequestSlice("r2", 1, 0, 512, (1, 0, 0, 0), 512, {}),
            ),
            1,
        )
        # Warm cache key for both modes
        monkeypatch.setenv("PYPTO_V41_DECODE_BUCKETING", "0")
        runner._estimate_decode_ms(unbalanced)
        ms_nobkt, meta_nobkt = runner._estimate_decode_ms(unbalanced)

        monkeypatch.setenv("PYPTO_V41_DECODE_BUCKETING", "all")
        runner._estimate_decode_ms(unbalanced)
        ms_bkt, meta_bkt = runner._estimate_decode_ms(unbalanced)

        assert meta_nobkt["uniform"] is False
        assert meta_bkt["uniform"] is True
        # Non-uniform skew penalty (2.7ms) makes nobucket slower than uniform bucketed
        assert ms_nobkt > ms_bkt + 2.0
    finally:
        ex.close()


def test_mock_timing_config_env_overrides(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.25")
    monkeypatch.setenv("PYPTO_V41_MOCK_DECODE_BASE_MS", "9.5")
    monkeypatch.setenv("PYPTO_V41_MOCK_WINDOW_PAGES", "128")
    cfg = V41MockTimingConfig.from_env()
    assert cfg.time_scale == 0.25
    assert cfg.decode_base_ms == 9.5
    assert cfg.window_pages == 128


def test_timed_mock_selects_printable_token_from_tokenizer_adapter(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = _make_runtime(dp=2, max_requests=4)
    model_cfg = SimpleNamespace(
        model_id="m-tok", vocab_size=4096, max_position_embeddings=4096, hidden_size=64, eos_token_id=2,
    )

    class _AdapterLikeTokenizer:
        all_special_ids = (1, 2)
        eos_token_ids = (2,)

        def encode(self, text: str) -> list[int]:
            return [2, 100, 777]

        def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
            return {100: "\ufffd", 777: " hello"}.get(token_ids[0], "")

    record = SimpleNamespace(config=model_cfg, runtime=runtime, tokenizer=_AdapterLikeTokenizer())
    ex = DeepSeekV41TimedMockExecutor(device_ids=(0, 1))
    try:
        ex.register_model("m-tok", record)
        assert ex.timing.output_token_id == 777
    finally:
        ex.close()


def test_timed_mock_pd_extension_contract_and_import_flow(monkeypatch):
    from pypto_serving.model.deepseek_v41.pd import STATE, V41Adapter
    from pypto_serving.pd.worker import WorkerSettings

    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    pf_runtime = _make_runtime(dp=4, max_requests=4)
    dc_runtime = _make_runtime(dp=4, max_requests=8)
    model_cfg = SimpleNamespace(model_id="dsv41", vocab_size=4096, max_position_embeddings=4096, hidden_size=64)

    pf_settings = WorkerSettings("boot-p", "127.0.0.1", "fabric_v2", 64, 4, role="prefill")
    dc_settings = WorkerSettings("boot-d", "127.0.0.1", "fabric_v2", 64, 4, role="decode")

    pf_ex = DeepSeekV41TimedMockExecutor(
        device_ids=(0, 1, 2, 3),
        runner_extension_factory=lambda runner: V41Adapter.worker_factory(settings=pf_settings, runner=runner),
    )
    dc_ex = DeepSeekV41TimedMockExecutor(
        device_ids=(0, 1, 2, 3),
        runner_extension_factory=lambda runner: V41Adapter.worker_factory(settings=dc_settings, runner=runner),
    )
    try:
        pf_ex.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=pf_runtime))
        dc_ex.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=dc_runtime))
        (pf_ext,) = pf_ex.runtime_extensions()
        (dc_ext,) = dc_ex.runtime_extensions()

        pf_reg = pf_ext.transfer.prepare()
        dc_reg = dc_ext.transfer.prepare()
        pf_contract = V41Adapter.contract("dsv41", pf_reg["geometry"])
        dc_contract = V41Adapter.contract("dsv41", dc_reg["geometry"])
        assert pf_contract == dc_contract

        pf_ext.transfer.install(dc_reg)
        dc_ext.transfer.install(pf_reg)

        reserved = dc_ext.handle("reserve_state", {"request": "r1", "partition": 0, "prompt_len": 128})
        assert STATE in reserved
        dc_ext.handle("commit_state", {
            "request": "r1",
            "tokens": tuple(range(128)),
            "pages": {"window": (0,), "c2a": (0,), "c1a": (0,)},
            "hit": 0,
            "first_token": 777,
        })
        dc_ext.handle("discard_state", "r1")
    finally:
        pf_ex.close()
        dc_ex.close()


def test_mock_sim_hbm_sizing_and_k5_config(monkeypatch):
    from dataclasses import replace

    from pypto_serving.model.deepseek_v41.serving_config import resolve_draft_tokens

    monkeypatch.setenv("PYPTO_V41_MOCK_SIM", "1")
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    monkeypatch.setenv("PYPTO_V41_KV_HBM_SIZING", "1")
    assert resolve_draft_tokens({"method": "dspark", "num_speculative_tokens": 5}, None) == 5

    base = _make_runtime(dp=8, max_requests=16)
    runtime = replace(
        base,
        max_seq_len=1048576,
        num_speculative_tokens=5,
        ring_heap=[16 << 30, 0, 0, 0],
        kv_cache_groups=tuple(
            replace(g, max_blocks_per_seq=3 if g.sliding_window is not None else 8192)
            for g in base.kv_cache_groups
        ),
    )
    model_cfg = SimpleNamespace(model_id="dsv41", vocab_size=4096, max_position_embeddings=1048576, hidden_size=64)
    ex = DeepSeekV41TimedMockExecutor(device_ids=tuple(range(8)), lm_head_tp_size=1)
    try:
        ex.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=runtime))
        sizes = ex.cache_group_sizes("dsv41")
        assert sizes["window"] == 48
        assert sizes["c2a"] == sizes["c1a"] == 190976
    finally:
        ex.close()
