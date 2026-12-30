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

import pytest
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


def test_decode_kv_term_uses_per_rank_sum_not_cross_rank_product(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    monkeypatch.setenv("PYPTO_V41_DECODE_BUCKETING", "0")
    monkeypatch.setenv("PYPTO_V41_MOCK_DECODE_BASE_MS", "10.0")
    monkeypatch.setenv("PYPTO_V41_MOCK_DECODE_PER_REQ_MS", "0.5")
    monkeypatch.setenv("PYPTO_V41_MOCK_DECODE_KV_MS", "0.01")
    monkeypatch.setenv("PYPTO_V41_MOCK_DECODE_SKEW_MS", "0.0")
    runtime = _make_runtime(dp=4, max_requests=8)
    model_cfg = SimpleNamespace(model_id="m", vocab_size=1024, max_position_embeddings=524288, hidden_size=64)
    record = SimpleNamespace(config=model_cfg, runtime=runtime)

    ex = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3), lm_head_tp_size=1)
    try:
        ex.register_model("m", record)
        runner = ex.runners["m"]

        from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestSlice

        # Rank 0 has 4 short requests (4 * 10K = 40K total KV);
        # Rank 1 has 1 long request (200K total KV).
        # Busiest rank by KV sum is Rank 1 (200K), NOT max_reqs(4) * max_mean(200K) = 800K.
        step = ForwardStep(
            "decode",
            (
                RequestSlice("r0", 0, 0, 10_000, (1, 0, 0, 0), 10_000, {}),
                RequestSlice("r1", 0, 1, 10_000, (1, 0, 0, 0), 10_000, {}),
                RequestSlice("r2", 0, 2, 10_000, (1, 0, 0, 0), 10_000, {}),
                RequestSlice("r3", 0, 3, 10_000, (1, 0, 0, 0), 10_000, {}),
                RequestSlice("r4", 1, 0, 200_000, (1, 0, 0, 0), 200_000, {}),
            ),
            1,
        )
        # Warm calendar key, then measure steady-state estimate
        runner._estimate_decode_ms(step)
        ms, _ = runner._estimate_decode_ms(step)
        expected = 10.0 + 0.5 * 4 + 0.01 * 200.0
        assert ms == pytest.approx(expected, abs=1e-6)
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


def test_mock_config_rejects_unknown_keys(tmp_path, monkeypatch):
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text('{"decode_base_ms": 8.0, "typo_key": 123}', encoding="utf-8")
    monkeypatch.setenv("PYPTO_V41_MOCK_CONFIG", str(bad_cfg))
    with pytest.raises(ValueError, match="Unknown V41MockTimingConfig key"):
        V41MockTimingConfig.from_env()


def test_k5_requires_matching_accept_probs(tmp_path, monkeypatch):
    from dataclasses import replace

    from pypto_serving.model.deepseek_v41.serving_config import resolve_draft_tokens

    monkeypatch.setenv("PYPTO_V41_MOCK_SIM", "1")
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    assert resolve_draft_tokens({"method": "dspark", "num_speculative_tokens": 5}, None) == 5

    runtime = replace(_make_runtime(dp=4, max_requests=4), num_speculative_tokens=5)
    model_cfg = SimpleNamespace(model_id="dsv41", vocab_size=4096, max_position_embeddings=4096, hidden_size=64)

    # Default K=3 dspark_accept_probs (len 4) must fail fast when K=5 is configured.
    ex_bad = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3), lm_head_tp_size=1)
    try:
        with pytest.raises(ValueError, match="dspark_accept_probs must have length 6"):
            ex_bad.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=runtime))
    finally:
        ex_bad.close()

    # Matching length-6 distribution succeeds.
    k5_cfg = tmp_path / "k5.json"
    k5_cfg.write_text('{"dspark_accept_probs": [0.05, 0.15, 0.20, 0.25, 0.20, 0.15]}', encoding="utf-8")
    monkeypatch.setenv("PYPTO_V41_MOCK_CONFIG", str(k5_cfg))
    ex_ok = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3), lm_head_tp_size=1)
    try:
        ex_ok.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=runtime))
        sizes = ex_ok.cache_group_sizes("dsv41")
        assert sizes["window"] == 12
        assert sizes["c2a"] == sizes["c1a"] == 256
    finally:
        ex_ok.close()


def test_k0_host_sampling_prefill_and_decode_lifecycle(monkeypatch):
    from dataclasses import replace

    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = replace(_make_runtime(dp=4, max_requests=4), num_speculative_tokens=0)
    model_cfg = SimpleNamespace(model_id="k0", vocab_size=512, max_position_embeddings=4096, hidden_size=64)
    record = SimpleNamespace(config=model_cfg, runtime=runtime)
    model = SimpleNamespace(config=model_cfg, runtime=runtime)

    ex = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3))
    try:
        ex.register_model("k0", record)
        blocks = {"window": (0,), "c2a": (0,), "c1a": (0,)}
        # Terminal prefill with empty sampling_params (host sampling path, e.g. min_tokens mask).
        pf_batch = PrefillBatch(
            request_ids=["r0"],
            token_ids=torch.arange(1, 9, dtype=torch.long),
            input_embeddings=None,
            seq_lens=[8],
            chunk_offsets=[0],
            chunk_starts=[0],
            chunk_lens=[8],
            prompt_lens=[8],
            block_ids=[[0]],
            block_ids_by_group=[blocks],
            read_block_ids_by_group=[{}],
            cache_partitions=[0],
            sampling_params={},
        )
        pf_res = ex.run_prefill(model, pf_batch)
        assert pf_res.sampled_token_ids is None
        assert pf_res.logits is not None and tuple(pf_res.logits.shape) == (1, 512)
        first_tok = int(torch.argmax(pf_res.logits[0]).item())
        ex.finalize_prefill(model, ["r0"], [first_tok])

        # K0 decode must succeed without anchor_token and return CPU logits when host-sampled.
        dc_batch = DecodeBatch(
            request_ids=["r0"],
            token_ids=torch.tensor([[first_tok]], dtype=torch.long),
            hidden_states=None,
            seq_lens=torch.tensor([9], dtype=torch.int32),
            block_ids=[[0]],
            block_ids_by_group=[blocks],
            cache_partitions=[0],
            allow_device_greedy_sampling=False,
        )
        dc_res = ex.run_decode(model, dc_batch)
        assert dc_res.sampled_token_ids is None
        assert dc_res.logits is not None and tuple(dc_res.logits.shape) == (1, 512)

        # Device greedy sampling path for K0 returns sampled_token_ids.
        dc_batch_dev = DecodeBatch(
            request_ids=["r0"],
            token_ids=torch.tensor([[int(torch.argmax(dc_res.logits[0]).item())]], dtype=torch.long),
            hidden_states=None,
            seq_lens=torch.tensor([10], dtype=torch.int32),
            block_ids=[[0]],
            block_ids_by_group=[blocks],
            cache_partitions=[0],
            allow_device_greedy_sampling=True,
        )
        dc_res_dev = ex.run_decode(model, dc_batch_dev)
        assert dc_res_dev.sampled_token_ids is not None and len(dc_res_dev.sampled_token_ids) == 1
    finally:
        ex.close()


def test_dispatch_failure_rolls_back_in_flight_counters(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = _make_runtime(dp=4, max_requests=4)
    model_cfg = SimpleNamespace(model_id="err", vocab_size=512, max_position_embeddings=4096, hidden_size=64)
    record = SimpleNamespace(config=model_cfg, runtime=runtime)
    model = SimpleNamespace(config=model_cfg, runtime=runtime)

    ex = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3))
    try:
        ex.register_model("err", record)
        runner = ex.runners["err"]
        blocks = {"window": (0,), "c2a": (0,), "c1a": (0,)}
        batch = PrefillBatch(
            request_ids=["r0"],
            token_ids=torch.arange(1, 9, dtype=torch.long),
            input_embeddings=None,
            seq_lens=[8],
            chunk_offsets=[0],
            chunk_starts=[0],
            chunk_lens=[8],
            prompt_lens=[8],
            block_ids=[[0]],
            block_ids_by_group=[blocks],
            read_block_ids_by_group=[{}],
            cache_partitions=[0],
        )
        prepared = ex.prepare_prefill(model, batch, buffer_slot=0)

        def _boom(*_args, **_kwargs):
            raise RuntimeError("injected submit failure")

        monkeypatch.setattr(runner._device_queue, "submit", _boom)
        with pytest.raises(RuntimeError, match="injected submit failure"):
            ex.dispatch_prepared_prefill(model, batch, prepared)
        assert runner._in_flight_prefills == 0
        assert not runner._in_flight_prefill_slots
    finally:
        ex.close()


def test_pd_extension_matches_drain_and_async_release_semantics(monkeypatch):
    from pypto_serving.model.deepseek_v41.pd import V41Adapter
    from pypto_serving.pd.worker import WorkerSettings

    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = _make_runtime(dp=4, max_requests=4)
    model_cfg = SimpleNamespace(model_id="dsv41", vocab_size=4096, max_position_embeddings=4096, hidden_size=64)
    dc_settings = WorkerSettings("boot-d", "127.0.0.1", "fabric_v2", 64, 4, role="decode")
    dc_ex = DeepSeekV41TimedMockExecutor(
        device_ids=(0, 1, 2, 3),
        runner_extension_factory=lambda runner: V41Adapter.worker_factory(settings=dc_settings, runner=runner),
    )
    try:
        dc_ex.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=runtime))
        (dc_ext,) = dc_ex.runtime_extensions()
        assert all(dc_ext.is_host_only_command(op) for op in V41Adapter.independent_state_operations)
        assert not dc_ext.is_host_only_command("discard_state")
        assert dc_ex.supports_async_finished_release is False
    finally:
        dc_ex.close()


def test_prefill_ep_weight_splits_max_and_mean_rank_tokens(tmp_path, monkeypatch):
    bad_cfg = tmp_path / "bad_ep.json"
    bad_cfg.write_text('{"prefill_ep_weight": 1.5}', encoding="utf-8")
    monkeypatch.setenv("PYPTO_V41_MOCK_CONFIG", str(bad_cfg))
    with pytest.raises(ValueError, match="prefill_ep_weight"):
        V41MockTimingConfig.from_env()

    ep_cfg = tmp_path / "ep_half.json"
    ep_cfg.write_text(
        '{"prefill_base_ms": 10.0, "prefill_per_token_ms": 0.04, "prefill_ep_weight": 0.5, "prefill_attn_quad_ms_per_m": 0.0}',
        encoding="utf-8",
    )
    monkeypatch.setenv("PYPTO_V41_MOCK_CONFIG", str(ep_cfg))
    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = _make_runtime(dp=4, max_requests=4)
    model_cfg = SimpleNamespace(model_id="ep", vocab_size=512, max_position_embeddings=4096, hidden_size=64)
    ex = DeepSeekV41TimedMockExecutor(device_ids=(0, 1, 2, 3))
    try:
        ex.register_model("ep", SimpleNamespace(config=model_cfg, runtime=runtime))
        runner = ex.runners["ep"]
        # 1 active rank out of 4 with 1000 tokens -> max_tok=1000, mean_tok=250, eff_tok=625
        step_one = SimpleNamespace(
            requests=(SimpleNamespace(partition=0, token_ids=tuple(range(1000)), start=0),),
            terminal_prefill=(True,),
        )
        ms_one, meta_one = runner._estimate_prefill_ms(step_one)
        assert meta_one["eff_rank_tokens"] == pytest.approx(625.0)
        assert ms_one == pytest.approx(10.0 + 0.04 * 625.0)

        # All 4 ranks active with 1000 tokens -> max_tok=1000, mean_tok=1000, eff_tok=1000
        step_all = SimpleNamespace(
            requests=tuple(
                SimpleNamespace(partition=r, token_ids=tuple(range(1000)), start=0)
                for r in range(4)
            ),
            terminal_prefill=(True, True, True, True),
        )
        ms_all, meta_all = runner._estimate_prefill_ms(step_all)
        assert meta_all["eff_rank_tokens"] == pytest.approx(1000.0)
        assert ms_all == pytest.approx(10.0 + 0.04 * 1000.0)

        # Pure max-rank mode (prefill_ep_weight=0.0) ignores idle ranks.
        runner.timing.prefill_ep_weight = 0.0
        ms_dense, meta_dense = runner._estimate_prefill_ms(step_one)
        assert meta_dense["eff_rank_tokens"] == pytest.approx(1000.0)
        assert ms_dense == pytest.approx(10.0 + 0.04 * 1000.0)
    finally:
        ex.close()


def test_pd_extension_draft_window_geometry_matches_real_contract(monkeypatch):
    from pypto_serving.model.deepseek_v41.dspark_resources import (
        DSPARK_DRAFT_PAGES_PER_SLOT,
        DSPARK_DRAFT_WINDOW,
    )
    from pypto_serving.model.deepseek_v41.mock_sim import _DSPARK_DRAFT_WINDOW_ROWS
    from pypto_serving.model.deepseek_v41.pd import STATE, V41Adapter
    from pypto_serving.pd.worker import WorkerSettings

    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = _make_runtime(dp=4, max_requests=6)
    model_cfg = SimpleNamespace(model_id="dsv41", vocab_size=4096, max_position_embeddings=4096, hidden_size=64)
    dc_settings = WorkerSettings("boot-d", "127.0.0.1", "fabric_v2", 64, 4, role="decode")
    dc_ex = DeepSeekV41TimedMockExecutor(
        device_ids=(0, 1, 2, 3),
        runner_extension_factory=lambda runner: V41Adapter.worker_factory(settings=dc_settings, runner=runner),
    )
    try:
        dc_ex.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=runtime))
        (dc_ext,) = dc_ex.runtime_extensions()
        geom = {g.name: g for g in dc_ext.geometry()}
        assert geom[DSPARK_DRAFT_WINDOW].blocks == geom[STATE].blocks == 7
        assert geom[DSPARK_DRAFT_WINDOW].rows == _DSPARK_DRAFT_WINDOW_ROWS * DSPARK_DRAFT_PAGES_PER_SLOT
        contract = V41Adapter.contract("dsv41", dc_ext.geometry())
        assert contract.model == "dsv41"
    finally:
        dc_ex.close()


def test_pd_extension_reserve_state_wakes_on_prefill_reclaim(monkeypatch):
    import threading

    from pypto_serving.model.deepseek_v41.pd import STATE, V41Adapter
    from pypto_serving.pd.worker import WorkerSettings

    monkeypatch.setenv("PYPTO_V41_MOCK_TIME_SCALE", "0.0")
    runtime = _make_runtime(dp=4, max_requests=4)
    model_cfg = SimpleNamespace(model_id="dsv41", vocab_size=4096, max_position_embeddings=4096, hidden_size=64)
    dc_settings = WorkerSettings("boot-d", "127.0.0.1", "fabric_v2", 64, 4, role="decode")
    dc_ex = DeepSeekV41TimedMockExecutor(
        device_ids=(0, 1, 2, 3),
        runner_extension_factory=lambda runner: V41Adapter.worker_factory(settings=dc_settings, runner=runner),
    )
    try:
        dc_ex.register_model("dsv41", SimpleNamespace(config=model_cfg, runtime=runtime))
        (dc_ext,) = dc_ex.runtime_extensions()
        runner = dc_ex.runners["dsv41"]
        # Simulate an in-flight prefill with zero in-flight decodes; releasing only
        # notifies _prefill_cond and must wake handle("reserve_state") without deadlock.
        with runner._lock:
            runner._in_flight_prefills = 1
        result_box: dict[str, object] = {}

        def _reserve():
            result_box["res"] = dc_ext.handle(
                "reserve_state", {"request": "r-wake", "partition": 0, "prompt_len": 128},
            )

        t = threading.Thread(target=_reserve, daemon=True)
        t.start()
        # Give _reserve a moment to enter _prefill_cond.wait(), then release prefill.
        import time

        time.sleep(0.05)
        with runner._prefill_cond:
            runner._in_flight_prefills = 0
            runner._prefill_cond.notify_all()
        t.join(timeout=3.0)
        assert not t.is_alive(), "reserve_state deadlocked waiting on _decode_cond instead of _prefill_cond"
        assert STATE in result_box["res"]
    finally:
        dc_ex.close()
