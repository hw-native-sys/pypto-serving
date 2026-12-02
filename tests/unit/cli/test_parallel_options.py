# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

import pypto_serving.cli.main as cli


def _parse_cli_args(argv: list[str]):
    return cli.build_parser().parse_args(argv)


@pytest.mark.parametrize(("flags", "enabled"), [
    ([], True), (["--bounded-decoder-replay"], True), (["--no-bounded-decoder-replay"], False),
])
def test_bounded_decoder_replay_reaches_runtime_config(flags, enabled):
    args = _parse_cli_args(["--model", "model", "--max-num-seqs", "8",
                            "--max-num-batched-tokens", "1024", *flags])
    runtime = cli._build_runtime_config(args, model_family="deepseek_v41", num_speculative_tokens=5)
    assert runtime.bounded_decoder_replay is enabled
    assert runtime.num_speculative_tokens == 5


@pytest.mark.parametrize("role", ("prefill", "decode"))
def test_v41_pd_ssd_options_reach_runtime_config(role, tmp_path):
    args = _parse_cli_args(["--model", "model", "--pd-role", role, "--kv-offload-bytes", "8192",
                            "--kv-ssd-bytes", "16384", "--kv-ssd-path", str(tmp_path)])
    runtime = cli._build_runtime_config(args, model_family="deepseek_v41", num_speculative_tokens=3)
    assert (runtime.kv_offload_bytes, runtime.kv_ssd_bytes, runtime.kv_ssd_path) == (8192, 16384, str(tmp_path))


@pytest.mark.parametrize(("role", "specified", "expected"), [
    (None, None, 16), ("prefill", None, 16), ("decode", None, 72),
    (None, 32, 32), ("prefill", 8, 8), ("decode", 16, 16),
])
def test_request_capacity_defaults_reach_scheduler_and_cache(tmp_path, role, specified, expected):
    model = tmp_path / "model"
    model.mkdir()
    argv = ["--model", str(model)]
    if role is not None:
        argv += ["--pd-role", role]
    if specified is not None:
        argv += ["--max-num-seqs", str(specified)]
    config = cli.build_serving_engine_config(_parse_cli_args(argv))
    assert config.max_num_running_reqs == expected
    assert config.runtime_config.max_batch_size == expected


def test_cli_keeps_generic_model_chunk_sizes_unrestricted(tmp_path):
    args = _parse_cli_args(["--model", str(tmp_path), "--long-prefill-token-threshold", "128"])
    assert cli.build_serving_engine_config(args).long_prefill_token_threshold == 128


def test_cli_keeps_dspark_chunk_sizes_under_its_kernel_contract(dspark_args):
    config = cli.build_serving_engine_config(dspark_args("--long-prefill-token-threshold", "128"))
    assert config.runtime_config.max_prefill_tokens_per_request == 128

def test_agent_scheduling_config_is_explicit_and_reaches_engine(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    options = '{"resume_capacity_ratio":0.85,"resume_wait_relax_seconds":8,' \
              '"resume_wait_growth_reserve_fraction":0.06,"resume_wait_extra_headroom_tokens":512,' \
              '"force_resume_timeout_min_seconds":1,' \
              '"force_resume_timeout_max_seconds":3}'
    args = _parse_cli_args([
        "--model", str(model_dir), "--agent-scheduling-mode", "enforce", "--agent-scheduling-config", options,
    ])
    config = cli.build_serving_engine_config(args)
    assert config.agent_scheduling_config.resume_capacity_ratio == 0.85
    assert config.agent_scheduling_config.resume_wait_relax_seconds == 8
    assert config.agent_scheduling_config.resume_wait_growth_reserve_fraction == 0.06
    assert config.agent_scheduling_config.resume_wait_extra_headroom_tokens == 512
    assert config.agent_scheduling_config.force_resume_timeout_max_seconds == 3
    args.agent_scheduling_mode = "disabled"
    with pytest.raises(ValueError, match="requires --agent-scheduling-mode enforce"):
        cli.build_serving_engine_config(args)
    args.agent_scheduling_config = []
    with pytest.raises(ValueError, match="JSON object"):
        cli.build_serving_engine_config(args)


@pytest.mark.parametrize(("flags", "runtime", "heap", "window"), [
    ([], "tensormap_and_ringbuffer", None, None),
    (["--chip-runtime", "host_build_graph"], "host_build_graph", [8 << 30, 0, 0, 0], 65536),
    (["--chip-runtime", "host_build_graph", "--ring-heap", "4096", "--ring-task-window", "512"],
     "host_build_graph", 4096, 512),
])
def test_dspark_chip_runtime_and_ring_settings(dspark_args, flags, runtime, heap, window):
    config = cli.build_serving_engine_config(dspark_args(*flags, ep=8, tokens=7))
    resolved = config.resolve_runtime_config()
    assert resolved.chip_runtime == runtime
    assert resolved.ring_heap == heap
    assert resolved.ring_task_window == window


def test_dspark_checks_requested_draft_width_before_worker_start(dspark_args):
    config = cli.build_serving_engine_config(dspark_args(ep=8, tokens=7))
    assert config.runtime_config.num_speculative_tokens == config.executor_kwargs["num_speculative_tokens"] == 7
    assert config.executor_kwargs["lm_head_tp_size"] == 4
    with pytest.raises(ValueError, match="DSpark draft count"):
        cli.build_serving_engine_config(dspark_args(ep=8, tokens=8))


@pytest.mark.parametrize(("flags", "tokens", "budget", "head_tp"), [
    ([], 0, 4096, 4),
    (["--speculative-config", '{"method":"dspark","num_speculative_tokens":3}',
      "--num-speculative-tokens", "0", "--max-num-batched-tokens", "512", "--lm-head-tp", "2"], 3, 512, 2),
])
def test_v41_uses_shared_engine_settings_and_composite_cache(tmp_path, monkeypatch, flags, tokens, budget, head_tp):
    from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
    from pypto_serving.model.deepseek_v41 import npu_runner

    model = tmp_path / "checkpoint"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text", "vocab_size": 32, "hidden_size": 8,
            "num_hidden_layers": 1, "num_attention_heads": 1, "head_dim": 8,
            "max_position_embeddings": 2048, "hc_mult": 1, "rms_norm_eps": 1e-6,
            "compress_ratios": [0], "kv_source_layer_ids": [], "index_source_layer_ids": [],
        },
    }))
    alias = tmp_path / "served-alias"
    alias.symlink_to(model, target_is_directory=True)
    group = KVCacheGroupSpec("window", (0,), KVCacheSpec(128, 16), 8, num_partitions=4)
    bindings = Mock(cache_groups=(group,), segment_topology=npu_runner.SegmentTopology.for_decode(dp=4))
    load = Mock(return_value=bindings)
    monkeypatch.setattr(npu_runner, "load_composite_bindings", load)

    args = _parse_cli_args(["--model", str(alias), "--platform", "a5", "--devices", "4,5,6,7",
                            "--dp", "4", "--ep", "4", "--async-scheduling", *flags])
    config = cli.build_serving_engine_config(args)
    load.assert_called_once_with(str(model), 1024, dp_size=4, lm_head_tp=head_tp, request_slots=16)
    assert config.model_id == alias.name and config.model_dir == str(model)
    assert config.executor_cls == "PyptoDeepSeekV41Executor"
    assert config.runtime_config.chip_runtime == "host_build_graph"
    assert config.runtime_config.ring_heap == [4 << 30, 0, 0, 0]
    assert config.executor_kwargs["lm_head_tp_size"] == head_tp
    assert config.device_id == 4 and config.worker_device_ids() == (4, 5, 6, 7)
    assert config.runtime_config.kv_cache_groups == (group,)
    assert config.runtime_config.num_speculative_tokens == tokens
    assert config.runtime_config.max_num_batched_tokens_per_partition == budget
    assert config.runtime_config.max_num_batched_tokens == config.max_num_scheduled_tokens == budget * 4
    assert config.long_prefill_token_threshold == budget
    assert config.async_scheduling is (tokens == 3)


def test_build_serving_engine_config_rejects_unsupported_deepseek_chunk_size(
    tmp_path,
):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"deepseek_v4"}')
    args = _parse_cli_args(
        ["--model", str(model_dir), "--long-prefill-token-threshold", "3072"]
    )

    with pytest.raises(
        ValueError,
        match="--long-prefill-token-threshold must be one of",
    ):
        cli.build_serving_engine_config(args)


def test_build_serving_engine_config_uses_parallel_config_for_devices(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    args = _parse_cli_args(
        [
            "--model",
            str(model_dir),
            "--devices",
            "0,1,2,3",
            "--dp",
            "2",
            "--tp",
            "2",
        ]
    )

    config = cli.build_serving_engine_config(args)

    assert config.device_id == 0
    assert config.device_ids == ()
    assert config.worker_device_ids() == (0, 1)
    assert config.parallel_config.data_parallel_size == 2
    assert config.parallel_config.tensor_parallel_size == 2
    assert config.parallel_config.replica_device_groups == ((0, 1), (2, 3))


def test_agent_scheduling_mode_is_explicit_and_single_replica_only(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    assert cli.build_serving_engine_config(
        _parse_cli_args(["--model", str(model_dir)])
    ).agent_scheduling_mode == "disabled"
    assert cli.build_serving_engine_config(
        _parse_cli_args(["--model", str(model_dir), "--agent-scheduling-mode", "enforce"])
    ).agent_scheduling_mode == "enforce"
    with pytest.raises(ValueError, match="single-replica Qwen"):
        cli.build_serving_engine_config(_parse_cli_args([
            "--model", str(model_dir), "--agent-scheduling-mode", "enforce",
            "--devices", "0,1", "--dp", "2",
        ]))


def test_agent_scheduling_cli_rejects_deepseek_v41(tmp_path):
    model_dir = tmp_path / "deepseek-v41"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"deepseek_v41"}')
    args = _parse_cli_args([
        "--model", str(model_dir), "--agent-scheduling-mode", "enforce",
    ])

    with pytest.raises(ValueError, match="DeepSeek V4.1 does not support Agent Session Scheduling"):
        cli.build_serving_engine_config(args)


def test_agent_scheduling_cli_accepts_only_standard_deepseek_k1(tmp_path):
    model_dir = tmp_path / "deepseek"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        '{"model_type":"deepseek_v4","quantization_config":{"quant_method":"compressed-tensors"}}'
    )
    common = [
        "--model", str(model_dir), "--devices", "0,1,2,3,4,5,6,7",
        "--dp", "8", "--ep", "8", "--agent-scheduling-mode", "enforce",
    ]
    k1 = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1}']
    config = cli.build_serving_engine_config(_parse_cli_args(common + k1))
    assert config.executor_cls == "PyptoDeepSeekV4Executor"
    assert config.agent_scheduling_mode == "enforce"
    for flags in ([], [*k1, "--no-enable-prefix-caching"]):
        with pytest.raises(ValueError, match="MTP K=1 and prefix caching"):
            cli.build_serving_engine_config(_parse_cli_args(common + flags))


@pytest.mark.parametrize("num_speculative_tokens", [0, 7])
def test_agent_scheduling_cli_accepts_dspark_k0_and_k7(dspark_args, num_speculative_tokens):
    args = dspark_args("--agent-scheduling-mode", "enforce", tokens=num_speculative_tokens)
    config = cli.build_serving_engine_config(args)
    assert config.executor_cls == "PyptoDeepSeekV4DSparkExecutor"
    assert config.agent_scheduling_mode == "enforce"


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("mode", ["disabled", "enforce"])
def test_pd_dspark_requires_agent_scheduling_disabled(tmp_path, dspark_args, role, mode):
    args = dspark_args(
        "--max-num-seqs", "4", "--pd-role", role, "--pd-config", str(tmp_path / "pd.json"),
        "--agent-scheduling-mode", mode, tokens=7,
    )
    if mode == "enforce":
        with pytest.raises(ValueError, match="PD deployment does not support --agent-scheduling-mode enforce"):
            cli.build_serving_engine_config(args)
    else:
        config = cli.build_serving_engine_config(args)
        assert config.executor_cls == "PyptoDeepSeekV4DSparkExecutor"
        assert config.agent_scheduling_mode == "disabled"


def test_agent_scheduling_cli_rejects_dspark_without_prefix_cache(dspark_args):
    args = dspark_args("--no-enable-prefix-caching", "--agent-scheduling-mode", "enforce", tokens=7)
    with pytest.raises(ValueError, match="prefix caching enabled"):
        cli.build_serving_engine_config(args)


def test_build_serving_engine_config_rejects_invalid_parallel_topology(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    args = _parse_cli_args(
        [
            "--model",
            str(model_dir),
            "--devices",
            "0,1,2",
            "--dp",
            "2",
            "--tp",
            "2",
        ]
    )

    with pytest.raises(ValueError, match="number of devices"):
        cli.build_serving_engine_config(args)


def test_generate_config_rejects_wrong_value_types():
    for invalid in (
        {"stream": "false"},
        {"ignore_eos": "true"},
        {"stop": "END"},
        {"stop": [1, 2]},
        {"max_new_tokens": 2.5},
        {"max_new_tokens": True},
        {"max_new_tokens": 0},
        {"temperature": -0.1},
        {"temperature": "0"},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_k": 0},
        {"top_k": "5"},
    ):
        with pytest.raises(ValueError, match="--generate-config"):
            cli._build_generate_config(invalid)


def test_generate_config_accepts_valid_values():
    config = cli._build_generate_config(
        {
            "max_new_tokens": 8,
            "temperature": 0.2,
            "top_p": 1,
            "top_k": None,
            "stop": ["END"],
            "stream": True,
            "ignore_eos": False,
        }
    )

    assert config.max_new_tokens == 8
    assert config.temperature == 0.2
    assert config.top_p == 1
    assert config.top_k is None
    assert config.stop == ("END",)
    assert config.stream is True
    assert config.ignore_eos is False


@pytest.mark.parametrize("options", [None, {"max_new_tokens": 8}])
def test_generate_config_defaults_to_greedy(options):
    config = cli._build_generate_config(options)

    assert config.temperature == 0.0


def test_default_generate_config_for_engine_aligns_v41_with_official_defaults():
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.model.deepseek_v41.pd import V41Adapter
    from pypto_serving.model.serving_config import select_model
    from pypto_serving.serving.sampling.capabilities import sampling_capabilities

    cases = (
        ("deepseek_v41", "a5", 1.0, True),
        ("deepseek_v41", "a3", 1.0, True),
        ("deepseek_v4", "a2a3", 0.0, False),
        ("qwen", "a2a3", 0.0, False),
    )
    for family, platform, expected_temp, expected_chat_max_len in cases:
        selected = select_model(family, None, None, platform=platform)
        assert selected.default_temperature == expected_temp, (family, platform)
        assert selected.default_chat_max_new_tokens_to_max_len is expected_chat_max_len, (family, platform)
        cfg_none = cli._build_generate_config(None, default_temperature=selected.default_temperature)
        assert cfg_none.temperature == expected_temp
        assert cfg_none.max_new_tokens == 256
        cfg_partial = cli._build_generate_config(
            {"max_new_tokens": 8}, default_temperature=selected.default_temperature
        )
        assert cfg_partial.temperature == expected_temp
        assert cfg_partial.max_new_tokens == 8
        cfg_explicit = cli._build_generate_config(
            {"temperature": 0.0}, default_temperature=selected.default_temperature
        )
        assert cfg_explicit.temperature == 0.0
        assert cfg_explicit.max_new_tokens == 256

    for executor_cls, expects_top_k in (
        ("PyptoDeepSeekV41Executor", False),
        ("PyptoDeepSeekV41A3Executor", False),
        ("PyptoQwen14BExecutor", True),
    ):
        caps = sampling_capabilities(executor_cls, 0)
        assert caps.supports_top_k is expects_top_k
        if expects_top_k:
            caps.validate(GenerateConfig(top_k=32))
        else:
            with pytest.raises(ValueError, match="top_k is not supported"):
                caps.validate(GenerateConfig(top_k=32))

    V41Adapter.validate(GenerateConfig(temperature=1.0, top_p=0.9))
    with pytest.raises(ValueError, match="top_k is not supported"):
        V41Adapter.validate(GenerateConfig(temperature=1.0, top_p=1.0, top_k=32))


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_dspark_topology_accepts_the_8_card_and_16_card_worlds(tp, dspark_args):
    # Attention TP determines cache partitions; expert parallelism spans the world.
    for ep in (8, 16):
        config = cli.build_serving_engine_config(dspark_args("--max-num-seqs", "8", ep=ep, tp=tp))
        assert config.parallel_config.replica_device_groups == (tuple(range(ep)),)
        assert {group.num_partitions for group in config.runtime_config.kv_cache_groups} == {ep // tp}
        assert config.executor_cls == "PyptoDeepSeekV4DSparkExecutor"
        assert config.executor_kwargs["num_speculative_tokens"] == 0


@pytest.mark.parametrize("requested", [None, "", "diagnostic-output"])
def test_worker_only_exports_explicit_build_directory(monkeypatch, requested):
    import os
    from pathlib import Path
    from types import SimpleNamespace

    from pypto_serving.serving.server.serving_worker import WorkerProcess

    if requested is None:
        monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    else:
        monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", requested)
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.config = SimpleNamespace(dp_rank=2)
    directory = worker._configure_pypto_build_dir((3, 4))
    assert directory == (Path(requested) / "serving_dp2_d3_4" if requested else None)
    assert os.environ.get("PYPTO_PROG_BUILD_DIR") == (str(directory) if requested else requested)


@pytest.mark.parametrize("role,budget,threshold,pages", [
    ("prefill", 8192, 8192, (145, 517, 517)), ("decode", 2048, 128, (35, 77, 77)),
    ("decode", 16384, 8192, (35, 77, 77)), (None, 8192, 8192, (1041, 4101, 4101)),
])
def test_role_specific_state_rings_do_not_change_the_chunk_contract(dspark_args, role, budget, threshold, pages):
    argv = ["--max-model-len", "1048576", "--max-num-batched-tokens", str(budget),
            "--long-prefill-token-threshold", str(threshold)]
    if role:
        argv += ["--pd-role", role]
    runtime = cli.build_serving_engine_config(dspark_args(*argv, tokens=7)).runtime_config
    assert runtime.max_prefill_tokens_per_request == (min(budget, 8192) if role == "decode" else threshold)
    assert tuple(g.max_blocks_per_seq for g in runtime.kv_cache_groups if g.name.endswith("state")) == pages


@pytest.mark.parametrize("ep,tp", [(8, 1), (8, 4), (16, 1), (16, 4)])
def test_dspark_pd_prefix_hits_preserve_partition_request_capacity(dspark_args, ep, tp):
    from dataclasses import replace
    from pypto_serving.serving.memory.kv_cache import KVCacheCapacityError, KvCacheManager

    partitions = ep // tp
    limit = (16 + partitions - 1) // partitions
    args = dspark_args("--pd-role", "decode", "--max-num-seqs", str(limit), "--max-model-len", "2048",
                       "--max-num-batched-tokens", "1024", ep=ep, tp=tp, tokens=7)
    runtime = cli.build_serving_engine_config(args).runtime_config
    assert {g.max_requests_per_partition for g in runtime.kv_cache_groups} == {limit}
    # The physical rings fit the configured local concurrency, while history
    # pages alone could admit more owners to one hot prefix partition.
    counts = {"ori": 42 * limit, "hca_state": 53 * limit,
              "csa_state": 86 * limit, "csa_inner_state": 86 * limit,
              "cmp_c128": 64, "cmp_c4": 64, "idx": 64}
    groups = tuple(replace(g, num_blocks=counts[g.name]) for g in runtime.kv_cache_groups)
    cache = KvCacheManager(enable_prefix_cache=True)
    cache.initialize(replace(runtime, kv_cache_groups=groups), num_blocks=counts["ori"],
                     group_num_blocks=counts)
    tokens = list(range(132))
    history = tuple(g.name for g in groups if g.sliding_window is None)
    hashes = cache.compute_group_block_hashes(tokens, group_names=history)

    def reserve(name, partition=None):
        return cache.reserve_group_cache(name, name, 260, partition=partition,
            prompt_token_count=132, prefix_block_hashes=hashes, shareable_group_names=history)

    reserve("warm", 0)
    cache.authorize_group_cache_write("warm")
    cache.commit_group_cache("warm")
    cache.release_group_cache("warm", confirmed_stopped=True)
    leases = [reserve(str(i)) for i in range(16)]
    assert sum(r.partition == 0 for r in leases) == limit
    assert sum(r.prefix_hit_tokens == 128 for r in leases) == limit
    assert {p: sum(r.partition == p for r in leases) for p in range(partitions)} == {
        p: limit for p in range(partitions)}
    with pytest.raises(KVCacheCapacityError):
        reserve("overflow")
    for i in range(16):
        cache.authorize_group_cache_write(str(i))
        cache.commit_group_cache(str(i))
        cache.adopt_group_cache(str(i))
    # Every admitted request can grow through K7 lookahead without exhausting
    # the hot partition while other partitions sit empty.
    for end in range(140, 261, 8):
        for i in range(16):
            cache.ensure_group_blocks(str(i), end)
    for i in range(16):
        cache.release_group_cache(str(i), confirmed_stopped=True)
    assert not cache._group_request_partitions


@pytest.mark.parametrize("interval", [0, 128, 2048, 8192, 16384])
@pytest.mark.parametrize("prefix", [False, True])
def test_retention_interval_reaches_runtime_and_scheduler(dspark_args, interval, prefix):
    from pypto_serving.serving.sched.scheduler import SchedulerConfig

    flag = "--enable-prefix-caching" if prefix else "--no-enable-prefix-caching"
    config = cli.build_serving_engine_config(dspark_args("--prefix-cache-retention-interval", str(interval),
                                                         flag, tokens=7))
    runtime = config.resolve_runtime_config()
    assert runtime.prefix_cache_retention_interval == (interval if prefix else 0)
    scheduler = SchedulerConfig(prefix_cache_retention_interval=runtime.prefix_cache_retention_interval)
    scheduler.validate_cache_groups(runtime.kv_cache_groups)
    assert _parse_cli_args(["--model", "model"]).prefix_cache_retention_interval == 8192


@pytest.mark.parametrize("interval", [-1, True, 1.5, 129])
def test_retention_validation_and_default(interval):
    from pypto_serving.config.types import RuntimeConfig
    from pypto_serving.model.deepseek_dspark.npu_runner import build_dspark_cache_group_specs
    from pypto_serving.serving.sched.scheduler import SchedulerConfig

    assert _parse_cli_args(["--model", "model"]).prefix_cache_retention_interval == 8192
    if interval != 129:
        with pytest.raises(ValueError, match="retention_interval"):
            RuntimeConfig(prefix_cache_retention_interval=interval)
        with pytest.raises(ValueError, match="retention_interval"):
            SchedulerConfig(prefix_cache_retention_interval=interval)
    else:
        config = SchedulerConfig(prefix_cache_retention_interval=interval)
        with pytest.raises(ValueError, match="retention_interval"):
            config.validate_cache_groups(build_dspark_cache_group_specs(43))


@pytest.mark.parametrize(
    "flag,expected", [(None, False), ("--enable-dplb", True), ("--no-enable-dplb", False)]
)
def test_dplb_cli_reaches_engine_config(tmp_path, flag, expected):
    model = tmp_path / "model"
    model.mkdir()
    argv = ["--model", str(model)] + ([flag] if flag else [])
    config = cli.build_serving_engine_config(_parse_cli_args(argv))
    assert config.enable_dplb is expected
    assert config.resolve_dplb() is expected
    from dataclasses import replace
    dspark = replace(config, executor_cls="PyptoDeepSeekV4DSparkExecutor")
    assert dspark.resolve_dplb() is expected
