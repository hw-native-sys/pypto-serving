# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DPLB admission tests for the DeepSeek V4.1 A3 grouped cache layout."""

from __future__ import annotations

import json

import pytest

from pypto_serving.config.types import KVCacheGroupSpec, RuntimeConfig
from pypto_serving.cli.engine_config import build_serving_engine_config
from pypto_serving.cli.main import build_parser
from pypto_serving.model.deepseek_v41_a3.serving_config import configure
from pypto_serving.model.deepseek_v41_a3.weights import V41_A3_DEFAULTS
from pypto_serving.model.serving_config import ServingOptions
from pypto_serving.pd.scheduler import PrefillScheduler
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig


def _a3_options(*, num_speculative_tokens: int = 0) -> ServingOptions:
    return ServingOptions(
        model_dir="/tmp/fake-v41-a3",
        checkpoint={
            "text_config": {
                "num_hidden_layers": 40,
                "kv_source_layer_ids": list(V41_A3_DEFAULTS.kv_source_layer_ids),
                "compress_ratios": list(V41_A3_DEFAULTS.compress_ratios),
            }
        },
        runtime=RuntimeConfig(
            page_size=128,
            max_batch_size=16,
            max_seq_len=4096,
            max_num_batched_tokens=4096,
            num_speculative_tokens=num_speculative_tokens,
        ),
        platform="a2a3",
        devices=tuple(range(16)),
        dp_size=4,
        tp_size=4,
        ep_size=16,
        data_parallel_routing="least_pending_tokens",
        lm_head_tp=None,
        pd_role=None,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=1024,
        enable_prefix_caching=True,
        eplb=None,
        max_requests_explicit=True,
    )


def _a3_groups(*, num_speculative_tokens: int = 0) -> tuple[KVCacheGroupSpec, ...]:
    return configure(_a3_options(num_speculative_tokens=num_speculative_tokens)).runtime.kv_cache_groups


def _cache(*, enable_prefix_cache: bool = True) -> KvCacheManager:
    manager = KvCacheManager(enable_prefix_cache=enable_prefix_cache, enable_dplb=True)
    manager.init_groups(_a3_groups(), max_batch_size=16)
    return manager


def _scheduler(manager: KvCacheManager, scheduler_type=Scheduler):
    return scheduler_type(
        config=SchedulerConfig(
            max_num_running_reqs=16,
            max_num_scheduled_tokens=2048,
            max_num_scheduled_tokens_per_partition=1024,
            max_prefill_tokens_per_request=1024,
            long_prefill_token_threshold=1024,
            max_seq_len=4096,
            enable_prefix_cache=manager.enable_prefix_cache,
            enable_chunk_prefill=True,
            requires_homogeneous_prefill_decode=True,
        ),
        kv_cache_manager=manager,
    )


@pytest.mark.parametrize("flag, expected", [("--enable-dplb", True), ("--no-enable-dplb", False)])
def test_a3_cli_propagates_dplb_to_engine_config(tmp_path, flag, expected):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "text_config": {
            "num_hidden_layers": 40,
            "kv_source_layer_ids": list(V41_A3_DEFAULTS.kv_source_layer_ids),
            "compress_ratios": list(V41_A3_DEFAULTS.compress_ratios),
        },
    }))
    args = build_parser().parse_args([
        "--model", str(model_dir), "--platform", "a2a3",
        "--devices", ",".join(str(device) for device in range(16)),
        "--tp", "4", "--dp", "4", "--ep", "16", "--max-num-seqs", "16",
        "--max-num-batched-tokens", "1024", flag,
    ])

    config = build_serving_engine_config(args)

    assert config.executor_cls == "PyptoDeepSeekV41A3Executor"
    assert config.enable_dplb is expected
    assert config.resolve_dplb() is expected
    assert config.executor_kwargs["enable_dplb"] is expected


@pytest.mark.parametrize("num_speculative_tokens", [0, 5])
def test_a3_cache_groups_are_partitioned_for_target_and_dspark(num_speculative_tokens):
    groups = _a3_groups(num_speculative_tokens=num_speculative_tokens)

    assert {group.name for group in groups} == {"window", "c2a", "c1a"}
    assert {group.num_partitions for group in groups} == {4}
    assert {group.max_requests_per_partition for group in groups} == {4}


@pytest.mark.parametrize("scheduler_type", [Scheduler, PrefillScheduler])
def test_a3_dplb_balances_complete_prompt_load_in_scheduler(scheduler_type):
    manager = _cache(enable_prefix_cache=False)
    scheduler = _scheduler(manager, scheduler_type)
    scheduler.add_request(Request("long", list(range(2048)), max_new_tokens=8))
    scheduler.add_request(Request("short", list(range(32)), max_new_tokens=8))

    output = scheduler.schedule()

    placements = {
        step.request.request_id: step.cache_partition for step in output.scheduled_requests
    }
    assert placements == {"long": 0, "short": 1}
    assert {rid: tokens for rid, _, tokens in manager.iter_group_load()} == {"long": 2048, "short": 32}
    assert {
        rid: manager.group_request_partition(rid) for rid in placements
    } == placements


def test_a3_dplb_keeps_partition_on_growth_and_removes_released_load():
    manager = _cache()
    manager.ensure_group_blocks("long", 2048, partition=0, load_tokens=2048)
    manager.ensure_group_blocks("short", 32, partition=1, load_tokens=32)

    manager.ensure_group_blocks("long", 2176, load_tokens=2048)

    assert manager.group_request_partition("long") == 0
    assert {rid: tokens for rid, _, tokens in manager.iter_group_load()}["long"] == 2176

    manager.release_all_group_requests("long")
    assert "long" not in {rid for rid, _, _ in manager.iter_group_load()}
    manager.ensure_group_blocks("incoming", 1536, load_tokens=1536)
    assert manager.group_request_partition("incoming") == 0


def test_a3_runner_requires_stable_scheduler_partition_when_dplb_is_enabled():
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner

    runner = object.__new__(A3ModelRunner)
    runner.enable_dplb = True
    runner.dp_size = 4
    runner._requests = {"existing": SimpleNamespace(dp=2)}

    with pytest.raises(ValueError, match="requires scheduler cache_partition"):
        runner._resolve_request_partition("new", None, 0)
    with pytest.raises(ValueError, match="moved from DP partition 2"):
        runner._resolve_request_partition("existing", 1, 0)
    assert runner._resolve_request_partition("existing", 2, 0) == 2

