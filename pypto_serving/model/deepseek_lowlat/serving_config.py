# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU admission and fixed M0 topology for the low-latency Flash kernels."""

"""Resolve the fixed TP8 native Lowlat serving configuration."""

from dataclasses import replace

from pypto_serving.model.serving_config import ModelServingConfig, ServingOptions

from .contract import LOWLAT_EXECUTOR, LowlatServingContract, build_lowlat_cache_group_specs, cache_namespace


def configure(options: ServingOptions) -> ModelServingConfig:
    runtime = options.runtime
    contract = LowlatServingContract(num_speculative_tokens=runtime.num_speculative_tokens)
    contract.validate_serving_options(options)
    chunk = min(contract.max_prefill_tokens, runtime.max_num_batched_tokens, options.long_prefill_token_threshold)
    prefix_cache = options.enable_prefix_caching
    groups = build_lowlat_cache_group_specs(
        max_seq_len=runtime.max_seq_len,
        max_prefill_tokens=chunk,
        layout="rolling",
        prefix_cache=prefix_cache,
    )
    executor_kwargs: dict[str, object] = {
        "compile_kernels": True,
        "num_speculative_tokens": runtime.num_speculative_tokens,
        "target_tp_size": contract.target_tp,
        "lm_head_tp_size": contract.lm_head_tp,
        "cache_initialization": "on-demand",
    }
    if prefix_cache:
        executor_kwargs["prefix_cache_namespace"] = cache_namespace(
            options.model_dir, context=runtime.max_seq_len, chunk=chunk,
        )
    return ModelServingConfig(
        executor_cls=LOWLAT_EXECUTOR,
        parallel=options.parallel_config("replica"),
        runtime=replace(
            runtime,
            kv_cache_groups=groups,
            max_prefill_tokens_per_request=chunk,
            speculative_prefix_cache_replay_tokens=128 if prefix_cache else 0,
            requires_homogeneous_prefill_decode=True,
        ),
        executor_kwargs=executor_kwargs,
    )
